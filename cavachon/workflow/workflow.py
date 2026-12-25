import gc
import os
import shutil
import subprocess
from urllib.parse import unquote, urlparse
import warnings
from pathlib import Path
from typing import Dict, List, MutableMapping, Optional, Tuple, cast

import anndata
import muon as mu
import pandas as pd
import tensorflow as tf
from tqdm import tqdm

from cavachon.config.application_config import ApplicationConfig
from cavachon.dataloader.dataloader import DataLoader
from cavachon.environment.constants import Constants
from cavachon.filter.anndata_filter_handler import AnnDataFilterHandler
from cavachon.io.file_reader import FileReader
from cavachon.modality.modality import Modality
from cavachon.modality.multi_modality import MultiModality
from cavachon.model.model import Model
from cavachon.scheduler.sequential_training_scheduler import SequentialTrainingScheduler
from cavachon.tools.cluster_analysis import ClusterAnalysis
from cavachon.tools.differential_analysis import DifferentialAnalysis
from cavachon.tools.differential_attribution_analysis import (
    DifferentialAttributionAnalysis,
)
from cavachon.tools.hierarchical_differential_analysis import (
    HierarchicalDifferentialAnalysis,
)
from cavachon.tools.enrichment_analysis import EnrichmentAnalysis, _safe_filename
from cavachon.tools.interactive_visualization import InteractiveVisualization
from cavachon.utils.anndata_utils import AnnDataUtils


class Workflow:
    """Workflow

    The configured workflow to perform analysis.

    Attributes
    ---------
    application_config: ApplicationConfig
        configuration for the workflow.

    mdata: mu.MuData
        the multi-modality data.

    dataloader: DataLoader
        data loader used to create tf.data.Dataset from the input data.

    model: tf.keras.Model
        generative model created and trained as configured.

    train_scheduler: SequentialTrainingScheduler
        sequential training scheduler for each component in the model.

    train_history: List[tf.keras.callbacks.History]
        history of training process in each step.

    outputs: MutableMapping[str, tf.Tensor]
        outputs latent representations and reconstructed data from the
        trained generative model.

    """

    def __init__(self, filename: str):
        """Constructor for Workflow.

        Parameters
        ----------
        filename: str
            path to the configuration file (config.yaml)

        """
        self.config: ApplicationConfig = ApplicationConfig.from_yaml(filename)
        self.mdata: Optional[mu.MuData] = None
        self.dataloader: Optional[DataLoader] = None
        self.anndata_filters: AnnDataFilterHandler = AnnDataFilterHandler.from_config(
            self.config
        )
        self.model: Optional[Model] = None
        self.train_scheduler: Optional[SequentialTrainingScheduler] = None
        self.train_history: List[tf.keras.callbacks.History] = list()
        self.outputs: MutableMapping[str, tf.Tensor] = dict()
        self.differential_analysis_results: MutableMapping[
            Tuple[str, ...], MutableMapping[str, pd.DataFrame]
        ] = dict()

        return

    @staticmethod
    def git_revision(directory: Optional[str] = None) -> str:
        """The git commit hash of the repository holding ``directory``
        (default: the cavachon source), with ``(uncommitted changes)``
        when tracked files differ from it, or ``unknown`` when it is not
        a git repository or git is not installed."""
        if directory is None:
            directory = os.path.dirname(os.path.abspath(__file__))

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", directory, *args],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            ).stdout.strip()

        try:
            revision = git("rev-parse", "HEAD")
            if git("status", "--porcelain", "--untracked-files=no"):
                revision += " (uncommitted changes)"
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        return revision

    def save_config(self) -> str:
        """Copy the configuration file to ``<outdir>/<config name>``, with
        the git commit of the code as a comment on its first line, so the
        outputs record how they were made. Returns the path of the copy."""
        os.makedirs(self.config.io.outdir, exist_ok=True)
        filename = os.path.join(
            self.config.io.outdir, os.path.basename(self.config.filename)
        )
        with open(self.config.filename, "r") as handle:
            content = handle.read()
        with open(filename, "w") as handle:
            handle.write(f"# git commit: {self.git_revision()}\n")
            handle.write(content)
        return filename

    def save_mlflow_runs(self, runs: List[Tuple[str, str]]) -> Optional[str]:
        """Copy the MLflow runs of this training (``(experiment id, run
        id)``, one per training phase) to ``<outdir>/mlruns``, in the
        layout of an MLflow file store, so ``mlflow ui
        --backend-store-uri <outdir>/mlruns`` shows them. The experiment
        (named after the model) also holds the runs of earlier trainings;
        only these runs are copied. Skipped with a warning when the
        tracking store is not a local folder (a database or a server).
        Returns the copied store, or None."""
        if not runs:
            return None
        import mlflow

        uri = urlparse(mlflow.get_tracking_uri())
        if uri.scheme not in ("", "file"):
            warnings.warn(
                f"The MLflow tracking store {mlflow.get_tracking_uri()} is not "
                "a local folder; the runs are not copied to the output "
                "directory.",
                RuntimeWarning,
            )
            return None
        store = unquote(uri.path)
        target = os.path.join(self.config.io.outdir, "mlruns")
        try:
            for experiment_id, run_id in runs:
                source = os.path.join(store, experiment_id)
                os.makedirs(os.path.join(target, experiment_id), exist_ok=True)
                # the experiment's name and id
                meta = os.path.join(source, "meta.yaml")
                if os.path.exists(meta):
                    shutil.copy2(meta, os.path.join(target, experiment_id, "meta.yaml"))
                shutil.copytree(
                    os.path.join(source, run_id),
                    os.path.join(target, experiment_id, run_id),
                    dirs_exist_ok=True,
                )
        except OSError as error:
            warnings.warn(
                f"Failed to copy the MLflow runs from {store} to {target}: {error}",
                RuntimeWarning,
            )
            return None
        return target

    @staticmethod
    def release_tensorflow_resources() -> None:
        """Free finished workflows' models and tf.functions now.

        Call after the last reference to a Workflow is dropped
        (``del workflow``). Keras models hold reference cycles, so
        without an explicit collection they survive until interpreter
        shutdown, where TensorFlow's AtomicFunction.__del__ runs after
        its module globals are cleared and prints "Exception ignored
        ... 'NoneType' object is not subscriptable". A script that keeps
        the workflow in a module-level variable always hits this.
        """
        tf.keras.backend.clear_session()
        gc.collect()

    def run(self) -> None:
        """Run the specified workflow configured in self.config"""
        self.save_config()
        self.setup_mdata()
        self.setup_dataloader()
        self.model = Model.make(
            component_configs=self.config.components, name=self.config.model.name
        )

        self.setup_train_scheduler()
        if self.config.model.load_weights:
            self.predict()
            self.load_model_weights()
        if self.config.training.train:
            # predict() above (load_weights) froze the whole model; the
            # training scheduler only toggles components, so without this
            # Keras sees no trainable variables
            self.model.trainable = True
            self.train_model()
        self.predict()

        self.perform_clustering_analysis()
        self.visualize_embedding()

        outdir = os.path.join(self.config.io.outdir, "mdata")
        os.makedirs(outdir, exist_ok=True)
        assert self.mdata is not None
        self.mdata.write(f"{outdir}/mdata.h5mu")

        self.visualize_conditional_attribution_scores()
        self.perform_differential_analysis()
        self.perform_hierarchical_differential_analysis()
        self.perform_differential_attribution_analysis()
        self.perform_enrichment_analysis()

        return

    def setup_mdata(self) -> None:
        """Setup mdata and update n_vars in the component config."""
        adata_dict = Workflow.read_modalities(self.config)
        adata_dict = self.anndata_filters(adata_dict)
        self.mdata = MultiModality(adata_dict)
        self.update_config_nvars()

    # columns recording which analysis produced a DEG/HDEG table
    ANALYSIS_PROVENANCE_COLUMNS: Tuple[str, ...] = (
        Constants.DIFFERENTIAL_ANALYSIS_COMPONENT_COLUMN,
        Constants.DIFFERENTIAL_ANALYSIS_MODALITY_COLUMN,
        Constants.DIFFERENTIAL_ANALYSIS_USE_CLUSTER_COLUMN,
    )

    @classmethod
    def has_analysis_provenance(cls, deg_table: pd.DataFrame) -> bool:
        """Whether a DEG/HDEG table records the analysis that produced
        it (tables written by older versions don't)."""
        return all(c in deg_table.columns for c in cls.ANALYSIS_PROVENANCE_COLUMNS)

    @classmethod
    def is_table_from_analysis(
        cls,
        deg_table: pd.DataFrame,
        component: str,
        modality: str,
        use_cluster: str,
    ) -> bool:
        """Whether a DEG/HDEG table was produced for ``component``,
        ``modality`` and ``use_cluster``.

        The values are compared as strings, since a table read back from
        disk may parse e.g. a numeric component name as a number. Tables
        without the provenance columns never match.
        """
        if not cls.has_analysis_provenance(deg_table) or deg_table.empty:
            return False
        expected = (component, modality, use_cluster)
        return all(
            str(deg_table[column].iloc[0]) == str(value)
            for column, value in zip(cls.ANALYSIS_PROVENANCE_COLUMNS, expected)
        )

    @staticmethod
    def read_modalities(
        config: ApplicationConfig,
    ) -> MutableMapping[str, anndata.AnnData]:
        """Read the modality files from the configuration.

        Returns
        -------
        MutableMapping[str, anndata.AnnData]
            the keys are the names of the modality, the values are the
            corresponding AnnData.

        """
        modalities: Dict[str, anndata.AnnData] = dict()
        for modality_name in config.modality_names:
            modality_config = config.modality[modality_name]
            h5ad = modality_config.h5ad
            if h5ad:
                adata = anndata.read_h5ad(os.path.join(config.io.datadir, h5ad))
            else:
                adata = FileReader.read_multiomics_data(config, modality_name)
            modalities.setdefault(
                modality_name,
                Modality(
                    adata,
                    name=modality_name,
                    modality_type=modality_config.type,
                    distribution_name=modality_config.dist,
                    batch_effect_colnames=modality_config.batch_effect_colnames,
                ),
            )

        return modalities

    def filter_adata_mapping(
        self, adata_mapping: MutableMapping[str, anndata.AnnData]
    ) -> MutableMapping[str, anndata.AnnData]:
        """Filter the mapping of provided AnnData with
        self.anndata_filters.

        Parameters
        ----------
        adata_mapping: MutableMapping[str, anndata.AnnData]
            provided mapping of AnnData.

        Returns
        -------
        MutableMapping[str, anndata.AnnData]
            mapping of filtered AnnData.

        """
        return self.anndata_filters(adata_mapping)

    def update_config_nvars(self) -> None:
        """Update the number of variables in the config after filtering AnnData"""
        processed_component_configs = list()
        for component_config in self.config.components:
            component_vars: Dict[str, int] = dict()
            for modality_name in component_config.modality_names:
                assert self.mdata is not None
                component_vars.setdefault(
                    modality_name, self.mdata[modality_name].n_vars
                )

            component_config.n_vars = component_vars
            processed_component_configs.append(component_config)

        self.config.components = processed_component_configs
        self.config.model.components = processed_component_configs

        return

    def setup_dataloader(self) -> None:
        """Setup mdata and update n_vars_batch_effect in the component config."""
        batch_size = self.config.dataset.batch_size
        self.distribution_names: Dict[str, str] = dict()
        self.batch_effect_colnames: Dict[str, List[str]] = dict()
        for modality_name, modality_config in self.config.modality.items():
            self.distribution_names.setdefault(modality_name, modality_config.dist)
            self.batch_effect_colnames.setdefault(
                modality_name,
                modality_config.batch_effect_colnames,
            )

        self.dataloader = DataLoader(
            self.mdata, batch_size, self.batch_effect_colnames, self.distribution_names
        )
        self.update_nvars_batch_effect()

        return

    def update_nvars_batch_effect(self) -> None:
        """Update the number of batch effect variables after creating DataLoader"""
        processed_component_configs = list()
        assert self.dataloader is not None
        nvars = self.dataloader.n_vars_batch_effect
        for component_config in self.config.components:
            component_vars: Dict[str, int] = dict()
            for modality_name in component_config.modality_names:
                # DataLoader sets n_vars_batch_effect for every modality.
                component_vars[modality_name] = cast(int, nvars.get(modality_name))
            component_config.n_vars_batch_effect = component_vars
            processed_component_configs.append(component_config)

        self.config.components = processed_component_configs
        self.config.model.components = processed_component_configs

        return

    def setup_train_scheduler(self) -> None:
        """Setup the training scheduler"""
        optimizer_config = self.config.training.optimizer
        optimizer = optimizer_config.name
        learning_rate = optimizer_config.learning_rate
        early_stopping = self.config.training.early_stopping
        assert self.dataloader is not None
        self.train_scheduler = SequentialTrainingScheduler(
            self.model,
            self.mdata,
            optimizer,
            learning_rate,
            early_stopping,
            self.dataloader.batch_size,
            outdir=self.config.io.outdir,
            distribution_names=self.distribution_names,
            batch_effect_colnames=self.batch_effect_colnames,
            deterministic_parents=self.config.training.deterministic_parents,
        )

        return

    def load_model_weights(self) -> None:
        """Load the pretrained model weights"""
        assert self.model is not None
        try:
            self.model.load_weights(
                os.path.join(
                    f"{self.config.io.checkpointdir}", f"{self.model.name}.weights.h5"
                )
            )
        except OSError:
            message = "".join(
                (
                    f"Cannot load the pretrained weights in {self.config.io.checkpointdir}."
                )
            )
            warnings.warn(message, RuntimeWarning)

        return None

    def train_model(self) -> None:
        """Train the model and save the weights if model.save_weights is
        set to True.

        """
        batch_size = self.config.dataset.batch_size
        max_epochs = self.config.training.max_regular_training_epochs

        # shuffle dataset if needed
        assert self.dataloader is not None
        dataset = self.dataloader.dataset
        assert dataset is not None
        if self.config.dataset.shuffle:
            assert self.mdata is not None
            train_dataset = dataset.shuffle(self.mdata.n_obs).batch(batch_size)
        else:
            train_dataset = dataset.batch(batch_size)

        # train the model
        assert self.train_scheduler is not None
        self.train_history = self.train_scheduler.fit(train_dataset, epochs=max_epochs)

        # save the weights if needed
        if self.config.model.save_weights:
            os.makedirs(self.config.io.checkpointdir, exist_ok=True)
            assert self.model is not None
            self.model.save_weights(
                os.path.join(
                    f"{self.config.io.checkpointdir}", f"{self.model.name}.weights.h5"
                )
            )

        # after the weights: a failed copy only warns
        self.save_mlflow_runs(self.train_scheduler.mlflow_runs)

        # change the training states to False
        assert self.model is not None
        for component in self.model.components.values():
            component.trainable = False
            component.set_progressive_scaler_iteration(
                current_iteration=1.0, total_iterations=1.0
            )
            self.model.compile()

        return

    def predict(self) -> None:
        """Predict generative process for self.mdata."""
        assert self.model is not None
        self.model.trainable = False
        self.model.compile()
        batch_size = self.config.dataset.batch_size
        self.outputs = self.model.predict(self.mdata, batch_size=batch_size)

        return

    def perform_clustering_analysis(self) -> None:
        """Perform clustering analsis of each modality"""
        batch_size = self.config.dataset.batch_size
        analysis = ClusterAnalysis(self.mdata, self.model)
        for clustering_config in self.config.analysis.clustering:
            component = clustering_config.component
            modality = clustering_config.modality
            use_rep = clustering_config.use_rep
            min_n_obs = clustering_config.min_n_obs
            if use_rep == "z_hat":
                assert self.model is not None
                component_obj = self.model.components[component]
                if (
                    getattr(component_obj, "learn_z_hat_priors", False)
                    and getattr(component_obj, "z_hat_prior_parameterizer", None)
                    is not None
                ):
                    analysis.compute_cluster_log_probability_z_hat(
                        modality=modality,
                        component=component,
                        batch_size=batch_size,
                        min_n_obs=min_n_obs,
                        batch_effect_colnames=self.batch_effect_colnames,
                        distribution_names=self.distribution_names,
                    )
                else:
                    analysis.compute_integrated_cluster_log_probability(
                        modality=modality,
                        component=component,
                        batch_size=batch_size,
                        min_n_obs=min_n_obs,
                    )
            else:
                analysis.compute_cluster_log_probability(
                    modality=modality,
                    component=component,
                    batch_size=batch_size,
                    min_n_obs=min_n_obs,
                    batch_effect_colnames=self.batch_effect_colnames,
                    distribution_names=self.distribution_names,
                )

        return

    def visualize_embedding(self) -> None:
        """Create visualization of posterior distribution"""
        outdir = os.path.join(self.config.io.outdir, "embeddings")
        os.makedirs(outdir, exist_ok=True)

        # to void dictionary changed during iteration
        for config in self.config.analysis.visualize_embedding:
            embedding_method = config.embedding_method
            color = config.color_by
            modality_name = config.modality
            use_rep = config.use_rep
            interactive = config.interactive
            assert self.mdata is not None
            adata = self.mdata[modality_name]
            title = (
                f"{use_rep} of {modality_name} colored with {color} {embedding_method}"
            )
            extension = "html" if interactive else "png"
            # color_by may be '<obsm_key>/<index>'; '/' must not reach the path
            file_label = (
                f"{title}.{extension}".lower().replace(" ", "_").replace("/", "_")
            )
            InteractiveVisualization.embedding(
                adata=adata,
                title=title,
                method=embedding_method,
                use_rep=use_rep,
                color=color,
                width=800,
                height=760,
                filename=f"{outdir}/{file_label}",
                show=False,
            )

    def visualize_knn(self, use_cluster, n_neighbors) -> None:
        """Visualize k-nearest neighbors"""
        outdir = os.path.join(self.config.io.outdir, "knn")
        os.makedirs(outdir, exist_ok=True)

        targets = list()
        assert self.mdata is not None
        for modality_name in self.mdata.mod.keys():
            adata = self.mdata[modality_name]
            for latent_representation in adata.obsm.keys():
                if latent_representation.startswith("z_"):
                    targets.append((modality_name, latent_representation))

        for modality_name, latent_representation in targets:
            outdir = os.path.join(self.config.io.outdir, "knn")
            os.makedirs(outdir, exist_ok=True)
            title = f"{latent_representation} of {modality_name} colored with {use_cluster} {n_neighbors} neighbors"
            file_label = f"{title}.html".lower().replace(" ", "_")
            InteractiveVisualization.neighbors_with_same_annotations(
                self.mdata,
                self.model,
                modality=modality_name,
                title=title,
                use_cluster=use_cluster,
                use_rep=latent_representation,
                group_by_cluster=True,
                n_neighbors=n_neighbors,
                filename=f"{outdir}/{file_label}",
                width=800,
                height=760,
                show=False,
            )

    @staticmethod
    def analysis_outdir(output_root: str, component: str, modality: str) -> str:
        """Create and return ``<output_root>/<component>/<modality>``, the
        folder of the outputs of one component and modality."""
        outdir = os.path.join(
            output_root,
            _safe_filename(component).lower(),
            _safe_filename(modality).lower(),
        )
        os.makedirs(outdir, exist_ok=True)
        return outdir

    def perform_differential_analysis(self) -> None:
        """Perform differential analysis across clusters"""
        if not self.config.analysis.differential_analysis:
            return
        outdir = os.path.join(self.config.io.outdir, "differential_analysis")
        os.makedirs(outdir, exist_ok=True)
        assert self.dataloader is not None
        analysis = DifferentialAnalysis(
            self.mdata,
            self.model,
            self.batch_effect_colnames,
            self.distribution_names,
            self.dataloader.batch_effect_encoders,
        )
        for analysis_config in self.config.analysis.differential_analysis:
            modality_name = analysis_config.modality
            component = analysis_config.component
            use_cluster = analysis_config.use_cluster
            if analysis_config.group_a and analysis_config.group_b:
                # Single-pair mode: explicit group_a vs group_b
                assert self.mdata is not None
                obs = self.mdata[modality_name].obs
                # group labels are strings (config); compare as strings so
                # integer-coded annotations match too
                labels = obs[use_cluster].astype(str)
                index_a = obs.index[labels == analysis_config.group_a]
                index_b = obs.index[labels == analysis_config.group_b]
                result = analysis.between_two_groups(
                    group_a_index=index_a,
                    group_b_index=index_b,
                    component=component,
                    modality=modality_name,
                    z_sampling_size=analysis_config.z_sampling_size,
                    x_sampling_size=analysis_config.x_sampling_size,
                    batch_size=analysis_config.batch_size,
                    sort_output=analysis_config.sort_output,
                    group_a_label=analysis_config.group_a,
                    group_b_label=analysis_config.group_b,
                    use_cluster=use_cluster,
                    seed=analysis_config.seed,
                    significance_threshold=analysis_config.significance_threshold,
                )
                if analysis_config.keep_only_significant:
                    # the features the analysis marked significant, as in
                    # DifferentialAnalysis.keep_significant
                    result = result.loc[
                        result[
                            Constants.DIFFERENTIAL_ANALYSIS_SIGNIFICANT_COLUMN
                        ].astype(bool)
                    ]
                # keyed like the pairwise mode, so comparisons on different
                # annotations (use_cluster) do not overwrite each other.
                target: Tuple[str, ...] = (modality_name, component, use_cluster)
                self.differential_analysis_results.setdefault(target, dict())[
                    f"{analysis_config.group_a}/{analysis_config.group_b}"
                ] = result
            else:
                # Pairwise mode: all cluster combinations
                results = analysis.across_clusters_pairwise(
                    component,
                    modality_name,
                    use_cluster,
                    z_sampling_size=analysis_config.z_sampling_size,
                    x_sampling_size=analysis_config.x_sampling_size,
                    batch_size=analysis_config.batch_size,
                    keep_only_significant=analysis_config.keep_only_significant,
                    sort_output=analysis_config.sort_output,
                    seed=analysis_config.seed,
                    significance_threshold=analysis_config.significance_threshold,
                )
                # GroupA/GroupB are set by the analysis (labels may contain
                # '/', so they are not parsed back from the "A/B" keys).
                target = (modality_name, component, use_cluster)
                self.differential_analysis_results.setdefault(target, dict()).update(
                    results
                )

        # <outdir>/differential_analysis/<component>/<modality>/
        # <use_cluster>_<A>_<B>.tsv
        for target, result in self.differential_analysis_results.items():
            modality_name, component, use_cluster = target
            target_outdir = self.analysis_outdir(outdir, component, modality_name)
            for cluster, degs in result.items():
                cluster = cluster.lower().replace("/", "_").replace(" ", "_")
                use_cluster_label = use_cluster.lower().replace(" ", "_")
                degs.to_csv(
                    f"{target_outdir}/{use_cluster_label}_{cluster}.tsv",
                    sep="\t",
                )

        return

    def perform_hierarchical_differential_analysis(self) -> None:
        """Perform hierarchical differential analysis between clusters."""
        if not self.config.analysis.hierarchical_differential_analysis:
            return
        outdir = os.path.join(
            self.config.io.outdir, "hierarchical_differential_analysis"
        )
        os.makedirs(outdir, exist_ok=True)
        assert self.dataloader is not None
        analysis = HierarchicalDifferentialAnalysis(
            self.mdata,
            self.model,
            self.batch_effect_colnames,
            self.distribution_names,
            self.dataloader.batch_effect_encoders,
        )
        # <outdir>/hierarchical_differential_analysis/<component>/<modality>/
        # substitute_<donor components>_<donor>_to_<recipient>.tsv
        for analysis_config in self.config.analysis.hierarchical_differential_analysis:
            target_outdir = self.analysis_outdir(
                outdir, analysis_config.component, analysis_config.modality
            )
            donor_components = analysis_config.donor_components
            donor_components_str = (
                "_".join(donor_components) if donor_components else "all"
            )
            if analysis_config.donor_group and analysis_config.recipient_group:
                # Single-pair mode: explicit donor -> recipient
                result = analysis.between_groups(
                    donor_group=analysis_config.donor_group,
                    recipient_group=analysis_config.recipient_group,
                    component=analysis_config.component,
                    modality=analysis_config.modality,
                    use_cluster=analysis_config.use_cluster,
                    z_sampling_size=analysis_config.z_sampling_size,
                    x_sampling_size=analysis_config.x_sampling_size,
                    seed=analysis_config.seed,
                    batch_size=analysis_config.batch_size,
                    donor_components=analysis_config.donor_components,
                    sort_output=analysis_config.sort_output,
                    significance_threshold=analysis_config.significance_threshold,
                )
                target: Tuple[str, ...] = (
                    "substitute",
                    donor_components_str,
                    analysis_config.donor_group,
                    "to",
                    analysis_config.recipient_group,
                )
                filename = f"{target_outdir}/{'_'.join(target).lower().replace(' ', '_').replace('/', '_')}.tsv"
                result.to_csv(filename, sep="\t")
            else:
                # Pairwise mode: all cluster combinations (like DEG)
                results = analysis.across_clusters_pairwise(
                    component=analysis_config.component,
                    modality=analysis_config.modality,
                    use_cluster=analysis_config.use_cluster,
                    donor_components=analysis_config.donor_components,
                    z_sampling_size=analysis_config.z_sampling_size,
                    x_sampling_size=analysis_config.x_sampling_size,
                    seed=analysis_config.seed,
                    batch_size=analysis_config.batch_size,
                    sort_output=analysis_config.sort_output,
                    significance_threshold=analysis_config.significance_threshold,
                )
                target = ("substitute", donor_components_str)
                for pair_key, result in results.items():
                    pair = (
                        pair_key.replace("->", "_to_")
                        .replace("/", "_")
                        .replace(" ", "_")
                        .lower()
                    )
                    filename = f"{target_outdir}/{'_'.join(target).lower().replace(' ', '_')}_{pair}.tsv"
                    result.to_csv(filename, sep="\t")

        return

    def perform_differential_attribution_analysis(self) -> None:
        """Perform differential attribution analysis on DEG/HDEG outputs."""
        if not self.config.analysis.differential_attribution_analysis:
            return
        output_root = os.path.join(
            self.config.io.outdir, "differential_attribution_analysis"
        )
        for analysis_config in tqdm(
            self.config.analysis.differential_attribution_analysis,
            desc="Differential attribution analyses",
        ):
            source_directory = (
                "differential_analysis"
                if analysis_config.analysis_type == "deg"
                else "hierarchical_differential_analysis"
            )
            source_path = os.path.join(self.config.io.outdir, source_directory)
            modality_name = analysis_config.modality
            component = analysis_config.component
            use_cluster = analysis_config.use_cluster

            assert self.dataloader is not None
            analysis = DifferentialAttributionAnalysis(
                self.mdata,
                self.model,
                self.batch_effect_colnames,
                self.distribution_names,
                self.dataloader.batch_effect_encoders,
            )

            deg_files = list(
                EnrichmentAnalysis.find_deg_tables(
                    source_path,
                    recursive=analysis_config.recursive,
                )
            )
            if not deg_files:
                print(
                    f"No DEG/HDEG tables found in {source_path}; skipping differential attribution analysis."
                )
                continue

            # the folder holds the tables of every DEG/HDEG entry; keep the
            # ones produced for this component, modality and use_cluster
            matching = [
                (filename, deg_table)
                for filename, deg_table in deg_files
                if self.is_table_from_analysis(
                    deg_table, component, modality_name, use_cluster
                )
            ]
            n_without_provenance = sum(
                not self.has_analysis_provenance(deg_table)
                for _, deg_table in deg_files
            )
            if n_without_provenance:
                warnings.warn(
                    f"Skipped {n_without_provenance} DEG/HDEG table(s) in "
                    f"{source_path} without the "
                    f"{', '.join(self.ANALYSIS_PROVENANCE_COLUMNS)} columns "
                    "(written by an older version). Rerun the differential "
                    "analysis to attribute them.",
                    RuntimeWarning,
                )
            if not matching:
                print(
                    f"No DEG/HDEG tables in {source_path} for component "
                    f"{component}, modality {modality_name} and use_cluster "
                    f"{use_cluster}; skipping differential attribution analysis."
                )
                continue
            deg_files = matching

            for filename, deg_table in tqdm(
                deg_files,
                desc=f"Attributing {component}/{modality_name}",
                leave=False,
            ):
                if analysis_config.analysis_type == "deg":
                    group_a = str(
                        deg_table[Constants.DIFFERENTIAL_ANALYSIS_GROUP_A_COLUMN].iloc[
                            0
                        ]
                    )
                    group_b = str(
                        deg_table[Constants.DIFFERENTIAL_ANALYSIS_GROUP_B_COLUMN].iloc[
                            0
                        ]
                    )
                else:
                    group_a = str(
                        deg_table[
                            Constants.HIERARCHICAL_DIFFERENTIAL_ANALYSIS_DONOR_GROUP_COLUMN
                        ].iloc[0]
                    )
                    group_b = str(
                        deg_table[
                            Constants.HIERARCHICAL_DIFFERENTIAL_ANALYSIS_RECIPIENT_GROUP_COLUMN
                        ].iloc[0]
                    )

                assert self.mdata is not None
                obs = self.mdata[modality_name].obs
                # group labels are str()-ed above; compare as strings so
                # integer-coded annotations match too
                labels = obs[use_cluster].astype(str)
                group_a_index = obs.index[labels == group_a]
                group_b_index = obs.index[labels == group_b]

                attributed = analysis.from_deg_file(
                    deg_file=str(filename),
                    component=component,
                    modality=modality_name,
                    group_a_index=group_a_index,
                    group_b_index=group_b_index,
                    with_respect_to=analysis_config.with_respect_to,
                    min_num_degs=analysis_config.min_num_degs,
                    batch_size=self.config.dataset.batch_size,
                    n_steps=analysis_config.n_steps,
                )
                if attributed is None or len(attributed) == 0:
                    continue

                outdir = self.analysis_outdir(output_root, component, modality_name)
                # the folder names the component and modality, and the
                # name of the table the comparison
                output_name = _safe_filename(Path(filename).stem)
                attributed.to_csv(
                    os.path.join(outdir, f"{output_name}.tsv"),
                    sep="\t",
                )

                if len(analysis_config.with_respect_to) < 2:
                    continue

                radviz_filename = os.path.join(outdir, f"{output_name}_radviz.html")
                InteractiveVisualization.differential_attribution_radviz(
                    data=attributed,
                    with_respect_to=analysis_config.with_respect_to,
                    filename=radviz_filename,
                    title=f"Differential attribution: {component} ({modality_name})",
                    show=False,
                )
                # the same with the signed attributions: components that
                # push against the change move the genes out of the polygon
                InteractiveVisualization.differential_attribution_radviz(
                    data=attributed,
                    with_respect_to=analysis_config.with_respect_to,
                    filename=os.path.join(outdir, f"{output_name}_radviz_signed.html"),
                    title=(
                        f"Signed differential attribution: {component} "
                        f"({modality_name})"
                    ),
                    show=False,
                    signed=True,
                )

        return

    def perform_enrichment_analysis(self) -> None:
        """Perform configured enrichment analysis on DEG or HDEG outputs."""
        if not self.config.analysis.enrichment_analysis:
            return
        output_root = os.path.join(self.config.io.outdir, "enrichment_analysis")
        for enrichment_config in self.config.analysis.enrichment_analysis:
            source_directory = (
                "differential_analysis"
                if enrichment_config.analysis_type == "deg"
                else "hierarchical_differential_analysis"
            )
            gene_set_name = _safe_filename(enrichment_config.gene_sets).lower()
            outdir = os.path.join(output_root, gene_set_name)
            analysis = EnrichmentAnalysis(
                gene_sets=enrichment_config.gene_sets,
                organism=enrichment_config.organism,
            )
            analysis.run_directory(
                input_dir=os.path.join(self.config.io.outdir, source_directory),
                outdir=outdir,
                column=enrichment_config.column,
                recursive=enrichment_config.recursive,
                terms=enrichment_config.terms,
                min_num_degs=enrichment_config.min_num_degs,
                permutation_num=enrichment_config.permutation_num,
                min_size=enrichment_config.min_size,
                max_size=enrichment_config.max_size,
                n_jobs=enrichment_config.n_jobs,
                # plotly.js once for every gene-set library
                assets_dir=os.path.join(output_root, "assets"),
            )

        return

    def visualize_conditional_attribution_scores(self) -> None:
        """Create visualization of conditional attribution score, and
        write the values of the per-dimension heatmap as a tsv table
        (latent dimensions x clusters) next to it."""
        output_root = os.path.join(self.config.io.outdir, "attribution_analysis")
        os.makedirs(output_root, exist_ok=True)
        batch_size = self.config.dataset.batch_size

        targets = list()
        for attribution_config in self.config.analysis.attribution_analysis:
            modality_name = attribution_config.modality
            component = attribution_config.component
            with_respect_to = attribution_config.with_respect_to
            use_cluster = attribution_config.use_cluster
            targets.append((modality_name, component, with_respect_to, use_cluster))

        # to avoid dictionary changed during iteration
        for target in targets:
            modality_name, component, with_respect_to, use_cluster = target
            # <outdir>/attribution_analysis/<component>/<modality>/
            outdir = self.analysis_outdir(output_root, component, modality_name)
            for wrt in with_respect_to:
                title = f"{modality_name} {component} attribution wrt {wrt} colored by {use_cluster}"
                file_label = f"attribution wrt {wrt} colored by {use_cluster}.html".lower().replace(
                    " ", "_"
                )
                per_dim_title = f"{modality_name} {component} attribution wrt {wrt} per dimension by {use_cluster}"
                per_dim_label = f"attribution wrt {wrt} per dimension by {use_cluster}"
                per_dim_file_label = f"{per_dim_label}.html".lower().replace(" ", "_")
                per_dim_table_label = f"{per_dim_label}.tsv".lower().replace(" ", "_")
                assert self.dataloader is not None
                mdata = AnnDataUtils.merge_mdata_on_obs_annotation(
                    self.mdata, use_cluster, self.batch_effect_colnames
                )
                # computed once for the bar plot and the per-dimension
                # heatmap; only the per cell x dim score is plotted, so
                # the cells x dims x features attributions are not kept
                scores_per_dim = (
                    InteractiveVisualization.compute_attribution_scores_per_dim(
                        mdata=mdata,
                        model=self.model,
                        component=component,
                        modality=modality_name,
                        with_respect_to=[wrt],
                        batch_size=batch_size,
                        batch_effect_colnames=self.batch_effect_colnames,
                        distribution_names=self.distribution_names,
                        batch_effect_encoders=self.dataloader.batch_effect_encoders,
                        reduce_features=True,
                    )
                )
                InteractiveVisualization.attribution_score(
                    mdata=mdata,
                    model=self.model,
                    component=component,
                    modality=modality_name,
                    with_respect_to=[wrt],
                    use_cluster=use_cluster,
                    batch_size=batch_size,
                    title=title,
                    batch_effect_colnames=self.batch_effect_colnames,
                    distribution_names=self.distribution_names,
                    batch_effect_encoders=self.dataloader.batch_effect_encoders,
                    width=800,
                    height=760,
                    filename=f"{outdir}/{file_label}",
                    show=False,
                    reduce_features=True,
                    scores_per_dim=scores_per_dim,
                )
                InteractiveVisualization.attribution_score_per_dim(
                    mdata=mdata,
                    model=self.model,
                    component=component,
                    modality=modality_name,
                    with_respect_to=[wrt],
                    use_cluster=use_cluster,
                    batch_size=batch_size,
                    title=per_dim_title,
                    batch_effect_colnames=self.batch_effect_colnames,
                    distribution_names=self.distribution_names,
                    batch_effect_encoders=self.dataloader.batch_effect_encoders,
                    width=1000,
                    height=760,
                    filename=f"{outdir}/{per_dim_file_label}",
                    show=False,
                    reduce_features=True,
                    scores_per_dim=scores_per_dim,
                )
                # the values of the heatmap above
                (heatmap,) = InteractiveVisualization.attribution_heatmap_per_dim(
                    mdata=mdata,
                    modality=modality_name,
                    with_respect_to=[wrt],
                    use_cluster=use_cluster,
                    scores_per_dim=scores_per_dim,
                )
                heatmap.to_csv(f"{outdir}/{per_dim_table_label}", sep="\t")
