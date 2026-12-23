import warnings
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import tensorflow as tf

from cavachon.environment.constants import Constants
from cavachon.tools.differential_analysis import DifferentialAnalysis
from cavachon.utils.reflection_handler import ReflectionHandler


class DifferentialAttributionAnalysis(DifferentialAnalysis):
    """Differential attribution analysis for DEGs.

    Computes Integrated-Gradients attributions for the change in expected
    expression of each DEG between two groups. The group difference is
    represented by the difference in the per-component latent means
    (``z_baseline`` for the reference group and ``z_target`` for the case
    group). The attributions are grouped by component, summed over latent
    dimensions, and normalized so that the signed contributions sum to one
    when multiple components are selected in ``with_respect_to``. With a
    single component, raw attributions are reported instead.

    The decoder is evaluated at the same reference as the differential
    analyses (see ``compute_reference_batch``): averaged over the batch
    effects of all cells and at their median library size, so the result
    doesn't depend on any one cell.

    """

    def compute_group_latent_mean(
        self,
        index: Union[pd.Index, Sequence[str]],
        batch_size: int = 128,
    ) -> Mapping[str, tf.Tensor]:
        """Compute the mean latent code ``z`` for a group of cells, from
        the cached z of every cell (see ``compute_cell_z``).

        Parameters
        ----------
        index : Union[pd.Index, Sequence[str]]
            Cell identifiers matching ``mdata.obs_names``.

        batch_size : int, optional
            Batch size used by the encoder. Defaults to 128.

        Returns
        -------
        Mapping[str, tf.Tensor]
            Component-keyed mean ``z`` tensors.

        """
        if len(index) == 0:
            raise ValueError("Cannot compute group latent mean for an empty index.")

        # z of every cell is encoded once and cached for the instance
        # (``compute_cell_z``), so each group only gathers its rows
        cell_z = self.compute_cell_z(batch_size)
        positions = self.cell_positions(index)
        return {
            component_name: tf.reduce_mean(
                tf.gather(z, positions, axis=0), axis=0, keepdims=True
            )
            for component_name, z in cell_z.items()
        }

    def compute_reference_batch(
        self, component: str, batch_size: int = 128
    ) -> Tuple[Dict[str, tf.Tensor], np.ndarray, Dict[str, float]]:
        """Decoding inputs the attributions are evaluated at, the same
        reference as the differential analyses: the batch effects of all
        cells and their median library size (see
        ``compute_decoding_reference``).

        The reference batch has one row per distinct batch effect among
        all cells (the batch-effect tensors of every modality together),
        weighted by the fraction of cells that have it. Integrated
        gradients are linear in the explained function, so attributing
        the weighted mean of the decoded rows gives the batch-averaged
        attribution exactly, without sampling.

        Parameters
        ----------
        component : str
            the decoded component (its modalities' library size).

        batch_size : int, optional
            batch size used for the pass over all cells. Defaults to 128.

        Returns
        -------
        Tuple[Dict[str, tf.Tensor], np.ndarray, Dict[str, float]]
            the reference batch (``{modality}_batch_effect`` of each
            modality, one row per distinct batch effect), the weight of
            each row (summing to 1) and the median library size keyed by
            modality (only the modalities that scale by it).
        """
        batch_effect, libsize = self.compute_decoding_reference(component, batch_size)
        modality_names = sorted(batch_effect.keys())
        n_obs = batch_effect[modality_names[0]].shape[0]
        rows = np.concatenate(
            [
                np.asarray(batch_effect[name]).reshape(n_obs, -1)
                for name in modality_names
            ],
            axis=1,
        )
        _, first_index, counts = np.unique(
            rows, axis=0, return_index=True, return_counts=True
        )
        reference_batch = {
            f"{name}_{Constants.TENSOR_NAME_BATCH}": tf.gather(
                batch_effect[name], first_index, axis=0
            )
            for name in modality_names
        }
        return reference_batch, counts / counts.sum(), libsize

    def compute_differential_attribution_target_batch(
        self,
        batch: Mapping[str, tf.Tensor],
        component: str,
        modality: str,
        z_dict: Mapping[str, tf.Tensor],
        libsize: Optional[Mapping[str, float]] = None,
        weights: Optional[np.ndarray] = None,
    ) -> tf.Tensor:
        """Decode the expected expression using the provided ``z`` dict.

        Parameters
        ----------
        batch : Mapping[str, tf.Tensor]
            A batch used for conditional inputs and batch effects (see
            ``compute_reference_batch``). Its modality matrices are only
            needed for the library size when ``libsize`` is not given.

        component : str
            Name of the component whose modality is being decoded.

        modality : str
            Name of the modality being decoded.

        z_dict : Mapping[str, tf.Tensor]
            Component-keyed ``z`` tensors. A single row is used for every
            row of ``batch``.

        libsize : Mapping[str, float], optional
            library size every row is decoded at, keyed by modality.
            Defaults to None: computed from the matrices in ``batch``.

        weights : np.ndarray, optional
            weight of each row of ``batch``. When given, the weighted
            mean over the rows is returned. Defaults to None.

        Returns
        -------
        tf.Tensor
            Mean of the generative distribution, shape ``(batch_size,
            n_features)``, or ``(1, n_features)`` with ``weights``.

        """
        n_rows = int(next(iter(batch.values())).shape[0])
        z_dict = {
            name: tf.repeat(z, n_rows, axis=0) if z.shape[0] == 1 else z
            for name, z in z_dict.items()
        }
        hier_outputs = self.model.hierarchical_encode(batch, z_dict, training=False)
        z_hat = hier_outputs[Constants.MODEL_OUTPUTS_Z_HAT]
        decode_outputs = self.model.decode(
            batch,
            z_hat,
            components=[component],
            training=False,
            libsize=self.constant_libsize(libsize, n_rows),
        )
        x_parameters = decode_outputs[Constants.MODEL_OUTPUTS_X_PARAMS].get(
            f"{component}_{modality}_{Constants.MODEL_OUTPUTS_X_PARAMS}"
        )
        dist_x_z_name = self.model.components.get(component).distribution_names.get(
            modality
        )
        dist_x_z_class = ReflectionHandler.get_class_by_name(
            dist_x_z_name, "distributions", "Distribution"
        )
        dist_x_z = dist_x_z_class.from_parameterizer_output(x_parameters)
        mean = dist_x_z.mean()
        if weights is None:
            return mean
        weights_tensor = tf.constant(weights.reshape(-1, 1), dtype=mean.dtype)
        return tf.reduce_sum(weights_tensor * mean, axis=0, keepdims=True)

    def compute_path_integrated_gradient(
        self,
        reference_batch: Mapping[str, tf.Tensor],
        weights: np.ndarray,
        libsize: Optional[Mapping[str, float]],
        component: str,
        modality: str,
        z_baseline: Mapping[str, tf.Tensor],
        delta_z: Mapping[str, tf.Tensor],
        with_respect_to: List[str],
        attributed_component: str,
        feature_indices: tf.Tensor,
        n_steps: int = 32,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Integrated gradient of the selected features with respect to
        one component, summed over its latent dimensions (left Riemann
        sum over ``n_steps`` points of the straight path from
        ``z_baseline`` to ``z_baseline + delta_z``).

        Only the sum over the latent dimensions is reported, and
        ``sum_k df/dz_k * delta_z_k`` is the derivative of ``f`` along
        ``delta_z``: one forward-mode Jacobian-vector product with
        ``delta_z`` as tangent gives it for every feature at once. The
        points of the path are decoded together (stacked as rows of one
        batch, at most ``batch_size`` rows per pass), each against every
        row of ``reference_batch``, weighted by ``weights``.

        Parameters
        ----------
        reference_batch : Mapping[str, tf.Tensor]
            decoding inputs (see ``compute_reference_batch``).

        weights : np.ndarray
            weight of each row of ``reference_batch``.

        libsize : Mapping[str, float], optional
            library size every row is decoded at, keyed by modality.

        component : str
            component whose modality is decoded.

        modality : str
            decoded modality.

        z_baseline : Mapping[str, tf.Tensor]
            component-keyed baseline ``z`` (one row each).

        delta_z : Mapping[str, tf.Tensor]
            change of ``z`` along the path for each component of
            ``with_respect_to`` (one row each).

        with_respect_to : List[str]
            components that move along the path.

        attributed_component : str
            the component of ``with_respect_to`` attributed.

        feature_indices : tf.Tensor
            indices of the attributed features in the modality.

        n_steps : int, optional
            number of Riemann-sum steps. Defaults to 32.

        batch_size : int, optional
            maximum rows decoded in one pass. Defaults to 128.

        Returns
        -------
        np.ndarray
            attribution of each selected feature, shape
            ``(n_selected_features,)``. Zero when the decoded modality
            doesn't depend on ``attributed_component``.
        """
        n_reference = int(next(iter(reference_batch.values())).shape[0])
        weights_tensor = tf.constant(
            np.asarray(weights).reshape(1, n_reference, 1), dtype=tf.float32
        )
        steps_per_pass = max(1, batch_size // n_reference)
        alphas = np.arange(n_steps, dtype=np.float32) / float(n_steps)
        total = tf.zeros((int(feature_indices.shape[0]),), dtype=tf.float32)
        for start in range(0, n_steps, steps_per_pass):
            alpha_chunk = alphas[start : start + steps_per_pass]
            n_chunk = len(alpha_chunk)
            n_rows = n_chunk * n_reference
            # rows are step-major: every reference row for each step
            alpha_rows = tf.constant(np.repeat(alpha_chunk, n_reference).reshape(-1, 1))
            batch = {
                key: tf.concat([value] * n_chunk, axis=0)
                for key, value in reference_batch.items()
            }
            z_dict = {
                name: (
                    z_baseline[name] + alpha_rows * delta_z[name]
                    if name in with_respect_to
                    else tf.repeat(z_baseline[name], n_rows, axis=0)
                )
                for name in z_baseline.keys()
            }
            tangent = tf.repeat(delta_z[attributed_component], n_rows, axis=0)
            with tf.autodiff.ForwardAccumulator(
                primals=z_dict[attributed_component], tangents=tangent
            ) as accumulator:
                mean = self.compute_differential_attribution_target_batch(
                    batch, component, modality, z_dict, libsize
                )
            jvp = accumulator.jvp(mean)
            if jvp is None:
                # the decoded modality doesn't depend on this component
                continue
            jvp = tf.gather(jvp, feature_indices, axis=-1)
            jvp = tf.reshape(jvp, (n_chunk, n_reference, -1))
            total += tf.reduce_sum(weights_tensor * jvp, axis=(0, 1))
        return (total / float(n_steps)).numpy()

    def compute_differential_attribution(
        self,
        deg: pd.DataFrame,
        component: str,
        modality: str,
        group_a_index: Union[pd.Index, Sequence[str]],
        group_b_index: Union[pd.Index, Sequence[str]],
        with_respect_to: List[str],
        batch_size: int = 128,
        n_steps: int = 32,
    ) -> Optional[pd.DataFrame]:
        """Compute per-component attributions for a DEG table.

        Parameters
        ----------
        deg : pd.DataFrame
            DEG table whose index contains feature names. Only features
            present in ``mdata.mod[modality].var_names`` are attributed.

        component : str
            Component that generates ``modality``.

        modality : str
            Modality of the DEGs.

        group_a_index : Union[pd.Index, Sequence[str]]
            Cells defining the target (case) group.

        group_b_index : Union[pd.Index, Sequence[str]]
            Cells defining the baseline (control/reference) group.

        with_respect_to : List[str]
            Component names whose latent changes should be attributed.

        batch_size : int, optional
            Encoder batch size. Defaults to 128.

        n_steps : int, optional
            Number of Riemann-sum steps for Integrated Gradients. Defaults
            to 32.

        Returns
        -------
        Optional[pd.DataFrame]
            Augmented DEG table with per-component attribution columns:
            ``Delta``, ``attr_<comp>``, ``abs_attr_<comp>``,
            ``contrib_<comp>`` and ``abs_contrib_<comp>`` (the latter two are
            omitted when ``with_respect_to`` contains a single component).
            Returns ``None`` when no DEG features overlap with the modality.

        """
        if not with_respect_to:
            raise ValueError("with_respect_to must contain at least one component.")

        invalid_components = set(with_respect_to).difference(
            self.model.components.keys()
        )
        if invalid_components:
            raise ValueError(
                f"Unknown components in with_respect_to: {sorted(invalid_components)}"
            )

        modality_obj = self.mdata.mod.get(modality)
        if modality_obj is None:
            raise ValueError(f"Modality '{modality}' not found in mdata.")

        valid_features = modality_obj.var_names.intersection(deg.index)
        if len(valid_features) == 0:
            warnings.warn(
                f"No DEG features overlap with {modality} var names for component {component}; skipping.",
                UserWarning,
            )
            return None

        deg = deg.loc[valid_features].copy()

        # Provide a log-fold-change column for visualization if absent.
        if "LogFC" not in deg.columns:
            if "Mean(A)" in deg.columns and "Mean(B)" in deg.columns:
                deg["LogFC"] = np.log1p(deg["Mean(A)"]) - np.log1p(deg["Mean(B)"])

        # The decoder expects the full modality feature dimension, so we keep
        # all features and select the DEG subset from the decoder output.
        feature_indices = modality_obj.var_names.get_indexer(valid_features)
        if np.any(feature_indices < 0):
            missing = valid_features[feature_indices < 0].tolist()
            raise ValueError(f"DEG features not found in modality: {missing}")
        feature_indices = tf.constant(feature_indices, dtype=tf.int32)

        z_baseline = self.compute_group_latent_mean(
            group_b_index, batch_size=batch_size
        )
        z_target = self.compute_group_latent_mean(group_a_index, batch_size=batch_size)

        # decode at every distinct batch effect (weighted average) and the
        # median library size of all cells, as the differential analyses
        reference_batch, weights, libsize = self.compute_reference_batch(
            component, batch_size
        )

        delta_z = {
            comp_name: z_target[comp_name] - z_baseline[comp_name]
            for comp_name in with_respect_to
        }

        # Compute full prediction at baseline and target (deterministic).
        z_dict_baseline = {name: z_baseline[name] for name in z_baseline.keys()}
        z_dict_target = {
            name: (z_target[name] if name in with_respect_to else z_baseline[name])
            for name in z_baseline.keys()
        }

        f_baseline = tf.gather(
            self.compute_differential_attribution_target_batch(
                reference_batch, component, modality, z_dict_baseline, libsize, weights
            ),
            feature_indices,
            axis=-1,
        )
        f_target = tf.gather(
            self.compute_differential_attribution_target_batch(
                reference_batch, component, modality, z_dict_target, libsize, weights
            ),
            feature_indices,
            axis=-1,
        )

        attributions = {
            comp_name: self.compute_path_integrated_gradient(
                reference_batch=reference_batch,
                weights=weights,
                libsize=libsize,
                component=component,
                modality=modality,
                z_baseline=z_baseline,
                delta_z=delta_z,
                with_respect_to=with_respect_to,
                attributed_component=comp_name,
                feature_indices=feature_indices,
                n_steps=n_steps,
                batch_size=batch_size,
            )
            for comp_name in with_respect_to
        }

        # Sum attributions per component.
        attr_columns = dict()
        abs_attr_columns = dict()
        for comp_name in with_respect_to:
            comp_attr = attributions[comp_name]
            attr_columns[f"attr_{comp_name}"] = comp_attr
            abs_attr_columns[f"abs_attr_{comp_name}"] = np.abs(comp_attr)

        delta = (f_target - f_baseline)[0].numpy()

        result = deg.copy()
        result["Delta"] = delta
        result["Expected(A)"] = f_target[0].numpy()
        result["Expected(B)"] = f_baseline[0].numpy()
        for comp_name in with_respect_to:
            result[f"attr_{comp_name}"] = attr_columns[f"attr_{comp_name}"]
            result[f"abs_attr_{comp_name}"] = abs_attr_columns[f"abs_attr_{comp_name}"]

        if len(with_respect_to) == 1:
            # With a single attributed component the normalized contributions
            # would be trivially +/-1, so report only raw attributions.
            return result

        signed_sum = np.sum(list(attr_columns.values()), axis=0)
        abs_sum = np.sum(list(abs_attr_columns.values()), axis=0)

        # Guard against division by zero on a per-gene basis. When the total
        # signed or absolute attribution is essentially zero, the normalized
        # contribution is reported as zero rather than NaN.
        signed_sum = np.where(np.abs(signed_sum) < 1e-12, 0.0, signed_sum)
        abs_sum = np.where(abs_sum < 1e-12, 0.0, abs_sum)

        for comp_name in with_respect_to:
            signed_denom = np.where(np.abs(signed_sum) < 1e-12, 1.0, signed_sum)
            abs_denom = np.where(abs_sum < 1e-12, 1.0, abs_sum)
            result[f"contrib_{comp_name}"] = np.where(
                np.abs(signed_sum) < 1e-12,
                0.0,
                attr_columns[f"attr_{comp_name}"] / signed_denom,
            )
            result[f"abs_contrib_{comp_name}"] = np.where(
                abs_sum < 1e-12,
                0.0,
                abs_attr_columns[f"abs_attr_{comp_name}"] / abs_denom,
            )

        return result

    def from_deg_file(
        self,
        deg_file: str,
        component: str,
        modality: str,
        group_a_index: Union[pd.Index, Sequence[str]],
        group_b_index: Union[pd.Index, Sequence[str]],
        with_respect_to: List[str],
        min_num_degs: int = 0,
        batch_size: int = 128,
        n_steps: int = 32,
    ) -> Optional[pd.DataFrame]:
        """Load a DEG file, keep its significant DEGs, and compute
        attributions.

        The DEGs are the features the differential analysis marked
        ``Significant`` (its K threshold, either direction; see
        ``DifferentialAnalysis.mark_significant``).

        Parameters
        ----------
        deg_file : str
            Path to a DEG result file.

        component : str
            Component that generates ``modality``.

        modality : str
            Modality of the DEGs.

        group_a_index : Union[pd.Index, Sequence[str]]
            Cells defining the target (case) group.

        group_b_index : Union[pd.Index, Sequence[str]]
            Cells defining the baseline (control/reference) group.

        with_respect_to : List[str]
            Component names whose latent changes should be attributed.

        min_num_degs : int, optional
            Minimum number of DEGs required to compute attributions.
            Defaults to 0.

        batch_size : int, optional
            Encoder batch size. Defaults to 128.

        n_steps : int, optional
            Number of Riemann-sum steps. Defaults to 32.

        Returns
        -------
        Optional[pd.DataFrame]
            Filtered and attributed DEG table, or ``None`` if the table has
            no ``Significant`` column, too few significant DEGs, or no
            features overlap with the modality.

        """
        deg = pd.read_csv(deg_file, sep=None, engine="python", index_col=0)
        if Constants.DIFFERENTIAL_ANALYSIS_SIGNIFICANT_COLUMN not in deg.columns:
            print(
                f"Skipping differential attribution for {component}/{modality}: "
                f"{deg_file} has no "
                f"{Constants.DIFFERENTIAL_ANALYSIS_SIGNIFICANT_COLUMN} column "
                "(rerun the differential analysis)"
            )
            return None
        deg = self.keep_significant(deg)
        if len(deg) < min_num_degs:
            print(
                f"Skipping differential attribution for {component}/{modality}: "
                f"only {len(deg)} DEGs (min_num_degs={min_num_degs})"
            )
            return None
        return self.compute_differential_attribution(
            deg=deg,
            component=component,
            modality=modality,
            group_a_index=group_a_index,
            group_b_index=group_b_index,
            with_respect_to=with_respect_to,
            batch_size=batch_size,
            n_steps=n_steps,
        )
