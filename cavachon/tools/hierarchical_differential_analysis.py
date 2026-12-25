# pyright: reportMissingImports=false, reportMissingModuleSource=false, reportUnknownParameterType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false, reportAny=false, reportDeprecated=false, reportUnusedVariable=false, reportMissingTypeArgument=false

from collections.abc import Mapping
from itertools import combinations

import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm import tqdm

from cavachon.environment.constants import Constants
from cavachon.tools.differential_analysis import DifferentialAnalysis


class HierarchicalDifferentialAnalysis(DifferentialAnalysis):
    """Differential analysis with hierarchy-safe latent substitution."""

    def _normalize_donor_components(
        self, donor_components: list[str] | None, component: str
    ) -> list[str]:
        if donor_components is None:
            return [component]

        seen: set[str] = set()
        result: list[str] = []
        for name in donor_components:
            if name not in seen:
                seen.add(name)
                result.append(name)

        if not result:
            raise ValueError("donor_components must not be empty.")

        valid = set(self.model.components.keys())
        unknown = seen - valid
        if unknown:
            raise ValueError(
                f"Unknown donor component(s): {sorted(unknown)}. "
                f"Valid components: {sorted(valid)}"
            )

        return result

    def donor_z_pools(
        self,
        donor_index: pd.Index,
        donor_components: list[str],
        batch_size: int = 128,
    ) -> dict[str, np.ndarray]:
        """z of every donor cell for each component of
        ``donor_components``, in the order of ``donor_index``, taken from
        the cached z of every cell (``compute_cell_z``).

        Parameters
        ----------
        donor_index : pd.Index
            the donor cells.
        donor_components : list[str]
            components whose z is substituted.
        batch_size : int, optional
            batch size of the pass that fills the cache. Default ``128``.

        Returns
        -------
        dict[str, np.ndarray]
            (n_donor_cells, n_latent_dims) z for each donor component.
        """
        cell_z = self.compute_cell_z(batch_size)
        positions = self.cell_positions(donor_index)
        return {
            name: tf.gather(cell_z[name], positions, axis=0).numpy()
            for name in donor_components
        }

    def substituted_cell_latents(
        self,
        positions: np.ndarray,
        donor_z_pools: dict[str, np.ndarray],
        batch_size: int = 128,
        rng: np.random.Generator | None = None,
    ) -> dict[str, tf.Tensor]:
        """z_hat of the cells at ``positions`` with the z of the donor
        components replaced by that of random donor cells.

        Each cell keeps its cached z (``compute_cell_z``) for the other
        components; one donor cell, drawn with ``rng`` (in chunks of
        ``batch_size`` cells), gives the z of every donor component, and
        ``hierarchical_encode`` gives the z_hat of the result. It only
        reads the latents, so no data is loaded.

        Parameters
        ----------
        positions : np.ndarray
            rows of the recipient cells in ``self.mdata``.
        donor_z_pools : dict[str, np.ndarray]
            z of the donor cells for each donor component (see
            ``donor_z_pools``).
        batch_size : int, optional
            cells encoded at a time. Default ``128``.
        rng : np.random.Generator | None, optional
            generator of the donor draws. Default: a fresh unseeded one.

        Returns
        -------
        dict[str, tf.Tensor]
            (len(positions), n_latent_dims) z_hat of each component.
        """
        rng = rng if rng is not None else np.random.default_rng()
        cell_z = self.compute_cell_z(batch_size)
        n_donors = len(next(iter(donor_z_pools.values())))
        latents: dict[str, list[tf.Tensor]] = {}
        for start in range(0, len(positions), batch_size):
            batch_positions = positions[start : start + batch_size]
            indices = rng.choice(n_donors, size=len(batch_positions), replace=True)
            z = {
                name: tf.gather(values, batch_positions, axis=0)
                for name, values in cell_z.items()
            }
            for name, pool in donor_z_pools.items():
                z[name] = tf.constant(pool[indices], dtype=tf.float32)
            z_hat = self.model.hierarchical_encode({}, z, training=False)[
                Constants.MODEL_OUTPUTS_Z_HAT
            ]
            for name, value in z_hat.items():
                latents.setdefault(name, []).append(value)
        return {name: tf.concat(values, axis=0) for name, values in latents.items()}

    def between_groups(
        self,
        donor_group: str,
        recipient_group: str,
        component: str,
        modality: str,
        use_cluster: str,
        z_sampling_size: int = 10,
        x_sampling_size: int | None = None,
        seed: int | None = DifferentialAnalysis.DEFAULT_SEED,
        batch_size: int = 128,
        donor_components: list[str] | None = None,
        desc: str = "",
        sort_output: bool = True,
        significance_threshold: float = DifferentialAnalysis.SIGNIFICANCE_THRESHOLD,
    ) -> pd.DataFrame:
        """Compute differential expression between donor and recipient groups.

        Performs latent substitution: samples ``z`` from the donor group for each
        component in ``donor_components``, substitutes them into recipient-cell
        encodings, and compares the resulting decoded expression against the
        unmodified recipient expression.

        Parameters
        ----------
        donor_group : str
            Label (in ``obs[use_cluster]``) of the group from which latent
            representations are drawn. Labels are compared as strings, so
            ``"1"`` selects an integer-coded cluster ``1``.
        recipient_group : str
            Label (in ``obs[use_cluster]``) of the group whose cells provide
            recipient encodings and baseline expression.
        component : str
            **DEG target**: model component whose output distribution is decoded and
            compared. Controls distribution lookup and ``model.decode(components=
            [component], ...)``. NOT the donor selection unless also listed in
            ``donor_components``.
        modality : str
            **DEG target modality**: omics layer within ``component`` whose mean
            expression is compared (e.g. ``"RNA"``).
        use_cluster : str
            Column in ``mdata[modality].obs`` containing the group labels.
        z_sampling_size : int, optional
            Monte-Carlo sampling rounds. Default ``10``.
        x_sampling_size : int | None, optional
            Recipient cells drawn (with replacement) per round. Defaults to
            ``None``: as many as the recipient group has.
        seed : int | None, optional
            seed of the generator every draw of the intervention uses
            (recipient cells, donor cells, batch effects); the same seed
            gives the same result. The global NumPy state is not touched.
            Default ``42``; ``None`` for an unseeded run.
        batch_size : int, optional
            Batch size for encoding and decoding. Default ``128``.
        donor_components : list[str] | None, optional
            Names of model components whose ``z`` latent vectors are replaced by
            samples drawn from the donor group. Duplicates are removed preserving
            order. Defaults to ``[component]`` when ``None``, reproducing the
            original single-component substitution behaviour.

            Controls **which latent dimensions are swapped**; independent of the
            DEG decode target (``component`` / ``modality``).

        sort_output : bool, optional
            Sort the result by the larger of the Bayesian factors
            ``K(A>B|Z)`` and ``K(B>A|Z)`` in descending order (see
            ``DifferentialAnalysis.bayes_factor_strength``). Default ``True``.
        significance_threshold : float, optional
            A feature is marked ``Significant`` when ``K(A>B|Z)`` or
            ``K(B>A|Z)`` reaches it (see
            ``DifferentialAnalysis.mark_significant``). Default ``3.2``.

        Returns
        -------
        pd.DataFrame
            One row per feature of ``modality``. In each of the
            ``z_sampling_size`` rounds, ``x_sampling_size`` recipient cells
            are drawn; every drawn cell is decoded twice: **A** with the
            ``z`` of ``donor_components`` replaced by the ``z`` of a random
            donor cell, and **B** unchanged. Both decodes of a cell use
            one batch effect, drawn at random from all cells, and the
            median library size of all cells (see
            ``DifferentialAnalysis.compute_decoding_reference``), so A and
            B differ only in the substituted latent. Over these
            (round, cell) pairs:

            - ``Mean(A)`` / ``Mean(B)``: mean of the decoded means of A /
              B, i.e. the expected expression of the recipient group with
              / without the donor's latent;
            - ``P(A>B|Z)``: fraction of pairs in which A > B (the same
              cell and batch effect, so the comparison is paired);
              ``P(B>A|Z)`` likewise.
              Ties count for neither, so they may sum to less than 1;
            - ``K(A>B|Z)``: log Bayes factor
              ``log(P(A>B|Z) + 1e-7) - log(1 - P(A>B|Z) + 1e-7)``, natural
              log; ``|K| >= 3.2`` is the usual significance threshold.
              ``K(B>A|Z)`` likewise;
            - ``Significant``: ``K(A>B|Z)`` or ``K(B>A|Z)`` reaches
              ``significance_threshold``;
            - ``MeanDelta(Substituted-Original)``: ``Mean(A) - Mean(B)``.

            Then the intervention: ``InterventionType``, ``DonorGroup``,
            ``RecipientGroup``, ``SamplingStrategy``, ``DonorComponents``
            (comma-separated sorted component names); and the parameters of
            the run, as in ``DifferentialAnalysis.between_two_groups``:
            ``Component``, ``Modality``, ``UseCluster``,
            ``ZSamplingSize``, ``XSamplingSize`` (the number actually
            drawn), ``RandomSeed``, ``SignificanceThreshold`` and
            ``Libsize``. The
            parameters let a table read back from disk be matched to the
            analysis that produced it.

        Raises
        ------
        ValueError
            If groups are unknown/empty or ``donor_components`` contains unknown
            names or resolves to an empty list.
        """
        # labels are compared as strings: integer-coded clusters match the
        # string labels of a config (as in the DEG single-pair mode)
        donor_group, recipient_group = str(donor_group), str(recipient_group)
        obs = self.mdata[modality].obs
        group_labels = self.group_labels(obs, use_cluster)
        if hasattr(obs[use_cluster], "cat"):
            available_groups = obs[use_cluster].cat.categories.astype(str)
        else:
            available_groups = pd.Index(group_labels.dropna().unique())

        if donor_group not in available_groups:
            raise ValueError(f"Unknown donor group: {donor_group}")
        if recipient_group not in available_groups:
            raise ValueError(f"Unknown recipient group: {recipient_group}")

        # one generator for every draw of this intervention (the global
        # NumPy state is left untouched); seed=None draws fresh entropy
        rng = np.random.default_rng(seed)

        normalized_donor_components = self._normalize_donor_components(
            donor_components, component
        )

        recipient_index = obs.index[group_labels == recipient_group]

        if len(recipient_index) == 0:
            raise ValueError(f"Recipient group '{recipient_group}' is empty.")
        if x_sampling_size is None:
            x_sampling_size = len(recipient_index)

        donor_index = obs.index[group_labels == donor_group]
        if len(donor_index) == 0:
            raise ValueError(f"Donor group '{donor_group}' is empty.")
        # every cell is encoded once and cached for the instance
        # (compute_cell_latents); with training=False a cell always gets
        # the same z and z_hat, so the comparisons gather their rows
        donor_z_pools = self.donor_z_pools(
            donor_index, normalized_donor_components, batch_size
        )
        cell_latents = self.compute_cell_latents(batch_size)

        batch_effect, libsize = self.compute_decoding_reference(component, batch_size)

        x_means_substituted_list: list[np.ndarray] = []
        x_means_original_list: list[np.ndarray] = []
        for _ in tqdm(range(z_sampling_size), desc=desc, leave=False):
            # the same draws, in the same order, as encoding the sampled
            # cells: recipient cells, batch effects, then donor cells
            positions = self.sample_cell_positions(
                recipient_index, x_sampling_size=x_sampling_size, rng=rng
            )
            # both decodes of a recipient cell use one batch effect
            batch_index = self.sample_batch_index(batch_effect, x_sampling_size, rng)
            substituted = self.substituted_cell_latents(
                positions, donor_z_pools, batch_size=batch_size, rng=rng
            )

            x_means_substituted_list.append(
                self.decode_x_means(
                    substituted,
                    np.arange(len(positions)),
                    component=component,
                    modality=modality,
                    batch_effect=batch_effect,
                    batch_index=batch_index,
                    batch_size=batch_size,
                    libsize=libsize,
                )
            )
            x_means_original_list.append(
                self.decode_x_means(
                    cell_latents,
                    positions,
                    component=component,
                    modality=modality,
                    batch_effect=batch_effect,
                    batch_index=batch_index,
                    batch_size=batch_size,
                    libsize=libsize,
                )
            )

        x_means_substituted = np.vstack(x_means_substituted_list)
        x_means_original = np.vstack(x_means_original_list)
        var_index = self.mdata.mod[modality].var.index

        result = self.compute_bayesian_factor(
            x_means_substituted, x_means_original, var_index
        )
        self.mark_significant(result, significance_threshold)
        result["MeanDelta(Substituted-Original)"] = (
            result["Mean(A)"] - result["Mean(B)"]
        )
        result["InterventionType"] = "donor_pool_z_substitution"
        result[Constants.HIERARCHICAL_DIFFERENTIAL_ANALYSIS_DONOR_GROUP_COLUMN] = (
            donor_group
        )
        result[Constants.HIERARCHICAL_DIFFERENTIAL_ANALYSIS_RECIPIENT_GROUP_COLUMN] = (
            recipient_group
        )
        result["SamplingStrategy"] = "donor_pool"
        result["DonorComponents"] = ",".join(sorted(normalized_donor_components))
        self.record_run_parameters(
            result,
            component=component,
            modality=modality,
            use_cluster=use_cluster,
            z_sampling_size=z_sampling_size,
            x_sampling_size=x_sampling_size,
            seed=seed,
            significance_threshold=significance_threshold,
            libsize=libsize.get(modality),
        )

        if sort_output:
            result = self.sort_by_bayes_factor(result)

        return result

    def across_clusters_pairwise(  # type: ignore[override]  # deliberately different parameters (donor substitution), not a drop-in for the base method
        self,
        component: str,
        modality: str,
        use_cluster: str,
        donor_components: list[str] | None = None,
        z_sampling_size: int = 10,
        x_sampling_size: int | None = None,
        seed: int | None = DifferentialAnalysis.DEFAULT_SEED,
        batch_size: int = 128,
        sort_output: bool = True,
        significance_threshold: float = DifferentialAnalysis.SIGNIFICANCE_THRESHOLD,
    ) -> Mapping[str, pd.DataFrame]:
        """Perform counterfactual intervention between every pair of clusters.

        For each unordered pair of clusters (A, B), runs two interventions:
        ``A -> B`` (substitute A's z into B) and ``B -> A`` (substitute B's
        z into A), using ``between_groups``. The ``donor_components``
        parameter controls which model components' z latent vectors are
        substituted.

        Parameters
        ----------
        component : str
            DEG target: model component whose output distribution is decoded.
        modality : str
            DEG target modality within ``component``.
        use_cluster : str
            Column in ``mdata[modality].obs`` containing cluster labels.
        donor_components : list[str] | None, optional
            Model components whose z vectors are replaced by donor samples.
            Defaults to ``[component]``.
        z_sampling_size : int, optional
            Monte-Carlo sampling rounds per intervention. Default ``10``.
        x_sampling_size : int | None, optional
            Recipient cells drawn per round. Defaults to ``None``: the
            recipient cluster's size.
        seed : int | None, optional
            seed of the sampling, applied at the start of every
            intervention (see ``between_groups``). Default ``42``;
            ``None`` for an unseeded run.
        batch_size : int, optional
            Batch size for encoding/decoding. Default ``128``.

        sort_output : bool, optional
            Sort each result by the larger of the Bayesian factors
            ``K(A>B|Z)`` and ``K(B>A|Z)`` in descending order. Default ``True``.
        significance_threshold : float, optional
            K above which a feature is marked ``Significant``. Default ``3.2``.

        Returns
        -------
        Mapping[str, pd.DataFrame]
            Keys are ``"ClusterA->ClusterB"`` and ``"ClusterB->ClusterA"``.
            Values are Bayesian-factor tables with intervention metadata
            (same columns as ``between_groups``).
        """
        obs = self.mdata[modality].obs
        # cells without a label (NaN) are left out of every intervention
        unique_clusters = obs[use_cluster].dropna().unique()
        results = {}

        for cluster_a, cluster_b in tqdm(
            combinations(unique_clusters, r=2),
            desc="Across clusters pairwise",
        ):
            for donor, recipient in ((cluster_a, cluster_b), (cluster_b, cluster_a)):
                key = f"{donor}->{recipient}"
                results[key] = self.between_groups(
                    donor_group=donor,
                    recipient_group=recipient,
                    component=component,
                    modality=modality,
                    use_cluster=use_cluster,
                    donor_components=donor_components,
                    z_sampling_size=z_sampling_size,
                    x_sampling_size=x_sampling_size,
                    seed=seed,
                    batch_size=batch_size,
                    desc=key,
                    sort_output=sort_output,
                    significance_threshold=significance_threshold,
                )

        return results
