import warnings
from typing import Any, List, Literal, Optional

from pydantic import field_validator, model_validator

from cavachon.config.base import BaseConfigModel, TensorflowCompatibleStr


class AnalysisGenericConfig(BaseConfigModel):
    """Generic analysis config referencing modality and component."""

    modality: TensorflowCompatibleStr = ""
    component: TensorflowCompatibleStr = ""


class AnalysisClusteringConfig(AnalysisGenericConfig):
    """Clustering analysis configuration.

    Extends ``AnalysisGenericConfig`` with ``use_rep`` and
    ``min_n_obs``.

    """

    use_rep: str = "z"
    min_n_obs: int = 36

    @field_validator("use_rep", mode="after")
    @classmethod
    def _validate_use_rep(cls, v: str) -> str:
        if v not in ("z", "z_hat"):
            raise ValueError("use_rep should be one of 'z' or 'z_hat'")
        return v

    @field_validator("min_n_obs")
    @classmethod
    def _validate_min_n_obs(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"min_n_obs should be a positive integer, got {v}")
        return v


class AnalysisAttributionScoreConfig(AnalysisGenericConfig):
    """Attribution score analysis configuration."""

    with_respect_to: List[TensorflowCompatibleStr] = []
    use_cluster: str = ""


class AnalysisDifferentialAttributionConfig(AnalysisGenericConfig):
    """Differential attribution analysis configuration.

    Computes per-component Integrated-Gradients attributions for the
    DEGs produced by ``differential_analysis`` or
    ``hierarchical_differential_analysis``: the features those analyses
    marked significant (their ``significance_threshold`` on K).
    ``min_num_degs`` is the least number of them needed to run.

    """

    analysis_type: Literal["deg", "hdeg"] = "deg"
    with_respect_to: List[TensorflowCompatibleStr] = []
    use_cluster: str = ""
    min_num_degs: int = 10
    n_steps: int = 32
    recursive: bool = True

    @field_validator("n_steps")
    @classmethod
    def _validate_n_steps(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"n_steps should be a positive integer, got {v}")
        return v


class AnalysisVisualizeEmbeddingConfig(BaseConfigModel):
    """Embedding visualization configuration."""

    modality: TensorflowCompatibleStr = ""
    use_rep: TensorflowCompatibleStr = ""
    # required: an omitted field would skip the validator below
    embedding_method: str
    color_by: str = ""
    interactive: bool = False

    @field_validator("embedding_method")
    @classmethod
    def _validate_embedding_method(cls, v: str) -> str:
        if v not in ("pca", "umap", "tsne"):
            raise ValueError(
                "embedding_method should be one of 'pca', 'umap' or 'tsne'"
            )
        return v


class AnalysisDifferentialAnalysisConfig(AnalysisGenericConfig):
    """Differential expression analysis configuration.

    Two modes are supported based on whether ``group_a`` and ``group_b``
    are provided:

    - **Pairwise mode** (default): both ``group_a`` and ``group_b`` are
      empty. The workflow calls ``across_clusters_pairwise``, comparing
      every pair of clusters automatically.
    - **Single-pair mode**: both ``group_a`` and ``group_b`` are
      specified. The workflow calls ``between_two_groups`` for that one
      pair only.

    ``seed`` (default 42) makes the sampling reproducible; None for an
    unseeded run.

    """

    use_cluster: str = ""
    group_a: str = ""
    group_b: str = ""
    z_sampling_size: int = 5
    x_sampling_size: int = 1000
    seed: Optional[int] = 42
    significance_threshold: float = 3.2
    batch_size: int = 128
    keep_only_significant: bool = False
    sort_output: bool = True

    @model_validator(mode="after")
    def _default_use_cluster(self) -> "AnalysisDifferentialAnalysisConfig":
        if not self.use_cluster:
            self.use_cluster = f"cluster_{self.component}"
        return self


class AnalysisHierarchicalDifferentialAnalysisConfig(AnalysisGenericConfig):
    """Hierarchical differential expression analysis configuration.

    Two modes are supported based on whether ``donor_group`` and
    ``recipient_group`` are provided:

    - **Pairwise mode** (default): both ``donor_group`` and
      ``recipient_group`` are empty. The workflow calls
      ``across_clusters_pairwise``, running interventions between every
      pair of clusters automatically.
    - **Single-pair mode**: both ``donor_group`` and
      ``recipient_group`` are specified. The workflow calls
      ``between_groups`` for that one pair only.

    The sampling parameters match the differential analysis:
    ``z_sampling_size`` sampling rounds, ``x_sampling_size`` recipient
    cells drawn per round (None: as many as the recipient group has) and
    ``seed`` (default 42; None for an unseeded run), and so is
    ``significance_threshold``. ``n_samples`` is the
    deprecated name of ``z_sampling_size``.

    """

    use_cluster: str = ""
    donor_group: str = ""
    recipient_group: str = ""
    donor_components: Optional[List[TensorflowCompatibleStr]] = None
    z_sampling_size: int = 10
    x_sampling_size: Optional[int] = None
    seed: Optional[int] = 42
    significance_threshold: float = 3.2
    batch_size: int = 128
    sort_output: bool = True

    @model_validator(mode="before")
    @classmethod
    def _rename_n_samples(cls, data: Any) -> Any:
        if isinstance(data, dict) and "n_samples" in data:
            warnings.warn(
                "n_samples is deprecated; use z_sampling_size.",
                DeprecationWarning,
            )
            data = dict(data)
            n_samples = data.pop("n_samples")
            data.setdefault("z_sampling_size", n_samples)
        return data

    @model_validator(mode="after")
    def _default_use_cluster(
        self,
    ) -> "AnalysisHierarchicalDifferentialAnalysisConfig":
        if not self.use_cluster:
            self.use_cluster = f"cluster_{self.component}"
        return self


class AnalysisEnrichmentConfig(BaseConfigModel):
    """Gene-set enrichment analysis configuration.

    Runs ``gseapy.prerank`` on the full ranking in ``column`` of every
    DEG/HDEG table with at least ``min_num_degs`` features the
    differential analysis marked significant (either direction).
    Pathways with ``FDR q-val < 0.05`` are reported. ``n_jobs`` tables
    run at once, each in its own process.

    """

    analysis_type: Literal["deg", "hdeg"]
    gene_sets: str = "KEGG_2019_Mouse"
    organism: Optional[str] = "Mouse"
    column: str = "K(A>B|Z)"
    recursive: bool = True
    terms: Optional[List[str]] = None
    min_num_degs: int = 10
    permutation_num: int = 1000
    min_size: int = 15
    max_size: int = 500
    n_jobs: int = 1

    @field_validator("permutation_num", "min_size", "max_size", "n_jobs")
    @classmethod
    def _validate_positive_integer(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"value should be a positive integer, got {v}")
        return v

    @model_validator(mode="after")
    def _validate_gene_set_size(self) -> "AnalysisEnrichmentConfig":
        if self.min_size > self.max_size:
            raise ValueError(
                "min_size should not be greater than max_size for enrichment"
            )
        return self


class AnalysisConfig(BaseConfigModel):
    """Top-level analysis configuration."""

    clustering: List[AnalysisClusteringConfig] = []
    differential_analysis: List[AnalysisDifferentialAnalysisConfig] = []
    visualize_embedding: List[AnalysisVisualizeEmbeddingConfig] = []
    attribution_analysis: List[AnalysisAttributionScoreConfig] = []
    differential_attribution_analysis: List[AnalysisDifferentialAttributionConfig] = []
    hierarchical_differential_analysis: List[
        AnalysisHierarchicalDifferentialAnalysisConfig
    ] = []
    enrichment_analysis: List[AnalysisEnrichmentConfig] = []

    @field_validator(
        "clustering",
        "differential_analysis",
        "visualize_embedding",
        "attribution_analysis",
        "differential_attribution_analysis",
        "hierarchical_differential_analysis",
        "enrichment_analysis",
        mode="before",
    )
    @classmethod
    def _blank_list_is_empty(cls, v: Any) -> Any:
        # a key left blank in the YAML (`differential_analysis:`) is None;
        # treat it as "not configured", like []
        return [] if v is None else v

    @field_validator(
        "differential_analysis", "hierarchical_differential_analysis", mode="before"
    )
    @classmethod
    def _drop_blank_entries(cls, v: Any) -> Any:
        # a blank list item (`- ` or `- {}`) would otherwise run DEG/HDEG
        # with an empty modality and component; skip it instead
        if isinstance(v, list):
            return [entry for entry in v if entry not in (None, {})]
        return v

    @model_validator(mode="after")
    def _warn_truncated_enrichment_ranking(self) -> "AnalysisConfig":
        # enrichment ranks the whole DEG table; keep_only_significant
        # leaves only the significant features in it
        if not any(e.analysis_type == "deg" for e in self.enrichment_analysis):
            return self
        filtered = [
            f"{d.component}/{d.modality}/{d.use_cluster}"
            for d in self.differential_analysis
            if d.keep_only_significant
        ]
        if filtered:
            warnings.warn(
                "enrichment_analysis runs on DEG tables written with "
                f"keep_only_significant ({', '.join(filtered)}): prerank gets "
                "only the significant features instead of the full ranking, "
                "which biases the enrichment. Set keep_only_significant: false "
                "for DEG tables used for enrichment.",
                RuntimeWarning,
            )
        return self
