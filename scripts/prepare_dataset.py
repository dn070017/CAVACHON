"""Select the informative ATAC peaks and RNA genes of a paired dataset.

One rule for SNARE-seq, SHARE-seq and 10x Multiome; the design is in
``scripts/PREPARE_DATASET.md``. Per modality:

1. filter: features open / detected in too few cells (and, for ATAC,
   peaks on non-standard contigs) are always removed; the other
   filters are optional;
2. rank: ATAC peaks by their variance across unsupervised clusters
   (pseudobulk, ArchR-style) or by binomial deviance; RNA genes by
   scanpy's seurat_v3;
3. choose N (cross-modal clusters): each modality gets fixed anchor
   clusters from a standard embedding (ATAC: LSI of the most-detected
   peaks; RNA: PCA of 2,000 seurat_v3 genes). Every candidate size of
   one modality is scored by the balanced kNN purity of its embedding
   against the *other* modality's anchor clusters; the smallest size
   reaching ``--retain`` x the best score is kept.

Cell-type labels are never used for a choice; kNN purity against
``--label`` is only reported. Cells are not filtered and the outputs
keep raw counts.

Usage:
    pixi run --frozen python scripts/prepare_dataset.py \\
        --rna sample_data/Glue/share-seq/Ma-2020-RNA.h5ad \\
        --atac sample_data/Glue/share-seq/Ma-2020-ATAC.h5ad \\
        --batch-key batch

    # 10x: TFs split into their own modality (all of them, unfiltered)
    pixi run --frozen python scripts/prepare_dataset.py \\
        --rna sample_data/Glue/10x-multiome/10x-Multiome-Pbmc10k-RNA.h5ad \\
        --atac sample_data/Glue/10x-multiome/10x-Multiome-Pbmc10k-ATAC.h5ad \\
        --tf sample_data/Glue/10x-multiome/10x-Multiome-Pbmc10k-TF.h5ad
"""

import argparse
import json
import os
import re
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


class Log:
    """Timestamped progress messages."""

    START = time.time()

    @classmethod
    def info(cls, message: str) -> None:
        print(f"[{time.time() - cls.START:7.1f}s] {message}", flush=True)


class FeatureFilter:
    """Hard filters; records why each feature was removed."""

    CANONICAL_CONTIG = re.compile(r"^chr([0-9]+|X|Y)$")
    MITO = re.compile(r"^mt-", re.IGNORECASE)
    RIBO = re.compile(r"^rp[sl]\d", re.IGNORECASE)
    SEX_HB = re.compile(r"^(xist|tsix|hb[ab]-?.*)$", re.IGNORECASE)

    def __init__(self, min_cells: int = 20, min_fraction: float = 0.001):
        self.min_cells = min_cells
        self.min_fraction = min_fraction

    def min_detected(self, n_cells: int) -> int:
        """The detection threshold: max(min_cells, min_fraction of cells)."""
        return int(max(self.min_cells, np.ceil(self.min_fraction * n_cells)))

    @staticmethod
    def detection(X: sp.csr_matrix) -> np.ndarray:
        """Number of cells in which each feature is nonzero."""
        return np.asarray((X > 0).sum(axis=0)).ravel()

    @staticmethod
    def mark(reason: np.ndarray, mask: np.ndarray, label: str) -> None:
        """Record ``label`` for the features in ``mask`` not yet removed."""
        reason[mask & (reason == "")] = label

    @classmethod
    def peak_contigs(cls, adata: ad.AnnData) -> pd.Series:
        """Contig of every peak: ``var['chrom']`` or the name before ':'."""
        if "chrom" in adata.var:
            return adata.var["chrom"].astype(str)
        return pd.Series(adata.var_names.str.split(":").str[0], index=adata.var_names)

    @staticmethod
    def read_bed(path: str) -> pd.DataFrame:
        """The first three columns of a BED file."""
        bed = pd.read_csv(path, sep="\t", header=None, comment="#", usecols=[0, 1, 2])
        bed.columns = ["chrom", "start", "end"]
        return bed

    @classmethod
    def blacklisted(cls, adata: ad.AnnData, bed_path: str) -> np.ndarray:
        """Peaks overlapping any blacklist region."""
        bed = cls.read_bed(bed_path)
        contig = cls.peak_contigs(adata).values
        coords = adata.var_names.str.extract(r":(\d+)-(\d+)$").astype(float).values
        hit = np.zeros(adata.n_vars, dtype=bool)
        for chrom, regions in bed.groupby("chrom"):
            idx = np.where(contig == chrom)[0]
            if len(idx) == 0:
                continue
            by_start = np.argsort(regions["start"].values)
            starts = regions["start"].values[by_start]
            max_end = np.maximum.accumulate(regions["end"].values[by_start])
            # the last region starting before the peak's end overlaps the
            # peak if any region up to it ends after the peak's start
            pos = np.searchsorted(starts, coords[idx, 1], side="left") - 1
            ok = pos >= 0
            hit[idx[ok]] = max_end[pos[ok]] > coords[idx[ok], 0]
        return hit

    def filter_peaks(
        self,
        adata: ad.AnnData,
        X: sp.csr_matrix,
        blacklist: Optional[str] = None,
        max_detection: Optional[float] = None,
    ) -> np.ndarray:
        """Removal reason for every peak ('' = kept)."""
        detected = self.detection(X)
        reason = np.full(adata.n_vars, "", dtype=object)
        contig = self.peak_contigs(adata)
        self.mark(reason, ~contig.str.match(self.CANONICAL_CONTIG).values, "contig")
        self.mark(reason, detected < self.min_detected(adata.n_obs), "min_cells")
        if blacklist:
            self.mark(reason, self.blacklisted(adata, blacklist), "blacklist")
        if max_detection is not None:
            self.mark(reason, detected / adata.n_obs > max_detection, "max_detection")
        return reason

    def filter_genes(
        self,
        adata: ad.AnnData,
        X: sp.csr_matrix,
        drop_mito: bool = False,
        drop_ribo: bool = False,
        drop_sex_hb: bool = False,
    ) -> np.ndarray:
        """Removal reason for every gene ('' = kept)."""
        detected = self.detection(X)
        names = adata.var_names
        reason = np.full(adata.n_vars, "", dtype=object)
        self.mark(reason, detected < self.min_detected(adata.n_obs), "min_cells")
        if drop_mito:
            self.mark(reason, names.str.match(self.MITO), "mito")
        if drop_ribo:
            self.mark(reason, names.str.match(self.RIBO), "ribo")
        if drop_sex_hb:
            self.mark(reason, names.str.match(self.SEX_HB), "sex_hb")
        return reason


class Embedder:
    """TF-IDF/LSI (ATAC) or log-normalized PCA (RNA) embeddings, with a
    batch correction when a batch vector is given."""

    def __init__(self, n_components: int = 50, seed: int = 0):
        self.n_components = n_components
        self.seed = seed
        try:
            import harmonypy  # noqa: F401

            self.batch_method = "harmony"
        except ImportError:
            self.batch_method = "center"

    @staticmethod
    def binarize(X: sp.csr_matrix) -> sp.csr_matrix:
        """0/1 copy of a sparse matrix."""
        B = X.astype(np.float32, copy=True)
        B.data[:] = 1.0
        return B

    @staticmethod
    def tfidf(B: sp.csr_matrix) -> sp.csr_matrix:
        """log(1 + TF * IDF * 1e4) of a 0/1 matrix; IDF on these cells."""
        depth = np.asarray(B.sum(axis=1)).ravel()
        depth[depth == 0] = 1
        idf = np.log1p(B.shape[0] / (np.asarray(B.sum(axis=0)).ravel() + 1))
        T = (sp.diags(1 / depth) @ B @ sp.diags(idf)).tocsr() * 1e4
        T.data = np.log1p(T.data)
        return T

    def lsi(self, X: sp.csr_matrix) -> Tuple[np.ndarray, float]:
        """LSI of the 0/1 matrix, component 1 dropped; and the absolute
        correlation of component 1 with each cell's depth."""
        B = self.binarize(X)
        U, S, _ = randomized_svd(
            self.tfidf(B), n_components=self.n_components + 1, random_state=self.seed
        )
        E = U * S
        depth = np.asarray(B.sum(axis=1)).ravel()
        c1 = float(abs(np.corrcoef(E[:, 0], depth)[0, 1]))
        return E[:, 1:], c1

    def pca(self, X: sp.csr_matrix) -> np.ndarray:
        """PCA of normalize_total(1e4) + log1p."""
        a = ad.AnnData(X.astype(np.float32, copy=True))
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        n = min(self.n_components, a.n_vars - 1, a.n_obs - 1)
        sc.pp.pca(a, n_comps=n, random_state=self.seed)
        return a.obsm["X_pca"]

    def correct(self, E: np.ndarray, batch: Optional[np.ndarray]) -> np.ndarray:
        """Harmony if installed, otherwise per-batch mean centering."""
        if batch is None:
            return E
        if self.batch_method == "harmony":
            import harmonypy

            meta = pd.DataFrame({"batch": batch})
            ho = harmonypy.run_harmony(E, meta, ["batch"], random_state=self.seed)
            Z = np.asarray(ho.Z_corr)
            return Z.T if Z.shape[0] != E.shape[0] else Z
        E = E.copy()
        for b in np.unique(batch):
            m = batch == b
            E[m] -= E[m].mean(axis=0)
        return E

    @staticmethod
    def unit_rows(E: np.ndarray) -> np.ndarray:
        """Each cell scaled to unit length."""
        return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)

    def embed(
        self, X: sp.csr_matrix, modality: str, batch: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Optional[float]]:
        """The embedding used for clustering and kNN comparisons."""
        if modality == "atac":
            E, c1 = self.lsi(X)
            return self.unit_rows(self.correct(E, batch)), c1
        return self.correct(self.pca(X), batch), None


class Clusterer:
    """Unsupervised clusters: Leiden (30-50 clusters) if installed,
    otherwise k-means."""

    def __init__(self, n_clusters: int = 40, seed: int = 0):
        self.n_clusters = n_clusters
        self.seed = seed
        self.description = ""

    def leiden(self, E: np.ndarray) -> np.ndarray:
        """Leiden with the resolution searched for 30-50 clusters."""
        a = ad.AnnData(np.zeros((E.shape[0], 1), dtype=np.float32))
        a.obsm["X_emb"] = E
        sc.pp.neighbors(a, n_neighbors=15, use_rep="X_emb", random_state=self.seed)
        lo, hi = 0.1, 5.0
        for _ in range(12):
            res = (lo + hi) / 2
            sc.tl.leiden(a, resolution=res, random_state=self.seed, key_added="c")
            labels = a.obs["c"].astype(int).values
            k = len(np.unique(labels))
            if 30 <= k <= 50:
                break
            lo, hi = (res, hi) if k < 30 else (lo, res)
        self.description = f"leiden (resolution {res:.3f}, {k} clusters)"
        return labels

    def fit(self, E: np.ndarray) -> np.ndarray:
        try:
            import leidenalg  # noqa: F401

            return self.leiden(E)
        except ImportError:
            km = MiniBatchKMeans(
                n_clusters=self.n_clusters, random_state=self.seed, n_init=5,
                batch_size=4096,
            )
            self.description = f"k-means ({self.n_clusters} clusters)"
            return km.fit_predict(E)


class PeakRanker:
    """Peak scores: variance across unsupervised clusters, or binomial
    deviance. The clusters (LSI of the most-detected peaks) are also the
    ATAC anchor clusters."""

    def __init__(
        self,
        embedder: Embedder,
        clusterer: Clusterer,
        method: str = "cluster-variance",
        n_initial: int = 50_000,
        min_cluster_size: int = 20,
    ):
        self.embedder = embedder
        self.clusterer = clusterer
        self.method = method
        self.n_initial = n_initial
        self.min_cluster_size = min_cluster_size
        self.info: Dict[str, object] = {}

    def anchor(
        self, X: sp.csr_matrix, kept: np.ndarray, batch: Optional[np.ndarray]
    ) -> np.ndarray:
        """Clusters of the LSI of the ``n_initial`` most-detected peaks."""
        detected = FeatureFilter.detection(X)
        kept_idx = np.where(kept)[0]
        initial = kept_idx[np.argsort(-detected[kept_idx])[: self.n_initial]]
        E, _ = self.embedder.embed(X[:, np.sort(initial)], "atac", batch)
        labels = self.clusterer.fit(E)
        self.info.update(
            n_initial_peaks=int(len(initial)), clustering=self.clusterer.description
        )
        return labels

    def cluster_variance(
        self, X: sp.csr_matrix, kept: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        """Variance across clusters of log(1 + CPM) of the clusters' 0/1
        pseudobulk."""
        kept_idx = np.where(kept)[0]
        use = np.where(np.bincount(labels) >= self.min_cluster_size)[0]
        self.info["n_clusters_used"] = int(len(use))
        onehot = sp.csr_matrix(
            (np.ones(len(labels), dtype=np.float32), (labels, np.arange(len(labels)))),
            shape=(labels.max() + 1, len(labels)),
        )[use]
        bulk = np.asarray((onehot @ Embedder.binarize(X[:, kept_idx])).todense())
        cpm = bulk / bulk.sum(axis=1, keepdims=True) * 1e6
        score = np.full(X.shape[1], np.nan)
        score[kept_idx] = np.log1p(cpm).var(axis=0)
        return score

    @staticmethod
    def deviance(X: sp.csr_matrix, kept: np.ndarray) -> np.ndarray:
        """Binomial deviance (Townes et al. 2019) of each 0/1 peak against
        a constant rate scaled by each cell's number of open peaks."""
        B = Embedder.binarize(X).tocsc()
        n = np.asarray(B.sum(axis=1)).ravel().astype(np.float64)
        n_total = n.sum()
        pi = np.asarray(B.sum(axis=0)).ravel() / n_total
        score = np.full(B.shape[1], np.nan)
        for j in np.where(kept)[0]:
            rows = B.indices[B.indptr[j] : B.indptr[j + 1]]
            p, nc = pi[j], n[rows]
            rest = nc - 1.0
            with np.errstate(divide="ignore", invalid="ignore"):
                open_terms = np.log(1.0 / (nc * p)) + np.where(
                    rest > 0, rest * np.log(rest / (nc * (1 - p))), 0.0
                )
            closed = -np.log1p(-p) * (n_total - nc.sum())
            score[j] = 2 * (closed + open_terms.sum())
        return score

    def score(
        self, X: sp.csr_matrix, kept: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        """Score of every peak (NaN for removed peaks); higher = better."""
        self.info["method"] = self.method
        if self.method == "deviance":
            return self.deviance(X, kept)
        return self.cluster_variance(X, kept, labels)


class GeneRanker:
    """seurat_v3 highly variable genes on raw counts (batch-aware)."""

    def __init__(self, batch_key: Optional[str] = None):
        self.batch_key = batch_key

    def top(self, adata: ad.AnnData, kept: np.ndarray, n_top: int) -> pd.DataFrame:
        """seurat_v3 statistics of the kept genes, selecting ``n_top``."""
        sub = adata[:, kept].copy()
        sc.pp.highly_variable_genes(
            sub, flavor="seurat_v3", n_top_genes=min(n_top, sub.n_vars),
            batch_key=self.batch_key,
        )
        return sub.var


class FeatureCountSelector:
    """Sweep of feature counts scored against the other modality's anchor
    clusters; label purity reported only."""

    def __init__(
        self,
        embedder: Embedder,
        anchor: np.ndarray,
        k: int = 15,
        retain: float = 0.98,
        cap: Optional[int] = None,
        label: Optional[np.ndarray] = None,
    ):
        self.embedder = embedder
        self.anchor = anchor
        self.k = k
        self.retain = retain
        self.cap = cap
        self.label = label

    def neighbours(self, E: np.ndarray) -> np.ndarray:
        """Indices of each cell's k nearest neighbours (self excluded)."""
        nn = NearestNeighbors(n_neighbors=self.k + 1).fit(E)
        return nn.kneighbors(E, return_distance=False)[:, 1:]

    def purity(self, idx: np.ndarray, groups: Optional[np.ndarray]) -> Tuple[float, float]:
        """kNN purity against ``groups`` and its mean over groups."""
        if groups is None:
            return np.nan, np.nan
        same = (groups[idx] == groups[:, None]).mean(axis=1)
        balanced = np.mean([same[groups == g].mean() for g in np.unique(groups)])
        return float(same.mean()), float(balanced)

    def grid(self, base: Sequence[int], n_kept: int) -> List[int]:
        """Grid sizes up to the cap; all kept features if within the cap."""
        limit = n_kept if self.cap is None else min(n_kept, self.cap)
        sizes = {n for n in base if n <= limit}
        sizes.add(limit)
        return sorted(sizes)

    def sweep(
        self,
        modality: str,
        X: sp.csr_matrix,
        columns_for: Dict[int, np.ndarray],
        batch: Optional[np.ndarray],
    ) -> Tuple[pd.DataFrame, int]:
        """Cross-modal score and label purity of every size; the chosen
        size."""
        rows = []
        for n, cols in columns_for.items():
            Xs = X[:, np.sort(cols)]
            E, c1 = self.embedder.embed(Xs, modality, batch)
            idx = self.neighbours(E)
            cm, cm_bal = self.purity(idx, self.anchor)
            p, bp = self.purity(idx, self.label)
            nz = np.diff(Xs.tocsr().indptr)
            rows.append(dict(
                n_features=int(n), cross_modal_purity=cm,
                cross_modal_balanced=cm_bal, purity=p, balanced_purity=bp,
                median_features_per_cell=float(np.median(nz)),
                median_counts_per_cell=float(np.median(np.asarray(Xs.sum(axis=1)).ravel())),
                lsi1_depth_corr=c1,
            ))
            Log.info(
                f"  N={n:>7d}  cross-modal={cm_bal:.3f}  "
                f"(reported: purity={p:.3f} balanced={bp:.3f})"
            )
        table = pd.DataFrame(rows).sort_values("n_features").reset_index(drop=True)
        return table, self.choose(table)

    def choose(self, table: pd.DataFrame) -> int:
        """Smallest size reaching ``retain`` x the best balanced
        cross-modal purity."""
        best = table["cross_modal_balanced"].max()
        ok = table[table["cross_modal_balanced"] >= self.retain * best]
        return int(ok["n_features"].min())


class ModalityState:
    """What one modality carries between the stages of the run."""

    def __init__(self, name: str, adata: ad.AnnData, X: sp.csr_matrix, stem: str):
        self.name = name
        self.adata = adata
        self.X = X
        self.stem = stem
        self.reason: np.ndarray = np.array([])
        self.anchor: np.ndarray = np.array([])
        self.columns_for: Dict[int, np.ndarray] = {}
        self.feature_table: Optional[pd.DataFrame] = None
        self.settings: Dict[str, object] = {}
        self.extra_for: Dict[int, pd.DataFrame] = {}


class DatasetPreparer:
    """Runs filtering, ranking and the size sweep for one dataset."""

    ATAC_GRID = [10_000, 25_000, 50_000, 75_000, 100_000, 150_000, 200_000]
    RNA_GRID = [1_000, 2_000, 3_000, 5_000, 8_000, 10_000, 15_000]
    RNA_ANCHOR_GENES = 2_000

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.embedder = Embedder(n_components=args.n_components, seed=args.seed)
        self.clusterer = Clusterer(n_clusters=args.n_clusters, seed=args.seed)
        self.filter = FeatureFilter(min_cells=args.min_cells, min_fraction=args.min_fraction)

    # ------------------------------------------------------------ helpers
    def batch_of(self, adata: ad.AnnData) -> Optional[np.ndarray]:
        """The batch vector, if ``--batch-key`` is given."""
        if self.args.batch_key is None:
            return None
        if self.args.batch_key not in adata.obs:
            raise KeyError(f"batch key '{self.args.batch_key}' is not a column of obs")
        return adata.obs[self.args.batch_key].astype(str).values

    def label_of(self, adata: ad.AnnData) -> Optional[np.ndarray]:
        """The labels used only for the reported purity."""
        if self.args.label in adata.obs:
            return adata.obs[self.args.label].astype(str).values
        return None

    @staticmethod
    def matrix(adata: ad.AnnData) -> sp.csr_matrix:
        X = adata.X if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
        return X.tocsr()

    @staticmethod
    def read_tf_list(path: str) -> List[str]:
        """TF names from an h5ad (its var_names) or a text file."""
        if path.endswith(".h5ad"):
            return list(ad.read_h5ad(path, backed="r").var_names)
        with open(path) as handle:
            return [line.strip() for line in handle if line.strip()]

    def common_settings(self, state: ModalityState, batch) -> Dict[str, object]:
        a = self.args
        return dict(
            n_after_filters=int((state.reason == "").sum()),
            min_detected_cells=self.filter.min_detected(state.adata.n_obs),
            size_rule="cross-modal clusters", retain=a.retain, k=a.k,
            n_components=a.n_components, batch_key=a.batch_key,
            batch_method=self.embedder.batch_method if batch is not None else None,
            seed=a.seed,
        )

    # ---------------------------------------------------- stage 1: ATAC
    def stage_atac(self, path: str) -> ModalityState:
        """Load, filter, anchor clusters and rank the peaks."""
        a = self.args
        Log.info(f"ATAC: {path}")
        adata = ad.read_h5ad(path)
        state = ModalityState("atac", adata, self.matrix(adata), os.path.splitext(path)[0])
        batch = self.batch_of(adata)
        state.reason = self.filter.filter_peaks(
            adata, state.X, a.blacklist, a.max_peak_detection
        )
        kept = state.reason == ""
        Log.info(
            f"  {adata.n_vars} peaks, kept {kept.sum()} "
            f"({pd.Series(state.reason[~kept]).value_counts().to_dict()})"
        )
        ranker = PeakRanker(
            self.embedder, self.clusterer, method=a.atac_method,
            n_initial=a.n_initial_peaks,
        )
        state.anchor = ranker.anchor(state.X, kept, batch)
        score = ranker.score(state.X, kept, state.anchor)
        kept_idx = np.where(kept)[0]
        order = kept_idx[np.argsort(-score[kept_idx], kind="stable")]
        rank = np.full(adata.n_vars, np.nan)
        rank[order] = np.arange(1, len(order) + 1)
        grid = FeatureCountSelector(self.embedder, state.anchor, cap=a.max_peaks).grid(
            self.ATAC_GRID, len(order)
        )
        state.columns_for = {n: order[:n] for n in grid}
        state.feature_table = pd.DataFrame(
            {
                "detection_rate": FeatureFilter.detection(state.X) / adata.n_obs,
                "filter_reason": state.reason,
                "peak_score": score,
                "peak_rank": rank,
            },
            index=adata.var_names,
        )
        state.settings = dict(
            modality="atac", method=a.atac_method, ranking=ranker.info,
            anchor=f"LSI of the {ranker.info['n_initial_peaks']} most-detected peaks, "
            f"{self.clusterer.description}",
            blacklist=a.blacklist, max_peak_detection=a.max_peak_detection,
            cap=a.max_peaks, **self.common_settings(state, batch),
        )
        Log.info(f"  ranked by {a.atac_method}; anchor: {state.settings['anchor']}")
        return state

    # ----------------------------------------------------- stage 1: RNA
    def split_tf(self, adata: ad.AnnData, stem: str) -> Tuple[ad.AnnData, str]:
        """Write the TF modality (all TFs, unfiltered); RNA without TFs."""
        tfs = set(self.read_tf_list(self.args.tf))
        is_tf = adata.var_names.isin(tfs)
        tf_data = adata[:, is_tf].copy()
        tf_data.uns["feature_selection"] = json.dumps(
            {"modality": "tf", "source": self.args.tf, "n": int(is_tf.sum()),
             "note": "all TFs, no filtering or ranking"}
        )
        tf_data.write_h5ad(f"{stem}-TF-Selected.h5ad")
        Log.info(f"  TF split: wrote {stem}-TF-Selected.h5ad ({is_tf.sum()} TFs)")
        return adata[:, ~is_tf].copy(), f"{stem}-WO-TF"

    def stage_rna(self, path: str) -> ModalityState:
        """Load, split TFs, filter, anchor clusters and seurat_v3 per size."""
        a = self.args
        Log.info(f"RNA: {path}")
        adata = ad.read_h5ad(path)
        stem = os.path.splitext(path)[0]
        if a.tf:
            adata, stem = self.split_tf(adata, stem)
        state = ModalityState("rna", adata, self.matrix(adata), stem)
        batch = self.batch_of(adata)
        state.reason = self.filter.filter_genes(
            adata, state.X, a.drop_mito, a.drop_ribo, a.drop_sex_hb
        )
        kept = state.reason == ""
        kept_idx = np.where(kept)[0]
        Log.info(
            f"  {adata.n_vars} genes, kept {kept.sum()} "
            f"({pd.Series(state.reason[~kept]).value_counts().to_dict()})"
        )
        ranker = GeneRanker(batch_key=a.batch_key)
        # seurat_v3 per size (as scanpy selects it): every size is what
        # select_features.py would give for that count
        grid = FeatureCountSelector(self.embedder, None, cap=a.max_genes).grid(
            self.RNA_GRID, len(kept_idx)
        )
        for n in sorted(set(grid) | {self.RNA_ANCHOR_GENES}):
            if n >= len(kept_idx):
                cols, var = kept_idx, None
            else:
                var = ranker.top(adata, kept, n)
                cols = kept_idx[var["highly_variable"].values]
            if n in grid:
                state.columns_for[n] = cols
                state.extra_for[n] = var
            if n == self.RNA_ANCHOR_GENES:
                E, _ = self.embedder.embed(state.X[:, np.sort(cols)], "rna", batch)
                state.anchor = self.clusterer.fit(E)
        state.feature_table = pd.DataFrame(
            {
                "detection_rate": FeatureFilter.detection(state.X) / adata.n_obs,
                "filter_reason": state.reason,
            },
            index=adata.var_names,
        )
        state.settings = dict(
            modality="rna", method="seurat_v3",
            anchor=f"PCA of {self.RNA_ANCHOR_GENES} seurat_v3 genes, "
            f"{self.clusterer.description}",
            drop_mito=a.drop_mito, drop_ribo=a.drop_ribo, drop_sex_hb=a.drop_sex_hb,
            tf_split=a.tf, cap=a.max_genes, **self.common_settings(state, batch),
        )
        Log.info(f"  anchor: {state.settings['anchor']}")
        return state

    # ------------------------------------------------- stage 2: sweep
    def sweep(self, state: ModalityState, other: ModalityState) -> None:
        """Choose the size of ``state`` against ``other``'s anchor, write."""
        a = self.args
        Log.info(f"{state.name.upper()}: sweep against the {other.name.upper()} anchor clusters")
        selector = FeatureCountSelector(
            self.embedder, other.anchor, k=a.k, retain=a.retain,
            label=self.label_of(state.adata),
        )
        table, chosen = selector.sweep(
            state.name, state.X, state.columns_for, self.batch_of(state.adata)
        )
        columns = state.columns_for[chosen]
        ft = state.feature_table
        ft["selected"] = np.isin(np.arange(state.adata.n_vars), columns)
        var = state.extra_for.get(chosen)
        if var is not None:
            for col in ["highly_variable_rank", "variances_norm", "highly_variable_nbatches"]:
                if col in var:
                    ft[col] = np.nan
                    ft.loc[var.index, col] = var[col].values
        state.settings.update(chosen_n=int(len(columns)), sweep=table.to_dict(orient="list"))
        Log.info(f"  chosen N = {len(columns)}")
        table.to_csv(f"{state.stem}-feature-selection.csv", index=False)
        self.plot(table, len(columns), f"{state.name.upper()} features", f"{state.stem}-feature-selection.png")
        self.write(state, columns)

    @staticmethod
    def plot(table: pd.DataFrame, chosen: int, title: str, path: str) -> None:
        """Cross-modal score and label purity against the feature count."""
        fig, ax = plt.subplots(figsize=(6, 4))
        x = table["n_features"]
        ax.plot(x, table["cross_modal_balanced"], "o-", label="cross-modal balanced purity (rule)")
        ax.plot(x, table["balanced_purity"], "^--", label="label balanced purity (reported)")
        ax.plot(x, table["purity"], "s--", label="label purity (reported)")
        ax.axvline(chosen, color="grey", ls=":", label=f"chosen N = {chosen}")
        ax.set_xscale("log")
        ax.set_xlabel("number of features (log)")
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    @staticmethod
    def write(state: ModalityState, columns: np.ndarray) -> None:
        """``{stem}-Selected.h5ad`` (raw counts, selected features) and the
        full feature table."""
        out = state.adata[:, np.sort(columns)].copy()
        ft = state.feature_table
        for col in ft.columns:
            out.var[col] = ft.loc[out.var_names, col].values
        # one JSON string: the settings hold None / NaN values, which h5ad
        # cannot store in a nested mapping
        out.uns["feature_selection"] = json.dumps(state.settings, default=str)
        out.write_h5ad(f"{state.stem}-Selected.h5ad")
        ft.to_csv(f"{state.stem}-feature-table.csv.gz")
        Log.info(f"  wrote {state.stem}-Selected.h5ad: {out.n_obs} cells x {out.n_vars} features")

    # -------------------------------------------------------------- run
    def run(self) -> None:
        r = ad.read_h5ad(self.args.rna, backed="r").obs_names
        t = ad.read_h5ad(self.args.atac, backed="r").obs_names
        if not r.equals(t):
            raise ValueError("obs_names of the RNA and ATAC inputs differ")
        atac = self.stage_atac(self.args.atac)
        rna = self.stage_rna(self.args.rna)
        if self.args.skip_atac_output:
            # the ATAC anchor clusters are still built, for the RNA sweep
            Log.info("ATAC: --skip-atac-output, the ATAC outputs are not written")
        else:
            self.sweep(atac, rna)
        self.sweep(rna, atac)

    @classmethod
    def parser(cls) -> argparse.ArgumentParser:
        p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
        p.add_argument("--rna", required=True, help="raw RNA h5ad")
        p.add_argument("--atac", required=True, help="raw ATAC h5ad")
        p.add_argument("--batch-key", default=None, help="obs column of the batches")
        p.add_argument("--label", default="cell_type", help="obs column for the reported purity")
        p.add_argument("--tf", default=None, help="TF list: an h5ad (var_names) or a text file")
        p.add_argument("--min-cells", type=int, default=20)
        p.add_argument("--min-fraction", type=float, default=0.001)
        p.add_argument("--blacklist", default=None, help="BED of ATAC regions to drop")
        p.add_argument("--max-peak-detection", type=float, default=None,
                       help="drop peaks open in more than this fraction of cells")
        p.add_argument("--drop-mito", action="store_true")
        p.add_argument("--drop-ribo", action="store_true")
        p.add_argument("--drop-sex-hb", action="store_true")
        p.add_argument("--atac-method", choices=["cluster-variance", "deviance"],
                       default="cluster-variance")
        p.add_argument("--n-initial-peaks", type=int, default=50_000)
        p.add_argument("--n-clusters", type=int, default=40, help="k-means fallback")
        p.add_argument("--max-peaks", type=int, default=150_000)
        p.add_argument("--max-genes", type=int, default=10_000)
        p.add_argument("--retain", type=float, default=0.98)
        p.add_argument("--k", type=int, default=15)
        p.add_argument("--n-components", type=int, default=50)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument(
            "--skip-atac-output", action="store_true",
            help="write only the RNA (and TF) outputs; the ATAC anchor "
            "clusters are still built for the RNA sweep, and an existing "
            "<atac stem>-Selected.h5ad is left as is",
        )
        return p

    @classmethod
    def main(cls, argv: Optional[Sequence[str]] = None) -> None:
        cls(cls.parser().parse_args(argv)).run()


if __name__ == "__main__":
    DatasetPreparer.main()
