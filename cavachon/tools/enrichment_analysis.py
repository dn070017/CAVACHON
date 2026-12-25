from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
import warnings
from typing import Any, Dict, Iterator, List, Mapping, Optional, Union, cast

import gseapy
import pandas as pd
import plotly.offline
from gseapy.gsea import Prerank
from plotly.graph_objs._figure import Figure

from cavachon.environment.constants import Constants
from cavachon.tools.interactive_visualization import InteractiveVisualization
from cavachon.utils.dataframe_utils import (
    THRESHOLD_OPERATOR_SYMBOLS,
    ThresholdOperator,
    DataFrameUtils,
)


PathLike = Union[str, Path]


class EnrichmentAnalysis:
    """Enrichment analysis and visualization.

    Enrichment analysis is performed with ``gseapy.prerank`` on the full
    ranking of a DEG/HDEG table (e.g. its ``K(A>B|Z)`` column). Which
    features are significant is decided by the differential analysis
    (the table's ``Significant`` column); here it only decides whether a
    table has enough DEGs to be worth analysing (``min_num_degs``).
    Pathways are selected with ``FDR q-val < 0.05``.

    """

    # plotly.js shared by the html files of a directory run
    PLOTLY_JS_FILENAME = "plotly.min.js"

    # pathways selected for output and plots
    TERM_METRIC = "FDR q-val"
    TERM_THRESHOLD = 0.05
    TERM_THRESHOLD_OPERATOR: ThresholdOperator = "lt"

    def __init__(
        self,
        gene_sets: Union[str, Mapping[str, List[str]]] = "KEGG_2019_Mouse",
        organism: Optional[str] = "Mouse",
    ) -> None:
        """Constructor for EnrichmentAnalysis.

        Parameters
        ----------
        gene_sets: Union[str, Mapping], optional
            Enrichr library name or gene-set mapping. Defaults to the
            ``"KEGG_2019_Mouse"`` library used in the README example.

        organism: str, optional
            Organism used when ``gene_sets`` is an Enrichr library name.
            Defaults to ``"Mouse"``.
        """
        self.gene_sets = gene_sets
        self.organism = organism
        self.library: Optional[Mapping[str, List[str]]] = None

    @staticmethod
    def get_library(
        name: str, organism: Optional[str] = None
    ) -> Mapping[str, List[str]]:
        """Retrieve a gene-set library from Enrichr.

        Parameters
        ----------
        name: str
            Name of the Enrichr gene-set library, such as
            ``"KEGG_2019_Mouse"``.

        organism: str, optional
            Organism used by Enrichr when retrieving the library. Defaults
            to None.

        Returns
        -------
        Mapping
            Mapping from gene-set names to gene collections.
        """
        if organism is None:
            return gseapy.get_library(name=name)
        return gseapy.get_library(name=name, organism=organism)

    def resolve_gene_sets(self) -> Mapping[str, List[str]]:
        """The gene sets as a mapping: ``gene_sets`` itself, or the
        Enrichr library it names, retrieved on the first call and cached
        for the instance (so a directory of tables downloads it once).

        Returns
        -------
        Mapping
            Mapping from gene-set names to gene collections.
        """
        if not isinstance(self.gene_sets, str):
            return self.gene_sets
        if self.library is None:
            self.library = self.get_library(name=self.gene_sets, organism=self.organism)
        return self.library

    def _run_prerank(
        self,
        prerank: Union[pd.Series, pd.DataFrame],
        gene_sets: Union[str, Mapping[str, List[str]]],
        outdir: Union[str, Path],
        **kwargs,
    ) -> Prerank:
        """Run preranked gene-set enrichment analysis.

        Parameters
        ----------
        prerank: Union[pd.Series, pd.DataFrame]
            Ranked gene statistics. A Series should use gene names as its
            index and statistics as its values.

        gene_sets: Union[str, Mapping]
            Gene-set library name, file path, or mapping accepted by
            ``gseapy.prerank``.

        outdir: Union[str, Path]
            Directory in which gseapy writes its analysis output.

        **kwargs
            Additional keyword arguments passed to ``gseapy.prerank``.

        Returns
        -------
        Prerank
            The completed gseapy prerank result.
        """
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        compatible_gene_sets = cast(Union[str, List[str], Dict[str, str]], gene_sets)
        return gseapy.prerank(
            rnk=prerank,
            gene_sets=compatible_gene_sets,
            outdir=str(outdir),
            **kwargs,
        )

    def _visualize(
        self,
        prerank_result: Prerank,
        outdir: Union[str, Path],
        terms: Optional[List[str]] = None,
        assets_dir: Optional[PathLike] = None,
    ) -> Dict[str, Figure]:
        """Create and save interactive enrichment visualizations.

        The method creates one ring plot for all significant terms and one
        enrichment-score plot for each requested term. HTML is used so the
        visualizations remain interactive and do not require a browser
        backend during analysis.

        Parameters
        ----------
        prerank_result: Prerank
            Output of :meth:`run` or ``gseapy.prerank``.

        outdir: Union[str, Path]
            Directory in which visualization files are written.

        terms: List[str], optional
            Terms for which enrichment-score plots are created. If None,
            all terms with ``FDR q-val < 0.05`` are used.

        assets_dir: Union[str, Path], optional
            Directory holding the plotly.js the html files load (written
            there if missing, see :meth:`write_plotly_js`). None embeds
            plotly.js in every file. Defaults to None.

        Returns
        -------
        Dict[str, Figure]
            Figures keyed by ``"ringplot"`` and ``"enrichment_score:<term>"``.
        """
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        include_plotlyjs: Union[bool, str] = True
        if assets_dir is not None:
            plotly_js = self.write_plotly_js(assets_dir)
            # relative, so the outputs can be moved together
            include_plotlyjs = Path(os.path.relpath(plotly_js, outdir)).as_posix()

        figures = {
            "ringplot": InteractiveVisualization.prerank_ringplot(
                prerank_result,
                metric=self.TERM_METRIC,
                threshold=self.TERM_THRESHOLD,
                filename=str(outdir / "enrichment_ringplot.html"),
                show=False,
                include_plotlyjs=include_plotlyjs,
            )
        }

        result_table = prerank_result.res2d
        if result_table is None:
            raise ValueError("The enrichment result does not contain a result table")
        raw_results = prerank_result.results
        if raw_results is None:
            raise ValueError("The enrichment result does not contain term results")
        results = cast(Dict[str, object], raw_results)

        if terms is None:
            selected_results = self.significant_terms(result_table)
            if "Term" in selected_results.columns:
                selected_terms = selected_results["Term"].astype(str).tolist()
            else:
                selected_terms = [str(term) for term in selected_results.index]
        else:
            selected_terms = terms

        for term in selected_terms:
            if term not in results:
                raise ValueError(f"Term is not present in enrichment results: {term}")
            figures[f"enrichment_score:{term}"] = (
                InteractiveVisualization.prerank_enrichment_score(
                    prerank_result,
                    term=term,
                    filename=str(
                        outdir / f"enrichment_score_{_safe_filename(term)}.html"
                    ),
                    show=False,
                    include_plotlyjs=include_plotlyjs,
                )
            )

        return figures

    @classmethod
    def write_plotly_js(cls, assets_dir: PathLike) -> Path:
        """Write plotly.js (the version this plotly embeds) to
        ``assets_dir`` once, for the html files to load instead of each
        embedding it.

        Written to a temporary file and renamed, so a file that exists
        is complete even with workers writing at once.

        Parameters
        ----------
        assets_dir: Union[str, Path]
            Directory to write ``plotly.min.js`` to.

        Returns
        -------
        Path
            Path of ``plotly.min.js``.
        """
        assets_path = Path(assets_dir)
        plotly_js = assets_path / cls.PLOTLY_JS_FILENAME
        if plotly_js.exists():
            return plotly_js
        assets_path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=assets_path, suffix=".tmp", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(plotly.offline.get_plotlyjs())
        os.replace(handle.name, plotly_js)
        return plotly_js

    def visualize(
        self,
        prerank_result: Prerank,
        outdir: Union[str, Path],
        terms: Optional[List[str]] = None,
        assets_dir: Optional[PathLike] = None,
    ) -> Dict[str, Figure]:
        """Create visualizations for a completed enrichment analysis."""
        return self._visualize(
            prerank_result=prerank_result,
            outdir=outdir,
            terms=terms,
            assets_dir=assets_dir,
        )

    @classmethod
    def significant_terms(cls, result_table: pd.DataFrame) -> pd.DataFrame:
        """Rows of a gseapy result table with ``FDR q-val < 0.05``."""
        if cls.TERM_METRIC not in result_table.columns:
            raise ValueError(f"Result table does not contain metric: {cls.TERM_METRIC}")
        return result_table.loc[
            DataFrameUtils.filter_by_threshold(
                cast(pd.Series, result_table[cls.TERM_METRIC]),
                cls.TERM_THRESHOLD,
                cls.TERM_THRESHOLD_OPERATOR,
            )
        ]

    @staticmethod
    def count_significant(deg_table: pd.DataFrame) -> Optional[int]:
        """Number of features the differential analysis marked
        significant (its ``Significant`` column), in either direction;
        None when the table has no such column."""
        column = Constants.DIFFERENTIAL_ANALYSIS_SIGNIFICANT_COLUMN
        if column not in deg_table.columns:
            return None
        significant = deg_table[column].astype(str).str.lower() == "true"
        return int(significant.sum())

    def run(
        self,
        deg_table: pd.DataFrame,
        column: str,
        outdir: Union[str, Path],
        terms: Optional[List[str]] = None,
        min_num_degs: int = 0,
        assets_dir: Optional[PathLike] = None,
        **kwargs,
    ) -> Optional[Prerank]:
        """Run enrichment analysis and create its visualizations.

        The full ranking in ``column`` is passed to ``gseapy.prerank``;
        pathways with ``FDR q-val < 0.05`` are written and plotted.

        Parameters
        ----------
        deg_table: pd.DataFrame
            Differential-expression result table. Gene names must be the
            index and ``column`` must contain the ranking statistics.

        column: str
            Column in ``deg_table`` used to rank genes.

        outdir: Union[str, Path]
            Directory for gseapy output and interactive visualizations.

        terms: List[str], optional
            Terms for which enrichment-score plots are created. If None,
            all terms with ``FDR q-val < 0.05`` are used.

        min_num_degs: int, optional
            Minimum number of significant features (the table's
            ``Significant`` column, set by the differential analysis,
            either direction) required to run the analysis; tables
            with fewer, or without the column, are skipped. 0 runs every
            table. Defaults to 0.

        assets_dir: Union[str, Path], optional
            Directory holding the plotly.js the html files load (see
            :meth:`write_plotly_js`). None embeds plotly.js in every
            file. Defaults to None.

        **kwargs
            Additional keyword arguments passed to ``gseapy.prerank``.

        Returns
        -------
        Optional[Prerank]
            The completed gseapy prerank result, or ``None`` if too few
            DEGs are present.

        Warns
        -----
        RuntimeWarning
            If every feature is marked significant: the table was probably
            filtered with ``keep_only_significant``, so the ranking given
            to prerank is truncated and the enrichment is biased.
        """
        if column not in deg_table.columns:
            raise ValueError(f"Column is not present in DEG table: {column}")

        prerank = deg_table[column].dropna()
        if prerank.empty:
            raise ValueError(f"Column contains no ranking values: {column}")

        output_path = Path(outdir)
        n_significant = self.count_significant(deg_table)
        if min_num_degs > 0 and n_significant is None:
            print(
                "Skipping enrichment: the table has no "
                f"{Constants.DIFFERENTIAL_ANALYSIS_SIGNIFICANT_COLUMN} column "
                "(rerun the differential analysis); "
                f"skipping output directory: {output_path}"
            )
            return None
        if n_significant is not None and n_significant < min_num_degs:
            print(
                f"Skipping enrichment: only {n_significant} DEGs "
                f"(min_num_degs={min_num_degs}); "
                f"skipping output directory: {output_path}"
            )
            return None
        if n_significant is not None and n_significant == len(deg_table):
            warnings.warn(
                "Every feature of the table is marked significant: it was "
                "probably filtered with keep_only_significant, so prerank "
                "gets a truncated ranking and the enrichment is biased. "
                f"Output directory: {output_path}",
                RuntimeWarning,
            )

        gene_sets = self.resolve_gene_sets()

        output_path = Path(outdir)
        with tempfile.TemporaryDirectory(prefix="enrichment-analysis-") as staging_dir:
            result = self._run_prerank(
                prerank=prerank,
                gene_sets=gene_sets,
                outdir=staging_dir,
                **kwargs,
            )
            result_table = result.res2d
            if result_table is None:
                raise ValueError(
                    "The enrichment result does not contain a result table"
                )
            significant_results = self.significant_terms(result_table)
            if significant_results.empty:
                operator_symbol = THRESHOLD_OPERATOR_SYMBOLS.get(
                    self.TERM_THRESHOLD_OPERATOR, self.TERM_THRESHOLD_OPERATOR
                )
                print(
                    f"No enrichment pathways passed {self.TERM_METRIC} "
                    f"{operator_symbol} {self.TERM_THRESHOLD}; "
                    f"skipping output directory: {output_path}"
                )
                return result

            # the tables of every analysis are tab-separated
            self.convert_csv_to_tsv(staging_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            shutil.copytree(staging_dir, output_path, dirs_exist_ok=True)

        self._visualize(
            prerank_result=result,
            outdir=output_path,
            terms=terms,
            assets_dir=assets_dir,
        )
        return result

    @staticmethod
    def convert_csv_to_tsv(directory: PathLike) -> None:
        """Rewrite every comma-separated ``*.csv`` table in ``directory``
        (and its subfolders), such as the gseapy prerank report, as a
        tab-separated ``*.tsv`` table with the same content, and remove
        the ``*.csv`` file."""
        for filename in sorted(Path(directory).rglob("*.csv")):
            table = pd.read_csv(filename)
            table.to_csv(filename.with_suffix(".tsv"), sep="\t", index=False)
            filename.unlink()

    @staticmethod
    def _read_table(filename: PathLike, column: str) -> Optional[pd.DataFrame]:
        """Read a candidate table if it contains usable ranking data."""
        table = pd.read_csv(filename, sep=None, engine="python", index_col=0)
        if column not in table.columns:
            return None

        ranking = cast(pd.Series, pd.to_numeric(table[column], errors="coerce"))
        if ranking.dropna().empty:
            return None

        table[column] = ranking
        return table

    @classmethod
    def find_deg_tables(
        cls,
        input_dir: PathLike,
        column: str = "K(A>B|Z)",
        recursive: bool = True,
    ) -> Iterator[tuple[Path, pd.DataFrame]]:
        """Yield DEG/HDEG tables containing usable ranking statistics.

        Parameters
        ----------
        input_dir: str or Path
            Directory containing DEG or HDEG output tables.

        column: str, optional
            Ranking column required for a table to be selected. Defaults to
            ``"K(A>B|Z)"``.

        recursive: bool, optional
            Search nested directories when True. Defaults to True.
        """
        input_path = Path(input_dir)
        if not input_path.is_dir():
            raise ValueError(f"Input directory does not exist: {input_path}")

        patterns = ("*.tsv", "*.csv", "*.txt")
        if recursive:
            files = sorted(
                path for pattern in patterns for path in input_path.rglob(pattern)
            )
        else:
            files = sorted(
                path for pattern in patterns for path in input_path.glob(pattern)
            )

        for filename in files:
            table = cls._read_table(filename, column)
            if table is not None:
                yield filename, table

    @staticmethod
    def _output_path(input_dir: Path, filename: Path) -> Path:
        """Build a stable, filesystem-safe output folder from the path of a
        table relative to ``input_dir``: the folders are kept, so tables in
        ``<component>/<modality>/`` get their outputs in the same folders."""
        relative = filename.relative_to(input_dir).with_suffix("")
        return Path(
            *(
                "".join(
                    character if character.isalnum() or character in "-_" else "_"
                    for character in part
                )
                for part in relative.parts
            )
        )

    def run_directory(
        self,
        input_dir: PathLike,
        outdir: Optional[PathLike] = None,
        column: str = "K(A>B|Z)",
        recursive: bool = True,
        terms: Optional[List[str]] = None,
        min_num_degs: int = 0,
        n_jobs: int = 1,
        assets_dir: Optional[PathLike] = None,
        **kwargs,
    ) -> Dict[Path, Optional[Prerank]]:
        """Run enrichment for every usable DEG/HDEG table in a directory.

        Each source table is passed to :meth:`run` and receives its own
        output subdirectory. Files without usable ranking statistics are
        skipped, allowing unrelated reports to share the input directory.

        With ``n_jobs > 1`` the tables run in that many worker processes
        (see :meth:`run_in_worker`). The library is retrieved once,
        before the workers start. The workers only write the outputs:
        the prerank results hold the running enrichment score of every
        term, so they are not sent back and every value of the returned
        mapping is None. Unless ``threads`` is given, the prerank of each
        worker uses its share of the CPU cores (``os.cpu_count() //
        n_workers``, at least 1).

        Parameters
        ----------
        n_jobs: int, optional
            number of worker processes. 1 runs the tables in this
            process and returns their results. Defaults to 1.

        assets_dir: Union[str, Path], optional
            Directory to write plotly.js to once; every html file loads
            it from there by a relative path, instead of embedding it
            (about 5 MB per file). Defaults to ``outdir / "assets"``.
        """
        if n_jobs < 1:
            raise ValueError(f"n_jobs should be a positive integer, got {n_jobs}")
        input_path = Path(input_dir)
        output_path = (
            Path(outdir) if outdir is not None else input_path / "enrichment_analysis"
        )

        tables = list(self.find_deg_tables(input_path, column, recursive))
        if not tables:
            message = (
                f"No DEG/HDEG tables with ranking column '{column}' found "
                f"in {input_path}"
            )
            raise ValueError(message)

        output_path.mkdir(parents=True, exist_ok=True)
        assets_path = (
            Path(assets_dir) if assets_dir is not None else output_path / "assets"
        )
        # before the workers start, so they find it written
        self.write_plotly_js(assets_path)
        results: Dict[Path, Optional[Prerank]] = {}
        if n_jobs == 1:
            for filename, table in tables:
                table_output = output_path / self._output_path(input_path, filename)
                results[filename] = self.run(
                    deg_table=table,
                    column=column,
                    outdir=table_output,
                    terms=terms,
                    min_num_degs=min_num_degs,
                    assets_dir=assets_path,
                    **kwargs,
                )
            return results

        gene_sets = self.resolve_gene_sets()
        n_workers = min(n_jobs, len(tables))
        # share the cores between the workers' prerank threads
        kwargs.setdefault("threads", max(1, (os.cpu_count() or 1) // n_workers))
        with ProcessPoolExecutor(
            max_workers=n_workers,
            # fork would copy a parent that runs TensorFlow threads
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            # the pool starts its workers in submit(), so they all start
            # in the worker environment
            with self.worker_environment():
                futures = {
                    executor.submit(
                        EnrichmentAnalysis.run_in_worker,
                        gene_sets=gene_sets,
                        deg_table=table,
                        column=column,
                        outdir=output_path / self._output_path(input_path, filename),
                        terms=terms,
                        min_num_degs=min_num_degs,
                        assets_dir=assets_path,
                        prerank_kwargs=kwargs,
                    ): filename
                    for filename, table in tables
                }
            for future in as_completed(futures):
                # re-raises the error of a failed table
                future.result()
                results[futures[future]] = None
        return {filename: results[filename] for filename, _ in tables}

    @staticmethod
    def run_in_worker(
        gene_sets: Mapping[str, List[str]],
        deg_table: pd.DataFrame,
        column: str,
        outdir: Path,
        terms: Optional[List[str]],
        min_num_degs: int,
        assets_dir: Optional[PathLike],
        prerank_kwargs: Mapping[str, Any],
    ) -> None:
        """Run :meth:`run` on one table in a worker process of
        :meth:`run_directory`, writing its outputs only."""
        EnrichmentAnalysis(gene_sets=gene_sets).run(
            deg_table=deg_table,
            column=column,
            outdir=outdir,
            terms=terms,
            min_num_degs=min_num_degs,
            assets_dir=assets_dir,
            **prerank_kwargs,
        )

    @staticmethod
    def worker_environment() -> "_WorkerEnvironment":
        """Environment the spawned workers start in: no GPUs (they import
        TensorFlow with this module but never use it, and must not take
        GPU memory from the parent), one BLAS / OpenMP thread each (the
        workers already run side by side) unless set, and without the
        caller's main script.

        A spawned worker runs the main script again (as ``__mp_main__``)
        before its task. A script without an ``if __name__ ==
        "__main__":`` guard would then run its whole workflow again in
        every worker, writing the same outputs at once. The workers only
        need this module, so the main script is hidden from them."""
        return _WorkerEnvironment()


def _safe_filename(value: str) -> str:
    """Convert an enrichment term into a filesystem-safe filename part."""
    filename = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in value
    ).strip("_")
    while "__" in filename:
        filename = filename.replace("__", "_")
    return filename


class _WorkerEnvironment:
    """Set what worker processes start with while active (processes
    started inside inherit it) and restore it on exit: no GPUs, one BLAS
    / OpenMP thread unless the variable is already set, and no main
    script to run again (``__main__.__spec__`` and ``__file__`` hidden,
    which multiprocessing reads when it starts a spawned process)."""

    VARIABLES = {"CUDA_VISIBLE_DEVICES": "-1"}
    DEFAULTS = {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }

    def __enter__(self) -> "_WorkerEnvironment":
        self.previous = {
            name: os.environ.get(name) for name in {**self.VARIABLES, **self.DEFAULTS}
        }
        os.environ.update(self.VARIABLES)
        for name, value in self.DEFAULTS.items():
            os.environ.setdefault(name, value)

        # every module has __spec__; __file__ is missing in a REPL
        self.main_module: Any = sys.modules.get("__main__")
        self.main_spec = getattr(self.main_module, "__spec__", None)
        self.main_file = getattr(self.main_module, "__file__", None)
        if self.main_module is not None:
            self.main_module.__spec__ = None
            if self.main_file is not None:
                del self.main_module.__file__
        return self

    def __exit__(self, *exc_info: object) -> None:
        for name, value in self.previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if self.main_module is not None:
            self.main_module.__spec__ = self.main_spec
            if self.main_file is not None:
                self.main_module.__file__ = self.main_file
