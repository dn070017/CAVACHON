"""Unit tests for cavachon.tools.enrichment_analysis.

gseapy, InteractiveVisualization and DataFrameUtils are MagicMocks
(conftest ``ea_deps``; ``filter_by_threshold`` compares like the real one).
Path.mkdir, tempfile.TemporaryDirectory, shutil.copytree and pd.read_csv
are recorders (conftest ``fs``); Path.is_dir / glob / rglob are patched
per test. Nothing touches the network or the disk.
"""

from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from cavachon.tools.enrichment_analysis import EnrichmentAnalysis, _safe_filename
from test.tools.visualization_enrichment.conftest import (
    STAGING_DIR,
    make_prerank_result,
)

LIBRARY = {"SET_A": ["g1", "g2"], "SET_B": ["g3"]}

# the real pd.read_csv, before the autouse fs fixture replaces it
READ_CSV = pd.read_csv
# the real one, before the autouse fixture below replaces it
WRITE_PLOTLY_JS = EnrichmentAnalysis.write_plotly_js


@pytest.fixture(autouse=True)
def plotly_js(monkeypatch):
    """write_plotly_js records the assets directories instead of writing."""
    calls = []

    def write(cls, assets_dir):
        calls.append(Path(assets_dir))
        return Path(assets_dir) / "plotly.min.js"

    monkeypatch.setattr(EnrichmentAnalysis, "write_plotly_js", classmethod(write))
    return calls


def mkdir_paths(fs):
    return [c[0] for c in fs.mkdir.calls]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


class TestInitAndLibrary:
    def test_defaults(self):
        analysis = EnrichmentAnalysis()
        assert analysis.gene_sets == "KEGG_2019_Mouse"
        assert analysis.organism == "Mouse"

    def test_get_library_without_organism(self, ea_deps):
        ea_deps.gseapy.get_library.return_value = LIBRARY
        assert EnrichmentAnalysis.get_library("LIB") is LIBRARY
        ea_deps.gseapy.get_library.assert_called_once_with(name="LIB")

    def test_get_library_with_organism(self, ea_deps):
        EnrichmentAnalysis.get_library("LIB", organism="Human")
        ea_deps.gseapy.get_library.assert_called_once_with(name="LIB", organism="Human")


@pytest.mark.parametrize(
    "value,expected",
    [
        ("KEGG pathway: A/B", "KEGG_pathway_A_B"),
        ("__x--y__", "x--y"),
        ("a!!!b", "a_b"),
        ("!!!", ""),
        ("plain", "plain"),
    ],
)
def test_safe_filename(value, expected):
    assert _safe_filename(value) == expected


def test_output_path_keeps_the_folders():
    path = EnrichmentAnalysis._output_path(
        Path("/in"), Path("/in/shared/sub dir/deg.v1.tsv")
    )
    assert path == Path("shared/sub_dir/deg_v1")


# ---------------------------------------------------------------------------
# _run_prerank
# ---------------------------------------------------------------------------


def test_run_prerank_calls_gseapy(ea_deps, fs):
    rnk = pd.Series([1.0, -1.0], index=["g1", "g2"])
    out = EnrichmentAnalysis()._run_prerank(
        rnk, LIBRARY, "/out/dir", permutation_num=10, seed=1
    )
    assert out is ea_deps.gseapy.prerank.return_value
    ea_deps.gseapy.prerank.assert_called_once_with(
        rnk=rnk, gene_sets=LIBRARY, outdir="/out/dir", permutation_num=10, seed=1
    )
    assert mkdir_paths(fs) == [Path("/out/dir")]
    assert fs.mkdir.calls[0][2] == {"parents": True, "exist_ok": True}


# ---------------------------------------------------------------------------
# _visualize / visualize
# ---------------------------------------------------------------------------


class TestVisualize:
    def test_default_terms_from_threshold(self, ea_deps, fs):
        result = make_prerank_result()
        figures = EnrichmentAnalysis().visualize(result, "/viz")

        iv = ea_deps.InteractiveVisualization
        iv.prerank_ringplot.assert_called_once_with(
            result,
            metric="FDR q-val",
            threshold=0.05,
            filename="/viz/enrichment_ringplot.html",
            show=False,
            include_plotlyjs=True,
        )
        assert [c.kwargs for c in iv.prerank_enrichment_score.call_args_list] == [
            {
                "term": "T1",
                "filename": "/viz/enrichment_score_T1.html",
                "show": False,
                "include_plotlyjs": True,
            },
            {
                "term": "T2",
                "filename": "/viz/enrichment_score_T2.html",
                "show": False,
                "include_plotlyjs": True,
            },
        ]
        assert figures == {
            "ringplot": "RINGPLOT",
            "enrichment_score:T1": "ES:T1",
            "enrichment_score:T2": "ES:T2",
        }
        assert mkdir_paths(fs) == [Path("/viz")]

    def test_terms_selected_with_fdr_below_005(self, ea_deps):
        # fixed rule: FDR q-val < 0.05 (strict)
        res2d = pd.DataFrame(
            {"Term": ["T1", "T2", "T3"], "FDR q-val": [0.049, 0.05, 0.01]}
        )
        result = make_prerank_result(res2d=res2d)
        figures = EnrichmentAnalysis().visualize(result, "/viz")
        call = ea_deps.DataFrameUtils.filter_by_threshold.call_args
        pd.testing.assert_series_equal(call.args[0], res2d["FDR q-val"])
        assert call.args[1:] == (0.05, "lt")
        assert list(figures) == [
            "ringplot",
            "enrichment_score:T1",
            "enrichment_score:T3",
        ]

    def test_explicit_terms_and_safe_filenames(self, ea_deps):
        result = make_prerank_result(results={"A/B c": {}, "T1": {}})
        figures = EnrichmentAnalysis().visualize(result, Path("/viz"), terms=["A/B c"])
        ea_deps.DataFrameUtils.filter_by_threshold.assert_not_called()
        ea_deps.InteractiveVisualization.prerank_enrichment_score.assert_called_once_with(
            result,
            term="A/B c",
            filename="/viz/enrichment_score_A_B_c.html",
            show=False,
            include_plotlyjs=True,
        )
        assert list(figures) == ["ringplot", "enrichment_score:A/B c"]

    def test_index_used_when_no_term_column(self, ea_deps):
        res2d = pd.DataFrame({"FDR q-val": [0.01, 0.9]}, index=["X", "Y"])
        result = make_prerank_result(res2d=res2d, results={"X": {}, "Y": {}})
        figures = EnrichmentAnalysis().visualize(result, "/viz")
        assert list(figures) == ["ringplot", "enrichment_score:X"]

    def test_assets_dir_gives_a_relative_plotly_js(self, ea_deps, plotly_js):
        result = make_prerank_result()
        EnrichmentAnalysis().visualize(
            result, "/root/lib/table", assets_dir="/root/assets"
        )
        assert plotly_js == [Path("/root/assets")]
        iv = ea_deps.InteractiveVisualization
        src = "../../assets/plotly.min.js"
        assert iv.prerank_ringplot.call_args.kwargs["include_plotlyjs"] == src
        for call in iv.prerank_enrichment_score.call_args_list:
            assert call.kwargs["include_plotlyjs"] == src

    def test_unknown_term_raises(self):
        result = make_prerank_result()
        with pytest.raises(ValueError, match="not present in enrichment results: nope"):
            EnrichmentAnalysis().visualize(result, "/viz", terms=["nope"])

    def test_missing_result_table_raises(self):
        result = make_prerank_result()
        result.res2d = None
        with pytest.raises(ValueError, match="result table"):
            EnrichmentAnalysis().visualize(result, "/viz")

    def test_missing_term_results_raises(self):
        result = make_prerank_result()
        result.results = None
        with pytest.raises(ValueError, match="term results"):
            EnrichmentAnalysis().visualize(result, "/viz")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


@pytest.fixture
def degs():
    # two features the differential analysis marked significant (one per
    # direction), as written by DifferentialAnalysis
    return pd.DataFrame(
        {
            "K(A>B|Z)": [5.0, -4.0, np.nan, 0.1],
            "Significant": [True, True, False, False],
            "other": [1, 2, 3, 4],
        },
        index=["g1", "g2", "g3", "g4"],
    )


@pytest.fixture
def prerank(ea_deps):
    result = make_prerank_result()
    ea_deps.gseapy.prerank.return_value = result
    ea_deps.gseapy.get_library.return_value = LIBRARY
    return result


class TestRun:
    def test_missing_column_raises(self, degs, ea_deps):
        with pytest.raises(ValueError, match="Column is not present in DEG table: K"):
            EnrichmentAnalysis().run(degs, "K", "/out")
        ea_deps.gseapy.prerank.assert_not_called()

    def test_no_ranking_values_raises(self, ea_deps):
        table = pd.DataFrame({"K": [np.nan, np.nan]}, index=["a", "b"])
        with pytest.raises(ValueError, match="no ranking values"):
            EnrichmentAnalysis().run(table, "K", "/out")
        ea_deps.gseapy.prerank.assert_not_called()

    def test_too_few_degs_skips(self, degs, ea_deps, fs, capsys):
        # min_num_degs counts the Significant features, both directions
        out = EnrichmentAnalysis().run(degs, "K(A>B|Z)", "/out", min_num_degs=3)
        assert out is None
        assert "only 2 DEGs (min_num_degs=3)" in capsys.readouterr().out
        ea_deps.gseapy.prerank.assert_not_called()
        ea_deps.gseapy.get_library.assert_not_called()
        assert fs.mkdir.calls == []

    def test_full_run(self, degs, ea_deps, fs, prerank):
        analysis = EnrichmentAnalysis(gene_sets="LIB", organism="Human")
        out = analysis.run(degs, "K(A>B|Z)", "/out", min_num_degs=2, permutation_num=7)

        assert out is prerank
        ea_deps.gseapy.get_library.assert_called_once_with(name="LIB", organism="Human")
        call = ea_deps.gseapy.prerank.call_args
        pd.testing.assert_series_equal(call.kwargs["rnk"], degs["K(A>B|Z)"].dropna())
        assert call.kwargs["gene_sets"] is LIBRARY
        assert call.kwargs["outdir"] == STAGING_DIR
        assert call.kwargs["permutation_num"] == 7
        assert fs.tempdirs[0].kwargs == {"prefix": "enrichment-analysis-"}

        assert mkdir_paths(fs) == [Path(STAGING_DIR), Path("/out"), Path("/out")]
        fs.copytree.assert_called_once_with(
            STAGING_DIR, Path("/out"), dirs_exist_ok=True
        )
        iv = ea_deps.InteractiveVisualization
        assert iv.prerank_ringplot.call_args.kwargs["filename"] == (
            "/out/enrichment_ringplot.html"
        )
        assert iv.prerank_enrichment_score.call_count == 2

    def test_library_is_downloaded_once_per_instance(self, degs, ea_deps, prerank):
        analysis = EnrichmentAnalysis(gene_sets="LIB", organism="Human")
        analysis.run(degs, "K(A>B|Z)", "/out1")
        analysis.run(degs, "K(A>B|Z)", "/out2")
        ea_deps.gseapy.get_library.assert_called_once_with(name="LIB", organism="Human")
        for call in ea_deps.gseapy.prerank.call_args_list:
            assert call.kwargs["gene_sets"] is LIBRARY

    def test_mapping_gene_sets_skip_library_download(self, degs, ea_deps, prerank):
        EnrichmentAnalysis(gene_sets=LIBRARY).run(degs, "K(A>B|Z)", "/out")
        ea_deps.gseapy.get_library.assert_not_called()
        assert ea_deps.gseapy.prerank.call_args.kwargs["gene_sets"] is LIBRARY

    def test_no_significant_terms_skips_output(
        self, degs, ea_deps, fs, prerank, capsys
    ):
        prerank.res2d["FDR q-val"] = [0.5, 0.6, 0.7]
        out = EnrichmentAnalysis().run(degs, "K(A>B|Z)", "/out")
        assert out is prerank
        assert (
            "No enrichment pathways passed FDR q-val < 0.05" in capsys.readouterr().out
        )
        fs.copytree.assert_not_called()
        assert Path("/out") not in mkdir_paths(fs)
        ea_deps.InteractiveVisualization.prerank_ringplot.assert_not_called()

    def test_missing_metric_raises(self, degs, prerank):
        prerank.res2d = prerank.res2d.drop(columns="FDR q-val")
        with pytest.raises(ValueError, match="does not contain metric: FDR q-val"):
            EnrichmentAnalysis().run(degs, "K(A>B|Z)", "/out")

    def test_missing_result_table_raises(self, degs, prerank):
        prerank.res2d = None
        with pytest.raises(ValueError, match="result table"):
            EnrichmentAnalysis().run(degs, "K(A>B|Z)", "/out")

    def test_terms_forwarded(self, degs, ea_deps, prerank):
        EnrichmentAnalysis().run(degs, "K(A>B|Z)", "/out", terms=["T3"])
        ea_deps.InteractiveVisualization.prerank_enrichment_score.assert_called_once_with(
            prerank,
            term="T3",
            filename="/out/enrichment_score_T3.html",
            show=False,
            include_plotlyjs=True,
        )

    def test_full_ranking_passed_to_prerank(self, ea_deps, prerank):
        # regression: T12 - the term threshold (e.g. FDR q-val <= 0.05) was
        # applied to the DEG ranking column, dropping most ranked genes
        table = pd.DataFrame(
            {"K(A>B|Z)": [5.0, 1.0, -2.0], "Significant": [True, False, False]},
            index=["g1", "g2", "g3"],
        )
        EnrichmentAnalysis(gene_sets=LIBRARY).run(
            table, "K(A>B|Z)", "/out", min_num_degs=1
        )
        rnk = ea_deps.gseapy.prerank.call_args.kwargs["rnk"]
        assert list(rnk.index) == ["g1", "g2", "g3"]

    def test_without_significant_column_skips_when_gated(self, ea_deps, fs, capsys):
        table = pd.DataFrame({"K(A>B|Z)": [5.0, 1.0]}, index=["g1", "g2"])
        assert (
            EnrichmentAnalysis().run(table, "K(A>B|Z)", "/out", min_num_degs=1) is None
        )
        assert "has no Significant column" in capsys.readouterr().out
        ea_deps.gseapy.prerank.assert_not_called()

    def test_without_significant_column_runs_ungated(self, ea_deps, prerank):
        # min_num_degs=0: any ranking can be analysed (SDK use)
        table = pd.DataFrame({"K(A>B|Z)": [5.0, 1.0]}, index=["g1", "g2"])
        assert EnrichmentAnalysis(gene_sets=LIBRARY).run(table, "K(A>B|Z)", "/out") is (
            prerank
        )

    def test_truncated_ranking_warns(self, ea_deps, prerank):
        # every feature significant: filtered with keep_only_significant
        table = pd.DataFrame(
            {"K(A>B|Z)": [5.0, -4.0], "Significant": [True, True]},
            index=["g1", "g2"],
        )
        with pytest.warns(RuntimeWarning, match="truncated ranking"):
            EnrichmentAnalysis(gene_sets=LIBRARY).run(
                table, "K(A>B|Z)", "/out", min_num_degs=1
            )
        ea_deps.gseapy.prerank.assert_called_once()

    @pytest.mark.parametrize(
        "values, expected",
        [
            ([True, False, True], 2),
            (["True", "False", "true"], 2),
            ([False, False, np.nan], 0),
        ],
        ids=["bool", "str", "none"],
    )
    def test_count_significant(self, values, expected):
        table = pd.DataFrame({"Significant": values})
        assert EnrichmentAnalysis.count_significant(table) == expected
        assert (
            EnrichmentAnalysis.count_significant(table.drop(columns="Significant"))
            is None
        )


# ---------------------------------------------------------------------------
# _read_table / find_deg_tables / run_directory
# ---------------------------------------------------------------------------


class TestReadTable:
    def test_reads_and_coerces(self, fs):
        fs.read_csv.return_value = pd.DataFrame({"K": ["1.5", "x", "2"]})
        table = EnrichmentAnalysis._read_table("/f.tsv", "K")
        fs.read_csv.assert_called_once_with(
            "/f.tsv", sep=None, engine="python", index_col=0
        )
        np.testing.assert_allclose(table["K"], [1.5, np.nan, 2.0])

    def test_missing_column(self, fs):
        fs.read_csv.return_value = pd.DataFrame({"other": [1.0]})
        assert EnrichmentAnalysis._read_table("/f.tsv", "K") is None

    def test_no_numeric_values(self, fs):
        fs.read_csv.return_value = pd.DataFrame({"K": ["a", "b"]})
        assert EnrichmentAnalysis._read_table("/f.tsv", "K") is None


@pytest.fixture
def fake_dir(monkeypatch, fs):
    """/in holds a.tsv (usable), b.csv (no column) and sub/c.txt (usable)."""
    files = {
        "*.tsv": [Path("/in/a.tsv")],
        "*.csv": [Path("/in/b.csv")],
        "*.txt": [Path("/in/sub/c.txt")],
    }
    tables = {
        "/in/a.tsv": pd.DataFrame({"K(A>B|Z)": [1.0]}, index=["g"]),
        "/in/b.csv": pd.DataFrame({"x": [1.0]}),
        "/in/sub/c.txt": pd.DataFrame({"K(A>B|Z)": [2.0]}, index=["g"]),
    }
    is_dir = mock.MagicMock(return_value=True)
    rglob = mock.MagicMock(side_effect=lambda pattern: iter(files[pattern]))
    glob = mock.MagicMock(
        side_effect=lambda pattern: iter(
            p for p in files[pattern] if p.parent == Path("/in")
        )
    )
    monkeypatch.setattr(Path, "is_dir", lambda self: is_dir(self))
    monkeypatch.setattr(Path, "rglob", lambda self, p: rglob(p))
    monkeypatch.setattr(Path, "glob", lambda self, p: glob(p))
    fs.read_csv.side_effect = lambda f, **kw: tables[str(f)].copy()
    return mock.Mock(is_dir=is_dir, rglob=rglob, glob=glob)


class TestFindDegTables:
    def test_not_a_directory(self, fake_dir):
        fake_dir.is_dir.return_value = False
        with pytest.raises(ValueError, match="does not exist"):
            list(EnrichmentAnalysis.find_deg_tables("/in"))

    def test_recursive(self, fake_dir):
        found = list(EnrichmentAnalysis.find_deg_tables("/in"))
        assert [f for f, _ in found] == [Path("/in/a.tsv"), Path("/in/sub/c.txt")]
        assert [c.args[0] for c in fake_dir.rglob.call_args_list] == [
            "*.tsv",
            "*.csv",
            "*.txt",
        ]
        fake_dir.glob.assert_not_called()

    def test_non_recursive(self, fake_dir):
        found = list(EnrichmentAnalysis.find_deg_tables("/in", recursive=False))
        assert [f for f, _ in found] == [Path("/in/a.tsv")]
        fake_dir.rglob.assert_not_called()

    def test_custom_column(self, fake_dir):
        found = list(EnrichmentAnalysis.find_deg_tables("/in", column="x"))
        assert [f for f, _ in found] == [Path("/in/b.csv")]


class TestRunDirectory:
    def test_runs_each_table(self, fake_dir, fs, monkeypatch, plotly_js):
        analysis = EnrichmentAnalysis()
        run = mock.MagicMock(side_effect=["R1", None])
        monkeypatch.setattr(analysis, "run", run)

        out = analysis.run_directory("/in", terms=["T"], min_num_degs=2, seed=3)

        assert out == {Path("/in/a.tsv"): "R1", Path("/in/sub/c.txt"): None}
        # plotly.js written once, under the output directory by default
        assert plotly_js == [Path("/in/enrichment_analysis/assets")]
        for call in run.call_args_list:
            assert call.kwargs["assets_dir"] == Path("/in/enrichment_analysis/assets")
        assert mkdir_paths(fs) == [Path("/in/enrichment_analysis")]
        outdirs = [c.kwargs["outdir"] for c in run.call_args_list]
        assert outdirs == [
            Path("/in/enrichment_analysis/a"),
            Path("/in/enrichment_analysis/sub/c"),
        ]
        kwargs = run.call_args_list[0].kwargs
        assert kwargs["column"] == "K(A>B|Z)"
        assert kwargs["terms"] == ["T"]
        assert kwargs["min_num_degs"] == 2
        for removed in ("metric", "threshold", "threshold_operator"):
            assert removed not in kwargs
        assert kwargs["seed"] == 3
        pd.testing.assert_frame_equal(
            kwargs["deg_table"], pd.DataFrame({"K(A>B|Z)": [1.0]}, index=["g"])
        )

    def test_explicit_outdir(self, fake_dir, fs, monkeypatch, plotly_js):
        analysis = EnrichmentAnalysis()
        run = mock.MagicMock()
        monkeypatch.setattr(analysis, "run", run)
        analysis.run_directory(
            "/in", outdir="/res", recursive=False, assets_dir="/shared/assets"
        )
        assert mkdir_paths(fs) == [Path("/res")]
        assert plotly_js == [Path("/shared/assets")]
        assert run.call_args.kwargs["assets_dir"] == Path("/shared/assets")
        assert [c.kwargs["outdir"] for c in run.call_args_list] == [Path("/res/a")]

    def test_no_tables_raises(self, fake_dir, fs, monkeypatch):
        analysis = EnrichmentAnalysis()
        run = mock.MagicMock()
        monkeypatch.setattr(analysis, "run", run)
        with pytest.raises(
            ValueError, match="No DEG/HDEG tables with ranking column 'zz'"
        ):
            analysis.run_directory("/in", column="zz")
        run.assert_not_called()
        assert fs.mkdir.calls == []


class FakeExecutor:
    """Runs submitted calls at once; records the pool arguments and, at
    the first submit (where the real pool starts its workers), the
    environment the workers would start in."""

    instances: list = []

    def __init__(self, max_workers, mp_context):
        self.max_workers = max_workers
        self.mp_context = mp_context
        self.submitted: list = []
        FakeExecutor.instances.append(self)

    def record_worker_environment(self):
        import os
        import sys

        main = sys.modules["__main__"]
        self.cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.omp_num_threads = os.environ.get("OMP_NUM_THREADS")
        self.main_spec = main.__spec__
        self.main_has_file = hasattr(main, "__file__")

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def submit(self, function, **kwargs):
        from concurrent.futures import Future

        if not self.submitted:
            self.record_worker_environment()
        self.submitted.append((function, kwargs))
        future: Future = Future()
        try:
            future.set_result(function(**kwargs))
        except Exception as error:  # noqa: BLE001
            future.set_exception(error)
        return future


@pytest.fixture
def fake_executor(monkeypatch):
    FakeExecutor.instances = []
    monkeypatch.setattr(
        "cavachon.tools.enrichment_analysis.ProcessPoolExecutor", FakeExecutor
    )
    return FakeExecutor


class TestRunDirectoryInWorkers:
    def test_invalid_n_jobs_raises(self, fake_dir, fs):
        with pytest.raises(ValueError, match="n_jobs should be a positive integer"):
            EnrichmentAnalysis().run_directory("/in", n_jobs=0)

    def test_tables_run_in_spawned_workers_without_gpus(
        self, fake_dir, fs, ea_deps, fake_executor, monkeypatch, plotly_js
    ):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
        monkeypatch.setattr("os.cpu_count", lambda: 16)
        ea_deps.gseapy.get_library.return_value = LIBRARY
        run = mock.MagicMock(return_value="R")
        monkeypatch.setattr(EnrichmentAnalysis, "run", run)

        analysis = EnrichmentAnalysis(gene_sets="LIB", organism="Human")
        out = analysis.run_directory(
            "/in", terms=["T"], min_num_degs=2, n_jobs=8, seed=3
        )

        # the results stay in the workers; the outputs are on disk
        assert out == {Path("/in/a.tsv"): None, Path("/in/sub/c.txt"): None}
        (executor,) = fake_executor.instances
        assert executor.max_workers == 2  # no more workers than tables
        assert executor.mp_context.get_start_method() == "spawn"
        assert executor.cuda_visible_devices == "-1"
        assert executor.omp_num_threads == "1"
        # restored after the pool
        import os

        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert "OMP_NUM_THREADS" not in os.environ
        # the library is downloaded once, in the parent
        ea_deps.gseapy.get_library.assert_called_once_with(name="LIB", organism="Human")
        functions = {function for function, _ in executor.submitted}
        assert functions == {EnrichmentAnalysis.run_in_worker}
        submitted = [kwargs for _, kwargs in executor.submitted]
        assert [k["outdir"] for k in submitted] == [
            Path("/in/enrichment_analysis/a"),
            Path("/in/enrichment_analysis/sub/c"),
        ]
        # written in the parent, before the workers
        assert plotly_js == [Path("/in/enrichment_analysis/assets")]
        for kwargs in submitted:
            assert kwargs["gene_sets"] is LIBRARY
            assert kwargs["assets_dir"] == Path("/in/enrichment_analysis/assets")
            assert kwargs["prerank_kwargs"] == {"seed": 3, "threads": 8}
        assert [c.kwargs["outdir"] for c in run.call_args_list] == [
            Path("/in/enrichment_analysis/a"),
            Path("/in/enrichment_analysis/sub/c"),
        ]
        kwargs = run.call_args_list[0].kwargs
        assert (kwargs["column"], kwargs["terms"], kwargs["min_num_degs"]) == (
            "K(A>B|Z)",
            ["T"],
            2,
        )
        assert (kwargs["seed"], kwargs["threads"]) == (3, 8)
        assert kwargs["assets_dir"] == Path("/in/enrichment_analysis/assets")

    def test_explicit_threads_are_kept(self, fake_dir, fs, fake_executor, monkeypatch):
        monkeypatch.setattr(EnrichmentAnalysis, "run", mock.MagicMock())
        EnrichmentAnalysis(gene_sets=LIBRARY).run_directory("/in", n_jobs=2, threads=4)
        for _, kwargs in fake_executor.instances[0].submitted:
            assert kwargs["prerank_kwargs"]["threads"] == 4

    def test_worker_error_is_raised(self, fake_dir, fs, fake_executor, monkeypatch):
        monkeypatch.setattr(
            EnrichmentAnalysis, "run", mock.MagicMock(side_effect=RuntimeError("boom"))
        )
        with pytest.raises(RuntimeError, match="boom"):
            EnrichmentAnalysis(gene_sets=LIBRARY).run_directory("/in", n_jobs=2)

    def test_unset_cuda_visible_devices_is_restored(
        self, fake_dir, fs, fake_executor, monkeypatch
    ):
        import os

        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr(EnrichmentAnalysis, "run", mock.MagicMock())
        EnrichmentAnalysis(gene_sets=LIBRARY).run_directory("/in", n_jobs=2)
        assert fake_executor.instances[0].cuda_visible_devices == "-1"
        assert "CUDA_VISIBLE_DEVICES" not in os.environ

    def test_workers_start_without_the_main_script(
        self, fake_dir, fs, fake_executor, monkeypatch
    ):
        # a spawned worker runs __main__ again when multiprocessing finds
        # its spec or file: hidden while the workers start, then restored
        import sys
        import types

        main = types.ModuleType("__main__")
        main.__file__ = "/scripts/run_single.py"
        main.__spec__ = mock.sentinel.spec
        monkeypatch.setitem(sys.modules, "__main__", main)
        monkeypatch.setattr(EnrichmentAnalysis, "run", mock.MagicMock())
        EnrichmentAnalysis(gene_sets=LIBRARY).run_directory("/in", n_jobs=2)
        (executor,) = fake_executor.instances
        assert executor.main_spec is None
        assert executor.main_has_file is False
        assert main.__file__ == "/scripts/run_single.py"
        assert main.__spec__ is mock.sentinel.spec

    def test_main_without_file_is_left_without_file(
        self, fake_dir, fs, fake_executor, monkeypatch
    ):
        # an interactive session: __main__ has no __file__
        import sys
        import types

        main = types.ModuleType("__main__")
        monkeypatch.setitem(sys.modules, "__main__", main)
        monkeypatch.setattr(EnrichmentAnalysis, "run", mock.MagicMock())
        EnrichmentAnalysis(gene_sets=LIBRARY).run_directory("/in", n_jobs=2)
        assert not hasattr(main, "__file__")
        assert main.__spec__ is None

    def test_preset_omp_num_threads_is_kept(
        self, fake_dir, fs, fake_executor, monkeypatch
    ):
        monkeypatch.setenv("OMP_NUM_THREADS", "4")
        monkeypatch.setattr(EnrichmentAnalysis, "run", mock.MagicMock())
        EnrichmentAnalysis(gene_sets=LIBRARY).run_directory("/in", n_jobs=2)
        assert fake_executor.instances[0].omp_num_threads == "4"


class TestWritePlotlyJs:
    def test_writes_plotly_js_once(self, monkeypatch):
        # a real directory: Path.mkdir is blocked here (and with it tmp_path)
        import shutil
        import tempfile

        import plotly.offline

        get = mock.MagicMock(return_value="/* plotly */")
        monkeypatch.setattr(plotly.offline, "get_plotlyjs", get)
        assets = Path(tempfile.mkdtemp())
        try:
            path = WRITE_PLOTLY_JS.__func__(EnrichmentAnalysis, assets)
            assert path == assets / "plotly.min.js"
            assert path.read_text() == "/* plotly */"
            # already there: not written again
            assert WRITE_PLOTLY_JS.__func__(EnrichmentAnalysis, assets) == path
            get.assert_called_once()
            # no temporary files left behind
            assert [p.name for p in assets.iterdir()] == ["plotly.min.js"]
        finally:
            shutil.rmtree(assets)


class TestConvertCsvToTsv:
    def test_rewrites_the_csv_tables_as_tsv(self, monkeypatch):
        # a real directory: Path.mkdir is blocked here (and with it tmp_path)
        import os
        import shutil
        import tempfile

        monkeypatch.setattr(pd, "read_csv", READ_CSV)
        directory = Path(tempfile.mkdtemp())
        try:
            report = pd.DataFrame(
                {"Term": ["a, b", "c"], "NES": [1.5, -2.0], "FDR q-val": [0.01, 0.2]}
            )
            report.to_csv(directory / "gseapy.gene_set.prerank.report.csv", index=False)
            os.makedirs(directory / "prerank")
            (directory / "prerank" / "x.csv").write_text("k,v\n1,2\n")
            (directory / "keep.html").write_text("<html></html>")

            EnrichmentAnalysis.convert_csv_to_tsv(directory)

            assert sorted(
                str(p.relative_to(directory)) for p in directory.rglob("*.*")
            ) == [
                "gseapy.gene_set.prerank.report.tsv",
                "keep.html",
                "prerank/x.tsv",
            ]
            pd.testing.assert_frame_equal(
                READ_CSV(directory / "gseapy.gene_set.prerank.report.tsv", sep="\t"),
                report,
            )
            assert (directory / "prerank" / "x.tsv").read_text() == "k\tv\n1\t2\n"
        finally:
            shutil.rmtree(directory)
