"""Regression: enrichment workers (n_jobs > 1) run from a script without
an ``if __name__ == "__main__":`` guard.

A spawned worker runs the caller's main script again before its task.
For ``ablation_study/run_single.py`` that re-ran the whole workflow in
every worker, which wrote ``mdata.h5mu`` at once and corrupted it. The
script below counts how often its top level runs; with the main script
hidden from the workers it runs once. Real processes (no fakes): the
workers import this package, so this takes a few seconds.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = textwrap.dedent(
    """
    import sys
    from pathlib import Path

    from cavachon.tools.enrichment_analysis import EnrichmentAnalysis

    root = Path(sys.argv[1])
    with open(root / "runs.txt", "a") as handle:
        handle.write("run\\n")

    genes = [f"g{i}" for i in range(40)]
    library = {"UP": genes[:15], "DOWN": genes[-15:]}
    EnrichmentAnalysis(gene_sets=library).run_directory(
        root / "in",
        root / "out",
        n_jobs=2,
        permutation_num=10,
        min_size=5,
        seed=0,
    )
    print("finished")
    """
)


def test_unguarded_script_runs_once(tmp_path: Path):
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(40)]
    (tmp_path / "in").mkdir()
    for name in ("a", "b", "c"):
        pd.DataFrame(
            {
                "K(A>B|Z)": np.sort(rng.normal(size=40))[::-1],
                "Significant": [True] * 20 + [False] * 20,
            },
            index=genes,
        ).to_csv(tmp_path / "in" / f"{name}.tsv", sep="\t")
    script = tmp_path / "unguarded.py"
    script.write_text(SCRIPT)

    completed = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=Path(__file__).resolve().parents[2],
    )

    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "finished" in completed.stdout
    # the top level of the script ran in the parent only
    assert (tmp_path / "runs.txt").read_text().splitlines() == ["run"]
    # every table was analysed by a worker (UP is enriched in each)
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "a",
        "assets",
        "b",
        "c",
    ]
    for name in ("a", "b", "c"):
        assert (tmp_path / "out" / name / "enrichment_ringplot.html").exists()
