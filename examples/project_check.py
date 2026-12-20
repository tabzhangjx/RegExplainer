"""One-epoch CPU check for the project page. Run from the repository root."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

PROJECT = "RegExplainer"
SEEDS = ["7", "17", "27"]


def prepare(root):
    """Build the deterministic 30-graph regression fixture from tests/test_experiment.py."""
    import pickle
    import numpy as np

    data = root / "dataset"
    data.mkdir()
    n = 30
    rng = np.random.default_rng(81)
    features = rng.random((n, 25, 10), dtype=np.float32)
    # A ring on background nodes and one of two motifs on nodes 20-24.
    graphs = np.zeros((n, 25, 25), dtype=np.float32)
    for i, adj in enumerate(graphs):
        edges = [(j, (j + 1) % 20) for j in range(20)] + [
            (i % 20, 20),
            (20, 21),
            (21, 22),
            (22, 23),
        ]
        edges += [(23, 24), (24, 20)] if i % 2 else [(23, 20), (21, 24), (22, 24)]
        for u, v in edges:
            adj[u, v] = adj[v, u] = 1
    labels = features[:, 20:, 0].sum(axis=1)
    payload = (graphs, features, labels, np.tile(np.arange(20, 25), (n, 1)))
    filename = "bareg1.pkl"
    with (data / filename).open("wb") as f:
        pickle.dump(payload, f)


def main():
    if not Path("run.py").is_file() or not Path("README.md").is_file():
        raise SystemExit(f"Run this script from the {PROJECT} repository root.")
    with tempfile.TemporaryDirectory(prefix="graph-check-") as tmp:
        root = Path(tmp)
        prepare(root)
        env = dict(
            os.environ,
            XAIG_DATA_DIR=tmp,
            XAIG_OUTPUT_DIR=tmp,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            MPLBACKEND="Agg",
        )

        def run(*args):
            print("python run.py", *args, flush=True)
            subprocess.run([sys.executable, "run.py", *args], env=env, check=True)

        run("train", "--dataset", "bareg1", "--epochs", "1", "--seed", "42")
        for method in ("CTLPGE", "CTLMIXSFTPGE"):
            run(
                "explain",
                "--dataset",
                "bareg1",
                "--explainer",
                method,
                "--epochs",
                "1",
                "--seeds",
                *SEEDS,
            )

        for scores in sorted(root.glob("results/**/scores.json")):
            print("Check scores", scores.relative_to(root), scores.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
