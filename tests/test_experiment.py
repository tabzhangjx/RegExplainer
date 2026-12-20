"""Tiny deterministic data exercises the actual model, optimizer and explainer."""

import json
import pickle

import numpy as np
import pytest
import torch

from experiments.cli import parse_args
from experiments.runner import run, settings


@pytest.mark.parametrize("method", ["CTLMIXSFTPGE", "CTLPGE", "PGE", "GNNE"])
def test_train_then_explain(tmp_path, monkeypatch, method):
    torch.set_num_threads(1)
    monkeypatch.setenv("XAIG_DATA_DIR", str(tmp_path))
    data = tmp_path / "dataset"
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
    train = settings(parse_args(["train", "--epochs", "1"]))
    run(train)
    assert (tmp_path / "checkpoints" / "GraphGCN" / train["dataset"] / "best_model").is_file()
    explain = settings(
        parse_args(["explain", "--explainer", method, "--epochs", "1", "--seeds", "7"])
    )
    run(explain)
    (scores,) = (tmp_path / "results").rglob("scores.json")
    rows = json.loads(scores.read_text())
    assert len(rows) == 1 and rows[0][0] == 7
    assert np.isfinite(rows[0]).all()
