"""Resolve data, checkpoints and results relative to this checkout."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    """XAIG_DATA_DIR can be absolute or relative to the repository."""
    return (ROOT / Path(os.getenv("XAIG_DATA_DIR") or "data").expanduser()).resolve()


def checkpoint_dir(model: str, dataset: str) -> Path:
    return data_dir() / "checkpoints" / model / dataset


def experiment_id(explainer, seeds) -> str:
    """Short, stable identifiers keep saved paths portable, even with long settings."""
    import hashlib
    import json

    key = json.dumps([explainer.serialize_configuration(), list(seeds)])
    return hashlib.sha256(key.encode()).hexdigest()[:12]
