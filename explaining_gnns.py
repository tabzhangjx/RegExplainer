"""Compatibility entry point. Use run.py explain for a single experiment."""

import sys

from experiments.cli import main

_LEGACY = [
    "explain_",
    "runs",
    "run_crippen",
    "run_triangles",
    "run_triangles_small",
    "run_baregs",
    "do_log_analyzing",
    "run_grad",
    "run_gat",
    "run_ctl",
]


__all__ = list(_LEGACY)


def __getattr__(name):
    if name in __all__:
        from experiments import legacy_sweeps

        return getattr(legacy_sweeps, name)
    raise AttributeError(name)


if __name__ == "__main__":
    if sys.argv[1:]:
        main(["explain", *sys.argv[1:]])
    else:
        from experiments import legacy_sweeps

        legacy_sweeps.run_ctl()
