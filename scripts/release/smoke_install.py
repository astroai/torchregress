#!/usr/bin/env python3
"""Smoke-test an installed torchregress with only its core dependencies.

Run in a fresh environment after ``pip install torchregress`` (no extras)::

    python scripts/release/smoke_install.py

Checks that every public submodule imports with the core dependencies only
(``viz`` must instead fail with an ImportError naming its extra), and trains,
calibrates and scores a small model.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

# Submodules whose import needs an optional extra, and the extra's name.
NEEDS_EXTRA = {"viz": "viz"}


def workflow() -> None:
    """Train a Gaussian head, calibrate it and score it."""
    import torch

    import torchregress as tr

    torch.manual_seed(0)
    x = torch.randn(300, 3)
    y = x[:, 0] + 0.1 * torch.randn(300)
    model = torch.nn.Linear(3, 2)
    loss = tr.GaussianNLLLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(50):
        optimizer.zero_grad()
        loss(model(x[:100]), y[:100]).backward()
        optimizer.step()
    predict = tr.SplitConformal(alpha=0.1).fit(loss.distribution(model(x[100:200])), y[100:200])
    scores = tr.metrics.report(predict(loss.distribution(model(x[200:]))), y[200:])
    print(f"  workflow: ok ({', '.join(f'{k} {v:.2f}' for k, v in scores.items())})")


def submodules() -> list[str]:
    """Every public module of the package, those of ``experimental`` included."""
    import torchregress

    names = [n for n in torchregress.__all__ if importlib.util.find_spec(f"torchregress.{n}")]
    return names + [f"experimental.{n}" for n in torchregress.experimental.__all__]


def main() -> int:
    import torchregress

    print(f"torchregress {torchregress.__version__} from {torchregress.__file__}")
    failures: list[str] = []
    for name in submodules():
        try:
            importlib.import_module(f"torchregress.{name}")
        except ImportError as exc:
            extra = NEEDS_EXTRA.get(name)
            if extra is not None and f"torchregress[{extra}]" in str(exc):
                print(f"  {name}: needs [{extra}] (expected)")
                continue
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
        else:
            print(f"  {name}: ok")
    try:
        workflow()
    except Exception as exc:  # report it with the import failures
        failures.append(f"workflow: {type(exc).__name__}: {exc}")
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
