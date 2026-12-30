"""torchregress: regression with uncertainty in PyTorch.

The top level holds the subpackages and the names that most workflows start with::

    import torchregress as tr

    loss_fn = tr.GaussianNLLLoss()               # train with it in your own loop
    pred = loss_fn.distribution(net(x))          # a torch.distributions object
    low, high = tr.interval(pred, alpha=0.1)
    print(tr.crps(pred, y), tr.nll(pred, y))

Everything else is in its subpackage (``tr.losses``, ``tr.metrics``, ``tr.conformal``,
``tr.distributions``, ...). Names load on first use, so ``import torchregress`` is fast.
"""

# ruff: noqa: F401 — the names under TYPE_CHECKING are re-exports

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

try:
    __version__ = version("torchregress")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

# Imported on first use: name of a subpackage, or of the subpackage that defines the name.
_SUBPACKAGES = (
    "algorithms",
    "calibration",
    "conformal",
    "distributions",
    "ensemble",
    "estimators",
    "experimental",
    "inference",
    "joint",
    "losses",
    "metrics",
    "models",
    "test_time",
    "utils",
    "viz",
)
_TOP_LEVEL = {
    "GaussianNLLLoss": "losses",
    "MultiQuantileLoss": "losses",
    "cdf": "distributions",
    "interval": "distributions",
    "quantile": "distributions",
    "mixture": "distributions",
    "nll": "metrics",
    "crps": "metrics",
    "coverage": "metrics",
    "interval_score": "metrics",
    "rmse": "metrics",
    "SplitConformal": "conformal",
    "CQR": "conformal",
    "ConformalRegressor": "estimators",
    "JointRegressor": "joint",
}

__all__ = [*_SUBPACKAGES, *_TOP_LEVEL, "__version__"]

if TYPE_CHECKING:
    from .conformal import CQR, SplitConformal
    from .distributions import cdf, interval, mixture, quantile
    from .estimators import ConformalRegressor
    from .joint import JointRegressor
    from .losses import GaussianNLLLoss, MultiQuantileLoss
    from .metrics import coverage, crps, interval_score, nll, rmse


def __getattr__(name: str) -> Any:
    if name in _SUBPACKAGES:
        value = import_module(f".{name}", __name__)
    elif name in _TOP_LEVEL:
        value = getattr(import_module(f".{_TOP_LEVEL[name]}", __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}{_home(name)}")
    globals()[name] = value
    return value


def _home(name: str) -> str:
    """Where a public name is, for the error of who looks for it here."""
    if not name.startswith("_"):
        for package in _SUBPACKAGES:
            if name in import_module(f".{package}", __name__).__all__:
                return f"; it is in {__name__}.{package}"
    return ""


def __dir__() -> list[str]:
    return sorted(__all__)
