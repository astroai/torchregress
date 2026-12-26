"""Research-track methods: useful, tested, but their API and defaults may change.

Methods of ongoing papers (SAGE-Reg, latent labels, drift budgets), and methods with a paper but
too little evidence for the other modules.

Submodules (imported lazily):

- :mod:`~torchregress.experimental.latent`: the likelihood of several noisy, biased and
  incomplete sources of labels; a simulator with an orthogonal residual.
- :mod:`~torchregress.experimental.semi_supervised`: SAGE-Reg teacher-student
  training, agreement weighting, doubly robust pseudo-label loss.
- :mod:`~torchregress.experimental.ppi_selection`: PPI bounds when gold labels
  were selected on the label.
- :mod:`~torchregress.experimental.drift`: conformal thresholds under a declared
  drift of ``p(y | x)``, budget audits.
- :mod:`~torchregress.experimental.multiple_testing`: Benjamini--Hochberg and e-BH
  false-discovery-rate control, higher criticism, p-values and e-values against null draws.
- :mod:`~torchregress.experimental.imbalanced`: ConR, a contrastive regularizer for rare
  target values.
- :mod:`~torchregress.experimental.quantile`: AdaQR, a quantile loss that smooths each target by
  a learned scale.
- :mod:`~torchregress.experimental.sls`: super-level-set regression, the smallest region of
  several targets without a density, and its conformal calibration.
- :mod:`~torchregress.experimental.multisource`: spline heads that put the scales of several
  surveys of the same objects on a common one.
- :mod:`~torchregress.experimental.wifi`: a density ratio as a linear combination of trained
  ones, with the standard errors of its weights.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_SUBMODULES = {
    "drift",
    "imbalanced",
    "latent",
    "multiple_testing",
    "multisource",
    "ppi_selection",
    "quantile",
    "semi_supervised",
    "sls",
    "wifi",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_SUBMODULES)


__all__ = sorted(_LAZY_SUBMODULES)
