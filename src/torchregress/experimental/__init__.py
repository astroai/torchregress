"""Research-track methods: useful, tested, but their API and defaults may change.

Everything here backs ongoing papers (SAGE-Reg, shift-factored transport,
latent labels, drift budgets). Nothing under ``torchregress.experimental`` is
covered by the deprecation policy: a name can change or move between minor
releases. Stable code lives in the other top-level modules.

Submodules (imported lazily):

- :mod:`~torchregress.experimental.latent`: latent-label likelihood, measurement
  and selection heads, physics model with an orthogonal residual, LOSO evaluation.
- :mod:`~torchregress.experimental.semi_supervised`: SAGE-Reg teacher-student
  training, agreement weighting, doubly robust pseudo-label loss.
- :mod:`~torchregress.experimental.ppi_selection`: PPI bounds when gold labels
  were selected on the label.
- :mod:`~torchregress.experimental.drift`: conformal thresholds under a declared
  drift of ``p(y | x)``, budget audits, environment thresholds.
- :mod:`~torchregress.experimental.joint_tta`: joint distributional test-time
  adaptation (:class:`JointDistributionalTTA`).
- :mod:`~torchregress.experimental.multiple_testing`: Benjamini--Hochberg and e-BH
  false-discovery-rate control, higher criticism, rank p-values against null draws.
- :mod:`~torchregress.experimental.transport`: shift-factored predictive
  transport (SPT).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_SUBMODULES = {
    "drift",
    "joint_tta",
    "latent",
    "multiple_testing",
    "ppi_selection",
    "semi_supervised",
    "transport",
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
