"""Predictive distributions, and the operators that combine them.

Every prediction is a :class:`torch.distributions.Distribution`. This package adds what
:mod:`torch.distributions` lacks:

- :class:`Empirical`, :class:`QuantileDistribution` and :class:`Histogram` wrap
  predictive draws, quantile sets and binned densities, so they are scored like any
  other distribution;
- flexible-shape families (:class:`SkewNormal`, :class:`SkewT`,
  :class:`JohnsonSU`, :class:`SinhArcsinh`, :class:`GEV`,
  :class:`AsymmetricLaplace`, :class:`ZeroInflatedPoisson`),
  :class:`StudentTMixture` and :class:`FlowDistribution`;
- pytree registration of every torch and torchregress distribution, so ``vmap``,
  ``torch.export`` and :func:`tree_map` treat a distribution as a tree of tensors;
- seven operators that take and return distributions: :func:`mixture`, :func:`convolve`,
  :func:`propagate`, :func:`censor`, :func:`truncate`, :func:`marginal` and :func:`condition`;
- :func:`to_table` and :func:`from_table`, which store predictions as tensor
  columns plus string metadata (a FITS or Parquet table as it is);
- :func:`cdf`, :func:`quantile` and :func:`interval`, the central prediction interval, of any
  of them, and :func:`contains`, membership in it (or in a calibrated conformal set).
"""

# _affine and _recalibrated register the classes calibrators return as pytree nodes, so
# that tables of calibrated predictions read back.
from . import _affine, _recalibrated  # noqa: F401
from .empirical import Empirical, Histogram, QuantileDistribution
from .families import (
    GEV,
    AsymmetricLaplace,
    JohnsonSU,
    SinhArcsinh,
    SkewNormal,
    SkewT,
    ZeroInflatedPoisson,
)
from .flow import FlowDistribution
from .intervals import cdf, contains, interval, quantile
from .operators import censor, condition, convolve, marginal, mixture, truncate
from .propagation import propagate
from .pytree import tree_map
from .student_t_mixture import StudentTMixture
from .table import from_table, to_table

__all__ = [
    "GEV",
    "AsymmetricLaplace",
    "Empirical",
    "FlowDistribution",
    "Histogram",
    "JohnsonSU",
    "QuantileDistribution",
    "SinhArcsinh",
    "SkewNormal",
    "SkewT",
    "StudentTMixture",
    "ZeroInflatedPoisson",
    "cdf",
    "censor",
    "condition",
    "contains",
    "convolve",
    "from_table",
    "interval",
    "marginal",
    "mixture",
    "propagate",
    "quantile",
    "to_table",
    "tree_map",
    "truncate",
]
