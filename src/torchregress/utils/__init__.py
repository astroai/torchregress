"""Bases for densities and features on an interval.

Features for :class:`~torchregress.inference.DistributionPPI`, whose averages describe a
distribution, and for densities of your own.
"""

from .bases import HistogramBasis
from .bspline import BSplineDensityBasis

__all__ = ["BSplineDensityBasis", "HistogramBasis"]
