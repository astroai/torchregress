"""Constraint-aware model components."""

from .heads import BoundedHead, NonCrossingSort, NonNegativeHead, SimplexHead, SpectralNormWrapper
from .projections import (
    active_set_qp,
    project_monotone_cdf,
    project_simplex,
    project_simplex_euclidean,
)

__all__ = [
    "NonNegativeHead",
    "BoundedHead",
    "SimplexHead",
    "NonCrossingSort",
    "SpectralNormWrapper",
    "active_set_qp",
    "project_monotone_cdf",
    "project_simplex",
    "project_simplex_euclidean",
]
