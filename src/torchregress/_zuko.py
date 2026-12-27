"""What the library takes from zuko, which switches PyTorch's checks of the parameters and values of
all distributions off when it is imported: here they are left as they were."""
# ruff: noqa: E402, F401, TID251

from typing import Any, cast

import torch
from torch import Tensor
from torch.distributions import Distribution

_checks = Distribution._validate_args

from zuko.distributions import DiagNormal, NormalizingFlow
from zuko.flows import (
    BPF,
    MAF,
    NSF,
    Flow,
    GeneralCouplingTransform,
    LazyTransform,
    MaskedAutoregressiveTransform,
    RealNVP,
    UnconditionalDistribution,
)
from zuko.lazy import UnconditionalTransform
from zuko.nn import MaskedLinear
from zuko.transforms import (
    AutoregressiveTransform,
    BoundedBernsteinTransform,
    DependentTransform,
    MonotonicAffineTransform,
    MonotonicTransform,
)
from zuko.transforms import MonotonicRQSTransform as ZukoRQSTransform
from zuko.utils import unpack

Distribution.set_default_validate_args(_checks)


class MonotonicRQSTransform(ZukoRQSTransform):  # type: ignore[misc]
    """zuko's rational-quadratic spline, with an inverse that is never NaN. The solution of the
    quadratic equation takes the root of a sum of squares here. As a difference, which is how
    zuko writes it, a few values near the knots of a steep spline come out below zero in single
    precision."""

    def _inverse(self, y: Tensor) -> Tensor:
        k: Any = self.searchsorted(self.vertical, y) - 1
        mask, x0, x1, y0, y1, d0, d1, s = self.bin(k)
        u = torch.where(mask, y - y0, 0.0) / (y1 - y0)
        gap = d0 * (1.0 - u) - d1 * u
        b = gap + 2.0 * s * u
        root = (gap.square() + 4.0 * s.square() * u * (1.0 - u)).sqrt()
        # Of the two forms of the solution, the one without a difference of almost equal numbers.
        top = torch.where(b < 0.0, root - b, 2.0 * s * u)
        z = top / torch.where(b < 0.0, 2.0 * (s - b), root + b)
        return cast(Tensor, torch.where(mask, x0 + z * (x1 - x0), y))
