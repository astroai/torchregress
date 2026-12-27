"""What the library takes from zuko, which switches PyTorch's checks of the parameters and values of
all distributions off when it is imported: here they are left as they were."""
# ruff: noqa: E402, F401, TID251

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
    MonotonicRQSTransform,
    MonotonicTransform,
)
from zuko.utils import unpack

Distribution.set_default_validate_args(_checks)
