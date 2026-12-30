"""Conversions shared by the metric tests."""

import numpy as np
import torch
from torch.distributions import Normal


def t(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float64))


def normal(mean, std) -> Normal:
    return Normal(t(mean), t(std))
