r"""Layers that hold many networks in one: BatchEnsemble and variational weights."""

from __future__ import annotations

import math
from functools import partial
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Normal, kl_divergence

__all__ = ["BatchEnsembleLinear", "VariationalLinear"]


class BatchEnsembleLinear(nn.Module):
    r"""One linear layer for ``n_members`` networks, which share its weight matrix.

    Member :math:`m` scales the inputs and the outputs by vectors of its own (Wen et al.
    2020), so that sixteen members cost little more memory than one network:

    .. math::
        y_m = \bigl(W (x \circ r_m)\bigr) \circ s_m + b_m

    An input ``[N, in_features]`` goes to every member, an input ``[N, M, in_features]`` holds
    one row per member; the output is ``[N, M, out_features]``. Fit every member to the
    targets, and predict with their mixture.

    Args:
        in_features: Size of the inputs.
        out_features: Size of the outputs.
        n_members: Number of members :math:`M`.
        bias: Learn an offset :math:`b_m` per member.
        device: Device of the parameters.
        dtype: Data type of the parameters.

    Example:
        >>> import torch
        >>> from torch import nn
        >>> from torchregress.distributions import mixture
        >>> from torchregress.ensemble import BatchEnsembleLinear
        >>> from torchregress.losses import GaussianNLLLoss
        >>> net = nn.Sequential(BatchEnsembleLinear(3, 32), nn.ReLU(), BatchEnsembleLinear(32, 2))
        >>> loss_fn = GaussianNLLLoss()
        >>> x, y = torch.randn(8, 3), torch.randn(8, 1)
        >>> out = net(x)  # [rows, members, mean and spread]
        >>> loss = loss_fn(out, y.unsqueeze(1).expand(-1, 16, -1))  # every member fits y
        >>> mixture(loss_fn.distribution(out), dim=1).batch_shape
        torch.Size([8, 1])

    References:
        Wen, Tran & Ba (2020). BatchEnsemble: An Alternative Approach to Efficient Ensemble
        and Lifelong Learning. *ICLR*. https://arxiv.org/abs/2002.06715
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_members: int = 16,
        bias: bool = True,
        device: Any = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        kw: dict[str, Any] = {"device": device, "dtype": dtype}
        self.in_features = in_features
        self.out_features = out_features
        self.n_members = n_members
        self.weight = nn.Parameter(torch.empty(out_features, in_features, **kw))
        self.input_scale = nn.Parameter(torch.empty(n_members, in_features, **kw))
        self.output_scale = nn.Parameter(torch.empty(n_members, out_features, **kw))
        self.bias = nn.Parameter(torch.empty(n_members, out_features, **kw)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Weights and offsets as in ``nn.Linear``, and random signs for the scales."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        with torch.no_grad():
            for scale in (self.input_scale, self.output_scale):
                scale.bernoulli_(0.5).mul_(2.0).sub_(1.0)
        if self.bias is not None:
            bound = 1.0 / math.sqrt(max(self.in_features, 1))
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """Outputs of every member, ``[N, M, out_features]``."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        elif x.dim() != 3 or x.shape[1] != self.n_members:
            raise ValueError(
                f"expected inputs [N, {self.in_features}] or "
                f"[N, {self.n_members}, {self.in_features}], got {list(x.shape)}"
            )
        out = F.linear(x * self.input_scale, self.weight) * self.output_scale
        return out if self.bias is None else out + self.bias

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"n_members={self.n_members}, bias={self.bias is not None}"
        )


class VariationalLinear(nn.Module):
    r"""Linear layer with a Gaussian posterior over each weight (Bayes by backprop).

    The weights have the posterior :math:`q(w) = \mathcal N(\mu, \sigma^2)`, learned with the
    network, and the prior :math:`p(w) = \mathcal N(0, \sigma_p^2)`. Every call draws new
    weights: it samples the outputs, whose law given ``x`` is Gaussian (the local
    reparameterization trick), which gives less noisy gradients than sampling the weights.
    Train on the evidence lower bound, for ``n`` training rows:

    .. math::
        \mathcal L = \frac{1}{|B|} \sum_{i \in B} -\log p(y_i \mid x_i, w)
        + \frac1n \sum_{\text{layers}} \mathrm{KL}(q \,\|\, p)

    and predict with :func:`~torchregress.ensemble.posterior_predictive`.

    Args:
        in_features: Size of the inputs.
        out_features: Size of the outputs.
        bias: Learn an offset, with a posterior of its own.
        prior_std: Standard deviation :math:`\sigma_p` of the prior.
        device: Device of the parameters.
        dtype: Data type of the parameters.

    Example:
        >>> import torch
        >>> from torch import nn
        >>> from torchregress.ensemble import VariationalLinear, posterior_predictive
        >>> from torchregress.losses import GaussianNLLLoss
        >>> net = nn.Sequential(VariationalLinear(3, 32), nn.ReLU(), VariationalLinear(32, 2))
        >>> loss_fn = GaussianNLLLoss()
        >>> x, y = torch.randn(8, 3), torch.randn(8, 1)
        >>> kl = sum(m.kl_divergence() for m in net.modules() if isinstance(m, VariationalLinear))
        >>> loss = loss_fn(net(x), y) + kl / len(x)
        >>> posterior_predictive(net, x, loss_fn.distribution, n_samples=20).mean.shape
        torch.Size([8, 1])

    References:
        Blundell, Cornebise, Kavukcuoglu & Wierstra (2015). Weight Uncertainty in Neural
        Networks. *ICML*. https://arxiv.org/abs/1505.05424

        Kingma, Salimans & Welling (2015). Variational Dropout and the Local
        Reparameterization Trick. *NeurIPS*. https://arxiv.org/abs/1506.02557
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        prior_std: float = 1.0,
        device: Any = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not prior_std > 0:
            raise ValueError(f"prior_std must be positive, got {prior_std}")
        kw: dict[str, Any] = {"device": device, "dtype": dtype}
        self.in_features = in_features
        self.out_features = out_features
        self.prior_std = float(prior_std)
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features, **kw))
        self.weight_log_sigma = nn.Parameter(torch.empty(out_features, in_features, **kw))
        self.bias_mu = nn.Parameter(torch.empty(out_features, **kw)) if bias else None
        self.bias_log_sigma = nn.Parameter(torch.empty(out_features, **kw)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Glorot means, zero offsets, and posterior standard deviations of 0.05."""
        nn.init.xavier_normal_(self.weight_mu)
        nn.init.constant_(self.weight_log_sigma, -3.0)
        if self.bias_mu is not None and self.bias_log_sigma is not None:
            nn.init.zeros_(self.bias_mu)
            nn.init.constant_(self.bias_log_sigma, -3.0)

    def forward(self, x: Tensor) -> Tensor:
        """Outputs under one draw of the weights per row, ``[..., out_features]``."""
        mean = F.linear(x, self.weight_mu, self.bias_mu)
        bias = None if self.bias_log_sigma is None else (2.0 * self.bias_log_sigma).exp()
        variance = F.linear(x.square(), (2.0 * self.weight_log_sigma).exp(), bias)
        std = variance.clamp_min(torch.finfo(variance.dtype).tiny).sqrt()
        return mean + std * torch.randn_like(mean)

    def kl_divergence(self) -> Tensor:
        r""":math:`\mathrm{KL}(q \,\|\, p)`, summed over the weights of the layer."""
        law = partial(Normal, validate_args=False)
        prior = law(self.weight_mu.new_zeros(()), self.prior_std)
        total = kl_divergence(law(self.weight_mu, self.weight_log_sigma.exp()), prior).sum()
        if self.bias_mu is not None and self.bias_log_sigma is not None:
            posterior = law(self.bias_mu, self.bias_log_sigma.exp())
            total = total + kl_divergence(posterior, prior).sum()
        return cast(Tensor, total)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias_mu is not None}, prior_std={self.prior_std}"
        )
