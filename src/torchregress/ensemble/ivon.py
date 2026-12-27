"""IVON: an optimizer that learns a Gaussian posterior over the weights."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import Tensor
from torch.distributions import Independent, Normal

__all__ = ["IVON"]

_WINDOW = 1000  # steps that the average of the curvature spans at least


class IVON(torch.optim.Optimizer):
    r"""Variational inference over the weights at the cost of Adam (Shen et al. 2024).

    IVON (improved variational online Newton) minimizes the variational objective of a
    Gaussian posterior with one variance per weight,

    .. math::
        \mathcal L(m, \sigma) = N\, \mathbb E_{\theta \sim \mathcal N(m, \sigma^2)}
        \bigl[\bar\ell(\theta)\bigr]
        + \mathrm{KL}\bigl(\mathcal N(m, \sigma^2) \,\|\, \mathcal N(0, \sigma_p^2)\bigr),

    where :math:`\bar\ell` is the **mean negative log-likelihood per row** and :math:`N` the
    number of training rows. At its minimum the precision :math:`\tau = 1 / \sigma^2` of a
    weight is that of the prior plus the mean curvature of the total loss. Each step evaluates
    the gradient :math:`\hat g` of :math:`\bar\ell` at weights
    :math:`\theta = m + \sigma \epsilon` drawn from the posterior, reads the curvature from the
    same gradient, and takes a Newton step:

    .. math::
        \hat\tau &= 1 / \sigma_p^2 + N \hat g \, (\theta - m) / \sigma^2 \\
        \tau &\leftarrow \tau + \rho (\hat\tau - \tau)
             + \tfrac12 \rho^2 (\hat\tau - \tau)^2 / \tau,
             \qquad \sigma^2 \leftarrow 1 / \tau \\
        g &\leftarrow \beta g + (1 - \beta) \hat g \\
        m &\leftarrow m - \alpha \cos^2\!\Bigl(\frac{\pi t}{2 T}\Bigr)
             \frac{\sigma^2}{\sigma_0^2}
             \Bigl(\frac{g}{1 - \beta^{t + 1}} + \frac{m}{N \sigma_p^2}\Bigr)

    at the steps :math:`t = 0, \dots, T - 1`. The quadratic term keeps :math:`\tau` positive.
    The estimates :math:`\hat\tau` are noisy, so their average spans a third of the training,
    or 1,000 steps if that is more: :math:`\rho = 1 / \max(T / 3, 1000)`. A shorter average lets
    the variances run away. Between steps the parameters hold the mean :math:`m`.
    In the paper :math:`\tau = \lambda (h + \delta)`, with the effective sample size
    :math:`\lambda = N`, a curvature :math:`h` per row and a weight decay :math:`\delta`.

    The gradients of a Gaussian likelihood with a learned variance have no bound: clip them
    inside the closure (``torch.nn.utils.clip_grad_norm_``), at a norm that few batches reach,
    because clipped gradients understate the curvature.

    Args:
        params: Parameters, or parameter groups, as for any torch optimizer.
        lr: Learning rate :math:`\alpha`. It falls to zero over the training, with no scheduler,
            so that the mean comes to rest. As with SGD, the steps follow the scale of the loss:
            standardize the targets.
        n_data: Number of training rows :math:`N`.
        n_steps: Number of steps of the training :math:`T`: epochs times batches per epoch. After
            them the mean stays.
        momentum: Decay rate :math:`\beta` of the average of the gradient.
        prior_std: Standard deviation :math:`\sigma_p` of the prior on each weight.
        init_std: Standard deviation :math:`\sigma_0` of the posterior at the start. The average
            starts there, and 5% of the first precision is left at the end, or more after a
            training of less than 3,000 steps. So the weights on which the data say nothing end
            at :math:`4.5\, \sigma_0` or less.
        n_samples: Draws of the weights, and so gradients, per step.

    Example:
        >>> import torch
        >>> from torch import nn
        >>> from torchregress.ensemble import IVON, posterior_predictive
        >>> from torchregress.losses import GaussianNLLLoss
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(200, 3)
        >>> y = x.sum(1, keepdim=True) + 0.3 * torch.randn(200, 1)
        >>> net, loss_fn = nn.Linear(3, 2), GaussianNLLLoss()
        >>> optimizer = IVON(net.parameters(), n_data=len(x), n_steps=300)
        >>> def closure():  # called once per draw of the weights
        ...     optimizer.zero_grad()
        ...     loss = loss_fn(net(x), y)
        ...     loss.backward()
        ...     return loss
        >>> for _ in range(300):
        ...     loss = optimizer.step(closure)
        >>> dist = posterior_predictive(
        ...     net, x, loss_fn.distribution, posterior=optimizer.posterior()
        ... )
        >>> dist.batch_shape
        torch.Size([200, 1])

    References:
        Shen, Daheim, Cong, Nickl, Marconi, Bazan, Yokota, Gurevych, Cremers, Khan &
        Möllenhoff (2024). Variational Learning is Effective for Large Deep Networks. *ICML*.
        https://arxiv.org/abs/2402.17641

        Lin, Schmidt & Khan (2020). Handling the Positive-Definite Constraint in the Bayesian
        Learning Rule. *ICML*. https://arxiv.org/abs/2002.10060
    """

    def __init__(
        self,
        params: Any,
        lr: float = 0.2,
        *,
        n_data: int,
        n_steps: int,
        momentum: float = 0.9,
        prior_std: float = 1.0,
        init_std: float = 0.05,
        n_samples: int = 1,
    ) -> None:
        positive = {
            "n_data": n_data,
            "n_steps": n_steps,
            "prior_std": prior_std,
            "init_std": init_std,
            "n_samples": n_samples,
        }
        for name, value in positive.items():
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if not 0 <= momentum < 1:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        self.n_samples = int(n_samples)
        defaults = {
            "lr": lr,
            "n_data": n_data,
            "n_steps": n_steps,
            "momentum": momentum,
            "prior_std": prior_std,
            "init_std": init_std,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], Any]) -> Any:  # ty: ignore[incompatible-method-override]
        """One update of the posterior.

        Args:
            closure: Clears the gradients, evaluates the loss, calls ``backward()`` and returns
                the loss. It is called ``n_samples`` times, each time with other weights in the
                parameters.

        Returns:
            The mean loss over the draws.
        """
        closure = torch.enable_grad()(closure)
        slots = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad:
                    state = self.state[p]
                    if not state:
                        state["step"] = 0
                        state["momentum"] = torch.zeros_like(p)
                        state["precision"] = torch.full_like(p, group["init_std"] ** -2)
                    gradient, curvature = torch.zeros_like(p), torch.zeros_like(p)
                    slots.append((group, p, p.clone(), state["precision"], gradient, curvature))
        total = 0.0
        for _ in range(self.n_samples):
            for _, p, mean, precision, _, _ in slots:
                torch.normal(mean, precision.rsqrt(), out=p)
            loss = closure()
            total = total + (loss.detach() if isinstance(loss, Tensor) else loss) / self.n_samples
            for _, p, mean, precision, gradient, curvature in slots:
                if p.grad is not None:
                    gradient.add_(p.grad, alpha=1.0 / self.n_samples)
                    curvature.add_(p.grad * (p - mean) * precision, alpha=1.0 / self.n_samples)
        for group, p, mean, precision, gradient, curvature in slots:
            state, prior = self.state[p], group["prior_std"] ** -2
            beta, n_data, n_steps = group["momentum"], group["n_data"], group["n_steps"]
            decay = math.cos(0.5 * math.pi * min(state["step"] / n_steps, 1.0)) ** 2
            state["step"] += 1
            state["momentum"].lerp_(gradient, 1.0 - beta)
            change = (prior + n_data * curvature - precision) / max(n_steps / 3, _WINDOW)
            precision.add_(change + 0.5 * change.square() / precision)
            slope = state["momentum"] / (1.0 - beta ** state["step"]) + prior / n_data * mean
            p.copy_(mean - group["lr"] * decay * slope / (group["init_std"] ** 2 * precision))
        return total

    @torch.no_grad()
    def posterior(self, params: Iterable[Tensor] | None = None) -> Independent:
        r"""The posterior :math:`\mathcal N(m, \sigma^2)` over the parameter vector.

        Args:
            params: The parameters in the order of the vector. Default: the order in which the
                optimizer got them. With several parameter groups, pass ``net.parameters()``.
        """
        if params is None:
            if len(self.param_groups) > 1:
                raise ValueError("several parameter groups: pass params=net.parameters()")
            params = self.param_groups[0]["params"]
        loc, scale = [], []
        for p in params:
            if p in self.state:
                std = self.state[p]["precision"].rsqrt()
            else:  # a frozen weight, which no step has changed
                std = torch.full_like(p, torch.finfo(p.dtype).tiny)
            loc.append(p.detach().reshape(-1).clone())
            scale.append(std.reshape(-1))
        if not loc:
            raise ValueError("no parameters")
        weights = Normal(torch.cat(loc), torch.cat(scale), validate_args=False)
        return Independent(weights, 1, validate_args=False)
