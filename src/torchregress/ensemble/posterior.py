r"""Predictions that average over uncertain weights.

A posterior over the weights of a network is a distribution over its parameter vector,
``torch.nn.utils.parameters_to_vector(net.parameters())``. :class:`SWAG`, :func:`laplace` and
:class:`~torchregress.ensemble.IVON` build one, and :func:`posterior_predictive` averages the
predictions over it. Without one it averages over the network's own randomness: dropout or
:class:`~torchregress.ensemble.VariationalLinear` layers.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.distributions import (
    Distribution,
    LowRankMultivariateNormal,
    MultivariateNormal,
    kl_divergence,
)
from torch.func import functional_call, jacrev, jvp, vmap
from torch.nn.modules.batchnorm import _NormBase
from torch.nn.utils import parameters_to_vector
from torch.utils._pytree import tree_leaves

from ..distributions._special import _lower_factor
from ..distributions.operators import mixture
from ..utils.numerics import own_gradients, row_blocks, to_f64

__all__ = ["SWAG", "laplace", "posterior_predictive"]


Head = Callable[[Any], Distribution]


# --------------------------------------------------------------------------- prediction


def posterior_predictive(
    net: nn.Module,
    x: Tensor,
    head: Head,
    *,
    posterior: Distribution | None = None,
    n_samples: int = 50,
    linearize: bool = False,
) -> Distribution:
    r"""Mixture of the predictions of ``n_samples`` random versions of a network.

    .. math::
        p(y \mid x) = \int p(y \mid x, \theta)\, q(\theta)\, d\theta
        \approx \frac1S \sum_{s=1}^S p(y \mid x, \theta_s), \qquad \theta_s \sim q

    ``posterior`` is :math:`q`, a distribution over the parameter vector of ``net``: from
    :class:`~torchregress.ensemble.IVON`, :class:`SWAG` or :func:`laplace`. Without it, the
    passes differ by the network's own randomness: dropout stays on (MC dropout; Gal &
    Ghahramani 2016) and :class:`~torchregress.ensemble.VariationalLinear` layers draw their
    weights. Batch normalization always uses its running statistics.

    Args:
        net: The network. Its parameters and its train or eval mode are left as they are.
        x: Inputs, one per row.
        head: Maps the output of ``net`` to a distribution, such as ``loss_fn.distribution``.
            It carries the noise of the targets; the weights only carry the uncertainty about
            the fit.
        posterior: Distribution over ``parameters_to_vector(net.parameters())``, event ``[P]``.
        n_samples: Number of passes :math:`S`.
        linearize: Replace the network by its first-order expansion in the weights,
            :math:`f(x, \hat\theta) + J (\theta_s - \hat\theta)`. Use it with the
            :func:`laplace` posterior of a whole network (Immer et al. 2021); for a last
            linear layer it changes nothing.

    Returns:
        A mixture with the batch and event shapes of ``head(net(x))``.

    Example:
        >>> import torch
        >>> from torch import nn
        >>> from torchregress.ensemble import posterior_predictive
        >>> from torchregress.losses import GaussianNLLLoss
        >>> net = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 2))
        >>> x = torch.randn(5, 3)
        >>> dist = posterior_predictive(net, x, GaussianNLLLoss().distribution)  # MC dropout
        >>> dist.mean.shape, bool((dist.variance > 0).all())
        (torch.Size([5, 1]), True)

    References:
        Gal & Ghahramani (2016). Dropout as a Bayesian Approximation: Representing Model
        Uncertainty in Deep Learning. *ICML*. https://arxiv.org/abs/1506.02142

        Immer, Korzepa & Bauer (2021). Improving Predictions of Bayesian Neural Nets via
        Local Linearization. *AISTATS*. https://arxiv.org/abs/2008.08400
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}")
    if posterior is None:
        with _mode(net, train=True):
            outputs = [net(x) for _ in range(n_samples)]
        if n_samples > 1 and all(map(torch.equal, *map(tree_leaves, outputs[:2]))):
            raise ValueError(
                "two passes gave the same output: the network has no dropout or variational "
                "layer, so pass posterior="
            )
    else:
        params = dict(net.named_parameters())
        size = sum(p.numel() for p in params.values())
        if posterior.batch_shape or posterior.event_shape != (size,):
            raise ValueError(
                f"the network has {size} parameters, but the posterior has batch shape "
                f"{list(posterior.batch_shape)} and event shape {list(posterior.event_shape)}"
            )
        draw = posterior.rsample if posterior.has_rsample else posterior.sample

        def call(theta: dict[str, Tensor]) -> Any:
            return functional_call(net, theta, (x,))

        outputs = []
        with _mode(net, train=False):
            for _ in range(n_samples):
                theta = _unflatten(draw(), params)
                if linearize:
                    step = {name: theta[name] - p for name, p in params.items()}
                    out, change = jvp(call, (params,), (step,))
                    outputs.append(out + change)
                else:
                    outputs.append(call(theta))
    return mixture([head(out) for out in outputs])


@contextmanager
def _mode(net: nn.Module, *, train: bool) -> Iterator[None]:
    """Train or eval mode, but for normalization layers, which stay in eval mode; every
    module gets its own mode back on exit."""
    modes = {module: module.training for module in net.modules()}
    net.train(train)
    for module in modes:
        if isinstance(module, _NormBase):
            module.eval()
    try:
        yield
    finally:
        for module, was_training in modes.items():
            module.training = was_training


def _unflatten(vector: Tensor, params: dict[str, nn.Parameter]) -> dict[str, Tensor]:
    """The inverse of ``parameters_to_vector``, as a dict for ``functional_call``."""
    parts = vector.split([p.numel() for p in params.values()])
    return {name: part.view_as(p) for part, (name, p) in zip(parts, params.items())}


# --------------------------------------------------------------------------- Laplace


@own_gradients
def laplace(
    net: nn.Module,
    x: Tensor,
    head: Head,
    *,
    prior_precision: float | None = None,
    n_samples: int = 64,
) -> MultivariateNormal:
    r"""Gaussian posterior over the weights of a trained network, from the curvature.

    Meant for the last layer (Daxberger et al. 2021): pass that layer as ``net`` and its
    inputs as ``x``. At the trained weights :math:`\hat\theta`,

    .. math::
        q(\theta) = \mathcal N\bigl(\hat\theta,\, (H + \delta I)^{-1}\bigr), \qquad
        H = \sum_n J_n^\top \Lambda_n J_n,

    with :math:`J_n` the Jacobian of the outputs for row :math:`n` in the weights and
    :math:`\Lambda_n` the Fisher information of the predicted distribution about these
    outputs. This is the exact posterior when the outputs are linear in the weights, the
    noise is Gaussian with a known variance, and :math:`\hat\theta` maximizes the penalized
    likelihood. ``H`` is ``[P, P]``, so ``net`` should have at most a few thousand weights.

    Args:
        net: The trained layer or small network; its weights are not changed.
        x: Its training inputs, one per row (for a last layer, the features).
        head: Maps the outputs ``[N, Q]`` of ``net`` to a distribution, such as
            ``loss_fn.distribution``. For a network trained on squared errors, pass
            ``lambda out: Normal(out, sigma)``.
        prior_precision: Precision :math:`\delta` of the prior
            :math:`\mathcal N(0, \delta^{-1} I)`. Default: the value that maximizes the
            evidence, :math:`\delta = \gamma / \lVert\hat\theta\rVert^2` with
            :math:`\gamma = \sum_i \lambda_i / (\lambda_i + \delta)` over the eigenvalues of
            :math:`H` (MacKay 1992).
        n_samples: Draws of the targets per row for :math:`\Lambda_n`, only used for families
            whose Kullback-Leibler divergence torch does not know (such as mixtures).

    Returns:
        A :class:`~torch.distributions.MultivariateNormal` over the ``P`` weights, for
        :func:`posterior_predictive`.

    Example:
        >>> import torch
        >>> from torch import nn
        >>> from torchregress.ensemble import laplace, posterior_predictive
        >>> from torchregress.losses import GaussianNLLLoss
        >>> body = nn.Sequential(nn.Linear(3, 16), nn.Tanh())
        >>> last = nn.Linear(16, 2)  # mean and spread; train nn.Sequential(body, last)
        >>> head = GaussianNLLLoss().distribution
        >>> x_train, x_test = torch.randn(200, 3), torch.randn(5, 3)
        >>> with torch.no_grad():
        ...     posterior = laplace(last, body(x_train), head)
        ...     dist = posterior_predictive(last, body(x_test), head, posterior=posterior)
        >>> posterior.event_shape, dist.batch_shape
        (torch.Size([34]), torch.Size([5, 1]))

    References:
        MacKay (1992). A Practical Bayesian Framework for Backpropagation Networks. *Neural
        Computation* 4, 448-472. https://doi.org/10.1162/neco.1992.4.3.448

        Daxberger, Kristiadi, Immer, Eschenhagen, Bauer & Hennig (2021). Laplace Redux:
        Effortless Bayesian Deep Learning. *NeurIPS*. https://arxiv.org/abs/2106.14806

        Immer, Palumbo, Marx & Vogt (2023). Effective Bayesian Heteroscedastic Regression
        with Deep Neural Networks. *NeurIPS*. https://doi.org/10.52202/075280-2349
    """
    if prior_precision is not None and not prior_precision > 0:
        raise ValueError(f"prior_precision must be positive, got {prior_precision}")
    params = {name: p.detach() for name, p in net.named_parameters()}
    weights = parameters_to_vector(params.values())
    with _mode(net, train=False), torch.no_grad():
        out = net(x)
    if out.dim() != 2 or len(out) != len(x):
        raise ValueError(f"net must return outputs [N, Q], got {list(out.shape)}")
    information = to_f64(_output_information(head, out, n_samples))

    def outputs(theta: dict[str, Tensor], row: Tensor) -> Tensor:
        return functional_call(net, theta, (row.unsqueeze(0),)).squeeze(0)

    hessian = information.new_zeros(len(weights), len(weights))
    with _mode(net, train=False), torch.no_grad():
        for rows in row_blocks(len(x), out.shape[1] * len(weights)):
            blocks = vmap(jacrev(outputs), in_dims=(None, 0))(params, x[rows])
            jacobian = to_f64(torch.cat([b.flatten(2) for b in blocks.values()], -1))
            weighted = information[rows] @ jacobian  # [n, Q, P]
            hessian += jacobian.flatten(0, 1).T @ weighted.flatten(0, 1)
    eigenvalues, vectors = torch.linalg.eigh(0.5 * (hessian + hessian.T))
    eigenvalues = eigenvalues.clamp_min(0.0)
    delta = (
        _evidence_precision(eigenvalues, to_f64(weights))
        if prior_precision is None
        else float(prior_precision)
    )
    factor = _lower_factor(vectors * (eigenvalues + delta).rsqrt())
    return MultivariateNormal(weights, scale_tril=factor.to(weights), validate_args=False)


def _output_information(head: Head, out: Tensor, n_samples: int) -> Tensor:
    """Fisher information ``[N, Q, Q]`` of ``head(out)`` about the outputs ``[N, Q]``.

    The curvature of ``KL(head(out) || head(f))`` at ``f = out`` where torch knows the
    divergence, else the mean outer product of the scores of ``n_samples`` draws.
    """
    with torch.enable_grad():
        free = out.detach().requires_grad_()
        here, moved = head(out.detach()), head(free)
        try:
            divergence = kl_divergence(here, moved)
        except NotImplementedError:
            information = out.new_zeros(*out.shape, out.shape[1])
            for _ in range(n_samples):
                log_prob = moved.log_prob(here.sample()).sum()
                (score,) = torch.autograd.grad(log_prob, free, retain_graph=True)
                information += score.unsqueeze(2) * score.unsqueeze(1) / n_samples
            return information
        (slope,) = torch.autograd.grad(divergence.sum(), free, create_graph=True)
        columns = [
            torch.autograd.grad(slope[:, q].sum(), free, retain_graph=True)[0]
            for q in range(out.shape[1])
        ]
        return torch.stack(columns, 1).detach()


def _evidence_precision(eigenvalues: Tensor, weights: Tensor) -> float:
    """Prior precision that maximizes the Laplace evidence, by MacKay's fixed point."""
    norm = float(weights.square().sum())
    if norm == 0.0:
        raise ValueError("every weight is zero: pass prior_precision=")
    delta = 1.0
    for _ in range(200):
        previous = delta
        delta = float((eigenvalues / (eigenvalues + delta)).sum()) / norm
        if abs(delta - previous) <= 1e-8 * previous:
            break
    if not delta > 0:
        raise ValueError("the outputs do not depend on the weights: pass prior_precision=")
    return delta


# --------------------------------------------------------------------------- SWAG


class SWAG(nn.Module):
    r"""Gaussian posterior over the weights from the path of the optimizer (Maddox et al. 2019).

    After the network has converged, go on training with a constant learning rate and call
    :meth:`update_parameters` at regular intervals, such as every epoch. The posterior has the
    mean and the covariance of the visited weights :math:`\theta_1, \dots, \theta_T`, the
    latter as the average of a diagonal and of a rank-:math:`K` estimate:

    .. math::
        q(\theta) = \mathcal N\Bigl(\bar\theta,\; \tfrac12 \operatorname{diag}(s^2)
        + \tfrac{1}{2 (K - 1)} D D^\top\Bigr)

    with :math:`s^2` the variances of the weights and :math:`D` the last :math:`K` deviations
    from the running mean. The learning rate sets the width of this posterior: choose it on
    held-out likelihood.

    Args:
        net: The network; only the number of its parameters is used here.
        rank: Number :math:`K` of deviations kept, each as large as the network.

    Example:
        >>> import torch
        >>> from torch import nn
        >>> from torchregress.ensemble import SWAG, posterior_predictive
        >>> from torchregress.losses import GaussianNLLLoss
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(200, 3)
        >>> y = x.sum(1, keepdim=True) + 0.3 * torch.randn(200, 1)
        >>> net, loss_fn = nn.Linear(3, 2), GaussianNLLLoss()
        >>> optimizer = torch.optim.SGD(net.parameters(), lr=0.05)
        >>> swag = SWAG(net)
        >>> for step in range(400):
        ...     optimizer.zero_grad()
        ...     rows = torch.randint(200, (32,))
        ...     loss_fn(net(x[rows]), y[rows]).backward()
        ...     optimizer.step()
        ...     if step >= 200 and step % 10 == 0:
        ...         swag.update_parameters(net)
        >>> dist = posterior_predictive(net, x, loss_fn.distribution, posterior=swag.posterior())
        >>> dist.batch_shape
        torch.Size([200, 1])

    Note:
        Several SWAG posteriors from independent runs make a MultiSWAG (Wilson & Izmailov
        2020): ``mixture([posterior_predictive(...), ...])``.

    References:
        Maddox, Garipov, Izmailov, Vetrov & Wilson (2019). A Simple Baseline for Bayesian
        Uncertainty in Deep Learning. *NeurIPS*. https://arxiv.org/abs/1902.02476

        Wilson & Izmailov (2020). Bayesian Deep Learning and a Probabilistic Perspective of
        Generalization. *NeurIPS*. https://arxiv.org/abs/2002.08791
    """

    n_averaged: Tensor
    mean: Tensor
    squares: Tensor
    deviations: Tensor

    def __init__(self, net: nn.Module, rank: int = 20) -> None:
        super().__init__()
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 2:
            raise ValueError(f"rank must be an integer of at least 2, got {rank!r}")
        weights = parameters_to_vector(net.parameters()).detach()
        self.rank = rank
        self.register_buffer("n_averaged", torch.zeros((), dtype=torch.long))
        self.register_buffer("mean", torch.zeros_like(weights))
        self.register_buffer("squares", torch.zeros_like(weights))  # sum of squared deviations
        self.register_buffer("deviations", weights.new_zeros(rank, len(weights)))

    @torch.no_grad()
    def update_parameters(self, net: nn.Module) -> None:
        """Add the current weights of ``net`` to the statistics."""
        weights = parameters_to_vector(net.parameters())
        n = int(self.n_averaged)
        before = weights - self.mean
        self.mean += before / (n + 1)
        after = weights - self.mean
        self.squares += before * after
        self.deviations[n % self.rank] = after
        self.n_averaged += 1

    def posterior(self) -> LowRankMultivariateNormal:
        """The Gaussian over ``parameters_to_vector(net.parameters())``."""
        n = int(self.n_averaged)
        if n < 2:
            raise RuntimeError("SWAG needs two sets of weights: call update_parameters(net) first")
        k = min(n, self.rank)
        factor = self.deviations[:k].T / math.sqrt(2.0 * (k - 1))
        diagonal = (self.squares / (2.0 * n)).clamp_min(1e-30)
        mean = cast(Tensor, self.mean)
        return LowRankMultivariateNormal(mean, factor, diagonal, validate_args=False)

    def extra_repr(self) -> str:
        return f"rank={self.rank}"
