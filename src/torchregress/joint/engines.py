"""Per-target predictive distributions, the first stage of the Sklar route.

A :class:`MarginalEngine` predicts each target on its own;
:class:`~torchregress.joint.JointRegressor` supplies the dependence between them.
"""

from __future__ import annotations

import math
from typing import Self

import torch
from torch import Tensor, nn
from torch.distributions import Distribution

from .._parameters import Shown
from .._rows import not_fitted
from ..distributions import QuantileDistribution, marginal
from ..losses.mdn import MixtureDensityLoss
from ..models._residual import ResidualNetwork
from ..utils.numerics import (
    full_precision,
    inverse_softplus,
    learns,
    normal_icdf,
    pinball,
    seeded,
)
from ..utils.validation import refuse_missing
from ._common import train
from ._heads import bounded_means

__all__ = ["MarginalEngine", "MixtureNetworkEngine", "QuantileNetworkEngine"]


class MarginalEngine(Shown):
    """Interface for a model that predicts each target alone.

    Wrap a tabular foundation model, boosted quantiles or any other per-target
    predictor by implementing two methods; :class:`JointRegressor` supplies the
    dependence between targets. ``predict`` returns one univariate distribution with
    batch shape ``[n, d]``: a ``Normal``, a
    :class:`~torchregress.distributions.QuantileDistribution`, a ``mixture``, or any
    other with a ``cdf``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.joint import JointRegressor, MarginalEngine
        >>> class LinearGaussian(MarginalEngine):  # least squares, one noise level per target
        ...     def fit(self, x, y, mask=None):
        ...         self.coef = torch.linalg.lstsq(x, y - y.mean(dim=0)).solution
        ...         self.offset = y.mean(dim=0)
        ...         self.std = (x @ self.coef + self.offset - y).std(dim=0)
        ...         return self
        ...     def predict(self, x):
        ...         return Normal(x @ self.coef + self.offset, self.std)
        ...
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(300, 2)
        >>> y = x @ torch.tensor([[1.0, 0.5], [0.0, 1.0]]) + 0.3 * torch.randn(300, 2)
        >>> model = JointRegressor("sklar", marginals=LinearGaussian(), max_epochs=20, device="cpu")
        >>> model.fit(x, y).marginal_engine_
        'LinearGaussian'
    """

    def fit(self, x: Tensor, y: Tensor, mask: Tensor | None = None) -> MarginalEngine:
        """Fit on features ``[N, p]`` and targets ``[N, d]``, which :class:`JointRegressor` gives
        in standard units (``mask``: observed entries)."""
        raise NotImplementedError

    def predict(self, x: Tensor) -> Distribution:
        """Univariate distributions with batch shape ``[n, d]`` for the rows of ``x``."""
        raise NotImplementedError


class _NetworkEngine(MarginalEngine):
    """One network from the features to per-target distribution parameters.

    Shared scaffolding of the built-in engines: the training budget, the seed, the
    early-stopping split and the masked loss.  A subclass gives the output width per
    target, the initial output-layer bias (the output weights start at zero, so
    every row starts at the same distribution), the per-entry loss ``[b, d]`` of the
    parameters ``[b, d, m]`` and the distributions they describe.  Missing
    targets are left out of the loss: it is the mean over the observed entries.
    """

    _name = "network engine"
    _width: int  # network outputs per target

    def __init__(
        self,
        hidden_dim: int,
        n_blocks: int,
        max_epochs: int,
        patience: int,
        batch_size: int,
        lr: float,
        weight_decay: float,
        val_fraction: float,
        seed: int,
    ) -> None:
        self.hidden_dim, self.n_blocks = int(hidden_dim), int(n_blocks)
        self.max_epochs, self.patience, self.batch_size = max_epochs, patience, batch_size
        self.lr, self.weight_decay = lr, weight_decay
        self.val_fraction, self.seed = val_fraction, seed
        self._net: ResidualNetwork | None = None

    def _initial_bias(self) -> Tensor:
        """Output-layer bias of one target ``[_width]`` (float64)."""
        raise NotImplementedError

    def _entry_loss(self, params: Tensor, y: Tensor) -> Tensor:
        """Loss of each entry ``[b, d]`` from parameters ``[b, d, _width]``."""
        raise NotImplementedError

    def _distribution(self, params: Tensor) -> Distribution:
        raise NotImplementedError

    def _params(self, x: Tensor) -> Tensor:
        """Parameters ``[b, d, _width]`` of the rows of ``x``."""
        assert self._net is not None
        return self._net(x).unflatten(-1, (-1, self._width))  # type: ignore[no-any-return]

    @learns
    def fit(self, x: Tensor, y: Tensor, mask: Tensor | None = None) -> Self:
        """Fit on ``x [N, p]`` and ``y [N, d]``; the caller's torch RNG state is left as it was."""
        observed = torch.ones_like(y, dtype=torch.bool) if mask is None else mask
        refuse_missing(f"{type(self).__name__}.fit", "y", y, observed)
        with seeded(self.seed):
            self._fit(x, torch.where(observed, y, 0.0), observed)
        return self

    def _fit(self, x: Tensor, y: Tensor, observed: Tensor) -> None:
        gen = torch.Generator().manual_seed(self.seed)
        n, d = y.shape
        net = ResidualNetwork(x.shape[1], d * self._width, self.hidden_dim, self.n_blocks)
        net.to(x.device, x.dtype)
        with torch.no_grad():
            net.last.weight.zero_()
            net.last.bias.copy_(self._initial_bias().repeat(d))
        self._net = net
        perm = torch.randperm(n, generator=gen).to(x.device)
        val, rows = perm.tensor_split([max(1, int(round(self.val_fraction * n)))])

        def loss(idx: Tensor) -> Tensor:
            entry = self._entry_loss(self._params(x[idx]), y[idx])
            keep = observed[idx].to(entry.dtype)
            return (entry * keep).sum() / keep.sum().clamp_min(1.0)

        train(
            net,
            lambda idx: loss(rows[idx.to(rows.device)]),
            int(rows.numel()),
            lambda: loss(val),
            max_epochs=self.max_epochs,
            patience=self.patience,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            generator=gen,
            clip_norm=10.0,
            skip_nonfinite=True,
            name=f"the {self._name}",
        )

    @full_precision
    def predict(self, x: Tensor) -> Distribution:
        if self._net is None:
            raise not_fitted(self, "fit(x, y)")
        with torch.no_grad():
            return self._distribution(self._params(x))


class QuantileNetworkEngine(_NetworkEngine):
    """Built-in marginal engine: one network predicting a grid of quantiles per target.

    Trained with the pinball loss on ``n_quantiles`` equally spaced levels; missing
    targets are left out of the loss.  It predicts a
    :class:`~torchregress.distributions.QuantileDistribution` (a CDF linear between the
    quantiles, with exponential tails).

    Args:
        n_quantiles: Size of the quantile grid (levels ``k / (K + 1)``).
        hidden_dim, n_blocks: Width of the residual network, and its number of blocks.
        max_epochs, patience, batch_size, lr, weight_decay: Training budget.
        val_fraction: Rows held out for early stopping.
        seed: Seed of the initialisation, the split and the shuffling.

    Example:
        >>> import torch
        >>> from torchregress.joint import QuantileNetworkEngine
        >>> _ = torch.manual_seed(0)
        >>> x, y = torch.randn(300, 2), torch.randn(300, 3)
        >>> engine = QuantileNetworkEngine(n_quantiles=9, hidden_dim=16, max_epochs=5).fit(x, y)
        >>> engine.predict(x[:4]).batch_shape  # one distribution per row and target
        torch.Size([4, 3])
    """

    _name = "quantile engine"

    def __init__(
        self,
        n_quantiles: int = 31,
        *,
        hidden_dim: int = 128,
        n_blocks: int = 2,
        max_epochs: int = 300,
        patience: int = 30,
        batch_size: int = 256,
        lr: float = 2e-3,
        weight_decay: float = 1e-5,
        val_fraction: float = 0.15,
        seed: int = 0,
    ) -> None:
        if n_quantiles < 3:
            raise ValueError("n_quantiles must be at least 3")
        self.n_quantiles = self._width = int(n_quantiles)
        super().__init__(
            hidden_dim,
            n_blocks,
            max_epochs,
            patience,
            batch_size,
            lr,
            weight_decay,
            val_fraction,
            seed,
        )

    def _levels(self, like: Tensor) -> Tensor:
        """The levels, made on the device of ``like`` (no host copy: CUDA-graph capturable)."""
        k = self.n_quantiles
        return torch.arange(1, k + 1, dtype=like.dtype, device=like.device) / (k + 1)

    def _initial_bias(self) -> Tensor:
        # The standard normal quantiles for every row (targets are standardised by
        # the caller): the first level and the softplus pre-images of the increments.
        grid = normal_icdf(self._levels(torch.empty(0, dtype=torch.float64)))
        return torch.cat([grid[:1], inverse_softplus(grid.diff().clamp_min(1e-4))])

    def _params(self, x: Tensor) -> Tensor:
        # First level plus positive increments: quantiles cannot cross.
        raw = super()._params(x)
        first, steps = raw[..., :1], nn.functional.softplus(raw[..., 1:])
        return torch.cat([first, first + steps.cumsum(-1)], dim=-1)

    def _entry_loss(self, params: Tensor, y: Tensor) -> Tensor:
        return pinball(params, y.unsqueeze(-1), self._levels(params)).mean(-1)

    def _distribution(self, params: Tensor) -> QuantileDistribution:
        return QuantileDistribution(self._levels(params), params, validate_args=False)


class MixtureNetworkEngine(_NetworkEngine):
    r"""Built-in marginal engine: one network predicting a Gaussian mixture per target.

    For each target :math:`j` the network outputs ``n_components`` logits, means and
    scale pre-activations, read as a :class:`~torchregress.losses.MixtureDensityLoss`
    with one target reads its output, and is trained by the sum over targets of the
    marginal negative log densities :math:`-\sum_j \log f_j(y_j \mid x)` (the mean over
    the observed entries: missing targets are left out of the loss).

    The output weights start at zero, so every row starts at the same mixture: equal
    weights, means at the normal quantiles :math:`\Phi^{-1}((k - 1/2)/K)` shrunk so
    that the mixture has unit variance, and standard deviations of 0.5 (targets are
    standardised by the caller).  Distinct means break the symmetry between
    components, which identical components would keep for ever.

    With the default of five components the model follows skewed and heavy-tailed marginals
    (3, 5 and 8 components are within 0.04 nats per target of each other on three data sets).
    ``min_std`` is in units of the standardised target: a component narrower than one
    hundredth of its spread is a spike on a few training points, and the floor keeps the
    density bounded when values repeat. No component is wider than 1.25 times the largest
    deviation of its target from the training mean, or centred further away than that: beyond
    the data, a component of small weight costs the likelihood nothing and gives absurd draws.

    Args:
        n_components: Mixture components per target, ``K``.
        hidden_dim, n_blocks: Width of the residual network, and its number of blocks.
        min_std: Floor on the component standard deviations.
        max_epochs, patience, batch_size, lr, weight_decay: Training budget.
        val_fraction: Rows held out for early stopping.
        seed: Seed of the initialisation, the split and the shuffling.

    Example:
        >>> import torch
        >>> from torchregress.joint import MixtureNetworkEngine
        >>> _ = torch.manual_seed(0)
        >>> x, y = torch.randn(300, 2), torch.randn(300, 3)
        >>> engine = MixtureNetworkEngine(n_components=2, hidden_dim=16, max_epochs=5).fit(x, y)
        >>> engine.predict(x[:4]).cdf(torch.zeros(4, 3)).shape
        torch.Size([4, 3])
    """

    _name = "mixture engine"

    def __init__(
        self,
        n_components: int = 5,
        *,
        hidden_dim: int = 128,
        n_blocks: int = 2,
        min_std: float = 1e-2,
        max_epochs: int = 300,
        patience: int = 30,
        batch_size: int = 256,
        lr: float = 2e-3,
        weight_decay: float = 1e-5,
        val_fraction: float = 0.15,
        seed: int = 0,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be at least 1")
        if not min_std > 0:
            raise ValueError("min_std must be positive")
        self.n_components, self.min_std = int(n_components), float(min_std)
        self._mdn = MixtureDensityLoss(self.n_components, min_std=self.min_std)
        self._width = self._mdn.n_outputs
        self._range: tuple[Tensor, Tensor] | None = None  # of the means, [d, 1] each
        super().__init__(
            hidden_dim,
            n_blocks,
            max_epochs,
            patience,
            batch_size,
            lr,
            weight_decay,
            val_fraction,
            seed,
        )

    def _initial_bias(self) -> Tensor:
        k = self.n_components
        std = 0.5
        centres = normal_icdf((torch.arange(k, dtype=torch.float64) + 0.5) / k)
        spread = centres.square().mean().sqrt()
        means = centres * (math.sqrt(1.0 - std**2) / spread) if k > 1 else centres
        raw_std = inverse_softplus(torch.full((k,), std - self.min_std, dtype=torch.float64))
        return torch.cat([torch.zeros(k, dtype=torch.float64), means, raw_std])

    def _params(self, x: Tensor) -> Tensor:
        assert self._range is not None
        low, high = (t.to(x.device) for t in self._range)
        return bounded_means(self._mdn, super()._params(x), low, high)

    def _entry_loss(self, params: Tensor, y: Tensor) -> Tensor:
        return -self._mdn.distribution(params).log_prob(y.unsqueeze(-1))

    def _distribution(self, params: Tensor) -> Distribution:
        return marginal(self._mdn.distribution(params), 0)

    def _fit(self, x: Tensor, y: Tensor, observed: Tensor) -> None:
        centre = y.sum(0) / observed.sum(0).clamp_min(1)
        spread = torch.where(observed, (y - centre).abs(), 0.0).amax(0)
        bound = (1.25 * spread).clamp_min(2.0 * self.min_std).unsqueeze(-1)  # [d, 1]
        self._mdn.max_std = bound.unsqueeze(-1)  # standard deviations are [b, d, K, 1]
        self._range = centre.unsqueeze(-1) - bound, centre.unsqueeze(-1) + bound
        super()._fit(x, y, observed)
