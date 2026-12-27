"""The networks that :class:`~torchregress.joint.JointRegressor` trains (private)."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.distributions import Distribution
from torch.types import _size

from ..distributions.empirical import Empirical
from ..distributions.flow import FlowDistribution
from ..distributions.pytree import _register
from ..distributions.student_t_mixture import StudentTMixture
from ..losses.gaussian import LowRankGaussianLoss, MultivariateGaussianLoss
from ..losses.mdn import MixtureDensityLoss
from ..metrics.distribution import energy_score
from ..models._residual import ResidualNetwork
from ..models.flows import create_flow_model
from ..utils.numerics import lbfgs, median, row_blocks, to_f64, units_of
from .dependence import GaussianCopula
from .predictive import JointPredictive, as_joint

VALIDATION_DRAWS = 16  # fixed draws per validation row for the energy head
_TINY = 1e-12  # least variance of a target, over that of its values: a constant target has none


class Head(nn.Module):
    """A network that turns standardised features into a distribution over the targets."""

    supports_missing = False

    def distribution(self, x: Tensor) -> Distribution:
        raise NotImplementedError

    def predictive(self, x: Tensor) -> JointPredictive:
        return as_joint(self.distribution(x))

    def loss(self, x: Tensor, y: Tensor, mask: Tensor | None) -> Tensor:
        """Mean negative log density of the observed targets."""
        return -self.predictive(x).log_prob(y, mask).mean()

    def validation(
        self, x: Tensor, y: Tensor, mask: Tensor | None, seed: int
    ) -> Callable[[], Tensor]:
        """The loss on the validation rows, as a function of the current weights."""
        return lambda: self.loss(x, y, mask)


class GaussianHead(Head):
    """One Gaussian: :class:`~torchregress.losses.MultivariateGaussianLoss`, or
    :class:`~torchregress.losses.LowRankGaussianLoss` with ``rank``.

    The output layer starts at zero, so training starts from independent targets of variance 1.
    Its rows for the low-rank factor start small instead: the slope of ``V V^T`` is zero at 0.
    """

    supports_missing = True

    def __init__(
        self, in_dim: int, d: int, hidden_dim: int, n_blocks: int, rank: int | None
    ) -> None:
        super().__init__()
        self.nll = (
            MultivariateGaussianLoss(d, min_std=1e-4)
            if rank is None
            else LowRankGaussianLoss(d, rank, min_std=1e-4)
        )
        self.net = ResidualNetwork(in_dim, self.nll.n_outputs, hidden_dim, n_blocks)
        last = self.net.last
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if rank is not None:
            factor = slice(d, d * (1 + rank))
            nn.init.normal_(last.weight.data[factor], 0.0, 1e-2 / math.sqrt(hidden_dim))
            nn.init.normal_(last.bias.data[factor], 0.0, 1e-2)

    def distribution(self, x: Tensor) -> Distribution:
        return self.nll.distribution(self.net(x))

    def loss(self, x: Tensor, y: Tensor, mask: Tensor | None) -> Tensor:
        return self.nll(self.net(x), y, mask)


def bounded_means(
    mdn: MixtureDensityLoss, output: Tensor, low: Tensor | float, high: Tensor | float
) -> Tensor:
    """``output`` for ``mdn`` with the component means clamped to ``[low, high]``."""
    k = mdn.n_components
    end = k + k * mdn.n_targets
    means = output[..., k:end].clamp(min=low).clamp(max=high)
    return torch.cat([output[..., :k], means, output[..., end:]], dim=-1)


class MixtureHead(Head):
    """Mixture density network (Gaussian components; exact missing-target densities).

    No component is centred outside the range of the (standardised) training targets, and
    none has an average variance beyond that range squared: ``max_std`` bounds both. A
    component of small weight with a huge spread or a far-away mean costs the likelihood
    nothing and ruins the draws.
    """

    supports_missing = True

    def __init__(
        self,
        in_dim: int,
        d: int,
        hidden_dim: int,
        n_blocks: int,
        n_components: int,
        max_std: float,
    ) -> None:
        super().__init__()
        self.bound = float(max_std)
        self.mdn = MixtureDensityLoss(
            n_components, d, "full" if d <= 8 else "diagonal", max_std=max_std
        )
        self.net = ResidualNetwork(in_dim, self.mdn.n_outputs, hidden_dim, n_blocks)

    def distribution(self, x: Tensor) -> Distribution:
        return self.mdn.distribution(bounded_means(self.mdn, self.net(x), -self.bound, self.bound))


class FlowHead(Head):
    """Conditional neural spline flow on the standardised targets."""

    def __init__(
        self,
        in_dim: int,
        d: int,
        hidden_dim: int,
        n_blocks: int,
        n_transforms: int,
    ) -> None:
        super().__init__()
        self.net = ResidualNetwork(in_dim, hidden_dim, hidden_dim, n_blocks)
        self.flow = create_flow_model(d, hidden_dim, n_transforms=n_transforms)

    def distribution(self, x: Tensor) -> FlowDistribution:
        return FlowDistribution(self.flow, self.net(x))


def robust_location_scale(y: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
    """Per-target median and 3 times the normalised MAD of the observed values ``[d]``, or 3
    times their standard deviation where the MAD is zero (repeated values)."""
    centre = median(y, 0, mask=observed)
    mad = 1.4826 * median((y - centre).abs(), 0, mask=observed)
    varies = mad > torch.finfo(y.dtype).eps * centre.abs()
    return centre, 3.0 * torch.where(varies, mad, units_of(y, observed, still=1e-6)[1])


def _student_errors(z: Tensor) -> tuple[float, Tensor, Tensor]:
    """The centred Student-t of largest likelihood for the rows ``z [n, d]``: its degrees of
    freedom, the root of its scale matrix ``[d, d]`` and the weight of each row ``[n, 1]``.

    EM (Lange et al. 1989) for each of eight values of the degrees of freedom, all above two, so
    that the variance is finite.
    """
    d = z.shape[1]
    fits = []
    weight = torch.ones_like(z[:, :1])
    for df in (50.0, 20.0, 10.0, 7.0, 5.0, 4.0, 3.0, 2.5):
        for _ in range(10):
            rows = weight.sqrt() * z
            spread = rows.square().mean(0).sqrt()
            spread = torch.where(spread > 0, spread, 1.0)  # a constant target has no errors
            root = spread.unsqueeze(1) * GaussianCopula().fit(rows).predictive(1).scale_tril[0]
            distance = torch.linalg.solve_triangular(root, z.mT, upper=False).square().sum(0)
            weight = ((df + d) / (df + distance)).unsqueeze(1)
        law = StudentTMixture(z.new_zeros(1), z.new_zeros(1, d), scale_tril=root[None], df=df)
        fits.append((float(law.log_prob(z).mean()), df, root, weight))
    _, df, root, weight = max(fits, key=lambda fit: fit[0])
    return df, root, weight


class GaussianProcessHead(Head):
    r"""Exact Gaussian process regression with Student-t errors, for a few thousand rows at most.

    Each target is a constant, a linear trend and a smooth function (Mat\'ern 5/2, one length
    per feature) with the covariance

    .. math::
        \operatorname{Cov}\big(f_j(x), f_j(x')\big) = \sigma_j^2 \Big[1 + a\, \frac{x^\top x'}{p}
        + \Big(1 + r + \frac{r^2}{3}\Big) e^{-r}\Big],
        \qquad r^2 = 5 \sum_{k=1}^p \frac{(x_k - x'_k)^2}{\ell_k^2},

    plus errors of variance :math:`\lambda_j \sigma_j^2 / w_i` in row :math:`i`.  The targets
    share :math:`a` and the lengths.  These maximise the marginal likelihood, with :math:`w = 1`
    and each target clamped to three robust standard deviations about its median, times a
    log-normal prior on each length around :math:`\sqrt p`.  Then :math:`\lambda_j` and
    :math:`\sigma_j` maximise the leave-one-out log score of their target (Rasmussen and Williams
    2006, section 5.4.2), a multivariate Student-t is fitted to the leave-one-out residuals, and
    the weights :math:`w_i` it gives to the rows enter the next of three rounds.  A glitch of a
    sensor then does not bend the functions around it.

    All but the lengths is in closed form, and in double precision: the coefficients of a
    function that is known almost without noise are large.  ``y`` must be complete; the predicted
    law also scores rows with missing targets.
    """

    supports_missing = True

    def __init__(self, x: Tensor, y: Tensor) -> None:
        super().__init__()
        self.x, y = to_f64(x), to_f64(y)
        self.loc, self.scale = units_of(y)
        y = (y - self.loc) / self.scale
        center, reach = robust_location_scale(y, torch.ones_like(y, dtype=torch.bool))
        near = y.clamp(center - reach, center + reach)
        *lengths, self.trend, _ = self._search(near[:, y.any(0)])  # a constant target has no say
        self.lengths = torch.stack(lengths)
        signal = self._covariance(self.x, self.lengths, self.trend)
        weight = torch.ones_like(y[:, :1])
        for _ in range(3):
            residuals = self._solve(signal, y, weight)
            self.df, self.root, weight = _student_errors(residuals)

    def _search(self, y: Tensor) -> Tensor:
        """The lengths, the trend and one noise that maximise the marginal likelihood."""
        (n, p), d = self.x.shape, y.shape[1]
        centre = 0.5 * math.log(p)

        def loss(theta: Tensor) -> Tensor:
            *_, trend, noise = theta.exp()
            covariance = self._covariance(self.x, theta[:p].exp(), trend)
            root = torch.linalg.cholesky_ex(covariance + torch.diag((noise + 1e-6).expand(n)))[0]
            size = torch.linalg.solve_triangular(root, y, upper=False).square().mean(0)
            prior = ((theta[:p] - centre) / 0.7).square().sum()
            prior = prior + ((theta[p:] - start[p:]) / 3.0).square().sum()
            fit = n * size.clamp(min=_TINY).log().sum() + prior
            return (0.5 * fit + d * root.diagonal().log().sum()) / (n * max(d, 1))

        start = torch.tensor([centre] * p + [0.0, -2.0]).to(self.x)
        return lbfgs(loss, start, max_iter=50, tolerance_grad=1e-5, tolerance_change=1e-7).exp()

    def _covariance(self, x: Tensor, lengths: Tensor, trend: Tensor) -> Tensor:
        """Covariance ``[m, n]`` of the functions at ``x [m, p]`` and at the training rows, for a
        target of size 1."""
        a, b = x / lengths, self.x / lengths
        square = a.square().sum(1, keepdim=True) + b.square().sum(1) - 2.0 * a @ b.mT
        r = (5.0 * square).clamp(min=1e-30).sqrt()  # not zero, where the root has no slope
        smooth = (1.0 + r + r.square() / 3.0) * torch.exp(-r)
        return 1.0 + trend / x.shape[1] * x @ self.x.mT + smooth

    def _solve(self, signal: Tensor, y: Tensor, weight: Tensor) -> Tensor:
        """The noise, the size and the coefficients of each target for errors of variance ``noise /
        weight``.  Returns the leave-one-out residuals ``[n, d]``, in units of the spread that the
        model predicts for a row of weight 1."""
        half = weight.sqrt()
        values, vectors = torch.linalg.eigh(half * signal * half.mT)
        noise = torch.logspace(-6.0, 3.0, 28).to(values)
        # The inverse of ``half signal half + noise``, for each noise: its eigenvalues and its
        # diagonal [n, 28], and its product with the targets [n, 28, d].
        inverse = 1.0 / (values.clamp(min=0.0).unsqueeze(1) + noise)
        diagonal = vectors.square() @ inverse
        solved = torch.einsum("ik,kl,kj->ilj", vectors, inverse, vectors.mT @ (half * y))
        size = (solved.square() / diagonal.unsqueeze(2)).mean(0).clamp(min=_TINY)
        best = (diagonal.log().mean(0).unsqueeze(1) - size.log()).argmax(0)
        targets = torch.arange(y.shape[1], device=best.device)
        solved, diagonal = solved[:, best, targets], diagonal[:, best]
        self.noise, self.size, self.inverse = noise[best], size[best, targets], inverse[:, best]
        self.coefficients, self.vectors = half * solved, half * vectors
        around = (1.0 / diagonal - self.noise).clamp(min=0.0) / weight + self.noise
        return solved / (half * diagonal) / (self.size * around).sqrt()

    def _moments(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Center and spread ``[m, d]`` of the targets at ``x [m, p]``."""
        covariance = self._covariance(x, self.lengths, self.trend)
        known = (covariance @ self.vectors).square() @ self.inverse
        variance = (2.0 + self.trend * x.square().mean(1)).unsqueeze(1) - known
        spread = (self.size * (variance.clamp(min=0.0) + self.noise)).sqrt()
        return self.loc + self.scale * (covariance @ self.coefficients), self.scale * spread

    def distribution(self, x: Tensor) -> StudentTMixture:
        blocks = [self._moments(to_f64(x[rows])) for rows in row_blocks(len(x), len(self.x))]
        center, spread = (torch.cat(parts).unsqueeze(1) for parts in zip(*blocks))
        root = spread.unsqueeze(-1) * self.root
        logits = x.new_zeros(len(x), 1)
        return StudentTMixture(logits, center.to(x), scale_tril=root.to(x), df=self.df)


def masked_energy_score(draws: Tensor, y: Tensor, mask: Tensor | None) -> Tensor:
    r"""Energy score of each row, ``draws [n, m, d]``, ``y [n, d]`` -> ``[n]``.

    .. math::
        \mathrm{ES}_i = \frac1m \sum_j \lVert y_i - g_{ij} \rVert
        - \frac{1}{2m(m-1)} \sum_{j \ne k} \lVert g_{ij} - g_{ik} \rVert,

    unbiased for :math:`\mathbb E\lVert Y' - y\rVert - \tfrac12 \mathbb E\lVert Y' - Y''\rVert`.
    With ``mask`` (``True`` = observed) the unobserved coordinates are set to zero in the
    draws and in ``y``, so the norms run over the observed coordinates of the row only: the
    energy score of the predictive marginal of the observed sub-vector, a proper score for
    that marginal.  A row with nothing observed scores zero.
    """
    if mask is not None:
        m = mask.to(draws.dtype)
        draws, y = draws * m.unsqueeze(1), y * m
    return energy_score(Empirical(draws, sample_dim=1, event_dims=1), y, reduction="none")


class EnergyHead(Head):
    r"""Engression generator :math:`\hat y = g(x, \varepsilon)`, trained by the energy score.

    Gaussian noise :math:`\varepsilon \sim \mathcal N(0, I_k)`, ``k = noise_dim``,
    enters every block of the network (Shen and Meinshausen 2024), but not its
    linear input layer: from there it is an additive noise that ignores ``x``, where
    training can stay for a long time.  The loss is :func:`masked_energy_score` of
    ``n_draws`` draws per row, averaged over the rows with at least one observed target.
    There is no density: the predictive has draws only.
    """

    supports_missing = True

    def __init__(
        self, in_dim: int, d: int, hidden_dim: int, n_blocks: int, noise_dim: int, n_draws: int
    ) -> None:
        super().__init__()
        self.d, self.noise_dim, self.n_draws = d, int(noise_dim), int(n_draws)
        self.net = ResidualNetwork(in_dim, d, hidden_dim, n_blocks, extra_dim=self.noise_dim)
        # Widest activation of one draw (input, hidden layers, output).
        self._width = in_dim + self.noise_dim + max(d, hidden_dim)

    def generate(self, x: Tensor, eps: Tensor) -> Tensor:
        """Draws ``[n, s, d]`` for features ``x [n, p]`` and noise ``eps [n, s, k]``."""
        return self.net(x.unsqueeze(1).expand(-1, eps.shape[1], -1), eps.to(x))  # type: ignore[no-any-return]

    def _noise(self, x: Tensor, n_draws: int, seed: int | None = None) -> Tensor:
        shape = (x.shape[0], n_draws, self.noise_dim)
        if seed is None:
            return torch.randn(shape, device=x.device, dtype=x.dtype)
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(shape, generator=generator, dtype=x.dtype).to(x.device)

    def draw(self, x: Tensor, n_draws: int) -> Tensor:
        """Draws ``[n, S, d]`` without gradients, in blocks of bounded memory."""
        blocks = row_blocks(n_draws, len(x) * self._width)
        with torch.no_grad():
            parts = [self.generate(x, self._noise(x, b.stop - b.start)) for b in blocks]
        return torch.cat(parts, dim=1)

    def predictive(self, x: Tensor) -> JointPredictive:
        return _GeneratedJoint(self, x)

    def _mean_score(self, x: Tensor, y: Tensor, mask: Tensor | None, eps: Tensor) -> Tensor:
        """Mean energy score over the rows with an observed target, for given noise."""
        es = masked_energy_score(self.generate(x, eps), y, mask)
        return es.mean() if mask is None else es.sum() / mask.any(-1).sum().clamp_min(1)

    def loss(self, x: Tensor, y: Tensor, mask: Tensor | None) -> Tensor:
        """Mean energy score of the observed targets, ``n_draws`` fresh draws per row."""
        return self._mean_score(x, y, mask, self._noise(x, self.n_draws))

    def validation(
        self, x: Tensor, y: Tensor, mask: Tensor | None, seed: int
    ) -> Callable[[], Tensor]:
        eps = self._noise(x, VALIDATION_DRAWS, seed)  # epochs are compared on the same draws
        return lambda: self._mean_score(x, y, mask, eps)

    def row_scores(self, x: Tensor, y: Tensor, mask: Tensor, scale: Tensor, seed: int) -> Tensor:
        """Energy score of each row ``[n]`` in units of ``scale [d]`` (the shift of a
        standardisation cancels), from the noise of ``validation``; ``NaN`` for a row with
        no observed target."""
        with torch.no_grad():
            draws = self.generate(x, self._noise(x, VALIDATION_DRAWS, seed)) * scale
            scores = masked_energy_score(draws, y * scale, mask)
        return torch.where(mask.any(-1), scores, math.nan)


class _GeneratedJoint(JointPredictive):
    """Draws of an energy head, whose network runs on fresh noise at every ``sample``."""

    def __init__(self, head: EnergyHead, x: Tensor) -> None:
        self.x, self.head = x, head
        super().__init__(x.shape[:1], torch.Size((head.d,)))

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(sample_shape)
        return self.head.draw(self.x, shape[:-2].numel()).movedim(1, 0).reshape(shape)


_register(
    _GeneratedJoint,
    lambda d: (("x",), [d.x], d.head),
    lambda c, head: _GeneratedJoint(head, c[0]),
)
