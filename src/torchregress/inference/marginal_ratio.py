"""Posteriors of a few parameters of a simulator from learned likelihood-to-evidence ratios."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from functools import partial
from typing import cast

import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn
from torch.types import _size

from ..joint._common import TrainResult, flat_draws, train
from ..joint.predictive import JointPredictive
from ..losses.nre import NeuralRatioLoss
from ..models._residual import ResidualNetwork
from ..models.ratio import RatioClassifier
from ..utils.numerics import as_float, learns, row_blocks, seeded, to_tensor, units_of
from ..utils.validation import refuse_missing

__all__ = ["MarginalRatioEstimator", "RatioPosterior"]

#: ``log_ratio(theta [n, S, d], x [n, ...]) -> [n, S]``.
LogRatioFn = Callable[[Tensor, Tensor], Tensor]
#: Prior draws ``[M, d]`` or a sampler ``n -> [n, d]``.
PriorSource = Tensor | Callable[[int], Tensor]


def _marginal_key(marginal: int | Sequence[int], n_params: int) -> tuple[int, ...]:
    key = (int(marginal),) if isinstance(marginal, int) else tuple(int(i) for i in marginal)
    if not key:
        raise ValueError("a marginal must name at least one parameter")
    if len(set(key)) != len(key):
        raise ValueError(f"the parameters of a marginal must be distinct, got {key}")
    for i in key:
        if not 0 <= i < n_params:
            raise ValueError(f"parameter index {i} is outside [0, {n_params})")
    return key


class MarginalRatioEstimator(nn.Module):
    r"""Learns the posterior of chosen subsets ("marginals") of the parameters of a simulator.

    One classifier per marginal :math:`\theta_M` estimates the likelihood-to-evidence ratio

    .. math::
        r_M(\theta_M, x) = \frac{p(\theta_M, x)}{p(\theta_M)\, p(x)}
        = \frac{p(\theta_M \mid x)}{p(\theta_M)}

    by telling simulated pairs from shuffled ones. The other parameters never enter the
    classifier, because the simulator has already integrated them out: the cost depends on the
    size of the marginal and of the embedding of ``x``, not on the number of parameters. The
    heads are :class:`~torchregress.models.RatioClassifier` networks on one shared embedding of
    ``x``, each trained with its own :class:`~torchregress.losses.NeuralRatioLoss`.

    The training rows ``(theta, x)`` must be independent draws of the prior and the simulator,
    and :meth:`posterior` needs draws of the same prior. The negatives of a row are the
    parameters of ``K`` other rows of its batch. A batch of ``B`` rows costs ``B (K + 1)`` pairs
    per head, so a small ``K`` trains faster, but it can overfit when simulations are few. The
    ratio is amortised over the prior: there are no rounds that truncate the prior around one
    observation.

    Args:
        n_params: Number of parameters ``P`` in the training ``theta``.
        marginals: The marginals to learn: a parameter index for a 1-D marginal, a
            tuple of indices for a joint one, e.g. ``[0, 1, (0, 1)]``.
        observation_dim: Width of ``x`` (``[N, D]``) for the default embedding;
            ignored when ``embedding`` is given.
        embedding: Network mapping ``x [N, ...]`` to ``[N, embedding_dim]``
            (for structured observations: a CNN, a set encoder).  Default: a
            residual network of the size of the heads.
        embedding_dim: Output width of the embedding.
        hidden_dim, n_blocks: Width of every ratio head, and its number of residual blocks.
        criterion: ``"cnre"`` (default), ``"bce"`` or ``"multiclass"``, as in
            :class:`~torchregress.losses.NeuralRatioLoss`.  ``"multiclass"``
            (NRE-B) leaves the normalisation of the ratio free, so the density
            and the normalisation diagnostic of :class:`RatioPosterior` are then
            not meaningful.
        gamma: CNRE prior odds (``criterion="cnre"``).
        n_negatives: Negatives per row ``K``. Default: half the batch.

    Example:
        >>> import torch
        >>> from torchregress.inference import MarginalRatioEstimator
        >>> _ = torch.manual_seed(0)
        >>> theta = torch.randn(500, 10)  # prior draws
        >>> x = theta[:, :5] + 0.5 * torch.randn(500, 5)  # one simulation of each
        >>> estimator = MarginalRatioEstimator(10, [(0, 1)], observation_dim=5)
        >>> posterior = estimator.fit(theta, x, max_epochs=5).posterior(x[:3], theta)
        >>> posterior.sample((1000,)).shape
        torch.Size([1000, 3, 2])

    References:
        - Miller, B. K., Cole, A., Forré, P., Louppe, G., & Weniger, C. (2021). Truncated
          Marginal Neural Ratio Estimation. *NeurIPS*. https://arxiv.org/abs/2107.01214
        - Miller, B. K., Weniger, C., & Forré, P. (2022). Contrastive Neural Ratio Estimation.
          *NeurIPS*. https://arxiv.org/abs/2210.06170
    """

    theta_loc: Tensor
    theta_scale: Tensor
    x_loc: Tensor | None
    x_scale: Tensor | None

    def __init__(
        self,
        n_params: int,
        marginals: Sequence[int | Sequence[int]],
        observation_dim: int | None = None,
        *,
        embedding: nn.Module | None = None,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        n_blocks: int = 2,
        criterion: str = "cnre",
        gamma: float = 1.0,
        n_negatives: int | None = None,
    ) -> None:
        super().__init__()
        n_params = int(n_params)
        if n_params < 1:
            raise ValueError(f"n_params must be positive, got {n_params}")
        if isinstance(marginals, (int, str)) or not marginals:
            raise ValueError("marginals must be a non-empty list of index tuples")
        keys = [_marginal_key(m, n_params) for m in marginals]
        if len(set(keys)) != len(keys):
            raise ValueError(f"marginals must be distinct, got {keys}")
        if n_negatives is not None and int(n_negatives) < 1:
            raise ValueError(f"n_negatives must be at least 1, got {n_negatives}")
        embedding_dim = int(embedding_dim)
        if embedding is None:
            if observation_dim is None:
                raise ValueError("pass observation_dim for the default embedding, or an embedding")
            observation_dim = int(observation_dim)
            embedding = ResidualNetwork(
                observation_dim, embedding_dim, hidden_dim, n_blocks, normalize=False
            )
            self.register_buffer("x_loc", torch.zeros(observation_dim))
            self.register_buffer("x_scale", torch.ones(observation_dim))
        else:
            if not isinstance(embedding, nn.Module):
                raise TypeError(f"embedding must be a torch.nn.Module, got {type(embedding)}")
            self.x_loc = None
            self.x_scale = None
        self.n_params = n_params
        self.marginals: list[tuple[int, ...]] = keys
        self.embedding = embedding
        self.embedding_dim = embedding_dim
        self.n_negatives = None if n_negatives is None else int(n_negatives)
        self.ratio_losses = nn.ModuleList(
            NeuralRatioLoss(
                RatioClassifier(len(key), embedding_dim, hidden_dim=hidden_dim, n_blocks=n_blocks),
                criterion=criterion,
                gamma=gamma,
            )
            for key in keys
        )
        self.register_buffer("theta_loc", torch.zeros(n_params))
        self.register_buffer("theta_scale", torch.ones(n_params))
        self.training_result_: TrainResult | None = None

    def _index(self, marginal: int | Sequence[int] | None) -> int:
        if marginal is None:
            if len(self.marginals) == 1:
                return 0
            raise ValueError(f"name the marginal: this estimator has {self.marginals}")
        key = _marginal_key(marginal, self.n_params)
        try:
            return self.marginals.index(key)
        except ValueError:
            raise ValueError(
                f"marginal {key} was not trained; trained marginals: {self.marginals}"
            ) from None

    def head(self, marginal: int | Sequence[int]) -> RatioClassifier:
        """The ratio head of a marginal: a classifier on ``(theta_M, e(x))``."""
        return self._head(self._index(marginal))

    def _head(self, i: int) -> RatioClassifier:
        return cast(RatioClassifier, cast(NeuralRatioLoss, self.ratio_losses[i]).score)

    # ------------------------------------------------------------- features
    def embed(self, x: ArrayLike) -> Tensor:
        """Embedding ``e(x)`` of observations ``[N, ...]``, ``[N, embedding_dim]``."""
        x = to_tensor(x, device=self.theta_loc.device)
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        if self.x_loc is not None and self.x_scale is not None:
            x = (x - self.x_loc) / self.x_scale
        out = self.embedding(x.to(self.theta_loc) if x.is_floating_point() else x)
        if not isinstance(out, Tensor) or out.dim() != 2 or out.shape[1] != self.embedding_dim:
            shape = tuple(out.shape) if isinstance(out, Tensor) else type(out)
            raise ValueError(f"the embedding must return [N, {self.embedding_dim}], got {shape}")
        return out

    def _standard_theta(self, theta: Tensor, key: Sequence[int]) -> Tensor:
        """The parameters ``key`` in units of the prior, in the precision of the network."""
        loc, scale = self.theta_loc[list(key)], self.theta_scale[list(key)]
        return ((theta.to(loc.device) - loc) / scale).to(loc)

    def log_ratio(
        self, theta: ArrayLike, x: ArrayLike, marginal: int | Sequence[int] | None = None
    ) -> Tensor:
        r"""Estimated :math:`\log r_M(\theta_M, x)`, ``[n]`` or ``[n, S]``.

        The embedding of a row of ``x`` is computed once for all its candidates.

        Args:
            theta: Parameters of the marginal, in the order of its indices: one point per
                observation ``[n, len(M)]`` (or ``[n]`` for a 1-D marginal), or ``S``
                candidates per observation ``[n, S, len(M)]``.
            x: Observations ``[n, ...]``.
            marginal: A trained marginal (optional when there is only one).
        """
        i = self._index(marginal)
        key = self.marginals[i]
        d = len(key)
        theta, x = to_tensor(theta), to_tensor(x)
        if theta.dim() == 1:
            theta = theta.unsqueeze(-1)
        if theta.dim() not in (2, 3) or theta.shape[0] != x.shape[0] or theta.shape[-1] != d:
            raise ValueError(
                f"theta must be [n, {d}] or [n, S, {d}] for marginal {key} and n = {x.shape[0]} "
                f"observations, got {tuple(theta.shape)}"
            )
        emb = self.embed(x)
        candidates = theta if theta.dim() == 3 else theta.unsqueeze(1)
        candidates = self._standard_theta(candidates, key)
        blocks = row_blocks(len(emb), candidates.shape[1] * (d + self.embedding_dim))
        out = torch.cat([self._head(i)(candidates[b], emb[b].unsqueeze(1)) for b in blocks])
        return out if theta.dim() == 3 else out.squeeze(1)

    # -------------------------------------------------------------- training
    def loss(self, theta: ArrayLike, x: ArrayLike) -> Tensor:
        """Sum over marginals of the ratio losses on a batch (scalar).

        The negatives of a row are the parameters of ``K`` other rows, chosen at random for
        each marginal.

        Args:
            theta: Parameters ``[N, P]`` (N >= 2).
            x: Observations ``[N, ...]``.
        """
        theta, x = to_tensor(theta), to_tensor(x)
        if theta.dim() != 2 or theta.shape[1] != self.n_params:
            raise ValueError(f"theta must be [N, {self.n_params}], got {tuple(theta.shape)}")
        n = int(theta.shape[0])
        if x.shape[0] != n:
            raise ValueError(f"theta and x must have the same rows, got {n} and {x.shape[0]}")
        negatives = max(1, n // 2) if self.n_negatives is None else self.n_negatives
        emb = self.embed(x)
        total = emb.new_zeros(())
        for key, loss_fn in zip(self.marginals, self.ratio_losses):
            th = self._standard_theta(theta[:, list(key)], key)
            total = total + loss_fn(th, emb, negatives=negatives)
        return total

    @learns
    def fit(
        self,
        theta: ArrayLike,
        x: ArrayLike,
        *,
        max_epochs: int = 200,
        patience: int = 20,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        val_fraction: float = 0.1,
        standardize: bool = True,
        seed: int = 0,
    ) -> MarginalRatioEstimator:
        """Train every head and the embedding on simulations ``(theta, x)``.

        Mini-batch AdamW with early stopping on the loss of held-out rows (the
        trainer of :mod:`torchregress.joint`): the best validation checkpoint
        is restored and the module is left in eval mode.  The validation loss
        uses a fixed choice of negatives, so epochs are compared on the same
        pairs.  The caller's torch RNG state is left as it was.

        Args:
            theta: Parameters ``[N, P]``, independent prior draws.
            x: Simulated observations ``[N, ...]``, one per row of ``theta``.
            max_epochs, patience, batch_size, lr, weight_decay: Training budget.
            val_fraction: Rows held out for early stopping.
            standardize: Standardise ``theta`` (and ``x`` for the default
                embedding) with the training mean and standard deviation.
                The ratio is invariant to this reparametrisation.
            seed: Seed of the split, the shuffling and the negatives.

        Returns:
            ``self``; the training record is in ``training_result_``.
        """
        theta, x = to_tensor(theta), to_tensor(x)
        if theta.dim() != 2 or theta.shape[1] != self.n_params:
            raise ValueError(f"theta must be [N, {self.n_params}], got {tuple(theta.shape)}")
        n = int(theta.shape[0])
        if x.shape[0] != n:
            raise ValueError(f"theta and x must have the same rows, got {n} and {x.shape[0]}")
        refuse_missing("MarginalRatioEstimator.fit", "theta", theta)
        if self.x_loc is not None:  # an embedding of the user's may know what to do with gaps
            refuse_missing("MarginalRatioEstimator.fit", "x", x)
        if not 0.0 < val_fraction < 1.0:
            raise ValueError(f"val_fraction must lie in (0, 1), got {val_fraction}")
        n_val = max(2, int(round(val_fraction * n)))
        if n - n_val < 2:
            raise ValueError(f"need at least {n_val + 2} rows, got {n}")
        with seeded(seed):
            gen = torch.Generator().manual_seed(seed)
            perm = torch.randperm(n, generator=gen).to(theta.device)
            val, tr = perm[:n_val], perm[n_val:]
            if standardize:
                with torch.no_grad():
                    loc, scale = units_of(theta[tr])
                    self.theta_loc.copy_(loc)
                    self.theta_scale.copy_(scale)
                    if self.x_loc is not None and self.x_scale is not None:
                        loc, scale = units_of(x[tr].reshape(len(tr), -1))
                        self.x_loc.copy_(loc)
                        self.x_scale.copy_(scale)
            n_train = int(tr.numel())

            def batch_loss(rows: Tensor) -> Tensor:
                rows = tr[rows.to(tr.device)]
                if rows.numel() < 2:  # a last batch of one row: add its neighbour
                    pos = int((tr == rows[0]).nonzero()[0, 0])
                    rows = torch.cat([rows, tr[(pos + 1) % n_train].reshape(1)])
                return self.loss(theta[rows], x[rows])

            @seeded(seed + 1)
            def val_loss() -> Tensor:
                total, count = 0.0, 0
                for start in range(0, n_val, batch_size):
                    rows = val[start : start + batch_size]
                    if rows.numel() < 2:
                        rows = val[-2:]
                    total += float(self.loss(theta[rows], x[rows])) * len(rows)
                    count += len(rows)
                return torch.tensor(total / count)

            self.training_result_ = train(
                self,
                batch_loss,
                n_train,
                val_loss,
                max_epochs=max_epochs,
                patience=patience,
                batch_size=batch_size,
                lr=lr,
                generator=gen,
                weight_decay=weight_decay,
                name="the marginal ratio estimator",
            )
        return self

    # ------------------------------------------------------------- inference
    def posterior(
        self,
        x: ArrayLike,
        prior_samples: PriorSource,
        marginal: int | Sequence[int] | None = None,
        prior_log_prob: Callable[[Tensor], Tensor] | None = None,
        *,
        n_proposals: int = 4096,
        min_ess: float = 100.0,
    ) -> RatioPosterior:
        r"""Posterior of one marginal for observations ``x``, a :class:`RatioPosterior`.

        Args:
            x: Observations ``[n, ...]``.
            prior_samples: Draws of the training prior: ``[M, len(M)]`` for the
                marginal, ``[M, P]`` full parameter draws (the marginal's
                columns are taken; a marginal over all ``P`` parameters reads
                them in parameter order), or a sampler ``m -> [m, len(M)]`` called
                once with ``n_proposals``.
            marginal: A trained marginal (optional when there is only one).
            prior_log_prob: Log density of the prior of the marginal,
                ``[..., len(M)] -> [...]``; gives the posterior a density.
            n_proposals: Draws taken from a sampler.
            min_ess: Effective sample size below which :meth:`RatioPosterior.sample`
                warns.
        """
        i = self._index(marginal)
        key = self.marginals[i]
        if not callable(prior_samples):
            bank = to_tensor(prior_samples)
            if bank.dim() == 1:
                bank = bank.unsqueeze(-1)
            if bank.dim() == 2 and bank.shape[1] == self.n_params:
                bank = bank[:, list(key)]  # full draws are in parameter order
            prior: PriorSource = bank
        else:
            prior = prior_samples

        return RatioPosterior(
            partial(self.log_ratio, marginal=key),
            x,
            prior,
            prior_log_prob=prior_log_prob,
            n_proposals=n_proposals,
            min_ess=min_ess,
        )


class RatioPosterior(JointPredictive):
    r"""Posterior :math:`p(\vartheta \mid x) = p(\vartheta)\, r(\vartheta, x)` from a learned ratio.

    The joint distribution of the ``d`` parameters of a marginal for each of ``n``
    observations, built from a log-ratio function and a bank of ``M`` draws
    :math:`\vartheta_k \sim p(\vartheta)` of the prior the ratio was trained against.
    With :math:`r_{ik} = r(\vartheta_k, x_i)`:

    * ``sample``: sampling-importance-resampling, bank draws with probabilities
      :math:`r_{ik} / \sum_j r_{ij}` (no proposal correction: the bank is the prior).
      The draws repeat bank points; :meth:`effective_sample_size` says how many distinct
      draws they are worth, and ``sample`` warns when a row falls below ``min_ess``.
    * ``log_prob`` (when ``prior_log_prob`` is given):
      :math:`\log r(\vartheta, x_i) + \log p(\vartheta) - \log \hat Z_i`, with
      :math:`\hat Z_i = \frac1M \sum_k r_{ik}` from :meth:`normalisation`.
    * ``mean`` and ``covariance_matrix``: the importance-weighted moments of the bank,
      without resampling noise.

    The log ratios of the bank are computed once, without gradients.

    Args:
        log_ratio: ``log_ratio(theta [n, S, d], x [n, ...]) -> [n, S]``, the log ratio of
            ``S`` candidates per observation. For a
            :class:`~torchregress.models.RatioClassifier` ``clf`` trained with
            :class:`~torchregress.losses.NeuralRatioLoss`:
            ``lambda theta, x: clf(theta, x.unsqueeze(1))``.
        x: Observations ``[n, ...]``.
        prior_samples: Prior draws ``[M, d]`` (``[M]`` for ``d = 1``), or a sampler
            ``m -> [m, d]`` called once with ``n_proposals``.
        prior_log_prob: Prior log density ``[..., d] -> [...]``.  Without it the posterior
            has no density.
        n_proposals: Draws taken from a sampler.
        min_ess: Effective sample size below which ``sample`` warns.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.inference import RatioPosterior
        >>> _ = torch.manual_seed(0)
        >>> def log_ratio(theta, x):  # exact, for x ~ N(theta, 1) and theta ~ N(0, 1)
        ...     return (Normal(theta, 1.0).log_prob(x) - Normal(0.0, 2**0.5).log_prob(x)).sum(-1)
        ...
        >>> post = RatioPosterior(log_ratio, torch.tensor([[1.0]]), torch.randn(4096, 1))
        >>> round(float(post.mean.squeeze()), 1)  # exact posterior mean 0.5
        0.5
    """

    def __init__(
        self,
        log_ratio: LogRatioFn,
        x: ArrayLike,
        prior_samples: PriorSource,
        *,
        prior_log_prob: Callable[[Tensor], Tensor] | None = None,
        n_proposals: int = 4096,
        min_ess: float = 100.0,
    ) -> None:
        if not callable(log_ratio):
            raise TypeError("log_ratio must be callable: (theta [n, S, d], x [n, ...]) -> [n, S]")
        x = to_tensor(x)
        if x.dim() < 1 or x.shape[0] < 1:
            raise ValueError("x must be [n, ...] with n >= 1")
        if callable(prior_samples):
            with torch.no_grad():
                prior_samples = prior_samples(int(n_proposals))
        bank = as_float(prior_samples).detach()
        bank = bank.unsqueeze(-1) if bank.dim() == 1 else bank
        if bank.dim() != 2 or bank.shape[0] < 2:
            raise ValueError(f"prior draws must be [M, d] with M >= 2, got {tuple(bank.shape)}")
        if not bool(torch.isfinite(bank).all()):
            raise ValueError("prior draws must be finite")
        if not math.isfinite(float(min_ess)) or float(min_ess) < 0:
            raise ValueError(f"min_ess must be a finite non-negative number, got {min_ess}")
        self.prior_samples = bank
        self.x = x
        self.log_ratio = log_ratio
        self.prior_log_prob = prior_log_prob
        self.min_ess = float(min_ess)
        self.has_density = prior_log_prob is not None
        self._kept: Tensor | None = None
        super().__init__(x.shape[:1], bank.shape[1:], validate_args=False)

    # ------------------------------------------------------------- weights
    def _scores(self, theta: Tensor) -> Tensor:
        """``log r`` of candidates ``[n, S, d]``, ``[n, S]``, without gradients."""
        with torch.no_grad():
            out = self.log_ratio(theta, self.x)
        if not isinstance(out, Tensor) or out.shape != theta.shape[:2]:
            shape = tuple(out.shape) if isinstance(out, Tensor) else type(out)
            raise ValueError(f"log_ratio returned {shape}, expected {tuple(theta.shape[:2])}")
        return out.to(self.prior_samples)

    @property
    def _bank_scores(self) -> Tensor:
        r"""``[n, M]`` log ratios :math:`\log r(\vartheta_k, x_i)` of the prior bank (kept)."""
        if self._kept is None:
            scores = self._scores(self.prior_samples.expand(self.batch_size, -1, -1))
            if not bool(torch.isfinite(scores).all()):
                raise ValueError("the log ratio is not finite on some prior draws")
            self._kept = scores
        return self._kept

    def effective_sample_size(self) -> Tensor:
        r"""Kish effective sample size :math:`(\sum_k r_{ik})^2 / \sum_k r_{ik}^2` per row, ``[n]``.

        ``M`` for equal weights and 1 when a single prior draw carries all the mass.
        """
        return torch.log_softmax(self._bank_scores, -1).mul(2.0).logsumexp(-1).neg().exp()

    def normalisation(self) -> Tensor:
        r"""``[n]`` Monte Carlo :math:`\hat Z_i \approx E_{p(\vartheta)}[r(\vartheta, x_i)]`.

        1 for a correctly normalised ratio (the diagnostic of the CNRE paper). Its relative
        standard error is about :math:`\sqrt{1/\mathrm{ESS}_i - 1/M}`, so a departure from 1
        larger than a few times that is an error of the ratio, not of the bank.
        """
        return (torch.logsumexp(self._bank_scores, -1) - math.log(len(self.prior_samples))).exp()

    # ------------------------------------------------------------- predictive
    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        """``[*sample_shape, n, d]`` draws by sampling-importance-resampling of the prior bank."""
        shape = self._extended_shape(sample_shape)
        ess = self.effective_sample_size()
        low = ess < self.min_ess
        if bool(low.any()):
            warnings.warn(
                f"RatioPosterior: {int(low.sum())} of {self.batch_size} rows have an effective "
                f"sample size below {self.min_ess:g} (smallest {float(ess.min()):.1f} of "
                f"{len(self.prior_samples)} prior draws); the draws repeat a few bank points. Use "
                "more prior draws, or a prior closer to the posterior with the ratio corrected.",
                RuntimeWarning,
                stacklevel=2,
            )
        weights = torch.softmax(self._bank_scores.cpu().double(), -1)  # MPS has no float64
        n_draws = shape[:-2].numel()
        index = torch.multinomial(weights, max(n_draws, 1), replacement=True)[:, :n_draws]
        return self.prior_samples[index.mT.to(self.device)].reshape(shape)

    def log_prob(self, value: Tensor, mask: Tensor | None = None) -> Tensor:
        if self.prior_log_prob is None:
            raise NotImplementedError(
                "RatioPosterior has a density only when prior_log_prob is given"
            )
        y = self._check(value)
        if mask is not None:
            self._check_mask(y, mask)
        theta = flat_draws(y).movedim(0, 1)  # [n, S, d]: the layout of log_ratio
        with torch.no_grad():
            prior = self.prior_log_prob(theta)
        if not isinstance(prior, Tensor) or prior.shape != theta.shape[:2]:
            raise ValueError("prior_log_prob must map [..., d] to [...]")
        out = self._scores(theta) + prior.to(self.dtype) - self.normalisation().log().unsqueeze(1)
        return out.mT.reshape(y.shape[:-1])

    @property
    def mean(self) -> Tensor:
        """Importance-weighted mean of the bank, ``[n, d]``."""
        return torch.softmax(self._bank_scores, -1) @ self.prior_samples

    @property
    def covariance_matrix(self) -> Tensor:
        """Importance-weighted covariance of the bank, ``[n, d, d]``."""
        centred = self.prior_samples - self.mean.unsqueeze(1)  # [n, M, d]
        return (centred * torch.softmax(self._bank_scores, -1).unsqueeze(-1)).mT @ centred
