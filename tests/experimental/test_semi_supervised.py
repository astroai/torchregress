from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch.distributions import (
    Beta,
    Distribution,
    Gamma,
    Independent,
    Laplace,
    LogNormal,
    MixtureSameFamily,
    Normal,
    Poisson,
    kl_divergence,
)
from torch.utils.data import DataLoader, TensorDataset

from torchregress.distributions import Empirical, Histogram, QuantileDistribution, mixture
from torchregress.experimental.semi_supervised import (
    SAGERegLoss,
    TeacherStudentTrainer,
    disagreement_to_weight,
    distributional_pseudo_loss,
    doubly_robust_pseudo_loss,
    predictive_agreement_score,
    uncertainty_to_weight,
)

LEVELS = torch.tensor([0.1, 0.5, 0.9])


def _quantiles(values: list[list[float]]) -> QuantileDistribution:
    return QuantileDistribution(LEVELS, torch.tensor(values, dtype=torch.float32))


def _bars(logits: list[list[float]], edges: torch.Tensor) -> Histogram:
    return Histogram(edges, torch.tensor(logits, dtype=torch.float32).softmax(-1))


def test_sage_consensus_is_the_mixture_of_the_views() -> None:
    mean = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float32)
    std = torch.full_like(mean, 0.2)
    views = [Normal(mean - 0.1, std), Normal(mean, std), Normal(mean + 0.1, std)]
    agreement = SAGERegLoss(n_support=96).agreement(views)
    consensus = agreement.consensus
    assert isinstance(consensus, MixtureSameFamily)
    torch.testing.assert_close(consensus.mean, mean)
    torch.testing.assert_close(consensus.variance, std.square() + 0.02 / 3)


def test_agreement_score_on_quantile_bar_and_independent_views() -> None:
    quantile_views = [
        _quantiles([[0.0, 0.4, 0.8], [0.2, 0.5, 1.0]]),
        _quantiles([[0.05, 0.45, 0.85], [0.15, 0.55, 0.95]]),
    ]
    q = predictive_agreement_score(quantile_views, n_support=80)
    assert q.shape == (2,) and bool(torch.isfinite(q).all()) and bool((q >= 0).all())
    # views apart in location disagree more (the eps floor keeps the score finite)
    far = predictive_agreement_score([quantile_views[0], _quantiles([[3.0, 3.4, 3.8]] * 2)])
    assert bool(torch.isfinite(far).all()) and bool((far > q).all())

    edges = torch.tensor([-1.0, -0.2, 0.4, 1.1], dtype=torch.float32)
    bar_views = [
        _bars([[2.5, 0.2, -1.0], [0.5, 1.0, -0.2]], edges),
        _bars([[2.1, 0.3, -0.6], [0.2, 1.2, -0.1]], edges),
    ]
    b = predictive_agreement_score(bar_views, n_support=80)
    assert b.shape == (2,) and bool(torch.isfinite(b).all())

    mean, std = torch.zeros(4, 1), torch.ones(4, 1)
    normal = predictive_agreement_score([Normal(mean, std), Normal(mean + 0.3, std)])
    independent = predictive_agreement_score(
        [Independent(Normal(mean, std), 1), Independent(Normal(mean + 0.3, std), 1)]
    )
    torch.testing.assert_close(independent, normal)


def test_predictive_agreement_score_tracks_mismatch_and_weights() -> None:
    mean = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float32)
    std = torch.full_like(mean, 0.2)
    identical = predictive_agreement_score(
        [Normal(mean, std), Normal(mean, std), Normal(mean, std)],
        n_support=96,
    )
    shifted = predictive_agreement_score(
        [Normal(mean - 0.5, std), Normal(mean, std), Normal(mean + 0.5, std)],
        n_support=96,
    )
    assert torch.allclose(identical, torch.zeros_like(identical), atol=1e-4)
    assert float(shifted.mean().item()) > float(identical.mean().item())

    stable_weight = torch.exp(-identical / 0.15).mean()
    unstable_weight = torch.exp(-shifted / 0.15).mean()
    assert float(stable_weight.item()) > float(unstable_weight.item())


def _three_views() -> list[Normal]:
    gen = torch.Generator().manual_seed(0)
    mean = torch.randn(8, 1, generator=gen)
    return [Normal(mean + 0.3 * k * torch.randn(8, 1, generator=gen), 0.5) for k in range(3)]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"tau": 5.0},
        {
            "tau": 0.5,
            "weight_power": 2.0,
            "hard_weight_threshold": 0.05,
            "batch_relative_mode": True,
            "batch_trust_top_k": 5,
        },
    ],
)
def test_every_trust_weight_option_reaches_the_weights(options: dict) -> None:
    views = _three_views()
    expected = {"tau": 0.2, **options}
    expected["power"] = expected.pop("weight_power", 1.0)
    weights = disagreement_to_weight(predictive_agreement_score(views), **expected)
    trainer = TeacherStudentTrainer(
        optimizer=torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1),
        supervised_loss_fn=lambda model, x, y: torch.zeros(()),
        predictive_fn=lambda model, x: views[0],
        **options,
    )
    got = trainer.sample_weight_fn(views, trainer.compute_consensus(views))
    torch.testing.assert_close(got, weights)
    torch.testing.assert_close(SAGERegLoss(**options).agreement(views).weights, weights)


def test_disagreement_to_weight_top_k_and_batch_relative() -> None:
    d = torch.linspace(0.0, 1.0, 10)
    w = disagreement_to_weight(d, tau=0.2, batch_trust_top_k=3)
    assert torch.equal(w > 0, d <= d[2])  # the 3 most consistent rows
    torch.testing.assert_close(w[:3], torch.exp(-d[:3] / 0.2))
    # batch-relative weights do not change with an affine rescaling of the disagreement
    w1 = disagreement_to_weight(d, tau=0.5, batch_relative_mode=True)
    w2 = disagreement_to_weight(10.0 * d + 3.0, tau=0.5, batch_relative_mode=True)
    torch.testing.assert_close(w1, w2)
    with pytest.raises(ValueError, match="batch_trust_top_k"):
        disagreement_to_weight(d, tau=0.2, batch_trust_top_k=0)


def test_disagreement_to_weight_supports_tempered_and_hard_gates() -> None:
    disagreement = torch.tensor([0.0, 0.05, 0.20, 0.50], dtype=torch.float32)
    base = disagreement_to_weight(disagreement, 0.2)
    tempered = disagreement_to_weight(disagreement, 0.2, power=2.0)
    assert torch.all(tempered <= base)


def test_distributional_pseudo_loss_is_small_for_matching_predictions() -> None:
    mean = torch.tensor([[0.1], [0.8]], dtype=torch.float32)
    std = torch.full((2, 1), 0.2)
    consensus = mixture([Normal(mean, std), Normal(mean, std)])
    match_loss = distributional_pseudo_loss(Normal(mean, std), consensus, n_support=96)
    mismatch_loss = distributional_pseudo_loss(Normal(mean.flip(0), std), consensus, n_support=96)
    assert float(match_loss.item()) < float(mismatch_loss.item())
    # a Gaussian student has the closed-form cross-entropy against the consensus moments
    expected = 0.5 * (math.log(2 * math.pi * 0.04) + 1.0)
    torch.testing.assert_close(match_loss, torch.tensor(expected), rtol=1e-5, atol=1e-6)


def test_distributional_pseudo_loss_supports_quantile_density_cross_entropy() -> None:
    consensus = mixture(
        [
            _quantiles([[0.0, 0.5, 1.0], [0.2, 0.6, 1.1]]),
            _quantiles([[0.05, 0.45, 0.95], [0.25, 0.65, 1.15]]),
        ]
    )
    matching = _quantiles([[0.0, 0.5, 1.0], [0.2, 0.6, 1.1]])
    mismatched = _quantiles([[0.9, 1.4, 1.9], [-0.4, 0.0, 0.4]])
    assert float(distributional_pseudo_loss(matching, consensus, n_support=96).item()) < float(
        distributional_pseudo_loss(mismatched, consensus, n_support=96).item()
    )
    # the expected pinball loss pulls each quantile towards the consensus quantile
    values = torch.tensor([[0.5, 0.6, 0.7], [0.5, 0.6, 0.7]], requires_grad=True)
    loss = distributional_pseudo_loss(QuantileDistribution(LEVELS, values), consensus)
    (grad,) = torch.autograd.grad(loss, values)
    target = consensus.cdf(values.detach().T).T  # consensus level of each quantile
    expected = (target - LEVELS) / 6.0  # mean over 3 levels and 2 rows
    torch.testing.assert_close(grad, expected, atol=2e-2, rtol=0.0)


def test_distributional_pseudo_loss_supports_bar_pmf_cross_entropy() -> None:
    edges = torch.tensor([-1.0, -0.2, 0.4, 1.2], dtype=torch.float32)
    consensus = mixture(
        [
            _bars([[2.8, 0.1, -1.0], [0.4, 1.2, -0.5]], edges),
            _bars([[2.4, 0.2, -0.8], [0.2, 1.3, -0.4]], edges),
        ]
    )
    matching = _bars([[2.6, 0.2, -0.9], [0.3, 1.1, -0.4]], edges)
    mismatched = _bars([[-1.0, 0.1, 2.6], [1.4, -0.5, 0.0]], edges)
    assert float(distributional_pseudo_loss(matching, consensus, n_support=96).item()) < float(
        distributional_pseudo_loss(mismatched, consensus, n_support=96).item()
    )
    # the target is the consensus mass in each student bin, exact from its cdf
    student = Histogram(edges, torch.full((2, 3), 1.0 / 3.0))
    target = consensus.cdf(edges[:, None].expand(-1, 2)).T.diff(dim=-1)
    expected = (target * math.log(3.0)).sum(-1).mean()
    loss = distributional_pseudo_loss(student, consensus)
    torch.testing.assert_close(loss, expected)


def test_distributional_pseudo_loss_on_a_grid_without_a_cdf() -> None:
    # A Laplace student goes through the grid; a mixture of Laplace views has a cdf.
    loc = torch.tensor([0.0, 1.0])
    consensus = mixture([Laplace(loc, 0.5), Laplace(loc + 0.1, 0.5)])
    near = distributional_pseudo_loss(Laplace(loc + 0.05, 0.5), consensus)
    far = distributional_pseudo_loss(Laplace(loc + 2.0, 0.5), consensus)
    assert float(near) < float(far)
    # Draws have no density: SAGE-Reg says so
    with pytest.raises(TypeError, match="density"):
        predictive_agreement_score([Empirical(torch.randn(50, 2)), Empirical(torch.randn(50, 2))])
    with pytest.raises(ValueError, match="one scalar target per row"):
        predictive_agreement_score([Normal(torch.zeros(2, 3), 1.0), Normal(torch.zeros(2, 3), 1.0)])


class _TinyBackbone(torch.nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TinyGaussian(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _TinyBackbone()
        self.mean_head = torch.nn.Linear(8, 1)
        self.log_var_head = torch.nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.mean_head(h), self.log_var_head(h).clamp(min=-4.0, max=2.0)


class _TinyQuantile(torch.nn.Module):
    levels = [0.1, 0.5, 0.9]

    def __init__(self) -> None:
        super().__init__()
        self.backbone = _TinyBackbone()
        self.head = torch.nn.Linear(8, len(self.levels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sort(self.head(self.backbone(x)), dim=-1).values


class _TinyBar(torch.nn.Module):
    def __init__(self, bin_edges: torch.Tensor) -> None:
        super().__init__()
        self.backbone = _TinyBackbone()
        self.head = torch.nn.Linear(8, bin_edges.numel() - 1)
        self.register_buffer("bin_edges", bin_edges)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


@pytest.mark.parametrize("backbone", ["gaussian", "quantile", "bar"])
def test_self_agreement_trainer_runs_all_target_backbones(backbone: str) -> None:
    torch.manual_seed(0)
    x_labeled = torch.linspace(-1.0, 1.0, 18).unsqueeze(-1)
    y_labeled = torch.sin(1.3 * x_labeled) + 0.1 * x_labeled
    x_unlabeled = torch.linspace(-1.2, 1.2, 24).unsqueeze(-1)

    labeled_loader = DataLoader(TensorDataset(x_labeled, y_labeled), batch_size=6, shuffle=False)
    unlabeled_loader = DataLoader(TensorDataset(x_unlabeled), batch_size=6, shuffle=False)

    if backbone == "gaussian":
        model = _TinyGaussian()
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

        def supervised_loss_fn(
            model_: torch.nn.Module, x: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            mean, log_var = model_(x)
            var = torch.exp(log_var).clamp_min(1e-5)
            return torch.nn.functional.gaussian_nll_loss(mean, y, var)

        def predictive_fn(model_: torch.nn.Module, x: torch.Tensor) -> Distribution:
            mean, log_var = model_(x)
            return Normal(mean, torch.exp(0.5 * log_var))

    elif backbone == "quantile":
        model = _TinyQuantile()
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

        def supervised_loss_fn(
            model_: torch.nn.Module, x: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            quantiles = model_(x)
            diff = y - quantiles
            levels = torch.tensor(
                _TinyQuantile.levels, dtype=quantiles.dtype, device=quantiles.device
            )
            return torch.maximum(levels * diff, (levels - 1.0) * diff).mean()

        def predictive_fn(model_: torch.nn.Module, x: torch.Tensor) -> Distribution:
            return QuantileDistribution(torch.tensor(_TinyQuantile.levels), model_(x))

    else:
        bin_edges = torch.linspace(-1.5, 1.5, 9)
        model = _TinyBar(bin_edges)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

        def supervised_loss_fn(
            model_: torch.nn.Module, x: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            logits = model_(x)
            targets = torch.bucketize(y.view(-1), bin_edges[1:-1]).long()
            return F.cross_entropy(logits, targets)

        def predictive_fn(model_: torch.nn.Module, x: torch.Tensor) -> Distribution:
            return Histogram(bin_edges, model_(x).softmax(-1))

    trainer = TeacherStudentTrainer(
        optimizer=optimizer,
        supervised_loss_fn=supervised_loss_fn,
        predictive_fn=predictive_fn,
        augment_fn=lambda x: x + 0.03 * torch.randn_like(x),
        n_views=3,
        agreement_weight=0.5,
        ema_decay=0.95,
        n_support=64,
    )
    history = trainer.fit(model, labeled_loader, unlabeled_loader, epochs=2)
    assert history["total_loss"]
    assert len(history["total_loss"]) == len(history["mean_weight"])
    assert all(math.isfinite(v) for v in history["total_loss"])
    assert all(math.isfinite(v) for v in history["unsupervised_loss"])
    assert all(0.0 < v <= 1.0 for v in history["mean_weight"])


def test_self_agreement_trainer_runs_tiny_fit_loop() -> None:
    torch.manual_seed(0)
    x_labeled = torch.linspace(-1.0, 1.0, 16).unsqueeze(-1)
    y_labeled = (0.7 * x_labeled + 0.2).sin()
    x_unlabeled = torch.linspace(-1.2, 1.2, 24).unsqueeze(-1)

    labeled_loader = DataLoader(TensorDataset(x_labeled, y_labeled), batch_size=8, shuffle=False)
    unlabeled_loader = DataLoader(TensorDataset(x_unlabeled), batch_size=8, shuffle=False)

    model = torch.nn.Sequential(
        torch.nn.Linear(1, 12),
        torch.nn.Tanh(),
        torch.nn.Linear(12, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

    def supervised_loss_fn(
        model_: torch.nn.Module, x: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        raw = model_(x)
        mean = raw[:, :1]
        std = torch.nn.functional.softplus(raw[:, 1:2]) + 1e-3
        var = std.square()
        return torch.nn.functional.gaussian_nll_loss(mean, y, var)

    def predictive_fn(model_: torch.nn.Module, x: torch.Tensor) -> Distribution:
        raw = model_(x)
        return Normal(raw[:, :1], torch.nn.functional.softplus(raw[:, 1:2]) + 1e-3)

    trainer = TeacherStudentTrainer(
        optimizer=optimizer,
        supervised_loss_fn=supervised_loss_fn,
        predictive_fn=predictive_fn,
        augment_fn=lambda x: x + 0.03 * torch.randn_like(x),
        n_views=3,
        agreement_weight=0.5,
        ema_decay=0.95,
        n_support=64,
    )
    history = trainer.fit(model, labeled_loader, unlabeled_loader, epochs=2)
    assert history["total_loss"]
    assert len(history["total_loss"]) == len(history["mean_weight"])
    assert all(math.isfinite(v) for v in history["total_loss"])
    assert all(0.0 < v <= 1.0 for v in history["mean_weight"])


def test_self_agreement_trainer_cosine_lr_schedule() -> None:
    torch.manual_seed(0)
    x_labeled = torch.linspace(-1.0, 1.0, 16).unsqueeze(-1)
    y_labeled = (0.7 * x_labeled + 0.2).sin()
    x_unlabeled = torch.linspace(-1.2, 1.2, 24).unsqueeze(-1)

    labeled_loader = DataLoader(TensorDataset(x_labeled, y_labeled), batch_size=8, shuffle=False)
    unlabeled_loader = DataLoader(TensorDataset(x_unlabeled), batch_size=8, shuffle=False)

    model = torch.nn.Sequential(
        torch.nn.Linear(1, 12),
        torch.nn.Tanh(),
        torch.nn.Linear(12, 2),
    )
    optimizer = torch.optim.Adam(
        [
            {"params": model[0].parameters(), "lr": 5e-3},
            {"params": model[2].parameters(), "lr": 2e-2},
        ]
    )
    rates: list[tuple[float, float]] = []

    def supervised_loss_fn(
        model_: torch.nn.Module, x: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        rates.append((optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"]))
        raw = model_(x)
        mean = raw[:, :1]
        std = torch.nn.functional.softplus(raw[:, 1:2]) + 1e-3
        var = std.square()
        return torch.nn.functional.gaussian_nll_loss(mean, y, var)

    def predictive_fn(model_: torch.nn.Module, x: torch.Tensor) -> Distribution:
        raw = model_(x)
        return Normal(raw[:, :1], torch.nn.functional.softplus(raw[:, 1:2]) + 1e-3)

    trainer = TeacherStudentTrainer(
        optimizer=optimizer,
        supervised_loss_fn=supervised_loss_fn,
        predictive_fn=predictive_fn,
        augment_fn=lambda x: x + 0.03 * torch.randn_like(x),
        n_views=3,
        agreement_weight=0.5,
        ema_decay=0.95,
        n_support=64,
    )
    epochs = 3
    history = trainer.fit(
        model,
        labeled_loader,
        unlabeled_loader,
        epochs=epochs,
        lr_schedule="cosine",
        lr_min=1e-5,
    )
    assert len(history["total_loss"]) == epochs * len(labeled_loader)
    assert all(math.isfinite(v) for v in history["total_loss"])
    # Each group from its own rate to the smallest one, and back at the end.
    assert rates[::2] == [
        pytest.approx((5e-3, 2e-2)),
        pytest.approx((2.5e-3, 1e-2)),
        pytest.approx((1e-5, 1e-5)),
    ]
    assert [g["lr"] for g in optimizer.param_groups] == [5e-3, 2e-2]
    with pytest.raises(ValueError, match="must not be empty"):
        trainer.fit(model, [], unlabeled_loader)


def test_predictive_agreement_score_requires_multiple_views() -> None:
    with pytest.raises(ValueError):
        predictive_agreement_score([Normal(torch.zeros(4, 1), torch.ones(4, 1))])


def test_teacher_student_trainer_modular_runs() -> None:
    torch.manual_seed(0)
    x_labeled = torch.linspace(-1.0, 1.0, 8).unsqueeze(-1)
    y_labeled = 0.5 * x_labeled
    x_unlabeled = torch.linspace(-1.0, 1.0, 12).unsqueeze(-1)

    labeled_loader = DataLoader(TensorDataset(x_labeled, y_labeled), batch_size=4, shuffle=False)
    unlabeled_loader = DataLoader(TensorDataset(x_unlabeled), batch_size=4, shuffle=False)

    model = torch.nn.Sequential(
        torch.nn.Linear(1, 4),
        torch.nn.Tanh(),
        torch.nn.Linear(4, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def supervised_loss_fn(model_, x, y):
        pred = model_(x)[:, :1]
        return F.mse_loss(pred, y)

    def predictive_fn(model_, x):
        raw = model_(x)
        return Normal(raw[:, :1], F.softplus(raw[:, 1:2]) + 1e-3)

    # Use a custom weight function that weights based on uncertainty
    def custom_weight_fn(views, consensus):
        return uncertainty_to_weight(consensus, tau=0.5)

    trainer = TeacherStudentTrainer(
        optimizer=optimizer,
        supervised_loss_fn=supervised_loss_fn,
        predictive_fn=predictive_fn,
        sample_weight_fn=custom_weight_fn,
        n_views=2,
        agreement_weight=0.1,
        n_support=32,
    )

    history = trainer.fit(model, labeled_loader, unlabeled_loader, epochs=1)
    assert "total_loss" in history
    assert "mean_weight" in history
    assert len(history["total_loss"]) == len(labeled_loader)
    assert history["unlabeled_rows"] == [8.0]  # 2 labelled batches -> 2 of 3 unlabelled

    for steps, expected_steps, expected_rows in (
        ("unlabeled", 3, 12.0),
        ("max", 3, 12.0),
        (5, 5, 20.0),
    ):
        history = trainer.fit(
            model, labeled_loader, unlabeled_loader, epochs=2, steps_per_epoch=steps
        )
        assert len(history["total_loss"]) == 2 * expected_steps
        assert history["unlabeled_rows"] == [expected_rows, expected_rows]
    # Default mode accepts loaders without len() (generators, IterableDataset).
    history = trainer.fit(model, (b for b in labeled_loader), unlabeled_loader, epochs=1)
    assert len(history["total_loss"]) == len(labeled_loader)
    with pytest.raises(TypeError, match="len"):
        trainer.fit(model, (b for b in labeled_loader), unlabeled_loader, steps_per_epoch="max")
    with pytest.raises(ValueError):
        trainer.fit(model, labeled_loader, unlabeled_loader, steps_per_epoch="both")
    with pytest.raises(ValueError):
        trainer.fit(model, labeled_loader, unlabeled_loader, steps_per_epoch=0)


def test_uncertainty_to_weight_values() -> None:
    std = torch.tensor([0.1, 0.5, 1.0, 2.0], dtype=torch.float32)
    weights = uncertainty_to_weight(Normal(torch.zeros_like(std), std), tau=1.0)
    # weights should be exp(-std / tau)
    expected = torch.exp(-std / 1.0)
    assert torch.allclose(weights, expected)


def test_predictive_agreement_score_values() -> None:
    mean = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    std = torch.full_like(mean, 0.2)
    views = [Normal(mean - 0.02, std), Normal(mean + 0.02, std)]
    score = predictive_agreement_score(views, n_support=64)
    assert score.shape == (2,)
    assert torch.all(score >= 0.0)


@pytest.mark.parametrize(
    "family, values",
    [(Gamma, (3.0, 0.8)), (LogNormal, (1.0, 0.4)), (Beta, (3.0, 2.0)), (Poisson, (3.0,))],
)
def test_views_whose_support_has_ends(family: type, values: tuple[float, ...]) -> None:
    """The grid goes beyond them."""
    first = [torch.full((3,), value) for value in values]
    p, q = family(*(1.05 * t for t in first)), family(*(t.requires_grad_() for t in first))
    score = predictive_agreement_score([p, q], n_support=2000, gaussian_std_span=9.0)
    exact = 0.5 * (kl_divergence(p, q) + kl_divergence(q, p))
    torch.testing.assert_close(score, exact, rtol=0.02, atol=0.0)
    loss = distributional_pseudo_loss(q, mixture([p, p]), n_support=2000, gaussian_std_span=9.0)
    if family is Poisson:
        lp = p.log_prob(torch.arange(40.0)[:, None])
        entropy = -(lp.exp() * lp).sum(0)
    else:
        entropy = p.entropy()
    torch.testing.assert_close(loss, (entropy + kl_divergence(p, q)).mean(), rtol=0.0, atol=0.01)
    assert all(g.isfinite().all() for g in torch.autograd.grad(loss, first))


def _tiny_trainer_setup(lr: float = 5e-3):
    torch.manual_seed(0)
    x_labeled = torch.linspace(-1.0, 1.0, 16).unsqueeze(-1)
    y_labeled = (0.7 * x_labeled + 0.2).sin()
    x_unlabeled = torch.linspace(-1.2, 1.2, 24).unsqueeze(-1)
    x_val = torch.linspace(-0.95, 0.95, 10).unsqueeze(-1)
    y_val = (0.7 * x_val + 0.2).sin()
    labeled_loader = DataLoader(TensorDataset(x_labeled, y_labeled), batch_size=8)
    unlabeled_loader = DataLoader(TensorDataset(x_unlabeled), batch_size=8)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=4)
    model = torch.nn.Sequential(torch.nn.Linear(1, 12), torch.nn.Tanh(), torch.nn.Linear(12, 2))

    def supervised_loss_fn(m: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raw = m(x)
        var = (F.softplus(raw[:, 1:2]) + 1e-3).square()
        return F.gaussian_nll_loss(raw[:, :1], y, var)

    def predictive_fn(m: torch.nn.Module, x: torch.Tensor) -> Distribution:
        raw = m(x)
        return Normal(raw[:, :1], F.softplus(raw[:, 1:2]) + 1e-3)

    trainer = TeacherStudentTrainer(
        optimizer=torch.optim.Adam(model.parameters(), lr=lr),
        supervised_loss_fn=supervised_loss_fn,
        predictive_fn=predictive_fn,
        augment_fn=lambda x: x + 0.03 * torch.randn_like(x),
        n_views=3,
        agreement_weight=0.5,
        ema_decay=0.95,
        n_support=64,
    )
    loaders = (labeled_loader, unlabeled_loader, val_loader)
    return trainer, model, loaders, supervised_loss_fn, (x_val, y_val)


def test_fit_val_loader_restores_best_epoch() -> None:
    trainer, model, (lab, unl, val), loss_fn, (x_val, y_val) = _tiny_trainer_setup(lr=5e-2)
    history = trainer.fit(model, lab, unl, val, epochs=6)
    assert len(history["val_loss"]) == 6
    best = int(history["best_epoch"][0])
    assert history["val_loss"][best - 1] == min(history["val_loss"])
    model.eval()
    with torch.no_grad():
        restored = float(loss_fn(model, x_val, y_val))
    assert restored == pytest.approx(min(history["val_loss"]), rel=1e-5, abs=1e-6)


def test_fit_patience_stops_early_and_needs_val_loader() -> None:
    trainer, model, (lab, unl, val), _, _ = _tiny_trainer_setup(lr=0.5)
    history = trainer.fit(model, lab, unl, val, epochs=40, patience=1)
    n = len(history["val_loss"])
    assert len(history["unlabeled_rows"]) == n
    assert n < 40 or int(history["best_epoch"][0]) == 40
    with pytest.raises(ValueError, match="val_loader"):
        trainer.fit(model, lab, unl, epochs=1, patience=2)
    with pytest.raises(ValueError, match="positive"):
        trainer.fit(model, lab, unl, val, epochs=1, patience=0)


def test_fit_without_val_loader_keeps_history_keys() -> None:
    trainer, model, (lab, unl, _), _, _ = _tiny_trainer_setup()
    history = trainer.fit(model, lab, unl, epochs=1)
    assert "val_loss" not in history and "best_epoch" not in history


def test_doubly_robust_pseudo_loss_is_unbiased_under_a_wrong_teacher() -> None:
    """Fitting one constant by squared loss: plain pseudo-labelling inherits the
    teacher's offset, the doubly robust loss recovers the unlabelled-row mean."""
    g = torch.Generator().manual_seed(0)
    y_l = torch.randn(400, generator=g)
    y_u = torch.randn(4000, generator=g)
    teacher_l, teacher_u = y_l + 1.0 + 0.1 * torch.randn(400, generator=g), y_u + 1.0
    for pool in ("all", "unlabeled"):
        theta = torch.zeros((), requires_grad=True)
        opt = torch.optim.SGD([theta], lr=0.2)
        for _ in range(200):
            loss = doubly_robust_pseudo_loss(
                (theta - y_l) ** 2, (theta - teacher_l) ** 2, (theta - teacher_u) ** 2,
                pool=pool,
            )  # fmt: skip
            opt.zero_grad()
            loss.backward()
            opt.step()
        pooled = teacher_u if pool == "unlabeled" else torch.cat([teacher_u, teacher_l])
        expect = pooled.mean() - teacher_l.mean() + y_l.mean()
        assert theta.item() == pytest.approx(expect.item(), abs=1e-4)
        assert abs(theta.item() - y_u.mean().item()) < 0.1  # offset of 1 removed
    plain = torch.cat([y_l, teacher_u]).mean()  # plain pseudo-labelling optimum
    assert float(plain) > float(y_u.mean()) + 0.8


def test_doubly_robust_pseudo_loss_limits_weights_and_fails_closed() -> None:
    ll, lp, up = torch.tensor([1.0, 3.0]), torch.tensor([2.0, 2.0]), torch.tensor([5.0])
    # weight 0: labelled loss only; a perfect teacher (lp == ll): pooled mean
    assert float(doubly_robust_pseudo_loss(ll, lp, up, weight=0.0)) == 2.0
    perfect = doubly_robust_pseudo_loss(ll, ll, up)
    assert float(perfect) == pytest.approx(float(torch.cat([up, ll]).mean()))
    # Hajek labelled means with gold weights: (3*1 + 1*3)/4 = 1.5, (3*2 + 2)/4 = 2
    w = torch.tensor([3.0, 1.0])
    got = doubly_robust_pseudo_loss(ll, lp, up, labeled_weights=w, pool="unlabeled")
    assert float(got) == pytest.approx(1.5 + (5.0 - 2.0))
    with pytest.raises(ValueError, match="same labelled rows"):
        doubly_robust_pseudo_loss(ll, lp[:1], up)
    with pytest.raises(ValueError, match="pool"):
        doubly_robust_pseudo_loss(ll, lp, up, pool="labelled")
    with pytest.raises(ValueError, match="non-negative"):
        doubly_robust_pseudo_loss(ll, lp, up, labeled_weights=torch.tensor([1.0, -1.0]))
    with pytest.raises(ValueError, match="unlabelled row"):
        doubly_robust_pseudo_loss(ll, lp, up[:0], pool="unlabeled")
    with pytest.raises(ValueError, match="weight must be"):
        doubly_robust_pseudo_loss(ll, lp, up, weight=-1.0)
