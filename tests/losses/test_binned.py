"""Losses on bins and ordered classes: histograms, cumulative links, Wasserstein-1."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.stats import norm, wasserstein_distance

from torchregress.distributions import interval
from torchregress.losses import (
    BinnedDensityLoss,
    CumulativeLinkLoss,
    DiscreteWasserstein1Loss,
)
from torchregress.metrics import crps
from torchregress.models import CORALHead

F64 = torch.float64
EDGES = torch.tensor([0.0, 1.0, 2.5, 3.0, 5.0], dtype=F64)


def test_binned_density_is_a_cross_entropy_and_a_histogram() -> None:
    torch.manual_seed(0)
    logits = torch.randn(6, 4, dtype=F64)
    y = torch.tensor([0.0, 0.99, 1.0, 2.7, 4.9, 5.0], dtype=F64)
    loss = BinnedDensityLoss(EDGES)
    want = F.cross_entropy(logits, torch.tensor([0, 0, 1, 2, 3, 3]), reduction="none")
    torch.testing.assert_close(BinnedDensityLoss(EDGES, reduction="none")(logits, y), want)
    # The density differs from the cross-entropy by the width of the bin.
    width = torch.tensor([1.0, 1.0, 1.5, 0.5, 2.0, 2.0], dtype=F64)
    dist = loss.distribution(logits)
    torch.testing.assert_close(-dist.log_prob(y), want + width.log())
    centre = (EDGES[1:] + EDGES[:-1]) / 2
    torch.testing.assert_close(dist.mean, (logits.softmax(-1) * centre).sum(-1))
    # A target outside the edges is scored in the nearest bin, but has no density.
    assert loss(logits[:1], torch.tensor([9.0], dtype=F64)) == loss(logits[:1], y[-1:])
    assert loss.proper


def test_binned_density_with_noisy_labels() -> None:
    """The target of row i is the mass that N(y_i, sigma_i^2) puts in each bin, and beyond the
    edges in the end bins, however far out the target is."""
    torch.manual_seed(0)
    y = torch.tensor([0.9, 2.6, -40.0, 1e6, 4.0], dtype=F64)
    logits, sigma = torch.randn(5, 4, dtype=F64), torch.tensor([0.3, 0.8, 0.5, 0.5, 0.0], dtype=F64)
    log_p = logits.log_softmax(-1)
    outer = np.concatenate([[-np.inf], EDGES.numpy()[1:-1], [np.inf]])
    want = []
    for i in range(4):
        q = np.diff(norm.cdf(outer, y[i].item(), sigma[i].item()))
        want.append(-(torch.tensor(q) * log_p[i]).sum())
    want.append(-log_p[4, 3])  # no noise: one bin
    each = BinnedDensityLoss(EDGES, reduction="none")
    torch.testing.assert_close(each(logits, y, sigma=sigma), torch.stack(want))
    one = BinnedDensityLoss(EDGES, sigma=0.3, reduction="none")
    torch.testing.assert_close(one(logits, y)[0], want[0])
    assert not one.proper


def test_binned_density_with_label_smoothing() -> None:
    logits, y = torch.randn(5, 4, dtype=F64), 5 * torch.rand(5, dtype=F64)
    index = torch.searchsorted(EDGES, y) - 1
    want = F.cross_entropy(logits, index, label_smoothing=0.2)
    torch.testing.assert_close(BinnedDensityLoss(EDGES, label_smoothing=0.2)(logits, y), want)


@pytest.mark.parametrize(
    "edges, message",
    [([0.0], "K >= 1"), ([0.0, 0.0, 1.0], "strictly increasing"), ([0.0, math.inf], "finite")],
)
def test_bin_edges_are_checked(edges, message) -> None:
    with pytest.raises(ValueError, match=message):
        BinnedDensityLoss(edges)


def test_binned_density_learns_the_histogram() -> None:
    torch.manual_seed(0)
    y = torch.rand(20_000).square()
    loss = BinnedDensityLoss(torch.linspace(0, 1, 11))
    logits = torch.zeros(10, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.1)
    for _ in range(200):
        optimizer.zero_grad()
        loss(logits.expand(20_000, 10), y).backward()
        optimizer.step()
    want = torch.linspace(0, 1, 11).sqrt().diff()
    torch.testing.assert_close(logits.softmax(-1).detach(), want, atol=0.01, rtol=0)
    # Uniform inside a bin: 10% of the mass lies in the first 0.1 / 0.316 of the first bin.
    low, high = interval(loss.distribution(logits.detach()), alpha=0.2)
    assert low.item() == pytest.approx(0.1 * 0.1 / 0.316, abs=1e-3)
    assert high.item() == pytest.approx(0.81, abs=0.01)


# --- ordered classes --------------------------------------------------------------------------


def test_cumulative_link_loss_is_one_binary_loss_per_threshold() -> None:
    logits = torch.tensor([[2.0, 0.5, -1.0], [3.0, 1.0, 0.0]], dtype=F64)
    s = logits.sigmoid()
    want = torch.stack(
        [
            -(s[0, 0].log() + (1 - s[0, 1]).log() + (1 - s[0, 2]).log()) / 3,  # class 1
            -s[1].log().sum() / 3,  # class 3, the last one
        ]
    )
    loss = CumulativeLinkLoss(reduction="none")
    torch.testing.assert_close(loss(logits, torch.tensor([1, 3])), want)
    dist = loss.distribution(logits)
    want = torch.stack([1 - s[0, 0], s[0, 0] - s[0, 1], s[0, 1] - s[0, 2], s[0, 2]])
    torch.testing.assert_close(dist.probs[0], want)
    with pytest.raises(ValueError, match="class indices 0 to 3"):
        loss(logits, torch.tensor([4, 0]))


def test_crossed_thresholds_still_give_a_distribution() -> None:
    probs = CumulativeLinkLoss().distribution(torch.tensor([-1.0, 2.0, 0.0])).probs
    assert (probs >= 0).all() and probs.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("n_classes", [2, 3, 50])
def test_coral_head_keeps_the_thresholds_in_order(n_classes: int) -> None:
    head = CORALHead(4, n_classes)
    start = math.log(n_classes - 1) * torch.linspace(1, -1, n_classes - 1)
    torch.testing.assert_close(head(torch.zeros(1, 4))[0], start)
    with torch.no_grad():
        head.raw_gaps.normal_(0, 5)  # whatever training does to them
    assert (head(torch.randn(8, 4)).diff(dim=-1) <= 0).all()


def test_coral_head_learns_classes_that_hardly_overlap() -> None:
    # The outer thresholds end near +-16, far for an optimizer whose steps have a fixed size.
    torch.manual_seed(0)
    x = torch.randn(2000, 1)
    edges = torch.tensor([-0.8, -0.2, 0.2, 0.8])
    y = torch.bucketize(x[:, 0] + 0.1 * torch.randn(2000), edges)
    head, loss_fn = CORALHead(1, 5), CumulativeLinkLoss()
    adam = torch.optim.Adam(head.parameters(), lr=0.01)
    newton = torch.optim.LBFGS(head.parameters(), max_iter=500, line_search_fn="strong_wolfe")

    def loss() -> torch.Tensor:
        head.zero_grad()
        value = loss_fn(head(x), y)
        value.backward()
        return value.detach()

    for _ in range(800):
        adam.step(loss)
    after_adam = loss()
    newton.step(loss)
    assert after_adam < 1.01 * loss()


# --- Wasserstein-1 ----------------------------------------------------------------------------


def test_wasserstein_1_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    centre = ((EDGES[1:] + EDGES[:-1]) / 2).numpy()
    p, q = rng.dirichlet(np.ones(4), 5), rng.dirichlet(np.ones(4), 5)
    want = torch.tensor(
        [wasserstein_distance(centre, centre, a, b) for a, b in zip(p, q, strict=True)]
    )
    loss = DiscreteWasserstein1Loss(EDGES, reduction="none")
    torch.testing.assert_close(loss(torch.tensor(p), torch.tensor(q)), want)
    logits = DiscreteWasserstein1Loss(EDGES, from_logits=True, reduction="none")
    torch.testing.assert_close(logits(torch.tensor(p).log(), 3 * torch.tensor(q)), want)
    # A value stands for a point mass in its bin; without edges the bins are 0, 1, 2, ...
    value = torch.tensor([0.5, 2.8, 4.0, 1.0, 0.0], dtype=F64)
    bins = [0, 2, 3, 1, 0]
    want = torch.tensor(
        [wasserstein_distance(centre, [centre[b]], a) for a, b in zip(p, bins, strict=True)]
    )
    torch.testing.assert_close(loss(torch.tensor(p), value), want)
    unit = DiscreteWasserstein1Loss(reduction="none")(torch.tensor(p), torch.tensor(bins).double())
    want = [wasserstein_distance(range(4), [b], a) for a, b in zip(p, bins, strict=True)]
    torch.testing.assert_close(unit, torch.tensor(want))


def test_wasserstein_1_and_the_crps_agree_on_where_the_mass_is_missing() -> None:
    """Unlike the cross-entropy, both grow with the distance of the mass from the target."""
    edges = torch.arange(6.0)
    y = torch.tensor([0.5, 0.5])
    p = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0, 0.5]])
    near, far = DiscreteWasserstein1Loss(edges, reduction="none")(p, y)
    assert far == pytest.approx(4 * near.item())
    dist = BinnedDensityLoss(edges).distribution(p.clamp_min(1e-9).log())
    assert crps(dist, y, reduction="none")[1] > 3 * crps(dist, y, reduction="none")[0]
    a, b = BinnedDensityLoss(edges, reduction="none")(p.clamp_min(1e-9).log(), y)
    assert a == pytest.approx(b.item(), abs=1e-6)
