"""DensityRatio: known ratios, weights, invariances and conformal coverage under covariate shift."""

import pytest
import torch
from torch.distributions import Normal

from torchregress.conformal import SplitConformal
from torchregress.distributions import contains
from torchregress.test_time import DensityRatio


def test_recovers_a_log_linear_ratio():
    torch.manual_seed(0)
    source, target = torch.randn(20_000, 2), torch.randn(20_000, 2) + torch.tensor([1.0, 0.0])
    w = DensityRatio(l2=0.0).fit(source, target)
    x = torch.tensor([[-1.0, 0.0], [0.5, 2.0], [2.0, -1.0]])
    torch.testing.assert_close(w(x).log(), x[:, 0] - 0.5, atol=0.08, rtol=0)
    # The ratio has mean one under the source, and turns source means into target means.
    weights = w(source)
    assert float(weights.mean()) == pytest.approx(1.0, abs=0.02)
    assert float((weights * source[:, 0]).mean()) == pytest.approx(1.0, abs=0.05)


def test_units_and_sample_sizes_do_not_matter():
    torch.manual_seed(1)
    source, target = torch.randn(300, 2), 1.2 * torch.randn(500, 2) + 0.3
    x = torch.randn(10, 2)
    base = DensityRatio(0.01).fit(source, target)(x)
    unit = torch.tensor([1000.0, 0.01])
    shifted = DensityRatio(0.01).fit(5 + source * unit, 5 + target * unit)(5 + x * unit)
    torch.testing.assert_close(shifted, base, rtol=1e-3, atol=0)
    same = DensityRatio(1.0).fit(source, source.repeat(3, 1))(x)
    torch.testing.assert_close(same, torch.ones(10))


def test_integer_weights_are_repeated_rows():
    torch.manual_seed(2)
    source, target = torch.randn(50, 1), torch.randn(60, 1) + 0.5
    counts = torch.randint(0, 4, (50,))
    weighted = DensityRatio(l2=0.0).fit(source, target, source_weights=counts)
    repeated = DensityRatio(l2=0.0).fit(source.repeat_interleave(counts, 0), target)
    x = torch.linspace(-1, 1, 5)[:, None]
    torch.testing.assert_close(weighted(x), repeated(x), rtol=1e-4, atol=0)


def test_separable_samples_and_refusals():
    source, target = torch.linspace(0, 1, 20), torch.linspace(2, 3, 20)
    with pytest.raises(RuntimeError, match="separated"):
        DensityRatio(l2=0.0).fit(source, target)
    ridge = DensityRatio(l2=0.01).fit(source, target)
    assert bool(torch.isfinite(ridge(source)).all()) and float(ridge(target).min()) > 1
    constant = torch.cat([source[:, None], torch.ones(20, 1)], 1)
    ratio = DensityRatio().fit(constant, constant.flip(0))
    torch.testing.assert_close(ratio(constant), torch.ones(20))
    assert ratio(constant[:0]).shape == (0,)
    with pytest.raises(ValueError, match="target needs at least one row"):
        DensityRatio().fit(source, target[:0])
    with pytest.raises(RuntimeError, match="fit"):
        DensityRatio()(source)
    with pytest.raises(ValueError, match="features"):
        DensityRatio().fit(constant, source)
    with pytest.raises(ValueError, match="non-finite"):
        DensityRatio().fit(source, target * float("nan"))
    with pytest.raises(ValueError, match="source_weights"):
        DensityRatio().fit(source, target, source_weights=torch.ones(3))


def test_weighted_conformal_coverage_under_covariate_shift():
    """Source x ~ N(0, 1), target x ~ N(1, 1), noise that grows with |x|."""
    torch.manual_seed(3)

    def sample(n, mean):
        x = mean + torch.randn(n, 1)
        return x, (0.3 + 0.5 * x[:, 0].abs()) * torch.randn(n)

    plain, weighted = [], []
    for _ in range(150):
        (x, y), (unlabelled, _), (new, label) = sample(300, 0.0), sample(300, 1.0), sample(200, 1.0)
        w = DensityRatio().fit(x, unlabelled)
        pred, there = Normal(torch.zeros(300), 1.0), Normal(torch.zeros(200), 1.0)
        plain.append(contains(SplitConformal().fit(pred, y)(there), label))
        cp = SplitConformal().fit(pred, y, weights=w(x))
        weighted.append(contains(cp(there, test_weights=w(new).clamp_max(5)), label))
    assert float(torch.stack(plain).double().mean()) < 0.85
    assert float(torch.stack(weighted).double().mean()) == pytest.approx(0.9, abs=0.015)
