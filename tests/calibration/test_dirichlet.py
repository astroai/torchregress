"""DirichletCalibrator against Bayes' rule and scikit-learn."""

import pytest
import torch
from sklearn.linear_model import LogisticRegression
from torch.distributions import Dirichlet, Normal

from torchregress.calibration import DirichletCalibrator
from torchregress.distributions import Histogram

EDGES = torch.tensor([0.0, 1.0, 2.0, 4.0, 5.0], dtype=torch.float64)
#: Masses predicted for the targets of each bin: those of bin 0 are often taken for bin 3.
LAW = Dirichlet(
    torch.tensor(
        [[4.0, 1.5, 1.0, 3.0], [1.0, 5.0, 1.0, 1.0], [1.0, 1.0, 4.0, 1.5], [1.5, 1.0, 1.0, 5.0]],
        dtype=torch.float64,
    )
)
OFTEN = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)


def _rows(n, seed):
    """Predictions, targets, and the masses that Bayes' rule gives."""
    torch.manual_seed(seed)
    k = torch.multinomial(OFTEN, n, replacement=True)
    probs = LAW.sample((n,))[torch.arange(n), k]
    y = EDGES[k] + torch.rand(n, dtype=torch.float64) * EDGES.diff()[k]
    return Histogram(EDGES, probs), y, (LAW.log_prob(probs[:, None]) + OFTEN.log()).softmax(-1)


def test_finds_the_masses_of_bayes_rule():
    cal = DirichletCalibrator().fit(*_rows(40000, 0)[:2])
    pred, y, truth = _rows(5000, 1)
    out = cal(pred)
    assert isinstance(out, Histogram) and out.edges is pred.edges
    assert (pred.probs - truth).abs().mean() > 0.1
    assert (out.probs - truth).abs().mean() < 0.006
    assert abs(float(out.log_prob(y).mean() - Histogram(EDGES, truth).log_prob(y).mean())) < 2e-3


@pytest.mark.filterwarnings("ignore:'C' was deprecated")
def test_matches_scikit_learn_without_a_penalty():
    pred, y, _ = _rows(2000, 2)
    k = torch.searchsorted(EDGES[1:-1], y, right=True)
    x = pred.probs.clamp_min(1e-4).log().numpy()
    model = LogisticRegression(C=1e9, tol=1e-10, max_iter=10000).fit(x, k.numpy())
    out = DirichletCalibrator(1e-9).fit(pred, y)(pred).probs
    torch.testing.assert_close(out, torch.from_numpy(model.predict_proba(x)), atol=2e-3, rtol=0)


def test_a_large_penalty_changes_nothing_and_the_best_of_several_is_taken():
    pred, y, _ = _rows(3000, 3)
    same = DirichletCalibrator(1e9).fit(pred, y)(pred).probs
    torch.testing.assert_close(same, pred.probs, atol=2e-4, rtol=0)  # but for the floor
    cal = DirichletCalibrator([1e9, 1.0, 1e6]).fit(pred, y)
    assert cal.penalty_ == 1.0
    torch.testing.assert_close(cal(pred).probs, DirichletCalibrator(1.0).fit(pred, y)(pred).probs)


def test_labels_that_may_be_wrong():
    pred, y, _ = _rows(40000, 4)
    trust = torch.where(torch.arange(len(y)) % 2 == 0, 1.0, 0.4)
    wrong = torch.rand(len(y)) > trust
    given = torch.where(wrong, y[torch.randperm(len(y))], y)
    new, _, truth = _rows(5000, 5)

    def error(**known):
        return (DirichletCalibrator().fit(pred, given, **known)(new).probs - truth).abs().mean()

    assert error(inlier_prob=trust) < 0.01 < 0.05 < error()


def test_masked_rows_and_targets_beyond_the_edges():
    pred, y, _ = _rows(500, 6)
    keep = torch.arange(500) % 5 != 0
    half = Histogram(EDGES, pred.probs[keep])
    given = torch.where(keep, y, torch.nan)
    new = DirichletCalibrator().fit(pred, given, mask=keep)(pred).probs
    torch.testing.assert_close(new, DirichletCalibrator().fit(half, y[keep])(pred).probs)
    outside = torch.where(y >= 4, y + 100, torch.where(y < 1, y - 100, y))
    torch.testing.assert_close(
        DirichletCalibrator().fit(pred, outside)(pred).probs,
        DirichletCalibrator().fit(pred, y)(pred).probs,
    )


def test_refusals():
    pred, y, _ = _rows(50, 7)
    with pytest.raises(RuntimeError, match="fit"):
        DirichletCalibrator()(pred)
    with pytest.raises(TypeError, match="Histogram"):
        DirichletCalibrator().fit(Normal(y, 1.0), y)
    with pytest.raises(ValueError, match="share their edges"):
        DirichletCalibrator().fit(Histogram(EDGES + y[:, None], pred.probs), y)
    with pytest.raises(ValueError, match="positive"):
        DirichletCalibrator(0.0).fit(pred, y)
    with pytest.raises(ValueError, match="finite"):
        DirichletCalibrator().fit(pred, y * torch.nan)
    with pytest.raises(ValueError, match="inlier_prob"):
        DirichletCalibrator().fit(pred, y, inlier_prob=1.5)
    cal = DirichletCalibrator().fit(pred, y)
    with pytest.raises(ValueError, match="other edges"):
        cal(Histogram(EDGES * 2, pred.probs))
