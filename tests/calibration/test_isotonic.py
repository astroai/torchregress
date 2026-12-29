"""IsotonicMeanCalibrator against scikit-learn."""

import pytest
import torch
from sklearn.isotonic import IsotonicRegression
from torch.distributions import Categorical, HalfCauchy, Independent, Laplace, Poisson

from torchregress.calibration import IsotonicMeanCalibrator


@pytest.mark.parametrize("ties", [False, True])
def test_matches_scikit_learn(ties):
    torch.manual_seed(0)
    pred = torch.randn(300, dtype=torch.float64)
    pred = pred.round(decimals=1) if ties else pred
    y = pred**3 + torch.randn(300, dtype=torch.float64)
    cal = IsotonicMeanCalibrator().fit(pred, y)
    new = torch.linspace(-4, 4, 999, dtype=torch.float64)  # also outside the training range
    reference = IsotonicRegression(out_of_bounds="clip").fit(pred.numpy(), y.numpy())
    for x in (new, pred):
        expected = torch.from_numpy(reference.predict(x.numpy()))
        torch.testing.assert_close(cal(x), expected, atol=1e-10, rtol=0)


def test_shifts_distributions():
    torch.manual_seed(1)
    pred = Independent(Laplace(torch.randn(100, 2), 0.5), 1)
    cal = IsotonicMeanCalibrator().fit(pred, pred.mean * 0.5 + 3)
    out = cal(pred)
    assert isinstance(out, Independent) and out.batch_shape == (100,)
    torch.testing.assert_close(out.mean, pred.mean * 0.5 + 3, atol=0.2, rtol=0)
    torch.testing.assert_close(out.stddev, pred.stddev)
    torch.testing.assert_close(cal(pred.mean), out.mean)
    assert cal(pred.mean.unsqueeze(-1)).shape == (100, 2, 1)


def test_one_row_and_refusals():
    cal = IsotonicMeanCalibrator().fit(torch.tensor([1.0]), torch.tensor([5.0]))
    torch.testing.assert_close(cal(torch.tensor([-3.0, 1.0, 9.0])), torch.full((3,), 5.0))
    with pytest.raises(RuntimeError, match="fit"):
        IsotonicMeanCalibrator()(torch.zeros(3))
    with pytest.raises(ValueError, match="shape"):
        IsotonicMeanCalibrator().fit(torch.zeros(3), torch.zeros(4))
    with pytest.raises(TypeError, match="with a probability .* must stay"):
        cal(Categorical(torch.ones(3, 4)))
    with pytest.raises(TypeError, match="with a probability .* must stay"):
        IsotonicMeanCalibrator().fit(Poisson(torch.ones(5)), torch.ones(5))
    with pytest.raises(ValueError, match="5 of 5 predictive means are infinite; use PITCal"):
        IsotonicMeanCalibrator().fit(HalfCauchy(torch.ones(5)), torch.ones(5))
