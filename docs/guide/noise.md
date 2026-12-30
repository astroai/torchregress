---
icon: lucide/audio-waveform
---

# Noisy labels and inputs

Measured values come with error bars. Put them in the likelihood, as distributions, and the network
learns the relation behind the noise.

![Errors of the targets widen their law, errors of the inputs flatten a line, and SIMEX extrapolates the slope back to no noise](../assets/math/noise.png){ width="861" }

## Labels with error bars

`convolve(pred, noise)` is the distribution of what is measured: the target plus its error. Train
on that, and `pred` itself describes the target without the error.

```python
import torch
from torch.distributions import Normal
from torchregress.distributions import convolve
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import nll, rmse

torch.manual_seed(0)
x = 4 * torch.rand(3000, 1) - 2
truth = torch.sin(2 * x)
err = 0.1 + torch.rand_like(x)  # the error bar of each label
y = truth + 0.1 * torch.randn_like(x) + err * torch.randn_like(x)

head = GaussianNLLLoss().distribution


def train(loss, n_outputs=2, steps=500):
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.SiLU(), torch.nn.Linear(64, n_outputs)
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss(net).backward()
        opt.step()
    return net.requires_grad_(False)


ignored = train(lambda net: nll(head(net(x)), y))
modelled = train(lambda net: nll(convolve(head(net(x)), Normal(0.0, err)), y))
for name, net in {"errors ignored": ignored, "with convolve": modelled}.items():
    pred = head(net(x))
    print(f"{name:14}  error of the mean {rmse(pred.mean, truth):.3f}, "
          f"scatter {pred.stddev.mean():.2f} (in truth 0.10)")
```

```text
errors ignored  error of the mean 0.034, scatter 0.68 (in truth 0.10)
with convolve   error of the mean 0.030, scatter 0.10 (in truth 0.10)
```

Any noise distribution works, not only a Gaussian one: for labels of which some are far off, add a
[`mixture`][torchregress.distributions.mixture] of a narrow and a wide Gaussian. When the noise of the
targets of a row is correlated, give its covariance: `convolve(pred, MultivariateNormal(zeros, C))`.
Several errors go one around the other, in any order: `convolve(convolve(source, sky), read_noise)`.
When what is measured is a function of the target, such as a flux for its logarithm, put it in
between: `convolve(propagate(ExpTransform(), pred), Normal(0.0, err))`. Around it, `censor` adds the
detection limit of the instrument: [See through noise and limits](../examples/measurement-model.md).
An instrument whose scale nobody calibrated can still teach: [Learn from two instruments at
once](../examples/two-instruments.md).

## Noisy inputs

Noise in the inputs flattens the curve that a fit finds. If new inputs will carry the same noise and
you only want to predict `y`, that flatter curve is the right answer: change nothing. To learn the
relation with the clean input, use `simex`: it trains the network again on inputs with two and three
times the noise variance, and extrapolates the predictions back to no noise.

```python
from torchregress.algorithms import simex

clean = torch.randn(2000, 1)
x_obs = clean + 0.3 * torch.randn_like(clean)   # error bar of the inputs: 0.3
y_obs = torch.sin(2 * clean) + 0.1 * torch.randn_like(clean)
grid = torch.linspace(-1.5, 1.5, 100)[:, None]  # clean inputs
truth = torch.sin(2 * grid)


def curve(inputs):
    squares = lambda net: (net(inputs) - y_obs).square().mean()  # noqa: E731
    return train(squares, n_outputs=1, steps=300)(grid)


corrected = simex(curve, Normal(x_obs, 0.3), levels=(0.0, 1.0, 2.0), n_replicates=2)
print(f"error of the curve: a plain fit {rmse(curve(x_obs), truth):.3f}, "
      f"with simex {rmse(corrected['estimate'], truth):.3f}")
```

```text
error of the curve: a plain fit 0.117, with simex 0.045
```

For a line, or a curve with a few parameters, one fit is enough: on
`RegressionCalibration().fit(noisy)(noisy).mean` in place of the inputs, or with
`OrthogonalDistanceRegressionLoss`. Both need more care with a network, which can bend to fit the
noise.

The error bar of one noisy input also widens the prediction there: `propagate(net, Normal(x_new, 0.3))`.

## An unknown smooth term

Each row here is a curve: a peak, whose height depends on `x`, on a baseline that nobody modelled. A
covariance that spans every baseline averages the likelihood over them, so the network only has to
predict the peak.

```python
from torch.distributions import LowRankMultivariateNormal

t = torch.linspace(-1, 1, 80)
peak = torch.exp(-0.5 * (t / 0.1) ** 2)
basis = torch.stack([t**0, t, t**2], dim=-1)  # any parabola

rows = x[:1000]
height = 2 + torch.sin(2 * rows)
baseline = (torch.tensor([1.0, 0.0, 0.0]) + torch.randn(1000, 3)) @ basis.T
curves = height * peak + baseline + 0.1 * torch.randn(1000, 80)


def squares(net):
    return (net(rows) * peak - curves).square().mean()


def any_baseline(net):  # each coefficient is 0, give or take 10
    noise = torch.full((80,), 0.1**2)
    return nll(LowRankMultivariateNormal(net(rows) * peak, 10 * basis, noise), curves)


for loss in (squares, any_baseline):
    net = train(loss, n_outputs=1, steps=200)
    print(f"{loss.__name__:13} error of the height {rmse(net(rows), height):.2f}")

rest = curves - net(rows) * peak  # the baselines come back too
smooth = torch.linalg.lstsq(basis, rest.T).solution.T @ basis.T
print(f"error of the baselines {rmse(smooth, baseline):.3f}")
```

```text
squares       error of the height 1.48
any_baseline  error of the height 0.09
error of the baselines 0.025
```

## From measurements back to labels

When the measurement is long and noisy and the labels are few and well known, model it the other way
round: a network from the labels to the measurement, then a fit of the labels to each new row. The
fit weights every point by its error bar, and returns the errors of the labels.

```python
import math
from torchregress.algorithms import (
    BatchedIRLSFitConfig,
    BatchedIRLSProblem,
    batched_iteratively_reweighted_fit,
)
from torchregress.metrics import coverage


def measure(labels):  # position and height of a peak
    return labels[:, 1:] * torch.exp(-0.5 * ((t - labels[:, :1]) / 0.3) ** 2)


labels = torch.stack([torch.rand(1000) - 0.5, 1 + torch.rand(1000)], dim=-1)
decoder = torch.nn.Sequential(
    torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 80)
)
opt = torch.optim.LBFGS(
    decoder.parameters(), max_iter=400, line_search_fn="strong_wolfe"
)


def closure():
    opt.zero_grad()
    loss = (decoder(labels) - measure(labels)).square().mean()
    loss.backward()
    return loss


opt.step(closure)
decoder.requires_grad_(False)

new = labels[:500]
sigma = 0.1 + 0.2 * torch.rand(500, 80)  # the error bar of each point
observed = measure(new) + sigma * torch.randn(500, 80)
fit = batched_iteratively_reweighted_fit(
    BatchedIRLSProblem.gauss_newton(lambda theta, rows: decoder(theta)),
    labels.mean(0).expand(500, 2),  # where every fit starts
    observed,
    sigma**-2,
    config=BatchedIRLSFitConfig(weight_params={"nu": math.inf}),
)
pred = Normal(fit.theta, fit.standard_errors)
print(f"error of the labels {rmse(pred.mean, new):.3f}, "
      f"90% intervals hold {coverage(pred, new, alpha=0.1):.0%}")
```

```text
error of the labels 0.027, 90% intervals hold 91%
```

`nu` infinite means Gaussian errors. The default is a Student-t
([`student_t_nll`][torchregress.losses.student_t_nll]), which bad points cannot pull; when there are
none, it costs 6% of the precision. The error of the decoder itself is not in the error bars. When
the two are comparable, add its variance to `sigma**2`, or give it as a fraction of the model:
`eta=0.02` for 2% ([`effective_precision`][torchregress.losses.effective_precision]).

## Labels that are distributions

- A histogram per row, such as votes: `BinnedDensityLoss(edges)` for one value or a Gaussian per row
  (`sigma=`), `DiscreteWasserstein1Loss(edges)` for the masses, which also counts how far the
  predicted mass is off.
- A Gaussian per row, such as the prediction of a larger model:
  `torch.distributions.kl_divergence(label, pred).mean()`.
- `K` draws or repeated measurements per row, `[n, K]`: average the loss over them,
  `loss_fn(out[:, None].expand(-1, K, -1), draws)`.
- Some labels are plainly wrong: see [Outliers](robust.md).

Definitions: [measurement errors](../math/noise.md). API:
[losses](../api/losses.md), [algorithms](../api/algorithms.md).
