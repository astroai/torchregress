---
icon: lucide/shapes
---

# Special targets

Limits, counts, waiting times and ratings are not Gaussian, and treating them as if they were
biases the fit. The likelihood of each kind is one call away.

![A law with a limit: values below it reported at the limit, or missing from the data; and a law cut into four ordered classes](../assets/math/limits.png){ width="861" }

| Target | Score it with |
|:--|:--|
| a value known only up to a limit | [`censor(pred, low=, high=)`][torchregress.distributions.censor] |
| a waiting time that may not be over | the same, on a positive family |
| rows beyond a limit are missing altogether | [`truncate(pred, low=, high=)`][torchregress.distributions.truncate] |
| a count | [`DistributionNLLLoss`][torchregress.losses.DistributionNLLLoss] with `Poisson`, `NegativeBinomial` or [`ZeroInflatedPoisson`][torchregress.distributions.ZeroInflatedPoisson] |
| photons read out by a detector | [`PoissonGaussianLoss`][torchregress.losses.PoissonGaussianLoss] |
| an amount that is often zero: rain, claims | [`mixture`][torchregress.distributions.mixture] with a value that is always zero; [`TweedieLoss`][torchregress.losses.TweedieLoss] for the mean alone |
| an ordered class: a rating, a stage | [`CumulativeLinkLoss`][torchregress.losses.CumulativeLinkLoss] |
| one shape per row: a spectrum, a light curve | [`LowRankGaussianLoss`][torchregress.losses.LowRankGaussianLoss]; for its shape alone, one minus the [`structural_similarity_1d`][torchregress.losses.structural_similarity_1d] |

## Limits

A detection limit, a saturated detector or a questionnaire that stops at "10 or more" give rows of
which only a bound is known. `censor` puts the probability of everything beyond the bound on the
bound itself:

```python
import torch
from torch.distributions import Normal
from torchregress.distributions import censor
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import nll, rmse

torch.manual_seed(0)
x = 4 * torch.rand(2000, 1) - 2
truth = torch.sin(2 * x)
y = truth + 0.3 * torch.randn_like(x)
limit = 0.5
seen = y.clamp(max=limit)  # everything above reads 0.5


def make_net(n_outputs):
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.SiLU(), torch.nn.Linear(64, n_outputs)
    )


def train(net, loss, steps=400):
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss(net(x)).backward()
        opt.step()
    return net.requires_grad_(False)


head = GaussianNLLLoss().distribution
naive = train(make_net(2), lambda out: nll(head(out), seen))
aware = train(make_net(2), lambda out: nll(censor(head(out), high=limit), seen))
for name, net in {"limits taken as values": naive, "with censor": aware}.items():
    print(f"{name:24}error of the mean {rmse(head(net(x)).mean, truth):.3f}")
```

```text
limits taken as values  error of the mean 0.206
with censor             error of the mean 0.035
```

Bounds can differ from row to row; `inf` means that a row has none. They are in the units of the
targets, so a change of units comes first: `censor(propagate(units, pred), high=limit)`.
Keep the rows at the limit: dropping them biases the fit as much as believing them. If they never
reached the table, use `truncate`.

## Waiting times

A time to an event is positive, and some rows are still waiting when the study ends. They are rows
with a lower limit:

```python
from torch.distributions import Exponential, LogNormal
from torchregress.metrics import concordance_index, pit, pit_ks

time = LogNormal(truth, 0.4).sample()
end = Exponential(torch.full_like(x, 0.3)).sample()  # when each row leaves the study
waiting = time > end
observed = torch.where(waiting, end, time)
limit = torch.where(waiting, end, torch.inf)         # only for the rows that still wait


def survival(out):
    return LogNormal(out[:, :1], torch.nn.functional.softplus(out[:, 1:]))


net = train(make_net(2), lambda out: nll(censor(survival(out), high=limit), observed))
pred = survival(net(x))
order = concordance_index(pred.mean, observed, censoring=waiting.int())
levels = pit(censor(pred, high=limit), observed)
print(f"error of the log time {rmse(pred.loc, truth):.3f}")
print(f"pairs in the right order {order:.0%}")
print(f"levels at most {pit_ks(levels):.3f} from uniform")
```

```text
error of the log time 0.026
pairs in the right order 85%
levels at most 0.016 from uniform
```

A row that still waits has a random level above that of its limit, so the levels of a right model are
uniform and the usual [calibration plots](plots.md) apply. The example
[Learn from patients who are still alive](../examples/censored-targets.md) has real waiting times.

## Counts

A Poisson count spreads as the square root of its mean. Most counts spread more, and a negative
binomial learns by how much:

```python
from torch.distributions import NegativeBinomial, Poisson
from torchregress.losses import DistributionNLLLoss

counts = NegativeBinomial(3.0, logits=truth).sample()
for family in (Poisson, NegativeBinomial):
    loss_fn = DistributionNLLLoss(family)
    net = train(make_net(loss_fn.n_outputs), lambda out: loss_fn(out, counts))
    print(f"{family.__name__:17} nll {loss_fn(net(x), counts):.2f}")
```

```text
Poisson           nll 2.45
NegativeBinomial  nll 2.21
```

The example [Let the score choose a law for counts](../examples/doctor-visits.md) builds more of them.

A detector does not return counts but `gain * count + bias`, with its own read noise.
`PoissonGaussianLoss` sums over the counts that a reading can come from, and the network predicts
the expected count. Any other count with known noise is
[`convolve(count, noise)`](noise.md):

```python
from torchregress.losses import PoissonGaussianLoss
from torchregress.metrics import coverage

rate = 5 * truth.exp()                                # a faint source
reading = 2.0 * Poisson(rate).sample() + 100 + 3.0 * torch.randn_like(x)
ccd = PoissonGaussianLoss(
    gain=2.0, offset=100.0, read_noise_variance=9.0, log_input=True
)
net = train(make_net(1), lambda out: ccd(out, reading))
print(f"error of the rate {rmse(net(x).exp(), rate) / rate.mean():.0%}")
inside = coverage(ccd.distribution(net(x)), reading, alpha=0.1)
print(f"90% intervals of a reading hold {inside:.0%}")
```

```text
error of the rate 4%
90% intervals of a reading hold 91%
```

## Amounts that are often zero

Rain, claims and catches are zero in many rows, and positive and skewed in the others. Mix a value
that is always zero with a positive distribution:

```python
from torchregress.distributions import cdf, mixture

dry = torch.rand_like(x) < torch.sigmoid(2 * x)
rain = torch.where(dry, 0.0, LogNormal(truth, 0.4).sample())


def amount(out):
    zero = Poisson(torch.zeros_like(x))                  # a count at rate 0 is always 0
    some = LogNormal(out[:, :1], torch.nn.functional.softplus(out[:, 1:2]))
    return mixture([zero, some], torch.stack([out[:, 2:], torch.zeros_like(x)], -1))


net = train(make_net(3), lambda out: nll(amount(out), rain))
pred = amount(net(x))
error = rmse(cdf(pred, 0.0), torch.sigmoid(2 * x))
print(f"error of the chance of a dry day {error:.3f}")
print(f"90% intervals hold {coverage(pred, rain, alpha=0.1):.0%}")
```

```text
error of the chance of a dry day 0.025
90% intervals hold 95%
```

At zero the loss is the log probability of a zero, elsewhere the log density of the amount. Every
score, interval and [recalibration](calibration.md) takes such a prediction. Boosted trees with a
quantile loss need no mixture: several of their quantiles are then zero, and `cdf(pred, 0.0)` is the
chance of a dry day here, too.

## Ordered classes

```python
from torchregress.losses import CumulativeLinkLoss
from torchregress.metrics import crps
from torchregress.models import CORALHead

rating = torch.bucketize(y[:, 0], torch.tensor([-0.8, -0.2, 0.2, 0.8]))  # 5 classes
loss_fn = CumulativeLinkLoss()
net = torch.nn.Sequential(
    torch.nn.Linear(1, 64), torch.nn.SiLU(), CORALHead(64, n_classes=5)
)
net = train(net, lambda out: loss_fn(out, rating))
pred = loss_fn.distribution(net(x))  # a Categorical over the classes
right = (pred.probs.argmax(-1) == rating).float().mean()
print(f"CRPS {crps(pred, rating):.3f}, the likeliest class is right in {right:.0%}")
```

```text
CRPS 0.277, the likeliest class is right in 62%
```

The loss compares the probability of exceeding each class, so an error by three classes costs more
than an error by one. `CORALHead` keeps these probabilities in order. For a network with one logit
per class, [`crps(Categorical(logits=out), rating)`][torchregress.metrics.crps] has the same
property.

## Other recipes

- **Rows missing beyond a limit** (a survey that only lists bright objects):
  `nll(truncate(pred, low=limit), y)`.
- **Counts with too many zeros**: `DistributionNLLLoss(ZeroInflatedPoisson)`.
- **The mean of an amount that is often zero**, as in insurance tariffs: `TweedieLoss(p=1.5)`.
- **Positive or bounded targets**: `DistributionNLLLoss` with `LogNormal`, `Gamma` or `Beta`, or any
  distribution moved by a transform of
  [`torch.distributions`](https://pytorch.org/docs/stable/distributions.html#module-torch.distributions.transforms).
- **Two curves that agree up to a smooth factor** (a spectrum with an unknown continuum):
  a covariance that spans that factor, see
  [Noisy labels and inputs](noise.md#an-unknown-smooth-term).

Definitions: [special targets](../math/special.md),
[counts](../math/likelihood.md#counts-and-positive-targets). API:
[losses](../api/losses.md), [distributions](../api/distributions.md).
