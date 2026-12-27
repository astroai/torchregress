---
icon: lucide/blocks
---

# Compose predictions

A prediction is a [`torch.distributions`](https://pytorch.org/docs/stable/distributions.html)
object, so predictions compose as Python calls. Seven operators make new distributions from old ones:

![Seven panels, one per operator: the density of the result over the densities that it was made from](../assets/gallery/operators.png){ width="1111" }

| Operator | Gives the distribution of |
|:--|:--|
| [`mixture(members)`][torchregress.distributions.mixture] | a draw from one of the members, such as an ensemble |
| [`convolve(p, noise)`][torchregress.distributions.convolve] | \(Y + \varepsilon\), a measurement with a known error |
| [`propagate(f, p)`][torchregress.distributions.propagate] | \(f(Y)\), such as a change of units: `AffineTransform(273.15, 1.0)` to kelvin, `AffineTransform(22.5, -2.5)` from the log10 of a flux to a magnitude |
| [`censor(p, low, high)`][torchregress.distributions.censor] | \(Y\) reported at the limit when it is beyond it |
| [`truncate(p, low, high)`][torchregress.distributions.truncate] | \(Y\), given that it is between the limits |
| [`marginal(p, dims)`][torchregress.distributions.marginal] | some of several targets |
| [`condition(p, dims, values)`][torchregress.distributions.condition] | the other targets, once some are known |

A noise scale, a limit or the weights of a mixture can differ from row to row. For one target their shape
is `[N]` or `[N, 1]`, whichever of the two the prediction has. The code of the picture is in
[Seven operators in one picture](../examples/operators.md).

## In a line or two

```python
import torch
from torch.distributions import (
    AffineTransform, ExpTransform, MultivariateNormal, Normal, Poisson
)
from torchregress.distributions import (
    cdf, censor, condition, convolve, mixture, propagate, truncate
)

torch.manual_seed(0)
x = torch.linspace(-1, 1, 100)[:, None]
err = 0.1 + 0.2 * torch.rand(100, 1)               # an error bar per row
p, q = Normal(0.5 + x, 0.3), Normal(0.2 * x, 0.5)  # the predictions of two models

# a target that cannot be negative
positive = truncate(p, low=0.0)

# a model of the log of a flux; the noise and the detection limit are those of the flux
flux = convolve(propagate(ExpTransform(), p), Normal(0.0, err))
seen = censor(flux, low=2 * err)

# labels of which 5% are far off
errors = mixture([Normal(0.0, err), Normal(0.0, 10 * err)], torch.tensor([3.0, 0.0]))
labels = convolve(p, errors)

# photons, with the noise of the detector
counts = convolve(Poisson(p.mean.exp()), Normal(0.0, 3.0))

# p minus q, if they are independent, and the chance that p is the larger one
gap = convolve(p, propagate(AffineTransform(0.0, -1.0), q))
larger = 1 - cdf(gap, 0.0)

# the second of two linked targets, once the first is measured
link = torch.tensor([[0.09, 0.07], [0.07, 0.10]])
both = MultivariateNormal(torch.cat([p.mean, q.mean], -1), link)
second = condition(both, 0, p.sample()[:, 0])

# p for large x, q for small x
gated = mixture([p, q], torch.cat([x, -x], -1))

# one distribution for all rows together
everyone = mixture(p, dim=0)
```

Each result is a prediction again: train with its `nll`, score it, take its `interval`, or go on. The
pieces can hold learned parameters, such as the scale of the noise, the share of bad labels, or the
weights of `gated` from a network, which is then a mixture of experts. A distribution or a transform
[of your own](your-own-loss.md#a-distribution-of-your-own) composes in the same way.

The rest of the page builds one model from such pieces: labels with known errors and upper limits,
constraints, an ensemble, a recalibrated conformal interval and a table on disk. The example
[See through noise and limits](../examples/measurement-model.md) has the first two alone, with a figure.

## Sample data

The noise-free target rises with `x`. Each label carries its own known error, and
training labels below their detection limit are reported as upper limits. The
calibration and test rows are all measured.

```python
torch.manual_seed(0)
n = 3000
x = 4 * torch.rand(n, 1) - 2
truth = torch.tanh(2 * x) + 0.5 * x            # noise-free target
scatter = 0.1 + 0.15 * x.abs()                 # its spread at fixed x
err = 0.1 + 0.3 * torch.rand(n, 1)             # known error of each label
y = truth + scatter * torch.randn(n, 1) + err * torch.randn(n, 1)

train, cal, test = slice(0, 2000), slice(2000, 2500), slice(2500, None)
limit = 2 * err - 1.6                          # detection limit of each row
is_limit = (y < limit) & (torch.arange(n) < 2000).unsqueeze(-1)
y = torch.where(is_limit, limit, y)            # there, only y <= limit is known
```

## Constraints

```python
from torch.distributions import constraints, transform_to

positive = transform_to(constraints.greater_than(1e-3))


def make_net():
    return torch.nn.Sequential(
        torch.nn.Linear(1, 32), torch.nn.SiLU(),
        torch.nn.Linear(32, 32), torch.nn.SiLU(),
        torch.nn.Linear(32, 2),
    )


def head(out):
    """Network outputs [..., 2] -> Normal predictive of the noise-free target."""
    return Normal(out[..., :1], positive(out[..., 1:]))


def monotone_penalty(predict, grid):
    """Mean squared negative slope of the predictive mean over ``grid``."""
    grid = grid.clone().requires_grad_(True)
    (slope,) = torch.autograd.grad(predict(grid).mean.sum(), grid, create_graph=True)
    return torch.relu(-slope).square().mean()


grid = torch.linspace(-3, 3, 61).unsqueeze(-1)  # reaches past the data
```

A hard constraint maps a raw output onto its set: `transform_to(constraint)` is
torch's differentiable map onto `positive`, `interval(a, b)`, `simplex` and the
others. A soft constraint is a penalty added to the loss. Each grid row moves only its own
output, so the gradient of the summed mean is the slope at each row;
`torch.func.jacrev` gives full Jacobians.

## Noisy labels and upper limits

```python
from torchregress.metrics import nll

noise = Normal(0.0, err[train])
low = torch.where(is_limit[train], y[train], -torch.inf)  # an upper limit: y <= low

net = make_net()


def predict(x_new):
    return head(net(x_new))


opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for _ in range(500):
    opt.zero_grad()
    observed = censor(convolve(predict(x[train]), noise), low=low)
    loss = nll(observed, y[train]) + monotone_penalty(predict, grid)
    loss.backward()
    opt.step()
```

`convolve(pred, noise)` is the distribution of a measured label, the noise-free
target plus that label's error, so the network fits the noise-free target and its
scatter. `censor(..., low=limits)` scores an upper limit by its probability
\(F(\text{limit})\) instead of a density. Both are exact for Gaussian errors on
Normal, skew-normal and Gaussian-mixture predictives; most others of one target use
quadrature over the error ([noisy data](noise.md), [censored targets](special-targets.md)).

## Ensembles

```python
import copy

from torch.func import functional_call, stack_module_state, vmap

members = [make_net() for _ in range(5)]
params, buffers = stack_module_state(members)  # each weight stacked, [5, ...]
skeleton = copy.deepcopy(members[0]).to("meta")


def forward(x_new):
    run = lambda p, b: functional_call(skeleton, (p, b), (x_new,))  # noqa: E731
    return vmap(run)(params, buffers)  # [5, n, 2]


def ensemble(x_new):
    return mixture(head(forward(x_new)), dim=0)


opt = torch.optim.Adam(params.values(), lr=1e-2)
for _ in range(500):
    opt.zero_grad()
    observed = censor(convolve(head(forward(x[train])), noise), low=low)
    loss = -observed.log_prob(y[train]).mean() + monotone_penalty(ensemble, grid)
    loss.backward()
    opt.step()
```

`vmap` runs the members as one batched network. The operators broadcast over the
member axis, so every member trains on the same likelihood, and
`mixture(..., dim=0)` turns the member predictives into the ensemble's, a Gaussian
mixture with batch shape `[n, 1]` ([ensembles](ensembles.md)).

## Post-hoc steps in a chain

```python
from textwrap import fill

from torchregress.calibration import VarianceTemperatureScaler
from torchregress.conformal import CQR
from torchregress.metrics import coverage


def measured(x_new, err_new):
    """Predictive of a new measurement: the ensemble plus the label's error."""
    with torch.no_grad():
        return convolve(ensemble(x_new), Normal(0.0, err_new))


vts = VarianceTemperatureScaler().fit(measured(x[cal], err[cal]), y[cal])
try:
    CQR(alpha=0.1).fit(vts(measured(x[cal], err[cal])), y[cal])
except ValueError as error:
    print(fill(str(error), 88))

cqr = CQR(alpha=0.1).fit(vts(measured(x[cal], err[cal])), y[cal], folds=5)
out = cqr(vts(measured(x[test], err[test])))
print(f"90% intervals hold {coverage(out, y[test]):.0%}")
```

```text
CQR: 500 of 500 calibration rows were already used to fit an object upstream of this
prediction, which voids the coverage guarantee. Fit each post-hoc step on its own rows,
or cross-fit them with folds=.
90% intervals hold 88%
```

A fitted object takes a prediction and returns one, so a chain is nested calls. A
conformal fit refuses rows that a step upstream was fitted on: its guarantee needs
fresh rows. With `folds=5` it cross-fits the temperature instead (CV+), so both steps
use all 500 rows ([intervals](intervals.md)). The example
[From raw networks to intervals you can report](../examples/repair-chain.md) shows each step of such a
chain on real data.

## Tables

```python
from torchregress.distributions import from_table, to_table

with torch.no_grad():
    pred = ensemble(x[test])
columns, meta = to_table(pred, "mixture")  # exact: weights, means, scales
```

=== "FITS"

    ```python
    import torchfits

    torchfits.table.write("pred.fits", columns, header=meta, overwrite=True)
    back = from_table(
        torchfits.table.read_torch("pred.fits"), torchfits.read_header("pred.fits", hdu=1)
    )

    levels = [0.05, 0.16, 0.5, 0.84, 0.95]
    _, qmeta = to_table(pred, "quantiles", levels=levels)
    catalog = torchfits.table.writer("catalog.fits", header=qmeta, overwrite=True)
    with torch.no_grad(), catalog as out:
        for x_chunk in (4 * torch.rand(100_000, 1) - 2).split(25_000):
            out.write(to_table(ensemble(x_chunk), "quantiles", levels=levels)[0])
    ```

=== "Parquet"

    ```python
    import pyarrow as pa
    import pyarrow.parquet as pq

    qcolumns, qmeta = to_table(pred, "quantiles", levels=[0.05, 0.16, 0.5, 0.84, 0.95])
    table = pa.table({k: v.numpy() for k, v in qcolumns.items()}, metadata=qmeta)
    pq.write_table(table, "pred.parquet")

    table = pq.read_table("pred.parquet")
    back = from_table(
        {k: torch.tensor(table[k].to_numpy()) for k in table.column_names},
        table.schema.metadata,
    )
    ```

`to_table` turns a prediction into tensor columns, one row per prediction, and
string metadata that `from_table` reads back. `"params"` and `"mixture"` are exact;
`"quantiles"`, `"samples"` and `"histogram"` summarize. Neither file format is a
torchregress dependency: [torchfits](https://astroai.github.io/torchfits/) writes
the columns and metadata to FITS as they are, vector columns and long header values
included, and pyarrow writes Parquet. `from_table` takes the number of rows from the
columns, so a catalogue written in chunks reads back with the metadata of one chunk.

API: [distributions](../api/distributions.md).
