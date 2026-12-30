---
icon: lucide/sigma
---

# Estimate a mean from few labels

A label is expensive, a prediction is cheap. With a few labels and many predictions, the confidence interval of the mean gets narrower, and stays valid even if the model is wrong.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. A model trained on 150 patients predicts the other 292, of whom only a few get their label.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge

from torchregress.distributions import interval
from torchregress.inference import ppi_mean
from torchregress.metrics import coverage

X, y = load_diabetes(return_X_y=True)
model = Ridge(0.1).fit(X[:150], y[:150])
pred, y = torch.tensor(model.predict(X[150:])), torch.tensor(y[150:])

torch.manual_seed(0)
labelled, rest = torch.randperm(292).split([30, 262])
mean = ppi_mean(y[labelled], pred[labelled], pred[rest])  # a distribution
alone = ppi_mean(y[labelled], pred[labelled], pred[rest], power=0.0)
print(f"30 labels alone: {alone.mean.item():.0f} ± {alone.stddev.item():.0f}")
print(f"with 262 predictions: {mean.mean.item():.0f} ± {mean.stddev.item():.0f}")
print(f"mean of all 292: {y.mean():.0f}")
```

```text
30 labels alone: 147 ± 13
with 262 predictions: 150 ± 11
mean of all 292: 154
```

`power=0` leaves the predictions out. Is the interval right as often as it claims? Below, 500 draws from these patients, one per column, each with a few labelled ones and 1,000 predictions:

```python
truth, sizes = y.mean(), [15, 30, 60, 120]
many = torch.randint(292, (1000, 500))
laws = {}
for n in sizes:
    few = torch.randint(292, (n, 500))
    alone = ppi_mean(y[few], pred[few], pred[many], power=0.0)
    both = ppi_mean(y[few], pred[few], pred[many])
    laws[n] = alone, both
    a, b = alone.scale.mean(), both.scale.mean()
    right = coverage(both, truth.expand(500), alpha=0.05)
    print(f"{n:3} labels: ± {a:4.1f} alone, ± {b:4.1f} with predictions; "
          f"the 95% interval is right in {right:.0%}")
```

```text
 15 labels: ± 19.9 alone, ± 14.7 with predictions; the 95% interval is right in 95%
 30 labels: ± 14.2 alone, ± 10.2 with predictions; the 95% interval is right in 95%
 60 labels: ± 10.0 alone, ±  7.4 with predictions; the 95% interval is right in 93%
120 labels: ±  7.1 alone, ±  5.3 with predictions; the 95% interval is right in 95%
```

```python
names, colors = ["labels alone", "labels and predictions"], ["C2", "C0"]
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for i in range(2):
    low, high = interval(laws[30][i], alpha=0.05)
    rows = torch.arange(25) + 0.4 * i
    left.hlines(rows, low[:25], high[:25], color=colors[i], lw=2)
    errors = [laws[n][i].scale.mean() for n in sizes]
    right.plot(sizes, errors, "o-", c=colors[i], label=names[i])
left.axvline(truth, c="k", ls=":")
left.set(xlabel="95% interval of the mean", ylabel="25 draws of 30 labels", yticks=[])
right.set(xlabel="labels", ylabel="standard error of the mean", ylim=(0, 24))
right.set_xscale("log")
right.set_xticks(sizes, sizes)
right.minorticks_off()
right.legend()
```

![Intervals of the mean for 25 draws of 30 labels, and the standard error against the number of labels](../assets/gallery/prediction-powered-mean.png){ width="1011" }

- The labels measure how wrong the predictions are on average, and correct them: a bad model costs width, never coverage.
- Here the predictions are worth as many labels again: with 30 labels, the error is that of 60 labels alone.

**Used here:** [`ppi_mean`][torchregress.inference.ppi_mean], [`interval`][torchregress.distributions.interval], [averages and effects](../guide/inference.md), [prediction-powered inference](../math/inference.md).
