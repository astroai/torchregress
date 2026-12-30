---
icon: lucide/filter
---

# Leave the hardest cases to a person

If a model may pass some patients on to a doctor, it should pass on those it is least sure about. Is its spread a good guide?

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. A random forest predicts each fifth of them from the others.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from torchregress.distributions import Empirical
from torchregress.metrics import risk_coverage_curve

X, y = load_diabetes(return_X_y=True)
trees = torch.zeros(500, 442)
for rest, fold in KFold(5, shuffle=True, random_state=0).split(X):
    forest = RandomForestRegressor(500, max_features=0.3, random_state=0)
    forest.fit(X[rest], y[rest])
    for draw, tree in zip(trees, forest.estimators_):
        draw[fold] = torch.tensor(tree.predict(X[fold])).float()

pred = Empirical(trees)  # each tree is one draw
error = (pred.mean - torch.tensor(y)).abs()
surest = pred.stddev.argsort()
for kept in (1.0, 0.5, 0.1):
    risk = error[surest[: round(442 * kept)]].mean()
    print(f"the surest {kept:4.0%} of the patients: mean error {risk:.0f}")
```

```text
the surest 100% of the patients: mean error 47
the surest  50% of the patients: mean error 39
the surest  10% of the patients: mean error 28
```

```python
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
dots = left.scatter(pred.mean, y, c=pred.stddev, s=14, cmap="viridis_r")
left.plot([25, 330], [25, 330], "k:", lw=1)
left.set(xlabel="predicted progression", ylabel="progression as it was")
fig.colorbar(dots, ax=left, label="spread of the trees")
curve = risk_coverage_curve(error, pred.stddev)
best = risk_coverage_curve(error, error)
right.plot(curve["coverage"], curve["risk"], label="drop the largest spreads first")
right.axhline(error.mean(), c="C2", label="drop at random")
right.plot(best["coverage"], best["risk"], "k:", label="drop the largest errors first")
right.set(xlabel="share of patients kept", ylabel="mean error of those kept")
right.set_ylim(0)
right.legend(loc="lower right")
```

![Progression against its prediction, coloured by the spread, and the mean error of the patients kept](../assets/gallery/selective-prediction.png){ width="1011" }

- A forest is a distribution: every tree is a draw, and `Empirical` holds them.
- The dotted curve drops the largest true errors first: no spread can do better. The flat line is what a useless spread would do.

**Used here:** [`Empirical`][torchregress.distributions.Empirical], [`risk_coverage_curve`][torchregress.metrics.risk_coverage_curve], [risk and coverage](../math/checks.md#which-rows-to-trust).
