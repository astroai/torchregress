---
icon: lucide/split
---

# Estimate the effect of a treatment

When sicker patients are treated more often, the treated do worse than the others even if the treatment helps. A doubly robust estimate removes the difference between the two groups.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. The treatment is simulated, so that its effect is known: it lowers the progression by 25, and patients at high risk get it more often.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, LogisticRegression

from torchregress.inference import doubly_robust_scores

X, y = (torch.tensor(a) for a in load_diabetes(return_X_y=True))
X = X * len(X) ** 0.5  # inputs of unit spread
risk = X[:, 2] + X[:, 8]  # body-mass index and blood fat
effect = -25.0


def treat():
    """Treat some, those at risk more often; return who, and the outcomes."""
    treated = torch.bernoulli(torch.sigmoid(0.6 * risk))
    return treated, y + effect * treated


def estimate(treated, outcome):
    """The mean effect and the half width of its 95% interval."""
    scores = doubly_robust_scores(
        outcome, treated, X,
        outcome_model=LinearRegression(), propensity_model=LogisticRegression(),
    )["scores"]
    gain = scores[:, 1] - scores[:, 0]  # one value per patient
    return gain.mean(), 1.96 * gain.std() / len(gain) ** 0.5


torch.manual_seed(0)
treated, outcome = treat()
naive = outcome[treated == 1].mean() - outcome[treated == 0].mean()
mean, half = estimate(treated, outcome)
print(f"treated minus untreated: {naive:+.0f}")
print(f"doubly robust: {mean:+.0f} ± {half:.0f}, the truth is {effect:+.0f}")
```

```text
treated minus untreated: +23
doubly robust: -19 ± 13, the truth is -25
```

```python
fig, (left, right) = plt.subplots(
    1, 2, figsize=(11, 3.8), width_ratios=[2, 3], layout="constrained"
)
for group, color, name in [(0, "0.6", "untreated"), (1, "C0", "treated")]:
    rows = treated == group
    left.scatter(risk[rows], outcome[rows], s=8, c=color, label=name)
left.set(xlabel="risk (body-mass index and blood fat)", ylabel="disease progression")
left.legend(loc="upper left")
naive, robust = [], []
for _ in range(20):  # the same patients, treated at random anew
    treated, outcome = treat()
    naive.append(outcome[treated == 1].mean() - outcome[treated == 0].mean())
    robust.append(estimate(treated, outcome))
mean, half = torch.tensor(robust).T
right.scatter(range(20), naive, marker="x", c="C2", label="difference of means")
right.errorbar(range(20), mean, half, fmt="o", c="C0", ms=4, capsize=2,
               label="doubly robust, 95% interval")
right.axhline(effect, c="k", ls=":", label="true effect")
right.axhline(0, c="0.8", lw=1, zorder=0)
right.set(xlabel="20 random treatments", ylabel="estimated effect")
right.set(xticks=[], ylim=(-60, 75))
right.legend(ncols=3, loc="upper center", fontsize=8)
```

![Treated patients are at higher risk, and the effect estimated in 20 random treatments, naively and doubly robust](../assets/gallery/causal-effect.png){ width="1111" }

- The difference of means has the wrong sign every time: it shows who was treated, not what the treatment does.
- Two models correct it: one predicts the outcome, the other who gets treated. The estimate is right if either of them is, hence "doubly".
- Each row is predicted by models that did not see it, so flexible models are welcome too.

**Used here:** [`doubly_robust_scores`][torchregress.inference.doubly_robust_scores], [averages and effects](../guide/inference.md#effects), [definitions](../math/inference.md#effects).
