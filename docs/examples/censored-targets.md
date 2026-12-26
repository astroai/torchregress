---
icon: lucide/heart-pulse
---

# Learn from patients who are still alive

At the end of a study some patients live on: their survival time is only known to be longer. `censor` learns from them what they do say.

**Data.** The [Stanford heart transplants](https://www.statsmodels.org/stable/datasets/generated/heart.html), from statsmodels: 69 patients, the days from the operation to the death or to the last contact, and the age. 24 were alive at the last contact.

```python
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch
from torch.distributions import LogNormal

from torchregress.distributions import cdf, censor, quantile
from torchregress.metrics import nll

table = sm.datasets.heart.load_pandas().data
days, died, age = torch.tensor(table.to_numpy()).T
died = died == 1


def survival(theta, age):
    """The survival time in days, log-normal, with a median that depends on the age."""
    return LogNormal(theta[0] + theta[1] * (age - 48) / 10, theta[2].exp())


def fit(loss):
    theta = torch.tensor([5.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        value = loss(survival(theta, age))
        value.backward()
        return value

    opt.step(closure)
    return theta.detach()


last_contact = torch.where(died, torch.inf, days)
fits = {
    "alive: longer than this": fit(lambda p: nll(censor(p, high=last_contact), days)),
    "alive: taken as dead": fit(lambda p: nll(p, days)),
    "alive: left out": fit(lambda p: nll(p, days, mask=died)),
}
for name, theta in fits.items():
    median = quantile(survival(theta, torch.tensor(48.0)), 0.5)
    print(f"{name:24} median at the age of 48: {median:.0f} days")
```

```text
alive: longer than this  median at the age of 48: 224 days
alive: taken as dead     median at the age of 48: 124 days
alive: left out          median at the age of 48: 74 days
```

```python
t = torch.linspace(1, 1800, 300, dtype=torch.float64)
years = t / 365.25
counted = sm.SurvfuncRight(table["survival"], table["censors"])  # Kaplan-Meier

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
when = counted.surv_times / 365.25
axes[0].step(when, counted.surv_prob, "k", where="post", label="counted")
for (name, theta), color in zip(fits.items(), ["C0", "C2", "C3"]):
    alive = 1 - cdf(survival(theta, age), t[:, None])
    axes[0].plot(years, alive.mean(-1), c=color, label=name)
for patient, color in zip((30, 45, 60), ["C0", "C1", "C2"]):
    alive = 1 - cdf(survival(fits["alive: longer than this"], torch.tensor(patient)), t)
    axes[1].plot(years, alive, c=color, label=f"{patient} years old")
axes[0].set(title="all patients", ylabel="share alive")
axes[0].set_xlabel("years after the transplant")
axes[1].set(title="by age", xlabel="years after the transplant", ylim=(0, 1))
for ax in axes:
    ax.legend(fontsize=8)
```

![Survival curves of three fits over the Kaplan-Meier curve, and the predicted curves at three ages](../assets/gallery/censored-targets.png){ width="911" }

- The two easy ways out are both too gloomy, because those who live long are the ones still alive at the end.
- `censor` scores a death by its density and a patient alive by the chance to live longer. The fit then follows the counted share (the Kaplan-Meier estimate), and unlike it, it can tell the ages apart.
- `last_contact` is infinite where nothing was cut off. A detection limit is the same thing at the low end: [see through noise and limits](measurement-model.md).

**Used here:** [`censor`][torchregress.distributions.censor], [`nll`][torchregress.metrics.nll], [`cdf`][torchregress.distributions.cdf], [waiting times](../guide/special-targets.md#waiting-times).
