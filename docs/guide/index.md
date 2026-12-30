---
icon: lucide/map
---

# Guide

One page per task: the code first, then when to use it, with links to the math and the API.

<div class="grid cards" markdown>

-   :lucide-waves:{ .lg .middle } **Predict**

    ---

    [Distributions](distributions.md) ·
    [Quantiles](quantiles.md) ·
    [Outliers](robust.md) ·
    [Several targets](several-targets.md) ·
    [Limits, counts, classes](special-targets.md)

-   :lucide-blocks:{ .lg .middle } **Compose**

    ---

    [Compose predictions](compose.md): instruments, limits, constraints, ensembles and post-hoc
    steps in one model · [Your own loss](your-own-loss.md)

-   :lucide-brackets:{ .lg .middle } **Trust**

    ---

    [Intervals with a guarantee](intervals.md) ·
    [Calibration](calibration.md) ·
    [Ensembles](ensembles.md) ·
    [Scores](metrics.md)

-   :lucide-triangle-alert:{ .lg .middle } **Difficult data**

    ---

    [Noisy labels and inputs](noise.md) ·
    [Imbalanced targets](imbalanced.md) ·
    [Data that change](shift.md)

-   :lucide-sigma:{ .lg .middle } **Conclude**

    ---

    [Averages and effects](inference.md) ·
    [Parameters of a simulator](likelihood-free.md)

-   :lucide-wrench:{ .lg .middle } **Work**

    ---

    [In practice](practice.md) ·
    [Plots](plots.md) ·
    [Experimental methods](experimental.md)

</div>

## Three ways to use the library

| Style | Looks like | Use it when |
|:--|:--|:--|
| PyTorch modules | `loss = GaussianNLLLoss()(net(x), y)` | you own the training loop |
| Post-hoc objects | `cp = SplitConformal(alpha=0.1).fit(pred_cal, y_cal)`, then `interval(cp(pred))` | you already have a trained model |
| Estimators | `ConformalRegressor(model).fit(X, y)`, `JointRegressor().fit(X, y)` | you want arrays in, predictions out |
