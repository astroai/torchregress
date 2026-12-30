---
hide:
  - navigation
  - toc
---

<div class="tr-hero" markdown>
<div class="tr-hero__fan"></div>
<div class="tr-hero__inner" markdown>
<img class="tr-hero__logo" src="assets/images/logo.png" alt="" width="640" height="640">
<p class="tr-hero__headline">Building blocks for uncertainty-aware regression in PyTorch</p>
<p class="tr-hero__lede">torchregress adds predictive distributions, intervals with guaranteed
coverage and robust fits to your PyTorch training loop.</p>
<div class="tr-hero__actions" markdown>
[:lucide-rocket: Quick start](getting-started/quickstart.md){ .tr-btn .tr-btn--primary }
[:lucide-chef-hat: Cookbook](cookbook.md){ .tr-btn .tr-btn--ghost }
[:lucide-download: Install](getting-started/installation.md){ .tr-btn .tr-btn--ghost }
[:lucide-book-open: API](api/index.md){ .tr-btn .tr-btn--ghost }
</div>
<div class="tr-hero__code" markdown>

```bash
pip install torchregress
```

</div>
</div>
</div>

<div class="tr-below" markdown>

# torchregress

## What it does

<div class="grid cards tr-shots" markdown>

-   [![Predicted mean and band over the data](assets/home/predict.svg)](examples/gaussian-head.md)

    :lucide-waves: **Predict a distribution**

    Gaussian, skewed, heavy-tailed, counts, mixtures, flows, quantiles: one loss each, and one kind
    of prediction.

    [:octicons-arrow-right-24: Distributions](guide/distributions.md)

-   [![Predicted band before and after its repair](assets/home/intervals.svg)](examples/conformalized-quantiles.md)

    :lucide-brackets: **Intervals that hold**

    Conformal prediction around any model: 90% intervals contain 90% of the new values, overall, per
    group or near each input.

    [:octicons-arrow-right-24: Intervals](guide/intervals.md)

-   [![Two fits to data with labels in the wrong unit](assets/home/difficult.svg)](examples/robust-losses.md)

    :lucide-shield: **Difficult data**

    Outliers, error bars on labels and inputs, limits, missing values, rare targets, new inputs that
    differ from the old.

    [:octicons-arrow-right-24: Guide](guide/index.md)

-   [![A tilted region for two targets](assets/home/several.svg)](examples/joint-targets.md)

    :lucide-scatter-chart: **Several targets together**

    Joint predictions that keep the link between targets, with regions for the whole vector and
    checks of the dependence.

    [:octicons-arrow-right-24: Several targets](guide/several-targets.md)

-   [![A curve behind noisy labels that stop at a limit](assets/home/compose.svg)](examples/measurement-model.md)

    :lucide-blocks: **Predictions that compose**

    Average an ensemble, add a known error, cut at a detection limit, change the units: each step
    takes a distribution and returns one.

    [:octicons-arrow-right-24: Compose](guide/compose.md)

-   [![Intervals of test patients with their observed values](assets/home/table.svg)](getting-started/quickstart.md)

    :lucide-table: **A table, in one call**

    Arrays in, distributions out: several networks, trained, weighted by their scores and
    recalibrated, for one target or several.

    [:octicons-arrow-right-24: One call](getting-started/quickstart.md#or-in-one-call)

</div>

## At a glance

=== "Train"

    ```python
    import torch
    import torchregress as tr

    x, y = torch.randn(512, 8), torch.randn(512, 1)
    net = torch.nn.Sequential(
        torch.nn.Linear(8, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2)
    )
    loss_fn = tr.GaussianNLLLoss()

    loss_fn(net(x), y).backward()        # a loss is a module: use it in your own loop
    pred = loss_fn.distribution(net(x))  # a torch.distributions object, one per row
    ```

=== "Guarantee"

    ```python
    x_cal, y_cal, x_new = torch.randn(200, 8), torch.randn(200, 1), torch.randn(50, 8)
    pred_cal, pred_new = (loss_fn.distribution(net(v).detach()) for v in (x_cal, x_new))

    cp = tr.SplitConformal(alpha=0.1).fit(pred_cal, y_cal)
    low, high = tr.interval(cp(pred_new))  # 90% of new targets fall inside
    ```

=== "Score"

    ```python
    from torchregress.metrics import report

    tr.crps(pred, y), tr.nll(pred, y)       # how good is the whole distribution?
    tr.coverage(pred, y, alpha=0.1)         # how many targets do the 90% intervals hold?
    tr.crps(pred, y, reduction="none")      # one score per row
    report(pred, y)                         # all the scores that apply, by name
    ```

=== "Compose"

    ```python
    from torch.distributions import AffineTransform, Normal
    from torchregress.distributions import censor, convolve, propagate

    ensemble = tr.mixture([pred, Normal(pred.mean + 0.1, pred.stddev)])
    measured = convolve(ensemble, Normal(0.0, 0.3))  # plus a known error bar
    reading = censor(measured, high=2.0)             # on an instrument that stops at 2
    kelvin = propagate(AffineTransform(273.15, 1.0), measured)
    ```

=== "In one call"

    ```python
    model = tr.JointRegressor("gaussian").fit(x, y)  # trains and calibrates a network
    pred_new = model.predict(x_new)                  # a distribution per row
    region = model.region(x_new, alpha=0.1)          # 90% of new targets fall inside
    low, high = tr.interval(region)
    ```

## Why torchregress

| You need | In plain PyTorch | With torchregress |
|:--|:--|:--|
| A predictive distribution | `nn.GaussianNLLLoss`, Gaussian only | the families of torch and seven more, mixtures, flows, quantiles; masks and weights on every loss |
| Coverage that you can state | split conformal by hand | [`SplitConformal`][torchregress.conformal.SplitConformal], [`CQR`][torchregress.conformal.CQR], per group, local, cross-validated, weighted for new inputs |
| Honest evaluation | MSE | [CRPS, likelihood, interval, energy and variogram scores](guide/metrics.md), PIT and calibration errors, tested against reference implementations |
| Several targets | independent heads | covariances, copulas and flows, [one region per row](guide/several-targets.md) |
| A number for a paper | a mean of predictions, with their bias | [prediction-powered and doubly robust estimates](guide/inference.md), with confidence intervals |

There is no trainer to adopt: losses are modules, metrics are functions, and predictions are
`torch.distributions` objects. For a table, [`JointRegressor`][torchregress.joint.JointRegressor]
trains the networks for you. The [benchmarks](benchmarks/index.md) compare the results with MAPIE,
LightGBM, TabPFN and other libraries.

## Where to go next

<div class="grid cards" markdown>

-   :lucide-rocket:{ .lg .middle } **[Quick start](getting-started/quickstart.md)**

    ---

    Train a model, get 90% intervals and check their coverage.

-   :lucide-compass:{ .lg .middle } **[Choose a method](getting-started/choose.md)**

    ---

    From your problem to the loss or method to start with.

-   :lucide-chef-hat:{ .lg .middle } **[Cookbook](cookbook.md)**

    ---

    Short recipes, next to the scikit-learn, MAPIE or torchmetrics code that does the same.

-   :lucide-image:{ .lg .middle } **[Examples](examples/index.md)**

    ---

    Figures, most of them on real data, and the code that draws them.

-   :lucide-lightbulb:{ .lg .middle } **[Concepts](getting-started/concepts.md)**

    ---

    The few ideas and conventions behind every call.

-   :lucide-sigma:{ .lg .middle } **[Math](math/index.md)**

    ---

    The definition and the properties behind each loss, score and guarantee.

</div>

</div>
