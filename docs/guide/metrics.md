---
icon: lucide/gauge
---

# Score a prediction

Every metric takes the prediction first, then the target.
[`report`][torchregress.metrics.report] computes all that apply.

```python
import torch
from torch.distributions import Normal
from torchregress.metrics import coverage, crps, report, rmse

torch.manual_seed(0)
x = torch.randn(1000)
y = x + (0.5 + 0.5 * x.abs()) * torch.randn(1000)        # noisier away from zero
pred = Normal(x, 1.0)                                    # one spread for every row

print(rmse(pred, y), crps(pred, y), coverage(pred, y, alpha=0.1))
for name, value in report(pred, y).items():
    print(f"{name:18} {value:.3f}")
```

## Which one

| Question | Metrics |
|:--|:--|
| How good is the whole distribution? | [`crps`][torchregress.metrics.crps], [`nll`][torchregress.metrics.nll]; from quantiles [`pinball`][torchregress.metrics.pinball], from a histogram [`cde_loss`][torchregress.metrics.cde_loss], from a mean and covariance alone [`dawid_sebastiani`][torchregress.metrics.dawid_sebastiani] |
| How good is the interval? | [`interval_score`][torchregress.metrics.interval_score]; its two sides are [`coverage`][torchregress.metrics.coverage] and [`interval_width`][torchregress.metrics.interval_width] |
| How far off is the point prediction? | The mean of a distribution: [`rmse`][torchregress.metrics.rmse], [`mse`][torchregress.metrics.mse], [`r2`][torchregress.metrics.r2], [`bias`][torchregress.metrics.bias]; its median: [`mae`][torchregress.metrics.mae], and with outliers [`nmad`][torchregress.metrics.nmad], [`outlier_fraction`][torchregress.metrics.outlier_fraction] |
| Several targets together? | [`energy_score`][torchregress.metrics.energy_score] with [`variogram_score`][torchregress.metrics.variogram_score]; correlations [`dependence_error`][torchregress.metrics.dependence_error] |
| Is it calibrated? | [`pit`][torchregress.metrics.pit] with [`pit_ks`][torchregress.metrics.pit_ks], [`calibration_error`][torchregress.metrics.calibration_error]; several targets [`hpd_coverage`][torchregress.metrics.hpd_coverage], [`reduced_chi2`][torchregress.metrics.reduced_chi2] |
| Where does the coverage fail? | [`coverage_by_group`][torchregress.metrics.coverage_by_group], [`conditional_coverage`][torchregress.metrics.conditional_coverage], [`conditional_coverage_gap`][torchregress.metrics.conditional_coverage_gap], [`worst_slab_coverage`][torchregress.metrics.worst_slab_coverage] |
| Does the uncertainty find the bad rows? | [`risk_coverage_curve`][torchregress.metrics.risk_coverage_curve]; where it comes from [`uncertainty_decomposition`][torchregress.metrics.uncertainty_decomposition] |
| Are the posteriors of a simulator right? | [`sbc_ranks`][torchregress.metrics.sbc_ranks], [`multivariate_ranks`][torchregress.metrics.multivariate_ranks] with [`rank_pvalues`][torchregress.metrics.rank_pvalues]; [`tarp_level`][torchregress.metrics.tarp_level] |
| Is the order of waiting times right? | [`concordance_index`][torchregress.metrics.concordance_index], also when some are not over |
| Is the difference real? | [`block_bootstrap_ci`][torchregress.metrics.block_bootstrap_ci] |

- **Compare models with a proper score:** the CRPS (in the units of the target, calm about a few bad
  rows) or the likelihood (hard on confident mistakes). The others say *why* one is better.
- **Coverage needs a width next to it**, and calibration a score: the distribution of all training
  targets, predicted for every row, is calibrated and useless.
- **Several targets:** the energy score hardly sees a wrong correlation, the variogram score does.

## Part of the rows

```python
from torchregress.metrics import coverage_by_group

print(rmse(pred, y, mask=y > y.quantile(0.9)))               # the largest 10% of the targets
inside = coverage(pred, y, alpha=0.1, reduction="none")
bins = coverage_by_group(inside, torch.bucketize(x.abs(), torch.tensor([0.5, 1.0, 1.5])))
print(bins["coverage"])                                      # near zero to far from it
```

The intervals cover 92% of the rows: 99% near zero and 75% far from it. `mask` (true where
the target was observed) and `weights` work in every metric, as in the losses.

## Is the difference real?

Rows of one field, patient or day are not independent. Resample whole blocks, and let the statistic
be the difference of two models:

```python
from torchregress.metrics import block_bootstrap_ci

field = torch.arange(1000) // 25                         # 40 fields of 25 rows
better = Normal(x, 0.5 + 0.5 * x.abs())                  # the right spread for each row
gain = crps(pred, y, reduction="none") - crps(better, y, reduction="none")
out = block_bootstrap_ci(lambda rows: gain[rows].mean(), field)
print(out["value"], out["lower"], out["upper"])
```

## Is the posterior right?

Draw parameters from the prior, simulate data, and ask for the posterior. The true parameters must
then look like one more draw of it:

```python
from torchregress.distributions import Empirical
from torchregress.metrics import pit_ks, rank_pvalues, sbc_ranks, tarp_level

truth = torch.randn(2000, 2)                             # prior N(0, 1)
data = truth + torch.randn(2000, 2)                      # the posterior is N(data / 2, 1 / 2)
reference = torch.randn(2000, 2)                         # any points that ignore the truth
for scale in (0.5**0.5, 0.5 * 0.5**0.5):                 # exact, then half the width
    posterior = Empirical(data / 2 + scale * torch.randn(100, 2000, 2), event_dims=1)
    ranks = sbc_ranks(posterior, truth)
    print(rank_pvalues(ranks, n_samples=100), pit_ks(tarp_level(posterior, truth, reference)))
```

Thin an MCMC chain first: the draws must be independent. A pass says that the posterior is right for
the simulator, not that the simulator is right.

## Conventions

- `reduction="none"` gives one score per row. Average those over batches with any running mean.
- `alpha` is the miscoverage: 0.1 is a 90% interval.
- The `nll` of `Independent(Normal(...), 1)`, one law per row, adds up its `d` targets: it is `d` times
  that of the `Normal` of shape `[n, d]`, which counts each value. Compare models in the same form.
- Scores are exact where a formula exists. [`crps`][torchregress.metrics.crps] integrates the CDF of
  any other distribution, [one of your own](your-own-loss.md#a-distribution-of-your-own) included, with
  an error near 1e-5 of the score. The scores of several targets, and distributions without a CDF, use
  `n_samples=256` draws.
- `relative=True` divides residuals by \(1 + y\), the convention for photometric redshifts.
- Tensors, arrays, lists and frames all work, here and in every `fit`; `[n]` and `[n, 1]` match, nothing
  else broadcasts except one prediction for all rows.

Definitions: [scoring rules](../math/scores.md), [calibration and coverage](../math/checks.md).
API: [metrics](../api/metrics.md).
