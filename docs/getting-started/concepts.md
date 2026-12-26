---
icon: lucide/lightbulb
---

# Concepts

## Predictions are distributions

For an input \(x\), the library predicts the distribution \(p(y \given x)\), as a
[`torch.distributions`](https://pytorch.org/docs/stable/distributions.html) object. A point
prediction, the probability of a value below a limit, a quantile and an interval are read off it,
with `pred.mean`, [`cdf`][torchregress.distributions.cdf]`(pred, limit)`,
[`quantile`][torchregress.distributions.quantile]`(pred, tau)` and
[`interval`][torchregress.distributions.interval]`(pred, alpha=0.1)`:

$$
\E[y \given x], \qquad F(\text{limit} \given x), \qquad F^{-1}(\tau \given x), \qquad
\bigl[F^{-1}(\alpha/2 \given x),\ F^{-1}(1 - \alpha/2 \given x)\bigr].
$$

One type in, one type out: a loss turns the output of the network into a distribution, a post-hoc
step takes a distribution and returns one, and every metric scores one.

```text
x ── network ── loss_fn.distribution ──▶ prediction ──▶ interval, crps, nll, report, to_table
                                          ▲      │
                                          └──────┘
                          ensemble, change of units, recalibration, conformal
```

## Two kinds of uncertainty

- **Noise** (aleatoric): the target varies at the same \(x\). More rows do not remove it. A loss with
  a spread learns it.
- **Ignorance** (epistemic): several models fit the training rows equally well and disagree
  elsewhere. More rows remove it. One network does not see it; an [ensemble](../guide/ensembles.md)
  does.

Both add up in the variance of the ensemble ([U2](../math/uncertainty.md#eq-ensemble-decomposition)).
An error that all members share shows in neither: only held-out rows reveal it.

## Proper scores

A score is proper when no prediction does better on average than the true distribution. The
likelihood (NLL), the CRPS, the pinball loss and the interval score are
[proper](../math/scores.md); coverage alone and the width alone are not. Train with a proper loss
(`loss.proper` says whether it is) and compare models with a proper score.

## Calibration, sharpness, coverage

A prediction is **calibrated** when its probabilities match frequencies, and **sharp** when it is
narrow. Among calibrated predictions, the sharpest is best; a proper score rewards both.

**Coverage** is the share of targets inside their intervals. [Conformal
prediction](../guide/intervals.md) guarantees it for any model, as long as the calibration rows and
the new rows are exchangeable: drawn alike, in any order. It holds on average over new rows. It is
not a promise for each \(x\), and when the data change it needs [weights](../guide/shift.md).

## Conventions

| | |
|:--|:--|
| Order of arguments | prediction first, observed values second, as in PyTorch: `loss_fn(out, y)`, `crps(pred, y)`, `cp.fit(pred, y)` |
| Shapes | `[n]` or `[n, 1]` for one target, `[n, d]` for several; the parameters of a prediction are on the last axis of the output |
| Broadcasting | none between prediction and target, except `[n]` against `[n, 1]` and one prediction for all rows: any other mismatch raises an error |
| `mask=` | `True` where the target was observed; the entries left out may be NaN |
| `weights=` | one per row or per entry; the result is the weighted mean |
| `reduction=` | `"mean"` by default; `"none"` keeps the values apart |
| `alpha=` | the share of targets that may fall outside: `alpha=0.1` is a 90% interval. Only the output of a conformal step has a level of its own |
| Draws | first axis, as in `Distribution.sample((S,))`: `[S, n, d]` |
| Network output | unconstrained numbers: the loss makes spreads positive and weights sum to one; `loss_fn.n_outputs` is the width it needs, `None` if that depends on the target |
| Rows for a post-hoc step | not the training rows; a chain of steps needs fresh rows or `folds=` |
| Units | those of the target; [`propagate`][torchregress.distributions.propagate] with a torch `Transform` changes them |
| Randomness | training, draws and the metrics that need draws use torch's global generator (`torch.manual_seed`); random splits, ties and resamples take `seed=` |
