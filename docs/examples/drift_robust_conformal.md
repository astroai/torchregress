# Drift-Budgeted Conformal

→ Guide: [Drift-budgeted conformal](../methods/conformal/drift.md). API: [Drift-budgeted conformal](../api/calibration.md#drift-budgeted-conformal-calibrationdrift).

This example shows what plain and weighted split conformal do when $p(y \mid x)$ drifts, what a declared drift budget restores, what it costs in width, and how to check a budget with a few target labels.
One script covers two datasets, selected with `--dataset`:

| `--dataset` | Data | Drift | Seed / splits |
|:------------|:-----|:------|:--------------|
| `synthetic` (default) | $y = x + \varepsilon$, $\varepsilon \sim \mathcal N(0, 1)$, least-squares model | three scenarios, below | seeds 0 to 49; 500 train / 1000 calibration / 2000 target per seed |
| `diabetes` | [`sklearn.datasets.load_diabetes`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html), `sex` removed from the features | fit and calibrate on one sex, predict the other | seed 0; half of the source sex for training, half for calibration |

Script: `examples/drift_robust_conformal.py`

## Synthetic scenarios

- `location`: the target residual mean moves by 0.6 sd, a KL drift of $0.6^2/2 = 0.18$ nats.
- `tail selection`: the target over-represents the source 10% residual tail by an odds factor of 5.
- `covariate + location`: $x$ moves from $\mathcal N(0, 1)$ to $\mathcal N(1, 1)$ (oracle weights $w(x) = e^{x - 1/2}$) and the residual mean moves by 0.6 sd.

## Results

`synthetic`, $\alpha = 0.1$, mean over 50 seeds:

| Scenario | Method | Coverage | Width | Infinite intervals |
|:--|:--|:-:|:-:|:-:|
| location | Split CP | 0.837 | 3.31 | 0 |
| location | KL budget 0.18 | 0.984 | 5.59 | 0 |
| location | Lévy–Prokhorov local 0.6 | 0.947 | 4.51 | 0 |
| tail selection | Split CP | 0.665 | 3.31 | 0 |
| tail selection | Odds tilt 5 | 0.927 | 4.66 | 0 |
| tail selection | KL budget 0.10 | 0.944 | 4.86 | 0 |
| covariate + location | Weighted CP (oracle weights) | 0.840 | 3.33 | 0 |
| covariate + location | Weighted + KL budget 0.18 | 0.985 | 5.64 | 0.077 |

Correct weights do not help with the drift of $p(y \mid x)$ (0.840). The family that matches the mechanism is the tightest: Lévy–Prokhorov for an offset, the odds tilt for selection on $y$. With covariate shift, 7.7% of target points have weights so large that a KL budget of 0.18 cannot be certified with 1000 calibration points; their intervals are infinite, which is the honest answer (`breakdown_budget(test_weights=...)` says which).

`diabetes`, $\alpha = 0.1$, KL budget backtested on age tertiles of the calibration rows (`worst_subgroup_budget`), then checked with 30 labelled target rows (`check_budget`):

| Source → target | Method | Coverage | Width | Check (misses / 30, p) |
|:--|:--|:-:|:-:|:--|
| sex group 0 → 1 | Split CP | 0.913 | 197 | 1, p = 0.96 |
| sex group 0 → 1 | Backtested KL budget (0.0075) | 0.937 | 216 | 1, p = 0.96 |
| sex group 1 → 0 | Split CP | 0.817 | 176 | 7, p = 0.026 (rejected) |
| sex group 1 → 0 | Backtested KL budget (0.023) | 0.885 | 199 | 5, p = 0.18 |

Going from sex group 1 to 0, split conformal under-covers (0.817), and 30 target labels are enough to reject it at the 5% level. The backtested budget recovers most of the gap but not all (0.885): the age groups of the source differ less than the two sexes do, which is the limit of a backtested budget. With about 100 calibration rows per sex these numbers move by a few points between seeds.

## Run

```bash
pixi run python examples/drift_robust_conformal.py                      # synthetic
pixi run python examples/drift_robust_conformal.py --dataset diabetes   # real data
pixi run python examples/drift_robust_conformal.py --dataset diabetes \
    --summary-json-path results/drift_robust_conformal_diabetes.json
```
