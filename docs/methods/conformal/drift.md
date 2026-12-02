# Drift-Budgeted Conformal

> ← [Distributional Conformal](distributional.md) | [Conformal Overview](index.md) →

Weighted conformal prediction repairs a change in the input distribution $p(x)$. It cannot see a change in $p(y \mid x)$: two targets with the same inputs and different conditional laws produce the same weights, so **no method that uses only unlabelled target inputs can certify coverage under conditional drift**. What can be certified is coverage under a **declared** amount of drift. `torchregress.calibration.DriftRobustConformal` takes that declaration as a `DriftBudget` and returns thresholds that keep $1 - \alpha$ for every target inside it.

!!! warning "Research-track API"
    These classes are tested (`tests/calibration/test_drift.py`, `test_drift_audit.py`) but are not yet library defaults. The guarantee is only as good as the budget: a budget smaller than the real drift gives intervals that under-cover, exactly like plain conformal.

!!! info "Infinite sets are the honest answer"
    A larger budget needs a higher source level. Once that level exceeds what $n$ calibration points (and the test point's weight) can certify, the threshold is $+\infty$. `breakdown_budget()` reports where this happens, per test point.

---

## How it works

!!! abstract "Summary"
    **Budget:** a family of targets around the source (KL, $\chi^2$, TV, odds tilt, Lévy–Prokhorov) and its size
    **Rule:** run split or weighted conformal at source level $\beta = g^{-1}(1 - \alpha)$
    **Requires:** calibration scores; optionally weights $w(x)$ or bounds on them

Let $P$ be the source and $\tilde P = Q_X \times P_{Y \mid X}$ the source conditional law on the target inputs (with no covariate shift, $\tilde P = P$). Weighted split conformal at level $\beta$ gives $\tilde P(S \le \hat t_\beta) \ge \beta$ (Tibshirani et al. 2019). A budget defines a worst-case coverage function $g$: every target $Q$ in the family satisfies $Q(A) \ge g(\tilde P(A))$ for every event $A$. Because $g$ is increasing and convex, averaging over the calibration draw gives

$$Q\bigl(S \le \hat t_\beta\bigr) \;\ge\; g(\beta), \qquad \text{so } \beta = g^{-1}(1 - \alpha) \text{ certifies } 1 - \alpha$$

(Cauchois et al. 2024; with weights, Ai and Ren 2024). For KL, $\chi^2$ and TV the ball is on the joint law against $\tilde P$, which equals the drift of $p(y \mid x)$ averaged over target inputs: $\mathbb E_{Q_X} D\bigl(Q_{Y\mid X} \,\|\, P_{Y \mid X}\bigr) \le \rho$.

| Family | Constructor | Declares | $g(\beta)$ | Source level for $c = 1 - \alpha$ |
|:--|:--|:--|:--|:--|
| KL | `DriftBudget.kl(rho)` | averaged $\mathrm{KL}(Q_{Y\mid X} \,\|\, P_{Y\mid X}) \le \rho$ (nats) | smallest $z$ with $\mathrm{KL}(z \,\|\, \beta) \le \rho$ | root of $\mathrm{KL}(c \,\|\, \beta) = \rho$ |
| $\chi^2$ | `DriftBudget.chi2(rho)` | averaged Pearson $\chi^2 \le \rho$, $f(t) = (t-1)^2$ | $\beta - \sqrt{\rho\,\beta(1-\beta)}$ | $\dfrac{2c + \rho + \sqrt{\rho^2 + 4\rho c(1-c)}}{2(1+\rho)}$ |
| TV | `DriftBudget.tv(eps)` | total-variation distance $\le \varepsilon$ | $\beta - \varepsilon$ | $c + \varepsilon$ (no finite set once $\varepsilon \ge \alpha$) |
| Odds tilt | `DriftBudget.odds_tilt(lam)` | at every $x$, $dQ_{Y\mid x}/dP_{Y \mid x}$ varies by at most a factor $\Lambda$ | $\dfrac{\beta}{\beta + \Lambda(1-\beta)}$ | $\dfrac{c\Lambda}{c\Lambda + 1 - c}$ |
| Lévy–Prokhorov | `DriftBudget.levy_prokhorov(local=, mass=)` | scores move by at most `local`, a fraction `mass` anywhere | $\beta - \rho$ | $c + \rho$, then add `local` to the threshold |

Each family matches a mechanism. Pick the one whose story fits the data; the matching family is the tightest:

| Mechanism | Family |
|:--|:--|
| An unobserved factor re-weights the population (omitted variable, population mix) | KL or $\chi^2$ |
| A fraction of target rows follow an arbitrary law (contamination) | TV |
| Which rows get labels depends on $y$ at fixed $x$ (follow-up, detection, survival) | odds tilt, or a selection weight box when the labelling propensity is known |
| Labels are offset or rescaled slightly (calibration drift, unit errors), plus some outliers | Lévy–Prokhorov |

```mermaid
flowchart TD
    A[Does p of x change?] -->|no| B[weights = None]
    A -->|yes| C{Weights known?}
    C -->|exactly| D[weights, weights_known=True]
    C -->|estimated| E[weights: guarantee loses up to half E abs w_hat - w]
    C -->|within bounds| F[weight_box, box_failure_prob]
    B --> G[Choose a budget family for the p of y given x drift]
    D --> G
    E --> G
    F --> G
    G --> H{Budget size?}
    H -->|declared| I[budget_curve and breakdown_budget]
    H -->|from source groups| J[worst_subgroup_budget: backtested]
    H -->|check on target| K[check_budget, BudgetMonitor]
```

## Usage

```python
import torch
from torchregress.calibration import DriftBudget, DriftRobustConformal

g = torch.Generator().manual_seed(0)
scores = torch.randn(1000, generator=g).abs()        # |y - y_pred| on calibration rows
budget = DriftBudget.kl(0.05)

cp = DriftRobustConformal(alpha=0.1, budget=budget).calibrate(scores)
lower, upper = cp.interval(torch.zeros(5))             # y_pred -/+ threshold
print(cp.statement())                                   # guarantee and assumptions in words
print(cp.breakdown_budget())                           # largest KL with a finite set at this n
print(cp.budget_curve([0.0, 0.01, 0.05, 0.1]))         # thresholds per budget
print(budget.effective_alpha(0.1))                     # level for any other conformal method
```

`effective_alpha` lets the level-type families drive any existing predictor: `CQR(alpha=budget.effective_alpha(0.1))` keeps $1 - \alpha$ under the budget (for Lévy–Prokhorov, also add `budget.threshold_shift` to its threshold).

### Covariate shift plus conditional drift

```python
cp = DriftRobustConformal(0.1, DriftBudget.kl(0.05))
cp.calibrate(scores, weights=w_cal, weights_known=True)   # w = dQ_X / dP_X
thr = cp.thresholds(test_weights=w_test)                  # one threshold per test point
bd = cp.breakdown_budget(test_weights=w_test)             # less drift is certifiable at high weight
```

Estimated weights cost up to $\tfrac12\,\mathbb E\lvert \hat w - w\rvert$ in coverage when fitted on independent data (Lei and Candès 2021, Thm 3), more when fitted on the calibration rows. `statement()` records this. Bounds on the weights remove the loss.

### Weight boxes: selection on $y$ and uncertain weights

When each weight is only known to lie in $[\ell_i, u_i]$, the worst case over the box sorts the scores once: with $A_k = \sum_{i \le k} \ell_{(i)}$ and $B_k = \sum_{i > k} u_{(i)}$, the threshold is the first sorted score with

$$(1 - \beta)\,A_k - \beta\,B_k \;\ge\; \beta\, u_{n+1},$$

which dominates the weighted threshold of every weight vector in the box and equals the largest of them (tested against brute force over the vertices). Two sources of boxes:

- **Selection that depends on $y$** (marginal sensitivity model, Tan 2006; Jin, Ren and Candès 2023): `selection_weight_box(propensity, gamma)` turns a nominal labelling propensity $e(x)$ and a sensitivity $\Gamma$ into the box for the unlabelled rows (or `target="population"`).
- **Estimated weights with confidence bounds** (Jonkers and Ziegel 2026): a box valid with probability $1 - \delta$ costs $\delta$; pass `box_failure_prob=delta` to absorb it in the level.

```python
from torchregress.calibration import selection_weight_box

box_cal = selection_weight_box(e_cal, gamma=2.0)
box_test = selection_weight_box(e_test, gamma=2.0)
cp = DriftRobustConformal(0.1).calibrate(scores, weight_box=box_cal)
thr = cp.thresholds(test_weight_box=box_test)
```

A box composes with any budget: the box covers the weights, the budget covers what is left of $p(y \mid x)$.

### Outputs

| Method | Returns |
|:--|:--|
| `thresholds(test_weights=, test_weight_box=)` | per-test-point thresholds, $+\infty$ where nothing can be certified |
| `interval(y_pred, scale=)` | $\hat y \mp t \cdot \text{scale}$ for absolute (scaled) residual scores |
| `cdf_band(points)` | lower and upper target CDFs of the score; with signed residuals, a drift-robust predictive distribution of $y$; inverting it at $1-\alpha$ gives `thresholds()` |
| `breakdown_budget()` | largest budget with a finite set at this $n$ and test weight |
| `breakdown_budget(score=t)` | largest budget at which the set still excludes $t$: how much drift would overturn that decision (the per-unit sensitivity value of Jin, Ren and Candès 2023, for every family) |
| `budget_curve(values)` | thresholds over a grid of budget sizes |
| `statement()` | requested coverage, budget, weights (`none`, `known`, `estimated`, `bounded`), assumptions in words, status (`valid if the assumptions hold` or `vacuous`) |
| `weight_diagnostics()` | effective sample size, largest weight share, TV from uniform; descriptive, not a bound |

### Calibration-conditional guarantee

`DriftRobustConformal(alpha, budget, calibration_conditional=delta)` (unweighted) uses the order statistic whose coverage holds with probability $1 - \delta$ over the calibration set (Vovk 2012), rather than on average. The largest certifiable source level becomes $\delta^{1/n}$ instead of $n/(n+1)$, so breakdown budgets shrink.

## Choosing and checking the budget

Each route says what it proves.

| Route | Function | What it proves |
|:--|:--|:--|
| Declared, with curves | `budget_curve`, `breakdown_budget` | nothing beyond the declaration; shows the cost of each size |
| Worst source subgroup | `worst_subgroup_budget(scores, groups, family, alpha)` | backtested: the smallest budget at which the pooled threshold reaches every labelled group's own threshold. Covers a target only if it drifts no more than the groups differ (Cauchois et al. 2024, §3) |
| Across labelled environments | `environment_threshold(scores, alpha, delta, ratios=..., target_ratios=...)` | $(\alpha, \delta)$: with probability $\ge 1-\delta$ over environments, the new target's coverage is $\ge 1-\alpha$, if $p_e(y\mid x)$ is exchangeable across environments (see below) |
| A few target labels | `check_budget(covered, alpha)` | exact one-sided binomial test of the target miss rate: a rejection falsifies the budget, a non-rejection certifies nothing |
| How many labels | `labels_needed(alpha, miss_rate, power=0.8)` | exact binomial power for detecting a given miss rate |
| Labels as they arrive | `BudgetMonitor(alpha).update(covered)` | anytime-valid betting test (Waudby-Smith and Ramdas 2024): read it after every label without inflating false alarms |

### Across labelled environments

When the source data come in environments (surveys, instruments, sites, periods) and the target is a new one, the drift a target needs can be calibrated from the drift the environments show among themselves. `environment_threshold` takes each environment's calibration scores, computes its own $1-\alpha$ conformal quantile, and returns the conformal $1-\delta$ quantile of those over environments (Duchi, Gupta, Jiang and Sur 2024). With probability at least $1-\delta$ over environments, the target's coverage is at least $1-\alpha$. This is a statement about the target environment as a whole, not an average over environments, which is what hierarchical conformal prediction gives (Lee, Barber and Willett 2023).

Without weights it needs whole environments, $p(x)$ included, to be exchangeable with the target. If the target's inputs sit where the environments rarely go, it under-covers. With density ratios $p_T(x)/p_k(x)$ to the target's unlabelled inputs (`ratios`, `target_ratios`; `ratios_from_class_probs` builds them from any $(K+1)$-class classifier), only the conditional laws $p_e(y\mid x)$ need be exchangeable. Every environment is rejection-sampled to one reference law close to the target's covariate law; the total variation between them is $\tau$, which the level absorbs. The accepted rows are then exactly exchangeable with a target batch, so the same guarantee holds.

The price is overlap. At least $1/\delta - 1$ environments must cover the target's inputs, each keeping at least $1/\alpha - 1$ accepted rows. Otherwise the threshold is infinite, and `str(result)` says why. That price cannot be avoided: when the target puts more than $\alpha$ of its mass where fewer than $1/\delta - 1$ environments have data, no procedure with finite thresholds can make the statement for every exchangeable law (torchregress-research, `shared/drift/TRACK_R_THEORY_2026-12-01.md`, Theorem 2). The environments kept and the cap $B$ are chosen from the target's unlabelled rows and the sample sizes only, never from the rows being accepted, which the proof needs. Weighting on a low-dimensional sketch of $x$ recovers overlap, but only if the target is typical in what the sketch leaves out. In synthetic runs where the target's inputs move into a noisier region, the unweighted threshold leaves 62–95% of targets below 0.90, while the weighted one stays within $\delta$ wherever it is finite (torchregress-research, `shared/drift/TRACK_R_2026-12-01.md`).

```python
from torchregress.calibration import environment_threshold

res = environment_threshold(
    [scores_e for scores_e in per_environment_scores], alpha=0.1, delta=0.1,
    ratios=[ratios_e for ratios_e in per_environment_ratios],  # [n_e, K]: p_T / p_k
    target_ratios=target_unlabelled_ratios,                    # [n_u, K]
)
print(res)  # the assumption and the threshold, or why none is finite
lo, hi = y_pred - res.threshold, y_pred + res.threshold
```

The tests are exact for the miss rate given the calibration set. With a marginal guarantee that rate fluctuates around $\alpha$ by about $\sqrt{\alpha(1-\alpha)/n}$; use `calibration_conditional=delta` for a clean test.

## Example

`examples/drift_robust_conformal.py` (see [the example page](../../examples/drift_robust_conformal.md)) runs three synthetic scenarios and a real split of sklearn Diabetes by sex. On the synthetic location drift of 0.6 sd ($n = 1000$, 50 seeds), split conformal covers 0.837; a KL budget at the true KL covers 0.984 and a Lévy–Prokhorov local radius of 0.6 covers 0.947 with narrower intervals. Under tail selection with odds 5, split conformal covers 0.665 and the odds-tilt budget 0.927.

## What this does not do

- It does not estimate the drift of $p(y \mid x)$ from unlabelled data; nothing can.
- It does not localise where intervals fail; a budget is global (or per-point through the weights).
- Hierarchical conformal across environments (Dunn, Wasserman and Ramdas 2023; Lee, Barber and Willett 2023) and mixtures of sources (MDCP; Yang and Jin 2026) are benchmarked against these routes in torchregress-research (`benchmarks/drift/`), not shipped here.

## References

| # | Reference |
|:-:|:----------|
| 1 | Ai, J. and Ren, Z. (2024). Not all distributional shifts are equal: fine-grained robust conformal inference. ICML 2024. |
| 2 | Aolaritei, L., Wang, Z. O., Zhu, J., Jordan, M. I. and Marzouk, Y. (2025). Conformal prediction under Lévy–Prokhorov distribution shifts: robustness to local and global perturbations. NeurIPS 2025. arXiv:2502.14105 |
| 3 | Cauchois, M., Gupta, S., Ali, A. and Duchi, J. C. (2024). Robust validation: confident predictions even when distributions shift. JASA 119(548). arXiv:2008.04267 |
| 4 | DeRobertis, L. and Hartigan, J. A. (1981). Bayesian inference using intervals of measures. Annals of Statistics 9(2). |
| 5 | Duchi, J. C., Gupta, S., Jiang, K. and Sur, P. (2024). Predictive inference in multi-environment scenarios. arXiv:2403.16336 |
| 6 | Jin, Y., Ren, Z. and Candès, E. J. (2023). Sensitivity analysis of individual treatment effects: a robust conformal inference approach. PNAS 120(6). arXiv:2111.12161 |
| 7 | Jonkers, J. and Ziegel, J. (2026). Generalized conformal predictive systems under distributional shifts. arXiv:2606.11044 |
| 8 | Lee, Y., Barber, R. F. and Willett, R. (2023). Distribution-free inference with hierarchical data. arXiv:2306.06342 |
| 9 | Lei, L. and Candès, E. J. (2021). Conformal inference of counterfactuals and individual treatment effects. JRSS-B 83(5). |
| 10 | Tan, Z. (2006). A distributional approach for causal inference using propensity scores. JASA 101(476). |
| 11 | Tibshirani, R. J., Barber, R. F., Candès, E. J. and Ramdas, A. (2019). Conformal prediction under covariate shift. NeurIPS 2019. |
| 12 | Vovk, V. (2012). Conditional validity of inductive conformal predictors. ACML 2012. |
| 13 | Waudby-Smith, I. and Ramdas, A. (2024). Estimating means of bounded random variables by betting. JRSS-B 86(1). |
