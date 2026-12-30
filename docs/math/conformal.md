---
icon: lucide/brackets
---

<a id="conformal-prediction"></a>

# Conformal prediction

Conformal prediction turns any model into intervals (or sets) with a coverage
guarantee that needs no assumption on the model or the noise, only that the
rows are exchangeable ([Vovk et al. 2005](https://doi.org/10.1007/b106715);
[Angelopoulos and Bates 2023](https://arxiv.org/abs/2107.07511)).

## Split conformal

Fit the model on training rows. On \(n\) calibration rows, compute a
nonconformity score \(s_i = s(x_i, y_i)\), for example the absolute residual
\(|y_i - \yhat(x_i)|\). Take the order statistic

<a id="eq-conformal-quantile"></a>

$$
\hat q = s_{(k)}, \qquad k = \big\lceil (n + 1)(1 - \alpha) \big\rceil ,
\tag{C1}
$$

the \(k\)-th smallest score, with \(\hat q = +\infty\) when \(k > n\)
([`finite_sample_quantile`][torchregress.conformal.finite_sample_quantile]).
The prediction set for a new \(x\) is \(\{y : s(x, y) \le \hat q\}\); for the
absolute residual, \([\yhat(x) - \hat q,\; \yhat(x) + \hat q]\)
([`SplitConformal`][torchregress.conformal.SplitConformal]).

**Guarantee.** If the calibration rows and the test row are exchangeable and
the scores have no ties,

<a id="eq-conformal-coverage"></a>

$$
1 - \alpha \;\le\; \Prob\big( y_{n+1} \in C(x_{n+1}) \big) \;<\; 1 - \alpha + \frac{1}{n + 1}
\tag{C2}
$$

([Lei et al. 2018](https://arxiv.org/abs/1604.04173)). The probability is over
the calibration and test draws together: it is **marginal** coverage, an
average over \(x\), not a promise for each \(x\). For one fixed calibration
set, the coverage over future test points follows a
\(\operatorname{Beta}(k, n + 1 - k)\) distribution, so small calibration sets
give noisy coverage.

![Sorted scores with the threshold, the intervals of new rows, and the coverage of one calibration set of 60, 250 and 1000 rows](../assets/math/split.png){ width="861" }

Ties leave the lower bound intact, but with many equal targets, such as claims of
zero, coverage can be far above \(1 - \alpha\). Bounds are rounded outward by a
few units in the last place, so that targets that tie with \(\hat q\) stay inside.

## Adaptive widths

**Normalised scores.** Dividing the residual by a difficulty estimate
\(\hat\sigma(x)\), \(s = |y - \yhat(x)| / \hat\sigma(x)\), gives intervals
\(\yhat(x) \pm \hat q\, \hat\sigma(x)\) that widen where the model is unsure.
(C2) still holds.

**Conformalized quantile regression** ([`CQR`][torchregress.conformal.CQR];
[Romano et al. 2019](https://arxiv.org/abs/1905.03222)) starts from predicted
quantiles \(\hat q_{\text{lo}}(x), \hat q_{\text{hi}}(x)\):

<a id="eq-cqr"></a>

$$
s = \max\big( \hat q_{\text{lo}}(x) - y,\; y - \hat q_{\text{hi}}(x) \big),
\qquad
C(x) = \big[ \hat q_{\text{lo}}(x) - \hat q,\; \hat q_{\text{hi}}(x) + \hat q \big] .
\tag{C3}
$$

\(\hat q\) is negative when the quantile band was too wide, so CQR both widens
and narrows.

**Distributional** ([`DistributionalConformal`][torchregress.conformal.DistributionalConformal];
[Chernozhukov, Wüthrich and Zhu 2021](https://arxiv.org/abs/1909.07889)) calibrates the level of
the central interval of a predictive CDF:

<a id="eq-distributional-conformal"></a>

$$
s = \big| \Phi^{-1}\big( F(y \given x) \big) \big|,
\qquad
C(x) = \big[ F^{-1}\big( \Phi(-\hat q) \given x \big),\; F^{-1}\big( \Phi(\hat q) \given x \big) \big] .
\tag{C4}
$$

Where \(F\) jumps at \(y\), as for counts and limits, the score is the smallest \(q\) whose interval
holds \(y\): \(s = \max\big\{ \Phi^{-1}\big(F(y^- \given x)\big),\; -\Phi^{-1}\big(F(y \given x)\big),\; 0 \big\}\).

**Density level sets** ([`CTI`][torchregress.conformal.CTI];
[Luo and Zhou 2025](https://arxiv.org/abs/2407.14495)) are the smallest sets on average when the
density is right, and split into several intervals when it has several modes (for a count,
\(f\) is the probability of each value):

<a id="eq-cti"></a>

$$
s = -\log f(y \given x),
\qquad
C(x) = \big\{ y : f(y \given x) \ge e^{-\hat q} \big\} .
\tag{C5}
$$

## Several targets

The intervals of a row cover its whole vector with probability \(1 - \alpha\), each in the units of
its own target ([Rousseau and Messoudi 2026](https://arxiv.org/abs/2609.17091)). Let \(c_j\) be the
conformal quantile (C1) of the scores of target \(j\) alone. A row is out by the factor
\(t_i = \max_j s_{ij} / c_j\), and with \(\hat t\) the conformal quantile of these factors, the
threshold of target \(j\) is \(\hat q_j = \hat t\, c_j\). A target that the model predicts badly
then widens its own interval only. For (C2), the new row must count in \(c_j\) as well. That moves
\(c_j\) at most from one order statistic of the calibration scores to the next, so \(t_i\) takes the
smaller of the two and \(\hat q_j\) the larger.

Scores of [`CQR`][torchregress.conformal.CQR] can be negative. There
\(t_i = \max_j (s_{ij} - c_j) / d_j\) and \(\hat q_j = c_j + \hat t\, d_j\), with \(d_j\) the
conformal quantile of the distance from \(y_j\) to the middle of its interval. With
`per_target=True`, \(\hat q_j = c_j\), and each interval covers its own target.

## Group-wise coverage

**Mondrian conformal** applies (C1) separately within each group \(g\)
(`groups=`), so coverage holds within every group:
\(\Prob(y \in C(x) \given g) \ge 1 - \alpha\)
([Vovk 2012](https://proceedings.mlr.press/v25/vovk12.html)). Each group needs
enough calibration rows: \(n_g \ge 1/\alpha - 1\) for a finite threshold.

**Local weights** ([Hore and Barber 2025](https://arxiv.org/abs/2310.07850); `x=` in `fit`)
let the calibration rows near \(x\) count more. A centre \(\tilde x\) is drawn from a kernel
\(H(x, \cdot)\) around the test point, and row \(i\) gets the weight \(H(x_i, \tilde x)\) in
(C6). Drawing the centre, instead of using \(x\) itself, keeps the marginal guarantee exact.
The kernel is \(\mathcal N(x, h^2 D^2)\) with \(D\) the standard deviations of the \(p\) features. Its
width \(h\) (`bandwidth=`) is that of Scott's rule, \(n^{-1/(p+4)}\), or, where that is wider, the
one that would leave \(10 / \alpha\) effective rows of the \(n\) near a new one if the features were
independent normal variables:

$$
n \left( \frac{h^2 (2 + h^2)}{(1 + h^2)^2} \right)^{p/2} e^{-p / (2 + h^2)} = \frac{10}{\alpha} .
$$

## Covariate shift

If test inputs come from \(p_{\text{test}}(x)\) while calibration inputs come
from \(p_{\text{cal}}(x)\), and \(p(y \given x)\) is unchanged, weight each
calibration score by \(w(x) = p_{\text{test}}(x)/p_{\text{cal}}(x)\)
([Tibshirani et al. 2019](https://arxiv.org/abs/1904.06019)). The threshold is
the \((1-\alpha)\) quantile of the weighted distribution

<a id="eq-weighted-conformal"></a>

$$
\sum_{i=1}^n p_i(x)\, \delta_{s_i} + p_{n+1}(x)\, \delta_{+\infty},
\qquad
p_i(x) = \frac{w(x_i)}{\sum_{j=1}^n w(x_j) + w(x)},
\tag{C6}
$$

with \(p_{n+1}(x)\) the test point's own weight (`weights=` in `fit`, `test_weights=` in the
call). The weights must be known or estimated well ([`DensityRatio`][torchregress.test_time.DensityRatio],
[K5](calibration.md#eq-density-ratio)); estimating them adds error that (C6) does not
account for.

## Jackknife+ and CV+

Split conformal spends rows on calibration. CV+ ([`CVPlus`][torchregress.conformal.CVPlus];
[Barber et al. 2021](https://arxiv.org/abs/1905.02928)) uses \(K\) folds: for
each row, the out-of-fold model \(\hat\mu_{-k(i)}\) and residual
\(R_i = |y_i - \hat\mu_{-k(i)}(x_i)|\), and

<a id="eq-cvplus"></a>

$$
C(x) = \Big[ \hat q^{-}_{\alpha}\big\{ \hat\mu_{-k(i)}(x) - R_i \big\},\;
\hat q^{+}_{1-\alpha}\big\{ \hat\mu_{-k(i)}(x) + R_i \big\} \Big],
\tag{C7}
$$

where \(\hat q^{-}_\alpha\) is the \(\lfloor \alpha(n+1) \rfloor\)-th smallest and
\(\hat q^{+}_{1-\alpha}\) the \(\lceil (1-\alpha)(n+1) \rceil\)-th smallest value.
Jackknife+ is \(K = n\) and guarantees \(1 - 2\alpha\), not \(1 - \alpha\). With
\(K\) folds of equal size (Barber et al. 2021, Theorem 4),

<a id="eq-cvplus-bound"></a>

$$
P\{Y_{n+1} \in C(X_{n+1})\} \ge 1 - 2\alpha
- \min\Big\{ \frac{2(1 - 1/K)}{n/K + 1},\ \frac{1 - K/n}{K + 1} \Big\}
\ge 1 - 2\alpha - \sqrt{2/n}.
\tag{C8}
$$

In practice coverage is usually close to \(1 - \alpha\).

The same holds for any score whose sets \(\{y : s(x, y) \le t\}\) are nested
intervals \([\ell_t(x), u_t(x)]\) ([Gupta et al. 2022](https://arxiv.org/abs/1910.10562)):
take the order statistics of \(\ell^{-k(i)}_{R_i}(x)\) and \(u^{-k(i)}_{R_i}(x)\), where
\(R_i\) is the score of row \(i\) under the fit without its fold. The CQR score and the normalized residual
\(|y - \mu|/\sigma\) are of this kind. `fit(..., folds=K)` uses this to cross-fit the
post-hoc steps upstream of a conformal predictor (a recalibrator, say) instead of the
model: each step is refit without each fold, and a test row is predicted by the
\(K\) chains of refitted steps.

Several targets at once: [Joint prediction](joint.md#regions).

## Streams

In a stream the new rows drift away from the calibration rows, and (C2) says nothing about them.
Where the target of each row is seen after its prediction, the threshold can follow
([Gibbs and Candès 2021](https://arxiv.org/abs/2106.00170);
[Angelopoulos, Candès and Tibshirani 2023](https://arxiv.org/abs/2307.16895); `update` of the
predictors). With \(s_t\) the score of row \(t\) and \(e_t = 1\) if it is outside its set,
\(s_t > \hat q_t\), and 0 if not,

<a id="eq-conformal-stream"></a>

$$
\hat q_{t+1} = \hat q_t + \eta\, w\, (e_t - \alpha),
\qquad
\Big| \frac{1}{T} \sum_{t=1}^{T} e_t - \alpha \Big| \;\le\; \frac{1 + B / \eta}{T} .
\tag{C9}
$$

\(\eta\) is the `rate`, and \(w\) the distance between the quantiles of the calibration scores at
\((1 - \alpha)/2\) and \(1 - \alpha/2\), which gives the step the units of the score. No score is
further than \(B w\) from the first threshold, that of `fit`.

**Why.** The steps add up to \(\hat q_{T+1} - \hat q_1 = \eta\, w \sum_t (e_t - \alpha)\). Above all
scores no row is outside, and the threshold falls; below all of them every row is, and it rises. So
it never leaves \(\hat q_1\) by more than \((B + \eta)\, w\), and dividing by \(\eta\, w\, T\) gives
the bound. It holds for every sequence, also one made to defeat it. It is an average over time, not a
probability for one row, and a large \(\eta\) buys it with widths that vary more.

With `groups=`, each group follows its own rows. With `weights=` or `x=`, the thresholds of all new
rows move by the same amount. For several targets \(e_t = 1\) if any target is outside, and each
\(\hat q_j\) moves in steps of its own \(w_j\); with `per_target=True` each follows its own target.

## References

- Vovk, V., Gammerman, A. and Shafer, G. (2005). *Algorithmic Learning in a
  Random World*. Springer. [doi:10.1007/b106715](https://doi.org/10.1007/b106715)
- Vovk, V. (2012). Conditional validity of inductive conformal predictors. *ACML*.
  [PMLR 25](https://proceedings.mlr.press/v25/vovk12.html)
- Lei, J. et al. (2018). Distribution-free predictive inference for regression.
  *JASA* 113, 1094-1111. [arXiv:1604.04173](https://arxiv.org/abs/1604.04173)
- Romano, Y., Patterson, E. and Candès, E. (2019). Conformalized quantile
  regression. *NeurIPS*. [arXiv:1905.03222](https://arxiv.org/abs/1905.03222)
- Chernozhukov, V., Wüthrich, K. and Zhu, Y. (2021). Distributional conformal prediction.
  *PNAS* 118, e2107794118. [arXiv:1909.07889](https://arxiv.org/abs/1909.07889)
- Luo, R. and Zhou, Z. (2025). Conformal thresholded intervals for efficient regression.
  *AAAI*. [arXiv:2407.14495](https://arxiv.org/abs/2407.14495)
- Hore, R. and Barber, R. F. (2025). Conformal prediction with local weights: randomization
  enables robust guarantees. *JRSS B* 87, 549-578.
  [arXiv:2310.07850](https://arxiv.org/abs/2310.07850)
- Tibshirani, R. J. et al. (2019). Conformal prediction under covariate shift.
  *NeurIPS*. [arXiv:1904.06019](https://arxiv.org/abs/1904.06019)
- Barber, R. F. et al. (2021). Predictive inference with the jackknife+.
  *Annals of Statistics* 49, 486-507. [arXiv:1905.02928](https://arxiv.org/abs/1905.02928)
- Gupta, C., Kuchibhotla, A. K. and Ramdas, A. (2022). Nested conformal prediction
  and quantile out-of-bag ensemble methods. *Pattern Recognition* 127, 108496.
  [arXiv:1910.10562](https://arxiv.org/abs/1910.10562)
- Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under distribution shift.
  *NeurIPS*. [arXiv:2106.00170](https://arxiv.org/abs/2106.00170)
- Angelopoulos, A. N., Candès, E. J. and Tibshirani, R. J. (2023). Conformal PID control for time
  series prediction. *NeurIPS*. [arXiv:2307.16895](https://arxiv.org/abs/2307.16895)
- Rousseau, S. and Messoudi, S. (2026). Scaling-score conformal prediction for multi-target
  regression. [arXiv:2609.17091](https://arxiv.org/abs/2609.17091)
- Angelopoulos, A. N. and Bates, S. (2023). Conformal prediction: a gentle
  introduction. *Foundations and Trends in ML* 16, 494-591.
  [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
