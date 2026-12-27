---
icon: lucide/shapes
---

# Special targets

![A law with a limit: values below it reported at the limit, or missing from the data; and a law cut into four ordered classes](../assets/math/limits.png){ width="861" }

## Censored targets

A row is censored when only a bound on \(y\) is seen: right-censored
(\(y > c\), a survival time still running), left-censored (\(y < c\), below a
detection limit) or interval-censored (\(c_l < y < c_u\)). The likelihood uses
the probability of what was seen:

<a id="eq-censored"></a>

$$
\ell = \begin{cases}
-\log f(y \given x) & \text{observed} \\
-\log\big(1 - F(c \given x)\big) & \text{right-censored at } c \\
-\log F(c \given x) & \text{left-censored at } c \\
-\log\big(F(c_u \given x) - F(c_l \given x)\big) & \text{interval-censored.}
\end{cases}
\tag{T1}
$$

Dropping censored rows, or treating \(c\) as the value, biases the fit towards
short survival times or high detection limits.

For any family, [`censor`][torchregress.distributions.censor] builds the
censored distribution: values below `low` are reported at `low` and values
above `high` at `high`, which puts the masses \(F(c_l \given x)\) and
\(1 - F(c_u \given x)\) on the bounds. Its log-density is (T1); with a
Gaussian it is the Tobit likelihood
([Tobin 1958](https://doi.org/10.2307/1907382)). For upper limits
(non-detections), set `low` to the limit on those rows and to \(-\infty\) on
the others, and pass `y = low` on them:

```python
nll(censor(model(x), low=limit), y)
```

A model of \(\log y\) gives the accelerated failure time model for waiting times.

For counts a bound belongs to what lies beyond it: `high=10` with \(y = 10\) means "10 or more" and
has the mass \(\Prob(Y \ge 10 \given x)\). The [PIT](checks.md#eq-pit) of a row at a bound is drawn
uniformly from the levels beyond it, and is uniform over all rows if the model is right (the
D-calibration of [Haider et al. 2020](https://arxiv.org/abs/1811.11347)).

## Truncated targets

A sample is truncated when rows outside \([l, u]\) never enter the data, as in
a flux-limited catalogue. What is seen has the renormalised density
([`truncate`][torchregress.distributions.truncate])

<a id="eq-truncated"></a>

$$
f_{[l, u]}(y \given x) = \frac{f(y \given x)}{F(u \given x) - F(l \given x)},
\qquad l \le y \le u .
\tag{T2}
$$

A censored row is in the data with a bound; a truncated row is missing, and
the denominator accounts for it. The mass \(F(u) - F(l)\), the CDF and the quantiles
come from whichever tail keeps its precision, and the moments from quadrature, so the
bounds can lie far in a tail.

## Ordinal targets

For \(K\) ordered classes the network outputs \(K - 1\) logits \(z_k(x)\), one per
threshold, and is trained on the \(K - 1\) questions "is \(y\) above \(k\)?"
([`CumulativeLinkLoss`][torchregress.losses.CumulativeLinkLoss];
[Cao, Mirjalili and Raschka 2020](https://arxiv.org/abs/1901.07884)):

<a id="eq-cumulative-link"></a>

$$
\begin{gathered}
\Prob(y > k \given x) = \sigma\big( z_k(x) \big),
\\[0.3em]
\ell = -\frac{1}{K - 1} \sum_{k=0}^{K-2} \Big[ \1\{y > k\} \log \sigma(z_k)
+ \1\{y \le k\} \log\big( 1 - \sigma(z_k) \big) \Big],
\end{gathered}
\tag{T3}
$$

with \(\sigma\) the logistic function. The class probabilities are the differences
\(\Prob(y = k) = \Prob(y > k - 1) - \Prob(y > k)\). They are positive when the logits
decrease with \(k\), which the proportional-odds form
\(z_k(x) = \eta(x) - \theta_k\) with increasing \(\theta_k\) imposes
([McCullagh 1980](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x);
[`CORALHead`][torchregress.models.CORALHead] shares the slope).

## Imbalanced targets

When some ranges of \(y\) are rare, the fit is pulled towards the common ones.

![Many small targets and few large ones, what a plain and a balanced fit answer to a measurement, and their mean error for each target](../assets/math/rare.png){ width="861" }

**Weights** that rise where the density \(\hat p\) of the training targets is low
([`DensityWeights`][torchregress.losses.DensityWeights]), with \(s = 1\) the inverse density and
\(s = \tfrac12\) the milder root of [Yang et al. 2021](https://arxiv.org/abs/2102.09554):

<a id="eq-density-weights"></a>

$$
w(y) = c\, \hat p(y)^{-s},
\qquad \frac1n \sum_i w(y_i) = 1 .
\tag{T4}
$$

[Steininger et al. 2021](https://doi.org/10.1007/s10994-021-06023-5) take
\(\max(1 - \alpha \hat p, \epsilon)\) instead, with \(\hat p\) scaled to \([0, 1]\). A weighted NLL
fits \(p_w(y \given x) \propto w(y)\, p(y \given x)\) instead of \(p(y \given x)\), so predictive
distributions trained this way need [recalibration](calibration.md).

**Balanced MSE** ([`BalancedMSELoss`][torchregress.losses.BalancedMSELoss];
[Ren et al. 2022](https://arxiv.org/abs/2203.16427)) divides the density of the training targets
out of the Gaussian likelihood, estimated from the targets of the batch \(\mathcal B\):

<a id="eq-balanced-mse"></a>

$$
\ell_i = -2\sigma^2 \log \frac{\exp\big( -\lVert \yhat_i - y_i \rVert^2 / 2\sigma^2 \big)}
{\sum_{j \in \mathcal B} \exp\big( -\lVert \yhat_i - y_j \rVert^2 / 2\sigma^2 \big)} .
\tag{T5}
$$

The noise scale \(\sigma\) is that of the largest likelihood of the batch. There

$$
\sum_{i} \lVert \yhat_i - y_i \rVert^2 = \sum_{i, j} p_{ij}\, \lVert \yhat_i - y_j \rVert^2,
\qquad p_{ij} \propto \exp\big( -\lVert \yhat_i - y_j \rVert^2 / 2\sigma^2 \big),
\quad \sum_j p_{ij} = 1 ,
$$

which has one root. It is infinite for predictions that say nothing, so \(\sigma\) stays below three
standard deviations of the targets.

The prediction is the mean of \(y\) given \(x\) if all target values on the real line were equally
common. For targets in a range \([a, b]\) it is the mean of \(\mathcal N(\yhat, \sigma^2)\)
[cut at its ends](#eq-truncated).

**The worst group** ([`GroupDROLoss`][torchregress.losses.GroupDROLoss];
[Sagawa et al. 2020](https://arxiv.org/abs/1911.08731)) minimises the largest of the mean
losses \(L_g\) of the groups, with weights that follow them:

<a id="eq-group-dro"></a>

$$
\min_\theta \max_g L_g(\theta),
\qquad
\mathcal L = \sum_g q_g L_g, \quad q_g \leftarrow \frac{q_g\, e^{\eta L_g}}{\sum_h q_h\, e^{\eta L_h}} .
\tag{T6}
$$

## References

- Tobin, J. (1958). Estimation of relationships for limited dependent
  variables. *Econometrica* 26, 24-36. [doi:10.2307/1907382](https://doi.org/10.2307/1907382)
- Haider, H., Hoehn, B., Davis, S. and Greiner, R. (2020). Effective ways to build and evaluate
  individual survival distributions. *JMLR* 21(85), 1-63.
  [arXiv:1811.11347](https://arxiv.org/abs/1811.11347)
- McCullagh, P. (1980). Regression models for ordinal data. *JRSS B* 42,
  109-142. [doi:10.1111/j.2517-6161.1980.tb01109.x](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x)
- Cao, W., Mirjalili, V. and Raschka, S. (2020). Rank consistent ordinal regression for
  neural networks with application to age estimation. *Pattern Recognition Letters* 140,
  325-331. [arXiv:1901.07884](https://arxiv.org/abs/1901.07884)
- Yang, Y. et al. (2021). Delving into deep imbalanced regression. *ICML*.
  [arXiv:2102.09554](https://arxiv.org/abs/2102.09554)
- Steininger, M. et al. (2021). Density-based weighting for imbalanced regression. *Machine
  Learning* 110, 2187-2211.
  [doi:10.1007/s10994-021-06023-5](https://doi.org/10.1007/s10994-021-06023-5)
- Ren, J. et al. (2022). Balanced MSE for imbalanced visual regression. *CVPR*.
  [arXiv:2203.16427](https://arxiv.org/abs/2203.16427)
- Sagawa, S. et al. (2020). Distributionally robust neural networks for group shifts.
  *ICLR*. [arXiv:1911.08731](https://arxiv.org/abs/1911.08731)
