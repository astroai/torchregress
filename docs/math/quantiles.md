---
icon: lucide/chart-no-axes-column
---

# Quantiles and expectiles

## Pinball loss

For a level \(\tau \in (0, 1)\) and residual \(r = y - q\)
([`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss];
[Koenker and Bassett 1978](https://doi.org/10.2307/1913643)):

<a id="eq-pinball"></a>

$$
\rho_\tau(r) = r \big( \tau - \1\{r < 0\} \big)
= \begin{cases} \tau\, r & r \ge 0 \\ (\tau - 1)\, r & r < 0 . \end{cases}
\tag{Q1}
$$

**What it estimates.** The expected pinball loss is minimised by the
\(\tau\)-quantile:

<a id="eq-quantile-consistency"></a>

$$
\argmin_{q} \; \E\, \rho_\tau(Y - q) = F_Y^{-1}(\tau),
\tag{Q2}
$$

since the derivative in \(q\) is \(F_Y(q) - \tau\). So a network trained with
(Q1) at level \(\tau\) estimates the conditional quantile \(q_\tau(x)\), with no
assumption on the shape of the noise. \(\tau = \tfrac12\) gives half the
absolute error and the median.

![The pinball loss and the expectile loss at the levels 0.1, 0.5 and 0.9, and the quantiles and expectiles of a skewed law](../assets/math/quantiles.png){ width="861" }

**Several levels.** [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss]
averages (Q1) over \(Q\) increasing levels, one output per level. Separate outputs can
cross (\(q_{0.9} < q_{0.1}\) on some rows); `crossing_penalty` \(= \lambda\) adds
\(\lambda \sum_k (q_k - q_{k+1})_+\), and
[`QuantileDistribution`][torchregress.distributions.QuantileDistribution] sorts them. A set
of quantiles at levels \(\tau_1 < \dots < \tau_Q\) defines a piecewise-linear
predictive CDF, and averaging (Q1) over a uniform grid of levels approximates half the
CRPS ([S5](scores.md#eq-crps-quantile)).

**Intervals.** The pair \((q_{\alpha/2}, q_{1-\alpha/2})\) is a
\((1-\alpha)\) interval if the quantiles are right. Conformalized quantile
regression ([Conformal prediction](conformal.md#eq-cqr)) corrects it when
they are not.

## Expectile loss

The squared-error analogue
([`MultiExpectileLoss`][torchregress.losses.MultiExpectileLoss];
[Newey and Powell 1987](https://doi.org/10.2307/1911031)); \(\tau = \tfrac12\) is half
the squared error:

<a id="eq-expectile"></a>

$$
\ell_\tau(r) = \big| \tau - \1\{r < 0\} \big|\, r^2 .
\tag{Q3}
$$

Its minimiser, the \(\tau\)-expectile \(e_\tau\), solves

<a id="eq-expectile-fo"></a>

$$
\tau\, \E\big[(Y - e_\tau)_+\big] = (1 - \tau)\, \E\big[(e_\tau - Y)_+\big] .
\tag{Q4}
$$

\(e_{1/2}\) is the mean. Expectiles depend on the whole tail beyond them, not
only on the probability mass, so they react to how far extreme values go; the
loss is smooth, which makes it easier to optimise than (Q1).

## References

- Koenker, R. and Bassett, G. (1978). Regression quantiles. *Econometrica* 46,
  33-50. [doi:10.2307/1913643](https://doi.org/10.2307/1913643)
- Newey, W. K. and Powell, J. L. (1987). Asymmetric least squares estimation and
  testing. *Econometrica* 55, 819-847.
  [doi:10.2307/1911031](https://doi.org/10.2307/1911031)
