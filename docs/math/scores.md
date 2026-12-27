---
icon: lucide/target
---

# Scoring rules

A scoring rule \(S(F, y)\) assigns a penalty to the forecast \(F\) when \(y\)
happens. It is **proper** if, when \(y \sim G\),

<a id="eq-proper"></a>

$$
\E_{y \sim G}\, S(G, y) \le \E_{y \sim G}\, S(F, y) \quad \text{for every } F,
\tag{S1}
$$

and **strictly proper** if equality holds only for \(F = G\). A proper score
cannot be improved by forecasting something other than what you believe, so it
rewards calibration and sharpness together
([Gneiting and Raftery 2007](https://doi.org/10.1198/016214506000001437); for an introduction,
[Gneiting and Katzfuss 2014](https://doi.org/10.1146/annurev-statistics-062713-085831)).
Every score below is negatively oriented and averaged over rows.

## Log score

<a id="eq-log-score"></a>

$$
S_{\log}(F, y) = -\log f(y).
\tag{S2}
$$

Strictly proper, local (it looks only at the density at \(y\)) and the basis
of maximum likelihood ([Likelihood losses](likelihood.md)). It is infinite when
\(f(y) = 0\), so it punishes overconfident tails hard.

For a histogram the squared error of the density
([`cde_loss`][torchregress.metrics.cde_loss];
[Izbicki and Lee 2017](https://arxiv.org/abs/1704.08095)) is gentler. It is strictly proper too: if
\(y\) has the density \(g\), its expectation is \(\int (f - g)^2\) minus a constant.

<a id="eq-cde"></a>

$$
S_{2}(F, y) = \int f(t)^2\, dt - 2 f(y) .
\tag{S3}
$$

## CRPS

The continuous ranked probability score compares the predictive CDF with the
step function at the outcome:

<a id="eq-crps"></a>

$$
\CRPS(F, y) = \int_{-\infty}^{\infty} \big( F(z) - \1\{y \le z\} \big)^2 \, dz
= \E_F |X - y| - \tfrac12 \E_F |X - X'|,
\tag{S4}
$$

with \(X, X'\) independent draws from \(F\). It is strictly proper for
distributions with a finite mean, has the units of \(y\), and reduces to the
absolute error when \(F\) is a point mass. Integrating the pinball loss
(Q1) over all levels gives the same number:

<a id="eq-crps-quantile"></a>

$$
\CRPS(F, y) = 2 \int_0^1 \rho_\tau\big(y - F^{-1}(\tau)\big)\, d\tau .
\tag{S5}
$$

![Left: a predicted CDF, the step of the outcome and the area of the squared gap. Right: log score and CRPS of a standard normal forecast against the outcome](../assets/math/scores.png){ width="861" }

Left, (S4) as an area. Right, far from the forecast the log score of a Gaussian grows with the
square of the distance, the CRPS with the distance.

### Closed forms

With \(z = (y - \mu)/\sigma\):

<a id="eq-crps-gaussian"></a>

$$
\CRPS\big(\N(\mu, \sigma^2), y\big) = \sigma \left[ z\big(2\Phi(z) - 1\big) + 2\varphi(z) - \frac{1}{\sqrt{\pi}} \right].
\tag{S6}
$$

<a id="eq-crps-laplace"></a>

$$
\CRPS\big(\operatorname{Laplace}(\mu, b), y\big) = b \left[ |z| + e^{-|z|} - \tfrac34 \right],
\qquad z = (y - \mu)/b .
\tag{S7}
$$

For a Student-t with \(\nu > \tfrac12\) degrees of freedom, location \(\mu\) and scale
\(\sigma\), with \(F_\nu, f_\nu\) its standard CDF and density and \(B\) the
beta function:

<a id="eq-crps-t"></a>

$$
\CRPS = \sigma \left[ z\big(2F_\nu(z) - 1\big) + 2 f_\nu(z) \frac{\nu + z^2}{\nu - 1}
- \frac{2\sqrt{\nu}\, B\!\left(\tfrac12, \nu - \tfrac12\right)}{(\nu - 1)\, B\!\left(\tfrac12, \tfrac{\nu}{2}\right)^2} \right].
\tag{S8}
$$

At \(\nu = 1\), a Cauchy, the last two terms have the limit \(\big(\log 4 - \log(1 + z^2)\big)/\pi\).
The score is finite there although the mean is not. For \(\nu \le \tfrac12\) it is infinite.

For a Poisson, a Gamma and a Beta distribution with mean \(m\)
([Jordan, Krüger and Lerch 2019](https://doi.org/10.18637/jss.v090.i12)), with
\(R(x) = \Gamma(x + \tfrac12)/\Gamma(x)\) and \(I_0, I_1\) the modified Bessel functions:

<a id="eq-crps-pearson"></a>

$$
\CRPS = (y - m)\big(2F(y) - 1\big) + 2A(y) - G,
\tag{S9}
$$

| \(F\) | \(m\) | \(A(y)\) | \(G = \tfrac12 \E\lvert X - X' \rvert\) |
|---|---|---|---|
| \(\operatorname{Poisson}(\lambda)\), mass \(p\) | \(\lambda\) | \(\lambda\, p(\lfloor y \rfloor)\) | \(\lambda e^{-2\lambda}\big(I_0(2\lambda) + I_1(2\lambda)\big)\) |
| \(\operatorname{Gamma}(k, \beta)\), density \(f\) | \(k/\beta\) | \(y f(y)/\beta\) | \(R(k)\,/\,(\sqrt\pi\, \beta)\) |
| \(\operatorname{Beta}(a, b)\), density \(f\) | \(a/(a + b)\) | \(y(1 - y) f(y)/(a + b)\) | \(R(a) R(b)\,/\,\big(\sqrt\pi\, (a + b) R(a + b)\big)\) |

For ordered classes \(0, \dots, K - 1\) with cumulative probabilities \(F_k\), it is the ranked
probability score \(\sum_{k=0}^{K-2} \big( F_k - \1\{y \le k\} \big)^2\)
([Murphy 1971](https://doi.org/10.1175/1520-0450(1971)010%3C0155:ANOTRP%3E2.0.CO;2)).

Censored and truncated Gaussians have (S15) and (S16) below, and mixtures of Gaussians a sum over
the pairs of components ([Grimit et al. 2006](https://doi.org/10.1256/qj.05.235)). Draws
([Hersbach 2000](https://doi.org/10.1175/1520-0434(2000)015%3C0559:DOTCRP%3E2.0.CO;2)), quantiles
and histograms have an exact sum. In other units, \(a + bY\) has the score of \(Y\) at
\((y - a) / b\), times \(|b|\).

### By quadrature

[`crps`][torchregress.metrics.crps] uses these forms where it can, and integrates the CDF of every
other distribution: \(F^2\) below \(y\) and \((1 - F)^2\) above. The range between two far quantiles
is cut at \(y\) and at a few values in the bulk. As \(F\) never decreases, the error on a panel is at
most its length times the change of the integrand on it. The panels with the largest such bounds are
split until none is above 1% of the score, and three Gauss-Legendre nodes inside each finish it. In
our tests the relative error is about \(10^{-5}\), in single precision too, and about \(10^{-3}\) for
mixtures of counts in different units. For counts the integral is a sum over whole numbers, and for
censored values it stops at the bounds.

The gradient by the target is \(2 F(y) - 1\). That by a parameter \(\theta\) is the integral of
\(\partial_\theta F^2\) and \(\partial_\theta (1 - F)^2\) over the same panels, which are split further
where the density at the nodes does not account for the probability of the panel: at an infinite
density, or a narrow component of a mixture. A point mass whose place depends on \(\theta\), such as
a draw or a count in other units, moves the end of its panel. In our tests the relative error is
about \(10^{-4}\), and at most 1%. Second derivatives by \(\theta\) are right where the density is
continuous: they miss a limit that depends on \(\theta\).

Beyond each of the two quantiles lies \(4 \cdot 10^{-11}\) of the mass, or \(10^{-6}\) where a search
has to find them. It is left out, which changes nothing for a distribution with a mean. The
exponential of a Student-t has none: its score is infinite, and the number given is that of the rest
of its mass.

### From samples

From \(S\) draws \(x_1, \dots, x_S\) of \(F\), the fair (unbiased) estimator
([Ferro 2014](https://doi.org/10.1002/qj.2270)) is

<a id="eq-crps-fair"></a>

$$
\widehat{\CRPS} = \frac{1}{S} \sum_{s=1}^S |x_s - y| - \frac{1}{2 S (S - 1)} \sum_{s \ne t} |x_s - x_t| ,
\tag{S10}
$$

computed in \(O(S \log S)\) after sorting. Draws that a
[label shift](calibration.md#eq-label-shift) or a truncation gives the weights \(w_s\), with
\(\sum_s w_s = 1\), have these in place of \(1/S\), and each pair counts
\(w_s w_t / (1 - \sum_r w_r^2)\). Their variance has the same denominator. In a mixture of several
sets of draws, two draws of different sets count \(w_s w_t\), and two of one set with the total
weight \(\pi\) count \(w_s w_t\, \pi^2 / (\pi^2 - \sum_r w_r^2)\), the sum over that set.

## Energy score

The multivariate generalisation of (S4) for \(y \in \R^d\), with
\(\beta \in (0, 2)\):

<a id="eq-energy"></a>

$$
\operatorname{ES}_\beta(F, y) = \E_F \lVert X - y \rVert^\beta - \tfrac12 \E_F \lVert X - X' \rVert^\beta .
\tag{S11}
$$

Strictly proper for \(\beta \in (0, 2)\); \(\beta = 1\) and \(d = 1\) give the
CRPS. It is weak at detecting errors in the dependence between targets.

## Variogram score

Compares pairwise differences of the targets, which makes it sensitive to the
dependence structure ([Scheuerer and Hamill 2015](https://doi.org/10.1175/mwr-d-14-00269.1)):

<a id="eq-variogram"></a>

$$
\operatorname{VS}_p(F, y) = \sum_{j, k = 1}^d w_{jk} \Big( |y_j - y_k|^p - \E_F |X_j - X_k|^p \Big)^2 .
\tag{S12}
$$

Proper, not strictly proper (it cannot see a shift of all targets by the same
amount). \(p = 0.5\) is the common choice.

## Dawid-Sebastiani score

Uses only the predictive mean and covariance
([Dawid and Sebastiani 1999](https://doi.org/10.1214/aos/1018031101)):

<a id="eq-dss"></a>

$$
\operatorname{DS}(F, y) = \log\det\Sigma + (y - \mu)^\top \Sigma^{-1} (y - \mu) .
\tag{S13}
$$

Proper for any \(F\) with finite second moments; for a Gaussian it equals
twice the log score minus \(d \log 2\pi\).

## Interval score

For a central \((1 - \alpha)\) interval \([l, u]\)
([Gneiting and Raftery 2007](https://doi.org/10.1198/016214506000001437), section 6.2):

<a id="interval-score"></a>
<a id="eq-interval-score"></a>

$$
\operatorname{IS}_\alpha(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)\,\1\{y < l\} + \frac{2}{\alpha}(y - u)\,\1\{y > u\} .
\tag{S14}
$$

The width term rewards sharp intervals, the other two penalise misses in
proportion to their distance. It is proper for the pair of quantiles
\((q_{\alpha/2}, q_{1 - \alpha/2})\) and equals \(2/\alpha\) times the sum of the
two pinball losses (Q1) at those levels.

## Censored and truncated Gaussians

For \(F = \N(\mu, \sigma^2)\) restricted to \([l, u]\), write
\(a = (l - \mu)/\sigma\), \(b = (u - \mu)/\sigma\), \(z = (y - \mu)/\sigma\) and
\(z_c = \min(\max(z, a), b)\). With

$$
K(t) = t\,\Phi(t)^2 + 2\Phi(t)\varphi(t) - \frac{\Phi(\sqrt2\, t)}{\sqrt\pi}
= \int_{-\infty}^{t} \Phi(s)^2\, ds ,
$$

the CRPS of the censored Gaussian ([`censor`][torchregress.distributions.censor],
masses \(\Phi(a)\) at \(l\) and \(1 - \Phi(b)\) at \(u\)) is

<a id="eq-crps-censored"></a>

$$
\CRPS = \sigma \big[ K(z_c) - K(a) + K(-z_c) - K(-b) + |z - z_c| \big],
\tag{S15}
$$

and that of the truncated Gaussian
([`truncate`][torchregress.distributions.truncate]), with
\(Z = \Phi(b) - \Phi(a)\) and \(J(l', u', c) = \int_{l'}^{u'} (\Phi(s) - c)^2\, ds\), is

<a id="eq-crps-truncated"></a>

$$
\CRPS = \sigma \left[ \frac{J\big(a, z_c, \Phi(a)\big) + J\big(-b, -z_c, \Phi(-b)\big)}{Z^2} + |z - z_c| \right].
\tag{S16}
$$

\(J\) is computed by quadrature: its closed form through \(K\) loses every digit when
\([l, u]\) lies in a tail. Both scores match those of
[Jordan, Krüger and Lerch (2019)](https://doi.org/10.18637/jss.v090.i12).

## With Gaussian noise

For \(X + e\) with noise \(e \sim \N(0, \sigma^2)\)
([`convolve`][torchregress.distributions.convolve]), the noise has an exact average. With
\(A(d, s) = \E|d + sZ| = d\,\operatorname{erf}\big(d / (s\sqrt2)\big) + s\sqrt{2/\pi}\,
e^{-d^2/(2s^2)}\) for a standard normal \(Z\),

<a id="eq-crps-noise"></a>

$$
\CRPS = \E\, A(X - y,\, \sigma) - \tfrac12\, \E\, A\big(X - X',\, \sqrt2\,\sigma\big) .
\tag{S17}
$$

Both expectations are sums over the nodes of [(E2)](noise.md#eq-quadrature), a few dozen for each
row. If \(X\) is the image of another variable under a map, they are nodes of that variable: of
the normal one for a log-normal. Where two nodes lie between the same two marks, the second gets
back what the sum misses at the corner of \(|x - x'|\). A mixture of such sums, or of these and
Gaussians, takes its pairs across the components, each with its own \(\sigma\). In our tests the
relative error is below \(10^{-3}\), and below \(10^{-4}\) for most families. Rows for which it
may be larger go to the integral of the CDF: much probability beyond the last node, a map with a
pole, as \(1 / x\), or counts with \(\sigma < 0.5\). The map of a calibrated prediction keeps 32 knots here: with a hundred, from
40,000 targets, a row may then be 0.5% off, and the mean of many rows 0.03%.

## References

- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
  prediction, and estimation. *JASA* 102, 359-378.
  [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)
- Murphy, A. H. (1971). A note on the ranked probability score. *Journal of Applied
  Meteorology* 10, 155-156.
  [doi:10.1175/1520-0450(1971)010<0155:ANOTRP>2.0.CO;2](https://doi.org/10.1175/1520-0450(1971)010%3C0155:ANOTRP%3E2.0.CO;2)
- Grimit, E. P., Gneiting, T., Berrocal, V. J. and Johnson, N. A. (2006). The continuous ranked
  probability score for circular variables and its application to mesoscale forecast ensemble
  verification. *QJRMS* 132, 2925-2942.
  [doi:10.1256/qj.05.235](https://doi.org/10.1256/qj.05.235)
- Hersbach, H. (2000). Decomposition of the continuous ranked probability score
  for ensemble prediction systems. *Weather and Forecasting* 15, 559-570.
  [doi:10.1175/1520-0434(2000)015<0559:DOTCRP>2.0.CO;2](https://doi.org/10.1175/1520-0434(2000)015%3C0559:DOTCRP%3E2.0.CO;2)
- Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. *QJRMS* 140,
  1917-1923. [doi:10.1002/qj.2270](https://doi.org/10.1002/qj.2270)
- Scheuerer, M. and Hamill, T. M. (2015). Variogram-based proper scoring rules
  for probabilistic forecasts of multivariate quantities. *Monthly Weather
  Review* 143, 1321-1334.
  [doi:10.1175/mwr-d-14-00269.1](https://doi.org/10.1175/mwr-d-14-00269.1)
- Dawid, A. P. and Sebastiani, P. (1999). Coherent dispersion criteria for
  optimal experimental design. *Annals of Statistics* 27, 65-81.
  [doi:10.1214/aos/1018031101](https://doi.org/10.1214/aos/1018031101)
- Gneiting, T. and Katzfuss, M. (2014). Probabilistic forecasting. *Annual
  Review of Statistics and Its Application* 1, 125-151.
  [doi:10.1146/annurev-statistics-062713-085831](https://doi.org/10.1146/annurev-statistics-062713-085831)
- Izbicki, R. and Lee, A. B. (2017). Converting high-dimensional regression to high-dimensional
  conditional density estimation. *Electronic Journal of Statistics* 11, 2800-2831.
  [arXiv:1704.08095](https://arxiv.org/abs/1704.08095)
- Jordan, A., Krüger, F. and Lerch, S. (2019). Evaluating probabilistic
  forecasts with scoringRules. *Journal of Statistical Software* 90(12), 1-37.
  [doi:10.18637/jss.v090.i12](https://doi.org/10.18637/jss.v090.i12)
