---
icon: lucide/ruler
---

# Measurement errors

Known noise in the targets, in the inputs, or shared by many of them.

![Errors of the targets widen their law, errors of the inputs flatten a line, and SIMEX extrapolates the slope back to no noise](../assets/math/noise.png){ width="861" }

## Errors in the targets

If each label is \(y = y^\ast + e\) with known noise \(e \sim g\), independent
of \(y^\ast\), the density of \(y\) is a convolution
([`convolve`][torchregress.distributions.convolve]):

<a id="eq-convolution"></a>

$$
f_y(y \given x) = \int f(y - e \given x)\, g(e)\, de .
\tag{E1}
$$

Fitting (E1) to the noisy labels fits \(f\) to the noise-free target. For
Gaussians it is exact, \(\N(\mu, \Sigma) * \N(m, S) = \N(\mu + m, \Sigma + S)\).
The sum of two mixtures is the mixture of the sums of their components, so it is exact
for Gaussian mixtures as well: this is extreme deconvolution
([Bovy, Hogg and Roweis 2011](https://doi.org/10.1214/10-AOAS439)). The part of a mixture
between limits, and its image under a map, are mixtures too, and are taken in the same way.
For \(S\) draws \(y_s\) in place of \(f\), it is the average of \(g(y - y_s)\), whatever the noise.
Two Cauchy or two Poisson distributions add up to one, and a skew-normal with Gaussian noise is
another skew-normal.
For any other two distributions of one target, a sum over nodes \(e_i\) with weights
\(w_i\) gives

<a id="eq-quadrature"></a>

$$
f_y(y \given x) \approx \sum_i w_i\, f(y - e_i \given x)\, g(e_i) .
\tag{E2}
$$

The nodes are those of Gauss-Legendre rules of four points between marks: points
that follow the width and the tails of \(g\), the same for \(f\), and the places
where a density jumps or bends: the edges of the bins of a histogram, and the knots of a
[calibration map](calibration.md), of which 128 are kept if there are more. Next to a bound
where a density is infinite, as that of a Gamma with a shape below 1, they are even in the
power of the distance that the CDF follows there, and they move with the bound, or the gradient
by its place would be far too large. So they resolve the narrower of the two densities, whether
the noise is a millionth or a million times the width of \(f\), and the values far from both.
In our tests the relative error of the density is between \(10^{-7}\) and \(10^{-5}\) for most
families and for calibrated predictions, up to \(10^{-3}\) for a log-normal with
\(\sigma = 3\) or a Gamma with shape 0.1, and more for a map with a knot at every one of
thousands of ranks. The CDF sums the tail of \(g\) at the same nodes, and beyond the reach of
the noise takes the tail of \(f\) as a whole, so that both of its tails keep their digits.
Several dependent targets without a closed form take the average of \(f(y - e)\) over
`n_samples` draws of the noise. Of three or more terms, those with a closed form for their sum
are added first, and each of the others takes one more sum (E2).

<a id="counts"></a>

If \(f\) is the distribution of a count, (E1) is a sum over the whole numbers. Of \(m\) whole
numbers in a row, four nodes take the place, by Gauss's rule for sums: the roots of the
Chebyshev polynomial of a discrete variable
([Nikiforov, Suslov and Uvarov 1991](https://doi.org/10.1007/978-3-642-74748-9)). The rule is
exact for polynomials up to degree 7, and for any function if \(m \le 4\).

If the instrument measures a function \(t\) of the target, as a flux for its
logarithm, \(f\) is the distribution of \(t(y^\ast)\):
`convolve(propagate(t, pred), noise)`. With the density \(p\) of \(y^\ast\), the sum then runs over
values of the target, \(\sum_i w_i\, p(y^\ast_i)\, g(y - t(y^\ast_i))\): the density of
\(t(y^\ast)\) may grow without bounds where \(t\) levels off, as a sigmoid does.

## Errors in the inputs

The model sees \(w = x + u\) with \(u \sim \N(0, \Sigma_u)\). A regression on \(w\) flattens the
relation: for a line and one input, the slope shrinks by the reliability
([Carroll et al. 2006](https://doi.org/10.1201/9781420010138))

<a id="eq-attenuation"></a>

$$
\rho = \frac{\Var(x)}{\Var(x) + \sigma_u^2} .
\tag{E3}
$$

**Regression calibration** replaces the input by its mean given what was measured
([`RegressionCalibration`][torchregress.algorithms.RegressionCalibration]). With
\(x \sim \N(\mu, \Sigma_x)\):

<a id="eq-regression-calibration"></a>

$$
x \given w \sim \N\big( \mu + K(w - \mu),\; (I - K)\, \Sigma_x \big),
\qquad K = \Sigma_x (\Sigma_x + \Sigma_u)^{-1} .
\tag{E4}
$$

It gives the slope of a line without bias, and is accurate for functions that are close to
linear over the width of (E4).

**SIMEX** works for any estimator \(\hat\theta\) that can be run again
([`simex`][torchregress.algorithms.simex];
[Cook and Stefanski 1994](https://doi.org/10.1080/01621459.1994.10476871)). It adds noise,
records how the estimate degrades, and extrapolates back to none:

<a id="eq-simex"></a>

$$
\begin{gathered}
\hat\theta(\lambda) = \E_\epsilon\, \hat\theta\big( w + \sqrt\lambda\, \epsilon \big),
\quad \epsilon \sim \N(0, \Sigma_u),
\\[0.3em]
\hat\theta(\lambda) \approx a + b\, \rho(\lambda),
\quad \rho(\lambda) = \frac{1 - q}{1 + \lambda q},
\qquad \hat\theta_{\text{simex}} = a + b,
\end{gathered}
\tag{E5}
$$

the value at \(\lambda = -1\), where the noise is gone. \(\rho(\lambda)\) is the reliability
with the added noise and \(q\) the share of noise in the variance of \(w\); the slope of a line
follows this curve exactly.

**Orthogonal distance** fits the true inputs along with the curve
([`OrthogonalDistanceRegressionLoss`][torchregress.losses.OrthogonalDistanceRegressionLoss]):

<a id="eq-orthogonal-distance"></a>

$$
\ell = \min_{\xi}\; (w - \xi)^\top \Sigma_u^{-1} (w - \xi)
+ \sum_k \frac{\big( y_k - f_k(\xi) \big)^2}{\sigma_k^2} .
\tag{E6}
$$

It is meant for a line or a curve with few parameters: a flexible \(f\) can pass near every
point.

**Propagation of errors** gives the spread of a prediction, not a corrected relation
([`propagate`][torchregress.distributions.propagate]):

<a id="eq-propagation"></a>

$$
x \sim (\mu, \Sigma)
\;\Rightarrow\;
f(x) \approx \N\big( f(\mu),\; J \Sigma J^\top \big),
\qquad J = \frac{\partial f}{\partial x}\Big|_{x = \mu} .
\tag{E7}
$$

## Errors shared by many rows

A calibration offset, a background or a smooth trend adds \(U a\) to the residuals of a whole
exposure, with a known basis \(U\) and coefficients \(a \sim \N(0, P^{-1})\). With the precisions
\(\Lambda\) of the rows, \(a\) integrates out, and leaves a covariance of low rank
([an example](../guide/noise.md#an-unknown-smooth-term)):

<a id="eq-nuisance"></a>

$$
r = y - \yhat \sim \N\big( 0,\; \Lambda^{-1} + U P^{-1} U^\top \big),
\qquad
\hat a = A^{-1} U^\top \Lambda r, \quad A = P + U^\top \Lambda U .
\tag{E8}
$$

\(\Cov(a \given r) = A^{-1}\), and the Woodbury identity makes the cost linear in the number of
rows. As \(P \to 0\) the prior becomes flat, and the likelihood the restricted one (REML), up to a
constant.

## From measurements back to labels

A forward model \(m(\theta)\) with errors \(\Sigma\) on the measurements \(w\) and a prior
\(\theta \sim \N(\theta_0, S)\) is inverted by reweighted Gauss-Newton steps
([`batched_iteratively_reweighted_fit`][torchregress.algorithms.batched_iteratively_reweighted_fit]):

<a id="eq-inversion"></a>

$$
\begin{gathered}
\hat\theta = \argmin_\theta\; \big( w - m(\theta) \big)^\top \Sigma^{-1} \big( w - m(\theta) \big)
+ (\theta - \theta_0)^\top S^{-1} (\theta - \theta_0),
\\[0.3em]
\Cov(\hat\theta) \approx \big( J^\top \Sigma^{-1} J + S^{-1} \big)^{-1} .
\end{gathered}
\tag{E9}
$$

## References

- Bovy, J., Hogg, D. W. and Roweis, S. T. (2011). Extreme deconvolution:
  inferring complete distribution functions from noisy, heterogeneous and
  incomplete observations. *Annals of Applied Statistics* 5, 1657-1677.
  [doi:10.1214/10-AOAS439](https://doi.org/10.1214/10-AOAS439)
- Nikiforov, A. F., Suslov, S. K. and Uvarov, V. B. (1991). *Classical Orthogonal Polynomials of a
  Discrete Variable*. Springer. [doi:10.1007/978-3-642-74748-9](https://doi.org/10.1007/978-3-642-74748-9)
- Carroll, R. J. et al. (2006). *Measurement Error in Nonlinear Models*, 2nd ed.
  Chapman and Hall. [doi:10.1201/9781420010138](https://doi.org/10.1201/9781420010138)
- Cook, J. R. and Stefanski, L. A. (1994). Simulation-extrapolation estimation in parametric
  measurement error models. *JASA* 89, 1314-1328.
  [doi:10.1080/01621459.1994.10476871](https://doi.org/10.1080/01621459.1994.10476871)
