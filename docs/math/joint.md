---
icon: lucide/move-3d
---

# Joint prediction

A prediction \(p(y \given x)\) of all \(d\) targets together. Scores for it:
[energy](scores.md#eq-energy), [variogram](scores.md#eq-variogram) and
[log score](scores.md#eq-log-score).

## Marginals and conditionals

Split the targets into \(A\) and \(B\). For \(y \sim \N(\mu, \Sigma)\)
([`marginal`][torchregress.distributions.marginal],
[`condition`][torchregress.distributions.condition]):

<a id="eq-joint-conditional"></a>

$$
y_A \sim \N(\mu_A, \Sigma_{AA}),
\qquad
y_A \given y_B \sim \N\big( \mu_A + \Sigma_{AB} \Sigma_{BB}^{-1} (y_B - \mu_B),\;
\Sigma_{AA} - \Sigma_{AB} \Sigma_{BB}^{-1} \Sigma_{BA} \big) .
\tag{J1}
$$

![Joint densities of a Gaussian, a Student-t and a mixture, with the marginal of the second target and its density once the first target is known](../assets/math/conditional.png){ width="861" }

With \(\Sigma = L L^\top\), a QR decomposition of the rows of \(L\) gives the factors of both,
without the products that square the condition number. The other conditionals follow from (J1), with
\(q = (y_B - \mu_B)^\top \Sigma_{BB}^{-1} (y_B - \mu_B)\) and \(b\) the number of targets in \(B\):

| \(p(y)\) | \(p(y_A \given y_B)\) |
|:--|:--|
| Student-t with \(\nu\) degrees of freedom | Student-t with \(\nu + b\), the mean of (J1), and its scale matrix times \((\nu + q) / (\nu + b)\) |
| mixture \(\sum_k w_k\, p_k(y)\) | mixture of the \(p_k(y_A \given y_B)\), with weights \(\propto w_k\, p_k(y_B)\) |
| low rank, \(\Sigma = W W^\top + D\) | low rank, with \(W_A\) times a root of \((I + W_B^\top D_B^{-1} W_B)^{-1}\) and \(D_A\) |
| [copula](#eq-sklar) with scores \(z \sim q\) | the same marginals \(F_A\), with scores \(z_A \given z_B\) |
| any other density, one target \(j\) left | \(p(y) / \int p(y)\, \mathrm{d}y_j\), a histogram whose bins follow the density along \(y_j\) |

**Missing targets.** A row where only the targets \(O\) were observed is scored by the
marginal \(-\log p(y_O \given x)\), which is exact for Gaussians and their mixtures. It is
the right likelihood when the values are missing at random.

## Marginals and dependence

Any joint density splits into the marginals \(f_j\), with CDFs \(F_j\), and the density
\(q\) of the normal scores
([`SklarJoint`][torchregress.joint.SklarJoint]; Sklar 1959):

<a id="eq-sklar"></a>

$$
\log p(y \given x) = \sum_{j=1}^d \log f_j(y_j \given x) + \log q(z \given x) - \sum_{j=1}^d \log \varphi(z_j),
\qquad z_j = \Phi^{-1}\big( F_j(y_j \given x) \big) .
\tag{J2}
$$

A draw is \(y_j = F_j^{-1}(\Phi(z_j))\) with \(z \sim q\):

![Draws of the normal scores, their levels between 0 and 1, and the targets with a skewed marginal each](../assets/math/copula.png){ width="861" }

The dependence models are choices of \(q\):

| Model | \(q(z \given x)\) |
|:--|:--|
| [`IndependenceDependence`][torchregress.joint.IndependenceDependence] | \(\N(0, I)\) |
| [`GaussianCopula`][torchregress.joint.GaussianCopula] | \(\N(0, R)\), \(R = (1 - \lambda) S + \lambda I\) with \(S\) the correlation of the scores and \(\lambda\) its shrinkage ([Ledoit and Wolf 2004](https://doi.org/10.1016/S0047-259X(03)00096-4)) |
| [`ConditionalGaussianCopula`][torchregress.joint.ConditionalGaussianCopula] | \(\N(0, \Sigma(x))\) from a network |
| [`MixtureDependence`][torchregress.joint.MixtureDependence] | a Gaussian mixture from a network |
| [`FlowDependence`][torchregress.joint.FlowDependence] | a conditional spline flow |
| [`SchaakeShuffle`][torchregress.joint.SchaakeShuffle] | the ranks of the training scores ([Clark et al. 2004](https://doi.org/10.1175/1525-7541(2004)005%3C0243:TSSAMF%3E2.0.CO;2)); draws only |

## A Gaussian process for few rows

A network needs rows to learn from. With few of them,
[`JointRegressor`][torchregress.joint.JointRegressor] also asks for the smoothest functions that
agree with the data. With all columns in units of their standard deviations, the function \(f_j\) of
target \(j\) is a constant, a trend and a smooth part with one length \(\ell_k\) per feature. Its
values at any two inputs are Gaussian, with the covariance (Rasmussen and Williams 2006)

<a id="eq-gp-kernel"></a>

$$
k_j(x, x') = \sigma_j^2 \Big[ 1 + a\, \frac{x^\top x'}{p} + \Big( 1 + r + \frac{r^2}{3} \Big) e^{-r} \Big],
\qquad r^2 = 5 \sum_{k=1}^p \frac{(x_k - x'_k)^2}{\ell_k^2} .
\tag{J3}
$$

Given \(n\) rows with errors of variance \(\lambda_j \sigma_j^2 / w_i\), \(C_j\) the covariance of
their targets and \(k_j(x)\) that of \(f_j(x)\) with them, the center and the spread at \(x\) are

<a id="eq-gp-prediction"></a>

$$
\mu_j(x) = k_j(x)^\top C_j^{-1} y_j,
\qquad
s_j^2(x) = k_j(x, x) + \lambda_j \sigma_j^2 - k_j(x)^\top C_j^{-1} k_j(x) .
\tag{J4}
$$

The errors of the \(d\) targets are correlated and may be large: together they follow a Student-t,
fitted to the residuals of each row under the model of the other rows (Lange et al. 1989). With
\(\nu\) degrees of freedom and \(q_i\) the squared length of residual \(i\) in units of its
covariance, the row gets the weight \(w_i = (\nu + d) / (\nu + q_i)\), and (J4) is computed again.
A glitch then weighs little:

![Two predictions from the same 65 rows with three glitches: Gaussian errors bend towards them and widen everywhere, Student-t errors do not](../assets/math/process.png){ width="861" }

The lengths and \(a\) maximise the marginal likelihood, and \(\lambda_j\) and \(\sigma_j\) the log
score of each row under the model of the others, which (J4) gives without fitting again.

## Regions

\(d\) intervals with coverage \(1 - \alpha\) each hold all targets together with probability
at least \(1 - d\alpha\) only. A region comes from one score of the whole vector
([`JointConformal`][torchregress.joint.JointConformal]):

<a id="eq-joint-region"></a>

$$
R(x) = \{ y : s(x, y) \le \hat q \},
\qquad \Prob\big( y \in R(x) \big) \ge 1 - \alpha ,
\tag{J5}
$$

with \(\hat q\) the [conformal quantile](conformal.md#eq-conformal-quantile) of the scores
\(s(x_i, y_i)\) of the calibration rows.
[Dheur et al. 2025](https://arxiv.org/abs/2501.10533) compare such scores. Every one below gives
(J5); they differ in the size and the shape of the region:

| Score | \(s(x, y)\) | Region |
|:--|:--|:--|
| [`MahalanobisScore`][torchregress.joint.MahalanobisScore] | \(\sqrt{(y - \mu)^\top \Sigma^{-1} (y - \mu)}\) | ellipsoid ([Braun et al. 2025](https://arxiv.org/abs/2507.20941)) |
| [`HPDScore`][torchregress.joint.HPDScore] | \(\Prob_{y' \sim p(\cdot \given x)}\big( p(y' \given x) > p(y \given x) \big)\) | highest density, the same mass for every row ([Izbicki et al. 2022](https://arxiv.org/abs/2007.12778)) |
| [`DensityScore`][torchregress.joint.DensityScore] | \(-\log p(y \given x)\) | highest density, the same level for every row |
| [`LatentScore`][torchregress.joint.LatentScore] | \(\lVert T(y; x) \rVert\), with \(T\) the map to a standard normal | image of a ball |
| [`MaxResidualScore`][torchregress.joint.MaxResidualScore] | \(\max_j \lvert y_j - \mu_j \rvert / \sigma_j\) | box |

![Regions of one prediction with two branches: an ellipsoid of area 12, two regions of highest density of area 8, and a box of area 16](../assets/math/regions.png){ width="861" }

All three hold 90% of the rows. A score that follows the density gives the smallest region.

With missing targets, the Mahalanobis score of the observed ones is put on one scale by
their number, \(-\log\big(1 - F_{\chi^2_{\lvert O \rvert}}(s^2)\big)\).

**Draws.** A prediction that is only a set of draws \(y^{(1)}, \dots, y^{(K)}\) has no density.
The scores that need one read that of normal kernels around them, with the width that is best for
a normal distribution (Scott 1992):

<a id="eq-draw-density"></a>

$$
\hat p(y \given x) = \frac1K \sum_{k=1}^K \prod_{j=1}^d \frac{1}{h_j}\,
\varphi\Big( \frac{y_j - y^{(k)}_j}{h_j} \Big),
\qquad h_j = \operatorname{sd}_k\big( y^{(k)}_j \big) \Big( \frac{4}{(d + 2) K} \Big)^{1 / (d + 4)} .
\tag{J6}
$$

**Volumes.** A region without a closed form gets its volume from points \(y_i\) of a density
\(q\), as the mean of \(1 / q(y_i)\) over those inside and 0 for the others. The points of the
prediction itself miss most of the region of a model that is too confident, so \(q\) averages it
with copies that are 2, 4 and 8 times as wide
([`JointRegion.log_volume`][torchregress.joint.JointRegion]). The volume of counts is their number
in the region.

## Calibration of the whole vector

For a prediction with a map \(T\) to a standard normal, the norm
\(L = \lVert T(y; x) \rVert\) follows a \(\chi_d\) distribution if the prediction is right
([Dheur and Ben Taieb 2025](https://arxiv.org/abs/2505.16636)):

<a id="eq-latent-calibration"></a>

$$
u = F_{\chi_d}(L) \sim \operatorname{Uniform}(0, 1) .
\tag{J7}
$$

[`LatentRecalibrator`][torchregress.joint.LatentRecalibrator] moves each latent point
radially, \(l \mapsto \hat F_L^{-1}(F_{\chi_d}(l))\), so that (J7) holds on the
calibration rows. Levels for predictions without such a map are in
[Calibration and coverage](checks.md#several-targets).

## References

- Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.
  *Publications de l'Institut de Statistique de l'Université de Paris* 8, 229-231.
- Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*.
  MIT Press. [gaussianprocess.org/gpml](https://gaussianprocess.org/gpml/)
- Lange, K. L., Little, R. J. A. and Taylor, J. M. G. (1989). Robust statistical modeling using
  the t distribution. *JASA* 84, 881-896.
  [doi:10.1080/01621459.1989.10478852](https://doi.org/10.1080/01621459.1989.10478852)
- Clark, M. et al. (2004). The Schaake shuffle: a method for reconstructing space-time
  variability in forecasted precipitation and temperature fields. *Journal of
  Hydrometeorology* 5, 243-262.
  [doi:10.1175/1525-7541(2004)005<0243:TSSAMF>2.0.CO;2](https://doi.org/10.1175/1525-7541(2004)005%3C0243:TSSAMF%3E2.0.CO;2)
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional
  covariance matrices. *Journal of Multivariate Analysis* 88, 365-411.
  [doi:10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4)
- Izbicki, R., Shimizu, G. and Stern, R. B. (2022). CD-split and HPD-split: efficient
  conformal regions in high dimensions. *JMLR* 23(87), 1-32.
  [arXiv:2007.12778](https://arxiv.org/abs/2007.12778)
- Scott, D. W. (1992). *Multivariate Density Estimation*. Wiley.
  [doi:10.1002/9780470316849](https://doi.org/10.1002/9780470316849)
- Dheur, V. et al. (2025). A unified comparative study with generalized conformity scores
  for multi-output conformal regression. *ICML*.
  [arXiv:2501.10533](https://arxiv.org/abs/2501.10533)
- Dheur, V. and Ben Taieb, S. (2025). Multivariate latent recalibration for conditional
  normalizing flows. *NeurIPS*. [arXiv:2505.16636](https://arxiv.org/abs/2505.16636)
- Braun, S. et al. (2025). Multivariate standardized residuals for conformal prediction.
  [arXiv:2507.20941](https://arxiv.org/abs/2507.20941)
