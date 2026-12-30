---
icon: lucide/scale
---

# Inference

Estimates of a parameter \(\theta\) with a confidence interval. An estimate is
returned as the distribution of its uncertainty, so
`interval(estimate, alpha=alpha)` is the \(1 - \alpha\) confidence interval.

## Few labels, many predictions

A labelled sample has outcomes \(y_i\) and predictions \(f_i\), \(i \le n\); an
unlabelled one has predictions \(\tilde f_j\) only, \(j \le N\). For the mean
\(\theta = \E[y]\) ([`ppi_mean`][torchregress.inference.ppi_mean];
[Angelopoulos et al. 2023](https://arxiv.org/abs/2301.09633)):

<a id="eq-ppi-mean"></a>

$$
\hat\theta_\lambda = \frac{\lambda}{N} \sum_{j=1}^N \tilde f_j + \frac1n \sum_{i=1}^n (y_i - \lambda f_i),
\qquad
\widehat{\Var}(\hat\theta_\lambda) = \lambda^2 \frac{s^2_{\tilde f}}{N} + \frac{s^2_{y - \lambda f}}{n} .
\tag{I1}
$$

The first term has little noise and the bias of the model; the second measures
that bias. The sum is unbiased for every \(\lambda\) and every model, as long as
the labelled rows are a random part of the population and did not train the
model. The default power has the smallest variance
([Angelopoulos, Duchi and Zrnic 2023](https://arxiv.org/abs/2311.01453)):

<a id="eq-ppi-power"></a>

$$
\hat\lambda = \frac{\widehat{\Cov}(y, f)}{s_f^2 + (n/N)\, s_{\tilde f}^2},
\qquad
\Var(\hat\theta_{\hat\lambda}) \approx \frac{\Var(y)}{n} \left( 1 - \frac{N}{N + n}\, \rho^2 \right),
\tag{I2}
$$

with \(\rho\) the correlation of \(y\) and \(f\):

![Left: estimates of a mean from predictions alone, labels alone and both. Right: the standard error of (I2) against the correlation, for three numbers of unlabelled rows](../assets/math/few_labels.png){ width="861" }

Predictions alone are precise and wrong. A useless model
(\(\rho = 0\)) costs nothing, and a prediction on the wrong scale is repaired.
The estimate is a Student-t whose degrees of freedom combine the two terms of (I1)
by the Welch-Satterthwaite rule.

**Quantiles.** The share \(F(u) = \Prob(y \le u)\) is a mean, so (I1) estimates it
with a standard error \(\hat\sigma(u)\). The interval of the \(q\)-quantile
([`ppi_quantile`][torchregress.inference.ppi_quantile]) holds the points where that
estimate is compatible with \(q\):

<a id="eq-ppi-quantile"></a>

$$
C = \Big\{ u : \big| \hat F(u) - q \big| \le t_{1 - \alpha/2}\, \hat\sigma(u) \Big\} .
\tag{I3}
$$

## Estimating equations

A parameter \(\theta \in \R^P\) defined by \(\E[\psi(\theta; z)] = 0\), such as the
coefficients of a regression with \(\psi = (y - x^\top \theta)\, x\)
([`EstimatingEquationPPI`][torchregress.inference.EstimatingEquationPPI]). With
\(\psi_i\) the score on the true labels \(\mathcal G\) (weights \(b_i\)), and \(m_i\) the
same score on predicted labels:

<a id="eq-ppi-score"></a>

$$
\hat U_\lambda(\theta) = \lambda\, \frac{\sum_{j \in \mathcal U} a_j m_j(\theta)}{\sum_{j \in \mathcal U} a_j}
+ \frac{\sum_{i \in \mathcal G} b_i \big[ \psi_i(\theta) - \lambda m_i(\theta) \big]}{\sum_{i \in \mathcal G} b_i},
\qquad \hat U_\lambda(\hat\theta) = 0 .
\tag{I4}
$$

A labelled row without a prediction has \(m_i = 0\), and the first term is then multiplied by the
share of \(\sum_i b_i\) that has one (`labeled_pred_mask`).

If \(\psi\) is the slope of a likelihood or of a loss, its derivative by \(\theta\) is symmetric.
The search for \(\hat\theta\) then goes up the likelihood, or down the loss: where that curves the
wrong way, a Newton step is turned back
([Dauphin et al. 2014](https://arxiv.org/abs/1406.2572)). So the start may be rough, and the sign of
\(\psi\) does not matter. For any other equation the steps have to make \(\hat U_\lambda\) shorter,
and the start should be near the solution.

The default power minimises over \([0, 1]\) the mean of
\(\Var_\lambda(\hat\theta_p) / \Var_0(\hat\theta_p)\) over the parameters \(p\), which does not
depend on their units. The search for it begins with the labels alone, at \(\lambda = 0\), and gives
the predictions more weight as long as that mean falls. A parameter that the labels alone fit
exactly, such as the rate of a group without an event, has \(\Var_0 = 0\) and does not count, nor
does one that they leave infinite, such as the log-odds of that group. If none is left, as with
labels that are all equal, \(\lambda = 1\).

The weights carry the design: \(b_i = a_i / \pi_i\) for a labelled sample drawn with
probability \(\pi_i\), and \(b_i = a_i\, p_T(x_i) / p_G(x_i)\) when the labels come from
another population \(G\) than the target \(T\). If \(\E[\psi(\theta; z) \given x] = 0\) for
every \(x\), as in a regression that holds everywhere, all populations have the same
\(\theta\). It is then better to keep \(b_i = 1\) and to weight the unlabelled rows,
\(a_j \propto p_G(x_j) / p_T(x_j)\): nothing blows up where labels are rare, and rows where there
are none get no weight. The estimate reports the difference of the two sums over \(m\) in
standard errors (`balance`): away from zero, the weights do not match the samples, and the
predictions bias the estimate.

Dependent rows share a *block* \(k = 1, \dots, K\). With \(\mathrm{IF}_k\) the linearised
contribution of block \(k\) to (I4),

<a id="eq-ppi-region"></a>

$$
\hat\Sigma = \frac{K}{K - 1} \sum_{k=1}^K \mathrm{IF}_k\, \mathrm{IF}_k^\top,
\qquad
T(\theta_0) = \hat U_\lambda(\theta_0)^\top \hat\Sigma(\theta_0)^{-1}\, \hat U_\lambda(\theta_0) .
\tag{I5}
$$

The confidence region is \(\{\theta_0 : T(\theta_0) \le c\}\), with \(c\) a quantile of
\(\chi^2_Q\) or of a bootstrap over the blocks
([Hansen 1982](https://doi.org/10.2307/1912775);
[Stock and Wright 2000](https://doi.org/10.1111/1468-0262.00151)). It needs no
consistent point estimate, so it stays valid when \(\theta\) is hardly identified.
Nuisance coordinates are profiled, and each takes one degree of freedom.

The covariance of \(\hat\theta\) itself is that of the jackknife. With
\(\hat\theta_{(k)}\) the estimate without block \(k\), one Gauss-Newton step away and with the
power that is best without it,

$$
\widehat{\Cov}(\hat\theta) = \sum_{k=1}^K (\hat\theta_{(k)} - \hat\theta)
(\hat\theta_{(k)} - \hat\theta)^\top ,
$$

which is HC3 for least squares and holds its level with few labelled rows, where the
plain sandwich is too small
([MacKinnon and White 1985](https://doi.org/10.1016/0304-4076(85)90158-7)). Where a single
block identifies a coordinate, as the only labelled row of a category does, there is no
\(\hat\theta_{(k)}\) without it, and the variance of that coordinate is infinite.

An independent measurement that depends on \(\theta\), with residual \(r(\theta)\), zero on average
at the truth, and Gaussian errors of covariance \(C = L L^\top\), adds the equations
\(L^{-1} r(\theta) = 0\) with unit covariance (`external`). It may have parameters of its own. There
are then more equations than parameters: \(\hat\theta\) minimises \(T\), as in least squares, and the
minimum measures the misfit. The region leaves the misfit out. With \(H\) the derivative of all the
equations \(\hat U\) by \(\theta\), it uses
\(T = \hat U^\top \hat\Sigma^{-1} H (H^\top \hat\Sigma^{-1} H)^{-1} H^\top \hat\Sigma^{-1} \hat U\) with
\(P\) degrees of freedom.

[`DistributionPPI`][torchregress.inference.DistributionPPI] is the case
\(\psi = h(y) - \theta\): bins of a histogram, values of a CDF or coefficients of a
spline of the distribution of \(y\), each with its own power. Where they sum to one, the largest
takes what the others leave.

## Effects

**Partially linear model.** For \(y = \theta t + g(z) + \varepsilon\) with unknown
\(g\), regress both \(y\) and \(t\) on \(z\), and the residuals on each
other ([`partially_linear_effect`][torchregress.inference.partially_linear_effect];
[Robinson 1988](https://doi.org/10.2307/1912705);
[Chernozhukov et al. 2018](https://doi.org/10.1111/ectj.12097)):

<a id="eq-partially-linear"></a>

$$
\begin{gathered}
u = y - \hat\E[y \given z], \qquad v = t - \hat\E[t \given z],
\\[0.5em]
\hat\theta = \frac{\sum_i v_i u_i}{\sum_i v_i^2}, \qquad
\widehat{\Var}(\hat\theta) =
\frac{\sum_i v_i^2 (u_i - \hat\theta v_i)^2 / (1 - h_i)}{\big( \sum_i v_i^2 \big)^2} .
\end{gathered}
\tag{I6}
$$

The errors of the two regressions enter only as a product, so each may converge
more slowly than \(n^{-1/2}\). With a `model` both are fitted out of fold, \(h_i = 0\), and the
estimate is normal.

By default \(g\) is a sum of natural cubic splines, one of each confounder, so that all three
regressions are one least-squares fit of \(y\) on \(t\) and the splines
([Donald and Newey 1994](https://doi.org/10.1006/jmva.1994.1032)), with \(h_i\) the leverage of row
\(i\). The variance is then a quadratic form \(y^\top A\, y\), unbiased if the noise has one scale, and
the estimate a Student-t with the degrees of freedom
\(\nu = (\operatorname{tr} A)^2 / \operatorname{tr}(A^2)\) of Bell and McCaffrey
([Imbens and Kolesár 2016](https://doi.org/10.1162/REST_a_00552)). Both hold with few rows for each
term, so the splines have as many as a quarter of the rows, up to 39 for each confounder.

Several inputs of interest \(t_i \in \R^T\), such as the indicators of groups or the components of a direction,
have residuals \(v_i \in \R^T\), and with \(A = \sum_i v_i v_i^\top\) the estimate
\(\hat\theta = A^{-1} \sum_i v_i u_i\) has the covariance

$$
A^{-1} \Big[ \frac{G}{G - 1} \sum_{g=1}^{G} s_g s_g^\top \Big] A^{-1}, \qquad
s_g = \sum_{i \in g} v_i \big( u_i - v_i^\top \hat\theta \big),
$$

where the noise of the rows of one of the \(G\) blocks may be correlated in any way
([Liang and Zeger 1986](https://doi.org/10.1093/biomet/73.1.13)). Without blocks every row is one, with
\(1/(1 - h_i)\) in place of \(G/(G - 1)\).

**Doubly robust scores.** For a treatment \(t\) with several values and confounders
\(z\), with out-of-fold regressions \(\hat\mu_k(z)\) of the outcome under treatment
\(k\) and propensities \(\hat e_k(z) = \widehat{\Prob}(t = k \given z)\)
([`doubly_robust_scores`][torchregress.inference.doubly_robust_scores];
[Robins, Rotnitzky and Zhao 1994](https://doi.org/10.1080/01621459.1994.10476818)):

<a id="eq-doubly-robust"></a>

$$
s_{ik} = \hat\mu_k(z_i) + \frac{\1\{t_i = k\}}{\hat e_k(z_i)} \big( y_i - \hat\mu_k(z_i) \big),
\qquad \E[s_{ik} \given z_i] = \E[Y(k) \given z_i] ,
\tag{I7}
$$

if \(\hat\mu_k\) or \(\hat e_k\) is right, and if \(z\) holds every common cause of
\(t\) and \(y\). The average effect of treatment 1 against 0 is the mean of
\(s_{i1} - s_{i0}\), with the standard error of a mean.

## Likelihood ratios

For a score \(s(\theta, x)\) equal to \(\log p(x \given \theta)\) up to a function of
\(x\), with \(s_{\max}(x) = \max_\theta s(\theta, x)\)
([`likelihood_ratio_statistic`][torchregress.inference.likelihood_ratio_statistic],
[`profile_interval`][torchregress.inference.profile_interval]):

<a id="eq-likelihood-ratio"></a>

$$
\lambda(\theta; x) = s_{\max}(x) - s(\theta, x),
\qquad
C_j(x) = \Big\{ t : \max_{\theta : \theta_j = t} s(\theta, x) \ge s_{\max}(x) - \tfrac12 \chi^2_{1, 1 - \alpha} \Big\} .
\tag{I8}
$$

\(2\lambda\) at the true value of \(P\) parameters follows a \(\chi^2_P\) in large
samples ([Wilks 1938](https://doi.org/10.1214/aoms/1177732360)). The other parameters
in \(C_j\) are profiled out.

## Neyman sets

Where (I8) has no \(\chi^2\) distribution, the critical value depends on \(\theta\)
([Neyman 1937](https://doi.org/10.1098/rsta.1937.0005)):

<a id="eq-neyman"></a>

$$
\begin{gathered}
R(x) = \{ \theta : \lambda(\theta; x) \le C(\theta) \},
\\[0.3em]
\Prob\big( \lambda(\theta; X) \le C(\theta) \given \theta \big) = 1 - \alpha
\;\Rightarrow\;
\Prob\big( \theta \in R(X) \given \theta \big) = 1 - \alpha \ \text{ for every } \theta .
\end{gathered}
\tag{I9}
$$

[`CriticalValueRegressor`][torchregress.inference.CriticalValueRegressor] learns
\(C(\theta)\) from simulated pairs \((\theta_i, x_i)\), as the \(1 - \alpha\) quantile of
\(\lambda(\theta_i; x_i)\) given \(\theta_i\) with the pinball loss
([Q1](quantiles.md#eq-pinball);
[Dalmasso et al. 2024](https://arxiv.org/abs/2107.03920)).

| Set | Holds the truth with probability \(1 - \alpha\) |
|:--|:--|
| credible region of \(p(\theta \given x)\) | on average over the prior, if the posterior is right |
| conformal region ([C2](conformal.md#eq-conformal-coverage)) | on average over the prior, whatever the posterior |
| Neyman set (I9) | at every value of \(\theta\) |

## Likelihood ratios from simulations

A classifier that separates pairs \((\theta, x) \sim p(\theta)\, p(x \given \theta)\) from
pairs \(p(\theta)\, p(x)\) has the logit
([`NeuralRatioLoss`][torchregress.losses.NeuralRatioLoss];
[Hermans et al. 2020](https://arxiv.org/abs/1903.04057))

<a id="eq-ratio"></a>

$$
s^\star(\theta, x) = \log r(\theta, x) = \log \frac{p(x \given \theta)}{p(x)}
= \log \frac{p(\theta \given x)}{p(\theta)} .
\tag{I10}
$$

It is a likelihood up to a function of \(x\), which (I8) and (I9) accept, and gives the
posterior ([`RatioPosterior`][torchregress.inference.RatioPosterior])

<a id="eq-ratio-posterior"></a>

$$
p(\theta \given x) = \frac{p(\theta)\, r(\theta, x)}{\hat Z(x)},
\qquad
\hat Z(x) = \frac1M \sum_{k=1}^M r(\theta_k, x), \quad \theta_k \sim p(\theta) .
\tag{I11}
$$

\(\hat Z(x)\) is 1 for an exact ratio, which makes it a check. The loss
`criterion="cnre"` ([Miller, Weniger and Forré 2022](https://arxiv.org/abs/2210.06170))
has the optimum (I10) for every number of negatives; `"multiclass"`
([Durkan, Murray and Papamakarios 2020](https://arxiv.org/abs/2002.03712)) has it up to
a function of \(x\), which is enough for (I8) but not for \(\hat Z\).

## References

- Angelopoulos, A. N. et al. (2023). Prediction-powered inference. *Science* 382,
  669-674. [arXiv:2301.09633](https://arxiv.org/abs/2301.09633)
- Angelopoulos, A. N., Duchi, J. C. and Zrnic, T. (2023). PPI++: efficient
  prediction-powered inference. [arXiv:2311.01453](https://arxiv.org/abs/2311.01453)
- Dauphin, Y. et al. (2014). Identifying and attacking the saddle point problem in
  high-dimensional non-convex optimization. *NeurIPS*.
  [arXiv:1406.2572](https://arxiv.org/abs/1406.2572)
- Hansen, L. P. (1982). Large sample properties of generalized method of moments
  estimators. *Econometrica* 50, 1029-1054.
  [doi:10.2307/1912775](https://doi.org/10.2307/1912775)
- Stock, J. H. and Wright, J. H. (2000). GMM with weak identification.
  *Econometrica* 68, 1055-1096.
  [doi:10.1111/1468-0262.00151](https://doi.org/10.1111/1468-0262.00151)
- MacKinnon, J. G. and White, H. (1985). Some heteroskedasticity-consistent covariance
  matrix estimators with improved finite sample properties. *Journal of Econometrics* 29,
  305-325. [doi:10.1016/0304-4076(85)90158-7](https://doi.org/10.1016/0304-4076(85)90158-7)
- Robinson, P. M. (1988). Root-N-consistent semiparametric regression.
  *Econometrica* 56, 931-954. [doi:10.2307/1912705](https://doi.org/10.2307/1912705)
- Donald, S. G. and Newey, W. K. (1994). Series estimation of semilinear models. *Journal of
  Multivariate Analysis* 50, 30-40.
  [doi:10.1006/jmva.1994.1032](https://doi.org/10.1006/jmva.1994.1032)
- Liang, K.-Y. and Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models.
  *Biometrika* 73, 13-22. [doi:10.1093/biomet/73.1.13](https://doi.org/10.1093/biomet/73.1.13)
- Imbens, G. W. and Kolesár, M. (2016). Robust standard errors in small samples: some
  practical advice. *The Review of Economics and Statistics* 98, 701-712.
  [doi:10.1162/REST_a_00552](https://doi.org/10.1162/REST_a_00552)
- Chernozhukov, V. et al. (2018). Double/debiased machine learning for treatment and
  structural parameters. *The Econometrics Journal* 21, C1-C68.
  [doi:10.1111/ectj.12097](https://doi.org/10.1111/ectj.12097)
- Robins, J. M., Rotnitzky, A. and Zhao, L. P. (1994). Estimation of regression
  coefficients when some regressors are not always observed. *JASA* 89, 846-866.
  [doi:10.1080/01621459.1994.10476818](https://doi.org/10.1080/01621459.1994.10476818)
- Wilks, S. S. (1938). The large-sample distribution of the likelihood ratio for
  testing composite hypotheses. *Annals of Mathematical Statistics* 9, 60-62.
  [doi:10.1214/aoms/1177732360](https://doi.org/10.1214/aoms/1177732360)
- Neyman, J. (1937). Outline of a theory of statistical estimation based on the
  classical theory of probability. *Philosophical Transactions A* 236, 333-380.
  [doi:10.1098/rsta.1937.0005](https://doi.org/10.1098/rsta.1937.0005)
- Dalmasso, N. et al. (2024). Likelihood-free frequentist inference: bridging classical
  statistics and machine learning for reliable simulator-based inference. *Electronic
  Journal of Statistics* 18, 5045-5090.
  [arXiv:2107.03920](https://arxiv.org/abs/2107.03920)
- Hermans, J., Begy, V. and Louppe, G. (2020). Likelihood-free MCMC with amortized
  approximate ratio estimators. *ICML*.
  [arXiv:1903.04057](https://arxiv.org/abs/1903.04057)
- Durkan, C., Murray, I. and Papamakarios, G. (2020). On contrastive learning for
  likelihood-free inference. *ICML*. [arXiv:2002.03712](https://arxiv.org/abs/2002.03712)
- Miller, B. K., Weniger, C. and Forré, P. (2022). Contrastive neural ratio
  estimation. *NeurIPS*. [arXiv:2210.06170](https://arxiv.org/abs/2210.06170)
