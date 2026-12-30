---
icon: lucide/gauge
---

# Recalibration and shift

Repairs of a finished prediction \(F(\cdot \given x)\) from held-out rows. Each keeps the model
and returns a new distribution. None gives calibration at every single \(x\).

## Variance scaling

A prediction with mean \(\mu_i\) and variance \(v_i\) gets the variance \(T v_i\)
([`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler]), the counterpart
for regression of temperature scaling for classes ([Guo et al. 2017](https://arxiv.org/abs/1706.04599)):

<a id="eq-temperature"></a>

$$
T = \frac1n \sum_{i=1}^n \frac{(y_i - \mu_i)^2}{v_i},
\qquad \text{which maximises} \quad \sum_i \log \N(y_i;\, \mu_i,\, T v_i) .
\tag{K1}
$$

This is the maximum-likelihood \(T\) for a normal distribution. Any other one is stretched about its
mean, \(Y' = \mu_i + \sqrt T\, (Y - \mu_i)\), and \(T\) maximises the likelihood of that. Draws have no
density, quantiles and histograms one with steps, and a bound of the support would decide a
likelihood alone. There \(T\) minimises the [CRPS](scores.md#eq-crps)
([Gneiting et al. 2005](https://doi.org/10.1175/MWR2904.1)).

With `power` and `floor` the variance becomes \(T v_0 (v / v_0)^{1 + c} + f\), with \(v_0\) the
median variance, fitted in the same way.

In a likelihood one wrong label could decide \(T\) alone. Rows that each weigh more than all lighter
rows together are therefore left out with a warning, at most one in a hundred. Row \(i\) weighs
\((y_i - \mu_i)^2 / v_i\) for a normal distribution, and \(\lvert r\, \partial_r \log p_i(\mu_i + r) \rvert\) at
\(r = y_i - \mu_i\) for any other. If the errors have a finite variance, the share of the heaviest row
goes to zero as rows are added.

## PIT recalibration

If the [PIT](checks.md#eq-pit) \(u = F(y \given x)\) has the CDF \(G\) instead of a uniform one,
\(G \circ F\) is calibrated ([`PITCalibrator`][torchregress.calibration.PITCalibrator];
[Kuleshov, Fenner and Ermon 2018](https://arxiv.org/abs/1807.00263)):

<a id="eq-pit-map"></a>

$$
F'(y \given x) = G\big( F(y \given x) \big),
\qquad
G\big( u_{(k)} \big) = \frac{k}{n + 1},
\qquad
f'(y \given x) = G'\big( F(y \given x) \big)\, f(y \given x),
\tag{K2}
$$

with \(u_{(1)} < \dots < u_{(n)}\) the sorted PIT values of the held-out rows and a smooth
increasing curve between them. If those rows and the test row are exchangeable, the new PIT
is below \(k / (n + 1)\) with probability exactly \(k / (n + 1)\) at each knot \(k\), on average
over \(x\).

![Levels of held-out rows that pile up near one, the curve G through them, and the density of a prediction before and after](../assets/math/levels.png){ width="861" }

Where \(F\) jumps at \(y_i\) (counts, limits, exact zeros), a row says only that its level lies
between \(F(y_i^- \given x_i)\) and \(F(y_i \given x_i)\). \(G\) is then the maximum-likelihood CDF of
levels that are known up to such ranges ([Turnbull 1976](https://doi.org/10.1111/j.2517-6161.1976.tb01597.x)),
and a value \(m\) with a jump gets the probability
\(G\big(F(m \given x)\big) - G\big(F(m^- \given x)\big)\). Of \(S\) draws, the \(k\)-th smallest has the level
\(k / (S + 1)\), and moves to the level \(G^{-1}\big(k / (S + 1)\big)\). Beyond the outer draws the
tails are exponential, with the mean excess of the outer \(\sqrt S\) draws as their scale. If these
are all equal, as zeros often are, all that is known of a target beyond them is that its level lies
beyond theirs. Draws with weights have the levels that
[`Empirical`][torchregress.distributions.Empirical] states.

[`BinnedPITCalibrator`][torchregress.calibration.BinnedPITCalibrator] fits one \(G\) per cell of
the covariates.

## Isotonic regression

Predictions in the right order but biased ([`IsotonicMeanCalibrator`][torchregress.calibration.IsotonicMeanCalibrator]):

<a id="eq-isotonic"></a>

$$
\hat g = \argmin_{g \text{ non-decreasing}} \sum_i \big( y_i - g(\mu_i) \big)^2 .
\tag{K3}
$$

## Confused bins

A histogram with the masses \(p_1, \dots, p_K\) that takes targets of one bin for targets of another
([`DirichletCalibrator`][torchregress.calibration.DirichletCalibrator];
[Kull et al. 2019](https://arxiv.org/abs/1910.12656)):

<a id="eq-dirichlet"></a>

$$
\begin{gathered}
p'_k = \frac{p_k \exp\big( b_k + \sum_j W_{kj} \log p_j \big)}{\sum_l p_l \exp\big( b_l + \sum_j W_{lj} \log p_j \big)},
\\[0.7em]
(b, W) = \argmax \; \sum_i \log p'_{k(y_i)}(x_i) - \lambda \big( \lVert b \rVert^2 + \lVert W - \bar w I \rVert^2 \big) ,
\quad \bar w = \tfrac1K \operatorname{tr} W .
\end{gathered}
\tag{K4}
$$

If the masses predicted for the targets of bin \(k\) follow a Dirichlet law with the parameters
\(\alpha_k\), this is Bayes' rule, with \(W_{kj} = \alpha_{kj} - \delta_{kj}\) up to a term that is the
same for all \(k\). The penalty leaves the mean \(\bar w\) of the diagonal free: with a large
\(\lambda\) it alone is left, which is temperature scaling with \(T = 1 / (1 + \bar w)\). By default
\(\lambda\) is chosen among powers of ten, by how well a fit to one half of the rows predicts the other.

## Covariate shift

![Old and new rows when the inputs move, when the targets move, and when the relation between them moves](../assets/math/shifts.png){ width="861" }

The inputs move, \(p_t(x) \ne p_s(x)\), and \(p(y \given x)\) does not. A logistic regression
between the two samples, with the same total weight for both, gives the density ratio
([`DensityRatio`][torchregress.test_time.DensityRatio];
[Bickel, Brückner and Scheffer 2009](https://jmlr.org/papers/v10/bickel09a.html)):

<a id="eq-density-ratio"></a>

$$
w(x) = \frac{p_t(x)}{p_s(x)} = \frac{\Prob(\text{target} \given x)}{\Prob(\text{source} \given x)} = \exp(a + b^\top x),
\qquad
\E_t[h(x, y)] = \E_s[w(x)\, h(x, y)] .
\tag{K5}
$$

Weighted [conformal prediction](conformal.md#eq-weighted-conformal) and weighted losses use it.

## Label shift

The frequencies of the labels move, \(p_t(y) \ne p_s(y)\), and \(p(x \given y)\) does not
([`LabelShift`][torchregress.test_time.LabelShift]):

<a id="eq-label-shift"></a>

$$
p_t(y \given x) \propto r(y)\, p_s(y \given x),
\qquad
r(y) = \frac{p_t(y)}{p_s(y)},
\qquad
\rho(x) = \frac{p_t(x)}{p_s(x)} = \int r(y)\, p_s(y \given x)\, dy .
\tag{K6}
$$

Of a prediction that consists of draws, the draw \(y^{(s)}\) gets the weight
\(w_s \propto r(y^{(s)})\). The correction needs calibrated predictions and no target labels. For
classes, \(r\) maximizes
\(\sum_{i \in \text{target}} \log \rho(x_i)\) with \(\int r(y)\, p_s(y)\, dy = 1\)
([Saerens, Latinne and Decaestecker 2002](https://doi.org/10.1162/089976602753284446)). For numbers,
\(\log r\) is kept smooth by a penalty, and \(r\) maximizes the likelihood of the sample of each row,
which is the target with the odds \((n_t / n_s)\, \rho(x)\)
([Qin 1998](https://doi.org/10.1093/biomet/85.3.619)).

## References

- Guo, C. et al. (2017). On calibration of modern neural networks. *ICML*.
  [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
- Gneiting, T., Raftery, A. E., Westveld, A. H. and Goldman, T. (2005). Calibrated probabilistic
  forecasting using ensemble model output statistics and minimum CRPS estimation. *Mon. Weather
  Rev.* 133, 1098-1118. [doi:10.1175/MWR2904.1](https://doi.org/10.1175/MWR2904.1)
- Kuleshov, V., Fenner, N. and Ermon, S. (2018). Accurate uncertainties for deep learning
  using calibrated regression. *ICML*. [arXiv:1807.00263](https://arxiv.org/abs/1807.00263)
- Kull, M. et al. (2019). Beyond temperature scaling: obtaining well-calibrated multiclass
  probabilities with Dirichlet calibration. *NeurIPS*.
  [arXiv:1910.12656](https://arxiv.org/abs/1910.12656)
- Turnbull, B. W. (1976). The empirical distribution function with arbitrarily grouped, censored
  and truncated data. *J. R. Stat. Soc. B* 38, 290-295.
  [doi:10.1111/j.2517-6161.1976.tb01597.x](https://doi.org/10.1111/j.2517-6161.1976.tb01597.x)
- Bickel, S., Brückner, M. and Scheffer, T. (2009). Discriminative learning under covariate
  shift. *JMLR* 10, 2137-2155. [jmlr.org](https://jmlr.org/papers/v10/bickel09a.html)
- Saerens, M., Latinne, P. and Decaestecker, C. (2002). Adjusting the outputs of a classifier
  to new a priori probabilities: a simple procedure. *Neural Computation* 14, 21-41.
  [doi:10.1162/089976602753284446](https://doi.org/10.1162/089976602753284446)
- Qin, J. (1998). Inferences for case-control and semiparametric two-sample density ratio models.
  *Biometrika* 85, 619-630. [doi:10.1093/biomet/85.3.619](https://doi.org/10.1093/biomet/85.3.619)
