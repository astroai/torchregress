---
icon: lucide/layers
---

# Uncertainty

## Aleatoric and epistemic

The predictive distribution of a model trained on data \(\mathcal{D}\) mixes
two kinds of uncertainty
([Kendall and Gal 2017](https://arxiv.org/abs/1703.04977)):

- **aleatoric**: noise in \(y\) given \(x\), which more data does not remove;
  a heteroscedastic head models it as \(\sigma^2(x)\);
- **epistemic**: uncertainty about the parameters \(\theta\), which shrinks
  with more data and grows far from the training inputs.

![Twelve curves that fit the same points: close together where the points are, far apart in the gap](../assets/concepts/kinds.png){ width="861" }

With a posterior \(q(\theta)\), or an ensemble of \(M\) networks, the prediction is a mixture
([`mixture`][torchregress.distributions.mixture],
[`posterior_predictive`][torchregress.ensemble.posterior_predictive]):

<a id="eq-posterior-predictive"></a>

$$
p(y \given x) = \int p(y \given x, \theta)\, q(\theta)\, d\theta
\approx \sum_{m=1}^M w_m\, p_m(y \given x),
\qquad p_m = p(\cdot \given x, \theta_m), \quad w_m = \tfrac1M .
\tag{U1}
$$

Score the mixture itself, not a Gaussian with its variance: it can be skewed or
have several modes.

## The two parts

**Variance.** By the law of total variance, for members with means \(\mu_m\) and variances
\(\sigma^2_m\)
([`uncertainty_decomposition`][torchregress.metrics.uncertainty_decomposition]):

<a id="eq-total-variance"></a>
<a id="eq-ensemble-decomposition"></a>

$$
\Var(y \given x)
= \underbrace{\sum_m w_m\, \sigma^2_m(x)}_{\text{aleatoric}}
+ \underbrace{\sum_m w_m \big( \mu_m(x) - \bar\mu(x) \big)^2}_{\text{epistemic}},
\qquad \bar\mu = \sum_m w_m \mu_m .
\tag{U2}
$$

For several targets, replace \(\sigma_m^2\) by the covariance \(\Sigma_m\) and the square by
\((\mu_m - \bar\mu)(\mu_m - \bar\mu)^\top\).

**Entropy.** For members with several modes, whole densities are compared
([Depeweg et al. 2018](https://arxiv.org/abs/1710.07283)):

<a id="eq-entropy-decomposition"></a>

$$
H[p] = \underbrace{\sum_m w_m\, H[p_m]}_{\text{aleatoric}}
+ \underbrace{\sum_m w_m \operatorname{KL}(p_m \,\Vert\, p)}_{\text{epistemic}} .
\tag{U3}
$$

The epistemic part is zero for one model and at most \(\log M\).

The split is only as good as the members. Networks that agree by construction, or a noise
model that is wrong, move uncertainty from one side to the other.

## Posteriors over the weights

| Method | \(q(\theta)\) | Cost |
|:--|:--|:--|
| Deep ensemble ([Lakshminarayanan et al. 2017](https://arxiv.org/abs/1612.01474)) | \(M\) networks from random starts | \(M\) trainings |
| [Batch ensemble][torchregress.ensemble.BatchEnsembleLinear] ([Wen et al. 2020](https://arxiv.org/abs/2002.06715)) | shared weights, scaled by vectors \(r_m, s_m\) per member | about one training |
| MC dropout ([Gal and Ghahramani 2016](https://arxiv.org/abs/1506.02142)) | dropout masks kept on at test time | one training |
| [SWAG][torchregress.ensemble.SWAG] ([Maddox et al. 2019](https://arxiv.org/abs/1902.02476)) | \(\N\big(\bar\theta, \tfrac12 \diag(s^2) + \tfrac{1}{2(K - 1)} D D^\top\big)\) from the path of the optimiser | one training, prolonged |
| [Laplace][torchregress.ensemble.laplace] ([Daxberger et al. 2021](https://arxiv.org/abs/2106.14806)) | \(\N\big(\hat\theta, (\sum_n J_n^\top \Lambda_n J_n + \delta I)^{-1}\big)\) at the trained weights | after training |
| [Bayes by backprop][torchregress.ensemble.VariationalLinear] ([Blundell et al. 2015](https://arxiv.org/abs/1505.05424)) | \(\N(m, \diag \sigma^2)\) from the evidence lower bound (U4) | one training, twice the weights |
| [IVON][torchregress.ensemble.IVON] ([Shen et al. 2024](https://arxiv.org/abs/2402.17641)) | the same, by a Newton-like optimiser | one training at the cost of Adam |

The last two minimise, for \(N\) rows and a prior \(p(\theta)\),

<a id="eq-elbo"></a>

$$
\mathcal L(q) = \E_{\theta \sim q}\Big[ -\sum_{i=1}^N \log p(y_i \given x_i, \theta) \Big]
+ \operatorname{KL}\big( q(\theta) \,\Vert\, p(\theta) \big) .
\tag{U4}
$$

**Weights of the members.** [`stacking_weights`][torchregress.ensemble.stacking_weights]
minimises a proper score \(S\) of the mixture on held-out rows
([Yao et al. 2018](https://doi.org/10.1214/17-BA1091)):

<a id="eq-stacking"></a>

$$
\hat w = \argmin_{w \ge 0,\ \sum_m w_m = 1} \sum_{i} S\Big( \sum_m w_m\, p_m(\cdot \given x_i),\; y_i \Big) .
\tag{U5}
$$

## Linear models, exactly

For features \(\phi(x)\), noise \(\N(0, \sigma^2)\) and the priors
\(\beta_j \given \sigma \sim \N(0, \tfrac{\sigma^2}{\tau s_j^2})\), flat on the intercept and on
\(\log\sigma\), the posterior has a closed form
([`BayesianLinearHead`][torchregress.test_time.BayesianLinearHead]). The marginal likelihood
chooses \(\tau\), and either all \(s_j = 1\) or, for features in different units, \(s_j\) the
standard deviation of feature \(j\). With centred features
\(\tilde\phi\) and targets \(\tilde y\) of \(n\) rows,
\(\Lambda = \tau \operatorname{diag}(s^2) + \sum_i \tilde\phi_i \tilde\phi_i^\top\) and
\(m = \Lambda^{-1} \sum_i \tilde\phi_i \tilde y_i\), the prediction is a Student-t with
\(\nu = n - 1\) degrees of freedom:

<a id="eq-bayesian-linear"></a>

$$
y \given x \sim t_\nu\Big( \bar y + m^\top \tilde\phi,\;
s^2 \big[ \underbrace{1}_{\text{aleatoric}} + \underbrace{\tfrac1n + \tilde\phi^\top \Lambda^{-1} \tilde\phi}_{\text{epistemic}} \big] \Big),
\qquad \nu s^2 = \sum_i \tilde y_i^2 - m^\top \Lambda m .
\tag{U6}
$$

## Evidential regression

[`EvidentialRegressionLoss`][torchregress.losses.EvidentialRegressionLoss]
([Amini et al. 2020](https://arxiv.org/abs/1910.02600)) predicts the four
parameters \((\gamma, \nu, \alpha, \beta)\) of a Normal-Inverse-Gamma prior on
\((\mu, \sigma^2)\) in one pass. The predictive is a Student-t with
\(2\alpha\) degrees of freedom, and

<a id="eq-evidential"></a>

$$
\E[\mu] = \gamma, \qquad
\underbrace{\E[\sigma^2] = \frac{\beta}{\alpha - 1}}_{\text{aleatoric}}, \qquad
\underbrace{\Var[\mu] = \frac{\beta}{\nu(\alpha - 1)}}_{\text{epistemic}} .
\tag{U7}
$$

The likelihood fixes the Student-t but not \(\nu\), so the epistemic part depends on the
weight of the regulariser. Treat it as a ranking of rows, not as a variance.

None of these methods guarantees calibrated intervals: check the
[PIT and the coverage](checks.md#eq-pit), then [recalibrate](calibration.md) or
use [conformal prediction](conformal.md).

## References

- Kendall, A. and Gal, Y. (2017). What uncertainties do we need in Bayesian
  deep learning for computer vision? *NeurIPS*.
  [arXiv:1703.04977](https://arxiv.org/abs/1703.04977)
- Depeweg, S. et al. (2018). Decomposition of uncertainty in Bayesian deep learning for
  efficient and risk-sensitive learning. *ICML*.
  [arXiv:1710.07283](https://arxiv.org/abs/1710.07283)
- Lakshminarayanan, B., Pritzel, A. and Blundell, C. (2017). Simple and
  scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*.
  [arXiv:1612.01474](https://arxiv.org/abs/1612.01474)
- Wen, Y., Tran, D. and Ba, J. (2020). BatchEnsemble: an alternative approach to efficient
  ensemble and lifelong learning. *ICLR*. [arXiv:2002.06715](https://arxiv.org/abs/2002.06715)
- Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian approximation.
  *ICML*. [arXiv:1506.02142](https://arxiv.org/abs/1506.02142)
- Maddox, W. et al. (2019). A simple baseline for Bayesian uncertainty in deep
  learning. *NeurIPS*. [arXiv:1902.02476](https://arxiv.org/abs/1902.02476)
- Daxberger, E. et al. (2021). Laplace redux: effortless Bayesian deep
  learning. *NeurIPS*. [arXiv:2106.14806](https://arxiv.org/abs/2106.14806)
- Blundell, C. et al. (2015). Weight uncertainty in neural networks. *ICML*.
  [arXiv:1505.05424](https://arxiv.org/abs/1505.05424)
- Shen, Y. et al. (2024). Variational learning is effective for large deep networks.
  *ICML*. [arXiv:2402.17641](https://arxiv.org/abs/2402.17641)
- Yao, Y. et al. (2018). Using stacking to average Bayesian predictive distributions.
  *Bayesian Analysis* 13, 917-1007.
  [doi:10.1214/17-BA1091](https://doi.org/10.1214/17-BA1091)
- Amini, A. et al. (2020). Deep evidential regression. *NeurIPS*.
  [arXiv:1910.02600](https://arxiv.org/abs/1910.02600)
