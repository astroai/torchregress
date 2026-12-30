---
icon: lucide/waves
---

# Likelihood losses

A network that outputs the parameters of a distribution \(F_\theta(\cdot \given x)\)
is trained by minimising the average negative log-likelihood (NLL), the log
score of [Scoring rules](scores.md#eq-log-score):

<a id="eq-nll"></a>

$$
\mathcal{L}(\theta) = -\frac{1}{n} \sum_{i=1}^n \log f_\theta(y_i \given x_i).
\tag{L1}
$$

The log score is strictly proper, so in the large-sample limit the minimiser is
the true conditional distribution when the family contains it. Choosing a
family is choosing a noise model: a fixed-variance Gaussian gives the mean
squared error, a fixed-scale Laplace the mean absolute error.

![Densities of a Gaussian, a Student-t, a mixture, a log-normal and a Poisson law](../assets/math/families.png){ width="861" }

## Gaussian

<a id="gaussian-nll"></a>

### Diagonal (heteroscedastic)

The head predicts \(\mu(x)\) and \(s(x)\) for each target
([`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss];
[Nix and Weigend 1994](https://doi.org/10.1109/icnn.1994.374138)):

<a id="eq-gaussian-nll"></a>

$$
\ell(y; \mu, \sigma^2) = \tfrac{1}{2} \log(2\pi\sigma^2) + \frac{(y - \mu)^2}{2\sigma^2},
\qquad
\sigma = \begin{cases} e^{s/2} & s \le 0 \\ 1 + s/2 & s > 0. \end{cases}
\tag{L2}
$$

For standardized targets \(s\) is the log variance almost everywhere. Above \(\sigma = 1\) the
growth is linear, because the exponential of what a network extrapolates to on an unusual row
can be astronomical.

The constant \(\tfrac12\log 2\pi\) is kept, so values compare across losses
and with `torch.distributions.Normal.log_prob`. With a constant variance, (L2) is the
squared error up to a constant and a factor.

Minimising (L2) jointly in \(\mu\) and \(\sigma^2\) can stall the mean on hard
rows, because the gradient in \(\mu\) is scaled by \(1/\sigma^2\). Two fixes:

<a id="eq-beta-nll"></a>

$$
\ell_\beta = \operatorname{sg}\!\left[\sigma^{2\beta}\right] \ell(y; \mu, \sigma^2),
\qquad \beta \in [0, 1],
\tag{L3}
$$

the \(\beta\)-NLL of [Seitzer et al. 2022](https://arxiv.org/abs/2203.09168)
([`BetaNLLLoss`][torchregress.losses.BetaNLLLoss]), where
\(\operatorname{sg}\) stops the gradient; \(\beta = 0\) is (L2) and \(\beta = 1\)
gives the mean the gradient of the squared error. And the faithful objective
of [Stirn et al. 2023](https://arxiv.org/abs/2212.09184)
([`FaithfulGaussianLoss`][torchregress.losses.FaithfulGaussianLoss]):

<a id="eq-faithful"></a>

$$
\ell_{\text{faithful}} = w\, (y - \mu)^2
+ \tfrac12 \log(2\pi\sigma^2) + \frac{(y - \operatorname{sg}[\mu])^2}{2\sigma^2},
\tag{L4}
$$

in which the mean learns only from the squared error, with the weight \(w\) (`mean_weight`), and
the variance only from the likelihood. If both heads read the same layers, the variance still moves
the mean through them: Stirn et al. give the variance head the features without their gradient,
`torch.cat([mean_head(h), spread_head(h.detach())], -1)`.

### Full and low-rank covariance

For \(d\) correlated targets with covariance \(\Sigma(x)\)
([`MultivariateGaussianLoss`][torchregress.losses.MultivariateGaussianLoss]):

<a id="eq-mvn-nll"></a>

$$
\ell(y; \mu, \Sigma) = \tfrac12 \left[ d \log 2\pi + \log\det\Sigma + (y - \mu)^\top \Sigma^{-1} (y - \mu) \right].
\tag{L5}
$$

The head predicts \(\Sigma\) as a regression of each target on those before it
([Pourahmadi 1999](https://doi.org/10.1093/biomet/86.3.677)). Any slopes
\(\phi_{jk}\) and any spreads \(\sigma_j > 0\) give a covariance:

$$
y_j = \mu_j + \sum_{k < j} \phi_{jk} (y_k - \mu_k) + \sigma_j \varepsilon_j,
\qquad
\Sigma = L L^\top, \quad L = (I - \Phi)^{-1} \operatorname{diag}(\sigma_1, \dots, \sigma_d).
$$

The loss is then the sum of the \(d\) univariate losses (L2) of these
regressions, without a matrix to factorise or to invert. The order of the
targets changes the parameters of a given \(\Sigma\), not which \(\Sigma\) can
be reached. With many targets, a low-rank plus
diagonal covariance \(\Sigma = W W^\top + D\), \(W \in \R^{d \times k}\)
([`LowRankGaussianLoss`][torchregress.losses.LowRankGaussianLoss]), costs
\(O(d k^2)\):

<a id="eq-lowrank"></a>

$$
r^\top \Sigma^{-1} r = \min_z\; \lVert z \rVert^2 + \lVert D^{-1/2} (r - W z) \rVert^2,
\qquad
\det\Sigma = \det(I_k + W^\top D^{-1} W)\,\det D .
\tag{L6}
$$

Both come from one QR decomposition of \((I_k;\, D^{-1/2} W)\). The Woodbury identity gives the
same numbers as a difference of two large ones, which has few correct digits when \(D\) is small.

The outputs of the network are \(d\,\phi_{jk}\) and \(\sqrt d\,W\). The slopes and the loadings of many
targets act together: read as they are, they start as noise and learn too fast.

## Student-t

Heavy-tailed noise around the predicted location \(\mu\), with scale \(s\)
and \(\nu\) degrees of freedom (\(\nu = 1\) is the Cauchy and
\(\nu \to \infty\) the Gaussian).
[`DistributionNLLLoss(StudentT)`][torchregress.losses.DistributionNLLLoss] predicts all
three, `DistributionNLLLoss(partial(StudentT, df=4.0))` fixes \(\nu\):

<a id="eq-student-t"></a>

$$
\ell = -\log\Gamma\!\left(\tfrac{\nu+1}{2}\right) + \log\Gamma\!\left(\tfrac{\nu}{2}\right)
+ \tfrac12 \log(\nu\pi s^2) + \tfrac{\nu+1}{2} \log\!\left(1 + \frac{(y-\mu)^2}{\nu s^2}\right).
\tag{L7}
$$

The influence of a large residual decays like \(1/r\), so a Student-t fit is
also a robust fit ([Robust estimation](robust.md)).

## Mixtures

A mixture density network ([Bishop 1994](https://publications.aston.ac.uk/id/eprint/373/))
predicts \(K\) weights \(\pi_k\) (a softmax), means and scales
([`MixtureDensityLoss`][torchregress.losses.MixtureDensityLoss]):

<a id="eq-mdn"></a>

$$
\ell = -\log \sum_{k=1}^K \pi_k\, \N(y; \mu_k, \Sigma_k),
\tag{L8}
$$

computed with a log-sum-exp for stability. A full \(\Sigma_k\) is again a
regression of each target on others, here on those after it. Mixtures fit
multimodal targets that no single Gaussian can.

## Normalizing flows

A flow maps \(y\) to a base variable \(u = g_\theta(y; x)\) with a simple
density \(p_U\) through an invertible map
([`NormalizingFlowLoss`][torchregress.losses.NormalizingFlowLoss];
[Papamakarios et al. 2021](https://arxiv.org/abs/1912.02762)):

<a id="eq-flow"></a>

$$
\ell = -\log p_U\big(g_\theta(y; x)\big) - \log \left| \det \frac{\partial g_\theta(y; x)}{\partial y} \right| .
\tag{L9}
$$

[`create_flow_model`][torchregress.models.create_flow_model] stacks autoregressive layers, which
send target \(j\) through an increasing function that depends on \(x\) and on the targets before
it. The default ones are rational-quadratic splines on \([-5, 5]\)
([Durkan et al. 2019](https://arxiv.org/abs/1906.04032)). Before them, a learned centre and spread
and a fixed function that makes heavy tails light bring each target into that range:

$$
u_j = 2 \operatorname{arsinh} \Big( \frac{y_j - m_j(y_{<j}, x)}{2\, s_j(y_{<j}, x)} \Big) .
$$

The splines reach 12 spreads to each side of the centre. Beyond, the density falls like that
of a log-normal.

## Counts and positive targets

For counts with rate \(\lambda(x) > 0\)
([`DistributionNLLLoss(Poisson)`][torchregress.losses.DistributionNLLLoss];
[McCullagh and Nelder 1989](https://doi.org/10.1007/978-1-4899-3242-6)):

<a id="eq-poisson"></a>

$$
\ell = \lambda - y \log\lambda + \log y!,
\qquad
D(y, \lambda) = 2\left[ y \log\frac{y}{\lambda} - (y - \lambda) \right].
\tag{L10}
$$

The deviance \(D\) is twice the NLL minus its value at \(\lambda = y\); both
have the same minimiser. The negative binomial adds a dispersion parameter for
counts whose variance exceeds their mean.

**Tweedie deviance.** For \(\Var(y) = \phi\mu^p\)
([`TweedieLoss`][torchregress.losses.TweedieLoss];
[Jørgensen 1987](https://doi.org/10.1111/j.2517-6161.1987.tb01685.x)):

<a id="eq-tweedie"></a>

$$
d_p(y, \mu) = 2 \left[ \frac{y^{2 - p}}{(1 - p)(2 - p)} - \frac{y\, \mu^{1 - p}}{1 - p} + \frac{\mu^{2 - p}}{2 - p} \right] .
\tag{L11}
$$

Its limits are the Poisson deviance at \(p = 1\) and the gamma deviance at \(p = 2\). In
between it describes zeros plus positive amounts (compound Poisson-gamma). The
conditional mean minimises it for every \(p\).

**Counts read out with noise.** A detector with gain \(g\), offset \(b\) and read noise
\(\sigma\) returns \(y = g K + b + \varepsilon\) for \(K \sim \operatorname{Poisson}(\lambda)\)
([`PoissonGaussianLoss`][torchregress.losses.PoissonGaussianLoss]):

<a id="eq-poisson-gaussian"></a>

$$
f(y) = \sum_{k=0}^\infty \frac{\lambda^k e^{-\lambda}}{k!}\; \N(y;\, g k + b,\, \sigma^2) .
\tag{L12}
$$

Its largest term is near \(k = w / a - \tfrac12\), where \(w + \log w = \log(\lambda a) + a (z + \tfrac12)\)
with \(a = g^2 / \sigma^2\) and \(z = (y - b) / g\). Around it, 32 nodes of the
[rule for counts](noise.md#counts) give the sum to a relative error below \(10^{-5}\) for any
\(\lambda\).

## Histograms

Any density on a finite range, as \(K\) bins with edges \(e_k\) and probabilities
\(p = \operatorname{softmax}(z)\)
([`BinnedDensityLoss`][torchregress.losses.BinnedDensityLoss]):

<a id="eq-binned"></a>

$$
f(y) = \sum_{k=1}^K \frac{p_k}{e_{k+1} - e_k}\, \1\{e_k \le y < e_{k+1}\},
\qquad
\ell = -\sum_{k=1}^K t_k(y) \log p_k .
\tag{L13}
$$

With \(t_k = \1\{e_k \le y < e_{k+1}\}\), \(\ell\) is the NLL up to the log width of the bin.
With \(t_k\) the mass of \(\N(y, \sigma^2)\) in bin \(k\) it is the HL-Gauss loss
([Imani and White 2018](https://proceedings.mlr.press/v80/imani18a.html)), whose mean is a
strong point prediction and whose density is smoothed by \(\sigma\).

## Flow matching

A density trained by least squares, with a network of any form. A velocity field
\(v_\theta\) learns to carry noise to the targets along straight lines
([`FlowMatchingLoss`][torchregress.losses.FlowMatchingLoss];
[Lipman et al. 2023](https://arxiv.org/abs/2210.02747)):

<a id="eq-flow-matching"></a>

$$
\begin{gathered}
\ell = \frac1d \big\lVert v_\theta(y_t, t, x) - (y - y_0) \big\rVert^2,
\\[0.3em]
y_t = (1 - t)\, y_0 + t\, y,
\quad y_0 \sim \N(0, I), \quad t \sim \operatorname{Uniform}(0, 1) .
\end{gathered}
\tag{L14}
$$

A draw starts at \(y_0 \sim \N(0, I)\) and follows \(\dot y_t = v_\theta(y_t, t, x)\) from
\(t = 0\) to 1. In the other direction the same path takes a target \(y\) to its noise
\(y_0\), which gives its density
([Chen et al. 2018](https://arxiv.org/abs/1806.07366)):

<a id="eq-flow-matching-density"></a>

$$
\log p(y \mid x) = \log \N(y_0; 0, I) - \int_0^1 \nabla_y \cdot v_\theta(y_t, t, x)\, dt .
\tag{L15}
$$

Both use the midpoint rule on \(n\) steps between the times \(t_k = 1 - (1 - k/n)^2\), which
crowd towards \(t = 1\), where a narrow density takes shape. Each row takes the same steps
whatever the other rows are, and the error falls as \(n^{-2}\).

## References

- Nix, D. A. and Weigend, A. S. (1994). Estimating the mean and variance of the
  target probability distribution. *ICNN*.
  [doi:10.1109/icnn.1994.374138](https://doi.org/10.1109/icnn.1994.374138)
- Seitzer, M. et al. (2022). On the pitfalls of heteroscedastic uncertainty
  estimation with probabilistic neural networks. *ICLR*.
  [arXiv:2203.09168](https://arxiv.org/abs/2203.09168)
- Stirn, A. et al. (2023). Faithful heteroscedastic regression with neural
  networks. *AISTATS*. [arXiv:2212.09184](https://arxiv.org/abs/2212.09184)
- Pourahmadi, M. (1999). Joint mean-covariance models with applications to longitudinal data:
  unconstrained parameterisation. *Biometrika* 86, 677-690.
  [doi:10.1093/biomet/86.3.677](https://doi.org/10.1093/biomet/86.3.677)
- Bishop, C. M. (1994). Mixture density networks. Technical report NCRG/94/004,
  Aston University.
  [publications.aston.ac.uk/id/eprint/373](https://publications.aston.ac.uk/id/eprint/373/)
- Papamakarios, G. et al. (2021). Normalizing flows for probabilistic modeling
  and inference. *JMLR* 22. [arXiv:1912.02762](https://arxiv.org/abs/1912.02762)
- Durkan, C. et al. (2019). Neural spline flows. *NeurIPS*.
  [arXiv:1906.04032](https://arxiv.org/abs/1906.04032)
- McCullagh, P. and Nelder, J. A. (1989). *Generalized Linear Models*, 2nd ed. Chapman
  and Hall. [doi:10.1007/978-1-4899-3242-6](https://doi.org/10.1007/978-1-4899-3242-6)
- Jørgensen, B. (1987). Exponential dispersion models. *JRSS B* 49, 127-145.
  [doi:10.1111/j.2517-6161.1987.tb01685.x](https://doi.org/10.1111/j.2517-6161.1987.tb01685.x)
- Imani, E. and White, M. (2018). Improving regression performance with distributional
  losses. *ICML*. [PMLR 80](https://proceedings.mlr.press/v80/imani18a.html)
- Lipman, Y. et al. (2023). Flow matching for generative modeling. *ICLR*.
  [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
- Chen, R. T. Q. et al. (2018). Neural ordinary differential equations. *NeurIPS*.
  [arXiv:1806.07366](https://arxiv.org/abs/1806.07366)
