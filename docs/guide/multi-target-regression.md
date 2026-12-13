# Multi-Target Regression

Predicting a vector of continuous outcomes
$\mathbf{y} \in \mathbb{R}^K$ jointly is a standard requirement in
physical sciences, finance, and engineering. This page formalises the
**joint conditional distribution** $p(\mathbf{y} \mid \mathbf{x})$,
explains when the joint model outperforms independent per-target
models, and surveys the head parameterisations available in
torchregress.

The key insight: the **noise in one target is often correlated with
the noise in another** (e.g. coordinates in physical space,
wavelengths in spectroscopy, joint angles in biomechanics). Modelling
the targets independently discards that structure and produces
invalid joint confidence regions.

!!! tip "Heads here, tools in `torchregress.joint`"
    This page covers the **heads**: the multi-target losses that model
    $p(\mathbf y \mid \mathbf x)$. After training, `as_joint(loss, output)` turns
    any of them into a joint predictive, and the joint tools (regions with a
    joint coverage guarantee, recalibration, diagnostics, corner plots) work on
    it; `JointRegressor` trains and combines heads for you. See
    [Joint Multi-Target Regression](joint-regression.md). Every section below
    has code that runs as written, on one shared example.

---

## 1. Why joint multi-target regression?

A point regression model treats each target dimension independently:

$$
\hat{\mathbf{y}}(\mathbf{x}) = \bigl[\hat y_1(\mathbf{x}), \dots, \hat y_K(\mathbf{x})\bigr]
\quad \text{with} \quad
\hat y_k(\mathbf{x}) = f_k(\mathbf{x}; \boldsymbol\theta)
$$

This discards the off-diagonal structure of the noise covariance.
For probabilistic forecasting, this matters in three ways:

1. **Target correlation.** If the conditional noise
   $\boldsymbol\varepsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{\Sigma})$
   has $\Sigma_{ij} \neq 0$ for $i \neq j$, the joint predictive
   distribution is an *ellipsoid* $\mathcal{N}(\boldsymbol\mu, \mathbf{\Sigma})$,
   not a *box* $\prod_k \mathcal{N}(\mu_k, \sigma_k^2)$. Joint
   confidence regions are tighter than the product of marginal
   intervals.
2. **Aleatoric uncertainty covariance.** Estimating
   $\mathbf{\Sigma}(\mathbf{x})$ as a function of $\mathbf{x}$ gives
   directed confidence ellipsoids that respond to local noise
   structure.
3. **Optimisation efficiency.** Sharing a feature-extraction
   backbone across multiple targets is cheaper and less prone to
   overfitting than training $K$ independent networks.

The downside is **head complexity**: a full covariance head outputs
$K + K^2$ values per example, and a $K^3$ cost appears in the
likelihood evaluation. The next sections survey the parameterisations
that control this cost.

### The running example

Every section below trains a head on the same data and runs as written. The
code blocks share one session, so run them in order; the whole page takes about
30 seconds on a laptop CPU. Outputs are from CPU, torch 2.14.1; other platforms
differ in the last digits. Three targets depend on
ten features through a smooth function, and their noise is correlated: 0.8
between the first two targets and 0.3 between the last two.

```python
import torch
from torch import nn

torch.manual_seed(0)
in_features, K = 10, 3
W = torch.randn(in_features, K) / in_features**0.5
mix = torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 0.5, 0.9]])


def simulate(n):
    x = torch.randn(n, in_features)
    y = torch.tanh(x @ W) + 0.3 * torch.randn(n, K) @ mix.T  # correlated noise
    return x, y


x_train, y_train = simulate(4000)
x_cal, y_cal = simulate(1000)  # held out, for conformal calibration only
x_test, y_test = simulate(2000)


def mlp(n_out):
    return nn.Sequential(
        nn.Linear(in_features, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, n_out)
    )


def fit(net, loss_of, steps=600, lr=3e-3):
    """Minibatch Adam on the training rows; ``loss_of(output, y)`` is the head's loss."""
    params = list(net.parameters())
    if isinstance(loss_of, nn.Module):  # a flow or level-set model trains with the network
        params += list(loss_of.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        idx = torch.randint(0, len(x_train), (256,))
        opt.zero_grad()
        loss_of(net(x_train[idx]), y_train[idx]).backward()
        opt.step()
    return net.eval()


noise = y_train - torch.tanh(x_train @ W)
print(torch.corrcoef(noise.T).round(decimals=2))
```

```text
tensor([[1.0000, 0.8100, 0.0100],
        [0.8100, 1.0000, 0.3000],
        [0.0100, 0.3000, 1.0000]])
```

---

## 2. Parametric Gaussian models

For Gaussian noise, the joint conditional is

$$
p(\mathbf{y} \mid \mathbf{x}) = \mathcal{N}\bigl(\boldsymbol\mu(\mathbf{x}),\, \mathbf{\Sigma}(\mathbf{x})\bigr),
$$

with a per-example mean $\boldsymbol\mu(\mathbf{x}) \in \mathbb{R}^K$
and a per-example positive-definite covariance
$\mathbf{\Sigma}(\mathbf{x}) \in \mathbb{S}_+^K$.

### 2.1 Full covariance: `MultivariateGaussianLoss`

The model outputs the mean $\boldsymbol\mu$ and the full covariance
matrix $\mathbf{\Sigma}$. The per-sample negative log-likelihood is

$$
\mathcal{L}_{\text{MVN}}(\boldsymbol\mu, \mathbf{\Sigma}; \mathbf{y}) = \frac{1}{2} \log \lvert \mathbf{\Sigma} \rvert + \frac{1}{2} (\mathbf{y} - \boldsymbol\mu)^\top \mathbf{\Sigma}^{-1} (\mathbf{y} - \boldsymbol\mu) + \frac{K}{2}\log(2\pi).
$$

**Numerical contract:** $\mathbf{\Sigma}$ must be positive definite
for $\log\lvert \mathbf{\Sigma} \rvert$ to be defined and for the
inverse to exist. Parameterise the Cholesky factor $L$ with a
strictly positive diagonal so that $\mathbf{\Sigma} = LL^\top$ is positive
definite by construction ([§2.2](#22-cholesky-parameterisation)).

**Complexity:** the determinant and inverse each cost
$\mathcal{O}(K^3)$. Use `MultivariateGaussianLoss` only for
$K \le 10$–$20$.

### 2.2 Cholesky parameterisation

The standard way to guarantee $\mathbf{\Sigma} \succ 0$ is the
lower-triangular Cholesky factorisation $\mathbf{\Sigma} = LL^\top$
with $L_{ii} > 0$. Parameterise the diagonal as
$L_{ii} = \exp(\ell_i)$ (unconstrained $\ell_i \in \mathbb{R}$) and
the off-diagonal as raw real values. The head emits $K$ means and
$\binom{K+1}{2}$ entries of $L$ per example, and
$\log \lvert \mathbf{\Sigma} \rvert = 2 \sum_i \log L_{ii}$.

```python
from torchregress.joint import as_joint
from torchregress.losses import MultivariateGaussianLoss

rows, cols = torch.tril_indices(K, K)


def mean_and_covariance(output):
    """Split ``[mean | entries of L]`` and build the covariance ``L L^T``."""
    L = torch.zeros(len(output), K, K)
    L[:, rows, cols] = output[:, K:]
    L = L.tril(-1) + torch.diag_embed(L.diagonal(dim1=-2, dim2=-1).exp())
    return output[:, :K], L @ L.mT


full_loss = MultivariateGaussianLoss()


def full_nll(output, y):
    mean, cov = mean_and_covariance(output)
    return full_loss(mean, y, covariance_matrices=cov)


full_net = fit(mlp(K + len(rows)), full_nll)
with torch.no_grad():
    full = as_joint(full_loss, mean_and_covariance(full_net(x_test)))
cov = full.covariance()[0]
print("predicted noise correlation, first row:")
print((cov / torch.outer(cov.diagonal().sqrt(), cov.diagonal().sqrt())).round(decimals=2))
```

```text
predicted noise correlation, first row:
tensor([[1.0000, 0.8100, 0.0400],
        [0.8100, 1.0000, 0.2900],
        [0.0400, 0.2900, 1.0000]])
```

The head recovers the 0.8 and 0.3 correlations of the noise. `as_joint(loss,
(mean, covariance))` turns the trained head into a `GaussianJoint`, which every
tool of [`torchregress.joint`](joint-regression.md) accepts.

### 2.3 Low-rank covariance: `LowRankGaussianLoss`

For $K \gg 1$, parameterise
$\mathbf{\Sigma} = \mathbf{U}\mathbf{U}^\top + \text{diag}(\mathbf{d})$
with a low-rank factor $\mathbf{U} \in \mathbb{R}^{K \times R}$
($R \ll K$) and a strictly positive diagonal $\mathbf{d} \in \mathbb{R}_{>0}^K$.

The inverse is available in closed form via the **Sherman–Morrison–Woodbury
identity**:

$$
(\mathbf{U}\mathbf{U}^\top + \mathbf{D})^{-1} = \mathbf{D}^{-1} - \mathbf{D}^{-1}\mathbf{U}(\mathbf{I}_R + \mathbf{U}^\top \mathbf{D}^{-1} \mathbf{U})^{-1}\mathbf{U}^\top \mathbf{D}^{-1},
$$

and the log-determinant is

$$
\log \lvert \mathbf{U}\mathbf{U}^\top + \mathbf{D} \rvert = \log \lvert \mathbf{I}_R + \mathbf{U}^\top \mathbf{D}^{-1} \mathbf{U} \rvert + \sum_k \log d_k.
$$

Both quantities are $\mathcal{O}(K R^2)$ — linear in $K$ for fixed
$R$. This makes `LowRankGaussianLoss` the right default for
$K \in \[10, 1000\]$.

**Output layout:** the head emits
$\text{cat}(\boldsymbol\mu, \text{vec}(\mathbf{U}), \mathbf{d})$, and
`low_rank_output_dim(K, R)` returns the total output dimension.
`split_low_rank_gaussian_output(output, K, R)` recovers
$\boldsymbol\mu$, $\mathbf{U}$ and the raw diagonal. Pass the diagonal through
a softplus: the loss clamps variances below `min_variance`, and a clamped
variance gets no gradient.

```python
from torchregress.losses import (
    LowRankGaussianLoss,
    low_rank_output_dim,
    split_low_rank_gaussian_output,
)

rank = 1
low_rank_loss = LowRankGaussianLoss()


def low_rank_parts(output):
    mean, factor, raw_diag = split_low_rank_gaussian_output(output, K, rank)
    return mean, factor, nn.functional.softplus(raw_diag)


def low_rank_nll(output, y):
    mean, factor, diag = low_rank_parts(output)
    return low_rank_loss(mean, y, cov_factor=factor, cov_diag=diag)


low_rank_net = fit(mlp(low_rank_output_dim(K, rank)), low_rank_nll)
with torch.no_grad():
    low_rank = as_joint(low_rank_loss, low_rank_parts(low_rank_net(x_test)))
print(low_rank_output_dim(K, rank), "outputs per row:", K, "means,", K * rank, "factor,", K, "diagonal")
```

```text
9 outputs per row: 3 means, 3 factor, 3 diagonal
```

### 2.4 Diagonal covariance: independent targets

When target correlations are small, a diagonal covariance
$\mathbf{\Sigma} = \text{diag}(\boldsymbol\sigma^2)$ is a reasonable
approximation and reduces the head to $2K$ outputs
($[\boldsymbol\mu, \log\boldsymbol\sigma^2]$). This is the
**independent Gaussian** case: one
[`GaussianNLLLoss`](../api/losses.md) on a $2K$-output head.

```python
from torchregress.losses import GaussianNLLLoss

diag_loss = GaussianNLLLoss()  # output [mean | log variance], 2K values
diag_net = fit(mlp(2 * K), diag_loss)
with torch.no_grad():
    diagonal = as_joint(diag_loss, diag_net(x_test))

for name, dist in (("diagonal", diagonal), ("low rank, R = 1", low_rank), ("full", full)):
    print(f"{name:<16} held-out log score {dist.log_prob(y_test).mean():.3f}")
```

```text
diagonal         held-out log score -0.841
low rank, R = 1  held-out log score -0.312
full             held-out log score -0.206
```

The held-out log score (mean log density of the test targets, higher is
better) ranks the heads by how much of the noise structure they capture. The
diagonal head has the right marginals but misses the correlations; one factor
captures the strong 0.8 correlation; the full covariance captures both.

The diagonal assumption understates joint uncertainty in some directions and
overstates it in others. Per-target intervals from it are still valid; joint
regions built from it are boxes that ignore the correlation.

---

## 3. Non-Gaussian multi-target models

When targets are multimodal, skewed, or have bounded support, Gaussian
assumptions fail. torchregress provides:

### 3.1 Mixture density networks: [`MixtureDensityLoss`](../api/losses.md)

A mixture of multivariate Gaussians,

$$
p(\mathbf{y} \mid \mathbf{x}) = \sum_{j=1}^{J} \pi_j(\mathbf{x})\, \mathcal{N}\bigl(\mathbf{y} \mid \boldsymbol\mu_j(\mathbf{x}), \mathbf{\Sigma}_j(\mathbf{x})\bigr),
$$

with mixture weights $\pi_j$ (softmax-normalised), means
$\boldsymbol\mu_j \in \mathbb{R}^K$, and per-component covariances
$\mathbf{\Sigma}_j$, diagonal (`covariance_type="diagonal"`, the default) or
full (`"full"`). Suitable for disjoint modes and conditional branching.

**Tradeoffs:** the number of components $J$ is a hyperparameter. The head
emits `loss.expected_output_size` values per example:
$J(1 + 2K)$ for diagonal components and $J(1 + K + K(K+1)/2)$ for full ones.

```python
from torchregress.losses import MixtureDensityLoss

mdn_loss = MixtureDensityLoss(n_components=3, n_features=K, covariance_type="full")
mdn_net = fit(mlp(mdn_loss.expected_output_size), mdn_loss)
with torch.no_grad():
    mdn = as_joint(mdn_loss, mdn_net(x_test))
print(mdn_loss.expected_output_size, "outputs per row")
```

```text
30 outputs per row
```

### 3.2 Normalizing flows: `NormalizingFlowLoss`

Invertible neural networks map a simple base distribution to the
target density via a sequence of bijective transforms. The
log-density is

$$
\log p(\mathbf{y} \mid \mathbf{x}) = \log p_z\!\bigl(\mathbf{T}(\mathbf{y}; \mathbf{x})\bigr) + \log \left\lvert \det \frac{\partial \mathbf{T}}{\partial \mathbf{y}} \right\rvert,
$$

where $\mathbf{T}$ is the flow's transformer. Suitable for
*arbitrarily complex* joint densities (banana-shaped, disjoint,
skewed).

**Tradeoffs:** training is the most expensive of the alternatives, and the flow
adds its own network on top of the backbone, which outputs a context vector
for it. The density is exact (up to the flow's expressivity), unlike the
mixture, which is constrained by the family. `create_flow_model` builds a zuko
flow with sensible defaults; the flow's parameters train with the network.

```python
from torchregress.losses import NormalizingFlowLoss, create_flow_model

flow_loss = NormalizingFlowLoss(
    create_flow_model(n_features=K, context_dim=16, n_transforms=3, hidden_features=[64, 64])
)
flow_net = fit(mlp(16), flow_loss)  # the network outputs the flow's context
with torch.no_grad():
    flow = as_joint(flow_loss, flow_net(x_test))

for name, dist in (("full Gaussian", full), ("MDN, 3 full components", mdn), ("flow", flow)):
    print(f"{name:<23} held-out log score {dist.log_prob(y_test).mean():.3f}")
```

```text
full Gaussian           held-out log score -0.206
MDN, 3 full components  held-out log score -0.250
flow                    held-out log score -0.305
```

The noise here is Gaussian, so the full-covariance Gaussian head is the right
model and the more flexible heads gain nothing. They pay off when the noise is
multimodal or skewed; [Joint Multi-Target Regression](joint-regression.md#37-a-head-you-already-trained)
compares heads the same way.

---

## 4. Multi-target conformal calibration

Conformal calibration is **per-method** and **per-task**. For
multi-target, the choice is between **coordinate-wise** (marginal
calibration per dimension) and **joint** (calibration of the joint
region). All three calibrators below use the held-out rows `x_cal, y_cal`,
which no head trained on.

### 4.1 Coordinate-wise: `MultiTargetConformal`

Applies conformal calibration to each target dimension independently.
The result is a hyper-rectangle

$$
\hat{C}(\mathbf{x}) = [\hat y_1 \pm q_1, \hat y_2 \pm q_2, \dots, \hat y_K \pm q_K],
$$

where each $q_k$ is calibrated separately at level $1 - \alpha$, so that
$P(\hat y_k - q_k \le Y_k \le \hat y_k + q_k) \ge 1 - \alpha$ for each
dimension on its own. There is **no joint guarantee**: the probability that all
$K$ targets are covered at once is only bounded below by $1 - K\alpha$ (the
union bound), and it is $(1 - \alpha)^K$ for independent errors.

```python
from torchregress.conformal import MultiTargetConformal

with torch.no_grad():
    full_cal = as_joint(full_loss, mean_and_covariance(full_net(x_cal)))

cp = MultiTargetConformal(alpha=0.1)
cp.calibrate(full_cal.mean(), y_cal)
lower, upper = cp.predict_interval(full.mean())
inside = (y_test >= lower) & (y_test <= upper)
print("per-target coverage:", inside.float().mean(0))
print("all targets covered:", inside.all(1).float().mean())
```

```text
per-target coverage: tensor([0.9060, 0.9065, 0.8995])
all targets covered: tensor(0.7795)
```

Each target is covered close to 90% of the time, but all three together for
only 78% of the rows.

**Use when:** you need per-dimension intervals and each target is reported
separately. For a box that contains **all** targets with probability
$1 - \alpha$, calibrate one maximum of the standardised residuals instead:
`JointConformal(MaxResidualScore(), alpha)` ([§4.3](#43-joint-regions-from-any-predictive-jointconformal)).

### 4.2 Joint conformal regions: `SLSConformal`

[Super-level-set regression](../losses/sls.md) learns the smallest region that
holds a target fraction of the data. `SLSLoss` trains the region model with
the network; `SLSConformal` then recalibrates its level on held-out rows, so
the region has joint coverage $P(\mathbf{Y} \in \hat C(\mathbf{X})) \ge 1 - \alpha$.

**Use when:** joint coverage is required (e.g. safety constraints spanning
multiple targets) and you want the region itself, not a density.

```python
from torchregress.conformal import SLSConformal
from torchregress.losses import SLSLoss

sls_loss = SLSLoss(d=K, context_dim=16, hidden_dim=64)
sls_net = fit(mlp(16), sls_loss)
sls = SLSConformal(sls_loss, alpha=0.1)
with torch.no_grad():
    sls.calibrate(sls_net(x_cal), y_cal)
    sls_region = as_joint(sls, sls_net(x_test))  # a region the joint tools accept
print("joint coverage:", sls_region.contains(y_test).float().mean())
```

```text
joint coverage: tensor(0.8865)
```

### 4.3 Joint regions from any predictive: `JointConformal`

[`torchregress.joint`](joint-regression.md#41-region-scores) calibrates one
scalar score of a joint predictive: density level sets, highest-density sets,
latent balls (flows), ellipsoids (Gaussian heads, with missing targets), boxes
and unions of balls (draws only). Each region $R(\mathbf x)$ has
$P(\mathbf Y \in R(\mathbf X)) \ge 1 - \alpha$ under exchangeability, with
closed-form or importance-sampled volumes.

```python
from torchregress.joint import HPDScore, JointConformal, LatentScore, MahalanobisScore
from torchregress.joint import MaxResidualScore

with torch.no_grad():
    mdn_cal = as_joint(mdn_loss, mdn_net(x_cal))
    flow_cal = as_joint(flow_loss, flow_net(x_cal))

candidates = (
    ("box, full Gaussian", MaxResidualScore(), full_cal, full),
    ("ellipsoid, full Gaussian", MahalanobisScore(), full_cal, full),
    ("HPD set, MDN", HPDScore(), mdn_cal, mdn),
    ("latent ball, flow", LatentScore(), flow_cal, flow),
)
regions = {"SLS": sls_region}
for name, score, cal, test in candidates:
    regions[name] = JointConformal(score, alpha=0.1).calibrate(cal, y_cal).region(test)
for name, region in regions.items():
    print(
        f"{name:<25} joint coverage {region.contains(y_test).float().mean():.3f}, "
        f"median log volume {region.log_volume(n_samples=256)[0].median():.2f}"
    )
```

```text
SLS                       joint coverage 0.887, median log volume 0.08
box, full Gaussian        joint coverage 0.891, median log volume 0.77
ellipsoid, full Gaussian  joint coverage 0.887, median log volume 0.06
HPD set, MDN              joint coverage 0.898, median log volume 0.16
latent ball, flow         joint coverage 0.900, median log volume 0.16
```

Every region covers all three targets together close to 90% of the time (the
guarantee holds on average over calibration sets; with 2,000 test rows the
estimate moves by about one point). Compare regions by size at equal coverage:
the ellipsoid follows the correlation and is half the size of the box
($e^{0.77 - 0.06} \approx 2$). The SLS region needs no density and is nearly as
small as the ellipsoid of the correct Gaussian model. `log_volume` is exact for
the box and the ellipsoid and importance-sampled for the others (`n_samples`
draws per row).

---

## 5. Multi-target ensembling

A multi-target loss head can be composed with an ensemble to obtain
decomposable uncertainty. With $M$ members, each predicting
$\boldsymbol\mu_m(\mathbf{x})$ and $\mathbf{\Sigma}_m(\mathbf{x})$,
the predictive distribution decomposes as

$$
\underbrace{\text{Cov}_{\text{total}}[\mathbf{y} \mid \mathbf{x}]}_{\text{predictive spread}}
= \underbrace{\frac{1}{M} \sum_{m=1}^{M} \mathbf{\Sigma}_m(\mathbf{x})}_{\text{aleatoric (expected per-member noise)}}
+ \underbrace{\frac{1}{M} \sum_{m=1}^{M} (\boldsymbol\mu_m - \bar{\boldsymbol\mu})(\boldsymbol\mu_m - \bar{\boldsymbol\mu})^\top}_{\text{epistemic (covariance of the means)}}
$$

with $\bar{\boldsymbol\mu} = \frac{1}{M} \sum_m \boldsymbol\mu_m$.
The decomposition is a direct application of the Law of Total
Covariance to the per-member predictive distributions.

`HeteroscedasticEnsembleModel` trains $M$ diagonal Gaussian heads
independently; `predict_full_covariance` returns both terms, and
`as_joint(ensemble, x)` gives the equal-weight mixture of the members.

```python
from torch.utils.data import DataLoader, TensorDataset

from torchregress.ensemble import HeteroscedasticEnsembleModel

ensemble = HeteroscedasticEnsembleModel(mlp(2 * K), ensemble_size=5, base_seed=0)
loader = DataLoader(TensorDataset(x_train, y_train), batch_size=256, shuffle=True)
_ = ensemble.fit(loader, GaussianNLLLoss(), epochs=40, lr=3e-3, verbose=False)

parts = ensemble.predict_full_covariance(x_test)
for term in ("aleatoric_covariance", "epistemic_covariance", "total_covariance"):
    print(f"{term:<21} mean variance {parts[term].diagonal(dim1=-2, dim2=-1).mean():.4f}")
with torch.no_grad():
    mixture = as_joint(ensemble, x_test)
print(f"ensemble held-out log score {mixture.log_prob(y_test).mean():.3f}")
```

```text
aleatoric_covariance  mean variance 0.0894
epistemic_covariance  mean variance 0.0016
total_covariance      mean variance 0.0910
ensemble held-out log score -0.768
```

With 4,000 training rows the epistemic term is about 2% of the total. It
grows away from the training data, which is what makes it useful.

Each member here is a diagonal Gaussian, so the aleatoric term is diagonal.
For members with a full covariance, train $M$ `MultivariateGaussianLoss` heads
and combine their joint predictives with `MixtureJoint([...])`; its
`covariance()` is the total above. For **MDN ensembles**
(`MDNEnsembleModel`), the ensemble disagreement is computed on the mixture
weights and per-component means, and the within-mixture spread contributes to
the aleatoric component.

---

## 6. Evaluating multi-target predictions

Per-target metrics (RMSE, CRPS, interval coverage per target) cannot see the
dependence between targets. Score joint predictions with:

- **Log score**, the held-out mean of $\log p(\mathbf y \mid \mathbf x)$: strictly
  proper, but needs a density.
- **Energy score** (`energy_score`), from draws: proper, a multivariate CRPS,
  but weak at telling apart predictives that differ only in their dependence.
- **Variogram score** (`variogram_score`), from draws: compares the predicted
  and observed differences between pairs of targets, so it sees the dependence.
- **Mahalanobis consistency** (`nees_consistency`): the squared Mahalanobis
  distances of a calibrated Gaussian predictive follow a $\chi^2_K$
  distribution; too large means over-confident.

Sample-based scores take draws sample first, `[S, n, K]`; `sample(S)` returns
`[n, S, K]`, so move the axis.

```python
from torchregress.joint import nees_consistency
from torchregress.metrics import MultivariateRMSE, energy_score, variogram_score

_ = torch.manual_seed(1)
rmse = MultivariateRMSE()
rmse.update(full.mean(), y_test)
print(f"full Gaussian RMSE of the error vector {rmse.compute():.3f}")
for name, dist in (("diagonal", diagonal), ("full", full), ("flow", flow)):
    draws = dist.sample(500).movedim(1, 0)  # [S, n, K]
    print(
        f"{name:<9} energy {energy_score(draws, y_test):.4f}, "
        f"variogram {variogram_score(draws, y_test):.4f}, "
        f"log score {dist.log_prob(y_test).mean():.3f}"
    )
for name, dist in (("diagonal", diagonal), ("full", full)):
    nees = nees_consistency(dist.mean(), dist.covariance(), y_test)
    print(
        f"{name:<9} mean NEES {nees.statistic:.2f}, "
        f"band [{nees.lower:.2f}, {nees.upper:.2f}]: {nees.verdict}"
    )
```

```text
full Gaussian RMSE of the error vector 0.539
diagonal  energy 0.3528, variogram 0.1396, log score -0.841
full      energy 0.3424, variogram 0.1301, log score -0.206
flow      energy 0.3472, variogram 0.1337, log score -0.305
diagonal  mean NEES 3.28, band [2.89, 3.11]: over-confident
full      mean NEES 3.36, band [2.89, 3.11]: over-confident
```

Lower energy and variogram scores are better. The diagonal and full heads
differ mainly in their dependence: the energy score moves by 3% between them,
the variogram score by 7%, and the log score by 0.64 nats.

Both heads fail the Mahalanobis test (a mean NEES above the band means
covariances too small). The full head's covariance is too small on some rows,
a miscalibration that varies with $\mathbf x$, so one global scale
(`ScaleRecalibrator`) does not remove it. The joint conformal regions of §4.3
keep their coverage regardless, because they calibrate on held-out rows.

**Where the model extrapolates.** `mahalanobis_distance` measures how far each
input lies from the training inputs. Rows far out are where the epistemic term
of §5 grows and where any of these scores is least reliable.

```python
from torchregress.metrics import mahalanobis_distance

d_train = mahalanobis_distance(x_train, x_train.mean(0), torch.cov(x_train.T))
d_test = mahalanobis_distance(x_test, x_train.mean(0), torch.cov(x_train.T))
far = d_test > d_train.quantile(0.99)
print(f"{far.float().mean():.3f} of test rows lie beyond the 99th training percentile")
```

```text
0.014 of test rows lie beyond the 99th training percentile
```

`plot_corner_plot(full, others={"diagonal": diagonal})` in `torchregress.viz`
draws both predictives for one row, and
[Joint Multi-Target Regression](joint-regression.md#34-checking-calibration)
covers the calibration diagnostics (`prerank_histograms`, `hpd_calibration`,
`coverage_by_mask`, `dependence_error`).

---

## 7. Comparison and selection

| Strategy | Target dim $K$ | Non-Gaussian | Complexity | When to use |
|:---|:---:|:---:|:---:|:---|
| Independent diagonal Gaussian | any | no | $\mathcal{O}(K)$ | Targets roughly independent; cheap baseline |
| `MultivariateGaussianLoss` | $K \le 10$ | no | $\mathcal{O}(K^3)$ | Strong correlations; small $K$ |
| `LowRankGaussianLoss` | $K > 10$ | no | $\mathcal{O}(K R^2)$ | High $K$; rank-$R$ structure |
| `MixtureDensityLoss` | $K \le 5$ | yes | $\mathcal{O}(J K^2)$ | Disjoint modes; conditional branching |
| `NormalizingFlowLoss` | small/medium | yes | high | Arbitrarily complex joint densities |

The choice is governed by:

- **$K$:** for $K \le 10$, use `MultivariateGaussianLoss`. For
  $K \in \[10, 1000\]$, use `LowRankGaussianLoss` with $R \approx 5$–$10$.
- **Multimodality:** for disjoint modes, use `MixtureDensityLoss`. For arbitrary
  shapes, use `NormalizingFlowLoss`.
- **Joint coverage requirements:** `MultiTargetConformal` gives per-target
  intervals only. For a box with joint coverage use `MaxResidualScore`, and
  for ellipsoids, density level sets or flow regions the other scores of
  [`torchregress.joint`](joint-regression.md#41-region-scores) (§4.3);
  `SLSConformal` when you train the region itself (§4.2).
- **Evaluation:** compare heads by held-out log score, and check the
  dependence with the variogram score (§6).

---

## References

| # | Reference |
|:-:|:----------|
| 1 | Bishop. ["Mixture Density Networks"](https://publications.aston.ac.uk/id/eprint/373/) *NCRG/94/004*, 1994. |
| 2 | Papamakarios et al. ["Normalizing Flows for Probabilistic Modeling"](https://jmlr.org/papers/v22/19-1028.html) *JMLR*, 2021. |
| 3 | Romano, Patterson & Candès. ["Conformalized Quantile Regression"](https://arxiv.org/abs/1905.03222) *NeurIPS*, 2019. |
| 4 | Woodbury. *Inverting Modified Matrices*. *Statistical Research Group Memo*, 1950. |
| 5 | Lakshminarayanan, Pritzel & Blundell. ["Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles"](https://arxiv.org/abs/1612.01474) *NeurIPS*, 2017. |
| 6 | Gneiting & Raftery. ["Strictly Proper Scoring Rules, Prediction, and Estimation"](https://doi.org/10.1198/016214506000001437) *JASA*, 2007. |
| 7 | Scheuerer & Hamill. ["Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities"](https://doi.org/10.1175/MWR-D-14-00269.1) *Monthly Weather Review*, 2015. |
| 8 | Braun, Jordan & Bach. ["Super-Level-Set Regression: Conditional Quantiles via Volume Minimization"](https://arxiv.org/abs/2605.06210) *arXiv:2605.06210*, 2026. |

---

## Next steps

- [Joint Multi-Target Regression](joint-regression.md) — joint predictives, the dependence ladder, joint conformal regions, recalibration and diagnostics.
- [Uncertainty Decomposition](uncertainty-decomposition.md) — full taxonomy of aleatoric vs. epistemic contracts.
- [Choosing by Constraint](choosing-by-constraint.md) — latency / coverage / decomposition tradeoffs.
- [Practical Usage](practical-usage.md) — concrete loss recipes.
- [Method Selection Matrix](method-selection.md) — task-first capability matrix.
