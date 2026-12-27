---
icon: lucide/shield
---

# Robust estimation

## M-estimators

An M-estimator replaces the squared error with a slower-growing function
\(\rho\) of the scaled residual \(r = (y - \yhat)/s\)
([Huber 1964](https://doi.org/10.1214/aoms/1177703732)):

<a id="eq-m-estimator"></a>

$$
\hat\theta = \argmin_\theta \sum_{i=1}^n \rho\!\left( \frac{y_i - \yhat_\theta(x_i)}{s} \right).
\tag{R1}
$$

Its influence function is proportional to \(\psi = \rho'\): how much one
point at residual \(r\) moves the fit. The squared error has \(\psi(r) = r\),
unbounded, so a single far outlier can move the fit anywhere. Bounded \(\psi\)
limits that; a **redescending** \(\psi\) (back to 0 for large \(|r|\)) ignores
gross outliers entirely, at the price of a non-convex loss.

## The losses

| Loss | \(\rho(r)\) | \(\psi(r)\) | Behaviour |
|:--|:--|:--|:--|
| [Huber][torchregress.losses.WeightedHuberLoss] | \(\tfrac12 r^2\) if \(\lvert r\rvert \le \delta\), else \(\delta(\lvert r\rvert - \tfrac12\delta)\) | \(\operatorname{clip}(r, -\delta, \delta)\) | convex, bounded |
| [Pseudo-Huber][torchregress.losses.RobustLoss], \(\alpha = 1\) | \(\sqrt{1 + (r/c)^2} - 1\) | \(\dfrac{r / c^2}{\sqrt{1 + (r/c)^2}}\) | smooth Huber |
| [Cauchy][torchregress.losses.RobustLoss], \(\alpha = 0\) | \(\log\big(1 + \tfrac12 (r/c)^2\big)\) | \(\dfrac{2r}{2c^2 + r^2}\) | redescending, non-convex |
| [Tukey biweight][torchregress.losses.TukeyBiweightLoss] | \(\tfrac{c^2}{6}\big[1 - (1 - (r/c)^2)^3\big]\) if \(\lvert r\rvert \le c\), else \(\tfrac{c^2}{6}\) | \(r(1 - (r/c)^2)^2\) for \(\lvert r\rvert \le c\), else 0 | zero influence beyond \(c\) |

The usual tuning constants give 95% efficiency at the Gaussian:
\(\delta = 1.345\) (Huber), \(c = 1.287\) (pseudo-Huber), \(c = 1.686\) (Cauchy) and
\(c = 4.685\) (Tukey), all in units of the residual scale \(s\).

![Cost and influence of the squared error and of the Huber, Cauchy and Tukey losses against the residual](../assets/math/robust.png){ width="861" }

## Barron's general loss

One shape parameter \(\alpha\) and a scale \(c\)
([`RobustLoss`][torchregress.losses.RobustLoss];
[Barron 2019](https://arxiv.org/abs/1701.03077)):

<a id="eq-barron"></a>

$$
\rho(r; \alpha, c) = \frac{|\alpha - 2|}{\alpha} \left[ \left( \frac{(r/c)^2}{|\alpha - 2|} + 1 \right)^{\alpha/2} - 1 \right].
\tag{R2}
$$

The limits \(\alpha \to 2\) and \(\alpha \to 0\) give \(\tfrac12 (r/c)^2\) and the
Cauchy loss; \(\alpha = 1\) is the pseudo-Huber loss and \(\alpha = -2\)
Geman-McClure. With `adaptive=True`, \(\alpha \in (0, 2)\) and \(c\) are learned by the
NLL of the density \(p(r) = \exp(-\rho(r; \alpha, c)) / (c\, Z(\alpha))\).

## Iteratively reweighted least squares

Setting the gradient of (R1) to zero gives weighted least squares with
weights \(w(r) = \psi(r)/r\). IRLS alternates
([Holland and Welsch 1977](https://doi.org/10.1080/03610927708827533)):

<a id="eq-irls"></a>

$$
w_i^{(t)} = \frac{\psi(r_i^{(t)})}{r_i^{(t)}},
\qquad
\theta^{(t+1)} = \argmin_\theta \sum_i w_i^{(t)} \big(y_i - \yhat_\theta(x_i)\big)^2 ,
\tag{R3}
$$

re-estimating the scale \(s\) at each step, usually as the normalised median
absolute deviation \(1.4826\,\operatorname{median}_i |r_i|\).
[`iteratively_reweighted_fit`][torchregress.algorithms.iteratively_reweighted_fit]
runs (R3) around any weighted solver, and
[`batched_iteratively_reweighted_fit`][torchregress.algorithms.batched_iteratively_reweighted_fit]
over many small problems at once.

## References

- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of
  Mathematical Statistics* 35, 73-101.
  [doi:10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732)
- Holland, P. W. and Welsch, R. E. (1977). Robust regression using iteratively
  reweighted least-squares. *Communications in Statistics* 6, 813-827.
  [doi:10.1080/03610927708827533](https://doi.org/10.1080/03610927708827533)
- Barron, J. T. (2019). A general and adaptive robust loss function. *CVPR*.
  [arXiv:1701.03077](https://arxiv.org/abs/1701.03077)
