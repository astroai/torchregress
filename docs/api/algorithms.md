---
icon: lucide/cog
---

# Algorithms {#torchregress.algorithms}

::: torchregress.algorithms
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`BatchedIRLSFitConfig`][torchregress.algorithms.BatchedIRLSFitConfig] | Settings of [`batched_iteratively_reweighted_fit`][torchregress.algorithms.batched_iteratively_reweighted_fit]. |
| [`BatchedIRLSFitResult`][torchregress.algorithms.BatchedIRLSFitResult] | Result of [`batched_iteratively_reweighted_fit`][torchregress.algorithms.batched_iteratively_reweighted_fit], one row per problem. |
| [`BatchedIRLSProblem`][torchregress.algorithms.BatchedIRLSProblem] | Model and weighted solve of a batch of independent rows. |
| [`BatchedIRLSStep`][torchregress.algorithms.BatchedIRLSStep] | What ``BatchedIRLSProblem.solve`` returns for the ``b`` rows that it was given. |
| [`IRLSRowStatus`][torchregress.algorithms.IRLSRowStatus] | Outcome of a row in [`batched_iteratively_reweighted_fit`][torchregress.algorithms.batched_iteratively_reweighted_fit] (``int8`` codes). |
| [`NormalEquationsSolution`][torchregress.algorithms.NormalEquationsSolution] | Per-row solution of ``min ½ xᵀNx − gᵀx`` (optionally with ``x_i ≥ 0``). |
| [`RegressionCalibration`][torchregress.algorithms.RegressionCalibration] | Distribution of the clean inputs \(x\) given the noisy ones \(w = x + u\). |
| [`batched_iteratively_reweighted_fit`][torchregress.algorithms.batched_iteratively_reweighted_fit] | Fit many independent rows under a Student-t or another robust likelihood. |
| [`iteratively_reweighted_fit`][torchregress.algorithms.iteratively_reweighted_fit] | Robust fit by refitting with weights that shrink where the residuals are large. |
| [`robust_weights`][torchregress.algorithms.robust_weights] | Weights \(w = \psi(u) / u\) of robust regression for standardised residuals ``u``. |
| [`simex`][torchregress.algorithms.simex] | Estimate what ``estimator`` would give on inputs without measurement noise. |
| [`solve_normal_equations`][torchregress.algorithms.solve_normal_equations] | Solve many small least-squares problems given their normal equations. |

::: torchregress.algorithms.BatchedIRLSFitConfig
    options:
      heading_level: 2

::: torchregress.algorithms.BatchedIRLSFitResult
    options:
      heading_level: 2

::: torchregress.algorithms.BatchedIRLSProblem
    options:
      heading_level: 2

::: torchregress.algorithms.BatchedIRLSStep
    options:
      heading_level: 2

::: torchregress.algorithms.IRLSRowStatus
    options:
      heading_level: 2

::: torchregress.algorithms.NormalEquationsSolution
    options:
      heading_level: 2

::: torchregress.algorithms.RegressionCalibration
    options:
      heading_level: 2

::: torchregress.algorithms.batched_iteratively_reweighted_fit
    options:
      heading_level: 2

::: torchregress.algorithms.iteratively_reweighted_fit
    options:
      heading_level: 2

::: torchregress.algorithms.robust_weights
    options:
      heading_level: 2

::: torchregress.algorithms.simex
    options:
      heading_level: 2

::: torchregress.algorithms.solve_normal_equations
    options:
      heading_level: 2
