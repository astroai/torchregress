---
icon: lucide/radar
---

# Shift {#torchregress.test_time}

::: torchregress.test_time
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`BayesianLinearHead`][torchregress.test_time.BayesianLinearHead] | Bayesian linear regression on fixed features, with an exact posterior. |
| [`DensityRatio`][torchregress.test_time.DensityRatio] | Importance weights \(w(x) = p_t(x) / p_s(x)\) between two samples of inputs. |
| [`LabelShift`][torchregress.test_time.LabelShift] | Correction of predictions for a shift of the labels. |

::: torchregress.test_time.BayesianLinearHead
    options:
      heading_level: 2

::: torchregress.test_time.DensityRatio
    options:
      heading_level: 2

::: torchregress.test_time.LabelShift
    options:
      heading_level: 2
