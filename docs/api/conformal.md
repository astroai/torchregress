---
icon: lucide/brackets
---

# Conformal prediction {#torchregress.conformal}

::: torchregress.conformal
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`CQR`][torchregress.conformal.CQR] | Conformalized quantile regression: the interval of the model, widened or narrowed. |
| [`CTI`][torchregress.conformal.CTI] | Conformal thresholded intervals: density level sets, the smallest prediction sets. |
| [`CVPlus`][torchregress.conformal.CVPlus] | CV+ and jackknife+: conformal intervals from the models of a cross-validation. |
| [`DistributionalConformal`][torchregress.conformal.DistributionalConformal] | Distributional conformal prediction: the central interval at a calibrated level. |
| [`SplitConformal`][torchregress.conformal.SplitConformal] | Split conformal prediction: intervals around point predictions, or around a mean. |
| [`finite_sample_quantile`][torchregress.conformal.finite_sample_quantile] | The threshold of split conformal prediction, for a score of your own. |

::: torchregress.conformal.CQR
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [__call__, fit, update]

::: torchregress.conformal.CTI
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [__call__, fit, update]

::: torchregress.conformal.CVPlus
    options:
      heading_level: 2

::: torchregress.conformal.DistributionalConformal
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [__call__, fit, update]

::: torchregress.conformal.SplitConformal
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [__call__, fit, update]

::: torchregress.conformal.finite_sample_quantile
    options:
      heading_level: 2
