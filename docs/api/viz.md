---
icon: lucide/chart-line
---

# Plots {#torchregress.viz}

::: torchregress.viz
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`plot_calibration`][torchregress.viz.plot_calibration] | Reliability curve: the share of targets below each predicted quantile against its level. |
| [`plot_corner`][torchregress.viz.plot_corner] | Corner plot of one row of a joint prediction, or of posterior draws. |
| [`plot_intervals`][torchregress.viz.plot_intervals] | Prediction intervals with the observed values, misses in orange. |
| [`plot_joint_diagnostics`][torchregress.viz.plot_joint_diagnostics] | Calibration of a joint prediction in one figure, read top to bottom. |
| [`plot_pit`][torchregress.viz.plot_pit] | Histogram of the PIT values \(F(y \mid x)\), flat when the prediction is calibrated. |
| [`plot_uncertainty`][torchregress.viz.plot_uncertainty] | Root mean squared error against the predicted standard deviation, in bins of equal size. |

::: torchregress.viz.plot_calibration
    options:
      heading_level: 2

::: torchregress.viz.plot_corner
    options:
      heading_level: 2

::: torchregress.viz.plot_intervals
    options:
      heading_level: 2

::: torchregress.viz.plot_joint_diagnostics
    options:
      heading_level: 2

::: torchregress.viz.plot_pit
    options:
      heading_level: 2

::: torchregress.viz.plot_uncertainty
    options:
      heading_level: 2
