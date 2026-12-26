---
icon: lucide/gauge
---

# Calibration {#torchregress.calibration}

::: torchregress.calibration
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`BinnedPITCalibrator`][torchregress.calibration.BinnedPITCalibrator] | Recalibrates through PIT values separately in bins of covariates. |
| [`DirichletCalibrator`][torchregress.calibration.DirichletCalibrator] | Corrects a histogram that takes targets of one bin for targets of another. |
| [`IsotonicMeanCalibrator`][torchregress.calibration.IsotonicMeanCalibrator] | Corrects predictive means that are ordered well but biased. |
| [`PITCalibrator`][torchregress.calibration.PITCalibrator] | Recalibrates each target of a prediction through its PIT values (Kuleshov et al. 2018). |
| [`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler] | Rescales the predictive variance to the errors of held-out rows. |

::: torchregress.calibration.BinnedPITCalibrator
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [load_state_dict, state_dict]

::: torchregress.calibration.DirichletCalibrator
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [load_state_dict, state_dict]

::: torchregress.calibration.IsotonicMeanCalibrator
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [load_state_dict, state_dict]

::: torchregress.calibration.PITCalibrator
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [load_state_dict, state_dict]

::: torchregress.calibration.VarianceTemperatureScaler
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [load_state_dict, state_dict]
