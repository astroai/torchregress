---
icon: lucide/layers
---

# Ensembles {#torchregress.ensemble}

::: torchregress.ensemble
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`IVON`][torchregress.ensemble.IVON] | Variational inference over the weights at the cost of Adam (Shen et al. 2024). |
| [`SWAG`][torchregress.ensemble.SWAG] | Gaussian posterior over the weights from the path of the optimizer (Maddox et al. 2019). |
| [`BatchEnsembleLinear`][torchregress.ensemble.BatchEnsembleLinear] | One linear layer for ``n_members`` networks, which share its weight matrix. |
| [`VariationalLinear`][torchregress.ensemble.VariationalLinear] | Linear layer with a Gaussian posterior over each weight (Bayes by backprop). |
| [`laplace`][torchregress.ensemble.laplace] | Gaussian posterior over the weights of a trained network, from the curvature. |
| [`posterior_predictive`][torchregress.ensemble.posterior_predictive] | Mixture of the predictions of ``n_samples`` random versions of a network. |
| [`stacking_weights`][torchregress.ensemble.stacking_weights] | Linear-pool weights that minimise a held-out proper score (stacking). |

::: torchregress.ensemble.IVON
    options:
      heading_level: 2

::: torchregress.ensemble.SWAG
    options:
      heading_level: 2

::: torchregress.ensemble.BatchEnsembleLinear
    options:
      heading_level: 2

::: torchregress.ensemble.VariationalLinear
    options:
      heading_level: 2

::: torchregress.ensemble.laplace
    options:
      heading_level: 2

::: torchregress.ensemble.posterior_predictive
    options:
      heading_level: 2

::: torchregress.ensemble.stacking_weights
    options:
      heading_level: 2
