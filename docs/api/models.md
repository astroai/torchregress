---
icon: lucide/network
---

# Models {#torchregress.models}

::: torchregress.models
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`CORALHead`][torchregress.models.CORALHead] | Cumulative logits of ``K`` ordered classes that share one slope. |
| [`FTTransformer`][torchregress.models.FTTransformer] | Feature-tokenizer Transformer for tables (Gorishniy et al. 2021, arXiv:2106.11959). |
| [`FeatureTokenizer`][torchregress.models.FeatureTokenizer] | Map each numeric feature to a token with its own scale and bias. |
| [`FlowMatchingMLP`][torchregress.models.FlowMatchingMLP] | Velocity field \(v(y, t, c)\) for `FlowMatchingLoss`. |
| [`RatioClassifier`][torchregress.models.RatioClassifier] | A residual network over ``(context, x)`` pairs that returns one logit per pair. |
| [`create_flow_model`][torchregress.models.create_flow_model] | A flow over ``n_targets`` targets given a context, such as the output of a network. |

::: torchregress.models.CORALHead
    options:
      heading_level: 2

::: torchregress.models.FTTransformer
    options:
      heading_level: 2

::: torchregress.models.FeatureTokenizer
    options:
      heading_level: 2

::: torchregress.models.FlowMatchingMLP
    options:
      heading_level: 2

::: torchregress.models.RatioClassifier
    options:
      heading_level: 2

::: torchregress.models.create_flow_model
    options:
      heading_level: 2
