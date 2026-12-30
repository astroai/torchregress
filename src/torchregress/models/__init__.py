"""Networks for the losses that need more than a linear output layer.

- :func:`create_flow_model` builds a normalizing flow for
  :class:`~torchregress.losses.NormalizingFlowLoss`.
- :class:`FlowMatchingMLP` is a velocity field for
  :class:`~torchregress.losses.FlowMatchingLoss`.
- :class:`RatioClassifier` scores pairs for :class:`~torchregress.losses.NeuralRatioLoss`.
- :class:`CORALHead` is a rank-consistent output layer for
  :class:`~torchregress.losses.CumulativeLinkLoss`.
- :class:`FTTransformer` is a backbone for tabular data, with its :class:`FeatureTokenizer`.
"""

from .flow_matching import FlowMatchingMLP
from .flows import create_flow_model
from .ft_transformer import FeatureTokenizer, FTTransformer
from .ordinal import CORALHead
from .ratio import RatioClassifier

__all__ = [
    "CORALHead",
    "FTTransformer",
    "FeatureTokenizer",
    "FlowMatchingMLP",
    "RatioClassifier",
    "create_flow_model",
]
