"""Posteriors over the weights of a network, layers that hold several members, and mixture weights.

A deep ensemble needs none of them: it is the mixture of the members' predictions,
``mixture([loss_fn.distribution(net(x)) for net in nets])``.

- **One network that holds several**: :class:`BatchEnsembleLinear` in place of ``nn.Linear``.
- **A posterior over the weights**: :class:`IVON` is an optimizer that learns it, :class:`SWAG`
  reads it off the last steps of any optimizer, :func:`laplace` adds it to a trained network, and
  :class:`VariationalLinear` is a layer that has one. :func:`posterior_predictive` turns each of
  them, and dropout, into a predictive distribution.
- **Models of different kinds**: :func:`stacking_weights` finds how much each should count.
"""

from .ivon import IVON
from .layers import BatchEnsembleLinear, VariationalLinear
from .posterior import SWAG, laplace, posterior_predictive
from .stacking import stacking_weights

__all__ = [
    "IVON",
    "SWAG",
    "BatchEnsembleLinear",
    "VariationalLinear",
    "laplace",
    "posterior_predictive",
    "stacking_weights",
]
