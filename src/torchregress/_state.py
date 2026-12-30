"""The numbers of a fitted calibrator, to save and to load (private)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from ._parameters import Shown
from ._rows import _FIT
from .distributions._recalibrated import _Spline


class _Saved(Shown):
    """A calibrator whose public attributes are its options and its fitted numbers."""

    def state_dict(self) -> dict[str, Any]:
        """The options and the fitted numbers, for ``torch.save``.

        They do not say which rows the calibrator was fitted on. A conformal predictor that
        should refuse these rows needs the calibrator itself, or a pickle of it.
        """
        return {name: _dump(value) for name, value in vars(self).items() if name[0] != "_"}

    def load_state_dict(self, state: Mapping[str, Any]) -> Self:
        """Take the options and the fitted numbers of a :meth:`state_dict` in place of a fit."""
        if state.keys() != (own := self.state_dict()).keys():
            raise ValueError(
                f"{type(self).__name__}.load_state_dict needs the entries {sorted(own)}, "
                f"got {sorted(state)}"
            )
        for name, value in state.items():
            setattr(self, name, _load(value))
        self._rows = (None, None)
        vars(self).pop(_FIT, None)
        return self


def _dump(value: Any) -> Any:
    if isinstance(value, _Spline):
        return {"x": value.x, "y": value.y, "tail_span": value.args[2]}
    return type(value)(map(_dump, value)) if isinstance(value, (list, tuple)) else value


def _load(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _Spline(**value)
    return type(value)(map(_load, value)) if isinstance(value, (list, tuple)) else value
