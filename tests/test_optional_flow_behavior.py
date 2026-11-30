import importlib

import torchregress as tr
from torchregress.losses import nflows


def test_top_level_import_remains_available_without_using_flow_api() -> None:
    assert hasattr(tr, "losses")
    assert importlib.import_module("torchregress.losses") is not None


def test_create_flow_model_accepts_scalar_hidden_features_and_depth() -> None:
    flow = nflows.create_flow_model(
        n_features=2,
        context_dim=4,
        flow_type="nsf",
        n_transforms=2,
        hidden_features=32,
        n_hidden_layers=3,
    )

    assert flow.base().event_shape[0] == 2
