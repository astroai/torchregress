"""Settings that every test starts with."""

import os

import pytest
from torch.distributions import Distribution

import torchregress._zuko  # noqa: F401  (before a test imports zuko, which switches checks off)

# TORCHREGRESS_TEST_CHECKS=off runs all tests without torch's checks, as after `import zuko`.
CHECKS = os.environ.get("TORCHREGRESS_TEST_CHECKS", "on") == "on"


@pytest.fixture(autouse=True)
def _checks_of_torch():
    """Whether distributions check their parameters and values: by default, as in torch. The first
    ``torch.compile`` switches that off for the whole process."""
    Distribution.set_default_validate_args(CHECKS)


@pytest.fixture
def no_checks(_checks_of_torch):
    """What ``vmap`` asks for, and what ``torch.compile`` does."""
    Distribution.set_default_validate_args(False)


@pytest.fixture(autouse=True)
def _disable_matplotlib_latex():
    """CI runners often lack a TeX install; avoid cross-test usetex leakage."""
    import matplotlib.pyplot as plt

    previous = plt.rcParams["text.usetex"]
    plt.rcParams["text.usetex"] = False
    yield
    plt.rcParams["text.usetex"] = previous
