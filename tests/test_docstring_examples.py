"""Every docstring example runs, every export has one, and every argument is described."""

from __future__ import annotations

import doctest
import importlib
import inspect
import pkgutil
import re

import pytest
import torch

import torchregress

MODULES = sorted(m.name for m in pkgutil.walk_packages(torchregress.__path__, "torchregress."))
PACKAGES = [p for p in torchregress._SUBPACKAGES if p != "experimental"]
RESEARCH = [f"experimental.{name}" for name in torchregress.experimental.__all__]
# Not built by users, or with the constructor of torch's Distribution.
NO_ARGUMENTS = {"IRLSRowStatus", "JointPredictive", "JointRegion"}
OF_TORCH = {"validate_args", "args", "kwargs"}
USUAL = {"self", "y_pred", "target", "mask", "weights"}  # described once, for all losses


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples_run(name: str) -> None:
    module = importlib.import_module(name)  # a reader has none of its names: globs is empty
    result = doctest.testmod(module, globs={}, optionflags=doctest.ELLIPSIS)
    assert result.failed == 0, f"{result.failed} docstring example(s) failed in {name}"


class _AnyOutput(doctest.OutputChecker):
    def check_output(self, want: str, got: str, optionflags: int) -> bool:
        return True


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples_run_under_autocast(name: str) -> None:
    """With the networks in half precision, so with other numbers."""
    runner = doctest.DocTestRunner(_AnyOutput(), verbose=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for test in doctest.DocTestFinder().find(importlib.import_module(name), globs={}):
            runner.run(test)
    assert runner.failures == 0


@pytest.mark.parametrize("package", PACKAGES)
def test_every_export_has_an_example(package: str) -> None:
    module = importlib.import_module(f"torchregress.{package}")
    exports = {name: getattr(module, name) for name in module.__all__}
    missing = [
        name
        for name, obj in exports.items()
        if not inspect.ismodule(obj) and ">>>" not in (inspect.getdoc(obj) or "")
    ]
    assert missing == [], f"exports without a docstring example: {missing}"


@pytest.mark.parametrize("package", [*PACKAGES, *RESEARCH])
def test_every_argument_is_described(package: str) -> None:
    module = importlib.import_module(f"torchregress.{package}")
    missing = []
    for name in module.__all__:
        obj = getattr(module, name)
        if not callable(obj) or name in NO_ARGUMENTS:
            continue
        doc = inspect.getdoc(obj) or ""
        listed = re.findall(r"^(?:Args|Attributes):\n(.*?)(?=^\S|\Z)", doc, re.S | re.M)
        if hasattr(obj, "_fields") or hasattr(obj, "__dataclass_fields__"):
            listed.append(inspect.getsource(obj))  # a result: a docstring under each field
        for argument in inspect.signature(obj).parameters:
            entry = rf"^ +(?:\w+, )*{argument}(?:, \w+)*:.*\S|^ +{argument}: .*\n +\"\"\""
            if argument not in OF_TORCH and not re.search(entry, "\n".join(listed), re.M):
                missing.append(f"{name}({argument})")
        if hasattr(obj, "proper"):  # a loss: what the call takes next to the usual four
            call = inspect.signature(obj.forward).parameters
            missing += [f"{name}()(..., {a})" for a in call if a not in USUAL and a not in doc]
    assert missing == []
