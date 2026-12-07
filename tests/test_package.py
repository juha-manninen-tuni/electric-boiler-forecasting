import importlib

import pytest

SUBPACKAGES = ["data", "features", "models", "evaluation", "plotting"]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    importlib.import_module(f"boiler_forecast.{name}")
