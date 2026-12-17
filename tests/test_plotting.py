"""Tests of the thesis names of experiments."""

import pytest

from boiler_forecast.plotting import label


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("lightgbm_with_prices", "LightGBM with prices"),
        ("lasso_without_prices", "LASSO without prices"),
        ("mlp_with_prices_frozen", "MLP with prices, frozen"),
        (
            "lightgbm_with_prices_perfect_temperature",
            "LightGBM with prices, perfect temperature",
        ),
        ("ols_without_prices", "OLS without prices"),
        ("price_rank_benchmark", "Price rank benchmark"),
        ("same_time_last_week", "Same time last week"),
    ],
)
def test_label_is_the_thesis_name(name, expected):
    assert label(name) == expected
