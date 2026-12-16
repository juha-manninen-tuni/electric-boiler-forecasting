"""Tests of the training quarters, LightGBM and the price-rank benchmark, on
synthetic data."""

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.models import (
    lightgbm_forecast,
    price_rank_benchmark,
    training_quarters,
)

LIGHTGBM = {"seed": 0, "deterministic": True, "num_threads": 1, "objective": "l1"}


def test_training_quarters_need_a_training_day_and_enough_minutes():
    days = pd.to_datetime(["2025-01-01"] * 3 + ["2025-01-02"])
    quarters = pd.DataFrame(
        {
            "market_day": days,
            "actual_mw": [1.0, np.nan, 1.0, 1.0],
            "actual_minutes": [15, 0, 11, 15],
        }
    )
    keep = training_quarters(quarters, [pd.Timestamp("2025-01-01")], 12)
    assert list(keep) == [True, False, False, False]


def rank_day(day: str, ranks: list[float], load: list[float] | None = None):
    """One market day of quarters with price ranks and, for training, load."""
    frame = pd.DataFrame({"market_day": pd.Timestamp(day), "price_rank": ranks})
    if load is not None:
        frame["actual_mw"] = load
    return frame


def test_price_rank_benchmark_puts_the_level_in_the_cheap_half_of_a_100_quarter_day():
    # Two training days of 96 quarters: the boilers run at 2 x the day's mean
    # in the 48 cheapest quarters and are off in the others.
    ranks = list(range(1, 97))
    load = [100.0 if r <= 48 else 0.0 for r in ranks]
    train = pd.concat(
        [rank_day("2025-01-01", ranks, load), rank_day("2025-01-02", ranks, load)]
    )
    # The 100-quarter day: ranks 1 to 50 are the cheaper half.
    forecast = rank_day("2025-10-26", list(range(1, 101)))
    level = np.full(100, 30.0)
    result = price_rank_benchmark(train, forecast, level, n_bins=2)
    assert list(result) == [60.0] * 50 + [0.0] * 50


def test_price_rank_benchmark_fills_every_bin_from_hourly_prices_with_24_bins():
    # A training day with one price per hour: four quarters share each rank.
    ranks = [4 * h + 2.5 for h in range(24) for _ in range(4)]
    load = [float(h) for h in range(24) for _ in range(4)]
    train = rank_day("2025-09-01", ranks, load)
    forecast = rank_day("2025-10-01", list(range(1, 97)))
    result = price_rank_benchmark(train, forecast, np.ones(96), n_bins=24)
    # Bin b holds hour b, whose load ratio is b / 11.5 (the day's mean load).
    expected = [h / 11.5 for h in range(24) for _ in range(4)]
    assert np.allclose(result, expected)


def test_price_rank_benchmark_refuses_bins_without_training_data():
    ranks = [4 * h + 2.5 for h in range(24) for _ in range(4)]
    train = rank_day("2025-09-01", ranks, [1.0] * 96)
    forecast = rank_day("2025-10-01", list(range(1, 97)))
    with pytest.raises(ValueError, match="no training data"):
        price_rank_benchmark(train, forecast, np.ones(96), n_bins=96)


def lightgbm_data(rows: int, seed: int) -> pd.DataFrame:
    """Load that is on (100 MW) when the price is low and off otherwise."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({"hour": rng.integers(0, 24, rows)})
    data["price_eur_mwh"] = rng.uniform(-10, 200, rows)
    data["actual_mw"] = np.where(data["price_eur_mwh"] < 50, 100.0, 0.0)
    return data


def test_lightgbm_gives_the_same_forecast_for_the_same_input():
    train, forecast = lightgbm_data(2000, seed=0), lightgbm_data(200, seed=1)
    columns = ["hour", "price_eur_mwh"]
    first = lightgbm_forecast(train, forecast, columns, LIGHTGBM)
    second = lightgbm_forecast(train, forecast, columns, LIGHTGBM)
    np.testing.assert_array_equal(first, second)


def test_lightgbm_tree_settings_reach_the_model():
    train, forecast = lightgbm_data(2000, seed=0), lightgbm_data(200, seed=1)
    columns = ["hour", "price_eur_mwh"]
    default = lightgbm_forecast(train, forecast, columns, LIGHTGBM)
    smaller_trees = {"num_leaves": 15, "learning_rate": 0.05, "num_iterations": 400}
    other = lightgbm_forecast(train, forecast, columns, {**LIGHTGBM, **smaller_trees})
    assert not np.array_equal(default, other)


def test_lightgbm_l1_objective_forecasts_the_median_not_the_mean():
    # One training quarter in ten has a spike of 1000 MW instead of its on or
    # off load. The median ignores the spikes; the mean (L2) is pulled up.
    train, forecast = lightgbm_data(2000, seed=0), lightgbm_data(200, seed=1)
    train.loc[train.index % 10 == 0, "actual_mw"] = 1000.0
    columns = ["hour", "price_eur_mwh"]
    l1 = lightgbm_forecast(train, forecast, columns, LIGHTGBM)
    l2 = lightgbm_forecast(train, forecast, columns, {**LIGHTGBM, "objective": "l2"})
    on_or_off = np.isclose(l1, 100, atol=1) | np.isclose(l1, 0, atol=1)
    assert on_or_off.mean() > 0.9
    assert l2.mean() > l1.mean() + 50
