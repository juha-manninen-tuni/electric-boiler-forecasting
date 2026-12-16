"""Tests of the training quarters and the price-rank benchmark, on synthetic
data."""

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.models import price_rank_benchmark, training_quarters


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
