"""Tests of the hourly aggregation on small synthetic series."""

import numpy as np
import pandas as pd

from boiler_forecast.data.resample import hourly_mean


def series(starts: list[str], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"timestamp": pd.to_datetime(starts, utc=True), "price_eur_mwh": values}
    )


def test_15_minute_values_are_averaged_to_the_hour_they_start_in():
    data = series(
        ["2025-10-01 00:00", "2025-10-01 00:15", "2025-10-01 00:30", "2025-10-01 00:45"]
        + ["2025-10-01 01:00"],
        [1.0, 2.0, 3.0, 6.0, 10.0],
    )
    hourly = hourly_mean(data, "price_eur_mwh")
    assert list(hourly["timestamp"]) == [
        pd.Timestamp("2025-10-01 00:00", tz="UTC"),
        pd.Timestamp("2025-10-01 01:00", tz="UTC"),
    ]
    assert list(hourly["price_eur_mwh"]) == [3.0, 10.0]
    assert list(hourly["price_eur_mwh_count"]) == [4, 1]


def test_hours_without_values_stay_missing_and_partial_hours_are_counted():
    starts = ["2025-01-01 00:00", "2025-01-01 00:30", "2025-01-01 02:00"]
    data = series(starts, [2, 4, 8])
    hourly = hourly_mean(data, "price_eur_mwh")
    assert len(hourly) == 3
    assert hourly["price_eur_mwh"].iloc[0] == 3
    assert np.isnan(hourly["price_eur_mwh"].iloc[1])
    assert list(hourly["price_eur_mwh_count"]) == [2, 0, 1]


def test_seconds_offset_values_count_in_the_hour_they_start_in():
    data = series(["2025-03-14 05:59:54", "2025-03-14 06:00:54"], [70.0, 65.0])
    hourly = hourly_mean(data, "price_eur_mwh")
    assert list(hourly["price_eur_mwh"]) == [70.0, 65.0]


def test_hours_are_utc_across_a_dst_change():
    # Finnish clocks jump from 03:00 to 04:00 at 01:00 UTC on 30 March 2025.
    starts = ["2025-03-30 00:00", "2025-03-30 01:00", "2025-03-30 02:00"]
    data = series(starts, [1, 2, 3])
    hourly = hourly_mean(data, "price_eur_mwh")
    assert list(hourly["timestamp"]) == list(
        pd.date_range("2025-03-30 00:00", periods=3, freq="h", tz="UTC")
    )
