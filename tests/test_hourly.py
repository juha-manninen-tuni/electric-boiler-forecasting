"""Tests of the hourly table on small synthetic sources."""

import datetime

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.hourly import (
    build_hourly_table,
    gap_report,
    hourly_mean,
    mask_short_hours,
    unusual_local_days,
)


def table(column: str, start: str, periods: int, freq: str, values) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    return pd.DataFrame({"timestamp": timestamps, column: values})


def test_sources_are_aligned_on_the_boiler_hours():
    boiler = table("consumption_mw", "2025-01-01 00:00", 120, "min", [100.0] * 120)
    prices = table("price_eur_mwh", "2024-12-31 23:00", 12, "15min", range(12))
    wind_forecast = table("wind_forecast_mw", "2025-01-01 00:00", 8, "15min", 1000.0)
    wind = table("wind_mw", "2025-01-01 00:00", 4, "15min", 900.0)  # first hour only
    temperature = table(
        "national_weighted_temperature_c", "2025-01-01 01:00", 1, "h", -5.0
    )

    hourly = build_hourly_table(boiler, prices, wind_forecast, wind, temperature)

    assert list(hourly["timestamp"]) == list(
        pd.date_range("2025-01-01 00:00", periods=2, freq="h", tz="UTC")
    )
    assert list(hourly["consumption_mw"]) == [100.0, 100.0]
    # Prices 4..7 fall in 00:00 and 8..11 in 01:00; the hour before is dropped.
    assert list(hourly["price_eur_mwh"]) == [5.5, 9.5]
    assert list(hourly["wind_forecast_mw"]) == [1000.0, 1000.0]
    assert hourly["wind_mw"].iloc[0] == 900.0
    assert np.isnan(hourly["wind_mw"].iloc[1])
    assert np.isnan(hourly["national_weighted_temperature_c"].iloc[0])
    assert hourly["national_weighted_temperature_c"].iloc[1] == -5.0


def test_gap_report_counts_gaps_and_finds_the_longest():
    values = [1.0, np.nan, 2.0, np.nan, np.nan, np.nan, 3.0]
    hourly = table("x", "2025-01-01 00:00", 7, "h", values)
    report = gap_report(hourly, ["x"]).loc["x"]
    assert report["missing_hours"] == 4
    assert report["gaps"] == 2
    assert report["longest_gap_hours"] == 3
    assert report["longest_gap_start"] == pd.Timestamp("2025-01-01 03:00", tz="UTC")


@pytest.mark.parametrize(
    ("start", "end", "day", "hours"),
    [
        ("2025-03-28 12:00", "2025-04-01 12:00", datetime.date(2025, 3, 30), 23),
        ("2025-10-24 12:00", "2025-10-28 12:00", datetime.date(2025, 10, 26), 25),
    ],
)
def test_only_dst_days_have_other_than_24_local_hours(start, end, day, hours):
    timestamps = pd.Series(pd.date_range(start, end, freq="h", tz="UTC"))
    assert unusual_local_days(timestamps).to_dict() == {day: hours}


def test_irregular_timestamps_raise():
    starts = ["2025-01-01 00:00", "2025-01-01 02:00"]
    timestamps = pd.Series(pd.to_datetime(starts, utc=True))
    with pytest.raises(ValueError, match="regular"):
        unusual_local_days(timestamps)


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


def test_two_values_in_the_same_minute_count_as_one_minute_with_their_mean():
    data = series(["2025-03-14 05:00:15", "2025-03-14 05:00:45"], [10.0, 20.0])
    hourly = hourly_mean(data, "price_eur_mwh")
    assert list(hourly["price_eur_mwh"]) == [15.0]
    assert list(hourly["price_eur_mwh_count"]) == [1]


def test_duplicated_minutes_do_not_get_extra_weight():
    # 60 minutes of 0 MW, and a second copy of the first four minutes at 120 MW
    # a few seconds later. Each copied minute averages to 60 MW, so the hour is
    # 4 * 60 / 60 = 4 MW; weighting all 64 values equally would give 7.5 MW.
    starts = list(pd.date_range("2025-03-14 05:00", periods=60, freq="min"))
    starts += list(pd.date_range("2025-03-14 05:00:06", periods=4, freq="min"))
    data = pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(starts).tz_localize("UTC"),
            "consumption_mw": [0.0] * 60 + [120.0] * 4,
        }
    )
    hourly = hourly_mean(data, "consumption_mw")
    assert hourly["consumption_mw"].iloc[0] == pytest.approx(4.0)
    assert hourly["consumption_mw_count"].iloc[0] == 60


def test_mask_short_hours_masks_only_hours_with_too_few_minutes():
    hourly = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC"),
            "consumption_mw": [100.0, 200.0, 300.0, np.nan],
            "consumption_mw_count": [60, 44, 45, 0],
        }
    )
    masked = mask_short_hours(hourly, 45)
    assert masked["consumption_mw"].isna().tolist() == [False, True, False, True]
    assert masked["consumption_mw"].iloc[2] == 300.0
    assert hourly["consumption_mw"].iloc[1] == 200.0  # the input is not changed
