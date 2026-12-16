"""Tests of the quarter-hourly table on small synthetic sources."""

import datetime

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.quarter_hourly import (
    build_quarter_hourly_table,
    gap_report,
    mask_short_quarters,
    quarter_mean,
    repeat_in_quarters,
    unusual_local_days,
)


def table(column: str, start: str, periods: int, freq: str, values) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    return pd.DataFrame({"timestamp": timestamps, column: values})


def test_sources_are_aligned_on_the_boiler_quarters():
    boiler = table("consumption_mw", "2025-01-01 00:00", 30, "min", [100.0] * 30)
    # Hourly prices, as before 1 October 2025; the hour before the boiler data
    # is dropped.
    prices = table("price_eur_mwh", "2024-12-31 23:00", 2, "h", [7.0, 8.0])
    prices["resolution_min"] = 60
    wind_forecast = table("wind_forecast_mw", "2025-01-01 00:00", 2, "15min", 1000.0)
    wind = table("wind_mw", "2025-01-01 00:00", 1, "15min", 900.0)  # first only
    temperature = table(
        "national_weighted_temperature_c", "2025-01-01 00:00", 1, "h", -5.0
    )

    quarters = build_quarter_hourly_table(
        boiler, prices, wind_forecast, wind, temperature
    )

    assert list(quarters["timestamp"]) == list(
        pd.date_range("2025-01-01 00:00", periods=2, freq="15min", tz="UTC")
    )
    assert list(quarters["consumption_mw"]) == [100.0, 100.0]
    assert list(quarters["price_eur_mwh"]) == [8.0, 8.0]
    assert list(quarters["wind_forecast_mw"]) == [1000.0, 1000.0]
    assert quarters["wind_mw"].iloc[0] == 900.0
    assert np.isnan(quarters["wind_mw"].iloc[1])
    assert list(quarters["national_weighted_temperature_c"]) == [-5.0, -5.0]


def test_hourly_prices_are_repeated_in_their_quarters_and_15_minute_prices_kept(
    capsys,
):
    # The last hourly market time unit and the first two 15-minute ones, as on
    # market days 30 September and 1 October 2025.
    prices = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2025-09-30 21:00", "2025-09-30 22:00", "2025-09-30 22:15"],
                utc=True,
            ),
            "price_eur_mwh": [50.0, 10.0, 20.0],
            "resolution_min": [60, 15, 15],
        }
    )
    quarters = repeat_in_quarters(prices, "price")
    assert list(quarters["timestamp"]) == list(
        pd.date_range("2025-09-30 21:00", periods=6, freq="15min", tz="UTC")
    )
    assert list(quarters["price_eur_mwh"]) == [50.0] * 4 + [10.0, 20.0]
    assert "resolution_min" not in quarters
    assert "1 hourly price values repeated" in capsys.readouterr().out


def test_gap_report_counts_gaps_and_finds_the_longest():
    values = [1.0, np.nan, 2.0, np.nan, np.nan, np.nan, 3.0]
    quarters = table("x", "2025-01-01 00:00", 7, "15min", values)
    report = gap_report(quarters, ["x"]).loc["x"]
    assert report["missing_quarters"] == 4
    assert report["gaps"] == 2
    assert report["longest_gap_quarters"] == 3
    assert report["longest_gap_start"] == pd.Timestamp("2025-01-01 00:45", tz="UTC")


@pytest.mark.parametrize(
    ("start", "end", "day", "quarters"),
    [
        ("2025-03-28 12:00", "2025-04-01 12:00", datetime.date(2025, 3, 30), 92),
        ("2025-10-24 12:00", "2025-10-28 12:00", datetime.date(2025, 10, 26), 100),
    ],
)
def test_only_dst_days_have_other_than_96_local_quarters(start, end, day, quarters):
    timestamps = pd.Series(pd.date_range(start, end, freq="15min", tz="UTC"))
    assert unusual_local_days(timestamps).to_dict() == {day: quarters}


def test_irregular_timestamps_raise():
    starts = ["2025-01-01 00:00", "2025-01-01 00:30"]
    timestamps = pd.Series(pd.to_datetime(starts, utc=True))
    with pytest.raises(ValueError, match="regular"):
        unusual_local_days(timestamps)


def series(starts: list[str], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"timestamp": pd.to_datetime(starts, utc=True), "consumption_mw": values}
    )


def test_minutes_are_averaged_to_the_quarter_they_start_in():
    starts = pd.date_range("2025-10-01 00:00", periods=17, freq="min")
    data = series(list(starts.astype(str)), [1.0] * 15 + [4.0, 6.0])
    quarters = quarter_mean(data, "consumption_mw")
    assert list(quarters["timestamp"]) == [
        pd.Timestamp("2025-10-01 00:00", tz="UTC"),
        pd.Timestamp("2025-10-01 00:15", tz="UTC"),
    ]
    assert list(quarters["consumption_mw"]) == [1.0, 5.0]
    assert list(quarters["consumption_mw_count"]) == [15, 2]


def test_quarters_without_values_stay_missing_and_partial_quarters_are_counted():
    starts = ["2025-01-01 00:00", "2025-01-01 00:05", "2025-01-01 00:30"]
    data = series(starts, [2, 4, 8])
    quarters = quarter_mean(data, "consumption_mw")
    assert len(quarters) == 3
    assert quarters["consumption_mw"].iloc[0] == 3
    assert np.isnan(quarters["consumption_mw"].iloc[1])
    assert list(quarters["consumption_mw_count"]) == [2, 0, 1]


def test_seconds_offset_values_count_in_the_quarter_they_start_in():
    data = series(["2025-03-14 05:59:54", "2025-03-14 06:00:54"], [70.0, 65.0])
    quarters = quarter_mean(data, "consumption_mw")
    assert list(quarters["timestamp"]) == [
        pd.Timestamp("2025-03-14 05:45", tz="UTC"),
        pd.Timestamp("2025-03-14 06:00", tz="UTC"),
    ]
    assert list(quarters["consumption_mw"]) == [70.0, 65.0]


def test_quarters_are_utc_across_a_dst_change():
    # Finnish clocks jump from 03:00 to 04:00 at 01:00 UTC on 30 March 2025.
    starts = ["2025-03-30 00:45", "2025-03-30 01:00", "2025-03-30 01:15"]
    data = series(starts, [1, 2, 3])
    quarters = quarter_mean(data, "consumption_mw")
    assert list(quarters["timestamp"]) == list(
        pd.date_range("2025-03-30 00:45", periods=3, freq="15min", tz="UTC")
    )


def test_two_values_in_the_same_minute_count_as_one_minute_with_their_mean():
    data = series(["2025-03-14 05:00:15", "2025-03-14 05:00:45"], [10.0, 20.0])
    quarters = quarter_mean(data, "consumption_mw")
    assert list(quarters["consumption_mw"]) == [15.0]
    assert list(quarters["consumption_mw_count"]) == [1]


def test_duplicated_minutes_do_not_get_extra_weight():
    # 15 minutes of 0 MW, and a second copy of the first four minutes at 120 MW
    # a few seconds later. Each copied minute averages to 60 MW, so the quarter
    # is 4 * 60 / 15 = 16 MW; weighting all 19 values equally would give
    # 25.3 MW.
    starts = list(pd.date_range("2025-03-14 05:00", periods=15, freq="min"))
    starts += list(pd.date_range("2025-03-14 05:00:06", periods=4, freq="min"))
    data = pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(starts).tz_localize("UTC"),
            "consumption_mw": [0.0] * 15 + [120.0] * 4,
        }
    )
    quarters = quarter_mean(data, "consumption_mw")
    assert quarters["consumption_mw"].iloc[0] == pytest.approx(16.0)
    assert quarters["consumption_mw_count"].iloc[0] == 15


def test_mask_short_quarters_masks_only_quarters_with_too_few_minutes():
    quarters = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4, freq="15min", tz="UTC"),
            "consumption_mw": [100.0, 200.0, 300.0, np.nan],
            "consumption_mw_count": [15, 11, 12, 0],
        }
    )
    masked = mask_short_quarters(quarters, 12)
    assert masked["consumption_mw"].isna().tolist() == [False, True, False, True]
    assert masked["consumption_mw"].iloc[2] == 300.0
    assert quarters["consumption_mw"].iloc[1] == 200.0  # the input is not changed
