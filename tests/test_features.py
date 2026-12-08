"""Tests of forecast timing, publication times and lags, on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.features import (
    forecast_hours,
    lagged_consumption,
    load_level,
    market_day,
    model_features,
    published_at,
    same_clock_hour_before,
)

ISSUE_DAYS_BEFORE, ISSUE_HOUR_UTC = 1, 12
BENCHMARK_DAYS = [7, 2]
LEVEL_DAYS = (8, 2)


def utc(time: str) -> pd.Timestamp:
    return pd.Timestamp(time, tz="UTC")


def hourly_table(start: str, end: str, seed: int = 0) -> pd.DataFrame:
    """An hourly table with the columns of data/interim/hourly.parquet."""
    timestamps = pd.date_range(start, end, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    columns = [
        "consumption_mw",
        "price_eur_mwh",
        "wind_forecast_mw",
        "wind_mw",
        "national_weighted_temperature_c",
    ]
    values = {column: rng.uniform(0, 100, len(timestamps)) for column in columns}
    return pd.DataFrame({"timestamp": timestamps, **values})


def test_winter_market_day_runs_from_23_utc_and_is_issued_at_noon_the_day_before():
    hours = forecast_hours([pd.Timestamp("2025-01-15")], 1, 12)
    assert len(hours) == 24
    assert hours["timestamp"].iloc[0] == utc("2025-01-14 23:00")
    assert hours["timestamp"].iloc[-1] == utc("2025-01-15 22:00")
    assert (hours["issue_time"] == utc("2025-01-14 12:00")).all()


def test_summer_market_day_runs_from_22_utc():
    hours = forecast_hours([pd.Timestamp("2025-07-15")], 1, 12)
    assert hours["timestamp"].iloc[0] == utc("2025-07-14 22:00")
    # In Finnish time every market day starts at 01:00.
    local = hours["timestamp"].iloc[0].tz_convert("Europe/Helsinki")
    assert local.hour == 1


@pytest.mark.parametrize(("day", "hours"), [("2025-03-30", 23), ("2025-10-26", 25)])
def test_market_days_at_dst_changes_have_23_or_25_hours(day, hours):
    assert len(forecast_hours([pd.Timestamp(day)], 1, 12)) == hours


def test_consecutive_market_days_cover_every_hour_once():
    days = list(pd.date_range("2025-03-28", "2025-04-01"))
    timestamps = forecast_hours(days, 1, 12)["timestamp"]
    expected = pd.date_range(timestamps.iloc[0], timestamps.iloc[-1], freq="h")
    assert list(timestamps) == list(expected)
    assert list(market_day(timestamps).unique()) == days


def test_prices_of_the_market_day_are_published_before_the_issue_time():
    days = [pd.Timestamp("2025-01-15"), pd.Timestamp("2025-07-15")]
    hours = forecast_hours(days, ISSUE_DAYS_BEFORE, ISSUE_HOUR_UTC)
    published = published_at(hours)
    assert (published["price_eur_mwh"] <= hours["issue_time"]).all()
    # 12:45 CET is 11:45 UTC in winter and 10:45 UTC in summer.
    assert set(published["price_eur_mwh"]) == {
        utc("2025-01-14 11:45"),
        utc("2025-07-14 10:45"),
    }


def test_wind_forecast_of_the_last_market_hour_is_published_after_the_issue_time():
    # The last hour of market day D is 00:00 to 01:00 on D+1 in Finnish time,
    # whose wind forecast is published at 10:00 UTC on D.
    hours = forecast_hours([pd.Timestamp("2025-01-15")], 1, 12)
    published = published_at(hours)["wind_forecast_mw"]
    assert (published.iloc[:-1] == utc("2025-01-14 10:00")).all()
    assert published.iloc[-1] == utc("2025-01-15 10:00")


def test_whole_day_lag_is_168_utc_hours_within_one_time_zone():
    timestamps = pd.Series([utc("2025-01-15 10:00")])
    assert same_clock_hour_before(timestamps, 7).iloc[0] == utc("2025-01-08 10:00")


def test_whole_day_lag_keeps_the_finnish_clock_hour_across_a_dst_change():
    # 15:00 Finnish summer time on 2 April 2025 is 15:00 winter time a week
    # earlier, which is 167 UTC hours back.
    timestamps = pd.Series([utc("2025-04-02 12:00")])
    assert same_clock_hour_before(timestamps, 7).iloc[0] == utc("2025-03-26 13:00")


def test_whole_day_lag_to_a_missing_clock_hour_uses_the_next_hour():
    # 03:00 Finnish time on 6 April; 03:00 did not exist on 30 March, so the
    # lag uses 04:00, which is 01:00 UTC.
    timestamps = pd.Series([utc("2025-04-06 00:00")])
    assert same_clock_hour_before(timestamps, 7).iloc[0] == utc("2025-03-30 01:00")


def test_whole_day_lag_to_a_repeated_clock_hour_uses_the_first():
    # 03:00 Finnish time on 2 November; 03:00 occurred twice on 26 October,
    # first in summer time at 00:00 UTC.
    timestamps = pd.Series([utc("2025-11-02 01:00")])
    assert same_clock_hour_before(timestamps, 7).iloc[0] == utc("2025-10-26 00:00")


def test_lagged_consumption_is_missing_where_the_load_is_missing():
    table = hourly_table("2025-01-01 00:00", "2025-01-03 23:00")
    table.loc[table["timestamp"] == utc("2025-01-01 05:00"), "consumption_mw"] = np.nan
    hours = forecast_hours([pd.Timestamp("2025-01-03")], 1, 12)
    lagged_hours = [utc("2025-01-03 05:00"), utc("2025-01-03 06:00")]
    hours = hours[hours["timestamp"].isin(lagged_hours)]
    lagged = lagged_consumption(table, hours, 2)
    assert np.isnan(lagged[0])
    assert (
        lagged[1]
        == table.set_index("timestamp").loc[utc("2025-01-01 06:00"), "consumption_mw"]
    )


def test_lag_of_one_day_is_refused_because_day_before_is_not_complete():
    table = hourly_table("2025-01-01 00:00", "2025-01-03 23:00")
    hours = forecast_hours([pd.Timestamp("2025-01-03")], 1, 12)
    with pytest.raises(ValueError, match="not known at the issue time"):
        lagged_consumption(table, hours, 1)


def change_unpublished(table: pd.DataFrame, issue_time: pd.Timestamp) -> pd.DataFrame:
    """Change every value not yet published at `issue_time`. Columns without a
    publication time are changed everywhere."""
    changed = table.copy()
    published = published_at(table)
    for column in table.columns.drop("timestamp"):
        if column in published:
            late = published[column] > issue_time
        else:
            late = pd.Series(True, index=table.index)
        changed.loc[late, column] = changed.loc[late, column] + 1000.0
    return changed


@pytest.mark.parametrize(
    "day", ["2025-01-15", "2025-03-30", "2025-04-02", "2025-10-26", "2025-10-29"]
)
def test_features_use_only_data_published_by_the_issue_time(day):
    table = hourly_table("2025-01-01 00:00", "2025-11-10 00:00")
    hours = forecast_hours([pd.Timestamp(day)], ISSUE_DAYS_BEFORE, ISSUE_HOUR_UTC)
    issue_time = hours["issue_time"].iloc[0]
    changed = change_unpublished(table, issue_time)
    # The change must reach the load of the day before, or the test would
    # pass without checking anything.
    day_before = table["timestamp"] == issue_time
    assert (
        changed.loc[day_before, "consumption_mw"]
        != table.loc[day_before, "consumption_mw"]
    ).all()

    before = model_features(table, hours, BENCHMARK_DAYS)
    after = model_features(changed, hours, BENCHMARK_DAYS)
    assert not before.isna().any().any()
    pd.testing.assert_frame_equal(before, after)
    for days in BENCHMARK_DAYS:
        np.testing.assert_array_equal(
            lagged_consumption(table, hours, days),
            lagged_consumption(changed, hours, days),
        )


def test_load_level_is_the_mean_over_market_days_d8_to_d2_across_a_dst_change():
    # The load of each hour is the day of the month of its market day. The
    # window of 1 November 2025 is 24 to 30 October, where the 26th has 25
    # hours, so the level is weighted by the hours of each day.
    table = hourly_table("2025-10-15 00:00", "2025-11-02 00:00")
    table["consumption_mw"] = market_day(table["timestamp"]).dt.day.astype(float)
    hours = forecast_hours([pd.Timestamp("2025-11-01")], 1, 12)
    level = load_level(table, hours, *LEVEL_DAYS)
    days = np.arange(24, 31)
    day_hours = np.where(days == 26, 25, 24)
    assert np.allclose(level, (days * day_hours).sum() / day_hours.sum())


def test_load_level_is_the_mean_of_the_hours_with_load():
    table = hourly_table("2025-01-01 00:00", "2025-01-20 00:00")
    table["consumption_mw"] = 10.0
    # A whole missing day in the window of 15 January (7 to 13 January).
    day = market_day(table["timestamp"])
    table.loc[day == pd.Timestamp("2025-01-10"), "consumption_mw"] = np.nan
    table.loc[day == pd.Timestamp("2025-01-11"), "consumption_mw"] = 40.0
    hours = forecast_hours([pd.Timestamp("2025-01-15")], 1, 12)
    level = load_level(table, hours, *LEVEL_DAYS)
    # Six days with load, one of them at 40 MW.
    assert np.allclose(level, (5 * 10 + 40) / 6)


def test_load_level_window_ending_at_the_day_before_is_refused():
    table = hourly_table("2025-01-01 00:00", "2025-01-20 00:00")
    hours = forecast_hours([pd.Timestamp("2025-01-15")], 1, 12)
    with pytest.raises(ValueError, match="not known at the issue time"):
        load_level(table, hours, 8, 1)


def test_day_mean_price_is_the_mean_over_the_25_hours_of_the_market_day():
    table = hourly_table("2025-10-01 00:00", "2025-10-30 00:00")
    hours = forecast_hours([pd.Timestamp("2025-10-26")], 1, 12)
    features = model_features(table, hours, BENCHMARK_DAYS)
    prices = table.set_index("timestamp").loc[hours["timestamp"], "price_eur_mwh"]
    assert len(hours) == 25
    assert np.allclose(features["day_mean_price_eur_mwh"], prices.mean())
    np.testing.assert_array_equal(features["price_eur_mwh"], prices.to_numpy())


def test_calendar_features_use_finnish_clock_time():
    # Market day Friday 6 December 2024 (Independence Day) starts at 01:00
    # Finnish time; its last hour is 00:00 on Saturday the 7th.
    table = hourly_table("2024-11-20 00:00", "2024-12-10 00:00")
    hours = forecast_hours([pd.Timestamp("2024-12-06")], 1, 12)
    features = model_features(table, hours, BENCHMARK_DAYS)
    assert list(features["hour"]) == [*range(1, 24), 0]
    assert list(features["weekday"]) == [4] * 23 + [5]
    assert list(features["holiday"]) == [1] * 23 + [0]
