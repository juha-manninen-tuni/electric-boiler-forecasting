"""Tests of forecast timing, publication times and lags, on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.features import (
    forecast_quarters,
    lagged_consumption,
    load_level,
    market_day,
    market_day_quarters,
    model_features,
    price_rank,
    published_at,
    same_clock_time_before,
)

ISSUE_DAYS_BEFORE, ISSUE_HOUR_UTC = 1, 12
BENCHMARK_DAYS = [7, 2]
LEVEL_DAYS = (8, 2)


def utc(time: str) -> pd.Timestamp:
    return pd.Timestamp(time, tz="UTC")


def quarter_table(start: str, end: str, seed: int = 0) -> pd.DataFrame:
    """A quarter-hourly table with the columns of
    data/interim/quarter_hourly.parquet."""
    timestamps = pd.date_range(start, end, freq="15min", tz="UTC")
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
    quarters = forecast_quarters([pd.Timestamp("2025-01-15")], 1, 12)
    assert len(quarters) == 96
    assert quarters["timestamp"].iloc[0] == utc("2025-01-14 23:00")
    assert quarters["timestamp"].iloc[-1] == utc("2025-01-15 22:45")
    assert (quarters["issue_time"] == utc("2025-01-14 12:00")).all()


def test_summer_market_day_runs_from_22_utc():
    quarters = forecast_quarters([pd.Timestamp("2025-07-15")], 1, 12)
    assert quarters["timestamp"].iloc[0] == utc("2025-07-14 22:00")
    # In Finnish time every market day starts at 01:00.
    local = quarters["timestamp"].iloc[0].tz_convert("Europe/Helsinki")
    assert local.hour == 1


@pytest.mark.parametrize(("day", "quarters"), [("2025-03-30", 92), ("2025-10-26", 100)])
def test_market_days_at_dst_changes_have_92_or_100_quarters(day, quarters):
    assert len(forecast_quarters([pd.Timestamp(day)], 1, 12)) == quarters


def test_consecutive_market_days_cover_every_quarter_once():
    days = list(pd.date_range("2025-03-28", "2025-04-01"))
    timestamps = forecast_quarters(days, 1, 12)["timestamp"]
    expected = pd.date_range(timestamps.iloc[0], timestamps.iloc[-1], freq="15min")
    assert list(timestamps) == list(expected)
    assert list(market_day(timestamps).unique()) == days


def test_prices_of_the_market_day_are_published_before_the_issue_time():
    days = [pd.Timestamp("2025-01-15"), pd.Timestamp("2025-07-15")]
    quarters = forecast_quarters(days, ISSUE_DAYS_BEFORE, ISSUE_HOUR_UTC)
    published = published_at(quarters)
    assert (published["price_eur_mwh"] <= quarters["issue_time"]).all()
    # 12:45 CET is 11:45 UTC in winter and 10:45 UTC in summer.
    assert set(published["price_eur_mwh"]) == {
        utc("2025-01-14 11:45"),
        utc("2025-07-14 10:45"),
    }


def test_wind_forecast_of_the_last_market_hour_is_published_after_the_issue_time():
    # The last hour of market day D, its last four quarters, is 00:00 to 01:00
    # on D+1 in Finnish time, whose wind forecast is published at 10:00 UTC on
    # D.
    quarters = forecast_quarters([pd.Timestamp("2025-01-15")], 1, 12)
    published = published_at(quarters)["wind_forecast_mw"]
    assert (published.iloc[:-4] == utc("2025-01-14 10:00")).all()
    assert (published.iloc[-4:] == utc("2025-01-15 10:00")).all()


def test_load_of_a_quarter_is_published_at_its_end():
    timestamps = pd.Series([utc("2025-01-14 11:45"), utc("2025-01-14 12:00")])
    published = published_at(pd.DataFrame({"timestamp": timestamps}))
    assert list(published["consumption_mw"]) == [
        utc("2025-01-14 12:00"),
        utc("2025-01-14 12:15"),
    ]


def test_whole_day_lag_is_168_utc_hours_within_one_time_zone():
    timestamps = pd.Series([utc("2025-01-15 10:15")])
    assert same_clock_time_before(timestamps, 7).iloc[0] == utc("2025-01-08 10:15")


def test_whole_day_lag_keeps_the_finnish_clock_time_across_a_dst_change():
    # 15:00 Finnish summer time on 2 April 2025 is 15:00 winter time a week
    # earlier, which is 167 UTC hours back.
    timestamps = pd.Series([utc("2025-04-02 12:00")])
    assert same_clock_time_before(timestamps, 7).iloc[0] == utc("2025-03-26 13:00")


@pytest.mark.parametrize(
    ("forecast", "lagged"),
    [
        ("2025-04-06 00:00", "2025-03-30 01:00"),
        ("2025-04-06 00:15", "2025-03-30 01:15"),
        ("2025-04-06 00:45", "2025-03-30 01:45"),
    ],
)
def test_whole_day_lag_to_a_missing_clock_time_uses_the_same_quarter_an_hour_later(
    forecast, lagged
):
    # 03:00 to 03:45 Finnish time on 6 April; 03:00 to 04:00 did not exist on
    # 30 March, so 03:15 uses 04:15, which is 01:15 UTC.
    timestamps = pd.Series([utc(forecast)])
    assert same_clock_time_before(timestamps, 7).iloc[0] == utc(lagged)


@pytest.mark.parametrize(
    ("forecast", "lagged"),
    [
        ("2025-11-02 01:00", "2025-10-26 00:00"),
        ("2025-11-02 01:30", "2025-10-26 00:30"),
    ],
)
def test_whole_day_lag_to_a_repeated_clock_time_uses_the_first(forecast, lagged):
    # 03:00 and 03:30 Finnish time on 2 November; 03:00 to 04:00 occurred
    # twice on 26 October, first in summer time from 00:00 UTC.
    timestamps = pd.Series([utc(forecast)])
    assert same_clock_time_before(timestamps, 7).iloc[0] == utc(lagged)


def test_lagged_consumption_is_missing_where_the_load_is_missing():
    table = quarter_table("2025-01-01 00:00", "2025-01-03 23:45")
    table.loc[table["timestamp"] == utc("2025-01-01 05:00"), "consumption_mw"] = np.nan
    quarters = forecast_quarters([pd.Timestamp("2025-01-03")], 1, 12)
    lagged_quarters = [utc("2025-01-03 05:00"), utc("2025-01-03 05:15")]
    quarters = quarters[quarters["timestamp"].isin(lagged_quarters)]
    lagged = lagged_consumption(table, quarters, 2)
    assert np.isnan(lagged[0])
    assert (
        lagged[1]
        == table.set_index("timestamp").loc[utc("2025-01-01 05:15"), "consumption_mw"]
    )


def test_lag_of_one_day_is_refused_because_day_before_is_not_complete():
    table = quarter_table("2025-01-01 00:00", "2025-01-03 23:45")
    quarters = forecast_quarters([pd.Timestamp("2025-01-03")], 1, 12)
    with pytest.raises(ValueError, match="not known at the issue time"):
        lagged_consumption(table, quarters, 1)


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
    table = quarter_table("2025-01-01 00:00", "2025-11-10 00:00")
    quarters = forecast_quarters([pd.Timestamp(day)], ISSUE_DAYS_BEFORE, ISSUE_HOUR_UTC)
    issue_time = quarters["issue_time"].iloc[0]
    changed = change_unpublished(table, issue_time)
    # The change must reach the load of the day before, or the test would
    # pass without checking anything.
    day_before = table["timestamp"] == issue_time
    assert (
        changed.loc[day_before, "consumption_mw"]
        != table.loc[day_before, "consumption_mw"]
    ).all()

    before = model_features(table, quarters, BENCHMARK_DAYS)
    after = model_features(changed, quarters, BENCHMARK_DAYS)
    assert not before.isna().any().any()
    pd.testing.assert_frame_equal(before, after)
    for days in BENCHMARK_DAYS:
        np.testing.assert_array_equal(
            lagged_consumption(table, quarters, days),
            lagged_consumption(changed, quarters, days),
        )


def test_load_level_is_the_mean_over_market_days_d8_to_d2_across_a_dst_change():
    # The load of each quarter is the day of the month of its market day. The
    # window of 1 November 2025 is 24 to 30 October, where the 26th has 100
    # quarters, so the level is weighted by the quarters of each day.
    table = quarter_table("2025-10-15 00:00", "2025-11-02 00:00")
    table["consumption_mw"] = market_day(table["timestamp"]).dt.day.astype(float)
    quarters = forecast_quarters([pd.Timestamp("2025-11-01")], 1, 12)
    level = load_level(table, quarters, *LEVEL_DAYS)
    days = np.arange(24, 31)
    day_quarters = np.where(days == 26, 100, 96)
    assert np.allclose(level, (days * day_quarters).sum() / day_quarters.sum())


def test_load_level_is_the_mean_of_the_quarters_with_load():
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    table["consumption_mw"] = 10.0
    # A whole missing day in the window of 15 January (7 to 13 January).
    day = market_day(table["timestamp"])
    table.loc[day == pd.Timestamp("2025-01-10"), "consumption_mw"] = np.nan
    table.loc[day == pd.Timestamp("2025-01-11"), "consumption_mw"] = 40.0
    quarters = forecast_quarters([pd.Timestamp("2025-01-15")], 1, 12)
    level = load_level(table, quarters, *LEVEL_DAYS)
    # Six days with load, one of them at 40 MW.
    assert np.allclose(level, (5 * 10 + 40) / 6)


def test_load_level_window_ending_at_the_day_before_is_refused():
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    quarters = forecast_quarters([pd.Timestamp("2025-01-15")], 1, 12)
    with pytest.raises(ValueError, match="not known at the issue time"):
        load_level(table, quarters, 8, 1)


def test_day_mean_price_is_the_mean_over_the_100_quarters_of_the_market_day():
    table = quarter_table("2025-10-01 00:00", "2025-10-30 00:00")
    quarters = forecast_quarters([pd.Timestamp("2025-10-26")], 1, 12)
    features = model_features(table, quarters, BENCHMARK_DAYS)
    prices = table.set_index("timestamp").loc[quarters["timestamp"], "price_eur_mwh"]
    assert len(quarters) == 100
    assert np.allclose(features["day_mean_price_eur_mwh"], prices.mean())
    np.testing.assert_array_equal(features["price_eur_mwh"], prices.to_numpy())


def test_calendar_features_use_finnish_clock_time():
    # Market day Friday 6 December 2024 (Independence Day) starts at 01:00
    # Finnish time; its last hour is 00:00 on Saturday the 7th.
    table = quarter_table("2024-11-20 00:00", "2024-12-10 00:00")
    quarters = forecast_quarters([pd.Timestamp("2024-12-06")], 1, 12)
    features = model_features(table, quarters, BENCHMARK_DAYS)
    assert list(features["hour"]) == [h for h in [*range(1, 24), 0] for _ in range(4)]
    assert list(features["minute"]) == [0, 15, 30, 45] * 24
    assert list(features["weekday"]) == [4] * 92 + [5] * 4
    assert list(features["holiday"]) == [1] * 92 + [0] * 4


def test_market_day_quarters_are_92_96_or_100():
    days = pd.Series(pd.to_datetime(["2025-03-30", "2025-06-15", "2025-10-26"]))
    assert list(market_day_quarters(days)) == [92, 96, 100]


def test_price_rank_is_one_for_the_cheapest_and_averages_ties():
    # Day 1 has one price per hour, so its quarters tie in fours, as before
    # 1 October 2025.
    prices = pd.Series([30.0, 10.0, 20.0, 10.0] + [5.0] * 4 + [7.0] * 4)
    days = pd.Series(pd.to_datetime(["2025-10-01"] * 4 + ["2025-09-01"] * 8))
    assert list(price_rank(prices, days)) == [4, 1.5, 3, 1.5] + [2.5] * 4 + [6.5] * 4


def test_price_rank_ranks_all_100_quarters_of_the_market_day():
    table = quarter_table("2025-10-01 00:00", "2025-10-30 00:00")
    quarters = forecast_quarters([pd.Timestamp("2025-10-26")], 1, 12)
    features = model_features(table, quarters, BENCHMARK_DAYS)
    assert sorted(features["price_rank"]) == list(range(1, 101))
    cheapest = features["price_eur_mwh"].idxmin()
    assert features.loc[cheapest, "price_rank"] == 1
