"""Tests of forecast timing, publication times and lags, on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.features import (
    LOAD_MW_FEATURES,
    REALISED_TEMPERATURE,
    capacity_from_steps,
    experiment_columns,
    experiment_inputs,
    forecast_quarters,
    from_level_relative,
    from_normalised,
    known_values,
    lagged_load,
    load_level,
    market_day,
    market_day_quarters,
    model_features,
    price_rank,
    published_at,
    read_capacity_steps,
    running_max_proxy,
    same_clock_time_before,
    to_level_relative,
    to_normalised,
)

ISSUE_DAYS_BEFORE, ISSUE_HOUR_UTC = 1, 12
BENCHMARK_DAYS = [7, 2]
LEVEL_DAYS = (8, 2)
FEATURES = {
    "cheapest_n": 40,
    "cheap_price_eur_mwh": 20,
    "temperature_delay_hours": 3,
    "heating_degree_base_c": 17,
    "max_missing_quarters_d2": 4,
    "load_delay_minutes": 15,
    "max_last_known_lag_quarters": 4,
    "recent_days": 7,
}


def utc(time: str) -> pd.Timestamp:
    return pd.Timestamp(time, tz="UTC")


def quarter_table(start: str, end: str, seed: int = 0) -> pd.DataFrame:
    """A quarter-hourly table with the columns of
    data/interim/quarter_hourly.parquet."""
    timestamps = pd.date_range(start, end, freq="15min", tz="UTC")
    rng = np.random.default_rng(seed)
    columns = [
        "load_mw",
        "price_eur_mwh",
        "wind_forecast_mw",
        "wind_mw",
        "national_weighted_temperature_c",
        "temperature_forecast_c",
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
    published = published_at(quarters, FEATURES)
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
    published = published_at(quarters, FEATURES)["wind_forecast_mw"]
    assert (published.iloc[:-4] == utc("2025-01-14 10:00")).all()
    assert (published.iloc[-4:] == utc("2025-01-15 10:00")).all()


def test_load_of_a_quarter_is_published_the_load_delay_after_its_end():
    timestamps = pd.Series([utc("2025-01-14 11:30"), utc("2025-01-14 11:45")])
    published = published_at(pd.DataFrame({"timestamp": timestamps}), FEATURES)
    assert list(published["load_mw"]) == [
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


def test_lagged_load_is_missing_where_the_load_is_missing():
    table = quarter_table("2025-01-01 00:00", "2025-01-03 23:45")
    table.loc[table["timestamp"] == utc("2025-01-01 05:00"), "load_mw"] = np.nan
    quarters = forecast_quarters([pd.Timestamp("2025-01-03")], 1, 12)
    lagged_quarters = [utc("2025-01-03 05:00"), utc("2025-01-03 05:15")]
    quarters = quarters[quarters["timestamp"].isin(lagged_quarters)]
    lagged = lagged_load(table, quarters, 2, FEATURES)
    assert np.isnan(lagged[0])
    assert (
        lagged[1]
        == table.set_index("timestamp").loc[utc("2025-01-01 05:15"), "load_mw"]
    )


def test_lag_of_one_day_is_refused_because_day_before_is_not_complete():
    table = quarter_table("2025-01-01 00:00", "2025-01-03 23:45")
    quarters = forecast_quarters([pd.Timestamp("2025-01-03")], 1, 12)
    with pytest.raises(ValueError, match="not known at the issue time"):
        lagged_load(table, quarters, 1, FEATURES)


def change_unpublished(table: pd.DataFrame, issue_time: pd.Timestamp) -> pd.DataFrame:
    """Change every value not yet published at `issue_time`. Columns without a
    publication time are changed everywhere."""
    changed = table.copy()
    published = published_at(table, FEATURES)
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
    # pass without checking anything: the quarter starting at the issue time,
    # and the quarter ending at it, which is not published until the load
    # delay has passed.
    for start in (issue_time, issue_time - pd.Timedelta(minutes=15)):
        unpublished = table["timestamp"] == start
        assert (
            changed.loc[unpublished, "load_mw"] != table.loc[unpublished, "load_mw"]
        ).all()
    # The quarter before it is published exactly at the issue time.
    published = table["timestamp"] == issue_time - pd.Timedelta(minutes=30)
    assert (changed.loc[published, "load_mw"] == table.loc[published, "load_mw"]).all()

    before = model_features(table, quarters, BENCHMARK_DAYS, FEATURES)
    after = model_features(changed, quarters, BENCHMARK_DAYS, FEATURES)
    assert not before.isna().any().any()
    assert REALISED_TEMPERATURE not in before
    pd.testing.assert_frame_equal(before, after)
    for days in BENCHMARK_DAYS:
        np.testing.assert_array_equal(
            lagged_load(table, quarters, days, FEATURES),
            lagged_load(changed, quarters, days, FEATURES),
        )


def test_load_level_is_the_mean_over_market_days_d8_to_d2_across_a_dst_change():
    # The load of each quarter is the day of the month of its market day. The
    # window of 1 November 2025 is 24 to 30 October, where the 26th has 100
    # quarters, so the level is weighted by the quarters of each day.
    table = quarter_table("2025-10-15 00:00", "2025-11-02 00:00")
    table["load_mw"] = market_day(table["timestamp"]).dt.day.astype(float)
    quarters = forecast_quarters([pd.Timestamp("2025-11-01")], 1, 12)
    level = load_level(table, quarters, *LEVEL_DAYS, FEATURES)
    days = np.arange(24, 31)
    day_quarters = np.where(days == 26, 100, 96)
    assert np.allclose(level, (days * day_quarters).sum() / day_quarters.sum())


def test_load_level_is_the_mean_of_the_quarters_with_load():
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    table["load_mw"] = 10.0
    # A whole missing day in the window of 15 January (7 to 13 January).
    day = market_day(table["timestamp"])
    table.loc[day == pd.Timestamp("2025-01-10"), "load_mw"] = np.nan
    table.loc[day == pd.Timestamp("2025-01-11"), "load_mw"] = 40.0
    quarters = forecast_quarters([pd.Timestamp("2025-01-15")], 1, 12)
    level = load_level(table, quarters, *LEVEL_DAYS, FEATURES)
    # Six days with load, one of them at 40 MW.
    assert np.allclose(level, (5 * 10 + 40) / 6)


def level_relative_setup(
    table: pd.DataFrame, days: list[str]
) -> tuple[pd.DataFrame, np.ndarray]:
    """The quarters of `days` with their model_features and actual load, and
    their recent level over market days D-8 to D-2."""
    quarters = forecast_quarters([pd.Timestamp(day) for day in days], 1, 12)
    features = model_features(table, quarters, BENCHMARK_DAYS, FEATURES)
    load = table.set_index("timestamp")["load_mw"]
    frame = pd.concat([quarters, features], axis=1).assign(
        actual_mw=load.reindex(quarters["timestamp"]).to_numpy()
    )
    return frame, load_level(table, quarters, *LEVEL_DAYS, FEATURES)


def test_level_relative_target_keeps_the_daily_pattern_when_the_level_doubles():
    # The load of each quarter is its position in the market day (0 to 95)
    # plus a base that doubles from 100 to 200 MW on 15 January 2025. The
    # windows of 12 January (4 to 10 January) and of 2 February (25 to 31
    # January) lie wholly before and after the change.
    table = quarter_table("2025-01-01 00:00", "2025-02-05 00:00")
    day = market_day(table["timestamp"])
    base = np.where(day < pd.Timestamp("2025-01-15"), 100.0, 200.0)
    table["load_mw"] = table.groupby(day).cumcount() + base
    frame, level = level_relative_setup(table, ["2025-01-12", "2025-02-02"])
    relative = to_level_relative(frame, level)
    before = relative[frame["market_day"] == pd.Timestamp("2025-01-12")]
    after = relative[frame["market_day"] == pd.Timestamp("2025-02-02")]
    assert np.array_equal(before["actual_mw"], np.arange(96) - 47.5)
    for column in ["actual_mw", "load_d2_mw", "load_d7_mw"]:
        assert np.array_equal(before[column], after[column]), column
    restored = from_level_relative(relative["actual_mw"].to_numpy(), level)
    assert np.array_equal(restored, frame["actual_mw"])


def test_level_relative_energy_d2_uses_the_quarters_of_d2():
    # A constant load of 10 MW: on 28 October 2025, D-2 (26 October) has 100
    # quarters, so energy_d2 is 25 h × 10 MW and every relative input is 0.
    table = quarter_table("2025-10-15 00:00", "2025-10-30 00:00")
    table["load_mw"] = 10.0
    frame, level = level_relative_setup(table, ["2025-10-28"])
    assert np.array_equal(frame["energy_d2_mwh"], np.full(len(frame), 250.0))
    relative = to_level_relative(frame, level)
    for column in ["actual_mw", *LOAD_MW_FEATURES, "energy_d2_mwh"]:
        assert (relative[column] == 0).all(), column


def test_load_level_window_ending_at_the_day_before_is_refused():
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    quarters = forecast_quarters([pd.Timestamp("2025-01-15")], 1, 12)
    with pytest.raises(ValueError, match="not known at the issue time"):
        load_level(table, quarters, 8, 1, FEATURES)


def test_day_mean_price_is_the_mean_over_the_100_quarters_of_the_market_day():
    table = quarter_table("2025-10-01 00:00", "2025-10-30 00:00")
    quarters = forecast_quarters([pd.Timestamp("2025-10-26")], 1, 12)
    features = model_features(table, quarters, BENCHMARK_DAYS, FEATURES)
    prices = table.set_index("timestamp").loc[quarters["timestamp"], "price_eur_mwh"]
    assert len(quarters) == 100
    assert np.allclose(features["day_mean_price_eur_mwh"], prices.mean())
    np.testing.assert_array_equal(features["price_eur_mwh"], prices.to_numpy())


def test_calendar_features_use_finnish_clock_time():
    # Market day Friday 6 December 2024 (Independence Day) starts at 01:00
    # Finnish time; its last hour is 00:00 on Saturday the 7th.
    table = quarter_table("2024-11-20 00:00", "2024-12-10 00:00")
    quarters = forecast_quarters([pd.Timestamp("2024-12-06")], 1, 12)
    features = model_features(table, quarters, BENCHMARK_DAYS, FEATURES)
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
    features = model_features(table, quarters, BENCHMARK_DAYS, FEATURES)
    assert sorted(features["price_rank"]) == list(range(1, 101))
    cheapest = features["price_eur_mwh"].idxmin()
    assert features.loc[cheapest, "price_rank"] == 1


def features_of(table: pd.DataFrame, day: str) -> pd.DataFrame:
    quarters = forecast_quarters([pd.Timestamp(day)], ISSUE_DAYS_BEFORE, ISSUE_HOUR_UTC)
    return model_features(table, quarters, BENCHMARK_DAYS, FEATURES)


def in_range(table: pd.DataFrame, start: str, end: str) -> pd.Series:
    return (table["timestamp"] >= utc(start)) & (table["timestamp"] < utc(end))


def test_relative_prices_of_the_market_day():
    table = quarter_table("2025-10-01 00:00", "2025-10-20 00:00")
    # Market day 15 October 2025 runs from 21:00 UTC on the 14th.
    day = in_range(table, "2025-10-14 21:00", "2025-10-15 21:00")
    table.loc[day & (table["timestamp"].dt.hour == 3), "price_eur_mwh"] = -5.0
    features = features_of(table, "2025-10-15")
    prices = features["price_eur_mwh"]
    np.testing.assert_allclose(
        features["price_minus_day_min_eur_mwh"], prices - prices.min()
    )
    assert list(features["negative_price"]) == list((prices < 0).astype(int))
    assert features["negative_price"].sum() == 4
    cheapest = features["cheapest_n"] == 1
    assert cheapest.sum() == 40
    assert prices[cheapest].max() < prices[~cheapest].min()


@pytest.mark.parametrize(
    "day, d1_start",
    [("2025-01-15", "2025-01-13 23:00"), ("2025-07-15", "2025-07-13 22:00")],
)
def test_load_d1_known_mean_uses_the_quarters_of_d1_published_by_the_issue_time(
    day, d1_start
):
    # Market day D-1 starts at 01:00 Finnish time; the issue time is 12:00 UTC
    # on D-1, and a quarter is published 15 minutes after it ends, so the
    # quarters up to 11:30 UTC are known: 51 in winter and 55 in summer.
    table = quarter_table("2025-01-01 00:00", "2025-07-20 00:00")
    issue = pd.Timestamp(day) - pd.Timedelta(days=1) + pd.Timedelta(hours=12)
    known = in_range(table, d1_start, str(issue - pd.Timedelta(minutes=15)))
    assert known.sum() == (51 if day.startswith("2025-01") else 55)
    table["load_mw"] = np.where(known, 1.0, 1000.0)
    features = features_of(table, day)
    assert (features["load_d1_known_mean_mw"] == 1.0).all()


def test_load_last_known_is_the_latest_quarter_published_by_the_issue_time():
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    # 11:30 to 11:45 UTC is published at 12:00, the issue time.
    table.loc[table["timestamp"] == utc("2025-01-14 11:30"), "load_mw"] = 42.0
    assert (features_of(table, "2025-01-15")["load_last_known_mw"] == 42.0).all()
    # With a delay of an hour, the latest published quarter is 10:45 to 11:00.
    table.loc[table["timestamp"] == utc("2025-01-14 10:45"), "load_mw"] = 7.0
    quarters = forecast_quarters([pd.Timestamp("2025-01-15")], 1, 12)
    hour = {**FEATURES, "load_delay_minutes": 60}
    features = model_features(table, quarters, BENCHMARK_DAYS, hour)
    assert (features["load_last_known_mw"] == 7.0).all()


def test_load_last_known_falls_back_at_most_an_hour(capsys):
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    table.loc[table["timestamp"] == utc("2025-01-14 11:15"), "load_mw"] = 42.0
    # The latest published quarter, 11:30 UTC, has no load: 11:15 is used.
    table.loc[table["timestamp"] == utc("2025-01-14 11:30"), "load_mw"] = np.nan
    assert (features_of(table, "2025-01-15")["load_last_known_mw"] == 42.0).all()
    assert "1 no load in the latest known quarter" in capsys.readouterr().out
    # The last hour, 10:45 to 11:45 UTC, without load: missing, although 10:30
    # has one.
    table.loc[in_range(table, "2025-01-14 10:45", "2025-01-14 11:30"), "load_mw"] = (
        np.nan
    )
    assert features_of(table, "2025-01-15")["load_last_known_mw"].isna().all()
    assert "1 no load in any of them (missing)" in capsys.readouterr().out


def test_energy_d2_covers_the_100_quarters_and_allows_a_few_missing(capsys):
    # Market day 28 October 2025: D-2 is 26 October, with 100 quarters.
    table = quarter_table("2025-10-15 00:00", "2025-10-30 00:00")
    table["load_mw"] = 4.0
    energy = 0.25 * 4.0 * 100
    assert (features_of(table, "2025-10-28")["energy_d2_mwh"] == energy).all()
    # Four quarters without load: the mean of the other 96 stands for them.
    gap = in_range(table, "2025-10-26 12:00", "2025-10-26 13:00")
    table.loc[gap, "load_mw"] = np.nan
    table.loc[in_range(table, "2025-10-26 14:00", "2025-10-26 15:00"), "load_mw"] = 8.0
    expected = 0.25 * 100 * (92 * 4.0 + 4 * 8.0) / 96
    assert np.allclose(features_of(table, "2025-10-28")["energy_d2_mwh"], expected)
    assert "1 at most 4 quarters of D-2 without load" in capsys.readouterr().out
    # A fifth quarter without load: missing.
    table.loc[table["timestamp"] == utc("2025-10-26 16:00"), "load_mw"] = np.nan
    assert features_of(table, "2025-10-28")["energy_d2_mwh"].isna().all()


def test_temperature_is_the_mean_of_the_24_hours_published_by_the_issue_time():
    # Issue time 12:00 UTC on 14 January; with a 3-hour delay the latest
    # published hour ends at 09:00.
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    window = in_range(table, "2025-01-13 09:00", "2025-01-14 09:00")
    table["national_weighted_temperature_c"] = np.where(window, -5.0, 100.0)
    # A missing hour inside the window leaves the mean of the other hours.
    table.loc[
        in_range(table, "2025-01-13 15:00", "2025-01-13 16:00"),
        "national_weighted_temperature_c",
    ] = np.nan
    features = features_of(table, "2025-01-15")
    assert (features["temperature_last_24h_mean_c"] == -5.0).all()


def test_heating_degrees_are_17_minus_the_known_temperature_and_never_negative():
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    window = in_range(table, "2025-01-13 09:00", "2025-01-14 09:00")
    table["national_weighted_temperature_c"] = np.where(window, -5.0, 100.0)
    assert (features_of(table, "2025-01-15")["heating_degrees_last_24h_c"] == 22).all()
    table["national_weighted_temperature_c"] = 20.0
    assert (features_of(table, "2025-01-15")["heating_degrees_last_24h_c"] == 0).all()


def test_forecast_heating_degrees_use_the_mean_forecast_of_the_market_day():
    # Market day 15 January 2025 runs from 23:00 UTC on the 14th. Half of it is
    # forecast at -5 and half at 1 degrees, so its mean is -2.
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    table["temperature_forecast_c"] = 100.0
    first = in_range(table, "2025-01-14 23:00", "2025-01-15 11:00")
    second = in_range(table, "2025-01-15 11:00", "2025-01-15 23:00")
    table.loc[first, "temperature_forecast_c"] = -5.0
    table.loc[second, "temperature_forecast_c"] = 1.0
    features = features_of(table, "2025-01-15")
    np.testing.assert_allclose(features["heating_degrees_forecast_c"], 19)
    table["temperature_forecast_c"] = 20.0
    assert (features_of(table, "2025-01-15")["heating_degrees_forecast_c"] == 0).all()


def test_forecast_heating_degrees_are_missing_without_a_forecast(capsys):
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    day = in_range(table, "2025-01-14 23:00", "2025-01-15 23:00")
    table.loc[day, "temperature_forecast_c"] = np.nan
    features = features_of(table, "2025-01-15")
    assert features["heating_degrees_forecast_c"].isna().all()
    assert "1 of 1 market days have no temperature forecast" in capsys.readouterr().out


def test_temperature_forecast_of_a_later_run_is_refused():
    # At the issue time of 15 January, only the run for that day is known.
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    with pytest.raises(ValueError, match="not known at the issue time"):
        known_values(
            table,
            "temperature_forecast_c",
            pd.Series([utc("2025-01-15 23:00")]),
            utc("2025-01-14 12:00"),
            FEATURES,
        )


def test_day_price_is_compared_with_the_seven_market_days_before():
    # The price of each quarter is the day of the month of its market day. The
    # window of 1 November 2025 is 25 to 31 October, where the 26th has 100
    # quarters.
    table = quarter_table("2025-10-15 00:00", "2025-11-03 00:00")
    table["price_eur_mwh"] = market_day(table["timestamp"]).dt.day.astype(float)
    days = np.arange(25, 32)
    day_quarters = np.where(days == 26, 100, 96)
    expected = 1 - (days * day_quarters).sum() / day_quarters.sum()
    features = features_of(table, "2025-11-01")
    np.testing.assert_allclose(features["day_mean_price_minus_week_eur_mwh"], expected)


def test_last_week_mean_load_covers_d8_to_d2_and_is_zero_relative_to_the_level():
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    window = in_range(table, "2025-01-06 23:00", "2025-01-13 23:00")
    table["load_mw"] = np.where(window, 10.0, 1000.0)
    frame, level = level_relative_setup(table, ["2025-01-15"])
    assert (frame["load_last_week_mean_mw"] == 10.0).all()
    # The level-relative experiments subtract the same mean, which leaves 0.
    relative = to_level_relative(frame, level)
    assert (relative["load_last_week_mean_mw"] == 0).all()


def test_hourly_temperature_is_published_the_delay_after_its_hour_ends():
    table = pd.DataFrame({"timestamp": [utc("2025-01-14 11:30")]})
    published = published_at(table, FEATURES)
    assert published["national_weighted_temperature_c"][0] == utc("2025-01-14 15:00")


def test_cheap_quarters_d2_counts_the_quarters_of_d2_below_the_threshold():
    # D-2 of 28 October 2025 is the 100-quarter day 26 October.
    table = quarter_table("2025-10-15 00:00", "2025-10-30 00:00")
    d2 = in_range(table, "2025-10-25 22:00", "2025-10-26 23:00")
    assert d2.sum() == 100
    table["price_eur_mwh"] = 50.0
    table.loc[table.index[d2][:30], "price_eur_mwh"] = 10.0
    assert (features_of(table, "2025-10-28")["cheap_quarters_d2"] == 30).all()


def test_temperature_of_the_forecast_day_is_refused_as_a_known_value():
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    quarters = forecast_quarters([pd.Timestamp("2025-01-15")], 1, 12)
    with pytest.raises(ValueError, match="not known at the issue time"):
        known_values(
            table,
            "national_weighted_temperature_c",
            quarters["timestamp"],
            quarters["issue_time"],
            FEATURES,
        )


def perfect_temperature_setup(experiment: dict, columns: list[str]) -> pd.DataFrame:
    table = quarter_table("2025-01-01 00:00", "2025-01-20 00:00")
    # Market day 15 January 2025 runs from 23:00 UTC on the 14th.
    day = in_range(table, "2025-01-14 23:00", "2025-01-15 23:00")
    table["national_weighted_temperature_c"] = np.where(day, -12.0, 100.0)
    quarters = forecast_quarters([pd.Timestamp("2025-01-15")], 1, 12)
    data = pd.concat(
        [quarters, model_features(table, quarters, BENCHMARK_DAYS, FEATURES)], axis=1
    )
    return experiment_inputs(data, table, quarters, experiment, columns)


def test_perfect_temperature_is_the_realised_mean_of_the_market_day():
    inputs = perfect_temperature_setup(
        {"perfect_temperature": True}, [REALISED_TEMPERATURE]
    )
    assert (inputs[REALISED_TEMPERATURE] == -12.0).all()


def test_realised_temperature_is_refused_without_the_switch():
    with pytest.raises(ValueError, match="perfect_temperature: true"):
        perfect_temperature_setup({}, ["hour", REALISED_TEMPERATURE])
    with pytest.raises(ValueError, match="perfect_temperature: true"):
        perfect_temperature_setup(
            {"perfect_temperature": "yes"}, [REALISED_TEMPERATURE]
        )
    inputs = perfect_temperature_setup({}, ["hour"])
    assert REALISED_TEMPERATURE not in inputs


GROUPS = {
    "core": ["hour", "load_d2_mw"],
    "basic_prices": ["price_eur_mwh"],
    "recent_load": ["energy_d2_mwh"],
}


def test_experiment_columns_are_the_columns_of_its_groups_in_order():
    experiment = {"feature_groups": ["core", "basic_prices"]}
    columns = experiment_columns(
        "lasso_with_prices", experiment, GROUPS, ["basic_prices"]
    )
    assert columns == ["hour", "load_d2_mw", "price_eur_mwh"]


def test_experiment_without_prices_may_not_list_a_price_group():
    experiment = {"feature_groups": ["core", "recent_load"]}
    columns = experiment_columns(
        "mlp_without_prices_recent_load", experiment, GROUPS, ["basic_prices"]
    )
    assert columns == ["hour", "load_d2_mw", "energy_d2_mwh"]
    with pytest.raises(ValueError, match="price group"):
        experiment_columns(
            "mlp_without_prices",
            {"feature_groups": ["core", "basic_prices"]},
            GROUPS,
            ["basic_prices"],
        )


def test_capacity_counts_a_new_boiler_from_the_day_after_its_issue_day():
    # A 60 MW boiler whose source was public on 10 March 2026: the forecast of
    # 11 March, issued on 10 March, cannot rely on it; that of 12 March can.
    steps = pd.DataFrame(
        {
            "step_date": pd.to_datetime(["2025-10-28", "2026-03-10"]),
            "capacity_mw": [1000.0, 60.0],
        }
    )
    days = pd.Series(pd.to_datetime(["2026-03-10", "2026-03-11", "2026-03-12"]))
    assert list(capacity_from_steps(days, steps, 1)) == [1000.0, 1000.0, 1060.0]


def test_read_capacity_steps_keeps_only_the_dated_rows(tmp_path, capsys):
    path = tmp_path / "steps.csv"
    path.write_text(
        "Location;Capacity MW;Step date\n"
        "A;60;2025-08-19\n"
        "B;100;\n"
        "* Planned commissioning year;;\n",
        encoding="utf-8-sig",
    )
    steps = read_capacity_steps(path)
    assert list(steps["capacity_mw"]) == [60.0]
    assert steps["step_date"].iloc[0] == pd.Timestamp("2025-08-19")
    assert "1 of 2 rows have a step date" in capsys.readouterr().out


def test_running_max_proxy_uses_days_up_to_d2_and_keeps_the_maximum():
    # 10 MW every day except 50 MW on market day 12 January 2025.
    table = quarter_table("2025-01-01 00:00", "2025-01-25 00:00")
    day = market_day(table["timestamp"])
    table["load_mw"] = np.where(day == pd.Timestamp("2025-01-12"), 50.0, 10.0)
    quarters = forecast_quarters(list(pd.date_range("2025-01-10", "2025-01-16")), 1, 12)
    proxy = pd.Series(running_max_proxy(table, quarters, 0.99, 365, FEATURES))
    by_day = proxy.groupby(quarters["market_day"]).first()
    # 13 January: D-1 is the 50 MW day, not yet complete, so 10 MW; from
    # 14 January, D-2 is that day, and the maximum stays.
    assert list(by_day) == [10.0, 10.0, 10.0, 10.0, 50.0, 50.0, 50.0]


def test_running_max_proxy_forgets_days_before_its_window():
    # 10 MW every day except 50 MW on market day 12 January 2025, and a window
    # of 3 days: D-4 to D-2.
    table = quarter_table("2025-01-01 00:00", "2025-01-25 00:00")
    day = market_day(table["timestamp"])
    table["load_mw"] = np.where(day == pd.Timestamp("2025-01-12"), 50.0, 10.0)
    quarters = forecast_quarters(list(pd.date_range("2025-01-13", "2025-01-18")), 1, 12)
    proxy = pd.Series(running_max_proxy(table, quarters, 0.99, 3, FEATURES))
    by_day = proxy.groupby(quarters["market_day"]).first()
    # The 50 MW day is D-2 of 14 January and D-4 of 16 January.
    assert list(by_day) == [10.0, 50.0, 50.0, 50.0, 10.0, 10.0]


def test_running_max_proxy_needs_consecutive_days():
    table = quarter_table("2025-01-01 00:00", "2025-01-25 00:00")
    quarters = forecast_quarters(
        [pd.Timestamp("2025-01-10"), pd.Timestamp("2025-01-12")], 1, 12
    )
    with pytest.raises(ValueError, match="consecutive"):
        running_max_proxy(table, quarters, 0.99, 365, FEATURES)


def test_normalised_inputs_are_divided_by_the_proxy_and_the_inverse_is_exact():
    table = quarter_table("2025-10-15 00:00", "2025-10-30 00:00")
    table["load_mw"] = 10.0
    frame, _ = level_relative_setup(table, ["2025-10-28"])
    proxy = np.full(len(frame), 4.0)
    normalised = to_normalised(frame, proxy, 1.0)
    for column in ["actual_mw", *LOAD_MW_FEATURES]:
        assert (normalised[column] == 2.5).all(), column
    assert (normalised["energy_d2_mwh"] == 62.5).all()
    restored = from_normalised(normalised["actual_mw"].to_numpy(), proxy)
    assert np.array_equal(restored, frame["actual_mw"])


def test_normalisation_stops_on_a_proxy_below_the_minimum():
    frame = pd.DataFrame(
        {c: [1.0, 1.0] for c in ["actual_mw", *LOAD_MW_FEATURES, "energy_d2_mwh"]}
    )
    with pytest.raises(ValueError, match="1 rows have a capacity proxy below 10"):
        to_normalised(frame, np.array([50.0, 5.0]), 10.0)
