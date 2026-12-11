"""Timing of the forecasts, when each source is published, and the features
built from what is known at the issue time.

A forecast is issued on day D-1 at the issue hour (UTC, from the config) for
the hours of day-ahead market day D. Market days follow CET, which is always
one hour behind Finnish time (both change to and from summer time at 01:00
UTC), so market day D runs from 01:00 on D to 01:00 on D+1 in Finnish time.
Days are naive dates (pandas Timestamps at midnight without a time zone).
"""

import holidays
import numpy as np
import pandas as pd

HELSINKI = "Europe/Helsinki"


def forecast_hours(
    days: list[pd.Timestamp], issue_days_before: int, issue_hour_utc: int
) -> pd.DataFrame:
    """The hours to forecast for each market day in `days`, one row per hour.

    Returns columns `market_day`, `timestamp` (UTC, start of the hour) and
    `issue_time` (UTC): `issue_days_before` days before the market day at
    `issue_hour_utc`. A market day has 24 hours, 23 on the last Sunday of
    March and 25 on the last Sunday of October.
    """
    frames = []
    for day in days:
        start = (day + pd.Timedelta(hours=1)).tz_localize(HELSINKI)
        end = (day + pd.Timedelta(days=1, hours=1)).tz_localize(HELSINKI)
        hours = pd.date_range(start, end, freq="h", inclusive="left")
        issue_day = day - pd.Timedelta(days=issue_days_before)
        issue = issue_day + pd.Timedelta(hours=issue_hour_utc)
        frames.append(
            pd.DataFrame(
                {
                    "market_day": day,
                    "timestamp": hours.tz_convert("UTC"),
                    "issue_time": issue.tz_localize("UTC"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def market_day(timestamps: pd.Series) -> pd.Series:
    """The market day (naive date) of each hour, given as UTC hour starts."""
    local = timestamps.dt.tz_convert(HELSINKI) - pd.Timedelta(hours=1)
    return local.dt.tz_localize(None).dt.normalize()


def published_at(table: pd.DataFrame) -> pd.DataFrame:
    """When each value of the hourly table became public (UTC), for the
    columns that are used as features. A feature built at an issue time may
    use a value only if its publication time is at or before the issue time.

    - `consumption_mw` (Fingrid 371): updated every minute, so an hour is
      taken as known at its end. Fingrid gives no publication delay.
    - `price_eur_mwh` (ENTSO-E): the prices of market day D at 12:45 CET on
      D-1, which is 13:45 Finnish time.
    - `wind_forecast_mw` (Fingrid 246): the forecast for Finnish calendar day
      F at 10:00 UTC on F-1 (see the fingrid module).

    Measured wind and temperature are left out until they are used. Returns
    one column of UTC timestamps for each of the columns above.
    """
    timestamps = table["timestamp"]
    finnish_day = timestamps.dt.tz_convert(HELSINKI).dt.tz_localize(None)
    finnish_day = finnish_day.dt.normalize()
    price_day_before = market_day(timestamps) - pd.Timedelta(days=1)
    wind_day_before = finnish_day - pd.Timedelta(days=1)
    return pd.DataFrame(
        {
            "consumption_mw": timestamps + pd.Timedelta(hours=1),
            "price_eur_mwh": (price_day_before + pd.Timedelta(hours=13, minutes=45))
            .dt.tz_localize(HELSINKI)
            .dt.tz_convert("UTC"),
            "wind_forecast_mw": (
                wind_day_before + pd.Timedelta(hours=10)
            ).dt.tz_localize("UTC"),
        }
    )


def same_clock_hour_before(timestamps: pd.Series, days: int) -> pd.Series:
    """The UTC start of the hour at the same Finnish clock time `days` days
    earlier.

    The boilers follow the Finnish day, so a lag of whole days keeps the clock
    hour: across a DST change it is 23 or 25 UTC hours per day, not 24. Where
    the clock time does not exist on the earlier day (03:00 on the last Sunday
    of March) the next hour, 04:00, is used. Where it occurs twice (03:00 on
    the last Sunday of October) the first, in summer time, is used.
    """
    local = timestamps.dt.tz_convert(HELSINKI).dt.tz_localize(None)
    earlier = local - pd.Timedelta(days=days)
    summer_time_if_ambiguous = np.ones(len(earlier), dtype=bool)
    earlier = earlier.dt.tz_localize(
        HELSINKI, ambiguous=summer_time_if_ambiguous, nonexistent="shift_forward"
    )
    return earlier.dt.tz_convert("UTC")


def known_values(
    table: pd.DataFrame,
    column: str,
    timestamps: pd.Series,
    issue_times: pd.Series | pd.Timestamp,
) -> np.ndarray:
    """Values of `column` at the hours `timestamps` (UTC starts), read for
    forecasts issued at `issue_times` (one per timestamp, or one for all).
    Missing where the table has no value for an hour.

    Every feature reads the hourly table through this function, so that this
    is the one place where availability is checked: it raises if a value is
    published (see published_at) after the issue time of its forecast, so a
    lag or window set too close to the forecast day in the config stops the
    run.
    """
    timestamps = pd.Series(timestamps).reset_index(drop=True)
    published = published_at(pd.DataFrame({"timestamp": timestamps}))[column]
    if (published.to_numpy() > np.asarray(issue_times)).any():
        raise ValueError(f"{column} is used where it is not known at the issue time")
    values = table.set_index("timestamp")[column]
    return values.reindex(timestamps).to_numpy()


def lagged_consumption(
    table: pd.DataFrame, hours: pd.DataFrame, days: int
) -> np.ndarray:
    """Boiler load (MW) at the same Finnish clock hour `days` days before each
    forecast hour. Missing where the table has no load for that hour.

    `hours` has columns `timestamp` and `issue_time`, as from forecast_hours.
    Raises if a lagged hour is published after the issue time of its forecast.
    """
    lagged = same_clock_hour_before(hours["timestamp"], days)
    return known_values(table, "consumption_mw", lagged, hours["issue_time"])


def load_level(
    table: pd.DataFrame,
    hours: pd.DataFrame,
    first_day_before: int,
    last_day_before: int,
) -> np.ndarray:
    """The recent load level (MW) of each forecast hour: the mean load over the
    market days from D-`first_day_before` to D-`last_day_before`, where D is
    the hour's market day.

    Used as a flat benchmark forecast (mean_benchmarks in the config). A later
    model version divides the target and the lags by this level, because the
    capacity of the boiler fleet is not published and the level grows. The
    mean is over the hours that have a load; prints how many levels had hours
    without one.
    Missing only if no hour of the window has a load. `hours` has columns
    `market_day`, `timestamp` and `issue_time`, as from forecast_hours.
    """
    levels = {}
    with_gaps = 0
    for day, issue_time in hours.groupby("market_day")["issue_time"].first().items():
        # Market day D runs from 01:00 on D to 01:00 on D+1 in Finnish time.
        start = day - pd.Timedelta(days=first_day_before) + pd.Timedelta(hours=1)
        end = day - pd.Timedelta(days=last_day_before - 1) + pd.Timedelta(hours=1)
        window = pd.date_range(
            start.tz_localize(HELSINKI),
            end.tz_localize(HELSINKI),
            freq="h",
            inclusive="left",
        ).tz_convert("UTC")
        load = known_values(table, "consumption_mw", pd.Series(window), issue_time)
        with_gaps += bool(np.isnan(load).any())
        levels[day] = np.nan if np.isnan(load).all() else np.nanmean(load)
    print(
        f"load_level: {with_gaps} of {len(levels)} market days have a window "
        f"with hours without load; their level is the mean of the other hours"
    )
    return hours["market_day"].map(levels).to_numpy()


def model_features(
    table: pd.DataFrame,
    hours: pd.DataFrame,
    lag_days: list[int],
) -> pd.DataFrame:
    """The features of the gradient-boosted trees for each forecast hour, one
    row per row of `hours` (as from forecast_hours), with the same index.

    - `hour`, `weekday` (0 is Monday), `holiday` (0 or 1): Finnish clock time
      of the hour start, because the boilers follow the Finnish day. Holidays
      are Finnish public holidays and Midsummer and Christmas Eves, from the
      `holidays` package. Known in advance.
    - `load_d<days>_mw`: the load at the same Finnish clock hour `days` days
      before (see lagged_consumption), for each of `lag_days`.
    - `price_eur_mwh`: the day-ahead price of the hour, and
      `day_mean_price_eur_mwh`: the mean price over the hours of market day
      D. Both are published at 12:45 CET on D-1 (see published_at).

    Every value read from `table` goes through known_values, which raises if
    it is published after the issue time.
    """
    local = hours["timestamp"].dt.tz_convert(HELSINKI)
    finnish_holidays = holidays.country_holidays("FI")
    features = pd.DataFrame(index=hours.index)
    features["hour"] = local.dt.hour
    features["weekday"] = local.dt.day_of_week
    features["holiday"] = [int(date in finnish_holidays) for date in local.dt.date]
    for days in lag_days:
        features[f"load_d{days}_mw"] = lagged_consumption(table, hours, days)
    price = known_values(
        table, "price_eur_mwh", hours["timestamp"], hours["issue_time"]
    )
    features["price_eur_mwh"] = price
    features["day_mean_price_eur_mwh"] = (
        features["price_eur_mwh"].groupby(hours["market_day"]).transform("mean")
    )
    return features
