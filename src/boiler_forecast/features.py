"""Timing of the forecasts, when each source is published, and the features
built from what is known at the issue time.

A forecast is issued on day D-1 at the issue hour (UTC, from the config) for
the hours of day-ahead market day D. Market days follow CET, which is always
one hour behind Finnish time (both change to and from summer time at 01:00
UTC), so market day D runs from 01:00 on D to 01:00 on D+1 in Finnish time.
Days are naive dates (pandas Timestamps at midnight without a time zone).
"""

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


def lagged_consumption(
    table: pd.DataFrame, hours: pd.DataFrame, days: int
) -> np.ndarray:
    """Boiler load (MW) at the same Finnish clock hour `days` days before each
    forecast hour. Missing where the table has no load for that hour.

    `hours` has columns `timestamp` and `issue_time`, as from forecast_hours.
    Raises if a lagged hour is published after the issue time of its forecast,
    so a lag set too short in the config stops the run.
    """
    lagged = same_clock_hour_before(hours["timestamp"], days)
    published = published_at(pd.DataFrame({"timestamp": lagged}))["consumption_mw"]
    if (published.to_numpy() > hours["issue_time"].to_numpy()).any():
        raise ValueError(f"a {days}-day lag uses load not known at the issue time")
    load = table.set_index("timestamp")["consumption_mw"]
    return load.reindex(lagged).to_numpy()
