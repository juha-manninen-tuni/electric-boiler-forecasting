"""Timing of the forecasts, when each source is published, and the features
built from what is known at the issue time.

A forecast is issued on day D-1 at the issue hour (UTC, from the config) for
the quarter-hours of day-ahead market day D, the market time unit of the
day-ahead market since 1 October 2025. Market days follow CET, which is always
one hour behind Finnish time (both change to and from summer time at 01:00
UTC), so market day D runs from 01:00 on D to 01:00 on D+1 in Finnish time.
Days are naive dates (pandas Timestamps at midnight without a time zone).
"""

import holidays
import numpy as np
import pandas as pd

HELSINKI = "Europe/Helsinki"


def forecast_quarters(
    days: list[pd.Timestamp], issue_days_before: int, issue_hour_utc: int
) -> pd.DataFrame:
    """The quarter-hours to forecast for each market day in `days`, one row
    per quarter.

    Returns columns `market_day`, `timestamp` (UTC, start of the quarter) and
    `issue_time` (UTC): `issue_days_before` days before the market day at
    `issue_hour_utc`. A market day has 96 quarters (24 hours), 92 on the last
    Sunday of March and 100 on the last Sunday of October.
    """
    frames = []
    for day in days:
        start = (day + pd.Timedelta(hours=1)).tz_localize(HELSINKI)
        end = (day + pd.Timedelta(days=1, hours=1)).tz_localize(HELSINKI)
        quarters = pd.date_range(start, end, freq="15min", inclusive="left")
        issue_day = day - pd.Timedelta(days=issue_days_before)
        issue = issue_day + pd.Timedelta(hours=issue_hour_utc)
        frames.append(
            pd.DataFrame(
                {
                    "market_day": day,
                    "timestamp": quarters.tz_convert("UTC"),
                    "issue_time": issue.tz_localize("UTC"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def market_day(timestamps: pd.Series) -> pd.Series:
    """The market day (naive date) of each quarter, given as UTC starts."""
    local = timestamps.dt.tz_convert(HELSINKI) - pd.Timedelta(hours=1)
    return local.dt.tz_localize(None).dt.normalize()


def market_day_quarters(days: pd.Series) -> np.ndarray:
    """The number of quarters of each market day (naive dates): 96, or 92 on
    the last Sunday of March and 100 on the last Sunday of October."""
    start = (days + pd.Timedelta(hours=1)).dt.tz_localize(HELSINKI)
    end = (days + pd.Timedelta(days=1, hours=1)).dt.tz_localize(HELSINKI)
    return ((end - start) / pd.Timedelta(minutes=15)).to_numpy()


def published_at(table: pd.DataFrame) -> pd.DataFrame:
    """When each value of the quarter-hourly table became public (UTC), for
    the columns that are used as features. A feature built at an issue time may
    use a value only if its publication time is at or before the issue time.

    - `consumption_mw` (Fingrid 371): updated every minute, so a quarter is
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
            "consumption_mw": timestamps + pd.Timedelta(minutes=15),
            "price_eur_mwh": (price_day_before + pd.Timedelta(hours=13, minutes=45))
            .dt.tz_localize(HELSINKI)
            .dt.tz_convert("UTC"),
            "wind_forecast_mw": (
                wind_day_before + pd.Timedelta(hours=10)
            ).dt.tz_localize("UTC"),
        }
    )


def same_clock_time_before(timestamps: pd.Series, days: int) -> pd.Series:
    """The UTC start of the quarter at the same Finnish clock time `days` days
    earlier.

    The boilers follow the Finnish day, so a lag of whole days keeps the clock
    time: across a DST change it is 23 or 25 UTC hours per day, not 24. Where
    the clock time does not exist on the earlier day (03:00 to 03:45 on the
    last Sunday of March) the same quarter an hour later is used, so 03:15
    becomes 04:15. Where it occurs twice (03:00 to 03:45 on the last Sunday of
    October) the first, in summer time, is used.
    """
    local = timestamps.dt.tz_convert(HELSINKI).dt.tz_localize(None)
    earlier = local - pd.Timedelta(days=days)
    summer_time_if_ambiguous = np.ones(len(earlier), dtype=bool)
    earlier = earlier.dt.tz_localize(
        HELSINKI,
        ambiguous=summer_time_if_ambiguous,
        nonexistent=pd.Timedelta(hours=1),
    )
    return earlier.dt.tz_convert("UTC")


def known_values(
    table: pd.DataFrame,
    column: str,
    timestamps: pd.Series,
    issue_times: pd.Series | pd.Timestamp,
) -> np.ndarray:
    """Values of `column` at the quarters `timestamps` (UTC starts), read for
    forecasts issued at `issue_times` (one per timestamp, or one for all).
    Missing where the table has no value for a quarter.

    Every feature reads the quarter-hourly table through this function, so
    that this is the one place where availability is checked: it raises if a
    value is published (see published_at) after the issue time of its
    forecast, so a lag or window set too close to the forecast day in the
    config stops the run.
    """
    timestamps = pd.Series(timestamps).reset_index(drop=True)
    published = published_at(pd.DataFrame({"timestamp": timestamps}))[column]
    if (published.to_numpy() > np.asarray(issue_times)).any():
        raise ValueError(f"{column} is used where it is not known at the issue time")
    values = table.set_index("timestamp")[column]
    return values.reindex(timestamps).to_numpy()


def lagged_consumption(
    table: pd.DataFrame, quarters: pd.DataFrame, days: int
) -> np.ndarray:
    """Boiler load (MW) at the same Finnish clock time `days` days before each
    forecast quarter. Missing where the table has no load for that quarter.

    `quarters` has columns `timestamp` and `issue_time`, as from
    forecast_quarters. Raises if a lagged quarter is published after the issue
    time of its forecast.
    """
    lagged = same_clock_time_before(quarters["timestamp"], days)
    return known_values(table, "consumption_mw", lagged, quarters["issue_time"])


def load_level(
    table: pd.DataFrame,
    quarters: pd.DataFrame,
    first_day_before: int,
    last_day_before: int,
) -> np.ndarray:
    """The recent load level (MW) of each forecast quarter: the mean load over
    the market days from D-`first_day_before` to D-`last_day_before`, where D
    is the quarter's market day.

    Used as a flat benchmark forecast (mean_benchmarks in the config). A later
    model version divides the target and the lags by this level, because the
    capacity of the boiler fleet is not published and the level grows. The
    mean is over the quarters that have a load; prints how many levels had
    quarters without one.
    Missing only if no quarter of the window has a load. `quarters` has columns
    `market_day`, `timestamp` and `issue_time`, as from forecast_quarters.
    """
    levels = {}
    with_gaps = 0
    issue_times = quarters.groupby("market_day")["issue_time"].first()
    for day, issue_time in issue_times.items():
        # Market day D runs from 01:00 on D to 01:00 on D+1 in Finnish time.
        start = day - pd.Timedelta(days=first_day_before) + pd.Timedelta(hours=1)
        end = day - pd.Timedelta(days=last_day_before - 1) + pd.Timedelta(hours=1)
        window = pd.date_range(
            start.tz_localize(HELSINKI),
            end.tz_localize(HELSINKI),
            freq="15min",
            inclusive="left",
        ).tz_convert("UTC")
        load = known_values(table, "consumption_mw", pd.Series(window), issue_time)
        with_gaps += bool(np.isnan(load).any())
        levels[day] = np.nan if np.isnan(load).all() else np.nanmean(load)
    print(
        f"load_level: {with_gaps} of {len(levels)} market days have a window "
        f"with quarters without load; their level is the mean of the other "
        f"quarters"
    )
    return quarters["market_day"].map(levels).to_numpy()


def price_rank(prices: pd.Series, market_days: pd.Series) -> pd.Series:
    """The rank of each quarter's day-ahead price among the quarters of its
    market day: 1 for the cheapest. Quarters with the same price get their
    average rank, as the four quarters of an hour do before 1 October 2025,
    when they share the price of the hour. Known when the prices of the
    market day are published (see published_at).
    """
    return prices.groupby(market_days).rank(method="average")


def model_features(
    table: pd.DataFrame,
    quarters: pd.DataFrame,
    lag_days: list[int],
) -> pd.DataFrame:
    """The features of the gradient-boosted trees for each forecast quarter,
    one row per row of `quarters` (as from forecast_quarters), with the same
    index.

    - `hour`, `minute` (0, 15, 30 or 45), `weekday` (0 is Monday), `holiday`
      (0 or 1): Finnish clock time of the quarter start, because the boilers
      follow the Finnish day. Holidays are Finnish public holidays and
      Midsummer and Christmas Eves, from the `holidays` package. Known in
      advance.
    - `load_d<days>_mw`: the load at the same Finnish clock time `days` days
      before (see lagged_consumption), for each of `lag_days`.
    - `price_eur_mwh`: the day-ahead price of the quarter (before 1 October
      2025 the price of its hour), and `day_mean_price_eur_mwh`: the mean
      price over the quarters of market day D. Both are published at 12:45
      CET on D-1 (see published_at).
    - `price_rank`: the rank of the quarter's price within market day D (see
      price_rank), known with the prices.

    Every value read from `table` goes through known_values, which raises if
    it is published after the issue time.
    """
    local = quarters["timestamp"].dt.tz_convert(HELSINKI)
    finnish_holidays = holidays.country_holidays("FI")
    features = pd.DataFrame(index=quarters.index)
    features["hour"] = local.dt.hour
    features["minute"] = local.dt.minute
    features["weekday"] = local.dt.day_of_week
    features["holiday"] = [int(date in finnish_holidays) for date in local.dt.date]
    for days in lag_days:
        features[f"load_d{days}_mw"] = lagged_consumption(table, quarters, days)
    price = known_values(
        table, "price_eur_mwh", quarters["timestamp"], quarters["issue_time"]
    )
    features["price_eur_mwh"] = price
    features["day_mean_price_eur_mwh"] = (
        features["price_eur_mwh"].groupby(quarters["market_day"]).transform("mean")
    )
    features["price_rank"] = price_rank(
        features["price_eur_mwh"], quarters["market_day"]
    )
    return features
