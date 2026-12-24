"""Timing of the forecasts, when each source is published, and the features
built from what is known at the issue time.

A forecast is issued on day D-1 at the issue hour (UTC, from the config) for
the quarter-hours of day-ahead market day D, the market time unit of the
day-ahead market since 1 October 2025. Market days follow CET, which is always
one hour behind Finnish time (both change to and from summer time at 01:00
UTC), so market day D runs from 01:00 on D to 01:00 on D+1 in Finnish time.
Days are naive dates (pandas Timestamps at midnight without a time zone).
"""

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

HELSINKI = "Europe/Helsinki"


def market_day_starts(day: pd.Timestamp) -> pd.DatetimeIndex:
    """The UTC starts of the quarters of market day `day` (a naive date), which
    runs from 01:00 on `day` to 01:00 on the next day in Finnish time."""
    start = (day + pd.Timedelta(hours=1)).tz_localize(HELSINKI)
    end = (day + pd.Timedelta(days=1, hours=1)).tz_localize(HELSINKI)
    quarters = pd.date_range(start, end, freq="15min", inclusive="left")
    return quarters.tz_convert("UTC")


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
        issue_day = day - pd.Timedelta(days=issue_days_before)
        issue = issue_day + pd.Timedelta(hours=issue_hour_utc)
        frames.append(
            pd.DataFrame(
                {
                    "market_day": day,
                    "timestamp": market_day_starts(day),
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


def published_at(table: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """When each value of the quarter-hourly table became public (UTC), for
    the columns that are used as features. A feature built at an issue time may
    use a value only if its publication time is at or before the issue time.
    `settings` is the config's `features`, which holds the publication delays.

    - `load_mw` (Fingrid 371): updated every minute, so a quarter is
      complete at its end and taken as public `settings["load_delay_minutes"]`
      later. Fingrid documents no publication delay, so the config sets a
      conservative one. Every load-derived feature, benchmark and training
      target follows it.
    - `price_eur_mwh` (ENTSO-E): the prices of market day D at 12:45 CET on
      D-1, which is 13:45 Finnish time.
    - `wind_forecast_mw` (Fingrid 246): the forecast for Finnish calendar day
      F at 10:00 UTC on F-1 (see the fingrid module).
    - `temperature_forecast_c` (MEPS, 06 UTC run of D-1): the hours of market
      day D, by 12:00 UTC on D-1. MET Norway documents no publication time, so
      this is an upper bound: meps.read_meps_temperatures skips a run whose
      files were created after the issue time.
    - `national_weighted_temperature_c` (FMI): an hourly mean, repeated in the
      quarters of its hour, is complete at the end of the hour and taken as
      public `settings["temperature_delay_hours"]` later. FMI does not
      document the delay, so the config sets a conservative one.

    Measured wind is left out until it is used. Returns one column of UTC
    timestamps for each of the columns above.
    """
    timestamps = table["timestamp"]
    finnish_day = timestamps.dt.tz_convert(HELSINKI).dt.tz_localize(None)
    finnish_day = finnish_day.dt.normalize()
    price_day_before = market_day(timestamps) - pd.Timedelta(days=1)
    wind_day_before = finnish_day - pd.Timedelta(days=1)
    load_delay = pd.Timedelta(minutes=settings["load_delay_minutes"])
    temperature_delay = pd.Timedelta(hours=settings["temperature_delay_hours"])
    return pd.DataFrame(
        {
            "load_mw": timestamps + pd.Timedelta(minutes=15) + load_delay,
            "price_eur_mwh": (price_day_before + pd.Timedelta(hours=13, minutes=45))
            .dt.tz_localize(HELSINKI)
            .dt.tz_convert("UTC"),
            "wind_forecast_mw": (
                wind_day_before + pd.Timedelta(hours=10)
            ).dt.tz_localize("UTC"),
            "temperature_forecast_c": (
                price_day_before + pd.Timedelta(hours=12)
            ).dt.tz_localize("UTC"),
            "national_weighted_temperature_c": timestamps.dt.floor("h")
            + pd.Timedelta(hours=1)
            + temperature_delay,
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
    settings: dict,
) -> np.ndarray:
    """Values of `column` at the quarters `timestamps` (UTC starts), read for
    forecasts issued at `issue_times` (one per timestamp, or one for all).
    Missing where the table has no value for a quarter. `settings` is the
    config's `features`, with the publication delays (see published_at).

    Every feature reads the quarter-hourly table through this function, so
    that this is the one place where availability is checked: it raises if a
    value is published (see published_at) after the issue time of its
    forecast, so a lag or window set too close to the forecast day in the
    config stops the run.
    """
    timestamps = pd.Series(timestamps).reset_index(drop=True)
    published = published_at(pd.DataFrame({"timestamp": timestamps}), settings)[column]
    if (published.to_numpy() > np.asarray(issue_times)).any():
        raise ValueError(f"{column} is used where it is not known at the issue time")
    values = table.set_index("timestamp")[column]
    return values.reindex(timestamps).to_numpy()


def lagged_load(
    table: pd.DataFrame, quarters: pd.DataFrame, days: int, settings: dict
) -> np.ndarray:
    """Boiler load (MW) at the same Finnish clock time `days` days before each
    forecast quarter. Missing where the table has no load for that quarter.

    `quarters` has columns `timestamp` and `issue_time`, as from
    forecast_quarters; `settings` is the config's `features`. Raises if a
    lagged quarter is published after the issue time of its forecast.
    """
    lagged = same_clock_time_before(quarters["timestamp"], days)
    return known_values(table, "load_mw", lagged, quarters["issue_time"], settings)


def load_level(
    table: pd.DataFrame,
    quarters: pd.DataFrame,
    first_day_before: int,
    last_day_before: int,
    settings: dict,
) -> np.ndarray:
    """The recent load level (MW) of each forecast quarter: the mean load over
    the market days from D-`first_day_before` to D-`last_day_before`, where D
    is the quarter's market day.

    Used as a flat benchmark forecast (mean_benchmarks in the config), as the
    feature `load_last_week_mean_mw` (model_features) and as the level of the
    level-relative experiments (to_level_relative), because the capacity of the
    boiler fleet is not published and the level grows. The mean is over the
    quarters that have a load; prints how many levels had quarters without one.
    Missing only if no quarter of the window has a load. `quarters` has columns
    `market_day`, `timestamp` and `issue_time`, as from forecast_quarters;
    `settings` is the config's `features`.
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
        load = known_values(table, "load_mw", pd.Series(window), issue_time, settings)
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


def week_mean_price(
    table: pd.DataFrame, quarters: pd.DataFrame, settings: dict
) -> np.ndarray:
    """The mean day-ahead price (EUR/MWh) over the `settings["recent_days"]` market
    days before each forecast quarter's market day D, up to D-1.

    The prices of D-1 were published on D-2, so the whole window is known at the
    issue time. The mean is over the quarters that have a price; prints how many
    windows had quarters without one, which happens at the start of the data.
    Missing only if no quarter of the window has a price. `quarters` has columns
    `market_day` and `issue_time`, as from forecast_quarters; `settings` is the
    config's `features`.
    """
    means = {}
    with_gaps = 0
    issue_times = quarters.groupby("market_day")["issue_time"].first()
    for day, issue_time in issue_times.items():
        window = pd.concat(
            [
                pd.Series(market_day_starts(day - pd.Timedelta(days=days)))
                for days in range(settings["recent_days"], 0, -1)
            ]
        )
        price = known_values(table, "price_eur_mwh", window, issue_time, settings)
        with_gaps += bool(np.isnan(price).any())
        means[day] = np.nan if np.isnan(price).all() else np.nanmean(price)
    print(
        f"week_mean_price: {with_gaps} of {len(means)} market days have a window "
        f"with quarters without a price; their mean is over the other quarters"
    )
    return quarters["market_day"].map(means).to_numpy()


def recent_values(
    table: pd.DataFrame, quarters: pd.DataFrame, settings: dict
) -> pd.DataFrame:
    """Day-level features of each forecast quarter's market day D, from the
    values known at its issue time. One row per row of `quarters` (as from
    forecast_quarters), with the same index:

    - `load_d1_known_mean_mw`: the mean load of the quarters of market day D-1
      published by the issue time (see published_at; with a load delay of 15
      minutes, in winter 01:00 to 13:45 Finnish time, 51 quarters), over the
      quarters with a load. Missing if none has.
    - `load_last_known_mw`: the load of the latest quarter published by the
      issue time. If that quarter has no load (a masked or missing quarter),
      the latest one with a load among the last
      `settings["max_last_known_lag_quarters"]` published quarters is used;
      missing if none of them has a load, so that a long outage cannot pass
      off an old value as the latest. The masked quarter itself stays
      masked.
    - `energy_d2_mwh`: the energy of market day D-2: 0.25 h times its number
      of quarters (92, 96 or 100) times the mean load of the quarters with a
      load. Missing if more than `settings["max_missing_quarters_d2"]`
      quarters have no load. A single masked quarter would otherwise remove
      the day, and the forecasts of every model for it, from the comparison.
    - `temperature_last_24h_mean_c`: the mean national weighted temperature of
      the 24 hours that end `settings["temperature_delay_hours"]` before the
      issue time, the latest hours published by then (see published_at), over
      the hours with a value. Missing if none has.
    - `cheap_quarters_d2`: the number of quarters of market day D-2 with a
      price below `settings["cheap_price_eur_mwh"]`. Before 1 October 2025
      the four quarters of an hour share one price, so the count moves in
      fours. A price feature: storage proxy of how much cheap energy the
      fleet could take two days before.

    Prints how many market days have gaps in each feature.
    """
    delay = pd.Timedelta(hours=settings["temperature_delay_hours"])
    quarter = pd.Timedelta(minutes=15)
    load_delay = pd.Timedelta(minutes=settings["load_delay_minutes"])
    rows = {}
    gaps = {
        "load_d1": 0,
        "last_earlier": 0,
        "last": 0,
        "energy_d2": 0,
        "no_energy": 0,
        "temperature": 0,
    }
    issue_times = quarters.groupby("market_day")["issue_time"].first()
    for day, issue in issue_times.items():
        d1 = market_day_starts(day - pd.Timedelta(days=1))
        d1 = pd.Series(d1[d1 + quarter + load_delay <= issue])
        d2 = pd.Series(market_day_starts(day - pd.Timedelta(days=2)))
        hours = pd.Series(
            pd.date_range(
                issue - delay - pd.Timedelta(hours=24),
                issue - delay,
                freq="15min",
                inclusive="left",
            )
        )
        load_d1 = known_values(table, "load_mw", d1, issue, settings)
        # The last published quarters of D-1, the latest last.
        recent = load_d1[-settings["max_last_known_lag_quarters"] :]
        with_load = recent[~np.isnan(recent)]
        load_d2 = known_values(table, "load_mw", d2, issue, settings)
        price_d2 = known_values(table, "price_eur_mwh", d2, issue, settings)
        temperature = known_values(
            table, "national_weighted_temperature_c", hours, issue, settings
        )
        gaps["load_d1"] += bool(np.isnan(load_d1).any())
        gaps["last_earlier"] += bool(np.isnan(recent[-1])) and len(with_load) > 0
        gaps["last"] += len(with_load) == 0
        missing_d2 = np.isnan(load_d2).sum()
        no_energy = missing_d2 > settings["max_missing_quarters_d2"]
        gaps["energy_d2"] += bool(missing_d2) and not no_energy
        gaps["no_energy"] += bool(no_energy)
        gaps["temperature"] += bool(np.isnan(temperature).any())
        rows[day] = {
            "load_d1_known_mean_mw": np.nan
            if np.isnan(load_d1).all()
            else np.nanmean(load_d1),
            "load_last_known_mw": with_load[-1] if len(with_load) else np.nan,
            "energy_d2_mwh": np.nan
            if no_energy
            else 0.25 * len(load_d2) * np.nanmean(load_d2),
            "temperature_last_24h_mean_c": np.nan
            if np.isnan(temperature).all()
            else np.nanmean(temperature),
            "cheap_quarters_d2": np.nan
            if np.isnan(price_d2).any()
            else (price_d2 < settings["cheap_price_eur_mwh"]).sum(),
        }
    print(
        f"recent_values: of {len(rows)} market days, {gaps['load_d1']} have "
        f"known quarters of D-1 without load (mean of the others), "
        f"{gaps['last_earlier']} no load in the latest known quarter (an earlier "
        f"one of the last {settings['max_last_known_lag_quarters']} used), "
        f"{gaps['last']} no load in any of them (missing), "
        f"{gaps['energy_d2']} at most {settings['max_missing_quarters_d2']} "
        f"quarters of D-2 without load (energy from the mean of the others), "
        f"{gaps['no_energy']} more (energy missing) "
        f"and {gaps['temperature']} hours without temperature (mean of the "
        f"others)"
    )
    by_day = pd.DataFrame.from_dict(rows, orient="index")
    return by_day.reindex(quarters["market_day"]).set_axis(quarters.index)


def model_features(
    table: pd.DataFrame,
    quarters: pd.DataFrame,
    lag_days: list[int],
    settings: dict,
) -> pd.DataFrame:
    """The candidate features of the models for each forecast quarter, one row
    per row of `quarters` (as from forecast_quarters), with the same index.
    `settings` is the config's `features`.

    - `hour`, `minute` (0, 15, 30 or 45), `weekday` (0 is Monday), `holiday`
      (0 or 1): Finnish clock time of the quarter start, because the boilers
      follow the Finnish day. Holidays are Finnish public holidays and
      Midsummer and Christmas Eves, from the `holidays` package. Known in
      advance.
    - `load_d<days>_mw`: the load at the same Finnish clock time `days` days
      before (see lagged_load), for each of `lag_days`.
    - `price_eur_mwh`: the day-ahead price of the quarter (before 1 October
      2025 the price of its hour), and `day_mean_price_eur_mwh`: the mean
      price over the quarters of market day D. Both are published at 12:45
      CET on D-1 (see published_at).
    - `price_rank`: the rank of the quarter's price within market day D (see
      price_rank), known with the prices.
    - Relative prices of market day D: `price_minus_day_min_eur_mwh`, the
      price above the cheapest quarter of the day; `negative_price` (0 or 1);
      `cheapest_n`, 1 for the `settings["cheapest_n"]` cheapest quarters (a
      price rank at most N; tied quarters share their average rank).
    - `day_mean_price_minus_week_eur_mwh`: the mean price of market day D minus
      the mean price of the `settings["recent_days"]` (7) days before it
      (week_mean_price). It shows whether D is cheap compared with recent days.
    - `load_last_week_mean_mw`: the mean load of the `settings["recent_days"]`
      latest complete market days, D-8 to D-2 (load_level).
    - Day-level price summaries of market day D, the same for every quarter
      of the day (for the daily energy stage of the two-stage model, plan D4):
      `day_min_price_eur_mwh`, the cheapest price of the day, and
      `cheap_quarters_d`, the number of its quarters below
      `settings["cheap_price_eur_mwh"]`.
    - The day-level features of recent_values: recent load, temperature and
      the storage proxy `cheap_quarters_d2`.
    - `heating_degrees_last_24h_c`: max(base - T, 0), with T the
      `temperature_last_24h_mean_c` of recent_values and base
      `settings["heating_degree_base_c"]` (17 °C, the base of FMI's heating
      degree days, without FMI's seasonal rule; decision log, 17 December
      2026). Missing where T is missing.
    - `heating_degrees_forecast_c`: max(base - T, 0), with T the mean MEPS
      forecast of the national weighted temperature over market day D, from the
      06 UTC run of D-1. Missing for a day without a usable run.

    Every price-derived feature is a price feature: the prices, the relative
    prices, the comparison with the week before and `cheap_quarters_d2`. Every
    value read from `table` goes through known_values, which raises if it is
    published after the issue time.
    """
    local = quarters["timestamp"].dt.tz_convert(HELSINKI)
    finnish_holidays = holidays.country_holidays("FI")
    features = pd.DataFrame(index=quarters.index)
    features["hour"] = local.dt.hour
    features["minute"] = local.dt.minute
    features["weekday"] = local.dt.day_of_week
    features["holiday"] = [int(date in finnish_holidays) for date in local.dt.date]
    for days in lag_days:
        features[f"load_d{days}_mw"] = lagged_load(table, quarters, days, settings)
    price = known_values(
        table, "price_eur_mwh", quarters["timestamp"], quarters["issue_time"], settings
    )
    features["price_eur_mwh"] = price
    features["day_mean_price_eur_mwh"] = (
        features["price_eur_mwh"].groupby(quarters["market_day"]).transform("mean")
    )
    features["price_rank"] = price_rank(
        features["price_eur_mwh"], quarters["market_day"]
    )
    features["day_mean_price_minus_week_eur_mwh"] = features[
        "day_mean_price_eur_mwh"
    ] - week_mean_price(table, quarters, settings)
    features["load_last_week_mean_mw"] = load_level(
        table, quarters, settings["recent_days"] + 1, 2, settings
    )
    day_min = features["price_eur_mwh"].groupby(quarters["market_day"]).transform("min")
    features["price_minus_day_min_eur_mwh"] = features["price_eur_mwh"] - day_min
    features["negative_price"] = (features["price_eur_mwh"] < 0).astype(int)
    features["cheapest_n"] = (features["price_rank"] <= settings["cheapest_n"]).astype(
        int
    )
    features["day_min_price_eur_mwh"] = day_min
    is_cheap = features["price_eur_mwh"] < settings["cheap_price_eur_mwh"]
    features["cheap_quarters_d"] = is_cheap.groupby(quarters["market_day"]).transform(
        "sum"
    )
    features = pd.concat([features, recent_values(table, quarters, settings)], axis=1)
    features["heating_degrees_last_24h_c"] = (
        settings["heating_degree_base_c"] - features["temperature_last_24h_mean_c"]
    ).clip(lower=0)
    forecast = pd.Series(
        known_values(
            table,
            "temperature_forecast_c",
            quarters["timestamp"],
            quarters["issue_time"],
            settings,
        ),
        index=quarters.index,
    )
    day_forecast = forecast.groupby(quarters["market_day"]).transform("mean")
    features["heating_degrees_forecast_c"] = (
        settings["heating_degree_base_c"] - day_forecast
    ).clip(lower=0)
    without_forecast = quarters.loc[day_forecast.isna(), "market_day"].nunique()
    print(
        f"model_features: {without_forecast} of {quarters['market_day'].nunique()} "
        f"market days have no temperature forecast (heating degrees missing)"
    )
    return features


def read_capacity_steps(path: Path) -> pd.DataFrame:
    """The capacity steps of docs/boiler_capacity_steps.csv (plan D1), one
    row per project with a `Step date`: columns `step_date` and
    `capacity_mw`. Projects without a step date (planned, not confirmed) and
    the footnote row are left out; prints how many projects."""
    table = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    projects = table[table["Capacity MW"].notna()]
    dated = projects[projects["Step date"].notna()]
    print(
        f"read_capacity_steps: {len(dated)} of {len(projects)} rows have a step "
        f"date; the others are planned and not counted"
    )
    return pd.DataFrame(
        {
            "step_date": pd.to_datetime(dated["Step date"]).to_numpy(),
            "capacity_mw": dated["Capacity MW"].astype(float).to_numpy(),
        }
    )


def capacity_from_steps(
    days: pd.Series, steps: pd.DataFrame, issue_days_before: int
) -> np.ndarray:
    """The boiler capacity (MW) known at the issue time of each market day
    in `days`: the sum of `capacity_mw` of the `steps` (read_capacity_steps)
    dated before the issue day. A step date is the day its source was
    public, at an unknown hour, so a step dated on the issue day D-1 is
    counted only from market day D+1 on (with `issue_days_before` 1)."""
    issue_day = days - pd.Timedelta(days=issue_days_before)
    dates = steps["step_date"].to_numpy()
    mw = steps["capacity_mw"].to_numpy()
    return np.array([mw[dates < day].sum() for day in issue_day.to_numpy()])


def running_max_proxy(
    table: pd.DataFrame,
    quarters: pd.DataFrame,
    quantile: float,
    window_days: int,
    settings: dict,
) -> np.ndarray:
    """The capacity proxy of plan D2 for each forecast quarter: the running
    maximum, over the `window_days` market days up to D-2, of each day's
    `quantile` of the quarter load, every load read through known_values with
    the issue time of D. It rises only when the boilers run near full power,
    so it is a lower bound on the capacity of the measured fleet. The window
    is bounded because the Giacomini-White test does not allow forecasts that
    use an ever longer history (see evaluation.giacomini_white).

    `quarters` (as from forecast_quarters) must cover consecutive market
    days, because the daily values of D-1 are used again for D; raises
    otherwise. The window starts at the earliest two days before the first
    market day of `quarters`. Missing until the first day with load.
    `settings` is the config's `features`.
    """
    issue_times = quarters.groupby("market_day")["issue_time"].first()
    if (issue_times.index.to_series().diff().dropna() != pd.Timedelta(days=1)).any():
        raise ValueError("running_max_proxy needs consecutive market days")
    daily = []  # the quantile of each day's load, up to D-2
    proxy = {}
    for day, issue_time in issue_times.items():
        day_2 = market_day_starts(day - pd.Timedelta(days=2))
        load = known_values(table, "load_mw", pd.Series(day_2), issue_time, settings)
        daily.append(np.nan if np.isnan(load).all() else np.nanquantile(load, quantile))
        # fmax ignores missing days; the maximum is missing if all days are.
        proxy[day] = np.fmax.reduce(daily[-window_days:])
    return quarters["market_day"].map(proxy).to_numpy()


def to_normalised(
    frame: pd.DataFrame, proxy: np.ndarray, min_proxy_mw: float
) -> pd.DataFrame:
    """A copy of `frame` (quarters with their model_features and `actual_mw`)
    with the target and every load feature divided by the capacity `proxy`
    (MW, one value per row, from running_max_proxy): `actual_mw`, the
    LOAD_MW_FEATURES and `energy_d2_mwh`. from_normalised is the inverse for
    the forecast. Raises if any proxy is below `min_proxy_mw`, rather than
    divide by a value near zero.
    """
    low = int((proxy < min_proxy_mw).sum())
    if low:
        raise ValueError(f"{low} rows have a capacity proxy below {min_proxy_mw} MW")
    normalised = frame.copy()
    for column in ["actual_mw", *LOAD_MW_FEATURES, "energy_d2_mwh"]:
        normalised[column] = frame[column] / proxy
    return normalised


def from_normalised(forecast: np.ndarray, proxy: np.ndarray) -> np.ndarray:
    """The load forecast (MW) from a forecast divided by `proxy`: the inverse
    of to_normalised."""
    return forecast * proxy


# The load features in MW of model_features, which the level-relative
# experiments (plan D3) express relative to the recent level and the
# normalised experiments (plan D2) divide by the capacity proxy;
# energy_d2_mwh is handled with them.
LOAD_MW_FEATURES = [
    "load_d2_mw",
    "load_d7_mw",
    "load_d1_known_mean_mw",
    "load_last_known_mw",
    "load_last_week_mean_mw",
]


def to_level_relative(frame: pd.DataFrame, level: np.ndarray) -> pd.DataFrame:
    """A copy of `frame` (quarters with their model_features and `actual_mw`)
    with the target and every load feature relative to the recent `level`
    (MW, one value per row, from load_level), in the difference form of plan
    D3: `actual_mw` and the LOAD_MW_FEATURES minus the level, and
    `energy_d2_mwh` minus the energy the level gives over market day D-2
    (level × 0.25 h × the quarters of D-2). A larger fleet then moves the
    level, not the relationships the model learns. from_level_relative is the
    inverse for the forecast.
    """
    relative = frame.copy()
    relative["actual_mw"] = frame["actual_mw"] - level
    for column in LOAD_MW_FEATURES:
        relative[column] = frame[column] - level
    hours_d2 = 0.25 * market_day_quarters(frame["market_day"] - pd.Timedelta(days=2))
    relative["energy_d2_mwh"] = frame["energy_d2_mwh"] - level * hours_d2
    return relative


def from_level_relative(forecast: np.ndarray, level: np.ndarray) -> np.ndarray:
    """The load forecast (MW) from a forecast relative to `level`: the
    inverse of to_level_relative."""
    return forecast + level


# The realised temperature of market day D, as a perfect temperature forecast.
REALISED_TEMPERATURE = "realised_temperature_d_mean_c"


def perfect_temperature(table: pd.DataFrame, quarters: pd.DataFrame) -> np.ndarray:
    """The realised mean national weighted temperature of each forecast
    quarter's market day D, over the hours with a value (missing if none).

    It is observed only after the issue time, so it is read from the table
    directly: known_values would refuse it. Use it only through
    experiment_inputs, as a perfect temperature forecast in a named
    experiment (realised values replace forecasts only in a named
    experiment). It is a diagnostic of how much a perfect temperature
    forecast would add, outside the model choice.
    """
    temperature = table.set_index("timestamp")["national_weighted_temperature_c"]
    by_quarter = pd.Series(
        temperature.reindex(quarters["timestamp"]).to_numpy(), index=quarters.index
    )
    return by_quarter.groupby(quarters["market_day"]).transform("mean").to_numpy()


def experiment_columns(
    name: str, experiment: dict, feature_groups: dict, price_groups: list[str]
) -> list[str]:
    """The feature columns of the named experiment `name`: the columns of its
    `feature_groups`, in the order listed. Raises if an experiment whose name
    contains "without_prices" lists one of the `price_groups`, because the
    models without prices use no price-derived feature.
    """
    groups = experiment["feature_groups"]
    if "without_prices" in name and set(groups) & set(price_groups):
        raise ValueError(f"{name} lists a price group: {groups}")
    return [column for group in groups for column in feature_groups[group]]


def experiment_inputs(
    data: pd.DataFrame,
    table: pd.DataFrame,
    quarters: pd.DataFrame,
    experiment: dict,
    columns: list[str],
) -> pd.DataFrame:
    """The input rows of one named experiment with feature `columns` (from
    experiment_columns): `data` (the quarters and their model_features), with
    the column REALISED_TEMPERATURE added only if the experiment sets
    `perfect_temperature: true`. Raises if any other experiment uses that
    column, so that the realised temperature of D can reach a model only
    through the explicit switch.
    """
    if experiment.get("perfect_temperature") is True:
        return data.assign(
            **{REALISED_TEMPERATURE: perfect_temperature(table, quarters)}
        )
    if REALISED_TEMPERATURE in columns:
        raise ValueError(
            f"{REALISED_TEMPERATURE} is not known at the issue time; only an "
            f"experiment with perfect_temperature: true may use it"
        )
    return data
