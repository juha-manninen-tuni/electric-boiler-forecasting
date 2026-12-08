"""Averaging the sources to hours, the hourly table that joins them, and checks
on it."""

import pandas as pd


def hourly_mean(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Average `column` over each UTC hour, with the number of minutes averaged.

    The mean is right for power in MW, for MWh/h, and for prices in EUR/MWh,
    where the hourly price is the equal-weighted mean of the 15-minute prices.
    Energy in MWh would be summed instead.

    Each value belongs to the minute and hour in which its interval starts. The
    boiler data (Fingrid 371) has periods where timestamps are offset by some
    seconds from whole minutes, so a minute starting at 05:59:54 counts in
    minute 05:59 and hour 05. On 25 days from March to August 2025 the source
    also has a second copy of the series a few seconds apart, so two values
    share a start minute; a value and its copy differ by a median of 0.04 MW,
    against about 1.1 MW between consecutive minutes.
    Values that share a start minute are therefore averaged first, so that
    every minute has the same weight in the hourly mean, and `<column>_count`
    is the number of distinct minutes, not of values. Prices and wind have at
    most one value per minute, so for them nothing changes.

    A partial hour is the mean of the minutes it has. Hours between the first
    and the last value that have no values are kept with a missing mean and a
    count of 0, so gaps stay visible; nothing is filled.

    Returns columns `timestamp` (UTC, start of the hour), `column` and
    `<column>_count`.
    """
    minutes = data.groupby(data["timestamp"].dt.floor("min"))[column].mean()
    grouped = minutes.groupby(minutes.index.floor("h"))
    hourly = pd.DataFrame({column: grouped.mean(), f"{column}_count": grouped.size()})
    hours = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    hourly = hourly.reindex(hours)
    hourly[f"{column}_count"] = hourly[f"{column}_count"].fillna(0).astype(int)
    return hourly.rename_axis("timestamp").reset_index()


def build_hourly_table(
    boiler: pd.DataFrame,
    prices: pd.DataFrame,
    wind_forecast: pd.DataFrame,
    wind: pd.DataFrame,
    temperature: pd.DataFrame,
) -> pd.DataFrame:
    """Join all sources into one row per UTC hour of the boiler data.

    `boiler`, `prices`, `wind_forecast` and `wind` are the tables of the
    readers, with value columns `consumption_mw`, `price_eur_mwh`,
    `wind_forecast_mw` and `wind_mw`. Each is averaged to hours with
    hourly_mean, which also adds a `<column>_count` column; the mean is right
    for power and for prices. `temperature` is already hourly, from
    national_weighted_temperature.

    The rows run from the first to the last hour of boiler data. A source that
    has no value for an hour leaves it missing; nothing is filled.
    """
    table = hourly_mean(boiler, "consumption_mw")
    sources = [
        (prices, "price_eur_mwh"),
        (wind_forecast, "wind_forecast_mw"),
        (wind, "wind_mw"),
    ]
    for data, column in sources:
        table = table.merge(hourly_mean(data, column), on="timestamp", how="left")
    return table.merge(temperature, on="timestamp", how="left")


def mask_short_hours(table: pd.DataFrame, min_minutes: int) -> pd.DataFrame:
    """Set the boiler load (`consumption_mw`, MW) to missing in hours measured
    from fewer than `min_minutes` distinct minutes (`consumption_mw_count`).

    The mean of a few minutes may not represent the hour, so such an hour is
    treated as unmeasured everywhere: it is not scored, not trained on and not
    used as a lagged feature. Prints how many hours were changed and returns a
    copy of the table.
    """
    short = table["consumption_mw"].notna() & (
        table["consumption_mw_count"] < min_minutes
    )
    table = table.copy()
    table.loc[short, "consumption_mw"] = float("nan")
    print(
        f"mask_short_hours: {short.sum()} hours with load measured from fewer "
        f"than {min_minutes} minutes set to missing"
    )
    return table


def gap_report(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Missing hours of each column: how many, in how many gaps, and the
    longest gap with its first hour (UTC)."""
    rows = {}
    for column in columns:
        missing = table[column].isna()
        # The id grows by one at every switch between missing and present, so
        # the missing hours of one gap share an id.
        gap_id = (missing != missing.shift()).cumsum()[missing]
        gaps = table["timestamp"][missing].groupby(gap_id).agg(["first", "size"])
        longest = gaps.loc[gaps["size"].idxmax()] if len(gaps) else None
        rows[column] = {
            "missing_hours": int(missing.sum()),
            "gaps": len(gaps),
            "longest_gap_hours": int(longest["size"]) if longest is not None else 0,
            "longest_gap_start": longest["first"] if longest is not None else None,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def unusual_local_days(timestamps: pd.Series) -> pd.Series:
    """Number of hours in each Finnish calendar day that does not have 24.

    In a regular UTC hourly series these should be only the DST changes: 23
    hours on the last Sunday of March and 25 on the last Sunday of October.
    The first and last day are left out, because the series may start or end
    within them. Raises if the timestamps are not a regular hourly series.
    """
    steps = timestamps.diff().dropna()
    if timestamps.duplicated().any() or (steps != pd.Timedelta(hours=1)).any():
        raise ValueError("timestamps are not a regular hourly series")
    days = timestamps.dt.tz_convert("Europe/Helsinki").dt.date
    hours_per_day = days.value_counts().sort_index().iloc[1:-1]
    return hours_per_day[hours_per_day != 24]
