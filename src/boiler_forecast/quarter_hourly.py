"""Bringing the sources to quarter-hours, the quarter-hourly table that joins
them, and checks on it.

The forecasts are for the 15-minute intervals of the day-ahead market, its
market time unit since 1 October 2025, so every source is brought to UTC
quarter-hours that start at 00, 15, 30 and 45 minutes past the hour.
"""

import pandas as pd


def quarter_mean(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Average `column` over each UTC quarter-hour, with the number of minutes
    averaged.

    The mean is right for power in MW and for MWh/h. Energy in MWh would be
    summed instead. Sources with one value per quarter (15-minute prices and
    wind) keep their value, with a count of 1.

    Each value belongs to the minute and quarter in which its interval starts.
    The boiler data (Fingrid 371) has periods where timestamps are offset by
    some seconds from whole minutes, so a minute starting at 05:59:54 counts in
    minute 05:59 and quarter 05:45. On 25 days from March to August 2025 the
    source also has a second copy of the series a few seconds apart, so two
    values share a start minute; a value and its copy differ by a median of
    0.04 MW, against about 1.1 MW between consecutive minutes.
    Values that share a start minute are therefore averaged first, so that
    every minute has the same weight in the quarter's mean, and
    `<column>_count` is the number of distinct minutes, not of values.

    A partial quarter is the mean of the minutes it has. Quarters between the
    first and the last value that have no values are kept with a missing mean
    and a count of 0, so gaps stay visible; nothing is filled.

    Returns columns `timestamp` (UTC, start of the quarter), `column` and
    `<column>_count`.
    """
    minutes = data.groupby(data["timestamp"].dt.floor("min"))[column].mean()
    grouped = minutes.groupby(minutes.index.floor("15min"))
    quarters = pd.DataFrame({column: grouped.mean(), f"{column}_count": grouped.size()})
    index = pd.date_range(quarters.index.min(), quarters.index.max(), freq="15min")
    quarters = quarters.reindex(index)
    quarters[f"{column}_count"] = quarters[f"{column}_count"].fillna(0).astype(int)
    return quarters.rename_axis("timestamp").reset_index()


def repeat_in_quarters(data: pd.DataFrame, name: str) -> pd.DataFrame:
    """Give each quarter-hour the values of the longer interval it lies in.

    `data` has columns `timestamp` (UTC, start of the interval),
    `resolution_min` (the length of the interval in minutes, 15 or 60) and
    value columns. A 60-minute row becomes four rows, starting 0, 15, 30 and
    45 minutes after it, with the same values; a 15-minute row is kept as it
    is. Returns the same columns without `resolution_min`, and prints how many
    60-minute rows were repeated; `name` labels the print.

    Used for the day-ahead prices up to market day 30 September 2025, when the
    market time unit was an hour: every quarter of the hour was traded at the
    hour's price, so the repeated value is the price that applied to the
    quarter, not an estimate. Used also for the hourly mean temperature, where
    each quarter gets the mean of its hour.
    """
    data = data.reset_index(drop=True)
    rows = data.loc[data.index.repeat(data["resolution_min"] // 15)]
    position = rows.groupby(level=0).cumcount().to_numpy()
    rows = rows.assign(
        timestamp=rows["timestamp"] + pd.to_timedelta(15 * position, unit="min")
    )
    print(
        f"repeat_in_quarters: {(data['resolution_min'] == 60).sum()} hourly "
        f"{name} values repeated in each of their four quarters"
    )
    return rows.drop(columns="resolution_min").reset_index(drop=True)


def build_quarter_hourly_table(
    boiler: pd.DataFrame,
    prices: pd.DataFrame,
    wind_forecast: pd.DataFrame,
    wind: pd.DataFrame,
    temperature: pd.DataFrame,
    temperature_forecast: pd.DataFrame,
) -> pd.DataFrame:
    """Join all sources into one row per UTC quarter-hour of the boiler data.

    `boiler`, `prices`, `wind_forecast` and `wind` are the tables of the
    readers, with value columns `load_mw`, `price_eur_mwh`,
    `wind_forecast_mw` and `wind_mw`. Each is averaged to quarters with
    quarter_mean, which also adds a `<column>_count` column. The prices are
    hourly up to market day 30 September 2025 and are first repeated in each
    quarter of their hour (repeat_in_quarters). `temperature` is hourly, from
    national_weighted_temperature, and is repeated in each quarter of its
    hour. `temperature_forecast` is hourly too, with the value column
    `temperature_forecast_c` (meps.national_forecast), and is repeated in the
    same way.

    The rows run from the first to the last quarter of boiler data. A source
    that has no value for a quarter leaves it missing; nothing is filled.
    """
    table = quarter_mean(boiler, "load_mw")
    sources = [
        (repeat_in_quarters(prices, "price"), "price_eur_mwh"),
        (wind_forecast, "wind_forecast_mw"),
        (wind, "wind_mw"),
    ]
    for data, column in sources:
        table = table.merge(quarter_mean(data, column), on="timestamp", how="left")
    temperature = repeat_in_quarters(
        temperature.assign(resolution_min=60), "temperature"
    )
    table = table.merge(temperature, on="timestamp", how="left")
    temperature_forecast = repeat_in_quarters(
        temperature_forecast.assign(resolution_min=60), "temperature forecast"
    )
    return table.merge(temperature_forecast, on="timestamp", how="left")


def mask_short_quarters(table: pd.DataFrame, min_minutes: int) -> pd.DataFrame:
    """Set the boiler load (`load_mw`, MW) to missing in quarters
    measured from fewer than `min_minutes` distinct minutes
    (`load_mw_count`).

    The mean of a few minutes may not represent the quarter, so such a quarter
    is treated as unmeasured everywhere: it is not scored, not trained on and
    not used as a lagged feature. Prints how many quarters were changed and
    returns a copy of the table.
    """
    short = table["load_mw"].notna() & (table["load_mw_count"] < min_minutes)
    table = table.copy()
    table.loc[short, "load_mw"] = float("nan")
    print(
        f"mask_short_quarters: {short.sum()} quarters with load measured from "
        f"fewer than {min_minutes} minutes set to missing"
    )
    return table


def gap_report(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Missing quarters of each column: how many, in how many gaps, and the
    longest gap with its first quarter (UTC)."""
    rows = {}
    for column in columns:
        missing = table[column].isna()
        # The id grows by one at every switch between missing and present, so
        # the missing quarters of one gap share an id.
        gap_id = (missing != missing.shift()).cumsum()[missing]
        gaps = table["timestamp"][missing].groupby(gap_id).agg(["first", "size"])
        longest = gaps.loc[gaps["size"].idxmax()] if len(gaps) else None
        rows[column] = {
            "missing_quarters": int(missing.sum()),
            "gaps": len(gaps),
            "longest_gap_quarters": (
                int(longest["size"]) if longest is not None else 0
            ),
            "longest_gap_start": longest["first"] if longest is not None else None,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def unusual_local_days(timestamps: pd.Series) -> pd.Series:
    """Number of quarters in each Finnish calendar day that does not have 96.

    In a regular UTC quarter-hourly series these should be only the DST
    changes: 92 quarters on the last Sunday of March and 100 on the last
    Sunday of October. The first and last day are left out, because the series
    may start or end within them. Raises if the timestamps are not a regular
    quarter-hourly series.
    """
    steps = timestamps.diff().dropna()
    if timestamps.duplicated().any() or (steps != pd.Timedelta(minutes=15)).any():
        raise ValueError("timestamps are not a regular quarter-hourly series")
    days = timestamps.dt.tz_convert("Europe/Helsinki").dt.date
    quarters_per_day = days.value_counts().sort_index().iloc[1:-1]
    return quarters_per_day[quarters_per_day != 96]
