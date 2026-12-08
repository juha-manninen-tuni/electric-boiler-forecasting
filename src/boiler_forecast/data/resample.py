"""Aggregation of the raw series to hourly resolution."""

import pandas as pd


def hourly_mean(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Average `column` over each UTC hour, with the number of values averaged.

    The mean is right for power in MW, for MWh/h, and for prices in EUR/MWh,
    where the hourly price is the equal-weighted mean of the 15-minute prices.
    Energy in MWh would be summed instead.

    Each value belongs to the hour in which its interval starts. The boiler
    data (Fingrid 371) has periods where timestamps are offset by some seconds
    from whole minutes, so a minute starting at 05:59:54 counts in hour 05.
    A partial hour is the mean of the values it has, and `<column>_count` shows
    how many that was. Hours between the first and the last value that have no
    values are kept with a missing mean and a count of 0, so gaps stay visible;
    nothing is filled.

    Returns columns `timestamp` (UTC, start of the hour), `column` and
    `<column>_count`.
    """
    grouped = data.groupby(data["timestamp"].dt.floor("h"))[column]
    hourly = pd.DataFrame({column: grouped.mean(), f"{column}_count": grouped.size()})
    hours = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    hourly = hourly.reindex(hours)
    hourly[f"{column}_count"] = hourly[f"{column}_count"].fillna(0).astype(int)
    return hourly.rename_axis("timestamp").reset_index()
