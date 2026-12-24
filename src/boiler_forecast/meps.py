"""Temperature forecasts of MET Norway's MEPS weather model, as saved by
scripts/fetch_meps_temperature.py.

Source facts that the functions below rely on, checked on 23 December 2026:

- The files hold `air_temperature_2m` in K from the control member of the
  06 UTC run, at the grid point nearest to each FMI station. The model grid is
  2.5 km, and the 15 points are 0.3 to 1.5 km from their stations.
- Times are UTC, in seconds since 1970. Lead times are hourly, 0 to 41 h. A
  value is the temperature AT its valid time: the file attributes name no
  averaging period.
- The fill value is 9.96921E36.
- Publication: in 12 runs from 3 December 2024 to 15 November 2026 the files
  were created by 08:11 UTC, almost four hours before the 12:00 UTC issue time.
  MET Norway does not document a publication time, so the fetch script saves the
  creation time of the lead time 41 h file of every run, and
  read_meps_temperatures skips a run created after the issue time. The runs of
  2 to 11 February 2026 lack that file, so theirs comes from the combined file.
- MET Norway's changelog has no MEPS model upgrade after March 2021, but it may
  be incomplete, so a change of model version cannot be ruled out.

These are forecasts as they were issued, so unlike the FMI observations they
can be used for the forecast day itself.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from boiler_forecast.features import market_day
from boiler_forecast.fmi import national_weighted_temperature

EARTH_RADIUS_KM = 6371
LEAD_TIMES = 42  # 0 to 41 h


def parse_grid(text: str) -> np.ndarray:
    """Parse the OPeNDAP text of a 2-D array (`latitude` or `longitude`, in
    degrees) into an array with the dimensions (y, x).

    Each row of the array is one line: `[<y index>], <value>, <value>, ...`.
    """
    rows = [line.split(",")[1:] for line in text.splitlines() if line.startswith("[")]
    return np.array(rows, dtype=float)


def nearest_grid_point(
    latitudes: np.ndarray, longitudes: np.ndarray, latitude: float, longitude: float
) -> tuple[int, int, float]:
    """Return the indices y and x of the grid point nearest to a place, and its
    great-circle distance in km (haversine formula). Coordinates are in degrees."""
    lat1, lon1 = np.radians(latitudes), np.radians(longitudes)
    lat2, lon2 = np.radians(latitude), np.radians(longitude)
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    distances = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    y, x = np.unravel_index(distances.argmin(), distances.shape)
    return int(y), int(x), float(distances[y, x])


def parse_forecast(text: str) -> tuple[pd.Timestamp, pd.DataFrame]:
    """Parse the OPeNDAP text of one station into its run time (UTC) and a table
    with columns `valid_time` (UTC) and `temperature_c` (converted from K)."""
    run_time = re.search(r"^forecast_reference_time, (.+)$", text, re.MULTILINE)[1]
    kelvin = re.findall(r"^\[\d+\]\[0\]\[0\], (.+)$", text, re.MULTILINE)
    times = re.search(r"^air_temperature_2m\.time\[\d+\]\n(.+)$", text, re.MULTILINE)[1]
    table = pd.DataFrame(
        {
            "valid_time": pd.to_datetime(
                [float(time) for time in times.split(",")], unit="s", utc=True
            ),
            "temperature_c": np.array(kelvin, dtype=float) - 273.15,
        }
    )
    return pd.to_datetime(float(run_time), unit="s", utc=True), table


def read_meps_temperatures(paths: list[Path], issue_hour_utc: int) -> pd.DataFrame:
    """Read the run files of one download into columns `run_time` (UTC),
    `valid_time` (UTC), `fmisid` and `temperature_c`, sorted in that order of
    run, station and valid time.

    `paths` may include the two grid files (.txt) of the manifest, which are
    skipped. `issue_hour_utc` (from the config) is the hour of the run date at
    which the forecast for the next market day is issued. A run created after
    the issue time was not available for that forecast, so it is skipped and
    printed, and its market day has no temperature forecast.

    Raises if the run time differs from the file name, if a series does not have
    42 hourly steps from the run time, if a value is a fill value or outside -60
    to +45 C, or if a run is read twice.
    """
    tables = []
    for path in paths:
        if path.suffix != ".json":
            continue
        # The file name ends in the run time, for example 20250115T06Z.
        run_time = pd.to_datetime(path.stem.split("_")[-1], format="%Y%m%dT%HZ")
        run_time = run_time.tz_localize("UTC")
        run = json.loads(path.read_text(encoding="utf-8"))
        issue_time = run_time.normalize() + pd.Timedelta(hours=issue_hour_utc)
        if pd.Timestamp(run["created"]) > issue_time:
            print(f"{path.name}: skipped, created too late at {run['created']}")
            continue
        steps = pd.date_range(run_time, periods=LEAD_TIMES, freq="h")
        for fmisid, response in run["stations"].items():
            text_run_time, table = parse_forecast(response["text"])
            if text_run_time != run_time:
                raise ValueError(f"{path.name} holds the run of {text_run_time}")
            if list(table["valid_time"]) != list(steps):
                raise ValueError(f"{path.name}, {fmisid}: not 42 hourly steps")
            if not table["temperature_c"].between(-60, 45).all():
                raise ValueError(f"{path.name}, {fmisid}: fill or impossible value")
            tables.append(table.assign(run_time=run_time, fmisid=int(fmisid)))
    forecasts = pd.concat(tables)
    if forecasts.duplicated(["run_time", "fmisid", "valid_time"]).any():
        raise ValueError("a station has the same valid time twice in one run")
    forecasts = forecasts[["run_time", "valid_time", "fmisid", "temperature_c"]]
    return forecasts.sort_values(["run_time", "fmisid", "valid_time"]).reset_index(
        drop=True
    )


def hourly_means(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Turn the temperatures at each hour into hourly means, as FMI reports them.

    The mean of the hour that starts at t is approximated by the average of the
    values at t and t + 1 h, which assumes that the temperature changes linearly
    within the hour. The last value of a run only ends an hour, so 42 values give
    41 hours.

    Takes the table of read_meps_temperatures and returns columns `run_time`,
    `timestamp` (UTC, start of the hour), `fmisid` and `temperature_c`.
    """
    series = forecasts.groupby(["run_time", "fmisid"])["temperature_c"]
    hourly = forecasts.assign(
        temperature_c=(forecasts["temperature_c"] + series.shift(-1)) / 2
    )
    is_last = forecasts.groupby(["run_time", "fmisid"]).cumcount(ascending=False) == 0
    hourly = hourly[~is_last].rename(columns={"valid_time": "timestamp"})
    return hourly.reset_index(drop=True)


def market_day_forecast(hourly: pd.DataFrame) -> pd.DataFrame:
    """Keep, for each run, only the hours of the market day after the run date.

    Each hour then comes from one run, the one of 06 UTC on the day before its
    market day. Takes and returns the columns of hourly_means; without
    `run_time` the result fits fmi.national_weighted_temperature.
    """
    run_date = hourly["run_time"].dt.tz_localize(None).dt.normalize()
    next_day = market_day(hourly["timestamp"]) == run_date + pd.Timedelta(days=1)
    return hourly[next_day].reset_index(drop=True)


def national_forecast(
    paths: list[Path], issue_hour_utc: int, weights: dict[int, float]
) -> pd.DataFrame:
    """The national weighted temperature forecast of every hour, each from the
    06 UTC run on the day before its market day, with the same station
    `weights` (from the config) as the observations.

    `paths` and `issue_hour_utc` are as in read_meps_temperatures. Returns
    columns `timestamp` (UTC, start of the hour) and `temperature_forecast_c`.
    The hours of a market day without a usable run are not in the result.
    """
    hourly = hourly_means(read_meps_temperatures(paths, issue_hour_utc))
    national = national_weighted_temperature(market_day_forecast(hourly), weights)
    return national.rename(
        columns={"national_weighted_temperature_c": "temperature_forecast_c"}
    )[["timestamp", "temperature_forecast_c"]]
