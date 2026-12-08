"""Hourly mean temperatures of FMI weather stations (stored query
fmi::observations::weather::hourly::simple, parameter TA_PT1H_AVG), as saved
by scripts/fetch_fmi_temperature.py.

Source facts that the functions below rely on:

- Values are the mean air temperature over one hour in degrees Celsius.
- Times are UTC and mark the END of the hour. Checked on 8 December 2026: for
  Helsinki Kaisaniemi and Oulu airport on 15 January 2025, the value stamped
  T matched the mean of the 10-minute temperatures in the hour before T
  (mean difference 0.03 and 0.08 C) and not the hour after (0.29 and
  0.83 C).
- A missing hour is left out of the response. The 16-station download of
  8 December 2026 (1 November 2024 to 7 December 2026, 18,384 hours per
  station) lacks 2 to 174 hours per station. The longest gaps are 73 hours
  at Turku Artukainen from 13 October 2026 and 27 hours at Kuopio Savilahti
  from 1 September 2026; the other gaps are at most 8 hours. Kouvola Anjala
  and Rovaniemi rautatieasema have the most gaps, over 120 each, mostly
  single hours. Oulu lentoasema replaced Oulu Kaukovainio, which lacked 81
  hours, including 64 from 24 January 2026; the airport lacks 6.
- The simple format does not name the station, so each document holds one
  station, and its fmisid is in the file name.

These are observations, not forecasts: the temperature of the forecast day is
not known at the issue time. Observed temperatures can only be used as lagged
values, or in a separate, named perfect temperature forecast experiment.

use_backup_stations fills hours a main station lacks from its backup station,
and national_weighted_temperature combines the stations into one temperature
with the weights in the config.

Helsinki Kaisaniemi is the backup for Helsinki-Vantaa lentoasema. It has a
value in all 20 hours Helsinki-Vantaa lacks (it lacks 97 hours itself, 95 of
them from 19 October 2026). It is warmer: by 0.8 C on average and 1.1 to
1.4 C in December to February, as a city-centre station by the sea. In the
hours where both have a value, using Kaisaniemi in place of Helsinki-Vantaa
changed the national temperature by 0.60 C on average (mean error +0.38 C),
whereas leaving Helsinki-Vantaa out and rescaling the weights changed it by
0.77 C (mean error -0.44 C).
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

NS = {"BsWfs": "http://xml.fmi.fi/schema/wfs/2.0"}


def parse_hourly_temperatures(xml: bytes) -> pd.DataFrame:
    """Parse one document into columns `timestamp` (UTC, start of the hour) and
    `temperature_c`. FMI's end-of-hour time is moved back by one hour."""
    rows = [
        {
            "timestamp": pd.Timestamp(element.findtext("BsWfs:Time", namespaces=NS))
            - pd.Timedelta(hours=1),
            "temperature_c": float(
                element.findtext("BsWfs:ParameterValue", namespaces=NS)
            ),
        }
        for element in ET.fromstring(xml).iterfind(".//BsWfs:BsWfsElement", NS)
    ]
    return pd.DataFrame(rows, columns=["timestamp", "temperature_c"])


def read_hourly_temperatures(paths: list[Path]) -> pd.DataFrame:
    """Read the documents of one download into columns `timestamp`, `fmisid` and
    `temperature_c`, sorted by station and time.

    The station comes from the file name, which ends in `_<fmisid>_<yyyymm>`.
    Requests do not overlap, so a repeated station and hour is an error.
    """
    tables = [
        parse_hourly_temperatures(path.read_bytes()).assign(
            fmisid=int(path.stem.split("_")[-2])
        )
        for path in paths
    ]
    temperatures = pd.concat(tables)[["timestamp", "fmisid", "temperature_c"]]
    if temperatures.duplicated(["fmisid", "timestamp"]).any():
        raise ValueError("a station has the same hour in more than one document")
    return temperatures.sort_values(["fmisid", "timestamp"]).reset_index(drop=True)


def national_weighted_temperature(
    temperatures: pd.DataFrame, weights: dict[int, float]
) -> pd.DataFrame:
    """Weighted mean temperature of the stations for each hour.

    `temperatures` has columns `timestamp`, `fmisid` and `temperature_c`, as
    returned by read_hourly_temperatures. `weights` maps each fmisid to its
    weight (from the config); the weights are normalised to sum to 1.

    In an hour where some stations have no observation, the weights of the
    stations that have one are scaled to sum to 1. This is a fill step, so it
    prints how many hours it changed, and `temperature_missing_weight` gives
    the share of the total weight that was missing (0 when every station has
    a value). Hours without any observation are not in the result.

    Returns columns `timestamp` (UTC, start of the hour),
    `national_weighted_temperature_c` and `temperature_missing_weight`.
    """
    weight = temperatures["fmisid"].map(weights)
    if weight.isna().any():
        raise ValueError("a station in the data has no weight in the config")
    data = temperatures.assign(
        weight=weight, weighted=weight * temperatures["temperature_c"]
    )
    hourly = data.groupby("timestamp").agg(
        weighted=("weighted", "sum"),
        weight=("weight", "sum"),
        stations=("fmisid", "size"),
    )
    all_present = hourly["stations"] == len(weights)
    missing_weight = 1 - hourly["weight"] / sum(weights.values())
    # With every station present the sums above can differ by a rounding error,
    # so the missing weight is set to exactly 0 there.
    result = pd.DataFrame(
        {
            "national_weighted_temperature_c": hourly["weighted"] / hourly["weight"],
            "temperature_missing_weight": missing_weight.where(~all_present, 0.0),
        }
    )
    print(
        f"national_weighted_temperature: weights rescaled in {(~all_present).sum()} "
        f"of {len(result)} hours because stations were missing"
    )
    return result.reset_index()


def use_backup_stations(
    temperatures: pd.DataFrame, backups: dict[int, int]
) -> pd.DataFrame:
    """Use a backup station's value in the hours its main station lacks.

    `backups` maps a main fmisid to its backup fmisid (from the config). For
    each hour where the main station has no observation and the backup has
    one, the backup's temperature is added under the main station's fmisid,
    so it gets the main station's weight. The backup stations' own rows are
    then dropped: they have no weight of their own. The backup measures at
    a different place, so this is a fill step, and it prints how many hours
    it filled.

    Takes and returns columns `timestamp`, `fmisid` and `temperature_c`.
    """
    tables = [temperatures[~temperatures["fmisid"].isin(backups.values())]]
    for main, backup in backups.items():
        main_hours = temperatures.loc[temperatures["fmisid"] == main, "timestamp"]
        fill = temperatures[
            (temperatures["fmisid"] == backup)
            & ~temperatures["timestamp"].isin(main_hours)
        ]
        print(f"use_backup_stations: {len(fill)} hours of {main} taken from {backup}")
        tables.append(fill.assign(fmisid=main))
    filled = pd.concat(tables)
    return filled.sort_values(["fmisid", "timestamp"]).reset_index(drop=True)
