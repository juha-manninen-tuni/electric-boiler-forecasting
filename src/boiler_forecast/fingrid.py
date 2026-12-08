"""Fingrid open data datasets, as saved by scripts/fetch_fingrid.py.

Each CSV holds the rows as received: `startTime` and `endTime` in UTC
(ISO 8601) and `value`. Source facts, from Fingrid's dataset pages
(https://data.fingrid.fi/en/datasets/<id>, read 7 December 2026):

- 371, electric boiler consumption: the forecast target. The sum of measured
  consumption of electric boilers in MW, 1-minute data, updated every minute.
  Available from 3 December 2024 12:29 UTC.
- 246, wind power generation forecast, updated once a day: Fingrid's forecast
  of Finnish wind power for the next day, in MWh/h, which equals the average
  power in MW over the interval. 15-minute data from 28 March 2024, hourly
  before. Fingrid says it is "updated every day at 12 p.m. EET" and covers 24
  hours, but states neither whether 12:00 follows summer time nor which day
  is covered. The data shows the day: consecutive values jump most at Finnish
  midnight (22:00 UTC in winter, 21:00 UTC in summer) and nowhere else, so
  each forecast covers one Finnish calendar day. The publication time is
  therefore taken as 10:00 UTC on the day before, which is 12:00 EET and the
  later of the two readings in summer. This is before the day-ahead prices
  are published, around 12:45 CET. There is one forecast per day, so the
  history is the forecast that was available on the day before. The page
  does not say whether past values are ever revised.
- 75, wind power generation: realised wind power in MW, 15-minute data from
  13 June 2023, hourly before. It is the sum of measurements from wind parks
  plus Fingrid's estimate for parks that are not measured (about 2 % of
  capacity). The page gives no publication delay. The download of
  7 December 2026 lacks 192 intervals, mostly in November 2024, and has one
  row that starts 2 seconds late (2025-03-30 10:45:02 UTC). Realised wind of the
  forecast day is not known at the issue time, so this dataset is used only
  in the named perfect wind forecast experiment, in place of dataset 246.
"""

from pathlib import Path

import pandas as pd


def read_fingrid(path: Path, column: str) -> pd.DataFrame:
    """Read one Fingrid CSV into columns `timestamp` and `column`.

    `startTime` already marks the start of the interval in UTC, so it becomes
    `timestamp` unchanged. Values keep the units and resolution of the source
    (see the module docstring), and missing intervals are left missing.
    `column` names the value with its unit, for example `wind_forecast_mw`.
    """
    table = pd.read_csv(path)
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(table["startTime"], utc=True),
            column: table["value"],
        }
    )
