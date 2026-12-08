"""Tests on small synthetic CSVs in the format that scripts/fetch_fingrid.py saves."""

import pandas as pd

from boiler_forecast.data.fingrid import read_fingrid

HEADER = "startTime,endTime,value\n"


def test_timestamps_are_utc_interval_starts_and_values_are_kept(tmp_path):
    path = tmp_path / "fingrid.csv"
    path.write_text(
        HEADER
        + "2025-01-15T00:00:00.000Z,2025-01-15T00:15:00.000Z,2210.9\n"
        + "2025-01-15T00:15:00.000Z,2025-01-15T00:30:00.000Z,2037.8\n"
    )
    wind = read_fingrid(path, "wind_forecast_mw")
    assert list(wind.columns) == ["timestamp", "wind_forecast_mw"]
    assert list(wind["timestamp"]) == [
        pd.Timestamp("2025-01-15 00:00", tz="UTC"),
        pd.Timestamp("2025-01-15 00:15", tz="UTC"),
    ]
    assert list(wind["wind_forecast_mw"]) == [2210.9, 2037.8]


def test_dst_change_does_not_shift_or_skip_timestamps(tmp_path):
    # Finnish clocks jump from 03:00 to 04:00 at 01:00 UTC on 30 March 2025.
    # The source is in UTC, so the series stays evenly spaced across it.
    starts = pd.date_range("2025-03-30 00:30", periods=4, freq="15min", tz="UTC")
    rows = [
        f"{start:%Y-%m-%dT%H:%M:%S.000Z},"
        f"{start + pd.Timedelta(minutes=15):%Y-%m-%dT%H:%M:%S.000Z},1"
        for start in starts
    ]
    path = tmp_path / "fingrid.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n")
    assert list(read_fingrid(path, "wind_mw")["timestamp"]) == list(starts)


def test_gaps_are_not_filled(tmp_path):
    path = tmp_path / "fingrid.csv"
    path.write_text(
        HEADER
        + "2025-01-15T00:00:00.000Z,2025-01-15T00:01:00.000Z,120.1\n"
        + "2025-01-15T00:05:00.000Z,2025-01-15T00:06:00.000Z,125.6\n"
    )
    assert len(read_fingrid(path, "boiler_consumption_mw")) == 2
