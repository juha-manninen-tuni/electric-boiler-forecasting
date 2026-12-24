"""Tests on small synthetic text with the structure of real MEPS responses."""

import json

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.features import forecast_quarters, market_day
from boiler_forecast.meps import (
    hourly_means,
    market_day_forecast,
    national_forecast,
    nearest_grid_point,
    parse_grid,
    read_meps_temperatures,
)


def response(run_time: pd.Timestamp, kelvin: list[float]) -> str:
    """Build the OPeNDAP text of one station, one value per hour from the run."""
    seconds = [run_time.timestamp() + 3600 * lead for lead in range(len(kelvin))]
    values = "\n".join(f"[{lead}][0][0], {value}" for lead, value in enumerate(kelvin))
    n = len(kelvin)
    return (
        "Dataset {\n    Float64 forecast_reference_time;\n    Grid {\n     ARRAY:\n"
        f"        Float32 air_temperature_2m[time = {n}][height1 = 1][y = 1][x = 1];\n"
        "    } air_temperature_2m;\n} meps_det_sfc.ncml;\n"
        "---------------------------------------------\n"
        f"forecast_reference_time, {run_time.timestamp() / 1e9}E9\n"
        f"air_temperature_2m.air_temperature_2m[{n}][1][1][1]\n{values}\n\n"
        f"air_temperature_2m.time[{n}]\n"
        f"{', '.join(f'{second / 1e9}E9' for second in seconds)}\n\n"
        "air_temperature_2m.height1[1]\n2.0\n\n"
        "air_temperature_2m.y[1]\n-287517.9\n\nair_temperature_2m.x[1]\n547415.94\n\n\n"
    )


def save_run(folder, date, kelvin=None, text_date=None, created="08:04:19"):
    """Save the 06 UTC run of `date` for two stations and return its path. The
    station 101786 is 10 K colder than 100968."""
    kelvin = [273.15 + lead for lead in range(42)] if kelvin is None else kelvin
    run_time = pd.Timestamp(f"{text_date or date} 06:00", tz="UTC")
    colder = [value - 10 for value in kelvin]
    run = {
        "created": f"{date}T{created}Z",
        "stations": {
            "101786": {"text": response(run_time, colder)},
            "100968": {"text": response(run_time, kelvin)},
        },
    }
    path = folder / f"meps_temperature_{date.replace('-', '')}T06Z.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    return path


def forecast_for_market_days(folder, run_dates):
    paths = [save_run(folder, date) for date in run_dates]
    return market_day_forecast(hourly_means(read_meps_temperatures(paths, 12)))


def test_kelvin_becomes_celsius_and_times_are_utc(tmp_path):
    forecasts = read_meps_temperatures([save_run(tmp_path, "2025-01-15")], 12)
    assert list(forecasts.columns) == [
        "run_time",
        "valid_time",
        "fmisid",
        "temperature_c",
    ]
    assert len(forecasts) == 2 * 42
    first, last = forecasts.iloc[0], forecasts.iloc[41]
    assert first["fmisid"] == last["fmisid"] == 100968
    assert first["run_time"] == pd.Timestamp("2025-01-15 06:00", tz="UTC")
    assert first["valid_time"] == pd.Timestamp("2025-01-15 06:00", tz="UTC")
    assert last["valid_time"] == pd.Timestamp("2025-01-16 23:00", tz="UTC")
    assert first["temperature_c"] == pytest.approx(0)
    assert last["temperature_c"] == pytest.approx(41)
    assert forecasts.iloc[42]["temperature_c"] == pytest.approx(-10)


def test_grid_files_of_the_manifest_are_skipped(tmp_path):
    grid = tmp_path / "meps_grid_latitude.txt"
    grid.write_text("latitude[1][1]\n[0], 60.0\n")
    forecasts = read_meps_temperatures([grid, save_run(tmp_path, "2025-01-15")], 12)
    assert len(forecasts) == 2 * 42


def test_hourly_mean_is_the_average_of_its_end_points(tmp_path):
    kelvin = [273.15, 275.15, 279.15] + [280.15] * 39
    path = save_run(tmp_path, "2025-01-15", kelvin)
    hourly = hourly_means(read_meps_temperatures([path], 12))
    station = hourly[hourly["fmisid"] == 100968]
    # 41 hours: the last value only ends the last hour, and no hour mixes the
    # two stations.
    assert len(station) == 41
    assert list(station["timestamp"][:2]) == [
        pd.Timestamp("2025-01-15 06:00", tz="UTC"),
        pd.Timestamp("2025-01-15 07:00", tz="UTC"),
    ]
    assert list(station["temperature_c"][:3]) == pytest.approx([1, 4, 6.5])
    assert station["temperature_c"].iloc[-1] == pytest.approx(7)
    assert hourly["temperature_c"].notna().all()


@pytest.mark.parametrize(
    ("run_date", "first_hour", "hours"),
    [
        ("2025-01-15", "2025-01-15 23:00", 24),
        ("2025-07-15", "2025-07-15 22:00", 24),
        ("2025-03-29", "2025-03-29 23:00", 23),  # market day 30 March 2025
        ("2025-10-25", "2025-10-25 22:00", 25),  # market day 26 October 2025
    ],
)
def test_market_day_hours(tmp_path, run_date, first_hour, hours):
    forecast = forecast_for_market_days(tmp_path, [run_date])
    for _, station in forecast.groupby("fmisid"):
        expected = pd.date_range(first_hour, periods=hours, freq="h", tz="UTC")
        assert list(station["timestamp"]) == list(expected)


def test_every_hour_comes_from_a_run_before_the_issue_time(tmp_path):
    run_dates = ["2025-03-28", "2025-03-29", "2025-03-30"]
    forecast = forecast_for_market_days(tmp_path, run_dates)
    days = [pd.Timestamp(date) + pd.Timedelta(days=1) for date in run_dates]
    quarters = forecast_quarters(days, issue_days_before=1, issue_hour_utc=12)
    merged = quarters.merge(forecast, on="timestamp")
    # Every hour of the three market days has a forecast from both stations.
    assert len(merged) == len(forecast) == 2 * (24 + 23 + 24)
    assert (merged["run_time"] < merged["issue_time"]).all()


def test_consecutive_runs_do_not_repeat_an_hour(tmp_path):
    forecast = forecast_for_market_days(tmp_path, ["2025-01-15", "2025-01-16"])
    assert not forecast.duplicated(["timestamp", "fmisid"]).any()
    assert len(forecast) == 2 * 48


def test_run_created_after_the_issue_time_is_skipped(tmp_path, capsys):
    paths = [
        save_run(tmp_path, "2025-01-14"),
        save_run(tmp_path, "2025-01-15", created="12:00:01"),
        save_run(tmp_path, "2025-01-16", created="12:00:00"),
    ]
    forecasts = read_meps_temperatures(paths, 12)
    assert list(forecasts["run_time"].unique()) == [
        pd.Timestamp("2025-01-14 06:00", tz="UTC"),
        pd.Timestamp("2025-01-16 06:00", tz="UTC"),
    ]
    assert "20250115T06Z.json: skipped" in capsys.readouterr().out
    # The market day of the late run has no forecast, also not from another run.
    days = market_day(market_day_forecast(hourly_means(forecasts))["timestamp"])
    assert list(days.unique()) == [
        pd.Timestamp("2025-01-15"),
        pd.Timestamp("2025-01-17"),
    ]


def test_national_forecast_is_weighted_and_covers_the_next_market_day(tmp_path):
    paths = [save_run(tmp_path, "2025-01-14", [273.15] * 42)]
    national = national_forecast(paths, 12, {100968: 0.75, 101786: 0.25})
    # 0 and -10 degrees with weights 0.75 and 0.25.
    np.testing.assert_allclose(national["temperature_forecast_c"], -2.5)
    assert list(national["timestamp"]) == list(
        pd.date_range("2025-01-14 23:00", periods=24, freq="h", tz="UTC")
    )


def test_wrong_run_time_raises(tmp_path):
    path = save_run(tmp_path, "2025-01-15", text_date="2025-01-14")
    with pytest.raises(ValueError, match="holds the run of"):
        read_meps_temperatures([path], 12)


def test_missing_step_raises(tmp_path):
    path = save_run(tmp_path, "2025-01-15", [273.15] * 41)
    with pytest.raises(ValueError, match="42 hourly steps"):
        read_meps_temperatures([path], 12)


def test_fill_value_raises(tmp_path):
    path = save_run(tmp_path, "2025-01-15", [273.15] * 41 + [9.96921e36])
    with pytest.raises(ValueError, match="fill or impossible"):
        read_meps_temperatures([path], 12)


def test_run_read_twice_raises(tmp_path):
    path = save_run(tmp_path, "2025-01-15")
    with pytest.raises(ValueError, match="same valid time twice"):
        read_meps_temperatures([path, path], 12)


def test_nearest_grid_point():
    # Rows are y and columns are x. At 60 N a degree of longitude is about half
    # a degree of latitude, 55.6 km.
    latitudes = parse_grid("latitude[2][3]\n[0], 60, 60, 60\n[1], 61, 61, 61\n")
    longitudes = parse_grid("longitude[2][3]\n[0], 24, 25, 26\n[1], 24, 25, 26\n")
    y, x, distance = nearest_grid_point(latitudes, longitudes, 61, 25.9)
    assert (y, x) == (1, 2)
    assert distance == pytest.approx(0.1 * 111.2 * np.cos(np.radians(61)), rel=0.01)


def test_nearest_grid_point_is_nearest_in_km_not_in_degrees():
    # From 60 N 24 E: 0.5 degrees east is 28 km, 0.3 degrees north is 33 km.
    latitudes, longitudes = np.array([[60, 60.3]]), np.array([[24.5, 24]])
    assert nearest_grid_point(latitudes, longitudes, 60, 24)[:2] == (0, 0)
