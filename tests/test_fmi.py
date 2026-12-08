"""Tests on small synthetic documents with the structure of real FMI responses."""

import pandas as pd
import pytest

from boiler_forecast.fmi import (
    national_weighted_temperature,
    parse_hourly_temperatures,
    read_hourly_temperatures,
    use_backup_stations,
)


def document(values: dict[str, str]) -> bytes:
    """Build a simple-format document from {FMI time: value}."""
    members = "".join(
        "<wfs:member><BsWfs:BsWfsElement><BsWfs:Location><gml:Point><gml:pos>"
        "60.17523 24.94459 </gml:pos></gml:Point></BsWfs:Location>"
        f"<BsWfs:Time>{time}</BsWfs:Time>"
        "<BsWfs:ParameterName>TA_PT1H_AVG</BsWfs:ParameterName>"
        f"<BsWfs:ParameterValue>{value}</BsWfs:ParameterValue>"
        "</BsWfs:BsWfsElement></wfs:member>"
        for time, value in values.items()
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" '
        'xmlns:gml="http://www.opengis.net/gml/3.2" '
        'xmlns:BsWfs="http://xml.fmi.fi/schema/wfs/2.0">'
        f"{members}</wfs:FeatureCollection>"
    ).encode()


def test_end_of_hour_times_become_interval_starts():
    # The mean over 23:00-24:00 on 31 December is stamped 00:00 on 1 January.
    xml = document({"2025-01-01T00:00:00Z": "-3.5", "2025-01-01T01:00:00Z": "-4.0"})
    temperatures = parse_hourly_temperatures(xml)
    assert list(temperatures["timestamp"]) == [
        pd.Timestamp("2024-12-31 23:00", tz="UTC"),
        pd.Timestamp("2025-01-01 00:00", tz="UTC"),
    ]
    assert list(temperatures["temperature_c"]) == [-3.5, -4.0]


def test_station_comes_from_the_file_name(tmp_path):
    (tmp_path / "fmi_temperature_20261208T000000Z_101786_202501.xml").write_bytes(
        document({"2025-01-01T01:00:00Z": "-10.0"})
    )
    (tmp_path / "fmi_temperature_20261208T000000Z_100971_202501.xml").write_bytes(
        document({"2025-01-01T01:00:00Z": "-2.0"})
    )
    temperatures = read_hourly_temperatures(sorted(tmp_path.glob("*.xml")))
    assert list(temperatures["fmisid"]) == [100971, 101786]
    assert list(temperatures["temperature_c"]) == [-2.0, -10.0]


def test_repeated_station_hours_raise(tmp_path):
    for month in ("202501", "202502"):
        (tmp_path / f"fmi_temperature_20261208T000000Z_100971_{month}.xml").write_bytes(
            document({"2025-02-01T00:00:00Z": "1.0"})
        )
    with pytest.raises(ValueError, match="more than one document"):
        read_hourly_temperatures(sorted(tmp_path.glob("*.xml")))


WEIGHTS = {1: 0.5, 2: 0.3, 3: 0.2}


def observations(rows: list[tuple[str, int, float]]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=["timestamp", "fmisid", "temperature_c"])
    table["timestamp"] = pd.to_datetime(table["timestamp"], utc=True)
    return table


def test_weighted_mean_when_every_station_has_a_value():
    data = observations(
        [
            ("2025-01-01 00:00", 1, -10.0),
            ("2025-01-01 00:00", 2, 0.0),
            ("2025-01-01 00:00", 3, 10.0),
        ]
    )
    result = national_weighted_temperature(data, WEIGHTS)
    assert result["national_weighted_temperature_c"].iloc[0] == pytest.approx(-3.0)
    assert result["temperature_missing_weight"].iloc[0] == 0.0


def test_weights_are_rescaled_over_the_stations_that_have_a_value():
    # Station 3 is missing: (0.5 * -10 + 0.3 * 0) / 0.8 = -6.25.
    data = observations([("2025-01-01 00:00", 1, -10.0), ("2025-01-01 00:00", 2, 0.0)])
    result = national_weighted_temperature(data, WEIGHTS)
    assert result["national_weighted_temperature_c"].iloc[0] == pytest.approx(-6.25)
    assert result["temperature_missing_weight"].iloc[0] == pytest.approx(0.2)


def test_weights_need_not_sum_to_one():
    data = observations([("2025-01-01 00:00", 1, 4.0), ("2025-01-01 00:00", 2, 8.0)])
    result = national_weighted_temperature(data, {1: 1.0, 2: 3.0})
    assert result["national_weighted_temperature_c"].iloc[0] == pytest.approx(7.0)


def test_station_without_weight_raises():
    data = observations([("2025-01-01 00:00", 9, 1.0)])
    with pytest.raises(ValueError, match="no weight"):
        national_weighted_temperature(data, WEIGHTS)


def test_backup_fills_only_the_hours_the_main_station_lacks():
    # Main station 1 lacks 01:00; backup 9 has 00:00 and 01:00 but not 02:00.
    data = observations(
        [
            ("2025-01-01 00:00", 1, -5.0),
            ("2025-01-01 02:00", 1, -6.0),
            ("2025-01-01 00:00", 9, -3.0),
            ("2025-01-01 01:00", 9, -4.0),
        ]
    )
    filled = use_backup_stations(data, {1: 9})
    assert list(filled["fmisid"]) == [1, 1, 1]
    assert list(filled["temperature_c"]) == [-5.0, -4.0, -6.0]


def test_backup_with_no_value_leaves_the_hour_missing():
    # Main station 1 lacks 01:00, and backup 9 has no values at all.
    data = observations(
        [
            ("2025-01-01 00:00", 1, -5.0),
            ("2025-01-01 00:00", 2, 0.0),
            ("2025-01-01 01:00", 2, 1.0),
        ]
    )
    filled = use_backup_stations(data, {1: 9})
    assert len(filled) == 3
    assert list(filled.loc[filled["fmisid"] == 1, "timestamp"]) == [
        pd.Timestamp("2025-01-01 00:00", tz="UTC")
    ]
