"""Tests on small synthetic documents with the structure of real FMI responses."""

import pandas as pd
import pytest

from boiler_forecast.data.fmi import parse_hourly_temperatures, read_hourly_temperatures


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
