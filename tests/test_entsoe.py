"""Tests on small synthetic A44 documents with the structure of real responses."""

import pandas as pd
import pytest

from boiler_forecast.data.entsoe import parse_day_ahead_prices, read_day_ahead_prices


def document(*periods: tuple[str, str, str, dict[int, float]]) -> bytes:
    """Build an A44 document from (start, end, resolution, {position: price})."""
    xml_periods = ""
    for start, end, resolution, points in periods:
        xml_points = "".join(
            f"<Point><position>{position}</position>"
            f"<price.amount>{price}</price.amount></Point>"
            for position, price in points.items()
        )
        xml_periods += (
            f"<Period><timeInterval><start>{start}</start><end>{end}</end>"
            f"</timeInterval><resolution>{resolution}</resolution>{xml_points}"
            "</Period>"
        )
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:'
        'publicationdocument:7:3"><TimeSeries><curveType>A03</curveType>'
        f"{xml_periods}</TimeSeries></Publication_MarketDocument>"
    ).encode()


def test_timestamps_are_utc_interval_starts():
    xml = document(("2025-01-01T23:00Z", "2025-01-02T01:00Z", "PT60M", {1: 5, 2: 6}))
    prices = parse_day_ahead_prices(xml)
    assert list(prices["timestamp"]) == [
        pd.Timestamp("2025-01-01 23:00", tz="UTC"),
        pd.Timestamp("2025-01-02 00:00", tz="UTC"),
    ]
    assert list(prices["price_eur_mwh"]) == [5, 6]


def test_omitted_points_repeat_the_previous_price_up_to_the_period_end():
    # Positions 2, 3 and 5 are left out because they repeat the price before them.
    xml = document(
        ("2025-01-01T23:00Z", "2025-01-02T04:00Z", "PT60M", {1: 5.0, 4: -1.5})
    )
    prices = parse_day_ahead_prices(xml)
    assert list(prices["price_eur_mwh"]) == [5.0, 5.0, 5.0, -1.5, -1.5]
    assert list(prices["filled_from_previous"]) == [False, True, True, False, True]


def test_15_minute_resolution():
    xml = document(("2025-09-30T22:00Z", "2025-09-30T23:00Z", "PT15M", {1: 1, 3: 2}))
    prices = parse_day_ahead_prices(xml)
    assert list(prices["timestamp"]) == list(
        pd.date_range("2025-09-30 22:00", periods=4, freq="15min", tz="UTC")
    )
    assert list(prices["resolution_min"]) == [15, 15, 15, 15]
    assert list(prices["price_eur_mwh"]) == [1, 1, 2, 2]


@pytest.mark.parametrize(
    ("start", "end", "resolution", "rows"),
    [
        ("2025-03-29T23:00Z", "2025-03-30T22:00Z", "PT60M", 23),  # spring, 23 h
        ("2025-10-25T22:00Z", "2025-10-26T23:00Z", "PT15M", 100),  # autumn, 25 h
    ],
)
def test_dst_market_days_have_23_or_25_hours(start, end, resolution, rows):
    prices = parse_day_ahead_prices(document((start, end, resolution, {1: 1})))
    assert len(prices) == rows
    step = pd.Timedelta(minutes=int(prices["resolution_min"].iloc[-1]))
    assert prices["timestamp"].iloc[-1] == pd.Timestamp(end) - step


def test_overlapping_documents_keep_one_copy(tmp_path):
    day_1 = ("2024-12-31T23:00Z", "2025-01-01T00:00Z", "PT60M", {1: 1})
    day_2 = ("2025-01-01T23:00Z", "2025-01-02T00:00Z", "PT60M", {1: 2})
    day_3 = ("2025-01-02T23:00Z", "2025-01-03T00:00Z", "PT60M", {1: 3})
    (tmp_path / "b.xml").write_bytes(document(day_2, day_3))
    (tmp_path / "a.xml").write_bytes(document(day_1, day_2))

    prices = read_day_ahead_prices([tmp_path / "b.xml", tmp_path / "a.xml"])

    assert list(prices["price_eur_mwh"]) == [1, 2, 3]
    assert prices["timestamp"].is_monotonic_increasing


def test_overlapping_documents_that_disagree_raise(tmp_path):
    (tmp_path / "a.xml").write_bytes(
        document(("2025-01-01T23:00Z", "2025-01-02T00:00Z", "PT60M", {1: 1}))
    )
    (tmp_path / "b.xml").write_bytes(
        document(("2025-01-01T23:00Z", "2025-01-02T00:00Z", "PT60M", {1: 9}))
    )
    with pytest.raises(ValueError, match="disagree"):
        read_day_ahead_prices([tmp_path / "a.xml", tmp_path / "b.xml"])
