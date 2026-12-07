"""Day-ahead prices of the Finnish bidding zone from ENTSO-E (document type A44).

Source facts that the functions below rely on:

- Prices are in EUR/MWh. The resolution is 60 minutes up to market day
  30 September 2025 and 15 minutes from 1 October 2025, when the day-ahead
  market moved to a 15-minute market time unit.
- The XML gives each market day as a Period with a UTC start, a UTC end and a
  resolution. Market days follow CET, not Finnish time, so a day starts at
  23:00 UTC in winter and 22:00 UTC in summer. DST days are 23 or 25 hours.
- Point positions count intervals from the Period start, starting from 1.
- With curve type A03, a point whose price equals the previous point's is left
  out. This is how ENTSO-E encodes the data, not missing data.
- The results of the day-ahead auction for day D are published on D-1, normally
  around 12:45 CET (13:45 Finnish time). Features must respect this.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

NS = {"n": "urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3"}
RESOLUTIONS = {"PT60M": pd.Timedelta(minutes=60), "PT15M": pd.Timedelta(minutes=15)}


def parse_day_ahead_prices(xml: bytes) -> pd.DataFrame:
    """Parse one ENTSO-E A44 document into one row per market time unit.

    Returns columns `timestamp` (UTC, start of the interval), `price_eur_mwh`,
    `resolution_min` (60 or 15, as published) and `filled_from_previous`, which
    is True where the source left the point out because its price equals the
    previous point's (curve type A03) and the previous price was repeated here.
    """
    rows = []
    for period in ET.fromstring(xml).iterfind("n:TimeSeries/n:Period", NS):
        start = pd.Timestamp(period.findtext("n:timeInterval/n:start", namespaces=NS))
        end = pd.Timestamp(period.findtext("n:timeInterval/n:end", namespaces=NS))
        step = RESOLUTIONS[period.findtext("n:resolution", namespaces=NS)]
        published = {
            int(point.findtext("n:position", namespaces=NS)): float(
                point.findtext("n:price.amount", namespaces=NS)
            )
            for point in period.iterfind("n:Point", NS)
        }
        price = None
        for position in range(1, (end - start) // step + 1):
            price = published.get(position, price)
            rows.append(
                {
                    "timestamp": start + (position - 1) * step,
                    "price_eur_mwh": price,
                    "resolution_min": step // pd.Timedelta(minutes=1),
                    "filled_from_previous": position not in published,
                }
            )
    return pd.DataFrame(rows)


def read_day_ahead_prices(paths: list[Path]) -> pd.DataFrame:
    """Read and combine the A44 documents of one download, sorted by time.

    A request returns every market day that overlaps the requested range, so
    documents of neighbouring requests share a day. Such copies are kept once,
    and an error is raised if two copies of a timestamp differ.
    """
    prices = pd.concat([parse_day_ahead_prices(path.read_bytes()) for path in paths])
    prices = prices.drop_duplicates()
    if prices["timestamp"].duplicated().any():
        raise ValueError("documents disagree on the price of a timestamp")
    return prices.sort_values("timestamp").reset_index(drop=True)
