"""Download ENTSO-E day-ahead prices for the Finnish bidding zone to data/raw/ as
XML documents, exactly as received, with a manifest in data/manifests/. Dates are
UTC.

Usage: uv run python scripts/fetch_entsoe_prices.py 2024-11-01 2026-12-07
"""

import argparse
import os
from datetime import UTC, date, datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

from boiler_forecast.data.manifest import write_manifest

URL = "https://web-api.tp.entsoe.eu/api"
FINLAND = "10YFI-1--------U"
# A44 is the price document. For a bidding zone, in and out domain are the same.
QUERY = {"documentType": "A44", "in_Domain": FINLAND, "out_Domain": FINLAND}
ROOT = Path(__file__).resolve().parents[1]


def year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split [start, end) at each new year: one request may cover at most a year."""
    new_years = [date(year, 1, 1) for year in range(start.year + 1, end.year + 1)]
    bounds = [start, *[day for day in new_years if day < end], end]
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def period(start: date, end: date) -> dict:
    """Query parameters for [start, end) in UTC, in the API's yyyyMMddHHmm format."""
    return {"periodStart": f"{start:%Y%m%d}0000", "periodEnd": f"{end:%Y%m%d}0000"}


def fetch(start: date, end: date, api_key: str) -> bytes:
    """Fetch the XML price document for [start, end) UTC.

    The key is a URL parameter, and the error messages of requests contain the
    URL, so errors report only the status and the API's reason.
    """
    params = {**QUERY, **period(start, end), "securityToken": api_key}
    try:
        response = requests.get(URL, params, timeout=60)
    except requests.RequestException as error:
        raise RuntimeError(f"request failed: {type(error).__name__}") from None
    # Errors and empty results both come as an acknowledgement document.
    if not response.ok or b"Acknowledgement_MarketDocument" in response.content:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    print(f"fetched {start} to {end}")
    return response.content


def save(
    documents: list[tuple[date, date, bytes]],
    start: date,
    end: date,
    downloaded_at: datetime,
) -> None:
    """Save each document as received and write one manifest for the download."""
    name = f"entsoe_a44_fi_{downloaded_at:%Y%m%dT%H%M%SZ}"
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for chunk_start, chunk_end, xml in documents:
        path = raw_dir / f"{name}_{chunk_start:%Y%m%d}_{chunk_end:%Y%m%d}.xml"
        path.write_bytes(xml)
        paths.append(path)
    info = {
        "url": URL,
        "query": {**QUERY, **period(start, end)},  # without the key
        "downloaded_at_utc": downloaded_at.isoformat(),
    }
    write_manifest(ROOT, name, info, paths)
    print(f"saved {len(paths)} documents to {raw_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat, help="first day")
    parser.add_argument("end", type=date.fromisoformat, help="day after the last day")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    api_key = os.environ["ENTSOE_API_KEY"]  # the key is never saved
    documents = [
        (chunk_start, chunk_end, fetch(chunk_start, chunk_end, api_key))
        for chunk_start, chunk_end in year_chunks(args.start, args.end)
    ]
    save(documents, args.start, args.end, datetime.now(UTC))
