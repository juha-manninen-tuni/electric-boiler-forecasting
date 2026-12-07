"""Download Fingrid dataset 371 (electric boiler consumption, MW, 1-minute data)
to data/raw/ as CSV, with a manifest in data/manifests/. Dates are UTC.

Usage: uv run python scripts/fetch_fingrid.py 2024-12-03 2026-12-07
"""

import argparse
import hashlib
import json
import os
import time
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

URL = "https://data.fingrid.fi/api/datasets/371/data"
QUERY = {"format": "json", "pageSize": 20000, "sortBy": "startTime", "sortOrder": "asc"}
ROOT = Path(__file__).resolve().parents[1]


def fetch(query: dict, api_key: str) -> list[dict]:
    """Fetch all pages. The range is one query, not chunks: the API returns only
    rows that lie entirely inside a range, so chunks lose rows at boundaries."""
    rows, page, last_page = [], 1, 1
    while page <= last_page:
        time.sleep(6.5)  # the API allows about 10 requests per minute
        params, headers = {**query, "page": page}, {"x-api-key": api_key}
        response = requests.get(URL, params, headers=headers, timeout=60)
        response.raise_for_status()
        body = response.json()
        rows += body["data"]
        if page == 1:  # only the first page reports the totals
            pagination = body["pagination"]
            total, last_page = pagination["total"], pagination["lastPage"]
        print(f"page {page}/{last_page}")
        page += 1
    if len(rows) != total:
        raise ValueError(f"received {len(rows)} rows, but the API reports {total}")
    return rows


def save(rows: list[dict], query: dict, downloaded_at: datetime) -> None:
    """Save the rows as received to CSV and write a manifest with its SHA-256."""
    name = f"fingrid_371_{downloaded_at:%Y%m%dT%H%M%SZ}"
    csv_path = ROOT / "data" / "raw" / f"{name}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows, columns=["startTime", "endTime", "value"])
    table.to_csv(csv_path, index=False)
    manifest = {
        "url": URL,
        "query": query,
        "downloaded_at_utc": downloaded_at.isoformat(),
        "file": f"data/raw/{name}.csv",
        "rows": len(rows),
        "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    manifest_path = ROOT / "data" / "manifests" / f"{name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"saved {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat, help="first day")
    parser.add_argument("end", type=date.fromisoformat, help="day after the last day")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    query = {
        "startTime": f"{args.start}T00:00:00Z",
        "endTime": f"{args.end}T00:00:00Z",
        **QUERY,
    }
    rows = fetch(query, os.environ["FINGRID_API_KEY"])  # the key is never saved
    save(rows, query, datetime.now(UTC))
