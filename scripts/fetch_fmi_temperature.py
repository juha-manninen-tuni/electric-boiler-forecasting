"""Download hourly mean temperatures of FMI weather stations to data/raw/ as XML
documents, exactly as received, with a manifest in data/manifests/. Dates are
UTC. The FMI open data API needs no key.

Usage: uv run python scripts/fetch_fmi_temperature.py 2024-11-01 2026-12-07
"""

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import requests

from boiler_forecast.manifest import write_manifest

URL = "https://opendata.fmi.fi/wfs"
QUERY = {
    "service": "WFS",
    "version": "2.0.0",
    "request": "getFeature",
    "storedquery_id": "fmi::observations::weather::hourly::simple",
    "parameters": "TA_PT1H_AVG",  # hourly mean air temperature, degrees Celsius
}
# FMI station ids (fmisid) and names, from the stored query fmi::ef::stations.
# The simple format does not name the station, so each request asks for one.
STATIONS = {
    100968: "Helsinki-Vantaa lentoasema",
    101124: "Tampere Härmälä",
    104796: "Lahti Sopenkorpi",
    100949: "Turku Artukainen",
    101486: "Seinäjoki Pelmaa",
    101485: "Vaasa Klemettilä",
    101786: "Oulu lentoasema",
    101237: "Lappeenranta lentoasema",
    855522: "Mikkeli lentoasema",
    101928: "Rovaniemi rautatieasema",
    101632: "Joensuu Linnunlahti",
    101044: "Pori lentoasema",
    101150: "Hämeenlinna Katinen",
    101586: "Kuopio Savilahti",
    101194: "Kouvola Anjala",
    100971: "Helsinki Kaisaniemi",  # backup for Helsinki-Vantaa
}
ROOT = Path(__file__).resolve().parents[1]


def month_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split [start, end) at each new month: one request may cover about a month."""
    bounds = [start]
    month = date(start.year, start.month, 1)
    while True:
        if month.month == 12:
            month = date(month.year + 1, 1, 1)
        else:
            month = date(month.year, month.month + 1, 1)
        if month >= end:
            break
        bounds.append(month)
    bounds.append(end)
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def period(start: date, end: date) -> dict:
    """Query parameters for the hours that start in [start, end) UTC.

    FMI stamps an hourly mean with the end of its hour and the end time is
    inclusive, so these hours are stamped from start + 1 h to end.
    """
    return {"starttime": f"{start}T01:00:00Z", "endtime": f"{end}T00:00:00Z"}


def fetch(fmisid: int, start: date, end: date) -> bytes:
    """Fetch the XML document of one station for [start, end) UTC."""
    params = {**QUERY, "fmisid": fmisid, **period(start, end)}
    response = requests.get(URL, params, timeout=120)
    if not response.ok:  # errors come as an XML exception report
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    print(f"fetched {fmisid} {start} to {end}")
    return response.content


def save(
    documents: list[tuple[int, date, bytes]],
    start: date,
    end: date,
    downloaded_at: datetime,
) -> None:
    """Save each document as received and write one manifest for the download.

    File names end in `_<fmisid>_<yyyymm>.xml`, which is how the reader knows
    the station of a document.
    """
    name = f"fmi_temperature_{downloaded_at:%Y%m%dT%H%M%SZ}"
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmisid, chunk_start, xml in documents:
        path = raw_dir / f"{name}_{fmisid}_{chunk_start:%Y%m}.xml"
        path.write_bytes(xml)
        paths.append(path)
    info = {
        "url": URL,
        "query": {**QUERY, **period(start, end)},
        "stations": STATIONS,
        "downloaded_at_utc": downloaded_at.isoformat(),
    }
    write_manifest(ROOT, name, info, paths)
    print(f"saved {len(paths)} documents to {raw_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat, help="first day")
    parser.add_argument("end", type=date.fromisoformat, help="day after the last day")
    args = parser.parse_args()
    documents = [
        (fmisid, chunk_start, fetch(fmisid, chunk_start, chunk_end))
        for fmisid in STATIONS
        for chunk_start, chunk_end in month_chunks(args.start, args.end)
    ]
    save(documents, args.start, args.end, datetime.now(UTC))
