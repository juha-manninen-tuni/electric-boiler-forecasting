"""Download the temperature forecasts of MET Norway's MEPS model for the FMI
stations in `temperature_weights` to data/raw/meps_temperature/, one file per
model run with the responses exactly as received and the time the forecast was
created, and a manifest in data/manifests/. Dates are the UTC dates of the
06 UTC runs. No key is needed.

A run whose file already exists is skipped, so the same command continues a
download that stopped. The FMI observations must have been downloaded first,
because the station coordinates are read from them.

Usage: uv run python scripts/fetch_meps_temperature.py 2024-12-03 2026-11-30
"""

import argparse
import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests
import yaml

from boiler_forecast.manifest import latest_download, write_manifest
from boiler_forecast.meps import nearest_grid_point, parse_grid

# The control member's surface fields of one run, as OPeNDAP text.
URL = (
    "https://thredds.met.no/thredds/dodsC/meps25epsarchive/"
    "{run:%Y/%m/%d}/meps_det_sfc_{run:%Y%m%d}T06Z.ncml.ascii"
)
# Dimensions: time, height, y, x. Lead times 0 to 41 h reach the end of the
# market day after the run date. The response includes the valid times.
QUERY = (
    "air_temperature_2m[0:1:41][0:1:0][{y}:1:{y}][{x}:1:{x}],forecast_reference_time"
)
# Attributes of the file that holds lead time 41 h, the last one used. Its
# creation time shows whether the run was ready before the issue time.
CREATED_URL = (
    "https://thredds.met.no/thredds/dodsC/meps25epsarchive/"
    "{run:%Y/%m/%d}/06/member_00/meps_sfc_41_{run:%Y%m%d}T06Z.nc.das"
)
# The grid was the same in the runs of 3 December 2024, 15 July 2025, 17 March
# 2026 and 29 November 2026 (every 89th by 79th point compared), so it is
# downloaded once, from this run.
GRID_RUN = date(2025, 1, 15)
# The farthest point of a 2.5 km grid cell is about 1.8 km from its centre.
MAX_DISTANCE_KM = 2
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "meps_temperature"


def fetch(session: requests.Session, url: str) -> str | None:
    """Fetch the text of one URL, or None if it does not exist (404)."""
    response = session.get(url, timeout=120)
    if response.status_code == 404:
        return None
    if not response.ok:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    return response.text


def station_coordinates(fmisids: list[int]) -> dict[int, tuple[float, float]]:
    """Read the latitude and longitude of each station from the newest FMI
    download. A station that moved during the period is an error."""
    positions = {fmisid: set() for fmisid in fmisids}
    for path in latest_download(ROOT, "fmi_temperature"):
        fmisid = int(path.stem.split("_")[-2])
        if fmisid in positions:
            xml = path.read_text(encoding="utf-8")
            positions[fmisid].update(re.findall(r"<gml:pos>(.+?)</gml:pos>", xml))
    coordinates = {}
    for fmisid, found in positions.items():
        if len(found) != 1:
            raise ValueError(f"station {fmisid} has {len(found)} positions: {found}")
        latitude, longitude = found.pop().split()
        coordinates[fmisid] = (float(latitude), float(longitude))
    return coordinates


def fetch_grid(session: requests.Session) -> list[Path]:
    """Save the latitude and longitude of every grid point, unless they are
    already saved, and return the two paths."""
    paths = []
    for name in ["latitude", "longitude"]:
        path = RAW_DIR / f"meps_grid_{name}.txt"
        if not path.exists():
            text = fetch(session, f"{URL.format(run=GRID_RUN)}?{name}.{name}")
            path.write_text(text, encoding="utf-8", newline="")
            print(f"saved {path.name}")
        paths.append(path)
    return paths


def find_grid_points(
    session: requests.Session,
    coordinates: dict[int, tuple[float, float]],
    grid_paths: list[Path],
) -> dict[int, dict]:
    """Find and print the grid point nearest to each station, with its distance
    and the share of land in its grid cell."""
    latitudes, longitudes = (parse_grid(path.read_text("utf-8")) for path in grid_paths)
    points = {}
    for fmisid, (latitude, longitude) in coordinates.items():
        y, x, distance = nearest_grid_point(latitudes, longitudes, latitude, longitude)
        if distance > MAX_DISTANCE_KM:
            raise ValueError(f"station {fmisid} is {distance:.1f} km from the grid")
        name = "land_area_fraction"
        query = f"{name}.{name}[0:1:0][0:1:0][{y}:1:{y}][{x}:1:{x}]"
        text = fetch(session, f"{URL.format(run=GRID_RUN)}?{query}")
        land = float(re.search(r"^\[0\]\[0\]\[0\], (.+)$", text, re.MULTILINE)[1])
        points[fmisid] = {
            "latitude": latitude,
            "longitude": longitude,
            "y": y,
            "x": x,
            "distance_km": round(distance, 2),
            "land_area_fraction": land,
        }
        print(f"{fmisid}: y {y}, x {x}, {distance:.2f} km away, land {land:.2f}")
    return points


def fetch_run(
    session: requests.Session, run: date, points: dict[int, dict], path: Path
) -> bool:
    """Fetch the forecast of one run at each grid point and its creation time,
    and save them in one file when all have arrived. Return False if the run does
    not exist."""
    stations = {}
    for fmisid, point in points.items():
        query = QUERY.format(y=point["y"], x=point["x"])
        url = f"{URL.format(run=run)}?{query}"
        text = fetch(session, url)
        if text is None:
            return False
        # The valid times come after the temperatures, so this also finds a
        # response that was cut short.
        if "air_temperature_2m.time[42]" not in text:
            raise RuntimeError(f"unexpected response from {url}: {text[:1000]}")
        stations[fmisid] = {"url": url, "text": text}
    created_url = CREATED_URL.format(run=run)
    attributes = fetch(session, created_url)
    if attributes is None:
        # The runs of 2 to 11 February 2026 have no lead time files. The combined
        # file gives the creation time of one of its lead times, which was within
        # a minute of that of lead time 41 h in the runs compared.
        created_url = URL.format(run=run).replace(".ascii", ".das")
        attributes = fetch(session, created_url)
        print(f"{run}: no lead time 41 h file, creation time from the combined file")
    # Only the creation time is kept: the attributes are 98 kB per run.
    created = re.search(r'date_created "(.+?)"', attributes)[1]
    result = {"created": created, "created_url": created_url, "stations": stations}
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{run}: fetched, created {created}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat, help="first run date")
    parser.add_argument("end", type=date.fromisoformat, help="day after the last run")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text("utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # MET Norway asks users not to open parallel sessions.
    session = requests.Session()
    coordinates = station_coordinates(list(config["temperature_weights"]))
    grid_paths = fetch_grid(session)
    points = find_grid_points(session, coordinates, grid_paths)

    run_paths, missing_runs = [], []
    for day in range((args.end - args.start).days):
        run = args.start + timedelta(days=day)
        path = RAW_DIR / f"meps_temperature_{run:%Y%m%d}T06Z.json"
        if path.exists():
            print(f"{run}: already saved")
        elif not fetch_run(session, run, points, path):
            print(f"{run}: MISSING, the server has no such run")
            missing_runs.append(str(run))
            continue
        run_paths.append(path)

    downloaded_at = datetime.now(UTC)
    info = {
        "url": URL,
        "query": QUERY,
        "created_url": CREATED_URL,
        "variable": "air_temperature_2m, K, control member",
        "lead_times_h": "0 to 41, hourly",
        "first_run": f"{args.start}T06:00:00Z",
        "last_run": f"{args.end - timedelta(days=1)}T06:00:00Z",
        "missing_runs": missing_runs,
        "stations": points,
        "grid_run": f"{GRID_RUN}T06:00:00Z",
        "downloaded_at_utc": downloaded_at.isoformat(),
        "licence": "CC BY 4.0, MET Norway",
    }
    name = f"meps_temperature_{downloaded_at:%Y%m%dT%H%M%SZ}"
    write_manifest(ROOT, name, info, grid_paths + run_paths)
    print(f"{len(run_paths)} runs saved in {RAW_DIR}, {len(missing_runs)} missing")
