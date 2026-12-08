"""Build one hourly table of all sources in UTC from the newest downloads and save
it to data/interim/hourly.parquet, with the names of the manifests it used in
data/interim/hourly_manifests.json. Prints the gaps of each source and the
Finnish days that do not have 24 hours, which should be only the DST changes.

Usage: uv run python scripts/build_hourly.py
"""

import json
from pathlib import Path

import yaml

from boiler_forecast.entsoe import read_day_ahead_prices
from boiler_forecast.fingrid import read_fingrid
from boiler_forecast.fmi import (
    national_weighted_temperature,
    read_hourly_temperatures,
    use_backup_stations,
)
from boiler_forecast.hourly import (
    build_hourly_table,
    gap_report,
    unusual_local_days,
)
from boiler_forecast.manifest import latest_download, latest_manifest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    "fingrid_371",
    "entsoe_a44_fi",
    "fingrid_246",
    "fingrid_75",
    "fmi_temperature",
]
VALUES = [
    "consumption_mw",
    "price_eur_mwh",
    "wind_forecast_mw",
    "wind_mw",
    "national_weighted_temperature_c",
]

if __name__ == "__main__":
    config_path = ROOT / "config" / "experiment.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    # The files and the manifest names are looked up together from one list of
    # sources, so the recorded manifests are the ones the table is built from.
    files = {source: latest_download(ROOT, source) for source in SOURCES}
    manifests = [latest_manifest(ROOT, source).name for source in SOURCES]
    temperatures = use_backup_stations(
        read_hourly_temperatures(files["fmi_temperature"]),
        config["temperature_backups"],
    )
    boiler = read_fingrid(files["fingrid_371"][0], "consumption_mw")
    table = build_hourly_table(
        boiler=boiler,
        prices=read_day_ahead_prices(files["entsoe_a44_fi"]),
        wind_forecast=read_fingrid(files["fingrid_246"][0], "wind_forecast_mw"),
        wind=read_fingrid(files["fingrid_75"][0], "wind_mw"),
        temperature=national_weighted_temperature(
            temperatures, config["temperature_weights"]
        ),
    )
    path = ROOT / "data" / "interim" / "hourly.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    (path.parent / "hourly_manifests.json").write_text(json.dumps(manifests, indent=2))
    first, last = table["timestamp"].iloc[0], table["timestamp"].iloc[-1]
    print(f"saved {len(table)} hours, {first} to {last}, to {path}")

    print("\nMissing hours by column:")
    print(gap_report(table, VALUES).to_string())
    # A second copy of the series a few seconds apart puts two values in one
    # minute; hourly_mean averages them to one minute.
    shared = boiler["timestamp"].dt.floor("min").duplicated(keep=False).sum()
    print(f"\nBoiler values that share a start minute with another: {shared}")
    partial = table["consumption_mw_count"].between(1, 59).sum()
    print(f"Hours with 1 to 59 of the 60 boiler minutes: {partial}")
    partial = table["wind_mw_count"].between(1, 3).sum()
    print(f"Hours with 1 to 3 of the 4 measured wind values: {partial}")
    missing_weight = table["temperature_missing_weight"]
    print(
        f"Hours with a station missing from the temperature: "
        f"{(missing_weight > 0).sum()}, of which {(missing_weight > 0.1).sum()} "
        f"miss over 10 % of the weight (at most {missing_weight.max():.0%})"
    )
    print("\nFinnish days without 24 hours (should be only the DST changes):")
    print(unusual_local_days(table["timestamp"]).to_string())
