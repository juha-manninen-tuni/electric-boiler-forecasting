"""Run the rolling-origin validation of the development period and save the
predictions to results/<run_id>/, where run_id is the start time in UTC.

Reads data/interim/hourly.parquet (built by scripts/build_hourly.py) and
config/experiment.yaml. Saves:

- predictions.parquet: one row per model and forecast hour, with the actual load
  and the number of one-minute values it is the mean of,
- config.yaml: a copy of the config,
- run.json: the Git commit, whether the working tree had uncommitted changes, and
  the data manifests the hourly table was built from.

Usage: uv run python scripts/run_experiments.py
"""

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from boiler_forecast.evaluation import validation_folds
from boiler_forecast.features import forecast_hours, lagged_consumption

ROOT = Path(__file__).resolve().parents[1]


def git_state() -> dict:
    """The current commit and whether the working tree has uncommitted changes.
    Raises if git fails, so a run is never recorded without its commit."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {"commit": commit, "uncommitted_changes": bool(status.strip())}


if __name__ == "__main__":
    run_id = pd.Timestamp.now("UTC").strftime("%Y%m%dT%H%M%SZ")
    config_path = ROOT / "config" / "experiment.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    forecast = config["forecast"]
    # Read the run record first, so that a failure here leaves no run behind.
    manifests = ROOT / "data" / "interim" / "hourly_manifests.json"
    run = {**git_state(), "manifests": json.loads(manifests.read_text())}

    table = pd.read_parquet(ROOT / "data" / "interim" / "hourly.parquet")
    # The test period must not be seen here: drop every hour from the start of
    # its first market day (01:00 Finnish time) on.
    test_start = pd.Timestamp(config["periods"]["test"]["start"]) + pd.Timedelta(
        hours=1
    )
    table = table[table["timestamp"] < test_start.tz_localize("Europe/Helsinki")]
    actual = table.set_index("timestamp")

    predictions = []
    for fold in validation_folds(config):
        hours = forecast_hours(
            fold["forecast_days"],
            forecast["issue_days_before"],
            forecast["issue_hour_utc"],
        )
        hours["refit_month"] = fold["month"]
        actual_hours = actual.reindex(hours["timestamp"])
        hours["actual_mw"] = actual_hours["consumption_mw"].to_numpy()
        hours["actual_minutes"] = actual_hours["consumption_mw_count"].to_numpy()
        for model, days in config["benchmarks"].items():
            predictions.append(
                hours.assign(
                    model=model,
                    forecast_mw=lagged_consumption(table, hours, days),
                )
            )
    predictions = pd.concat(predictions, ignore_index=True)

    run_dir = ROOT / "results" / run_id
    run_dir.mkdir(parents=True)
    predictions.to_parquet(run_dir / "predictions.parquet", index=False)
    shutil.copy(config_path, run_dir / "config.yaml")
    (run_dir / "run.json").write_text(json.dumps(run, indent=2))
    print(f"saved {len(predictions)} predictions to {run_dir}")
