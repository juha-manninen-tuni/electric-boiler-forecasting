"""Make the thesis tables from the saved predictions of one run. Never trains
models.

Writes figures/monthly_errors.csv: the errors of each model by month and over
all months, on the hours where every model has a forecast and the load was
measured from enough minutes (from the run's copy of the config). Besides
MAE, bias and the largest errors, it has rMAE against the config's reference
model and monthly means of the daily energy and shape errors. Runs made before
evaluation.rmae_reference was in the config cannot be reported.

Usage: uv run python scripts/generate_results.py [run_id]
The run_id defaults to the newest run in results/.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from boiler_forecast.evaluation import comparable_hours, monthly_errors

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    runs = sorted(p.name for p in (ROOT / "results").glob("*T*Z") if p.is_dir())
    if len(sys.argv) == 1 and not runs:
        sys.exit("no runs in results/; run scripts/run_experiments.py first")
    run_id = sys.argv[1] if len(sys.argv) > 1 else runs[-1]
    run_dir = ROOT / "results" / run_id
    run = json.loads((run_dir / "run.json").read_text())
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    print(f"run {run_id}, commit {run['commit']}")
    if run["uncommitted_changes"]:
        print(
            "WARNING: this run had uncommitted changes, so its results must not "
            "feed the thesis (CONTRIBUTING.md section 7)"
        )

    predictions = pd.read_parquet(run_dir / "predictions.parquet")
    evaluation = config["evaluation"]
    errors = monthly_errors(
        comparable_hours(predictions, evaluation["min_actual_minutes"]),
        evaluation["rmae_reference"],
    )
    errors.round(3).to_csv(ROOT / "figures" / "monthly_errors.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(errors.round(3).to_string())
