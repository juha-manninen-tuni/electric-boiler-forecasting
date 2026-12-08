"""Make the thesis tables from the saved predictions of one run. Never trains
models.

Writes figures/monthly_errors.csv: the errors of each model by month and over
all months, on the hours where every model has a forecast.

Usage: uv run python scripts/generate_results.py [run_id]
The run_id defaults to the newest run in results/.
"""

import sys
from pathlib import Path

import pandas as pd

from boiler_forecast.evaluation import comparable_hours, monthly_errors

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    runs = sorted(p.name for p in (ROOT / "results").glob("*T*Z") if p.is_dir())
    run_id = sys.argv[1] if len(sys.argv) > 1 else runs[-1]
    predictions = pd.read_parquet(ROOT / "results" / run_id / "predictions.parquet")
    print(f"run {run_id}")

    errors = monthly_errors(comparable_hours(predictions))
    errors.round(3).to_csv(ROOT / "figures" / "monthly_errors.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(errors.round(3).to_string())
