"""Make the thesis tables from the saved predictions of one run. Never trains
models.

Writes the outputs to figures/<run_id>/, so that every thesis table can be
traced to the run it was made from; regenerating a run overwrites its files.

figures/<run_id>/monthly_errors.csv: the errors of each model by month and over
all months, on the quarter-hours where every model has a forecast and the load
was measured from enough minutes (from the run's copy of the config). Besides
MAE, bias and the largest errors, it has rMAE against the config's reference
model, the number of quarters forecast below 0 MW, and monthly means of the
daily energy and shape errors.

figures/<run_id>/errors_by_price.csv and errors_by_temperature.csv: the MAE and
mean error of each model on the same quarters, by the price of the quarter
(EUR/MWh) and by the mean temperature forecast for the market day (C).

figures/<run_id>/largest_errors.csv: the 10 market days with the highest MAE of
each model, with the mean load, price and temperature forecast of the day.

figures/<run_id>/model_tests.csv: one row per model pair [A, B] of the config's
`evaluation.comparisons`, with the mean daily MAE of each model on the same
quarters, the number of days and the p-value of the Giacomini-White test (a
small p-value means B is more accurate than A), before and after Holm's
correction within each group of comparisons. Runs made before the
comparisons were added to the config (plan A4) get no model tests.

figures/<run_id>/input_selection.csv: for runs with experiments named
`<family>_all_inputs`, the MAE of each family with all inputs and without each
input group, and whether the group is dropped (evaluation.input_selection).

figures/<run_id>/frozen_vs_refitted.svg: for runs with experiments that set
`frozen: true` (plan C2), the monthly MAE and mean error of each frozen
experiment `<name>_frozen` and its refitted experiment `<name>`, in the
project's plot style (boiler_forecast.plotting), 15 cm wide.

Hourly runs, made before the forecasts moved to quarter-hours on 16 December
2026, cannot be reported.

Usage: uv run python scripts/generate_results.py [run_id]
The run_id defaults to the newest run in results/.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from boiler_forecast.evaluation import (
    comparable_quarters,
    daily_errors,
    errors_by_range,
    giacomini_white,
    holm,
    input_selection,
    monthly_errors,
)
from boiler_forecast.plotting import (
    BLUE,
    RED,
    WIDTH_INCHES,
    YELLOW,
    apply_style,
    label,
)

ROOT = Path(__file__).resolve().parents[1]

# Limits of the ranges in errors_by_price.csv (EUR/MWh) and
# errors_by_temperature.csv (C). Only for presenting the results: no model or
# decision uses them. 17 C is the base of the heating degrees.
PRICE_EDGES = [0, 10, 30, 60]
TEMPERATURE_EDGES = [-10, 0, 10, 17]


def plot_frozen_vs_refitted(errors: pd.DataFrame, frozen: list[str], path: Path):
    """Plot the monthly MAE and mean error (MW) of each frozen experiment, dashed,
    and of its refitted experiment, the same name without `_frozen`, solid, in
    the same colour (Paul Tol's blue, red and yellow, which also differ in
    greyscale). `errors` is the table of monthly_errors."""
    apply_style()
    figure, axes = plt.subplots(2, 1, figsize=(WIDTH_INCHES, 12 / 2.54), sharex=True)
    for colour, name in zip([BLUE, RED, YELLOW], frozen, strict=True):
        refitted = name.removesuffix("_frozen")
        for model, style in ((refitted, "-"), (name, "--")):
            monthly = errors.loc[model].drop(index="all")
            axes[0].plot(
                monthly.index,
                monthly["mae_mw"],
                style,
                color=colour,
                label=label(model),
            )
            axes[1].plot(monthly.index, monthly["bias_mw"], style, color=colour)
    axes[0].set_ylabel("MAE (MW)")
    axes[1].set_ylabel("Mean error (MW)")
    axes[1].axhline(0, color="grey", linewidth=0.8)
    axes[1].tick_params(axis="x", rotation=45)
    figure.legend(loc="lower center", ncols=3, fontsize=8, frameon=False)
    axes[0].set_title("Frozen (trained once before October 2025) and refitted models")
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    figure.savefig(path)
    plt.close(figure)
    print(f"saved {path}")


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
    # The error report assumes quarters (the energy error is 0.25 h per row),
    # so an hourly run, whose forecasts all start on the hour, is refused.
    if (predictions["timestamp"].dt.minute == 0).all():
        sys.exit(f"run {run_id} forecasts hours, not quarter-hours")
    evaluation = config["evaluation"]
    comparable = comparable_quarters(predictions, evaluation["min_actual_minutes"])
    errors = monthly_errors(comparable, evaluation["rmae_reference"])
    figures_dir = ROOT / "figures" / run_id
    figures_dir.mkdir(exist_ok=True)
    errors.round(3).to_csv(figures_dir / "monthly_errors.csv")
    print(f"saved {figures_dir / 'monthly_errors.csv'}")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(errors.round(3).to_string())
    # Price and temperature of each quarter, from the table the run was made with.
    interim = ROOT / "data" / "interim"
    manifests = json.loads((interim / "quarter_hourly_manifests.json").read_text())
    if manifests == run["manifests"]:
        table = pd.read_parquet(interim / "quarter_hourly.parquet")
        conditions = comparable.merge(
            table[["timestamp", "price_eur_mwh", "temperature_forecast_c"]],
            on="timestamp",
            how="left",
            validate="many_to_one",
        )
        by_day = conditions.groupby(["model", "market_day"])
        day_temperature = by_day["temperature_forecast_c"].transform("mean")
        for name, values, edges in [
            ("price", conditions["price_eur_mwh"], PRICE_EDGES),
            ("temperature", day_temperature, TEMPERATURE_EDGES),
        ]:
            by_range = errors_by_range(conditions, values, edges)
            by_range.round(3).to_csv(figures_dir / f"errors_by_{name}.csv")
            print(f"saved {figures_dir / f'errors_by_{name}.csv'}")
        days = daily_errors(comparable)[["mae_mw", "level_error_mw", "shape_mae_mw"]]
        days = days.join(
            by_day.agg(
                mean_load_mw=("actual_mw", "mean"),
                mean_price_eur_mwh=("price_eur_mwh", "mean"),
                mean_temperature_forecast_c=("temperature_forecast_c", "mean"),
            )
        )
        largest = days.sort_values("mae_mw", ascending=False).groupby("model").head(10)
        largest = largest.sort_index(level="model", sort_remaining=False)
        largest.round(3).to_csv(figures_dir / "largest_errors.csv")
        print(f"saved {figures_dir / 'largest_errors.csv'}")
    else:
        print(
            "the quarter-hourly table was built from other data than this run, so "
            "no errors by price or temperature"
        )

    frozen = [m for m, e in config["experiments"].items() if e.get("frozen") is True]
    if frozen:
        plot_frozen_vs_refitted(errors, frozen, figures_dir / "frozen_vs_refitted.svg")

    if any(name.endswith("_all_inputs") for name in config["experiments"]):
        selection = input_selection(errors)
        selection.round(3).to_csv(figures_dir / "input_selection.csv", index=False)
        print(f"saved {figures_dir / 'input_selection.csv'}")
        print(selection.round(3).to_string(index=False))

    if "comparisons" not in evaluation:
        print("this run's config has no comparisons, so no model tests")
        sys.exit()
    # Daily MAE of each model, one column per model, in date order. Every model
    # has the same comparable quarters, so the same days.
    daily = daily_errors(comparable)["mae_mw"].unstack("model")
    all_days = pd.date_range(daily.index[0], daily.index[-1])
    print(
        f"model tests on {len(daily)} market days; {len(all_days) - len(daily)} "
        f"days have no comparable quarters, so their neighbours are adjacent "
        f"in the test"
    )
    # Runs before 24 December 2026 have one list of pairs without group names.
    groups = evaluation["comparisons"]
    if isinstance(groups, list):
        groups = {"all": groups}
    tests = pd.DataFrame(
        [
            {
                "group": group,
                "model_a": a,
                "model_b": b,
                "mean_daily_mae_a_mw": round(daily[a].mean(), 3),
                "mean_daily_mae_b_mw": round(daily[b].mean(), 3),
                "days": len(daily),
                "p_value": giacomini_white(daily[a].to_numpy(), daily[b].to_numpy()),
            }
            for group, pairs in groups.items()
            for a, b in pairs
        ]
    )
    tests["p_value_holm"] = tests.groupby("group")["p_value"].transform(holm)
    tests.to_csv(figures_dir / "model_tests.csv", index=False)
    print(f"saved {figures_dir / 'model_tests.csv'}")
    print(tests.to_string(index=False))
