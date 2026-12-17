"""Compare LASSO and LightGBM for the daily energy stage of the two-stage
model (plan D4), once, by the rule of the decision log (17 December 2026).

In each validation fold, both models train stage 1 with the features of
`two_stage_with_prices` and forecast the mean load of each forecast day.
Prints the MAE of the daily mean load (MW) over the complete validation days
that both models forecast. The choice goes into `two_stage.energy_model` of
the config.

Usage: uv run python scripts/compare_energy_models.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from boiler_forecast.evaluation import validation_folds
from boiler_forecast.features import (
    experiment_columns,
    forecast_quarters,
    model_features,
)
from boiler_forecast.models import complete_days, energy_forecast, training_quarters
from boiler_forecast.quarter_hourly import mask_short_quarters

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text("utf-8"))
    forecast = config["forecast"]
    table = pd.read_parquet(ROOT / "data" / "interim" / "quarter_hourly.parquet")
    # The test period must not be seen here, as in run_experiments.py.
    test_start = pd.Timestamp(config["periods"]["test"]["start"]) + pd.Timedelta(
        hours=1
    )
    table = table[table["timestamp"] < test_start.tz_localize("Europe/Helsinki")]
    min_minutes = config["evaluation"]["min_actual_minutes"]
    table = mask_short_quarters(table, min_minutes)
    folds = validation_folds(config)
    days = pd.date_range(
        config["periods"]["development"]["start"], folds[-1]["forecast_days"][-1]
    )
    quarters = forecast_quarters(
        list(days), forecast["issue_days_before"], forecast["issue_hour_utc"]
    )
    actual = table.set_index("timestamp").reindex(quarters["timestamp"])
    quarters["actual_mw"] = actual["consumption_mw"].to_numpy()
    quarters["actual_minutes"] = actual["consumption_mw_count"].to_numpy()
    features = model_features(
        table, quarters, list(config["benchmarks"].values()), config["features"]
    )
    data = pd.concat([quarters, features], axis=1)
    experiment = config["experiments"]["two_stage_with_prices"]
    columns = experiment_columns(
        "two_stage_with_prices",
        {"feature_groups": experiment["energy_feature_groups"]},
        config["feature_groups"],
        config["price_groups"],
    )
    settings = config["two_stage"]

    rows = []
    for fold in folds:
        print(f"fold {fold['month']}")
        train = data[training_quarters(quarters, fold["train_days"], min_minutes)]
        is_forecast = quarters["market_day"].isin(fold["forecast_days"])
        forecasts = {
            model: energy_forecast(
                train,
                data[is_forecast],
                columns,
                model,
                settings["max_missing_quarters"],
                config["lightgbm"],
                config["lasso"]["price_transform"],
            )
            for model in ["lasso", "lightgbm"]
        }
        # The actual mean load of the complete forecast days.
        measured = data[training_quarters(quarters, fold["forecast_days"], min_minutes)]
        complete = complete_days(measured, settings["max_missing_quarters"])
        actual_mean = measured.groupby("market_day")["actual_mw"].mean().loc[complete]
        rows.append(
            pd.DataFrame(
                {
                    "actual_mw": actual_mean,
                    **{m: f.reindex(complete) for m, f in forecasts.items()},
                }
            )
        )
    days = pd.concat(rows)
    print(
        f"\n{days.notna().all(axis=1).sum()} of {len(days)} complete validation "
        f"days forecast by both models (the others lack an input of LASSO)"
    )
    days = days.dropna()
    for model in ["lasso", "lightgbm"]:
        mae = np.mean(np.abs(days[model] - days["actual_mw"]))
        print(f"{model}: MAE of the daily mean load {mae:.1f} MW")
