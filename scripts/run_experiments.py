"""Run the rolling-origin validation of the development period and save the
predictions to results/<run_id>/, where run_id is the start time in UTC.

Reads data/interim/quarter_hourly.parquet (built by
scripts/build_quarter_hourly.py) and config/experiment.yaml. Each month of the
validation, the benchmarks forecast from lagged load, from the mean load of
recent days or from the price rank of each quarter (trained on the same
quarters as the models), and each named experiment of the config trains its
model family (LightGBM with the tree settings it names, a linear model with
the penalty it names, or the MLP) on the quarters complete at the month's first issue
time; a level-relative experiment (plan D3) trains on the load relative to the
recent level and adds the level back to its forecast, a normalised experiment
(plan D2) divides the load by a capacity proxy and multiplies it back, and the
two-stage model (plan D4) forecasts each day's mean load and each quarter's
share of it. Negative forecasts are raised to 0 MW, and market days without a
temperature forecast are neither trained on nor forecast. Saves:

- predictions.parquet: one row per model and forecast quarter, with the actual
  load and the number of minutes it is the mean of,
- config.yaml: a copy of the config,
- run.json: the Git commit, whether the working tree had uncommitted changes, and
  the data manifests the quarter-hourly table was built from.

Usage: uv run python scripts/run_experiments.py
"""

import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from boiler_forecast.evaluation import validation_folds
from boiler_forecast.features import (
    experiment_columns,
    experiment_inputs,
    forecast_quarters,
    from_level_relative,
    from_normalised,
    lagged_load,
    load_level,
    model_features,
    running_max_proxy,
    to_level_relative,
    to_normalised,
)
from boiler_forecast.models import (
    lasso_forecast,
    lightgbm_forecast,
    mlp_forecast,
    price_rank_benchmark,
    training_quarters,
    two_stage_forecast,
)
from boiler_forecast.quarter_hourly import mask_short_quarters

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
    # The config as read now: the run saves this text, so a later change to the
    # file cannot alter the run's record.
    config_text = config_path.read_text(encoding="utf-8")
    config = yaml.safe_load(config_text)
    forecast = config["forecast"]
    # Read the run record first, so that a failure here leaves no run behind.
    manifests = ROOT / "data" / "interim" / "quarter_hourly_manifests.json"
    run = {**git_state(), "manifests": json.loads(manifests.read_text())}

    table = pd.read_parquet(ROOT / "data" / "interim" / "quarter_hourly.parquet")
    # The test period must not be seen here: drop every quarter from the start
    # of its first market day (01:00 Finnish time) on.
    test_start = pd.Timestamp(config["periods"]["test"]["start"]) + pd.Timedelta(
        hours=1
    )
    table = table[table["timestamp"] < test_start.tz_localize("Europe/Helsinki")]
    # One rule for scoring, training and lagged features: a quarter measured
    # from too few minutes has no load anywhere.
    table = mask_short_quarters(table, config["evaluation"]["min_actual_minutes"])
    # Every market day from the start of the development period to the last
    # forecast day, each with its own issue time. A day's features do not
    # depend on the fold, so they are built once; each fold trains on its
    # training days and forecasts its forecast days.
    folds = validation_folds(config)
    days = pd.date_range(
        config["periods"]["development"]["start"], folds[-1]["forecast_days"][-1]
    )
    quarters = forecast_quarters(
        list(days), forecast["issue_days_before"], forecast["issue_hour_utc"]
    )
    actual = table.set_index("timestamp").reindex(quarters["timestamp"])
    quarters["actual_mw"] = actual["load_mw"].to_numpy()
    quarters["actual_minutes"] = actual["load_mw_count"].to_numpy()
    features = model_features(
        table, quarters, list(config["benchmarks"].values()), config["features"]
    )
    data = pd.concat([quarters, features], axis=1)
    # Market days without a usable temperature forecast are left out of the
    # training and the forecasts of every model, so that experiments with and
    # without temperature use the same days.
    has_temperature = data["heating_degrees_forecast_c"].notna()
    left_out = quarters.loc[~has_temperature, "market_day"].dt.date.unique()
    print(f"market days left out, no temperature forecast: {[*map(str, left_out)]}")
    # Each experiment's feature columns and input rows, checked before any
    # model is trained: no experiment without prices has a price group, and
    # only an experiment with perfect_temperature: true gets the realised
    # temperature of the forecast day.
    columns = {
        model: experiment_columns(
            model, experiment, config["feature_groups"], config["price_groups"]
        )
        for model, experiment in config["experiments"].items()
    }
    # The two-stage experiments (plan D4) also have the feature columns of
    # their daily energy stage, checked the same way.
    energy_columns = {
        model: experiment_columns(
            model,
            {"feature_groups": experiment["energy_feature_groups"]},
            config["feature_groups"],
            config["price_groups"],
        )
        for model, experiment in config["experiments"].items()
        if experiment["model"] == "two_stage"
    }
    inputs = {
        model: experiment_inputs(data, table, quarters, experiment, columns[model])
        for model, experiment in config["experiments"].items()
    }
    # Experiments with level_relative: true (plan D3) learn the load relative
    # to the recent level of each market day and add the level back to the
    # forecast. Their training quarters without a level (the first days of
    # the development period, whose window has no load) are left out.
    window = config["level_relative"]
    recent_level = load_level(
        table,
        quarters,
        window["first_day_before"],
        window["last_day_before"],
        config["features"],
    )
    has_level = pd.Series(recent_level, index=quarters.index).notna()
    for model, experiment in config["experiments"].items():
        if experiment.get("level_relative") is True:
            inputs[model] = to_level_relative(inputs[model], recent_level)
    # Experiments with normalised: true (plan D2) divide the target and the
    # load features by the capacity proxy and multiply the forecast back.
    # Their training quarters without a proxy (the first days of the
    # development period) are left out.
    normalisation = config["normalisation"]
    proxy = running_max_proxy(
        table,
        quarters,
        normalisation["daily_quantile"],
        normalisation["window_days"],
        config["features"],
    )
    has_proxy = pd.Series(proxy, index=quarters.index).notna()
    for model, experiment in config["experiments"].items():
        if experiment.get("normalised") is True:
            inputs[model] = to_normalised(
                inputs[model], proxy, normalisation["min_proxy_mw"]
            )

    # Experiments with frozen: true (plan C2) are trained in every fold on the
    # training quarters of the first fold, the market days complete before the
    # first validation month, so they are never refitted on newer data. The
    # model of each fold is the same, as training is deterministic.
    is_frozen_train = training_quarters(
        quarters, folds[0]["train_days"], config["evaluation"]["min_actual_minutes"]
    )
    is_frozen_train &= has_temperature

    predictions = []
    for fold in folds:
        print(f"fold {fold['month']}")
        is_forecast = quarters["market_day"].isin(fold["forecast_days"])
        is_forecast &= has_temperature
        fold_quarters = quarters[is_forecast].assign(refit_month=fold["month"])
        for model, lag in config["benchmarks"].items():
            predictions.append(
                fold_quarters.assign(
                    model=model,
                    forecast_mw=lagged_load(
                        table, fold_quarters, lag, config["features"]
                    ),
                )
            )
        for model, window in config["mean_benchmarks"].items():
            predictions.append(
                fold_quarters.assign(
                    model=model,
                    forecast_mw=load_level(
                        table,
                        fold_quarters,
                        window["first_day_before"],
                        window["last_day_before"],
                        config["features"],
                    ),
                )
            )
        is_train = training_quarters(
            quarters, fold["train_days"], config["evaluation"]["min_actual_minutes"]
        )
        is_train &= has_temperature
        price_rank = config["price_rank_benchmark"]
        level = load_level(
            table,
            fold_quarters,
            price_rank["first_day_before"],
            price_rank["last_day_before"],
            config["features"],
        )
        predictions.append(
            fold_quarters.assign(
                model="price_rank_benchmark",
                forecast_mw=price_rank_benchmark(
                    data[is_train], data[is_forecast], level, price_rank["n_bins"]
                ),
            )
        )
        for model, experiment in config["experiments"].items():
            train = is_frozen_train if experiment.get("frozen") is True else is_train
            level_relative = experiment.get("level_relative") is True
            if level_relative:
                print(
                    f"{model}: {(train & ~has_level).sum()} training quarters "
                    f"without a recent level left out"
                )
                train = train & has_level
            normalised = experiment.get("normalised") is True
            if normalised:
                print(
                    f"{model}: {(train & ~has_proxy).sum()} training quarters "
                    f"without a capacity proxy left out"
                )
                train = train & has_proxy
            if experiment["model"] == "lightgbm":
                settings = config["lightgbm_settings"][experiment["lightgbm_settings"]]
                forecast_mw = lightgbm_forecast(
                    inputs[model][train],
                    inputs[model][is_forecast],
                    columns[model],
                    {**config["lightgbm"], **settings},
                )
            elif experiment["model"] == "lasso":
                forecast_mw = lasso_forecast(
                    inputs[model][train],
                    inputs[model][is_forecast],
                    columns[model],
                    experiment["penalty"],
                    config["lasso"]["price_transform"],
                    experiment.get("interaction"),
                )
            elif experiment["model"] == "mlp":
                forecast_mw = mlp_forecast(
                    inputs[model][train],
                    inputs[model][is_forecast],
                    columns[model],
                    config["mlp"],
                )
            elif experiment["model"] == "two_stage":
                forecast_mw = two_stage_forecast(
                    inputs[model][train],
                    inputs[model][is_forecast],
                    energy_columns[model],
                    columns[model],
                    config["two_stage"],
                    config["lightgbm"],
                    config["lasso"]["price_transform"],
                )
            else:
                raise ValueError(f"unknown model {experiment['model']} of {model}")
            if level_relative:
                forecast_mw = from_level_relative(
                    forecast_mw, recent_level[is_forecast.to_numpy()]
                )
            if normalised:
                forecast_mw = from_normalised(
                    forecast_mw, proxy[is_forecast.to_numpy()]
                )
            predictions.append(
                fold_quarters.assign(model=model, forecast_mw=forecast_mw)
            )
    predictions = pd.concat(predictions, ignore_index=True)
    # The load cannot be negative, so a negative forecast becomes 0 MW. A
    # missing forecast stays missing.
    negative = predictions["forecast_mw"] < 0
    print("forecasts raised to 0 MW:")
    print(negative.groupby(predictions["model"]).sum().to_string())
    predictions["forecast_mw"] = predictions["forecast_mw"].clip(lower=0)

    run_dir = ROOT / "results" / run_id
    run_dir.mkdir(parents=True)
    predictions.to_parquet(run_dir / "predictions.parquet", index=False)
    (run_dir / "config.yaml").write_text(config_text, encoding="utf-8")
    (run_dir / "run.json").write_text(json.dumps(run, indent=2))
    print(f"saved {len(predictions)} predictions to {run_dir}")
