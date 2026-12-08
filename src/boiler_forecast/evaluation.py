"""Rolling-origin validation folds and the error report of saved predictions."""

import pandas as pd

from boiler_forecast.features import market_day


def latest_complete_day(issue_time: pd.Timestamp) -> pd.Timestamp:
    """The latest market day whose every hour has ended by `issue_time` (UTC).

    Market day D ends at 01:00 Finnish time on D+1.
    """
    day = issue_time.tz_convert("Europe/Helsinki").tz_localize(None).normalize()
    while (day + pd.Timedelta(days=1, hours=1)).tz_localize(
        "Europe/Helsinki"
    ) > issue_time:
        day -= pd.Timedelta(days=1)
    return day


def validation_folds(config: dict) -> list[dict]:
    """The refits of the rolling-origin validation, one per month.

    Each fold has `month` (YYYY-MM), `forecast_days`, the market days of the
    month, and `train_days`, every market day from the start of the
    development period to the latest day complete at the issue time of the
    month's first forecast. The training window expands from fold to fold.
    Forecast days never reach the end of the development period, so the test
    period is never forecast here.
    """
    development = config["periods"]["development"]
    first_day = pd.Timestamp(development["start"])
    development_end = pd.Timestamp(development["end"])
    forecast = config["forecast"]
    validation = config["validation"]
    months = pd.period_range(
        validation["first_month"], validation["last_month"], freq="M"
    )
    folds = []
    for month in months:
        start = month.start_time
        end = min(month.end_time.normalize(), development_end - pd.Timedelta(days=1))
        first_issue = (
            start
            - pd.Timedelta(days=forecast["issue_days_before"])
            + pd.Timedelta(hours=forecast["issue_hour_utc"])
        ).tz_localize("UTC")
        last_train_day = latest_complete_day(first_issue)
        folds.append(
            {
                "month": str(month),
                "train_days": list(pd.date_range(first_day, last_train_day)),
                "forecast_days": list(pd.date_range(start, end)),
            }
        )
    return folds


def comparable_hours(
    predictions: pd.DataFrame, min_actual_minutes: int
) -> pd.DataFrame:
    """Keep the hours where the load was measured from at least
    `min_actual_minutes` one-minute values and every model has a forecast, so
    that all models are scored on the same hours.

    `predictions` has one row per model and hour, with columns `model`,
    `timestamp`, `forecast_mw`, `actual_mw` and `actual_minutes`. A forecast is
    missing when a lagged load hour is missing in the data. Prints how many
    hours were left out and why.
    """
    by_hour = predictions.groupby("timestamp")
    no_actual = by_hour["actual_mw"].first().isna()
    few_minutes = ~no_actual & (by_hour["actual_minutes"].first() < min_actual_minutes)
    no_forecast = by_hour["forecast_mw"].apply(lambda f: f.isna().any())
    keep = ~no_actual & ~few_minutes & ~no_forecast
    print(
        f"comparable_hours: {keep.sum()} of {len(keep)} hours kept; "
        f"{no_actual.sum()} without measured load, "
        f"{few_minutes.sum()} measured from fewer than {min_actual_minutes} "
        f"minutes, {(no_forecast & ~no_actual & ~few_minutes).sum()} more "
        f"without a forecast from some model"
    )
    return predictions[predictions["timestamp"].isin(keep.index[keep])]


def monthly_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    """Errors of each model by month of the market day, and over all months.

    Error is forecast minus actual, in MW. Columns: `hours`, `mean_load_mw`,
    `mae_mw`, `relative_mae` (MAE divided by the mean load, which shows
    whether errors grow faster than the load level), `bias_mw` (mean error;
    negative when the model forecasts too low), `p90_abs_error_mw` and
    `max_abs_error_mw`. Run comparable_hours first so that every model is
    scored on the same hours.
    """
    data = predictions.assign(
        month=market_day(predictions["timestamp"]).dt.strftime("%Y-%m"),
        error=predictions["forecast_mw"] - predictions["actual_mw"],
    )
    data["abs_error"] = data["error"].abs()
    tables = []
    for months in [data, data.assign(month="all")]:
        grouped = months.groupby(["model", "month"])
        table = grouped.agg(
            hours=("error", "size"),
            mean_load_mw=("actual_mw", "mean"),
            mae_mw=("abs_error", "mean"),
            bias_mw=("error", "mean"),
            p90_abs_error_mw=("abs_error", lambda e: e.quantile(0.9)),
            max_abs_error_mw=("abs_error", "max"),
        )
        table.insert(3, "relative_mae", table["mae_mw"] / table["mean_load_mw"])
        tables.append(table)
    return pd.concat(tables).sort_index()
