"""Rolling-origin validation folds, the error report of saved predictions and
the test of model differences."""

import numpy as np
import pandas as pd

from boiler_forecast.features import market_day, market_day_quarters


def latest_complete_day(
    issue_time: pd.Timestamp, load_delay: pd.Timedelta
) -> pd.Timestamp:
    """The latest market day whose every quarter has ended and been published
    by `issue_time` (UTC): its last quarter is published `load_delay` after
    the day ends (see features.published_at).

    Market day D ends at 01:00 Finnish time on D+1.
    """
    day = issue_time.tz_convert("Europe/Helsinki").tz_localize(None).normalize()
    while (day + pd.Timedelta(days=1, hours=1)).tz_localize(
        "Europe/Helsinki"
    ) + load_delay > issue_time:
        day -= pd.Timedelta(days=1)
    return day


def validation_folds(config: dict) -> list[dict]:
    """The refits of the rolling-origin validation, one per month.

    Each fold has `month` (YYYY-MM), `forecast_days`, the market days of the
    month, and `train_days`, the market days up to the latest day complete
    and published at the issue time of the month's first forecast: at most
    `training_window_days` of them, and none before the start of the
    development period. The window grows from fold to fold until it reaches
    the cap, then rolls; the Giacomini-White test needs a bounded window.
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
        last_train_day = latest_complete_day(
            first_issue, pd.Timedelta(minutes=config["features"]["load_delay_minutes"])
        )
        window = pd.Timedelta(days=validation["training_window_days"] - 1)
        first_train_day = max(first_day, last_train_day - window)
        folds.append(
            {
                "month": str(month),
                "train_days": list(pd.date_range(first_train_day, last_train_day)),
                "forecast_days": list(pd.date_range(start, end)),
            }
        )
    return folds


def comparable_quarters(
    predictions: pd.DataFrame, min_actual_minutes: int
) -> pd.DataFrame:
    """Keep the quarters where the load was measured from at least
    `min_actual_minutes` one-minute values and every model has a forecast, so
    that all models are scored on the same quarters.

    `predictions` has one row per model and quarter, with columns `model`,
    `timestamp`, `forecast_mw`, `actual_mw` and `actual_minutes`. A forecast is
    missing when a lagged load quarter is missing in the data. Prints how many
    quarters were left out and why.
    """
    by_quarter = predictions.groupby("timestamp")
    no_actual = by_quarter["actual_mw"].first().isna()
    few_minutes = ~no_actual & (
        by_quarter["actual_minutes"].first() < min_actual_minutes
    )
    no_forecast = by_quarter["forecast_mw"].apply(lambda f: f.isna().any())
    keep = ~no_actual & ~few_minutes & ~no_forecast
    print(
        f"comparable_quarters: {keep.sum()} of {len(keep)} quarters kept; "
        f"{no_actual.sum()} without measured load, "
        f"{few_minutes.sum()} measured from fewer than {min_actual_minutes} "
        f"minutes, {(no_forecast & ~no_actual & ~few_minutes).sum()} more "
        f"without a forecast from some model"
    )
    return predictions[predictions["timestamp"].isin(keep.index[keep])]


def daily_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    """Errors of each model by market day, separating how much energy the
    model forecast for the day from when in the day it placed it.

    Error is forecast minus actual. Indexed by `model` and `market_day`, with
    columns `quarters` (the comparable quarters of the day),
    `energy_error_mwh` (the sum of the errors times 0.25 h: an error of 1 MW
    for one quarter is 0.25 MWh), `level_error_mw` (the mean error of the
    day), `shape_mae_mw` and `mae_mw`.

    `shape_mae_mw` is the error in the shape of the day: the mean absolute
    error left after the day's forecast is multiplied by the factor that gives
    it the measured energy of the day. A forecast twice too high in every
    quarter thus has no shape error, as it places the right shares of the
    energy in the right quarters. Subtracting the day's mean error instead
    would leave an error there. Negative forecasts count as 0 MW in this
    measure only, because they could bring the forecast energy close to zero
    and the factor out of bounds. The shape error is missing on a day whose
    forecast is 0 MW or below in every quarter. The energy and shape errors do
    not add up to the MAE.

    Run comparable_quarters first. A day with dropped quarters sums fewer
    quarters and its energy error is not rescaled; prints how many model-days
    have fewer quarters than their market day (92, 96 or 100), and how many
    have no shape error.
    """
    data = predictions.assign(
        market_day=market_day(predictions["timestamp"]),
        error=predictions["forecast_mw"] - predictions["actual_mw"],
    )
    data["energy_error_mwh"] = data["error"] * 0.25
    data["abs_error"] = data["error"].abs()
    data["shape_forecast_mw"] = data["forecast_mw"].clip(lower=0)
    totals = data.groupby(["model", "market_day"])[
        ["actual_mw", "shape_forecast_mw"]
    ].transform("sum")
    forecast_total = totals["shape_forecast_mw"]
    factor = totals["actual_mw"] / forecast_total.where(forecast_total > 0)
    data["abs_shape_error"] = (
        data["shape_forecast_mw"] * factor - data["actual_mw"]
    ).abs()
    table = data.groupby(["model", "market_day"]).agg(
        quarters=("error", "size"),
        energy_error_mwh=("energy_error_mwh", "sum"),
        level_error_mw=("error", "mean"),
        shape_mae_mw=("abs_shape_error", "mean"),
        mae_mw=("abs_error", "mean"),
    )
    days = table.index.get_level_values("market_day").to_series()
    incomplete = table["quarters"].to_numpy() < market_day_quarters(days)
    print(
        f"daily_errors: {incomplete.sum()} of {len(table)} model-days have "
        f"fewer comparable quarters than their market day; "
        f"{table['shape_mae_mw'].isna().sum()} have no shape error because "
        f"their forecast is never above 0 MW"
    )
    return table


def monthly_errors(predictions: pd.DataFrame, rmae_reference: str) -> pd.DataFrame:
    """Errors of each model by month of the market day, and over all months.

    Error is forecast minus actual, in MW. Columns: `quarters`, `mean_load_mw`,
    `mae_mw`, `mae_over_mean_load` (MAE divided by the mean load, which shows
    whether errors grow faster than the load level), `rmae` (MAE divided by
    the MAE of the model `rmae_reference` in the same month: the rMAE of Lago
    et al. 2021), `bias_mw` (mean error; negative when the model forecasts too
    low), `p90_abs_error_mw`, `max_abs_error_mw`,
    `negative_forecast_quarters` (quarters forecast below 0 MW; always 0 in
    runs after 24 December 2026, which raise negative forecasts to 0 MW), and
    from daily_errors the monthly means `mean_abs_energy_error_mwh` and
    `mean_shape_mae_mw` (over the days that have a shape error).
    Run comparable_quarters first so that every model is scored on the same
    quarters, which also makes rMAE compare the same quarters.
    """
    data = predictions.assign(
        month=market_day(predictions["timestamp"]).dt.strftime("%Y-%m"),
        error=predictions["forecast_mw"] - predictions["actual_mw"],
    )
    data["abs_error"] = data["error"].abs()
    daily = daily_errors(predictions).reset_index()
    daily["month"] = daily["market_day"].dt.strftime("%Y-%m")
    daily["abs_energy_error_mwh"] = daily["energy_error_mwh"].abs()
    tables = []
    for quarters, days in [
        (data, daily),
        (data.assign(month="all"), daily.assign(month="all")),
    ]:
        table = quarters.groupby(["model", "month"]).agg(
            quarters=("error", "size"),
            mean_load_mw=("actual_mw", "mean"),
            mae_mw=("abs_error", "mean"),
            bias_mw=("error", "mean"),
            p90_abs_error_mw=("abs_error", lambda e: e.quantile(0.9)),
            max_abs_error_mw=("abs_error", "max"),
            negative_forecast_quarters=("forecast_mw", lambda f: int((f < 0).sum())),
        )
        table.insert(3, "mae_over_mean_load", table["mae_mw"] / table["mean_load_mw"])
        reference_mae = table.loc[rmae_reference, "mae_mw"]
        table.insert(4, "rmae", table["mae_mw"].div(reference_mae, level="month"))
        day_means = days.groupby(["model", "month"]).agg(
            mean_abs_energy_error_mwh=("abs_energy_error_mwh", "mean"),
            mean_shape_mae_mw=("shape_mae_mw", "mean"),
        )
        tables.append(table.join(day_means))
    return pd.concat(tables).sort_index()


def errors_by_range(
    predictions: pd.DataFrame, values: pd.Series, edges: list[float]
) -> pd.DataFrame:
    """Errors of each model by the range of a condition, such as the price.

    `values` has the condition of each row of `predictions`, on the same index.
    `edges` are the limits between the ranges: [0, 10] gives below 0, from 0 to
    below 10, and 10 or more. Error is forecast minus actual, in MW. Indexed by
    `model` and `range`, with `quarters`, `days` (market days with a quarter in
    the range), `mean_load_mw`, `mae_mw` and `bias_mw`. Raises if a row has no
    value. Run comparable_quarters first.
    """
    if values.isna().any():
        raise ValueError(f"{values.isna().sum()} rows have no value of the condition")
    labels = [
        f"below {edges[0]}",
        *[f"{a} to {b}" for a, b in zip(edges, edges[1:], strict=False)],
        f"{edges[-1]} or more",
    ]
    ranges = pd.cut(values, [-np.inf, *edges, np.inf], right=False, labels=labels)
    error = predictions["forecast_mw"] - predictions["actual_mw"]
    data = predictions.assign(range=ranges, error=error, abs_error=error.abs())
    return data.groupby(["model", "range"], observed=True).agg(
        quarters=("error", "size"),
        days=("market_day", "nunique"),
        mean_load_mw=("actual_mw", "mean"),
        mae_mw=("abs_error", "mean"),
        bias_mw=("error", "mean"),
    )


def input_selection(errors: pd.DataFrame) -> pd.DataFrame:
    """The backward elimination of input groups, for each model family on its
    own: a group is dropped if the family's MAE over all validation months is
    lower without it.

    `errors` is the table of monthly_errors. Each family has an experiment
    `<family>_all_inputs` and one `<family>_without_<group>` per tested group.
    Returns one row per family and group with `mae_all_inputs_mw`,
    `mae_without_group_mw`, `difference_mw` (without the group minus all
    inputs: negative when the forecasts are better without it) and
    `drop_group`.
    """
    mae = errors.xs("all", level="month")["mae_mw"]
    rows = []
    for name in mae.index:
        family, without, group = name.partition("_without_")
        if without and f"{family}_all_inputs" in mae.index:
            mae_all = mae[f"{family}_all_inputs"]
            rows.append(
                {
                    "family": family,
                    "group": group,
                    "mae_all_inputs_mw": mae_all,
                    "mae_without_group_mw": mae[name],
                    "difference_mw": mae[name] - mae_all,
                    "drop_group": mae[name] < mae_all,
                }
            )
    return pd.DataFrame(rows)


def giacomini_white(loss_a: np.ndarray, loss_b: np.ndarray) -> float:
    """p-value of the one-sided Giacomini-White test of conditional predictive
    ability (Giacomini & White 2006): a small p-value means that model B is
    more accurate than model A.

    `loss_a` and `loss_b` are the daily mean absolute errors of the two models
    on the same market days, in date order (the `mae_mw` of daily_errors).
    Testing daily losses rather than quarters handles the strong
    autocorrelation of nearby quarters and the 92- and 100-quarter days.

    The loss differential d_t = loss_a - loss_b (positive when B is better) is
    multiplied by the test function (1, d_{t-2}), which gives z_t. The test
    function may use only what is known when the forecast is issued (Section
    3.3, p. 1556), and D-2 is the latest market day with complete losses at
    the issue time of day D. Day D is thus forecast two steps ahead, so the
    variance of z_t includes the covariance between consecutive days, at full
    weight (Eq. 6 and Theorem 3). That the losses of D-1 are partly known is
    not covered by the article; two steps is the choice made here.

    The statistic n * mean(z)' * inverse(variance) * mean(z) is compared with
    the chi-squared distribution with 2 degrees of freedom, whose survival
    function is exp(-x / 2). The p-value is 1 if B is not better on average.
    A small p-value rejects equal predictive ability, so report it with the
    difference in MAE.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    z = np.column_stack([d[2:], d[:-2] * d[2:]])
    mean = z.mean(axis=0)
    if mean[0] <= 0:
        return 1.0
    same_day = z.T @ z / len(z)
    next_day = z[1:].T @ z[:-1] / len(z)
    variance = same_day + next_day + next_day.T
    # The full weight can give a matrix that is not positive definite, so not
    # a variance. The Newey-West weight for one lag, 0.5, cannot be negative.
    if np.linalg.eigvalsh(variance).min() <= 0:
        variance = same_day + 0.5 * (next_day + next_day.T)
    # The pseudo-inverse equals the inverse unless the variance is singular,
    # as when d is the same on every day.
    inverse = np.linalg.pinv(variance, rcond=1e-10, hermitian=True)
    statistic = len(z) * mean @ inverse @ mean
    return float(np.exp(-statistic / 2))


def holm(p_values: list[float]) -> np.ndarray:
    """The p-values of a group of tests after Holm's correction (Holm 1979),
    in the order given.

    With many tests, some small p-values appear by chance. The smallest of m
    p-values is multiplied by m, the next by m - 1 and so on. A corrected value
    is never below that of a smaller p-value, and at most 1. A corrected value
    below 0.05 is significant at the 5 % level for the whole group.
    """
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    corrected = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    result = np.empty(len(p))
    result[order] = np.minimum(corrected, 1)
    return result
