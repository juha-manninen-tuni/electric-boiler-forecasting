"""Training and forecasting of the gradient-boosted trees (LightGBM)."""

import lightgbm as lgb
import numpy as np
import pandas as pd


def training_hours(
    hours: pd.DataFrame, train_days: list[pd.Timestamp], min_actual_minutes: int
) -> pd.Series:
    """Which rows of `hours` a model is trained on: the hours of `train_days`
    whose load was measured from at least `min_actual_minutes` one-minute
    values, the same hours that would be scored.

    `hours` has columns `market_day`, `actual_mw` and `actual_minutes`.
    Returns a boolean mask and prints how many hours of the training days were
    left out.
    """
    in_window = hours["market_day"].isin(train_days)
    measured = hours["actual_mw"].notna() & (
        hours["actual_minutes"] >= min_actual_minutes
    )
    keep = in_window & measured
    print(
        f"training_hours: {keep.sum()} of {in_window.sum()} hours kept; "
        f"{(in_window & ~measured).sum()} without load measured from at least "
        f"{min_actual_minutes} minutes"
    )
    return keep


def lightgbm_forecast(
    train: pd.DataFrame,
    forecast: pd.DataFrame,
    columns: list[str],
    params: dict,
) -> np.ndarray:
    """Train LightGBM on the load (MW) of the `train` hours and forecast the
    load (MW) of the `forecast` hours.

    The target is the load itself, with no adjustment for the growth of the
    boiler fleet: trees cannot forecast above the loads seen in training.
    Both frames have the feature `columns`, and `train` also `actual_mw`.
    `params` are LightGBM parameters from the config; training uses
    LightGBM's defaults otherwise.
    """
    data = lgb.Dataset(train[columns], label=train["actual_mw"])
    model = lgb.train({**params, "verbose": -1}, data)
    return model.predict(forecast[columns])
