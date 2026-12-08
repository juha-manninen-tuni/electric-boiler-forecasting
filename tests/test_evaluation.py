"""Tests of the validation folds and the error report."""

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.evaluation import (
    comparable_hours,
    latest_complete_day,
    monthly_errors,
    validation_folds,
)
from boiler_forecast.features import forecast_hours, published_at

CONFIG = {
    "forecast": {"issue_days_before": 1, "issue_hour_utc": 12},
    "periods": {
        "development": {"start": "2024-12-04", "end": "2026-12-01"},
        "test": {"start": "2026-12-01", "end": "2027-03-01"},
    },
    "validation": {"first_month": "2025-10", "last_month": "2026-11"},
}


@pytest.mark.parametrize("issue", ["2025-01-14 12:00", "2025-07-14 12:00"])
def test_latest_complete_day_at_noon_utc_is_two_days_ahead_of_the_forecast(issue):
    issue_time = pd.Timestamp(issue, tz="UTC")
    forecast_day = issue_time.tz_localize(None).normalize() + pd.Timedelta(days=1)
    assert latest_complete_day(issue_time) == forecast_day - pd.Timedelta(days=2)


def test_folds_cover_each_validation_month_once_and_in_order():
    folds = validation_folds(CONFIG)
    assert [fold["month"] for fold in folds][0] == "2025-10"
    assert [fold["month"] for fold in folds][-1] == "2026-11"
    days = [day for fold in folds for day in fold["forecast_days"]]
    assert days == list(pd.date_range("2025-10-01", "2026-11-30"))


def test_training_window_expands_and_starts_at_the_development_start():
    folds = validation_folds(CONFIG)
    for fold in folds:
        assert fold["train_days"][0] == pd.Timestamp("2024-12-04")
    lengths = [len(fold["train_days"]) for fold in folds]
    assert lengths == sorted(lengths)


def test_training_data_is_published_before_the_first_forecast_of_the_month():
    for fold in validation_folds(CONFIG):
        train = forecast_hours(fold["train_days"][-1:], 1, 12)
        first = forecast_hours(fold["forecast_days"][:1], 1, 12)
        issue_time = first["issue_time"].iloc[0]
        assert (published_at(train)["consumption_mw"] <= issue_time).all()
        # The day after the last training day is not complete yet.
        next_day = fold["train_days"][-1] + pd.Timedelta(days=1)
        later = forecast_hours([next_day], 1, 12)
        assert (published_at(later)["consumption_mw"] > issue_time).any()


def test_no_fold_forecasts_the_test_period():
    config = {
        **CONFIG,
        "validation": {"first_month": "2026-11", "last_month": "2026-12"},
    }
    days = [day for fold in validation_folds(config) for day in fold["forecast_days"]]
    assert max(days) == pd.Timestamp("2026-11-30")


def predictions(rows: list[tuple]) -> pd.DataFrame:
    """Predictions from (model, UTC hour, forecast, actual, actual minutes)."""
    columns = ["model", "timestamp", "forecast_mw", "actual_mw", "actual_minutes"]
    data = pd.DataFrame(rows, columns=columns)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    return data


def test_comparable_hours_drop_hours_without_actual_few_minutes_or_some_forecast():
    data = predictions(
        [
            ("a", "2025-01-15 00:00", 1.0, 2.0, 60),
            ("b", "2025-01-15 00:00", 1.0, 2.0, 60),
            ("a", "2025-01-15 01:00", 1.0, np.nan, 0),
            ("b", "2025-01-15 01:00", 1.0, np.nan, 0),
            ("a", "2025-01-15 02:00", 1.0, 2.0, 60),
            ("b", "2025-01-15 02:00", np.nan, 2.0, 60),
            ("a", "2025-01-15 03:00", 1.0, 2.0, 44),
            ("b", "2025-01-15 03:00", 1.0, 2.0, 44),
            ("a", "2025-01-15 04:00", 1.0, 2.0, 45),
            ("b", "2025-01-15 04:00", 1.0, 2.0, 45),
            ("a", "2025-01-15 05:00", 1.0, 2.0, 61),
            ("b", "2025-01-15 05:00", 1.0, 2.0, 61),
        ]
    )
    kept = comparable_hours(data, min_actual_minutes=45)
    assert set(kept["timestamp"]) == {
        pd.Timestamp("2025-01-15 00:00", tz="UTC"),
        pd.Timestamp("2025-01-15 04:00", tz="UTC"),
        pd.Timestamp("2025-01-15 05:00", tz="UTC"),
    }
    assert len(kept) == 6


def test_monthly_errors_by_market_day_month():
    # 2025-01-31 23:00 UTC is 01:00 on 1 February in Finnish time, the first
    # hour of market day 1 February.
    data = predictions(
        [
            ("a", "2025-01-31 21:00", 110.0, 100.0, 60),
            ("a", "2025-01-31 22:00", 70.0, 100.0, 60),
            ("a", "2025-01-31 23:00", 250.0, 200.0, 60),
        ]
    )
    errors = monthly_errors(data).loc["a"]
    january, february, total = (
        errors.loc["2025-01"],
        errors.loc["2025-02"],
        errors.loc["all"],
    )
    assert january["hours"] == 2
    assert january["mae_mw"] == 20.0
    assert january["bias_mw"] == -10.0
    assert january["relative_mae"] == 0.2
    assert january["max_abs_error_mw"] == 30.0
    assert february["mae_mw"] == 50.0
    assert total["hours"] == 3
    assert total["mae_mw"] == 30.0
