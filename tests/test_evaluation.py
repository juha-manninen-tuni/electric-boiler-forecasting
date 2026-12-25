"""Tests of the validation folds and the error report."""

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.evaluation import (
    comparable_quarters,
    daily_errors,
    errors_by_range,
    giacomini_white,
    holm,
    input_selection,
    latest_complete_day,
    monthly_errors,
    validation_folds,
)
from boiler_forecast.features import forecast_quarters, published_at

CONFIG = {
    "forecast": {"issue_days_before": 1, "issue_hour_utc": 12},
    "periods": {
        "development": {"start": "2024-12-04", "end": "2026-12-01"},
        "test": {"start": "2026-12-01", "end": "2027-03-01"},
    },
    "validation": {
        "first_month": "2025-10",
        "last_month": "2026-11",
        "training_window_days": 365,
    },
    "features": {"load_delay_minutes": 15, "temperature_delay_hours": 3},
}
LOAD_DELAY = pd.Timedelta(minutes=15)


@pytest.mark.parametrize("issue", ["2025-01-14 12:00", "2025-07-14 12:00"])
def test_latest_complete_day_at_noon_utc_is_two_days_ahead_of_the_forecast(issue):
    issue_time = pd.Timestamp(issue, tz="UTC")
    forecast_day = issue_time.tz_localize(None).normalize() + pd.Timedelta(days=1)
    assert latest_complete_day(issue_time, LOAD_DELAY) == forecast_day - pd.Timedelta(
        days=2
    )


def test_latest_complete_day_waits_for_the_load_delay():
    # Market day 13 January 2025 ends at 23:00 UTC; with a delay of 13 hours
    # its last quarter is published exactly at the issue time, one minute more
    # and it is not.
    issue_time = pd.Timestamp("2025-01-14 12:00", tz="UTC")
    delay = pd.Timedelta(hours=13)
    assert latest_complete_day(issue_time, delay) == pd.Timestamp("2025-01-13")
    later = delay + pd.Timedelta(minutes=1)
    assert latest_complete_day(issue_time, later) == pd.Timestamp("2025-01-12")


def test_folds_cover_each_validation_month_once_and_in_order():
    folds = validation_folds(CONFIG)
    assert [fold["month"] for fold in folds][0] == "2025-10"
    assert [fold["month"] for fold in folds][-1] == "2026-11"
    days = [day for fold in folds for day in fold["forecast_days"]]
    assert days == list(pd.date_range("2025-10-01", "2026-11-30"))


def test_early_fold_trains_from_the_development_start():
    folds = {fold["month"]: fold for fold in validation_folds(CONFIG)}
    # Market days 2024-12-04 to 2025-09-29: shorter than the cap.
    train_days = folds["2025-10"]["train_days"]
    assert train_days[0] == pd.Timestamp("2024-12-04")
    assert len(train_days) < 365


def test_late_fold_trains_on_exactly_the_latest_365_complete_days():
    folds = {fold["month"]: fold for fold in validation_folds(CONFIG)}
    train_days = folds["2026-11"]["train_days"]
    # The first forecast of November is issued on 31 October 12:00 UTC, when
    # market day 30 October is the latest complete day.
    assert train_days[-1] == pd.Timestamp("2026-10-30")
    assert train_days == list(pd.date_range("2025-10-31", "2026-10-30"))


def test_training_window_never_exceeds_the_cap():
    for fold in validation_folds(CONFIG):
        assert len(fold["train_days"]) <= 365
        assert fold["train_days"][0] >= pd.Timestamp("2024-12-04")


def test_training_data_is_published_before_the_first_forecast_of_the_month():
    for fold in validation_folds(CONFIG):
        train = forecast_quarters(fold["train_days"][-1:], 1, 12)
        first = forecast_quarters(fold["forecast_days"][:1], 1, 12)
        issue_time = first["issue_time"].iloc[0]
        assert (published_at(train, CONFIG["features"])["load_mw"] <= issue_time).all()
        # The day after the last training day is not complete yet.
        next_day = fold["train_days"][-1] + pd.Timedelta(days=1)
        later = forecast_quarters([next_day], 1, 12)
        assert (published_at(later, CONFIG["features"])["load_mw"] > issue_time).any()


def test_no_fold_forecasts_the_test_period():
    config = {
        **CONFIG,
        "validation": {
            "first_month": "2026-11",
            "last_month": "2026-12",
            "training_window_days": 365,
        },
    }
    days = [day for fold in validation_folds(config) for day in fold["forecast_days"]]
    assert max(days) == pd.Timestamp("2026-11-30")


def predictions(rows: list[tuple]) -> pd.DataFrame:
    """Predictions from (model, UTC quarter, forecast, actual, actual
    minutes)."""
    columns = ["model", "timestamp", "forecast_mw", "actual_mw", "actual_minutes"]
    data = pd.DataFrame(rows, columns=columns)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    return data


def test_comparable_quarters_drop_quarters_without_actual_few_minutes_or_forecast():
    data = predictions(
        [
            ("a", "2025-01-15 00:00", 1.0, 2.0, 15),
            ("b", "2025-01-15 00:00", 1.0, 2.0, 15),
            ("a", "2025-01-15 00:15", 1.0, np.nan, 0),
            ("b", "2025-01-15 00:15", 1.0, np.nan, 0),
            ("a", "2025-01-15 00:30", 1.0, 2.0, 15),
            ("b", "2025-01-15 00:30", np.nan, 2.0, 15),
            ("a", "2025-01-15 00:45", 1.0, 2.0, 11),
            ("b", "2025-01-15 00:45", 1.0, 2.0, 11),
            ("a", "2025-01-15 01:00", 1.0, 2.0, 12),
            ("b", "2025-01-15 01:00", 1.0, 2.0, 12),
            ("a", "2025-01-15 01:15", 1.0, 2.0, 16),
            ("b", "2025-01-15 01:15", 1.0, 2.0, 16),
        ]
    )
    kept = comparable_quarters(data, min_actual_minutes=12)
    assert set(kept["timestamp"]) == {
        pd.Timestamp("2025-01-15 00:00", tz="UTC"),
        pd.Timestamp("2025-01-15 01:00", tz="UTC"),
        pd.Timestamp("2025-01-15 01:15", tz="UTC"),
    }
    assert len(kept) == 6


def test_monthly_errors_by_market_day_month():
    # 2025-01-31 23:00 UTC is 01:00 on 1 February in Finnish time, the first
    # quarter of market day 1 February.
    data = predictions(
        [
            ("a", "2025-01-31 22:30", 110.0, 100.0, 15),
            ("a", "2025-01-31 22:45", 70.0, 100.0, 15),
            ("a", "2025-01-31 23:00", 250.0, 200.0, 15),
        ]
    )
    errors = monthly_errors(data, rmae_reference="a").loc["a"]
    january, february, total = (
        errors.loc["2025-01"],
        errors.loc["2025-02"],
        errors.loc["all"],
    )
    assert january["quarters"] == 2
    assert january["mae_mw"] == 20.0
    assert january["bias_mw"] == -10.0
    assert january["mae_over_mean_load"] == 0.2
    assert january["max_abs_error_mw"] == 30.0
    assert february["mae_mw"] == 50.0
    assert total["quarters"] == 3
    assert total["mae_mw"] == 30.0


def test_input_selection_drops_a_group_only_if_its_family_is_better_without_it():
    rows = [
        (model, "2025-01-15 12:00", forecast, 100.0, 15)
        for model, forecast in [
            ("lasso_all_inputs", 110.0),
            ("lasso_without_temperature", 115.0),
            ("lasso_without_past_load", 104.0),
            ("mlp_all_inputs", 120.0),
            ("mlp_without_temperature", 120.0),
            ("price_rank_benchmark", 100.0),
        ]
    ]
    errors = monthly_errors(predictions(rows), rmae_reference="mlp_all_inputs")
    result = input_selection(errors).set_index(["family", "group"])
    assert len(result) == 3
    assert not result.loc[("lasso", "temperature"), "drop_group"]
    assert result.loc[("lasso", "temperature"), "difference_mw"] == 5.0
    assert result.loc[("lasso", "past_load"), "drop_group"]
    # The same MAE without the group is not lower, so the group stays.
    assert not result.loc[("mlp", "temperature"), "drop_group"]


def test_monthly_errors_count_the_negative_forecasts():
    data = predictions(
        [
            ("a", "2025-01-15 12:00", -5.0, 10.0, 15),
            ("a", "2025-01-15 12:15", 0.0, 10.0, 15),
            ("a", "2025-01-15 12:30", -1.0, 10.0, 15),
        ]
    )
    errors = monthly_errors(data, rmae_reference="a").loc["a"]
    assert errors.loc["2025-01", "negative_forecast_quarters"] == 2
    assert errors.loc["all", "negative_forecast_quarters"] == 2


def test_daily_errors_separate_the_daily_energy_from_the_shape_of_the_day():
    quarters = forecast_quarters([pd.Timestamp("2025-01-15")], 1, 12)["timestamp"]
    # 100 MW in the first half of the day, 0 MW in the second.
    actual = np.repeat([100.0, 0.0], 48)
    # Model a has the right shape but twice the energy. Model b has the right
    # energy but spreads it evenly over the day. Model c is 100 MW too high in
    # every quarter, so its shape is too flat: scaled to the measured energy,
    # 200 and 100 MW become 66.7 and 33.3 MW.
    forecasts = {"a": 2 * actual, "b": np.full(96, 50.0), "c": actual + 100}
    rows = [
        (model, t, f, load, 15)
        for model, forecast in forecasts.items()
        for t, f, load in zip(quarters, forecast, actual, strict=True)
    ]
    daily = daily_errors(predictions(rows)).droplevel("market_day")
    assert (daily["quarters"] == 96).all()
    assert daily["level_error_mw"].to_dict() == {"a": 50.0, "b": 0.0, "c": 100.0}
    # 50 MW too high for 24 hours is 1200 MWh: 96 quarters of 0.25 h at 50 MW.
    assert daily["energy_error_mwh"].to_dict() == {"a": 1200.0, "b": 0.0, "c": 2400.0}
    assert daily["mae_mw"].to_dict() == {"a": 50.0, "b": 50.0, "c": 100.0}
    assert daily["shape_mae_mw"].to_dict() == pytest.approx(
        {"a": 0.0, "b": 50.0, "c": 100 / 3}
    )


def test_shape_error_counts_negative_forecasts_as_zero(capsys):
    # Model a: -99 and 100 MW sum to 1 MW, so scaling them to the measured
    # 100 MW would give errors of thousands of MW; as 0 and 100 MW they have the
    # right shape. Model b is never above 0 MW, so it has no shape error.
    data = predictions(
        [
            ("a", "2025-01-15 10:00", -99.0, 0.0, 15),
            ("a", "2025-01-15 10:15", 100.0, 100.0, 15),
            ("b", "2025-01-15 10:00", -5.0, 0.0, 15),
            ("b", "2025-01-15 10:15", 0.0, 100.0, 15),
        ]
    )
    daily = daily_errors(data).droplevel("market_day")
    assert daily.loc["a", "shape_mae_mw"] == 0.0
    # The other errors keep the negative forecast.
    assert daily.loc["a", "mae_mw"] == 49.5
    assert np.isnan(daily.loc["b", "shape_mae_mw"])
    assert "1 have no shape error" in capsys.readouterr().out


def test_daily_errors_follow_market_days_and_report_incomplete_days(capsys):
    # Market day 30 March 2025 has 92 quarters (summer time starts) and is
    # complete. Market day 31 March has 96; its last quarter is left out here,
    # so it is the one incomplete day.
    days = [pd.Timestamp("2025-03-30"), pd.Timestamp("2025-03-31")]
    quarters = forecast_quarters(days, 1, 12)["timestamp"]
    rows = [("a", t, 1.0, 0.0, 15) for t in quarters.iloc[:-1]]
    daily = daily_errors(predictions(rows)).loc["a"]
    assert daily.loc[pd.Timestamp("2025-03-30"), "quarters"] == 92
    assert daily.loc[pd.Timestamp("2025-03-31"), "quarters"] == 95
    assert "1 of 2 model-days" in capsys.readouterr().out


def test_rmae_is_one_for_the_reference_and_scales_with_the_mae():
    data = predictions(
        [
            ("ref", "2025-01-15 10:00", 110.0, 100.0, 15),
            ("ref", "2025-01-15 10:15", 90.0, 100.0, 15),
            ("ref", "2025-02-15 10:00", 130.0, 100.0, 15),
            ("double", "2025-01-15 10:00", 120.0, 100.0, 15),
            ("double", "2025-01-15 10:15", 80.0, 100.0, 15),
            ("double", "2025-02-15 10:00", 160.0, 100.0, 15),
        ]
    )
    errors = monthly_errors(data, rmae_reference="ref")
    assert errors.loc["ref", "rmae"].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert errors.loc["double", "rmae"].tolist() == pytest.approx([2.0, 2.0, 2.0])
    # Daily energy errors of "double": 0 MWh on 15 January, 60 MW for one
    # quarter, 15 MWh, on 15 February; the January day has a shape error of
    # 20 MW and no level error.
    assert errors.loc[("double", "2025-01"), "mean_abs_energy_error_mwh"] == 0.0
    assert errors.loc[("double", "2025-01"), "mean_shape_mae_mw"] == 20.0
    assert errors.loc[("double", "all"), "mean_abs_energy_error_mwh"] == 7.5


def daily_losses(days: int = 120) -> np.ndarray:
    """Daily mean absolute errors (MW) of a synthetic model."""
    return np.random.default_rng(0).uniform(50, 150, days)


def test_giacomini_white_b_better_by_a_constant_on_every_day_is_significant():
    loss_b = daily_losses()
    assert giacomini_white(loss_b + 5, loss_b) < 0.01


def test_giacomini_white_a_better_gives_p_one():
    loss_a = daily_losses()
    assert giacomini_white(loss_a, loss_a + 5) == 1.0


def test_giacomini_white_swapping_the_models_swaps_the_conclusion():
    # B is better on average but not on every day.
    loss_b = daily_losses()
    loss_a = loss_b + np.random.default_rng(1).normal(3, 5, len(loss_b))
    assert giacomini_white(loss_a, loss_b) < 0.01
    assert giacomini_white(loss_b, loss_a) == 1.0


def test_giacomini_white_uses_d2_and_the_covariance_of_consecutive_days():
    # Worked by hand from Eq. 6 of Giacomini and White (2006), two steps ahead.
    # d = 1, 1, 2, 1, 2, -1, so z_t = (d_t, d_{t-2} d_t) is (2, 2), (1, 1),
    # (2, 4), (-1, -1), with mean (1, 1.5). The variance with the covariance of
    # consecutive days is [[3.5, 4.5], [4.5, 6.5]], and the statistic is 1.4.
    loss_b = np.full(6, 100.0)
    loss_a = loss_b + [1, 1, 2, 1, 2, -1]
    assert giacomini_white(loss_a, loss_b) == pytest.approx(np.exp(-1.4 / 2))


def test_giacomini_white_halves_the_covariance_if_the_variance_is_not_positive():
    # d = 1, 2, 1, -1, 2, 1: the variance at full weight is
    # [[1.25, -0.75], [-0.75, -1.5]], with a negative diagonal value. With the
    # weight 0.5 the statistic is 24/13.
    loss_b = np.full(6, 100.0)
    loss_a = loss_b + [1, 2, 1, -1, 2, 1]
    assert giacomini_white(loss_a, loss_b) == pytest.approx(np.exp(-24 / 13 / 2))


def test_holm_multiplies_by_the_tests_left_and_keeps_the_order():
    # Sorted: 0.01 x 3, 0.03 x 2, 0.04 x 1, the last raised to the one before.
    np.testing.assert_allclose(holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    np.testing.assert_allclose(holm([0.6, 0.7]), [1.0, 1.0])


def test_errors_by_range_puts_a_value_on_a_limit_in_the_range_above():
    data = predictions(
        [
            ("a", "2025-01-15 12:00", 10.0, 0.0, 15),
            ("a", "2025-01-15 12:15", 20.0, 30.0, 15),
            ("a", "2025-01-15 12:30", 50.0, 30.0, 15),
        ]
    )
    data["market_day"] = pd.Timestamp("2025-01-15")
    result = errors_by_range(data, pd.Series([-1.0, 0.0, 9.9]), [0, 10]).loc["a"]
    assert list(result.index) == ["below 0", "0 to 10"]
    assert result.loc["below 0", "mae_mw"] == 10.0
    assert result.loc["0 to 10", "quarters"] == 2
    assert result.loc["0 to 10", "mae_mw"] == 15.0
    assert result.loc["0 to 10", "bias_mw"] == 5.0


def test_errors_by_range_stops_if_a_value_is_missing():
    data = predictions([("a", "2025-01-15 12:00", 10.0, 0.0, 15)])
    with pytest.raises(ValueError, match="1 rows"):
        errors_by_range(data, pd.Series([np.nan]), [0, 10])
