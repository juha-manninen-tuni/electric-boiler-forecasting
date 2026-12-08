"""Tests of the training hours, on synthetic data."""

import numpy as np
import pandas as pd

from boiler_forecast.models import training_hours


def test_training_hours_need_a_training_day_and_enough_minutes():
    days = pd.to_datetime(["2025-01-01"] * 3 + ["2025-01-02"])
    hours = pd.DataFrame(
        {
            "market_day": days,
            "actual_mw": [1.0, np.nan, 1.0, 1.0],
            "actual_minutes": [60, 0, 30, 60],
        }
    )
    keep = training_hours(hours, [pd.Timestamp("2025-01-01")], 45)
    assert list(keep) == [True, False, False, False]
