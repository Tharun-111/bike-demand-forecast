"""Fit on earlier dates; score three fixed methods on later dates."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bikeforecast.data import FEATURES, TARGET

TEST_START = pd.Timestamp("2012-07-01")
RIDGE = "Ridge regression"
YESTERDAY = "Yesterday's total"
WEEK_AGO = "Same weekday last week"


@dataclass
class Evaluation:
    model: object
    train: pd.DataFrame
    test: pd.DataFrame
    predictions: pd.DataFrame
    metrics: pd.DataFrame


def evaluate(examples: pd.DataFrame, test_start: pd.Timestamp = TEST_START) -> Evaluation:
    """Score rolling one-day forecasts, revealing actual counts only after each day."""
    if not examples.index.is_monotonic_increasing or examples.index.has_duplicates:
        raise ValueError("Examples must have unique dates in chronological order.")
    train = examples.loc[examples.index < test_start]
    test = examples.loc[examples.index >= test_start]
    if train.empty or test.empty:
        raise ValueError("The split needs both earlier training rows and later test rows.")

    # Fixed regularization; do not tune against held-out results.
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(train[FEATURES], train[TARGET])
    forecasts = pd.DataFrame(
        {
            "Actual": test[TARGET],
            YESTERDAY: test["lag_1"],
            WEEK_AGO: test["lag_7"],
            RIDGE: predict(model, test[FEATURES]),
        },
        index=test.index,
    )
    scores = pd.DataFrame(
        {
            method: {
                "MAE": mean_absolute_error(forecasts["Actual"], forecasts[method]),
                "RMSE": np.sqrt(mean_squared_error(forecasts["Actual"], forecasts[method])),
            }
            for method in [YESTERDAY, WEEK_AGO, RIDGE]
        }
    ).T
    return Evaluation(model, train, test, forecasts, scores)


def predict(model, features: pd.DataFrame) -> np.ndarray:
    """Return nonnegative estimates (unrounded for scoring)."""
    return np.maximum(0, model.predict(features[FEATURES]))
