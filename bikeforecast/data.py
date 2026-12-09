"""Data validation and features shared by training and the demo."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "day.csv"
TARGET = "rentals"
FEATURES = ["lag_1", "lag_7", "holiday", "weekday_sin", "weekday_cos", "year_sin", "year_cos"]


def scenario_features(day: date, yesterday: int, week_ago: int, holiday: bool) -> pd.DataFrame:
    """Build one feature row from information available before the forecast day."""
    if min(yesterday, week_ago) < 0:
        raise ValueError("Rental counts cannot be negative.")
    return _features(pd.DatetimeIndex([day]), [yesterday], [week_ago], [int(holiday)])


def _features(dates, yesterday, week_ago, holiday) -> pd.DataFrame:
    week_angle = 2 * np.pi * dates.dayofweek.to_numpy() / 7
    year_angle = 2 * np.pi * (dates.dayofyear.to_numpy() - 1) / 365.25
    return pd.DataFrame(
        {
            "lag_1": np.asarray(yesterday),
            "lag_7": np.asarray(week_ago),
            "holiday": np.asarray(holiday),
            "weekday_sin": np.sin(week_angle),
            "weekday_cos": np.cos(week_angle),
            "year_sin": np.sin(year_angle),
            "year_cos": np.cos(year_angle),
        },
        index=dates,
        columns=FEATURES,
    )


def load_examples(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read only date, holiday, and total; derive past-only features after sorting."""
    raw = pd.read_csv(path, usecols=["dteday", "holiday", "cnt"], parse_dates=["dteday"])
    raw = raw.rename(columns={"cnt": TARGET}).set_index("dteday").sort_index()
    if raw.empty or raw.index.hasnans or raw.index.has_duplicates or raw.isna().any().any():
        raise ValueError("Expected unique dates, no missing values, and at least one row.")
    if not raw.index.equals(pd.date_range(raw.index.min(), raw.index.max(), freq="D")):
        raise ValueError("Missing calendar days would make rental lags misleading.")
    if raw.shape[0] < 8 or (raw[TARGET] < 0).any() or not raw["holiday"].isin([0, 1]).all():
        raise ValueError("Expected nonnegative counts, binary holidays, and at least eight days.")
    examples = _features(raw.index, raw[TARGET].shift(1), raw[TARGET].shift(7), raw["holiday"])
    return examples.assign(**{TARGET: raw[TARGET]}).iloc[7:].copy()
