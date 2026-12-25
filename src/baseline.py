"""Shared baseline utilities for grouped car-price evaluation."""
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from src.evaluate import evaluate
from src.features import add_features
from src.preprocessing import GROUP_COL, TARGET, RAW_FEATURE_COLS, build_model_pipeline
from src.splitting import split_by_car

DATA_PATH = Path(__file__).resolve().parents[1] / "data/v2/processed/cars_merged.csv"


def baseline_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Small descriptive feature view retained for baseline inspection."""
    engineered = add_features(frame)
    return engineered[["car_age", "km", "brand"]].copy()


def build_linear_baseline():
    """Linear model on raw rows through the shared preprocessing pipeline."""
    return build_model_pipeline(LinearRegression(), use_standard_scaler=True, include_km_per_year=False)


def run_baselines(frame: pd.DataFrame) -> pd.DataFrame:
    train, _ = split_by_car(frame)
    X = train[[column for column in RAW_FEATURE_COLS if column in train]].copy()
    y, groups = train[TARGET], train[GROUP_COL]
    models = {
        "dummy_median": DummyRegressor(strategy="median"),
        "linear_regression": build_linear_baseline(),
    }
    return pd.concat(
        [evaluate(model, X, y, groups, name=name) for name, model in models.items()],
        ignore_index=True,
    )


if __name__ == "__main__":
    print(run_baselines(pd.read_csv(DATA_PATH, dtype={GROUP_COL: "string"})).to_string(index=False))
