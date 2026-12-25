"""Experiments for car age, annual mileage and price transform."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression

from src.baseline import DATA_PATH, baseline_features, build_linear_baseline
from src.evaluate import evaluate
from src.preprocessing import GROUP_COL, TARGET, RAW_FEATURE_COLS, build_model_pipeline
from src.splitting import split_by_car

OUTPUT = Path(__file__).resolve().parents[1] / "results" / "linear_experiment.csv"


def build_linear_pipeline(*, log_price: bool = False, annual_km: bool = False):
    model = LinearRegression()
    if log_price:
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return build_model_pipeline(
        model,
        use_standard_scaler=True,
        include_km_per_year=annual_km,
    )


def run_experiment(frame: pd.DataFrame) -> pd.DataFrame:
    train, _ = split_by_car(frame)
    y, groups = train[TARGET], train[GROUP_COL]
    raw_columns = [col for col in RAW_FEATURE_COLS if col in train]
    X = train[raw_columns].copy()
    results = [evaluate(
        build_linear_baseline(), X, y, groups,
        name="linear_regression", save=False, count_negative=True,
    )]
    for name, model in {
        "linear_specs": build_linear_pipeline(),
        "linear_specs_log": build_linear_pipeline(log_price=True),
        "linear_specs_log_annual": build_linear_pipeline(log_price=True, annual_km=True),
    }.items():
        results.append(evaluate(model, X, y, groups, name=name, save=False, count_negative=True))
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    scores = run_experiment(pd.read_csv(DATA_PATH, dtype={GROUP_COL: "string"}))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT, index=False)
    print(scores.to_string(index=False))
