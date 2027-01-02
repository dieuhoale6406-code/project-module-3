"""Train the deployable raw-input Random Forest pipeline on data v2."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_quality import remove_definitely_invalid_rows
from src.preprocessing import GROUP_COL, TARGET, build_model_pipeline
from src.splitting import split_by_car

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "v2" / "processed" / "cars_merged.csv"
MODEL_PATH = ROOT / "backend" / "model" / "best_model.joblib"
METRICS_PATH = ROOT / "results" / "test_metrics.json"
INVALID_PATH = ROOT / "data" / "v2" / "processed" / "invalid_values_removed.csv"
RANDOM_STATE = 42


def main() -> dict[str, float]:
    """Fit the same raw-row pipeline used by the backend and evaluate one holdout."""
    frame = pd.read_csv(DATA_PATH, dtype={"listing_id": "string", GROUP_COL: "string"})
    clean, invalid_report = remove_definitely_invalid_rows(frame)
    invalid_report.to_csv(INVALID_PATH, index=False, encoding="utf-8-sig")
    train, test = split_by_car(clean)
    X_train = train.drop(columns=[TARGET, GROUP_COL])
    y_train = train[TARGET]
    X_test = test.drop(columns=[TARGET, GROUP_COL])
    y_test = test[TARGET]

    model = build_model_pipeline(
        RandomForestRegressor(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1),
        use_standard_scaler=False,
    )
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    metrics = {
        "mae_vnd": float(mean_absolute_error(y_test, prediction)),
        "rmse_vnd": float(mean_squared_error(y_test, prediction) ** 0.5),
        "r2": float(r2_score(y_test, prediction)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "invalid_rows_removed": int(invalid_report["row_index"].nunique()) if not invalid_report.empty else 0,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
