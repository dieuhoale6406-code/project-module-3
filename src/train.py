"""Train the deployable raw-input Random Forest pipeline on data v2 (5-fold CV on train only)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor

from src.data_quality import remove_definitely_invalid_rows
from src.evaluate import METRICS, grouped_folds, score_predictions, training_id
from src.preprocessing import GROUP_COL, TARGET, build_model_pipeline
from src.splitting import split_by_car

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "v2" / "processed" / "cars_merged.csv"
MODEL_PATH = ROOT / "backend" / "model" / "best_model.joblib"
INVALID_PATH = ROOT / "data" / "v2" / "processed" / "invalid_values_removed.csv"
RANDOM_STATE = 42


def main() -> dict[str, float]:
    """Fit the raw-row pipeline on train and evaluate using 5-fold CV on train only.

    Holdout test scoring is intentionally omitted until the final model is selected.
    """
    frame = pd.read_csv(DATA_PATH, dtype={"listing_id": "string", GROUP_COL: "string"})
    clean, invalid_report = remove_definitely_invalid_rows(frame)
    invalid_report.to_csv(INVALID_PATH, index=False, encoding="utf-8-sig")
    train, _ = split_by_car(clean)
    X_train = train.drop(columns=[TARGET, GROUP_COL])
    y_train = train[TARGET]

    base_model = build_model_pipeline(
        RandomForestRegressor(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1),
        use_standard_scaler=False,
    )
    fold_scores = []
    for tr_idx, va_idx, _ in grouped_folds(y_train, train[GROUP_COL], training_id(train)):
        fold_model = clone(base_model).fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        pred = fold_model.predict(X_train.iloc[va_idx])
        fold_scores.append(score_predictions(y_train.iloc[va_idx], pred))

    scores_df = pd.DataFrame(fold_scores)
    metrics: dict[str, float] = {
        "train_rows": int(len(train)),
        "invalid_rows_removed": int(invalid_report["row_index"].nunique()) if not invalid_report.empty else 0,
    }
    for metric in METRICS:
        metrics[f"cv_{metric}_mean"] = float(scores_df[metric].mean())
        metrics[f"cv_{metric}_std"] = float(scores_df[metric].std())

    model = clone(base_model).fit(X_train, y_train)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return metrics


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
