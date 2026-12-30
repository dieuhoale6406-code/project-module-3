"""Kiểm thử mô hình Ridge đã huấn luyện trên 2 file test và lưu kết quả vào results/test_model."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge

from src.evaluate import METRICS, score_predictions

ROOT = Path(__file__).resolve().parents[1]
TEST_DATA_DIR = ROOT / "data" / "v2" / "processed" / "data_for_model"
MODEL_PATH = ROOT / "models" / "ridge_model.joblib"
META_PATH = ROOT / "models" / "ridge_metadata.json"
CV_PATH = ROOT / "results" / "cv" / "ridge.csv"
TEST_RESULT_DIR = ROOT / "results" / "test_model"


def _load_or_fit_ridge(best_alpha: float):
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    X_train = pd.read_csv(TEST_DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(TEST_DATA_DIR / "Y_train.csv").squeeze("columns")
    model = TransformedTargetRegressor(
        regressor=Ridge(alpha=best_alpha),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return model.fit(X_train, y_train)


def test_ridge_cv_results_saved_and_valid():
    assert CV_PATH.exists(), f"Thiếu file đánh giá 5-fold CV: {CV_PATH}"
    cv = pd.read_csv(CV_PATH)
    expected_cols = [
        "name",
        "mape_mean", "mape_std",
        "mae_mean", "mae_std",
        "rmse_mean", "rmse_std",
        "r2_mean", "r2_std",
    ]
    assert cv.columns.tolist() == expected_cols
    assert len(cv) == 1 and cv.loc[0, "name"] == "ridge"
    numeric_vals = cv.drop(columns=["name"]).to_numpy(dtype=float)
    assert np.isfinite(numeric_vals).all()
    assert cv.loc[0, "r2_mean"] > 0.5


def test_ridge_on_holdout_and_save_results():
    X_test = pd.read_csv(TEST_DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(TEST_DATA_DIR / "Y_test.csv").squeeze("columns")
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    best_alpha = float(meta.get("best_alpha", 1.0))
    model = _load_or_fit_ridge(best_alpha)

    y_pred = np.asarray(model.predict(X_test), dtype=float)
    assert len(y_pred) == len(y_test)
    assert np.isfinite(y_pred).all()
    assert (y_pred > 0).all()

    scores = score_predictions(y_test, y_pred)
    for metric in METRICS:
        assert np.isfinite(scores[metric])
    assert scores["r2"] > 0.5
    assert scores["mae"] > 0 and scores["rmse"] > 0 and scores["mape"] > 0

    TEST_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": "ridge",
        "best_alpha": meta.get("best_alpha"),
        "test_rows": int(len(y_test)),
        "mape": float(scores["mape"]),
        "mae": float(scores["mae"]),
        "rmse": float(scores["rmse"]),
        "r2": float(scores["r2"]),
    }
    metrics_json = TEST_RESULT_DIR / "ridge_test_metrics.json"
    metrics_csv = TEST_RESULT_DIR / "ridge_test_metrics.csv"
    preds_csv = TEST_RESULT_DIR / "ridge_test_predictions.csv"

    metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(metrics_csv, index=False)
    pd.DataFrame({
        "y_true": y_test.to_numpy(dtype=float),
        "y_pred": y_pred,
        "abs_error_vnd": np.abs(y_test.to_numpy(dtype=float) - y_pred),
        "pct_error": 100.0 * np.abs(y_test.to_numpy(dtype=float) - y_pred) / y_test.to_numpy(dtype=float),
    }).to_csv(preds_csv, index=False)

    assert metrics_json.exists() and metrics_csv.exists() and preds_csv.exists()
