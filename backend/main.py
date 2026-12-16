"""FastAPI backend: GET /health, POST /predict.

Mỗi tiến trình API nạp pipeline một lần khi khởi động:
- Ưu tiên nạp backend/model/best_model.joblib (mô hình thật từ src/train.py).
- Nếu chưa có best_model.joblib, tự động dùng mô hình giả backend/model/dummy_model.joblib
  (DummyRegressor) để Frontend/API chạy và kiểm thử được ngay.
Sau khi thay best_model.joblib, khởi động lại tiến trình để dùng phiên bản mới.

Chạy (từ thư mục gốc dự án):  uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from backend.schemas import (
    CarInput,
    FeatureContribution,
    HealthResponse,
    PredictionOutput,
    PriceInterval,
)
from src.explain import explain_one

MODEL_DIR = Path(__file__).parent / "model"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
DUMMY_MODEL_PATH = MODEL_DIR / "dummy_model.joblib"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "results" / "test_metrics.json"
CV_RESULTS_PATH = PROJECT_ROOT / "results" / "cv_results.csv"

DEFAULT_MAPE = 0.15


def load_model(path: Path) -> Any:
    """Nạp model đã serialize; trả None nếu chưa có file."""
    return joblib.load(path) if Path(path).exists() else None


def load_active_model(
    primary_path: Path = MODEL_PATH,
    fallback_path: Path = DUMMY_MODEL_PATH,
) -> tuple[Any, str | None]:
    """Ưu tiên nạp best_model.joblib; nếu chưa có thì dùng dummy_model.joblib."""
    model = load_model(primary_path)
    if model is not None:
        return model, "best_model"
    dummy = load_model(fallback_path)
    if dummy is not None:
        return dummy, "dummy_model"
    return None, None


def _normalize_mape(value: float) -> float | None:
    """Chuẩn hoá MAPE về dạng tỉ lệ thập phân (VD: 12.5% -> 0.125)."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num <= 0:
        return None
    return num / 100.0 if num > 1.0 else num


def load_mape(
    metrics_path: Path = METRICS_PATH,
    cv_path: Path = CV_RESULTS_PATH,
    default_mape: float = DEFAULT_MAPE,
) -> tuple[float, str]:
    """Đọc MAPE từ results/test_metrics.json hoặc results/cv_results.csv.

    Nếu chưa có file kết quả huấn luyện, trả về default_mape để vẫn tính được khoảng giá.
    """
    if Path(metrics_path).exists():
        try:
            data = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
            for key in ("mape", "MAPE", "cv_mape", "test_mape"):
                if key in data:
                    parsed = _normalize_mape(data[key])
                    if parsed is not None:
                        return parsed, "mape"
        except (OSError, ValueError, TypeError):
            pass

    if Path(cv_path).exists():
        try:
            df = pd.read_csv(cv_path)
            for col in ("mape", "MAPE", "cv_mape", "val_mape"):
                if col in df.columns:
                    values = pd.to_numeric(df[col], errors="coerce").dropna()
                    positive = values[values > 0]
                    if not positive.empty:
                        parsed = _normalize_mape(float(positive.min()))
                        if parsed is not None:
                            return parsed, "mape"
        except (OSError, ValueError, TypeError):
            pass

    return default_mape, "default_mape"


def compute_confidence(
    model: Any,
    X: pd.DataFrame,
    prediction: float,
    mape: float | None = None,
    method: str = "mape",
) -> PriceInterval:
    """Tính khoảng giá tham khảo từ quantile model (nếu có) hoặc ± MAPE."""
    if hasattr(model, "predict_quantiles") and callable(model.predict_quantiles):
        low_val, high_val = model.predict_quantiles(X)
        low = max(0.0, float(low_val))
        high = max(low, float(high_val))
        return PriceInterval(low=round(low, 2), high=round(high, 2), margin_pct=None, method="quantile")

    if hasattr(model, "lower_model") and hasattr(model, "upper_model"):
        low = max(0.0, float(model.lower_model.predict(X)[0]))
        high = max(low, float(model.upper_model.predict(X)[0]))
        return PriceInterval(low=round(low, 2), high=round(high, 2), margin_pct=None, method="quantile")

    ratio = DEFAULT_MAPE if mape is None else mape
    low = max(0.0, prediction * (1.0 - ratio))
    high = max(low, prediction * (1.0 + ratio))
    return PriceInterval(
        low=round(low, 2),
        high=round(high, 2),
        margin_pct=round(ratio, 4),
        method=method,
    )


def compute_top_features(model: Any, X: pd.DataFrame, top_k: int = 5) -> list[FeatureContribution]:
    """Gọi SHAP local explanation từ src.explain; trả danh sách rỗng nếu chưa hỗ trợ."""
    try:
        raw = explain_one(model, X, top_k=top_k)
    except (NotImplementedError, Exception):
        return []
    return [FeatureContribution(**entry) for entry in raw]


MODEL, MODEL_SOURCE = load_active_model()
MODEL_MAPE, MAPE_METHOD = load_mape()

app = FastAPI(title="Used Car Price API", version="0.2.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=MODEL is not None)


@app.post("/predict", response_model=PredictionOutput)
def predict(item: CarInput) -> PredictionOutput:
    if MODEL is None:
        raise HTTPException(
            status_code=503, detail="Model chưa được nạp (thiếu best_model.joblib)"
        )
    fields = item.model_dump()
    X = pd.DataFrame(
        [{name: float("nan") if value is None else value for name, value in fields.items()}]
    )
    y = max(0.0, float(MODEL.predict(X)[0]))
    confidence = compute_confidence(MODEL, X, y, mape=MODEL_MAPE, method=MAPE_METHOD)
    top_features = compute_top_features(MODEL, X, top_k=5)
    return PredictionOutput(prediction=y, confidence=confidence, top_features=top_features)
