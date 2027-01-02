"""FastAPI backend: GET /health, POST /predict.

Mỗi tiến trình API nạp pipeline một lần khi khởi động:
- Ưu tiên nạp backend/model/best_model.joblib (mô hình chính thức từ src/train.py).
- Nếu chưa có best_model.joblib, tự động dùng backend/model/dummy_model.joblib
  (DummyRegressor) và gắn cờ is_dummy=True để giao diện hiển thị cảnh báo rõ ràng.
- Kiểm tra giá dự đoán đầu ra thuộc miền hợp lệ [50 triệu, 20 tỷ VND].
- Đọc sai số đánh giá từ results/test_metrics.json hoặc results/cv/*.csv (cột mape_mean);
  khoảng giá mặc định ±15% chỉ dùng khi chạy demo với dummy model mà chưa có kết quả đánh giá.

Chạy (từ thư mục gốc dự án):  uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from sklearn.dummy import DummyRegressor

from backend.schemas import (
    CarInput,
    FeatureContribution,
    HealthResponse,
    ModelSource,
    PredictionOutput,
    PriceInterval,
)
from data.merge_sources import PRICE_MAX, PRICE_MIN
from src.explain import explain_one

MODEL_DIR = Path(__file__).parent / "model"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
DUMMY_MODEL_PATH = MODEL_DIR / "dummy_model.joblib"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "results" / "test_metrics.json"
CV_DIR = PROJECT_ROOT / "results" / "cv"

DEMO_DEFAULT_MAPE = 0.15


def load_model(path: Path) -> Any:
    """Nạp model đã serialize; trả None nếu chưa có file."""
    return joblib.load(path) if Path(path).exists() else None


def load_active_model(
    primary_path: Path = MODEL_PATH,
    fallback_path: Path = DUMMY_MODEL_PATH,
) -> tuple[Any, ModelSource | None]:
    """Ưu tiên nạp best_model.joblib; nếu chưa có thì dùng dummy_model.joblib."""
    model = load_model(primary_path)
    if model is not None:
        source: ModelSource = "dummy_model" if isinstance(model, DummyRegressor) else "best_model"
        return model, source
    dummy = load_model(fallback_path)
    if dummy is not None:
        return dummy, "dummy_model"
    return None, None


def resolve_model_info(model: Any) -> tuple[ModelSource | None, bool]:
    """Xác định nguồn mô hình thực tế đang gắn trên tiến trình (kể cả khi test monkeypatch MODEL)."""
    if model is None:
        return None, False
    if isinstance(model, DummyRegressor):
        return "dummy_model", True
    return "best_model", False


def _normalize_mape(value: float) -> float | None:
    """Chuẩn hoá MAPE về dạng tỉ lệ thập phân (VD: 17.12% -> 0.1712)."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0:
        return None
    return num / 100.0 if num > 1.0 else num


def _extract_mape_from_csv(csv_path: Path) -> float | None:
    """Đọc giá trị MAPE nhỏ nhất hợp lệ từ 1 file CSV kết quả CV (ưu tiên cột mape_mean)."""
    try:
        df = pd.read_csv(csv_path)
    except (OSError, ValueError, TypeError):
        return None
    for col in ("mape_mean", "mape", "MAPE", "cv_mape", "val_mape"):
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce").dropna()
            positive = values[values > 0]
            if not positive.empty:
                parsed = _normalize_mape(float(positive.min()))
                if parsed is not None:
                    return parsed
    return None


def load_mape(
    metrics_path: Path = METRICS_PATH,
    cv_source: Path = CV_DIR,
) -> tuple[float | None, str | None]:
    """Đọc MAPE từ results/test_metrics.json hoặc thư mục results/cv/*.csv (cột mape_mean).

    Trả về (None, None) nếu chưa có bất kỳ kết quả đánh giá nào.
    """
    if Path(metrics_path).is_file():
        try:
            data = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
            for key in ("mape", "mape_mean", "MAPE", "test_mape", "cv_mape"):
                if key in data:
                    parsed = _normalize_mape(data[key])
                    if parsed is not None:
                        return parsed, "test_mape"
        except (OSError, ValueError, TypeError):
            pass

    cv_path = Path(cv_source)
    csv_files: list[Path] = []
    if cv_path.is_dir():
        csv_files = [
            p for p in sorted(cv_path.glob("*.csv"))
            if not p.stem.startswith("dummy")
        ]
        if not csv_files:
            csv_files = sorted(cv_path.glob("*.csv"))
    elif cv_path.is_file():
        csv_files = [cv_path]

    candidates = [val for f in csv_files if (val := _extract_mape_from_csv(f)) is not None]
    if candidates:
        return min(candidates), "cv_mape"

    return None, None


def compute_confidence(
    model: Any,
    X: pd.DataFrame,
    prediction: float,
    mape: float | None = None,
    method: str | None = None,
    *,
    is_dummy: bool = False,
) -> PriceInterval | None:
    """Tính khoảng giá tham khảo từ quantile model, ± MAPE đánh giá, hoặc ±15% chỉ khi demo."""
    if hasattr(model, "predict_quantiles") and callable(model.predict_quantiles):
        low_val, high_val = model.predict_quantiles(X)
        low = max(0.0, float(low_val))
        high = max(low, float(high_val))
        return PriceInterval(
            low=round(low, 2), high=round(high, 2), margin_pct=None, method="quantile"
        )

    if hasattr(model, "lower_model") and hasattr(model, "upper_model"):
        low = max(0.0, float(model.lower_model.predict(X)[0]))
        high = max(low, float(model.upper_model.predict(X)[0]))
        return PriceInterval(
            low=round(low, 2), high=round(high, 2), margin_pct=None, method="quantile"
        )

    if is_dummy and mape is None:
        ratio = DEMO_DEFAULT_MAPE
        effective_method = "demo_default"
    elif mape is not None:
        ratio = mape
        effective_method = method or "cv_mape"
    else:
        return None

    low = max(0.0, prediction * (1.0 - ratio))
    high = max(low, prediction * (1.0 + ratio))
    return PriceInterval(
        low=round(low, 2),
        high=round(high, 2),
        margin_pct=round(ratio, 4),
        method=effective_method,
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
    source, is_dummy = resolve_model_info(MODEL)
    return HealthResponse(
        status="ok",
        model_loaded=MODEL is not None,
        model_source=source,
        is_dummy=is_dummy,
    )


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
    y = float(MODEL.predict(X)[0])
    if not (math.isfinite(y) and PRICE_MIN <= y <= PRICE_MAX):
        raise HTTPException(
            status_code=500,
            detail="Mô hình trả về giá ngoài phạm vi 50 triệu đến 20 tỷ VND.",
        )
    source, is_dummy = resolve_model_info(MODEL)
    confidence = compute_confidence(
        MODEL, X, y, mape=MODEL_MAPE, method=MAPE_METHOD, is_dummy=is_dummy
    )
    top_features = compute_top_features(MODEL, X, top_k=5)
    return PredictionOutput(
        prediction=y,
        confidence=confidence,
        top_features=top_features,
        model_source=source,
        is_dummy=is_dummy,
    )
