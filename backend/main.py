"""FastAPI backend: GET /health, POST /predict.

Mỗi tiến trình API nạp pipeline một lần khi khởi động.
Sau khi thay best_model.joblib, khởi động lại tiến trình để dùng phiên bản mới.
model_loaded giúp giao diện phân biệt API đang chạy và mô hình đã sẵn sàng.
Tên trường từ CarInput trở thành tên cột đầu vào của pipeline đã lưu.
Một request tương ứng với một hàng xe, nên lấy dự đoán đầu tiên theo VND.
Từ chối dự đoán ngoài miền giá của dữ liệu v1 (50 triệu đến 20 tỷ VND).

Chạy (từ thư mục gốc dự án):  uvicorn backend.main:app --reload --port 8000
"""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from backend.schemas import CarInput, PredictionOutput
from data.merge_sources import PRICE_MAX, PRICE_MIN

MODEL_PATH = Path(__file__).parent / "model" / "best_model.joblib"


def load_model(path: Path):
    """Nạp model đã serialize; trả None nếu chưa có file (chưa train)."""
    return joblib.load(path) if Path(path).exists() else None


MODEL = load_model(MODEL_PATH)
app = FastAPI(title="Used Car Price API", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/predict", response_model=PredictionOutput)
def predict(item: CarInput):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model chưa được nạp (thiếu best_model.joblib)")
    fields = item.model_dump()
    X = pd.DataFrame([{name: float("nan") if value is None else value
                       for name, value in fields.items()}])
    y = float(MODEL.predict(X)[0])
    if not PRICE_MIN <= y <= PRICE_MAX:
        raise HTTPException(status_code=500, detail="Mô hình trả về giá ngoài phạm vi 50 triệu đến 20 tỷ VND.")
    # TODO(nhóm): thay bằng SHAP local explanation (05_Explainability) -> top 5 feature.
    return PredictionOutput(prediction=y, confidence=None, top_features=[])
