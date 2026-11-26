"""FastAPI backend: GET /health, POST /predict.

Chạy (từ thư mục gốc dự án):  uvicorn backend.main:app --reload --port 8000
"""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from backend.schemas import CarInput, PredictionOutput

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
    X = pd.DataFrame([item.model_dump()])
    y = float(MODEL.predict(X)[0])
    # TODO(nhóm): thay bằng SHAP local explanation (05_Explainability) -> top 5 feature.
    return PredictionOutput(prediction=y, confidence=None, top_features=[])
