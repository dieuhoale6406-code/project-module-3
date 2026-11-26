"""Giải thích dự đoán bằng SHAP. Dùng ở notebooks/05_Explainability và backend /predict."""
from __future__ import annotations

import pandas as pd


def explain_one(model, x: pd.DataFrame, top_k: int = 5) -> list[dict]:
    """Trả về top_k đặc trưng đóng góp lớn nhất cho 1 dòng x, dạng
    [{"feature": "car_age", "contribution": -0.12}, ...] (khớp FeatureContribution
    trong backend/schemas.py). Dùng shap.TreeExplainer trên bước "model" của Pipeline,
    với dữ liệu đã qua các bước tiền xử lý.
    """
    raise NotImplementedError("TODO: SHAP TreeExplainer")
