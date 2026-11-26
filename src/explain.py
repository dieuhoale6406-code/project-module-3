"""Giải thích dự đoán bằng SHAP. Dùng ở notebooks/05_Explainability và backend /predict."""
from __future__ import annotations

import pandas as pd


def explain_one(model, x: pd.DataFrame, top_k: int = 5) -> list[dict]:
    """Trả về top_k đặc trưng đóng góp lớn nhất cho 1 dòng x, dạng
    [{"feature": "car_age", "contribution": -0.12}, ...] (khớp FeatureContribution
    trong backend/schemas.py). Dùng TreeExplainer cho mô hình cây hoặc
    LinearExplainer cho Ridge, với tên đặc trưng sau bước tiền xử lý.
    Nếu mô hình học trên log giá, đóng góp SHAP cũng nằm trên thang log.
    """
    raise NotImplementedError("TODO: SHAP TreeExplainer")
