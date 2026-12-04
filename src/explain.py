"""Giải thích dự đoán bằng SHAP. Dùng ở notebooks/05_Explainability và backend /predict."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _unwrap(model):
    """Lấy Pipeline đã fit, kể cả khi bọc trong TransformedTargetRegressor."""
    pipe = getattr(model, "regressor_", model)
    if not hasattr(pipe, "steps"):
        raise TypeError("Cần một Pipeline (có thể bọc trong TransformedTargetRegressor).")
    return pipe


def transform(model, X: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
    """Trả về (ma trận sau tiền xử lý, tên cột sau biến đổi, tên cột gốc tương ứng)."""
    pipe = _unwrap(model)
    data = pipe[:-1].transform(X)
    data = np.asarray(data.toarray() if hasattr(data, "toarray") else data, dtype=float)
    columns = pipe[-2]
    while hasattr(columns, "steps"):
        columns = columns[-1]
    names = list(columns.get_feature_names_out())
    inputs = sorted(columns.feature_names_in_, key=len, reverse=True)
    sources = []
    for name in names:
        short = name.split("__")[-1].removeprefix("missingindicator_")
        sources.append(next((c for c in inputs if short == c or short.startswith(c + "_")), short))
    return data, names, sources


def shap_values(model, X: pd.DataFrame, background: pd.DataFrame | None = None):
    """SHAP cho từng cột sau tiền xử lý, trên thang mà mô hình học (log giá nếu có TTR).

    Mô hình cây dùng TreeExplainer. Mô hình tuyến tính cần thêm `background`
    (một mẫu tập train) cho LinearExplainer.
    """
    import shap

    estimator = _unwrap(model)[-1]
    data, names, sources = transform(model, X)
    if hasattr(estimator, "coef_"):
        if background is None:
            raise ValueError("Mô hình tuyến tính cần background để tính SHAP.")
        explainer = shap.LinearExplainer(estimator, transform(model, background)[0])
    else:
        explainer = shap.TreeExplainer(estimator)
    values = np.asarray(explainer.shap_values(data))
    base = float(np.ravel(explainer.expected_value)[0])
    return values, base, data, names, sources


def explain_one(model, x: pd.DataFrame, top_k: int = 5,
                background: pd.DataFrame | None = None) -> list[dict]:
    """Trả về top_k đặc trưng đóng góp lớn nhất cho 1 dòng x, dạng
    [{"feature": "car_age", "contribution": -0.12}, ...] (khớp FeatureContribution
    trong backend/schemas.py). Các cột sinh ra từ cùng một cột gốc (one-hot,
    cờ thiếu) được cộng lại. Nếu mô hình học trên log giá, đóng góp cũng nằm
    trên thang log: -0.12 nghĩa là giá thấp hơn khoảng 11% (exp(-0.12) - 1).
    """
    if len(x) != 1:
        raise ValueError("explain_one nhận đúng 1 dòng.")
    values, _, _, _, sources = shap_values(model, x, background)
    total = pd.Series(values[0], index=sources).groupby(level=0).sum()
    top = total.reindex(total.abs().sort_values(ascending=False).index)[:top_k]
    return [{"feature": str(name), "contribution": float(value)} for name, value in top.items()]
