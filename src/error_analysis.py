"""Phân tích sai số của mô hình cuối (chủ file: Thúc Toàn)."""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_BINS = [0, 300e6, 500e6, 800e6, 1.5e9, np.inf]
PRICE_LABELS = ["<300tr", "300-500tr", "500-800tr", "800tr-1,5ty", ">=1,5ty"]


def residual_table(df: pd.DataFrame, predicted) -> pd.DataFrame:
    """Thêm cột dự đoán, sai số (dự đoán - thực), sai số % và khoảng giá."""
    out = df.copy()
    out["predicted_vnd"] = np.asarray(predicted, dtype=float)
    out["error_vnd"] = out["predicted_vnd"] - out["price_vnd"]
    out["ape"] = out["error_vnd"].abs() / out["price_vnd"] * 100
    out["price_range"] = pd.cut(out["price_vnd"], PRICE_BINS, labels=PRICE_LABELS, right=False)
    return out


def error_by(table: pd.DataFrame, column: str, min_count: int = 1) -> pd.DataFrame:
    """MAPE, MAE, độ lệch trung bình và số mẫu theo từng nhóm; nhóm sai nhiều xếp trước."""
    grouped = table.groupby(column, observed=True, dropna=False)
    result = grouped.agg(count=("ape", "size"), mape=("ape", "mean"),
                         mae=("error_vnd", lambda e: e.abs().mean()),
                         bias=("error_vnd", "mean"))
    return result[result["count"] >= min_count].sort_values("mape", ascending=False)


def worst_cases(table: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    columns = ["source", "url", "brand", "model", "year", "km", "price_vnd", "predicted_vnd", "ape"]
    return table.nlargest(n, "ape")[[c for c in columns if c in table]]
