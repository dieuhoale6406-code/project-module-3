"""Hàm chấm điểm dùng chung cho mọi mô hình (chủ file: Diệu Hòa).

Các baseline, Ridge, Random Forest và LightGBM dùng cùng GroupKFold và cùng metric.
Mỗi mô hình ghi ra file riêng results/cv/<name>.csv -> không ai sửa file của người khác.

Ví dụ trong notebooks/models/04_ridge.ipynb:
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from src.preprocessing import build_preprocessor
    from src.evaluate import evaluate
    evaluate(make_pipeline(build_preprocessor(), Ridge()), X_train, y_train, groups, name="ridge")
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold

from src.preprocessing import HIGH_CARD_CAT_COLS, LOW_CARD_CAT_COLS, NUMERIC_COLS
from src.splitting import check_group_split

N_SPLITS = 5                      # GroupKFold 5 fold, chia theo group_id (tin nghi trùng cùng 1 fold)
METRICS = ["mape", "mae", "rmse", "r2"]
CV_DIR = Path(__file__).resolve().parents[1] / "results" / "cv"
FEATURES = {
    *NUMERIC_COLS, *LOW_CARD_CAT_COLS, *HIGH_CARD_CAT_COLS, "is_luxury", "is_imported",
}


def evaluate(model, X: pd.DataFrame, y: pd.Series, groups: pd.Series, name: str,
             *, save: bool = True, count_negative: bool = False,
             crawled_at: pd.Series | None = None) -> pd.DataFrame:
    """Chỉ truyền phần train từ split_by_car, giữ nguyên thứ tự và index.

    Mô hình học log giá cần trả dự đoán theo VND (TransformedTargetRegressor).
    CSV gồm trung bình và độ lệch chuẩn tổng thể của 5 fold, cùng trọng số.
    MAPE tính theo %, MAE và RMSE theo VND, R² không có đơn vị.
    Truyền riêng crawled_at nếu pipeline cần tính tuổi xe từ dữ liệu thô.
    Dùng save=False cho thí nghiệm riêng, count_negative để đếm dự đoán âm ngoài fold.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("name chỉ nhận chữ, số, dấu gạch ngang và gạch dưới.")
    if not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("X, y và groups phải có cùng index theo cùng thứ tự.")
    unknown = X.columns.difference(FEATURES)
    if len(unknown):
        raise ValueError(f"Cột không thuộc danh sách đặc trưng đầu vào: {unknown.tolist()}")
    if crawled_at is not None:
        if not X.index.equals(crawled_at.index):
            raise ValueError("crawled_at và X phải có cùng index theo cùng thứ tự.")
        X = X.assign(crawled_at=crawled_at)
    if y.isna().any() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("price_vnd phải là số dương hữu hạn để tính MAPE.")

    groups = groups.astype("string").str.strip()
    if groups.isna().any() or groups.eq("").any() or groups.nunique() < N_SPLITS:
        raise ValueError(f"Cần ít nhất {N_SPLITS} nhóm và mọi dòng phải có group_id.")

    scores = []
    negative_count = 0
    for train, valid in GroupKFold(n_splits=N_SPLITS).split(X, y, groups):
        check_group_split(groups, train, valid)
        if len(valid) < 2:
            raise ValueError("Mỗi fold cần ít nhất hai tin để tính R².")
        pipeline = clone(model).fit(X.iloc[train], y.iloc[train])
        predicted = pipeline.predict(X.iloc[valid])
        if count_negative:
            negative_count += int(np.count_nonzero(np.asarray(predicted) < 0))
        actual = y.iloc[valid]
        scores.append([
            100 * mean_absolute_percentage_error(actual, predicted),
            mean_absolute_error(actual, predicted),
            root_mean_squared_error(actual, predicted),
            r2_score(actual, predicted),
        ])

    row = {"name": name}
    for metric, values in zip(METRICS, np.asarray(scores).T):
        row[f"{metric}_mean"] = values.mean()
        row[f"{metric}_std"] = values.std()
    if count_negative:
        row["negative_count"] = negative_count
    result = pd.DataFrame([row])
    if save:
        CV_DIR.mkdir(parents=True, exist_ok=True)
        result.to_csv(CV_DIR / f"{name}.csv", index=False)
    return result
