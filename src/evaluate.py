"""Hàm chấm điểm dùng chung cho mọi mô hình (chủ file: Diệu Hòa).

Cả 5 mô hình (Baseline, Ridge, KNN, Random Forest, Gradient Boosting; SVR tuỳ chọn)
đều gọi evaluate() với cùng GroupKFold và cùng metric, nên kết quả so sánh được với nhau.
Mỗi mô hình ghi ra file riêng results/cv/<name>.csv -> không ai sửa file của người khác.

Ví dụ trong notebooks/models/04_ridge.ipynb:
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from src.preprocessing import build_preprocessor
    from src.evaluate import evaluate
    evaluate(make_pipeline(build_preprocessor(), Ridge()), X_train, y_train, groups, name="ridge")
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

N_SPLITS = 5                      # GroupKFold 5 fold, chia theo group_id (tin nghi trùng cùng 1 fold)
METRICS = ["mape", "mae", "rmse", "r2"]
CV_DIR = Path("results/cv")       # mỗi mô hình 1 file: results/cv/<name>.csv


def evaluate(model, X: pd.DataFrame, y: pd.Series, groups: pd.Series, name: str) -> pd.DataFrame:
    """Cross-validate `model` (một Pipeline đầy đủ) bằng GroupKFold(N_SPLITS).

    Trả về DataFrame 1 dòng: name, <metric>_mean, <metric>_std cho từng metric trong METRICS,
    đồng thời ghi ra CV_DIR / f"{name}.csv".
    """
    raise NotImplementedError("TODO (Diệu Hòa): hoàn thành trước 26/12 để cả nhóm dùng")
