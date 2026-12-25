"""Hàm chấm điểm dùng chung cho mọi mô hình (chủ file: Diệu Hòa).

Các baseline, Ridge, Random Forest và LightGBM dùng cùng GroupKFold và cùng metric.
V2 ghi từng mô hình vào results/v2/cv/ cùng một file chi tiết theo fold.

Ví dụ với một pipeline nhận thông tin thô:
    from src.car_inputs import CAR_COLUMNS
    from src.splitting import split_by_car
    from src.evaluate import evaluate, training_id
    train, _ = split_by_car(frame)
    evaluate(model, train[CAR_COLUMNS], train.price_vnd, train.group_id, name=model_name,
             crawled_at=train.crawled_at, posted_at=train.posted_at,
             dataset_id=training_id(train))
"""
from __future__ import annotations

import hashlib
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
ROOT = Path(__file__).resolve().parents[1]
CV_DIR = ROOT / "results" / "cv"
V2_CV_DIR = ROOT / "results/v2/cv"
V2_DATA = ROOT / "data/v2/processed/cars_merged.csv"
FEATURES = {
    *NUMERIC_COLS, *LOW_CARD_CAT_COLS, *HIGH_CARD_CAT_COLS, "is_luxury", "is_imported",
}


def training_id(train: pd.DataFrame) -> str:
    """Phân biệt các lần cập nhật dữ liệu v2 dù thứ tự nhóm và giá không đổi."""
    if "posted_at" not in train:
        return ""
    content = train.to_csv(lineterminator="\n", index_label="index")
    return hashlib.sha256(content.encode()).hexdigest()


def grouped_folds(y: pd.Series, groups: pd.Series, dataset_id: str = ""):
    """Nhận diện fold theo index gốc, nhóm và nhãn để đối chiếu các lần chạy."""
    groups = groups.astype("string").str.strip()
    if groups.isna().any() or groups.eq("").any() or groups.nunique() < N_SPLITS:
        raise ValueError(f"Cần ít nhất {N_SPLITS} nhóm và mọi dòng phải có group_id.")
    rows = pd.DataFrame({"group_id": groups, "price_vnd": y.astype("float64")})
    splits = GroupKFold(n_splits=N_SPLITS).split(rows, y, groups)
    for number, (train, valid) in enumerate(splits, 1):
        check_group_split(groups, train, valid)
        if len(valid) < 2:
            raise ValueError("Mỗi fold cần ít nhất hai tin để tính R².")
        ids = rows.iloc[valid].to_csv(lineterminator="\n", index_label="index")
        yield train, valid, {
            "fold": number, "n_train": len(train), "n_valid": len(valid),
            "valid_groups": groups.iloc[valid].nunique(),
            "split_id": hashlib.sha256((dataset_id + ids).encode()).hexdigest(),
        }


def score_predictions(actual, predicted):
    """MAPE theo %, sai số tuyệt đối và căn sai số bình phương theo VND."""
    return {
        "mape": 100 * mean_absolute_percentage_error(actual, predicted),
        "mae": mean_absolute_error(actual, predicted),
        "rmse": root_mean_squared_error(actual, predicted),
        "r2": r2_score(actual, predicted),
    }


def evaluate(model, X: pd.DataFrame, y: pd.Series, groups: pd.Series, name: str,
             *, save: bool = True, count_negative: bool = False,
             crawled_at: pd.Series | None = None, posted_at: pd.Series | None = None,
             cv_dir: Path | None = None, dataset_id: str = "") -> pd.DataFrame:
    """Chỉ truyền phần train từ split_by_car, giữ nguyên thứ tự và index.

    Mô hình học log giá cần trả dự đoán theo VND (TransformedTargetRegressor).
    CSV gồm trung bình và độ lệch chuẩn tổng thể của 5 fold, cùng trọng số.
    MAPE tính theo %, MAE và RMSE theo VND, R² không có đơn vị.
    Với v2, truyền dataset_id=training_id(train) và hai cột ngày riêng nếu
    pipeline tính tuổi xe từ dữ liệu thô. Thiếu một cột ngày sẽ báo lỗi. Mã kiểm tra chỉ dùng đối chiếu kết quả.
    Dùng save=False cho thí nghiệm riêng, count_negative để đếm dự đoán âm ngoài fold.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("name chỉ nhận chữ, số, dấu gạch ngang và gạch dưới.")
    if not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("X, y và groups phải có cùng index theo cùng thứ tự.")
    unknown = X.columns.difference(FEATURES)
    if len(unknown):
        raise ValueError(f"Cột không thuộc danh sách đặc trưng đầu vào: {unknown.tolist()}")
    raw_inputs = "year" in X and "car_age" not in X
    if dataset_id and raw_inputs and (crawled_at is None or posted_at is None):
        raise ValueError("Dữ liệu v2 có year, cần truyền cả crawled_at và posted_at để tính tuổi xe.")
    if crawled_at is not None:
        if not X.index.equals(crawled_at.index):
            raise ValueError("crawled_at và X phải có cùng index theo cùng thứ tự.")
        X = X.assign(crawled_at=crawled_at)
    if posted_at is not None:
        if crawled_at is None or not X.index.equals(posted_at.index):
            raise ValueError("posted_at cần crawled_at và cùng index với X.")
        X = X.assign(posted_at=posted_at)
    if y.isna().any() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("price_vnd phải là số dương hữu hạn để tính MAPE.")

    scores = []
    negative_count = 0
    for train, valid, info in grouped_folds(y, groups, dataset_id):
        pipeline = clone(model).fit(X.iloc[train], y.iloc[train])
        predicted = pipeline.predict(X.iloc[valid])
        if count_negative:
            negative_count += int(np.count_nonzero(np.asarray(predicted) < 0))
        scores.append({**info, **score_predictions(y.iloc[valid], predicted)})

    details = pd.DataFrame(scores)
    row = {"name": name}
    for metric in METRICS:
        values = details[metric].to_numpy()
        row[f"{metric}_mean"] = values.mean()
        row[f"{metric}_std"] = values.std()
    if count_negative:
        row["negative_count"] = negative_count
    result = pd.DataFrame([row])
    if save:
        directory = cv_dir or (V2_CV_DIR if dataset_id or posted_at is not None else CV_DIR)
        (directory / "folds").mkdir(parents=True, exist_ok=True)
        details.to_csv(directory / "folds" / f"{name}.csv", index=False)
        result.to_csv(directory / f"{name}.csv", index=False)
    return result
