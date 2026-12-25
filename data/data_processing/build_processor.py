"""Tiền xử lý dữ liệu ô tô trong một sklearn ColumnTransformer.

Đặt transformer này bên trong sklearn Pipeline để các bước impute, encode và
scale chỉ fit trên phần train của từng fold.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "price_vnd"
GROUP_COL = "group_id"
DROP_COLUMNS = {
    TARGET,                  # biến đích, không được đưa vào X
    GROUP_COL,               # chỉ dùng để chia nhóm
    "new_price_vnd",         # cột này chưa có dữ liệu
    "source",               # metadata nguồn tin
    "listing_id",           # định danh tin
    "url",                  # định danh/liên kết
    "title",                # tiêu đề có thể chứa thông tin giá
}


def _clean_text_matrix(values: Any) -> np.ndarray:
    """Viết thường, bỏ ký tự đặc biệt và chuẩn hóa khoảng trắng.

    Khoảng trắng giữa các từ được giữ ở dạng một dấu cách để không dính các từ
    vào nhau; khoảng trắng đầu/cuối được loại bỏ.
    """
    frame = pd.DataFrame(values)

    def clean(value: Any) -> Any:
        if pd.isna(value):
            return np.nan
        text = str(value).lower()
        # Ký tự đặc biệt được đổi thành dấu cách; chữ Unicode và chữ số được giữ.
        text = "".join(char if char.isalnum() or char.isspace() else " " for char in text)
        text = re.sub(r"\s+", " ", text).strip()
        return text if text else np.nan

    return frame.apply(lambda column: column.map(clean)).to_numpy(dtype=object)


def normalize_text_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa chữ nhưng giữ nguyên các giá trị thiếu.

    Hàm này có thể dùng trước bước xử lý null, ví dụ khi cần chia train/test
    trước khi fit các imputer và encoder.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("normalize_text_columns yêu cầu pandas DataFrame.")
    result = frame.copy()
    text_columns = result.select_dtypes(include=["object", "string", "category"]).columns
    if len(text_columns):
        normalized = _clean_text_matrix(result.loc[:, text_columns])
        for position, column in enumerate(text_columns):
            result[column] = pd.Series(normalized[:, position], index=result.index, dtype="object")
    return result


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("build_processor yêu cầu đầu vào là pandas DataFrame có tên cột.")
    return [
        column for column in frame.select_dtypes(include=[np.number]).columns
        if column not in DROP_COLUMNS
    ]


def _text_columns(frame: pd.DataFrame) -> list[str]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("build_processor yêu cầu đầu vào là pandas DataFrame có tên cột.")
    return [
        column for column in frame.select_dtypes(include=["object", "string", "category"]).columns
        if column not in DROP_COLUMNS
    ]


def build_processor(use_standard_scaler: bool = True) -> ColumnTransformer:
    """Tạo bộ tiền xử lý cho các cột số và cột văn bản.

    - Cột số: điền thiếu bằng median; chuẩn hóa StandardScaler nếu được bật.
    - Cột văn bản: viết thường, bỏ ký tự đặc biệt, chuẩn hóa khoảng trắng,
      điền thiếu bằng ``unknown`` rồi OneHotEncode.
    - Bỏ ``price_vnd``, ``group_id``, các cột định danh và ``new_price_vnd``.

    Dùng ``build_processor(use_standard_scaler=False)`` cho Random Forest hoặc
    mô hình cây khác không cần chuẩn hóa số.
    """
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if use_standard_scaler:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)
    text_pipeline = Pipeline([
        ("normalize", FunctionTransformer(
            _clean_text_matrix,
            validate=False,
            feature_names_out="one-to-one",
        )),
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, _numeric_columns),
            ("categorical", text_pipeline, _text_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_preprocessor(use_standard_scaler: bool = True) -> ColumnTransformer:
    """Tên tương thích với quy ước ``src.preprocessing`` của dự án."""
    return build_processor(use_standard_scaler=use_standard_scaler)


def inspect_outliers(train: pd.DataFrame):
    """Tính ngưỡng IQR trên train. Trả cờ theo index để notebook tự quyết định lọc."""
    numeric = train.select_dtypes(include="number").drop(columns="is_imported", errors="ignore")
    if numeric.empty:
        raise ValueError("Không tìm thấy cột số để kiểm tra IQR.")
    mask = pd.Series(False, index=train.index)
    thresholds, details = [], []
    for col, values in numeric.items():
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        q1, q3 = finite.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        extremes = finite[(finite < low) | (finite > high)]
        bounds = {"Ngưỡng dưới": low, "Ngưỡng trên": high}
        thresholds.append({"Cột": col, "Q1": q1, "Q3": q3, "IQR": iqr,
                           **bounds, "Số outlier": len(extremes)})
        details.extend({"Index dòng": idx, "Cột": col, "Giá trị outlier": value, **bounds}
                       for idx, value in extremes.items())
        mask |= values.notna() & ((values < low) | (values > high) | ~np.isfinite(values))
    return pd.DataFrame(thresholds), mask, details


def encode_export_frames(train: pd.DataFrame, other: pd.DataFrame, *, onehot_order=()):
    """Quy trình xuất CSV thăm dò của hai notebook. Chỉ học thống kê từ train.

    Đầu vào là các cột đặc trưng đã chọn sau chuẩn hóa chữ. Với CV, phải
    học lại các phép biến đổi trong mỗi fold, không chia tiếp CSV đã mã hóa.
    """
    if not train.columns.equals(other.columns) or not train.columns.is_unique:
        raise ValueError("Cần cùng danh sách cột đầu vào, không trùng tên.")
    if (DROP_COLUMNS - {"source"}) & set(train):
        raise ValueError("Cần tách nhãn, nhóm và định danh trước khi mã hóa.")
    left, right = train.copy(), other.copy()
    median = [c for c in ["engine_l", "km", "seats", "doors"] if c in left]
    unknown = [c for c in ["color", "origin", "body_type", "drivetrain"] if c in left]
    freq = [c for c in ["model", "city"] if c in left]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if median:
        left[median] = imputer.fit_transform(left[median])
        right[median] = imputer.transform(right[median])
    for frame in (left, right):
        if "is_imported" in frame:
            frame["is_imported"] = frame["is_imported"].astype("string")
    text = left.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for c in text:
        for frame in (left, right):
            frame[c] = frame[c].astype("string").fillna("unknown" if c in unknown else "__missing__")
    mappings = {}
    for c in freq:
        mappings[c] = left[c].value_counts(normalize=True).to_dict()
        for frame in (left, right):
            frame[c] = frame[c].map(mappings[c]).fillna(0.0).astype(float)
    onehot = [c for c in onehot_order if c in text and c not in freq]
    onehot += [c for c in text if c not in freq and c not in onehot]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if onehot:
        encoder.fit(left[onehot])
    names = encoder.get_feature_names_out(onehot).tolist() if onehot else []
    numeric = [c for c in left if c not in text and c not in freq]

    def assemble(frame):
        result = frame[numeric + freq]
        if onehot:
            indicators = pd.DataFrame(encoder.transform(frame[onehot]), index=frame.index, columns=names)
            result = pd.concat([result, indicators], axis=1)
        if not result.columns.is_unique or result.isna().any().any():
            raise ValueError("Cột trùng hoặc còn giá trị thiếu sau mã hóa.")
        return result

    metadata = {
        "median_imputer": imputer, "median_columns": median, "unknown_columns": unknown,
        "onehot_encoder": encoder, "onehot_columns": onehot, "onehot_feature_names": names,
        "frequency_mapping": mappings, "frequency_columns": freq,
    }
    return assemble(left), assemble(right), metadata
