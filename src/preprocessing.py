"""Bộ tiền xử lý dùng chung cho mọi mô hình (để so sánh công bằng).

Mọi bước "học" từ dữ liệu (điền thiếu, encode, scale) nằm trong Pipeline, nên khi
cross-validate chúng chỉ fit trên phần train của từng fold -> không rò rỉ.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer

TARGET = "price_vnd"
GROUP_COL = "group_id"
NUMERIC_COLS = ["year", "km", "engine_l", "seats", "car_age", "km_per_year"]
LOW_CARD_CAT_COLS = ["fuel", "transmission", "origin", "body_type"]   # OneHotEncoder
HIGH_CARD_CAT_COLS = ["brand", "model", "city"]                        # TargetEncoder


def build_preprocessor() -> ColumnTransformer:
    """Trả về ColumnTransformer:
    - số: SimpleImputer(median, add_indicator=True) + StandardScaler
    - phân loại ít giá trị: SimpleImputer(most_frequent) + OneHotEncoder(handle_unknown="ignore", min_frequency=...)
    - phân loại nhiều giá trị: TargetEncoder (sklearn >= 1.3, tự cross-fit)
    """
    raise NotImplementedError("TODO: xem notebooks/02_Preprocessing")
