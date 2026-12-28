"""Đặc trưng từ tin rao hoặc CarInput. Không học thống kê trước khi chia fold."""
from datetime import date

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data.merge_sources import model_key, normalize_values

CATEGORIES = ["brand", "model", "fuel", "transmission", "origin", "body_type"]
SPECS = ["km", "engine_l", "seats"]
CAR_COLUMNS = ["year", *SPECS, *CATEGORIES]


def listing_age(frame: pd.DataFrame) -> pd.Series:
    """Tuổi lúc đăng tin vì giá thường giữ nguyên từ lúc đăng. Thiếu ngày thì dùng năm thu thập."""
    collected = pd.to_datetime(frame["crawled_at"], format="mixed")
    age = collected.dt.year - frame["year"]
    if age.isna().any() or (age < 0).any():
        raise ValueError("Kiểm tra crawled_at và year trước khi tính tuổi xe.")
    if "posted_at" not in frame:
        return age
    posted = pd.to_datetime(frame["posted_at"], format="%Y-%m-%d", errors="coerce")
    at_posting = posted.dt.year - frame["year"]
    return at_posting.where((posted <= collected) & (at_posting >= 0), age).astype("int64")


def car_features(frame: pd.DataFrame, *, annual_km: bool = False) -> pd.DataFrame:
    """Tin rao dùng listing_age. Yêu cầu dự đoán mới qua API dùng năm hiện tại."""
    raw = frame.reindex(columns=CAR_COLUMNS)
    if "crawled_at" in frame:
        raw["crawled_at"] = frame["crawled_at"]
        out = normalize_values(raw)
    else:
        observed = date.today().year
        out = normalize_values(raw, current_year=observed)
    if out.year.isna().any():
        raise ValueError("Năm sản xuất không hợp lệ hoặc vượt quá năm quan sát.")
    if "crawled_at" in frame:
        out["car_age"] = listing_age(frame.assign(year=out.year))
    else:
        out["car_age"] = observed - out.year
    out["model"] = out.model.map(model_key)
    # Cột toàn giá trị thiếu có thể mang kiểu null của Arrow sau bước map.
    out[CATEGORIES] = out[CATEGORIES].astype("string").fillna("unknown")
    out.loc[out.fuel == "điện", "engine_l"] = np.nan
    columns = ["car_age", *SPECS, *CATEGORIES]
    if annual_km:
        # Xe cùng năm sản xuất được tính như một năm, tránh chia cho 0.
        out["km_per_year"] = out.km / out.car_age.clip(lower=1)
        columns.append("km_per_year")
    return out[columns]


def build_car_preprocessor(*, annual_km: bool = False):
    """Dùng make_pipeline(build_car_preprocessor(), estimator) với các dòng xe thô."""
    numeric = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
    )
    # Giữ ma trận thưa để hồi quy dùng LSQR khi các cột hãng và dòng phụ thuộc nhau.
    numbers = ["car_age", *SPECS]
    if annual_km:
        numbers.append("km_per_year")
    encode = ColumnTransformer([
        ("numeric", numeric, numbers),
        ("missing", MissingIndicator(features="all"), SPECS),
        ("model", OneHotEncoder(min_frequency=3, handle_unknown="infrequent_if_exist"), ["model"]),
        ("labels", OneHotEncoder(handle_unknown="ignore"), [c for c in CATEGORIES if c != "model"]),
    ], sparse_threshold=1.0)
    features = FunctionTransformer(car_features, kw_args={"annual_km": annual_km})
    return make_pipeline(features, encode)
