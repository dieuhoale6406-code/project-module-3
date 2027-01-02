"""LightGBM dự đoán giá rao bán. Chạy bằng python -m src.lightgbm."""
from __future__ import annotations

from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline

from src.car_inputs import CAR_COLUMNS, CATEGORIES, car_features
from src.evaluate import V2_DATA, evaluate, training_id
from src.splitting import split_by_car


class LightGBMCarPreprocessor(BaseEstimator, TransformerMixin):
    """Dùng chung car_features nhưng giữ cột phân loại kiểu category bản địa cho LightGBM."""

    def __init__(self, *, annual_km: bool = False):
        self.annual_km = annual_km

    def fit(self, X: pd.DataFrame, y=None):
        features = car_features(X, annual_km=self.annual_km)
        self.categories_ = {
            col: sorted(features[col].astype("string").dropna().unique().tolist())
            for col in CATEGORIES
        }
        self.numeric_columns_ = [col for col in features.columns if col not in CATEGORIES]
        self.feature_names_out_ = list(features.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        features = car_features(X, annual_km=self.annual_km)
        out = pd.DataFrame(index=features.index)
        for col in self.numeric_columns_:
            out[col] = pd.to_numeric(features[col], errors="coerce").astype("float64")
        for col in CATEGORIES:
            known = set(self.categories_[col])
            values = [val if val in known else np.nan for val in features[col].tolist()]
            out[col] = pd.Categorical(values, categories=self.categories_[col])
        return out[self.feature_names_out_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


def build_lightgbm(*, preprocessor=None, annual_km: bool = False, **params):
    """Cấu hình trước tuning. Học trên log giá và trả kết quả bằng VND."""
    defaults = dict(n_estimators=100, random_state=42, n_jobs=1, verbosity=-1)
    booster = LGBMRegressor(**{**defaults, **params})
    price = TransformedTargetRegressor(
        regressor=booster, func=np.log1p, inverse_func=np.expm1,
    )
    steps = LightGBMCarPreprocessor(annual_km=annual_km) if preprocessor is None else preprocessor
    return make_pipeline(steps, price)


def run_lightgbm(
    frame: pd.DataFrame,
    *,
    cv_dir: Path | None = None,
    preprocessor=None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    train, _ = split_by_car(frame)
    inputs = CAR_COLUMNS if columns is None else columns
    return evaluate(
        build_lightgbm(preprocessor=preprocessor),
        train[inputs],
        train.price_vnd,
        train.group_id,
        name="lightgbm",
        crawled_at=train.crawled_at,
        posted_at=train.get("posted_at"),
        dataset_id=training_id(train),
        cv_dir=cv_dir,
    )


if __name__ == "__main__":
    print(run_lightgbm(pd.read_csv(V2_DATA, dtype={"listing_id": "string"})).to_string(index=False))
