"""Hai mốc đối chiếu trên tập train. Chạy bằng python -m src.baseline."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.car_inputs import listing_age
from src.evaluate import evaluate, training_id
from src.splitting import split_by_car

DATA_PATH = Path(__file__).resolve().parents[1] / "data/processed/cars_merged.csv"


def baseline_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Chỉ dùng thông tin của từng tin. Chưa điền thiếu trước khi chia fold."""
    age = listing_age(frame)
    return pd.DataFrame({"car_age": age, "km": frame["km"], "brand": frame["brand"]})


def build_linear_baseline(*, log_price: bool = False):
    """Mốc tuyến tính ba đặc trưng. Bản log giá học mức giảm theo phần trăm, trả về VND."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    brand = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="unknown"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    preprocess = ColumnTransformer([
        ("numeric", numeric, ["car_age", "km"]),
        ("brand", brand, ["brand"]),
    ])
    model = LinearRegression()
    if log_price:
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return make_pipeline(preprocess, model)


def run_baselines(frame: pd.DataFrame, *, cv_dir: Path | None = None) -> pd.DataFrame:
    """Chấm cả hai mốc trên cùng các nhóm xe, không sử dụng tập test."""
    train, _ = split_by_car(frame)
    X = baseline_features(train)
    y, groups = train["price_vnd"], train["group_id"]
    dataset_id = training_id(train)
    models = {
        "dummy_median": DummyRegressor(strategy="median"),
        "linear_regression_log": build_linear_baseline(log_price=True),
    }
    return pd.concat(
        [evaluate(model, X, y, groups, name=name, cv_dir=cv_dir, dataset_id=dataset_id,
                  count_negative=True)
         for name, model in models.items()],
        ignore_index=True,
    )


if __name__ == "__main__":
    print(run_baselines(pd.read_csv(DATA_PATH)).to_string(index=False))
