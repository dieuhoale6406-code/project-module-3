"""Hai mốc đối chiếu trên tập train. Chạy bằng python -m src.baseline."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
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


def build_linear_baseline():
    """Giữ nguyên mốc tuyến tính ba đặc trưng để đối chiếu các thí nghiệm."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    brand = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="unknown"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    preprocess = ColumnTransformer([
        ("numeric", numeric, ["car_age", "km"]),
        ("brand", brand, ["brand"]),
    ])
    return make_pipeline(preprocess, LinearRegression())


def run_baselines(frame: pd.DataFrame, *, cv_dir: Path | None = None) -> pd.DataFrame:
    """Chấm cả hai mô hình trên cùng các nhóm xe, không sử dụng tập test."""
    train, _ = split_by_car(frame)
    X = baseline_features(train)
    y, groups = train["price_vnd"], train["group_id"]
    dataset_id = training_id(train)
    models = {
        "dummy_median": DummyRegressor(strategy="median"),
        "linear_regression": build_linear_baseline(),
    }
    return pd.concat(
        [evaluate(model, X, y, groups, name=name, cv_dir=cv_dir, dataset_id=dataset_id)
         for name, model in models.items()],
        ignore_index=True,
    )


if __name__ == "__main__":
    print(run_baselines(pd.read_csv(DATA_PATH)).to_string(index=False))
