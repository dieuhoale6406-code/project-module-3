"""LightGBM dự đoán giá rao bán. Chạy bằng python -m src.lightgbm."""
from __future__ import annotations

from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline

from src.car_inputs import CAR_COLUMNS, build_car_preprocessor
from src.evaluate import V2_DATA, evaluate, training_id
from src.splitting import split_by_car


def build_lightgbm(*, preprocessor=None, **params):
    """Cấu hình trước tuning. Học trên log giá và trả kết quả bằng VND."""
    defaults = dict(n_estimators=100, random_state=42, n_jobs=1, verbosity=-1)
    booster = LGBMRegressor(**{**defaults, **params})
    price = TransformedTargetRegressor(
        regressor=booster, func=np.log1p, inverse_func=np.expm1,
    )
    steps = build_car_preprocessor() if preprocessor is None else preprocessor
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
