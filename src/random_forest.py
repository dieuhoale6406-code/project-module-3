"""Random Forest dự đoán giá rao bán. Chạy bằng python -m src.random_forest."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline

from src.car_inputs import CAR_COLUMNS, build_car_preprocessor
from src.evaluate import V2_DATA, evaluate, training_id
from src.splitting import split_by_car


def build_random_forest():
    """Cấu hình trước tuning. Học trên log giá và trả kết quả bằng VND."""
    forest = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
    price = TransformedTargetRegressor(
        regressor=forest, func=np.log1p, inverse_func=np.expm1,
    )
    return make_pipeline(build_car_preprocessor(), price)


def run_random_forest(frame: pd.DataFrame, *, cv_dir: Path | None = None) -> pd.DataFrame:
    train, _ = split_by_car(frame)
    return evaluate(
        build_random_forest(), train[CAR_COLUMNS], train.price_vnd,
        train.group_id, name="random_forest", crawled_at=train.crawled_at,
        posted_at=train.get("posted_at"), dataset_id=training_id(train), cv_dir=cv_dir,
    )


if __name__ == "__main__":
    print(run_random_forest(pd.read_csv(V2_DATA, dtype={"listing_id": "string"})).to_string(index=False))
