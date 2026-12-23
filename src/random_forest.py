"""Random Forest dự đoán giá rao bán. Chạy bằng python -m src.random_forest."""

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline

from src.baseline import DATA_PATH
from src.car_inputs import CAR_COLUMNS, build_car_preprocessor
from src.evaluate import evaluate
from src.splitting import split_by_car


def build_random_forest():
    """Cấu hình trước tuning. Học trên log giá và trả kết quả bằng VND."""
    forest = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
    price = TransformedTargetRegressor(
        regressor=forest, func=np.log1p, inverse_func=np.expm1,
    )
    return make_pipeline(build_car_preprocessor(), price)


def run_random_forest(frame: pd.DataFrame) -> pd.DataFrame:
    train, _ = split_by_car(frame)
    return evaluate(
        build_random_forest(), train[CAR_COLUMNS], train.price_vnd,
        train.group_id, name="random_forest", crawled_at=train.crawled_at,
    )


if __name__ == "__main__":
    print(run_random_forest(pd.read_csv(DATA_PATH)).to_string(index=False))
