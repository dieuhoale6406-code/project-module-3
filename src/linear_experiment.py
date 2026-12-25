"""So sánh hồi quy tuyến tính trên cùng 5 fold train. Chạy python -m src.linear_experiment."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from src.baseline import DATA_PATH, baseline_features, build_linear_baseline
from src.car_inputs import CAR_COLUMNS, build_car_preprocessor
from src.evaluate import evaluate
from src.splitting import split_by_car

OUTPUT = Path(__file__).resolve().parents[1] / "results" / "linear_experiment.csv"


def build_linear_pipeline(*, log_price: bool = False, annual_km: bool = False):
    """Nhận thông tin thô, luôn trả dự đoán theo VND."""
    model = LinearRegression()
    if log_price:
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return make_pipeline(build_car_preprocessor(annual_km=annual_km), model)


def run_experiment(frame: pd.DataFrame) -> pd.DataFrame:
    """Thay lần lượt đặc trưng, biến đổi giá và bổ sung số km mỗi năm."""
    train, _ = split_by_car(frame)
    y, groups = train.price_vnd, train.group_id
    X = train[CAR_COLUMNS]
    results = [evaluate(build_linear_baseline(), baseline_features(train), y, groups,
                        name="linear_regression", save=False, count_negative=True)]
    models = {
        "linear_specs": build_linear_pipeline(),
        "linear_specs_log": build_linear_pipeline(log_price=True),
        "linear_specs_log_annual": build_linear_pipeline(log_price=True, annual_km=True),
    }
    for name, model in models.items():
        results.append(evaluate(model, X, y, groups, name=name, save=False,
                                count_negative=True, crawled_at=train.crawled_at))
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    scores = run_experiment(pd.read_csv(DATA_PATH))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT, index=False)
    print(scores.to_string(index=False))
