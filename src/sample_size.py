"""Đo tác động của số tin học trên cùng 5 tập validation v2."""
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.baseline import baseline_features, build_linear_baseline
from src.car_inputs import CAR_COLUMNS
from src.evaluate import METRICS, V2_CV_DIR, V2_DATA, grouped_folds, score_predictions, training_id
from src.linear_experiment import build_linear_pipeline
from src.random_forest import build_random_forest
from src.splitting import split_by_car


def subsample(positions, groups, target, seed):
    """Lấy ngẫu nhiên nguyên nhóm, dừng ở kích thước gần nhất với mục tiêu."""
    if not 0 < target < len(positions):
        raise ValueError("Cỡ mẫu nhỏ phải dương và nhỏ hơn phần học của mỗi fold.")
    available = groups.iloc[positions]
    sizes = available.value_counts(sort=False).sample(frac=1, random_state=seed)
    cutoff = np.abs(sizes.cumsum().to_numpy() - target).argmin() + 1
    return positions[available.isin(sizes.index[:cutoff]).to_numpy()]


def run_study(frame, small_rows=2208, seeds=(42, 43, 44)):
    """2.208 xấp xỉ 4/5 của 2.760 tin train v1. Tất cả tin ở đây lấy từ v2."""
    train, _ = split_by_car(frame)
    y = train.price_vnd
    raw = train[CAR_COLUMNS + ["posted_at", "crawled_at"]]
    models = {
        "linear_regression_log": (build_linear_baseline(log_price=True), baseline_features(train)),
        "linear_specs_log": (build_linear_pipeline(log_price=True), raw),
        "random_forest": (build_random_forest(), raw),
    }
    results = []
    for fit, valid, info in grouped_folds(y, train.group_id, training_id(train)):
        subsets = [(seed, subsample(fit, train.group_id, small_rows, seed)) for seed in seeds]
        for seed, selected in [(None, fit), *subsets]:
            for name, (model, inputs) in models.items():
                estimator = clone(model).fit(inputs.iloc[selected], y.iloc[selected])
                predicted = estimator.predict(inputs.iloc[valid])
                results.append({
                    **info, "name": name, "size": "full" if seed is None else "small",
                    "sampling_seed": seed, "n_train": len(selected),
                    "train_groups": train.group_id.iloc[selected].nunique(),
                    **score_predictions(y.iloc[valid], predicted),
                })
    return pd.DataFrame(results).astype({"sampling_seed": "Int64"})


def summarize(details):
    # Trung bình các lần lấy mẫu trong từng fold trước khi gộp 5 fold.
    values = ["n_train", *METRICS]
    per_fold = details.groupby(["name", "size", "fold", "split_id"])[values].mean()
    return per_fold.groupby(level=["name", "size"]).mean().reset_index()


if __name__ == "__main__":
    frame = pd.read_csv(V2_DATA, dtype={"listing_id": "string"})
    results = run_study(frame)
    summary = summarize(results)
    output = V2_CV_DIR.parent
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "sample_size_folds.csv", index=False)
    summary.to_csv(output / "sample_size.csv", index=False)
    print(summary.to_string(index=False))
