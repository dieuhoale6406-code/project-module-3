"""Đối chiếu CV trên cùng tập train. Chạy bằng python -m src.compare_models."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline import run_baselines
from src.linear_experiment import run_v2_linears
from src.evaluate import V2_CV_DIR, V2_DATA, METRICS, grouped_folds, training_id
from src.splitting import split_by_car

BASELINES = ("dummy_median", "linear_regression_log")
CANDIDATES = ("ridge", "random_forest", "lightgbm")
NAMES = BASELINES + CANDIDATES
EXPERIMENTS = ("linear_regression", "linear_specs", "linear_specs_log")
SUMMARY = [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "std")]


def _read_result(directory: Path, name: str, expected: pd.DataFrame):
    summary = directory / f"{name}.csv"
    details = directory / "folds" / summary.name
    if not summary.exists() and not details.exists():
        return None
    try:
        row = pd.read_csv(summary)
        folds = pd.read_csv(details)
        if row.name.tolist() != [name] or not folds[expected.columns].equals(expected):
            raise ValueError("sai tên hoặc khác cách chia fold")
        values = folds[METRICS].to_numpy(dtype=float)
        means = row[SUMMARY].to_numpy(dtype=float)[0]
        calculated = np.column_stack((values.mean(axis=0), values.std(axis=0))).ravel()
        if not (np.isfinite(values).all() and np.isfinite(means).all()
                and np.allclose(calculated, means, rtol=1e-9, atol=1e-9)):
            raise ValueError("điểm tổng hợp không khớp với từng fold")
    except (FileNotFoundError, AttributeError, KeyError, ValueError) as error:
        raise ValueError(f"{name}: cần chạy lại evaluate trên train chung. {error}") from error
    return row[["name", *SUMMARY]]


def build_comparison(frame: pd.DataFrame, cv_dir: Path = V2_CV_DIR) -> pd.DataFrame:
    """Chấp nhận bảng tạm. Chỉ xếp hạng ba ứng viên khi đủ năm kết quả."""
    train, _ = split_by_car(frame)
    expected = pd.DataFrame(info for _, _, info in grouped_folds(
        train.price_vnd, train.group_id, training_id(train)))
    rows = [_read_result(cv_dir, name, expected) for name in NAMES + EXPERIMENTS]
    present = [row for row in rows if row is not None]
    table = pd.concat(present, ignore_index=True) if present else pd.DataFrame(columns=["name", *SUMMARY])
    table["candidate_rank"] = pd.Series(pd.NA, index=table.index, dtype="Int64")
    if set(NAMES).issubset(table.name):
        mask = table.name.isin(CANDIDATES)
        table.loc[mask, "candidate_rank"] = table.loc[mask, "mape_mean"].rank(method="min").astype(int)
    return table


def save_comparison(frame: pd.DataFrame, cv_dir: Path = V2_CV_DIR) -> pd.DataFrame:
    table = build_comparison(frame, cv_dir)
    cv_dir.parent.mkdir(exist_ok=True, parents=True)
    table.to_csv(cv_dir.parent / "cv_results.csv", index=False)
    missing = [name for name in NAMES if name not in table.name.values]
    if missing:
        print("Chưa xếp hạng. Còn thiếu", ", ".join(missing))
    return table


if __name__ == "__main__":
    from src.lightgbm import run_lightgbm
    from src.random_forest import run_random_forest

    data = pd.read_csv(V2_DATA, dtype={"listing_id": "string"})
    run_baselines(data, cv_dir=V2_CV_DIR)
    run_v2_linears(data)
    run_random_forest(data, cv_dir=V2_CV_DIR)
    run_lightgbm(data, cv_dir=V2_CV_DIR)
    print(save_comparison(data).to_string(index=False))
