import numpy as np
import pandas as pd
import pytest

from src import baseline, evaluate
from src.splitting import split_by_car


def listings():
    return pd.DataFrame({
        "group_id": [f"g{i // 2}" for i in range(40)],
        "brand": [f"brand-{i // 2}" for i in range(40)],
        "year": [2010 + i % 10 for i in range(40)],
        "crawled_at": ["2026-12-09"] * 40,
        "km": [np.nan if i % 3 == 0 else 10000 * i for i in range(40)],
        "price_vnd": [200_000_000 + i * 1_000_000 for i in range(40)],
        "listing_id": range(40),
        "title": ["Giá 300 triệu"] * 40,
        "new_price_vnd": [np.nan] * 40,
    })


def test_only_three_features_and_age_uses_observation_year():
    frame = listings()
    frame.loc[0, "crawled_at"] = "2025-12-01"
    X = baseline.baseline_features(frame)
    assert list(X) == ["car_age", "km", "brand"]
    assert X.car_age.iloc[:2].tolist() == [15, 15]
    assert X.km.isna().any()  # impute in each fold


def test_holdout_does_not_affect_scores_and_outputs_are_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "CV_DIR", tmp_path)
    frame = listings()
    train, test = split_by_car(frame)
    scores = baseline.run_baselines(frame)
    assert list(scores.name) == ["dummy_median", "linear_regression"]
    assert np.isfinite(scores.drop(columns="name").to_numpy()).all()
    for name in scores.name:
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / f"{name}.csv"),
            scores[scores.name == name].reset_index(drop=True),
        )
    frame.loc[test.index, "price_vnd"] = 20_000_000_000
    frame.loc[test.index, "crawled_at"] = "invalid"
    pd.testing.assert_frame_equal(scores, baseline.run_baselines(frame))
    frame.loc[train.index[0], "crawled_at"] = "invalid"
    with pytest.raises(ValueError):
        baseline.run_baselines(frame)
