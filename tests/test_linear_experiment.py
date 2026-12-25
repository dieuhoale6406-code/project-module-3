"""So sánh tuyến tính trên train và kiểm tra dự đoán từ dữ liệu API."""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

import backend.main as api
from src import evaluate as cv
from src.car_inputs import car_features
from src.linear_experiment import build_linear_pipeline, run_experiment
from src.splitting import split_by_car


def listings():
    return pd.DataFrame({
        "group_id": [f"g{i // 2}" for i in range(40)],
        "year": [2019 + i % 3 for i in range(40)], "crawled_at": "2025-12-09",
        "brand": "toyota", "model": ["vios", "camry"] * 20, "km": 50000,
        "price_vnd": [200e6, 400e6] * 20, "new_price_vnd": 1, "fuel": "xăng",
        "transmission": "tự động", "origin": "trong nước", "body_type": "sedan",
        "engine_l": None, "seats": 5,
    })


def test_negative_count_covers_each_validation_row_once(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "CV_DIR", tmp_path)
    x = listings()
    scores = cv.evaluate(DummyRegressor(strategy="constant", constant=-10), x[["km"]],
                         x.price_vnd, x.group_id, name="negative", save=False, count_negative=True)
    assert scores.negative_count.item() == 40
    assert not list(tmp_path.iterdir())


def test_age_zero_uses_one_year_for_annual_km():
    x = listings().iloc[:3].assign(year=[2025, 2023, 2020], km=[3000, 20000, None])
    out = car_features(x, annual_km=True)
    assert out.km_per_year.iloc[:2].tolist() == [3000, 10000]
    assert np.isnan(out.km_per_year.iloc[2])


def test_cv_uses_only_train_and_preserves_baselines(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "CV_DIR", tmp_path)
    frame = listings()
    train, holdout = split_by_car(frame)
    results = run_experiment(frame)
    assert results.name.tolist() == [
        "linear_regression", "linear_specs", "linear_specs_log", "linear_specs_log_annual",
    ]
    assert results.negative_count.eq(0).all()
    assert results.loc[0, "mape_mean"] > 1
    assert results.loc[1:, "mape_mean"].max() < .01
    assert np.isfinite(results.drop(columns="name")).all().all()
    frame.loc[holdout.index, "price_vnd"] = -1
    frame.loc[holdout.index, "crawled_at"] = "bad"
    frame["new_price_vnd"] = frame.price_vnd
    pd.testing.assert_frame_equal(run_experiment(frame), results)
    assert not list(tmp_path.iterdir())
    frame.loc[train.index[0], "crawled_at"] = "bad"
    with pytest.raises(ValueError):
        run_experiment(frame)


def test_pipeline_round_trip_predicts_api_rows_and_unknown_models(tmp_path, monkeypatch):
    data = listings()
    model = build_linear_pipeline(log_price=True).fit(data.drop(columns="price_vnd"), data.price_vnd)
    path = tmp_path / "pipeline.joblib"
    joblib.dump(model, path)
    monkeypatch.setattr(api, "MODEL", joblib.load(path))
    client = TestClient(api.app)
    payload = dict(brand="Toyota", model="Vios", year=2019, fuel="Xăng", km=50000,
                   transmission="Số tự động", origin="Lắp ráp trong nước")
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == pytest.approx(200e6, rel=1e-4)
    unseen = client.post("/predict", json={**payload, "brand": "New", "model": "X"})
    assert 190e6 < unseen.json()["prediction"] < 410e6
