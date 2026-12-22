"""Cùng một xe từ CSV và API phải có cùng đặc trưng."""
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from backend.main import app
from src import splitting
from src.car_inputs import build_car_preprocessor, car_features

CAR = dict(brand=" Toyota ", model="Vios", year=2019, km=60000, fuel="Xăng",
           origin="Lắp ráp trong nước", transmission="Số tự động", body_type="Sedan")


@pytest.mark.parametrize("bad", [{"seats": 10}, {"year": date.today().year + 1}, {"km": 1_000_001}])
def test_api_rejects_out_of_scope_cars(bad):
    assert TestClient(app).post("/predict", json={**CAR, **bad}).status_code == 422


def test_form_limits_match_scope(monkeypatch):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.Timeout()))
    page = AppTest.from_file(str(Path(__file__).parents[1] / "frontend/app.py")).run()
    bounds = {field.label: field.max for field in page.number_input}
    assert bounds["Năm sản xuất"] == date.today().year
    assert bounds["Số chỗ"] == 9
    assert bounds["Số km đã đi"] == 1_000_000


@pytest.mark.parametrize("value", [-1, 0, np.inf, np.nan, 49_999_999, 20_000_000_001])
def test_predict_never_returns_invalid_prices(monkeypatch, value):
    class InvalidPrice:
        def predict(self, X):
            return [value]

    monkeypatch.setattr("backend.main.MODEL", InvalidPrice())
    response = TestClient(app).post("/predict", json={**CAR, "km": 1_000_000, "seats": 9})
    assert response.status_code == 500
    assert "giá" in response.json()["detail"]


def test_unknown_origin_is_not_an_import():
    assert car_features(pd.DataFrame([CAR]).assign(origin="unknown")).origin.item() == "unknown"


@pytest.mark.parametrize("dtype", ["string", "object"])
def test_nullable_origin_keeps_missing_values_distinct_from_imports(dtype):
    origin = pd.Series([pd.NA, None, np.nan, "Nhập khẩu"], dtype=dtype)
    cars = pd.DataFrame([CAR] * 4).assign(origin=origin)
    assert car_features(cars).origin.tolist() == ["unknown"] * 3 + ["nhập khẩu"]


@pytest.mark.parametrize("column", ["fuel", "transmission", "origin", "body_type"])
def test_all_missing_nullable_strings_can_be_encoded(column):
    cars = pd.DataFrame([CAR] * 3)
    cars[column] = pd.Series([pd.NA, None, np.nan], dtype="string")
    assert car_features(cars)[column].tolist() == ["unknown"] * 3
    encoded = build_car_preprocessor().fit_transform(cars)
    assert np.isfinite(encoded.data).all()


def test_guard_rejects_one_car_in_both_partitions():
    with pytest.raises(ValueError, match="group_id"):
        splitting.check_group_split(pd.Series(["a", "b", "a"]), [0, 1], [2])


@pytest.mark.parametrize(("raw", "key"), [
    ("CX-5", "cx5"), ("Santa Fe", "santafe"), ("CR-V", "crv"), ("Vios", "vios"),
])
def test_train_and_api_use_same_labels_and_age(raw, key):
    api = pd.DataFrame([{**CAR, "model": raw}])
    data = api.assign(brand="toyota", model=key, fuel="xăng", transmission="tự động",
                      origin="trong nước", body_type="sedan", price_vnd=2, group_id="x",
                      new_price_vnd=5, crawled_at=f"{date.today().year}-03-01")
    features = car_features(api)
    pd.testing.assert_frame_equal(features, car_features(data))
    assert features.model.item() == key
    assert features.origin.item() == "trong nước"
    assert features.transmission.item() == "tự động"
    assert features.car_age.item() == date.today().year - 2019
    assert features[["engine_l", "seats"]].isna().all().all()


def test_age_uses_each_observation_and_rejects_future_or_missing_dates():
    x = pd.DataFrame([CAR, CAR]).assign(crawled_at=["2020-01-01", "2019-02-01"])
    assert car_features(x).car_age.tolist() == [1, 0]
    for bad in ("2018-01-01", None, "invalid"):
        with pytest.raises(ValueError):
            car_features(x.assign(crawled_at=bad))


def test_fold_medians_and_indicators_survive_unseen_missing_values():
    train = pd.DataFrame([CAR] * 3).assign(km=[10, 20, 40], seats=[5, 7, 7], fuel=["xăng", "dầu", "xăng"],
                                            engine_l=[1.5, 2., None], origin=None)
    valid = train.iloc[:1].assign(km=None, seats=None, engine_l=None, model="new")
    prep = build_car_preprocessor().fit(train)
    imputed = prep.transform(valid).toarray()[0]
    median = prep.transform(valid.assign(km=20, seats=7, engine_l=1.75)).toarray()[0]
    assert np.isfinite(imputed).all()
    # Cả ba giá trị bằng trung vị, chỉ các cờ thiếu khác nhau.
    assert np.count_nonzero(~np.isclose(imputed, median)) == 3
    assert not np.allclose(imputed, prep.transform(valid.assign(km=99999)).toarray()[0])


def test_empty_numeric_column_and_categorical_fallback():
    train = pd.DataFrame([CAR, CAR]).assign(origin=None, engine_l=None)
    assert car_features(train).origin.tolist() == ["unknown", "unknown"]
    encoded = build_car_preprocessor().fit(train).transform(train.iloc[:1].assign(brand="new"))
    assert np.isfinite(encoded.data).all()


def test_engine_size_is_missing_for_ev_even_when_supplied():
    assert car_features(pd.DataFrame([CAR]).assign(fuel="điện", engine_l=2)).engine_l.isna().all()
