"""Test cho Backend FastAPI: /health, /predict, miền dữ liệu, phân biệt dummy/best_model,
đọc mape_mean từ results/cv/, và đối chiếu kết quả dự đoán giữa API với sklearn Pipeline."""
from datetime import date
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import backend.main as main
from backend.create_dummy_model import build_dummy_model
from src.car_inputs import CAR_COLUMNS
from src.linear_experiment import build_linear_pipeline

SAMPLE = {
    "brand": "toyota",
    "model": "Vios",
    "year": 2019,
    "km": 60000,
    "origin": "Lắp ráp trong nước",
    "transmission": "Số tự động",
    "fuel": "xăng",
    "engine_l": 1.5,
    "seats": 5,
    "city": "Đà Nẵng",
}


class _ConstantModel:
    """Model giả lập mô hình thật (không phải DummyRegressor): luôn dự đoán 450 triệu."""

    def predict(self, X: pd.DataFrame):
        return [450_000_000.0] * len(X)


class _QuantileModel(_ConstantModel):
    """Model hỗ trợ dự đoán khoảng giá theo quantile."""

    def predict_quantiles(self, X: pd.DataFrame):
        return 410_000_000.0, 490_000_000.0


def test_health_without_model(monkeypatch):
    monkeypatch.setattr(main, "MODEL", None)
    r = TestClient(main.app).get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "model_loaded": False,
        "model_source": None,
        "is_dummy": False,
    }


def test_health_and_predict_distinguish_dummy_vs_real_model(monkeypatch):
    client = TestClient(main.app)

    # 1. DummyRegressor -> model_source="dummy_model", is_dummy=True
    monkeypatch.setattr(main, "MODEL", build_dummy_model())
    h_dummy = client.get("/health").json()
    assert h_dummy["model_loaded"] is True
    assert h_dummy["model_source"] == "dummy_model"
    assert h_dummy["is_dummy"] is True

    p_dummy = client.post("/predict", json=SAMPLE).json()
    assert p_dummy["model_source"] == "dummy_model"
    assert p_dummy["is_dummy"] is True
    assert p_dummy["prediction"] > 0

    # 2. Mô hình thật -> model_source="best_model", is_dummy=False
    monkeypatch.setattr(main, "MODEL", _ConstantModel())
    h_real = client.get("/health").json()
    assert h_real["model_loaded"] is True
    assert h_real["model_source"] == "best_model"
    assert h_real["is_dummy"] is False

    p_real = client.post("/predict", json=SAMPLE).json()
    assert p_real["model_source"] == "best_model"
    assert p_real["is_dummy"] is False


def test_predict_returns_503_when_model_missing(monkeypatch):
    monkeypatch.setattr(main, "MODEL", None)
    r = TestClient(main.app).post("/predict", json=SAMPLE)
    assert r.status_code == 503


@pytest.mark.parametrize(
    "invalid_patch",
    [
        {"year": 1800},
        {"year": 1989},
        {"year": date.today().year + 1},
        {"km": -1},
        {"km": 1_000_001},
        {"seats": 1},
        {"seats": 10},
        {"engine_l": -0.1},
        {"engine_l": 10.1},
        {"brand": "   "},
        {"model": ""},
        {"transmission": " "},
        {"fuel": ""},
    ],
)
def test_predict_rejects_invalid_inputs(monkeypatch, invalid_patch):
    monkeypatch.setattr(main, "MODEL", _ConstantModel())
    r = TestClient(main.app).post("/predict", json={**SAMPLE, **invalid_patch})
    assert r.status_code == 422


@pytest.mark.parametrize(
    "bad_price",
    [-50_000_000.0, 0.0, 49_999_999.0, 20_000_000_001.0, float("nan"), float("inf")],
)
def test_predict_rejects_out_of_range_output_prices(monkeypatch, bad_price):
    class BadOutputModel:
        def predict(self, X):
            return [bad_price]

    monkeypatch.setattr(main, "MODEL", BadOutputModel())
    r = TestClient(main.app).post("/predict", json=SAMPLE)
    assert r.status_code == 500
    assert "50 triệu" in r.json()["detail"]


@pytest.mark.parametrize("boundary_price", [50_000_000.0, 20_000_000_000.0])
def test_predict_accepts_boundary_output_prices(monkeypatch, boundary_price):
    class BoundaryModel:
        def predict(self, X):
            return [boundary_price]

    monkeypatch.setattr(main, "MODEL", BoundaryModel())
    r = TestClient(main.app).post("/predict", json=SAMPLE)
    assert r.status_code == 200
    assert r.json()["prediction"] == boundary_price


def test_predict_confidence_uses_cv_mape_and_demo_default_only_for_dummy(monkeypatch):
    client = TestClient(main.app)

    # Khi có MAPE từ CV -> tính khoảng giá ± MAPE
    monkeypatch.setattr(main, "MODEL", _ConstantModel())
    monkeypatch.setattr(main, "MODEL_MAPE", 0.10)
    monkeypatch.setattr(main, "MAPE_METHOD", "cv_mape")
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    assert r.json()["confidence"] == {
        "low": 405_000_000.0,
        "high": 495_000_000.0,
        "margin_pct": 0.1,
        "method": "cv_mape",
    }

    # Khi KHÔNG có file đánh giá: mô hình thật KHÔNG dùng ±15% mặc định -> confidence = None
    monkeypatch.setattr(main, "MODEL_MAPE", None)
    monkeypatch.setattr(main, "MAPE_METHOD", None)
    r_real_no_metrics = client.post("/predict", json=SAMPLE)
    assert r_real_no_metrics.status_code == 200
    assert r_real_no_metrics.json()["confidence"] is None

    # Khi KHÔNG có file đánh giá nhưng đang demo bằng DummyRegressor -> dùng ±15% (demo_default)
    monkeypatch.setattr(main, "MODEL", build_dummy_model())
    r_demo = client.post("/predict", json=SAMPLE)
    assert r_demo.status_code == 200
    conf = r_demo.json()["confidence"]
    assert conf is not None
    assert conf["margin_pct"] == 0.15
    assert conf["method"] == "demo_default"


def test_predict_with_quantile_model(monkeypatch):
    monkeypatch.setattr(main, "MODEL", _QuantileModel())
    r = TestClient(main.app).post("/predict", json=SAMPLE)
    assert r.status_code == 200
    assert r.json()["confidence"] == {
        "low": 410_000_000.0,
        "high": 490_000_000.0,
        "margin_pct": None,
        "method": "quantile",
    }


def test_load_model_from_file(tmp_path):
    path = tmp_path / "m.joblib"
    joblib.dump({"dummy": 1}, path)
    assert main.load_model(path) == {"dummy": 1}
    assert main.load_model(tmp_path / "missing.joblib") is None


def test_load_active_model_prefers_best_over_dummy(tmp_path):
    best_path = tmp_path / "best_model.joblib"
    dummy_path = tmp_path / "dummy_model.joblib"
    joblib.dump(build_dummy_model(), dummy_path)

    model, source = main.load_active_model(best_path, dummy_path)
    assert model is not None and source == "dummy_model"

    joblib.dump({"real": True}, best_path)
    model, source = main.load_active_model(best_path, dummy_path)
    assert model == {"real": True} and source == "best_model"


def test_load_mape_from_cv_dir_mape_mean_and_test_metrics(tmp_path):
    metrics_json = tmp_path / "test_metrics.json"
    cv_dir = tmp_path / "cv"
    cv_dir.mkdir()

    # Chưa có file nào -> trả (None, None), không tự gán 0.15
    assert main.load_mape(metrics_json, cv_dir) == (None, None)

    # Có thư mục results/cv/*.csv với cột mape_mean (tính theo %) -> chọn mô hình tốt nhất
    pd.DataFrame([{"name": "dummy_median", "mape_mean": 63.4}]).to_csv(
        cv_dir / "dummy_median.csv", index=False
    )
    pd.DataFrame([{"name": "linear_regression", "mape_mean": 56.8}]).to_csv(
        cv_dir / "linear_regression.csv", index=False
    )
    pd.DataFrame([{"name": "ridge", "mape_mean": 16.5}]).to_csv(
        cv_dir / "ridge.csv", index=False
    )
    mape, method = main.load_mape(metrics_json, cv_dir)
    assert mape == pytest.approx(0.165)
    assert method == "cv_mape"

    # Khi có results/test_metrics.json -> ưu tiên kết quả tập test cuối
    metrics_json.write_text(json.dumps({"mape_mean": 14.2, "r2": 0.88}), encoding="utf-8")
    mape, method = main.load_mape(metrics_json, cv_dir)
    assert mape == pytest.approx(0.142)
    assert method == "test_mape"


def test_predict_accepts_missing_optional_specs_and_passes_body_type(monkeypatch):
    class InputModel:
        def predict(self, X):
            assert X.loc[0, "body_type"] == "Sedan"
            assert X.loc[0, "brand"] == "toyota"
            assert X[["origin", "engine_l", "seats", "city"]].isna().all().all()
            return [450_000_000.0]

    monkeypatch.setattr(main, "MODEL", InputModel())
    car = {k: v for k, v in SAMPLE.items() if k not in {"origin", "engine_l", "seats", "city"}}
    r = TestClient(main.app).post("/predict", json={**car, "brand": " Toyota ", "body_type": "Sedan"})
    assert r.status_code == 200


def test_predict_clears_engine_l_for_electric_car(monkeypatch):
    class EvCheckModel:
        def predict(self, X):
            assert X.loc[0, "fuel"] == "điện"
            assert pd.isna(X.loc[0, "engine_l"])
            return [900_000_000.0]

    monkeypatch.setattr(main, "MODEL", EvCheckModel())
    r = TestClient(main.app).post("/predict", json={**SAMPLE, "fuel": "Điện", "engine_l": 2.0})
    assert r.status_code == 200


def test_predict_returns_top_features_when_explain_available(monkeypatch):
    monkeypatch.setattr(main, "MODEL", _ConstantModel())
    monkeypatch.setattr(
        main,
        "explain_one",
        lambda model, X, top_k=5: [
            {"feature": "car_age", "contribution": -0.12},
            {"feature": "brand_toyota", "contribution": 0.08},
        ],
    )
    r = TestClient(main.app).post("/predict", json=SAMPLE)
    assert r.status_code == 200
    assert r.json()["top_features"] == [
        {"feature": "car_age", "contribution": -0.12},
        {"feature": "brand_toyota", "contribution": 0.08},
    ]


def test_api_prediction_matches_sklearn_pipeline(monkeypatch, tmp_path):
    """Đối chiếu kết quả dự đoán qua API /predict khớp tuyệt đối với pipeline.predict trực tiếp."""
    merged_csv = Path(__file__).resolve().parents[1] / "data" / "processed" / "cars_merged.csv"
    df = pd.read_csv(merged_csv).head(300)
    X_train = df[CAR_COLUMNS].assign(crawled_at=df["crawled_at"])
    y_train = df["price_vnd"]

    pipeline = build_linear_pipeline(log_price=True, annual_km=True).fit(X_train, y_train)
    saved_path = tmp_path / "best_model.joblib"
    joblib.dump(pipeline, saved_path)

    loaded_model, source = main.load_active_model(saved_path, tmp_path / "missing_dummy.joblib")
    assert source == "best_model"
    monkeypatch.setattr(main, "MODEL", loaded_model)

    client = TestClient(main.app)
    test_payloads = [
        {**SAMPLE, "body_type": "Sedan"},
        {
            "brand": "mazda",
            "model": "CX-5",
            "year": 2021,
            "km": 35000,
            "origin": None,
            "transmission": "Số tự động",
            "fuel": "xăng",
            "engine_l": 2.0,
            "seats": 5,
            "city": None,
            "body_type": "SUV",
        },
        {
            "brand": "vinfast",
            "model": "VF8",
            "year": 2023,
            "km": 18000,
            "origin": "Lắp ráp trong nước",
            "transmission": "Số tự động",
            "fuel": "điện",
            "engine_l": None,
            "seats": 5,
            "city": "Hà Nội",
            "body_type": "SUV",
        },
    ]

    for payload in test_payloads:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_dummy"] is False
        assert body["model_source"] == "best_model"

        raw_df = pd.DataFrame(
            [{k: float("nan") if v is None else v for k, v in payload.items()}]
        )
        expected_price = float(loaded_model.predict(raw_df)[0])
        assert body["prediction"] == pytest.approx(expected_price, rel=1e-9)

    if main.MODEL_PATH.exists():
        official_model = joblib.load(main.MODEL_PATH)
        monkeypatch.setattr(main, "MODEL", official_model)
        resp = client.post("/predict", json=SAMPLE)
        assert resp.status_code == 200
        raw_df = pd.DataFrame([{k: float("nan") if v is None else v for k, v in SAMPLE.items()}])
        assert resp.json()["prediction"] == pytest.approx(float(official_model.predict(raw_df)[0]), rel=1e-9)
