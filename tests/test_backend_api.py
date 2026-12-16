"""Test cho Backend FastAPI: /health, /predict, DummyRegressor tạm, khoảng giá confidence và SHAP."""
import json

import joblib
import pandas as pd
from fastapi.testclient import TestClient

import backend.main as main
from backend.create_dummy_model import build_dummy_model

SAMPLE = {
    "brand": "toyota", "model": "Vios", "year": 2019, "km": 60000,
    "origin": "Lắp ráp trong nước", "transmission": "Số tự động",
    "fuel": "xăng", "engine_l": 1.5, "seats": 5, "city": "Đà Nẵng",
}


class _ConstantModel:
    """Model giả: luôn dự đoán 450 triệu, đủ để test luồng API mà không cần train."""

    def predict(self, X: pd.DataFrame):
        return [450_000_000.0] * len(X)


class _QuantileModel(_ConstantModel):
    """Model giả hỗ trợ dự đoán khoảng giá theo quantile."""

    def predict_quantiles(self, X: pd.DataFrame):
        return 410_000_000.0, 490_000_000.0


def test_health_without_model(monkeypatch):
    monkeypatch.setattr(main, "MODEL", None)
    r = TestClient(main.app).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": False}


def test_health_and_predict_with_dummy_model():
    """Mặc định backend nạp được dummy_model.joblib và trả về giá + khoảng giá hợp lệ."""
    client = TestClient(main.app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model_loaded": True}

    resp = client.post("/predict", json=SAMPLE)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] > 0
    assert body["confidence"]["low"] <= body["prediction"] <= body["confidence"]["high"]
    assert isinstance(body["top_features"], list)


def test_predict_returns_503_when_model_missing(monkeypatch):
    monkeypatch.setattr(main, "MODEL", None)
    r = TestClient(main.app).post("/predict", json=SAMPLE)
    assert r.status_code == 503


def test_predict_rejects_invalid_input(monkeypatch):
    monkeypatch.setattr(main, "MODEL", _ConstantModel())
    r = TestClient(main.app).post("/predict", json={**SAMPLE, "year": 1800})
    assert r.status_code == 422


def test_predict_with_model(monkeypatch):
    monkeypatch.setattr(main, "MODEL", _ConstantModel())
    monkeypatch.setattr(main, "MODEL_MAPE", 0.10)
    monkeypatch.setattr(main, "MAPE_METHOD", "mape")
    r = TestClient(main.app).post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == 450_000_000.0
    assert body["confidence"] == {
        "low": 405_000_000.0,
        "high": 495_000_000.0,
        "margin_pct": 0.1,
        "method": "mape",
    }
    assert "top_features" in body


def test_predict_with_quantile_model(monkeypatch):
    monkeypatch.setattr(main, "MODEL", _QuantileModel())
    r = TestClient(main.app).post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["confidence"] == {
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


def test_load_mape_from_json_and_csv(tmp_path):
    metrics_json = tmp_path / "test_metrics.json"
    cv_csv = tmp_path / "cv_results.csv"

    # Chưa có file nào -> fallback default_mape
    mape, method = main.load_mape(metrics_json, cv_csv, default_mape=0.15)
    assert mape == 0.15 and method == "default_mape"

    # Có cv_results.csv (dạng %) -> lấy MAPE nhỏ nhất và đổi sang thập phân
    pd.DataFrame({"model": ["ridge", "lgbm"], "cv_mape": [18.0, 12.5]}).to_csv(cv_csv, index=False)
    mape, method = main.load_mape(metrics_json, cv_csv)
    assert mape == 0.125 and method == "mape"

    # Có test_metrics.json -> ưu tiên hơn cv_results.csv
    metrics_json.write_text(json.dumps({"mape": 0.11, "r2": 0.88}), encoding="utf-8")
    mape, method = main.load_mape(metrics_json, cv_csv)
    assert mape == 0.11 and method == "mape"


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


def test_predict_rejects_blank_required_label(monkeypatch):
    monkeypatch.setattr(main, "MODEL", _ConstantModel())
    r = TestClient(main.app).post("/predict", json={**SAMPLE, "model": "   "})
    assert r.status_code == 422
