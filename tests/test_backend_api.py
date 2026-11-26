"""Smoke test cho Backend FastAPI: /health và /predict (khi chưa có / đã có model)."""
import joblib
import pandas as pd
from fastapi.testclient import TestClient

import backend.main as main

SAMPLE = {
    "brand": "toyota", "model": "Vios", "year": 2019, "km": 60000,
    "origin": "Lắp ráp trong nước", "transmission": "Số tự động",
    "fuel": "xăng", "engine_l": 1.5, "seats": 5, "city": "Đà Nẵng",
}


class _ConstantModel:
    """Model giả: luôn dự đoán 450 triệu, đủ để test luồng API mà không cần train."""

    def predict(self, X: pd.DataFrame):
        return [450_000_000.0] * len(X)


def test_health_without_model(monkeypatch):
    monkeypatch.setattr(main, "MODEL", None)
    r = TestClient(main.app).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": False}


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
    r = TestClient(main.app).post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == 450_000_000.0
    assert "confidence" in body and "top_features" in body


def test_load_model_from_file(tmp_path):
    path = tmp_path / "m.joblib"
    joblib.dump({"dummy": 1}, path)
    assert main.load_model(path) == {"dummy": 1}
    assert main.load_model(tmp_path / "missing.joblib") is None
