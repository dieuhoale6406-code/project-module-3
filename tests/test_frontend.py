"""Kiểm tra luồng gửi form qua Streamlit: giá dự đoán, khoảng giá, biểu đồ SHAP và xử lý lỗi."""
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


def _mock_health():
    health = Mock()
    health.json.return_value = {"status": "ok", "model_loaded": True}
    return health


def test_predict_timeout_is_shown_in_form(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health()))
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.Timeout("timeout")))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.error


def test_predict_displays_feature_contributions(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health()))
    prediction = Mock()
    prediction.json.return_value = {
        "prediction": 450_000_000,
        "confidence": None,
        "top_features": [{"feature": "km", "contribution": -0.12}],
    }
    monkeypatch.setattr(requests, "post", Mock(return_value=prediction))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.metric[0].value == "450 triệu VND"


def test_predict_displays_price_interval_and_chart(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health()))
    prediction = Mock()
    prediction.json.return_value = {
        "prediction": 450_000_000,
        "confidence": {
            "low": 405_000_000,
            "high": 495_000_000,
            "margin_pct": 0.1,
            "method": "mape",
        },
        "top_features": [
            {"feature": "car_age", "contribution": -0.15},
            {"feature": "model", "contribution": 0.12},
            {"feature": "km", "contribution": -0.08},
            {"feature": "origin", "contribution": 0.06},
            {"feature": "city", "contribution": 0.03},
        ],
    }
    monkeypatch.setattr(requests, "post", Mock(return_value=prediction))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.metric[0].value == "450 triệu VND"
    assert any("405 – 495 triệu" in m.value and "±10.0%" in m.value for m in page.markdown)


def test_predict_shows_info_when_top_features_empty(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health()))
    prediction = Mock()
    prediction.json.return_value = {
        "prediction": 520_000_000,
        "confidence": {
            "low": 442_000_000,
            "high": 598_000_000,
            "margin_pct": 0.15,
            "method": "default_mape",
        },
        "top_features": [],
    }
    monkeypatch.setattr(requests, "post", Mock(return_value=prediction))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.metric[0].value == "520 triệu VND"
    assert any("442 – 598 triệu" in m.value for m in page.markdown)
    assert page.info
