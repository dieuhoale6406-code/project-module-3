"""Kiểm tra một lần gửi form qua Streamlit với phản hồi HTTP có kiểm soát."""
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


def test_predict_timeout_is_shown_in_form(monkeypatch):
    health = Mock()
    health.json.return_value = {"status": "ok", "model_loaded": True}
    monkeypatch.setattr(requests, "get", Mock(return_value=health))
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.Timeout("timeout")))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.error


def test_predict_displays_feature_contributions(monkeypatch):
    health = Mock()
    health.json.return_value = {"status": "ok", "model_loaded": True}
    monkeypatch.setattr(requests, "get", Mock(return_value=health))
    prediction = Mock()
    prediction.json.return_value = {
        "prediction": 450_000_000, "confidence": None,
        "top_features": [{"feature": "km", "contribution": -0.12}],
    }
    monkeypatch.setattr(requests, "post", Mock(return_value=prediction))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.metric[0].value == "450 triệu VND"
