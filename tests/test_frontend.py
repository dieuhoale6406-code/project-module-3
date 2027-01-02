"""Kiểm tra 3 tab Streamlit: miền nhập liệu, bỏ trống xuất xứ/tỉnh thành, cảnh báo dummy model,
thông báo lỗi thân thiện, 4 nguồn dữ liệu, tuổi xe theo năm crawl và đọc results/cv/*.csv."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


def _load_app_helpers():
    spec = spec_from_file_location("frontend_app_mod", APP)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mock_health(model_loaded: bool = True, *, is_dummy: bool = False):
    health = Mock()
    health.json.return_value = {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_source": ("dummy_model" if is_dummy else "best_model") if model_loaded else None,
        "is_dummy": is_dummy,
    }
    return health


def _mock_prediction_response(body: dict, status_code: int = 200):
    resp = Mock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.json.return_value = body
    return resp


def test_predict_timeout_is_shown_in_form(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health(True)))
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.Timeout("timeout")))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.error


def test_model_not_loaded_shows_info_instead_of_error(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health(False)))
    post_mock = Mock()
    monkeypatch.setattr(requests, "post", post_mock)
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert not page.error
    assert page.info
    post_mock.assert_not_called()


def test_dummy_model_displays_warning_banner_and_4_sources(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health(True, is_dummy=True)))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not page.exception
    assert any("DummyRegressor" in w.value for w in page.warning)
    assert any("4 trang rao bán" in m.value for m in page.markdown)


def test_optional_origin_and_city_can_be_blank(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health(True)))
    post_mock = Mock(
        return_value=_mock_prediction_response(
            {"prediction": 450_000_000, "confidence": None, "top_features": []}
        )
    )
    monkeypatch.setattr(requests, "post", post_mock)
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    sent_payload = post_mock.call_args.kwargs["json"]
    assert sent_payload["origin"] is None
    assert sent_payload["city"] is None


def test_blank_required_brand_shows_friendly_warning_without_calling_api(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health(True)))
    post_mock = Mock()
    monkeypatch.setattr(requests, "post", post_mock)
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.text_input[0].set_value("   ")
    page.button[0].click().run()
    assert not page.exception
    assert any("Hãng" in w.value and "Dòng xe" in w.value for w in page.warning)
    post_mock.assert_not_called()


def test_http_422_validation_error_shows_friendly_vietnamese_message(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health(True)))
    err_body = {
        "detail": [
            {
                "type": "less_than_equal",
                "loc": ["body", "seats"],
                "msg": "Input should be less than or equal to 9",
                "ctx": {"le": 9},
            },
            {
                "type": "value_error",
                "loc": ["body", "year"],
                "msg": "Value error, Năm sản xuất không được vượt quá năm hiện tại.",
            },
        ]
    }
    monkeypatch.setattr(requests, "post", Mock(return_value=_mock_prediction_response(err_body, 422)))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.error
    msg = page.error[0].value
    assert "Số chỗ" in msg and "không được vượt quá 9" in msg
    assert "Năm sản xuất" in msg
    assert '"loc"' not in msg


def test_predict_displays_feature_contributions(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health(True)))
    prediction = _mock_prediction_response(
        {
            "prediction": 450_000_000,
            "confidence": None,
            "top_features": [{"feature": "km", "contribution": -0.12}],
        }
    )
    monkeypatch.setattr(requests, "post", Mock(return_value=prediction))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.metric[0].value == "450 triệu VND"


def test_predict_displays_price_interval_and_chart(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(return_value=_mock_health(True)))
    prediction = _mock_prediction_response(
        {
            "prediction": 450_000_000,
            "confidence": {
                "low": 405_000_000,
                "high": 495_000_000,
                "margin_pct": 0.1,
                "method": "cv_mape",
            },
            "top_features": [
                {"feature": "car_age", "contribution": -0.15},
                {"feature": "model", "contribution": 0.12},
                {"feature": "km", "contribution": -0.08},
                {"feature": "origin", "contribution": 0.06},
                {"feature": "city", "contribution": 0.03},
            ],
        }
    )
    monkeypatch.setattr(requests, "post", Mock(return_value=prediction))
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.metric[0].value == "450 triệu VND"
    assert any("405 – 495 triệu" in m.value and "±10.0%" in m.value for m in page.markdown)


def test_age_median_uses_crawl_year_and_cv_loader_reads_mape_mean():
    mod = _load_app_helpers()
    sample_df = pd.DataFrame(
        {
            "year": [2019, 2021, 2023],
            "price_vnd": [420_000_000, 560_000_000, 400_000_000],
            "crawled_at": ["2024-06-15", "2024-06-15", "2022-01-01"],
        }
    )
    age_table = mod.compute_age_median_table(sample_df)
    # 2024 - 2019 = 5; 2024 - 2021 = 3; dòng year=2023 > crawled_at=2022 bị loại (car_age < 0)
    assert age_table["car_age"].tolist() == [3, 5]
    assert age_table["price_m"].tolist() == [560.0, 420.0]

    cv_df = mod.load_cv_directory_cached(str(APP.parents[1] / "results" / "cv"))
    assert cv_df is not None and not cv_df.empty
    assert "mape_mean" in cv_df.columns
    assert cv_df["mape_mean"].is_monotonic_increasing
