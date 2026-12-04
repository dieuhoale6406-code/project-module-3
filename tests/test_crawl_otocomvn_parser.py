"""Offline parser tests for Oto.com.vn listing and detail fixtures."""
from pathlib import Path

from data.collection.crawl_otocomvn import (
    extract_engine_l,
    parse_detail_page,
    parse_listing_page,
)

FIXTURES = Path(__file__).parent / "fixtures"
LISTING_FIXTURE = FIXTURES / "otocomvn_listing_sample.html"
DETAIL_FIXTURE = FIXTURES / "otocomvn_detail_sample.html"


def test_listing_fixture_contains_one_vehicle_and_no_seller_contact():
    html = LISTING_FIXTURE.read_text(encoding="utf-8")
    rows = parse_listing_page(html)

    assert len(rows) == 1
    assert rows[0]["listing_id"] == "23441021"
    assert rows[0]["brand"] == "Lexus"
    assert rows[0]["model"] == "LX 570"
    assert rows[0]["year"] == 2016
    assert rows[0]["price_vnd"] == 4_450_000_000
    assert rows[0]["km"] == 120_000
    assert rows[0]["fuel"] == "Xăng"
    assert rows[0]["transmission"] == "Số tự động"
    assert rows[0]["url"].endswith("aidxc23441021")
    assert "seller-info" not in html
    assert "seller-phone" not in html
    assert "0965196999" not in html


def test_detail_fixture_extracts_vehicle_specs_without_seller_data():
    html = DETAIL_FIXTURE.read_text(encoding="utf-8")
    assert parse_detail_page(html) == {
        "year": 2016,
        "fuel": "Xăng",
        "body_type": "SUV",
        "km": 120_000,
        "transmission": "Số tự động",
        "origin": "Nhập khẩu",
        "city": "Phú Thọ",
    }
    assert "seller" not in html.lower()
    assert "phone" not in html.lower()


def test_extract_engine_size_from_vehicle_title():
    assert extract_engine_l("2022 - Toyota Rush 1.5 AT - Bản cao cấp") == 1.5
    assert extract_engine_l("Toyota Corolla Cross 1,8V") == 1.8
    assert extract_engine_l("2020 - Toyota Vios G - xe đẹp") is None
