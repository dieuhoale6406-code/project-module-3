"""Unit tests cho parser trang danh sách và chi tiết Muaban (chạy offline trên fixture HTML)."""
from pathlib import Path

from data.collection.crawl_muaban import parse_detail_page, parse_listing_page

FIXTURES = Path(__file__).parent / "fixtures"
LISTING_FIXTURE = FIXTURES / "muaban_listing_sample.html"
DETAIL_FIXTURE = FIXTURES / "muaban_detail_sample.html"


def test_parse_listing_page_extracts_all_cars():
    rows = parse_listing_page(LISTING_FIXTURE.read_text(encoding="utf-8"))
    assert len(rows) == 3


def test_parse_listing_page_core_fields():
    rows = parse_listing_page(LISTING_FIXTURE.read_text(encoding="utf-8"))
    first = rows[0]
    assert first["listing_id"] == "71386305"
    assert first["url"] == (
        "https://muaban.net/o-to/ban-o-to-honda-city-quan-binh-thuy-can-tho/"
        "honda-city-rs-2022-1-5-cvt-31000-km-bac-id71386305"
    )
    assert first["title"] == "Honda City RS 2022 1.5 CVT 31000 km Bạc"
    assert first["price_vnd"] == 395_000_000
    assert first["city"] == "Cần Thơ"
    assert rows[1]["city"] == "TP.HCM"
    assert rows[2]["city"] == "Hà Nội"
    # Không được lưu thông tin cá nhân người bán
    for forbidden in ("seller", "phone", "phone_display", "contact_name", "address"):
        assert forbidden not in first


def test_parse_detail_page_extracts_specs():
    detail = parse_detail_page(DETAIL_FIXTURE.read_text(encoding="utf-8"))
    assert detail == {
        "brand": "Honda",
        "model": "City",
        "year": 2022,
        "km": 31_000,
        "transmission": "Số tự động",
        "fuel": "Xăng",
        "body_type": "Sedan",
        "seats": 5,
    }


def test_parse_listing_page_empty_html():
    assert parse_listing_page("<html><body></body></html>") == []


def test_parse_detail_page_empty_html():
    assert parse_detail_page("<html><body></body></html>") == {}
