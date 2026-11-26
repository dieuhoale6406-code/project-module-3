"""Unit tests cho parser trang danh sách Bonbanh (chạy offline trên fixture HTML)."""
from pathlib import Path

from data.collection.crawl_bonbanh import parse_description, parse_listing_page

FIXTURE = Path(__file__).parent / "fixtures" / "bonbanh_listing_sample.html"


def test_parse_listing_page_extracts_all_cars():
    rows = parse_listing_page(FIXTURE.read_text(encoding="utf-8"))
    assert len(rows) == 3


def test_parse_listing_page_core_fields():
    first = parse_listing_page(FIXTURE.read_text(encoding="utf-8"))[0]
    assert first["listing_id"] == "6535370"
    assert first["brand"] == "mercedes_benz"
    assert first["year"] == 2014
    assert first["price_vnd"] == 699_000_000
    assert first["city"] == "Hà Nội"
    assert first["title"] == "Mercedes Benz ML Class ML400 AMG 4Matic"
    # Không được lưu thông tin cá nhân người bán
    assert "seller" not in first and "phone" not in first


def test_parse_description_used_imported_petrol():
    d = parse_description("*Xe nhập khẩu, màu trắng, máy xăng 3.0 L, số tự động, 5 chỗ , đã đi 110,000 km ...")
    assert d == {
        "origin": "Nhập khẩu",
        "color": "trắng",
        "fuel": "xăng",
        "engine_l": 3.0,
        "transmission": "Số tự động",
        "seats": 5,
        "km": 110_000,
    }


def test_parse_description_electric_has_no_engine_size():
    d = parse_description("*Xe nhập khẩu, màu đen, xe điện , số tự động, 5 chỗ , đã đi 450 km ...")
    assert d["fuel"] == "điện"
    assert d["engine_l"] is None
    assert d["km"] == 450


def test_parse_description_domestic_assembly():
    d = parse_description("*Xe lắp ráp trong nước, màu đen, máy xăng 1.2 L, số tự động, 5 chỗ , đã đi 60,000 km ...")
    assert d["origin"] == "Lắp ráp trong nước"
    assert d["engine_l"] == 1.2


def test_missing_engine_or_odometer_does_not_drop_fuel_or_abort_page():
    d = parse_description("máy xăng, đã đi ... km")
    assert d["fuel"] == "xăng" and d["engine_l"] is None and d["km"] is None
    assert parse_description("máy dầu 2,2 L")["engine_l"] == 2.2
