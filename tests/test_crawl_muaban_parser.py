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


def test_posted_at_uses_publish_time_in_vietnam_and_keeps_model_year():
    stamp = '"publish_at": "2026-12-24T00:00:02.136688+07:00", "created_at": "2026-12-18",'
    listing = LISTING_FIXTURE.read_text(encoding="utf-8").replace('"id": 71386305', stamp + '"id": 71386305')
    detail = DETAIL_FIXTURE.read_text(encoding="utf-8").replace('"id": 71386305', stamp + '"id": 71386305')
    assert parse_listing_page(listing)[0]["posted_at"] == "2026-12-24"
    specs = parse_detail_page(detail)
    assert specs["posted_at"] == "2026-12-24"
    assert specs["year"] == 2022


def test_missing_publication_does_not_use_other_dates_or_overwrite_listing():
    sample = DETAIL_FIXTURE.read_text(encoding="utf-8")
    detail = sample.replace('"parameters":', '"publish_display":"1 giờ trước", "service_start":"2026-12-18", "updated":"2026-12-20", "parameters":')
    assert "posted_at" not in parse_detail_page(detail)


def test_stop_at_detail_access_denial(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from data.collection import crawl_muaban

    calls = []

    def fake_get(url, delay):
        calls.append(url)
        if len(calls) == 1:
            return SimpleNamespace(status_code=200, text=LISTING_FIXTURE.read_text(encoding="utf-8"))
        return SimpleNamespace(status_code=429, text="")

    monkeypatch.setattr(crawl_muaban, "polite_get", fake_get)
    monkeypatch.setattr(crawl_muaban.time, "sleep", lambda _: None)
    assert crawl_muaban.crawl(2, tmp_path / "denied.csv") == 0
    assert len(calls) == 2


def test_crawl_retries_on_network_drop(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import requests
    from data.collection import crawl_muaban

    listing_html = LISTING_FIXTURE.read_text(encoding="utf-8")
    detail_html = DETAIL_FIXTURE.read_text(encoding="utf-8")
    calls = {"count": 0}
    sleeps: list[float] = []

    def fake_polite_get(url, delay=(1.5, 3.0)):
        calls["count"] += 1
        if calls["count"] in (1, 3):
            raise requests.ConnectionError("network down")
        text = listing_html if "o-to?page=" in url else detail_html
        return SimpleNamespace(status_code=200, text=text)

    monkeypatch.setattr(crawl_muaban, "polite_get", fake_polite_get)
    monkeypatch.setattr(crawl_muaban.time, "sleep", lambda s: sleeps.append(s))

    out_csv = tmp_path / "muaban_test.csv"
    added = crawl_muaban.crawl(pages=1, out=out_csv, delay=(0.0, 0.0))

    assert added == 3
    assert len(sleeps) == 2
    assert all(5.0 <= s <= 10.0 for s in sleeps)


def test_parse_listing_page_skips_trucks_and_buses_keeps_pickups():
    import json

    items = [
        {"id": 1, "url": "/o-to/1", "title": "Tải Mitsubishi FUSO 1T9 thùng inox kín đời 2018", "category_name": "Bán Xe tải, đầu kéo…", "price": 300_000_000},
        {"id": 2, "url": "/o-to/2", "title": "Cần bán xe Hyundai County Đồng Vàng 2010", "category_name": "Bán Ô tô", "price": 250_000_000},
        {"id": 3, "url": "/o-to/3", "title": "Ford Ranger Wildtrak bán tải 2021", "category_name": "Bán Ô tô Ranger", "price": 550_000_000},
    ]
    html = f'<script id="__NEXT_DATA__" type="application/json">{json.dumps({"props": {"pageProps": {"classified": {"items": items}}}})}</script>'
    rows = parse_listing_page(html)
    assert [r["listing_id"] for r in rows] == ["3"]


def test_crawl_skips_over_9_seats_from_detail(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from data.collection import crawl_muaban

    items = [
        {"id": 10, "url": "/o-to/10", "title": "Ford 16 chỗ đời 2019", "category_name": "Bán Ô tô", "price": 450_000_000},
        {"id": 11, "url": "/o-to/11", "title": "Toyota Vios 2021", "category_name": "Bán Ô tô Vios", "price": 420_000_000},
    ]
    listing_html = f'<script id="__NEXT_DATA__" type="application/json">{json.dumps({"props": {"pageProps": {"classified": {"items": items}}}})}</script>'
    detail_16 = f'<script id="__NEXT_DATA__" type="application/json">{json.dumps({"props": {"pageProps": {"classified": {"parameters": [{"label": "Số chỗ", "value": "16"}, {"label": "Hãng xe", "value": "Ford"}]}}}})}</script>'
    detail_5 = DETAIL_FIXTURE.read_text(encoding="utf-8")

    def fake_polite_get(url, delay=(1.5, 3.0)):
        if "o-to?page=" in url:
            return SimpleNamespace(status_code=200, text=listing_html)
        if url.endswith("/10"):
            return SimpleNamespace(status_code=200, text=detail_16)
        return SimpleNamespace(status_code=200, text=detail_5)

    monkeypatch.setattr(crawl_muaban, "polite_get", fake_polite_get)
    out_csv = tmp_path / "muaban_cars_only.csv"
    added = crawl_muaban.crawl(pages=1, out=out_csv, delay=(0.0, 0.0))
    assert added == 1


def test_crawl_stops_retrying_http_500_after_max_retries(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from data.collection import crawl_muaban

    listing_html = LISTING_FIXTURE.read_text(encoding="utf-8")
    detail_html = DETAIL_FIXTURE.read_text(encoding="utf-8")
    sleeps: list[float] = []

    def fake_polite_get(url, delay=(1.5, 3.0)):
        if "o-to?page=" in url:
            return SimpleNamespace(status_code=200, text=listing_html)
        if "71386305" in url:
            return SimpleNamespace(status_code=500, text="server error")
        return SimpleNamespace(status_code=200, text=detail_html)

    monkeypatch.setattr(crawl_muaban, "polite_get", fake_polite_get)
    monkeypatch.setattr(crawl_muaban.time, "sleep", lambda s: sleeps.append(s))

    out_csv = tmp_path / "muaban_http500.csv"
    added = crawl_muaban.crawl(pages=1, out=out_csv, delay=(0.0, 0.0))
    assert added == 3
    assert len(sleeps) == 4


def test_crawl_raises_on_missing_schema_when_empty(tmp_path, monkeypatch):
    import pytest
    from types import SimpleNamespace
    from data.collection import crawl_muaban

    def fake_polite_get(url, delay=(1.5, 3.0)):
        return SimpleNamespace(status_code=200, text="<html><body>Blocked</body></html>")

    monkeypatch.setattr(crawl_muaban, "polite_get", fake_polite_get)
    with pytest.raises(ValueError, match="__NEXT_DATA__"):
        crawl_muaban.crawl(pages=1, out=tmp_path / "blocked.csv", delay=(0.0, 0.0))


def test_parse_detail_page_extracts_origin():
    import json

    html = f'<script id="__NEXT_DATA__" type="application/json">{json.dumps({"props": {"pageProps": {"classified": {"parameters": [{"label": "Xuất xứ", "value": "Trong nước"}]}}}})}</script>'
    assert parse_detail_page(html) == {"origin": "Trong nước"}


def test_crawl_stops_retrying_connection_error_after_max_retries(tmp_path, monkeypatch):
    import requests
    from types import SimpleNamespace
    from data.collection import crawl_muaban

    listing_html = LISTING_FIXTURE.read_text(encoding="utf-8")
    detail_html = DETAIL_FIXTURE.read_text(encoding="utf-8")
    sleeps: list[float] = []

    def fake_polite_get(url, delay=(1.5, 3.0)):
        if "o-to?page=" in url:
            return SimpleNamespace(status_code=200, text=listing_html)
        if "71386305" in url:
            raise requests.ConnectionError("persistent network error")
        return SimpleNamespace(status_code=200, text=detail_html)

    monkeypatch.setattr(crawl_muaban, "polite_get", fake_polite_get)
    monkeypatch.setattr(crawl_muaban.time, "sleep", lambda s: sleeps.append(s))

    out_csv = tmp_path / "muaban_conn_err.csv"
    added = crawl_muaban.crawl(pages=1, out=out_csv, delay=(0.0, 0.0))
    assert added == 2
    assert len(sleeps) == 4


def test_crawl_stops_at_target(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from data.collection import crawl_muaban

    listing_html = LISTING_FIXTURE.read_text(encoding="utf-8")
    detail_html = DETAIL_FIXTURE.read_text(encoding="utf-8")

    def fake_polite_get(url, delay=(1.5, 3.0)):
        if "o-to?page=" in url:
            return SimpleNamespace(status_code=200, text=listing_html)
        return SimpleNamespace(status_code=200, text=detail_html)

    monkeypatch.setattr(crawl_muaban, "polite_get", fake_polite_get)
    out_csv = tmp_path / "muaban_target.csv"
    added = crawl_muaban.crawl(pages=5, out=out_csv, delay=(0.0, 0.0), target=2)
    assert added == 2
