"""Unit tests cho phần trang chi tiết của crawler Bonbanh (chạy offline, không gọi mạng)."""
from pathlib import Path

import pytest
import requests

from data.collection import crawl_bonbanh
from data.collection.crawl_bonbanh import merge_detail, parse_detail_page

FIXTURES = Path(__file__).parent / "fixtures"
DIESEL = (FIXTURES / "bonbanh_detail_diesel_sample.html").read_text(encoding="utf-8")
ELECTRIC = (FIXTURES / "bonbanh_detail_electric_sample.html").read_text(encoding="utf-8")
LISTING = (FIXTURES / "bonbanh_listing_sample.html").read_text(encoding="utf-8")


def test_parse_detail_page_reads_every_spec_row():
    assert parse_detail_page(DIESEL) == {
        "year": 2025,
        "km": 19_000,
        "origin": "Nhập khẩu",
        "body_type": "SUV",
        "transmission": "Số tự động",
        "fuel": "dầu",
        "engine_l": 2.0,
        "color": "trắng",
        "interior_color": "đen",
        "seats": 7,
        "doors": 5,
        "drivetrain": "4WD",
    }


def test_parse_detail_page_electric_car_has_no_engine_size():
    d = parse_detail_page(ELECTRIC)
    assert d["fuel"] == "điện"
    assert "engine_l" not in d
    assert d["drivetrain"] == "FWD"
    assert d["origin"] == "Lắp ráp trong nước"


def test_parse_detail_page_skips_blank_or_unknown_values():
    html = """<div id="mail_parent"><label>Kiểu dáng:</label><span class="inp">-</span></div>
              <div id="mail_parent"><label>Số chỗ ngồi:</label><span class="inp"></span></div>
              <div id="mail_parent"><label>Nhãn lạ:</label><span class="inp">abc</span></div>"""
    assert parse_detail_page(html) == {}
    assert parse_detail_page("<html></html>") == {}


def test_merge_detail_fills_gaps_and_prefers_detail_values():
    row = {"listing_id": "1", "fuel": None, "engine_l": None, "km": 10, "color": "đen"}
    merged = merge_detail(row, {"fuel": "hybrid", "engine_l": 1.5, "km": 12})
    assert merged == {"listing_id": "1", "fuel": "hybrid", "engine_l": 1.5, "km": 12, "color": "đen"}


class _Resp:
    def __init__(self, text: str, status: int = 200):
        self.text, self.status_code = text, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def _fake_get(detail_fails: bool):
    """Giả lập mạng: trang 1 là fixture danh sách, trang 2 rỗng, trang chi tiết là xe dầu."""
    def fake(url, **kwargs):
        if "page,1" in url:
            return _Resp(LISTING)
        if "page," in url:
            return _Resp("<html></html>")
        if detail_fails:
            raise requests.ConnectionError("mất mạng")
        return _Resp(DIESEL)
    return fake


@pytest.mark.parametrize("detail_fails", [False, True])
def test_crawl_visits_detail_pages_and_keeps_row_when_detail_fails(tmp_path, monkeypatch, detail_fails):
    import csv
    monkeypatch.setattr(crawl_bonbanh, "polite_get", _fake_get(detail_fails))
    out = tmp_path / "bonbanh_raw.csv"
    assert crawl_bonbanh.crawl(pages=3, out=out, delay=(0, 0)) == 3
    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    if detail_fails:
        assert rows[0]["body_type"] == "" and rows[0]["price_vnd"] == "699000000"
    else:
        assert rows[0]["body_type"] == "SUV" and rows[0]["drivetrain"] == "4WD"


def test_crawl_without_detail_does_not_request_detail_pages(tmp_path, monkeypatch):
    calls = []
    fake = _fake_get(False)
    monkeypatch.setattr(crawl_bonbanh, "polite_get", lambda url, **kw: calls.append(url) or fake(url))
    crawl_bonbanh.crawl(pages=1, out=tmp_path / "x.csv", delay=(0, 0), detail=False)
    assert calls == [crawl_bonbanh.BASE_URL.format(page=1)]


def test_rerun_skips_detail_requests_for_listings_already_saved(tmp_path, monkeypatch):
    out = tmp_path / "bonbanh_raw.csv"
    monkeypatch.setattr(crawl_bonbanh, "polite_get", _fake_get(False))
    crawl_bonbanh.crawl(pages=1, out=out, delay=(0, 0))
    calls = []
    fake = _fake_get(False)
    monkeypatch.setattr(crawl_bonbanh, "polite_get", lambda url, **kw: calls.append(url) or fake(url))
    assert crawl_bonbanh.crawl(pages=1, out=out, delay=(0, 0)) == 0
    assert calls == [crawl_bonbanh.BASE_URL.format(page=1)]
