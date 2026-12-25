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


def test_related_ad_cannot_provide_publication_date():
    for other in [
        '<script type="application/ld+json">{"@type":"Car","datePosted":"2025-07-15"}</script>',
        '<div class="box-info-detail"><li><label>Ngày đăng:</label> 15/07/2025</li></div>',
    ]:
        assert "posted_at" not in parse_detail_page(f'<div class="item-car">{other}</div>')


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


def test_posted_at_is_scoped_to_each_card_and_never_taken_from_image_or_title():
    html = LISTING_FIXTURE.read_text(encoding="utf-8")
    dated = html.replace('class="info"', 'class="info" data-posted-at="2026-10-15"')
    other = html.replace("23441021", "23441022").replace(
        'class="car-name">', 'class="car-name">Đăng kiểm đến 20/10/2026 '
    )
    cards = parse_listing_page(dated + other)
    assert cards[0]["posted_at"] == "2026-10-15"
    assert cards[1].get("posted_at") is None


def test_detail_publication_date_distinct_from_manufacture_or_update():
    html = DETAIL_FIXTURE.read_text(encoding="utf-8").replace(
        '<ul class="list-info pl">',
        '<ul class="list-info pl"><li><label>Ngày đăng:</label> 09/12/2026</li>'
        '<li><label>Ngày cập nhật:</label> 22/12/2026</li>',
    )
    detail = parse_detail_page(html)
    assert detail["year"] == 2016
    assert detail["posted_at"] == "2026-12-09"


def test_detail_reads_publication_metadata_but_not_related_ads_or_expiry():
    html = """
        <meta property="article:modified_time" content="2026-12-01">
        <div class="item-car"><time itemprop="datePosted" datetime="2026-10-15"></time></div>
        <div class="box-info-detail"><li><label>Ngày hết hạn:</label> 19/12/2026</li></div>
    """
    assert "posted_at" not in parse_detail_page(html)
    published = '<meta itemprop="datePublished" content="2026-10-28T17:15:00Z">'
    assert parse_detail_page(published + html)["posted_at"] == "2026-10-29"


def test_detail_uses_only_the_ad_in_json_ld():
    html = """<script type="application/ld+json">
    {"@graph": [{"@type":"ImageObject","datePublished":"2023-01-02"},
                {"@type":"Car","datePosted":"2026-09-14"}]}</script>"""
    assert parse_detail_page(html)["posted_at"] == "2026-09-14"
    assert "posted_at" not in parse_detail_page(html.replace("2026-09-14", "2026-02-31"))


def test_detail_ignores_dates_scoped_to_other_content():
    html = """
        <div itemscope itemtype="https://schema.org/ImageObject">
            <meta itemprop="datePublished" content="2024-01-01">
        </div>
        <section itemscope itemtype="https://schema.org/Review">
            <time itemprop="datePublished" datetime="2023-02-01"></time>
        </section>
        <script type="application/ld+json">
            [{"@type":"Car","datePosted":"2025-01-02"},
             {"@type":"Car","datePosted":"2025-01-03"}]
        </script>
    """
    assert "posted_at" not in parse_detail_page(html)


def test_crawl_roundtrip_prefers_detail_and_keeps_card_date_when_detail_has_none(
        tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace

    from data.collection import crawl_otocomvn as oto

    card = LISTING_FIXTURE.read_text(encoding="utf-8").replace(
        'data-autoid=', 'data-posted-at="2026-09-10" data-autoid=')
    details = DETAIL_FIXTURE.read_text(encoding="utf-8")
    pages = iter([card + card.replace("23441021", "23441022"),
                  '<time itemprop="datePosted" datetime="2026-09-12"></time>' + details,
                  details])
    monkeypatch.setattr(oto, "_get", lambda url: SimpleNamespace(text=next(pages)))
    output = tmp_path / "otocomvn_raw.csv"
    assert oto.crawl(2, output) == 2
    with output.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [row["posted_at"] for row in rows] == ["2026-09-12", "2026-09-10"]
    assert all(row["year"] == "2016" and row["crawled_at"] for row in rows)
    saved = output.read_bytes()
    assert oto.crawl(2, output) == 0  # đã đủ, không được gọi thêm _get
    assert output.read_bytes() == saved
