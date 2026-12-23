"""Kiểm tra nối tiếp mà không tải lại các trang chi tiết đã lưu."""
import csv
from types import SimpleNamespace

import pytest

from data.collection import crawl_bonbanh as bon, crawl_carpla as car, crawl_muaban as mua
from data.collection.common import append_rows


@pytest.mark.parametrize("crawler", [bon, mua])
def test_start_page_skips_saved_detail_and_preserves_first_record(crawler, tmp_path, monkeypatch):
    out = tmp_path / "rows.csv"
    append_rows(out, [dict(source=crawler.SOURCE, listing_id="1", posted_at="2025-10-01")])
    saved = out.read_bytes()
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return SimpleNamespace(status_code=200, text="ok", raise_for_status=lambda: None)

    monkeypatch.setattr(crawler, "polite_get", fake_get)
    monkeypatch.setattr(crawler, "parse_listing_page", lambda text: [
        dict(source=crawler.SOURCE, listing_id=str(i), title="Toyota Vios", url=f"/{i}")
        for i in (1, 2, 3)
    ])
    monkeypatch.setattr(crawler, "parse_detail_page", lambda html: {"posted_at": "2026-10-01"})
    added = crawler.crawl(pages=5, start_page=4, out=out, target=2)
    assert out.read_bytes().startswith(saved)
    # Bonbanh đếm bản ghi mới, Muaban đếm cả bản ghi đã có.
    assert added == (2 if crawler is bon else 1)
    assert calls == [crawler.START_URL.format(page=4), "/2"] + (["/3"] if crawler is bon else [])
    with out.open(encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 1 + added


def test_muaban_rotates_categories_and_never_downloads_an_ad_twice(tmp_path, monkeypatch):
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return SimpleNamespace(status_code=200, text=url)

    monkeypatch.setattr(mua, "polite_get", get)
    monkeypatch.setattr(mua, "parse_listing_page", lambda url: [
        dict(listing_id=key, title="Xe", url="/detail-" + key)
        for key in ("same", url.split("-")[-1])
    ])
    monkeypatch.setattr(mua, "parse_detail_page", lambda html: {})
    assert mua.crawl(5, tmp_path / "ads.csv", target=4, categories=["bmw", "ford"]) == 4
    assert calls.count("/detail-same") == 1
    assert [url for url in calls if "ban-o-to-" in url] == [
        "https://muaban.net/o-to/ban-o-to-bmw?page=1",
        "https://muaban.net/o-to/ban-o-to-ford?page=1",
        "https://muaban.net/o-to/ban-o-to-bmw?page=2",
    ]
    with pytest.raises(ValueError):
        mua.crawl(1, tmp_path / "bad.csv", categories=["../dashboard/"])


def test_carpla_does_not_fetch_old_url_or_repeat_sitemap_entry(tmp_path, monkeypatch):
    out = tmp_path / "rows.csv"
    append_rows(out, [dict(source="carpla", listing_id="x", url="old")])
    calls = []
    monkeypatch.setattr(car, "_get_with_retry", lambda url: calls.append(url) or SimpleNamespace(text=""))
    monkeypatch.setattr(car, "parse_listing_page", lambda xml: [{"url": u} for u in ["old","a","a","b"]])
    monkeypatch.setattr(car, "parse_detail_page", lambda html, url: {**dict.fromkeys(car.REQUIRED_FIELDS, "1"),
                        "listing_id": url, "source": "carpla", "url": url})
    assert car.crawl(1, out) == 1
    assert not calls
    assert car.crawl(4, out) == 3
    assert sorted(calls) == sorted([car.START_URL, "a", "b"])
    calls.clear()
    assert car.crawl(3, out) == 3
    assert not calls
