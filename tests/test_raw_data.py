import csv
from pathlib import Path

import pytest
import requests

from data import merge_sources
from data.collection import common, crawl_bonbanh


def test_append_rows_handles_empty_file_and_scopes_ids_to_source(tmp_path):
    out = tmp_path / "cars.csv"
    out.touch()
    rows = [
        {"source": "first", "listing_id": "01"},
        {"source": "second", "listing_id": "01"},
        {"source": "second", "listing_id": None},
    ]
    assert common.append_rows(out, rows) == 2
    assert common.append_rows(out, rows) == 0
    with out.open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    assert [(r["source"], r["listing_id"]) for r in records] == [("first", "01"), ("second", "01")]


def test_incompatible_header_is_rejected_before_appending(tmp_path):
    out = tmp_path / "cars.csv"
    out.write_text("listing_id,price_vnd\n1,999\n")
    before = out.read_bytes()
    with pytest.raises(ValueError, match="CSV"):
        common.append_rows(out, [{"source": "x", "listing_id": "2"}])
    assert out.read_bytes() == before


def test_bonbanh_legacy_and_current_csv_can_be_merged(tmp_path, monkeypatch):
    path = tmp_path / "bonbanh_raw.csv"
    old_fields = "listing_id url title brand year price_vnd city origin color fuel engine_l transmission seats km crawled_at".split()
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=old_fields)
        writer.writeheader()
        writer.writerow({"listing_id": "0001", "url": "https://bonbanh.com/xe-audi-a4-2018-0001"})
    html = Path(__file__).with_name("fixtures").joinpath("bonbanh_listing_sample.html").read_bytes()
    response = requests.Response()
    response.status_code = 200
    response.encoding = "utf-8"
    response._content = html + html
    monkeypatch.setattr(requests, "get", lambda *a, **kw: response)
    assert crawl_bonbanh.crawl(1, path, delay=(0, 0)) == 3
    assert crawl_bonbanh.crawl(1, path, delay=(0, 0)) == 0
    common.append_rows(tmp_path / "chotot_raw.csv", [{"source": "chotot", "listing_id": "0001"}])
    cars = merge_sources.drop_duplicates(merge_sources.load_raw(tmp_path))
    assert len(cars) == 5
    bonbanh = cars[cars["source"] == "bonbanh"].set_index("listing_id")
    assert bonbanh.loc["0001", "model"] == "a4"
    assert bonbanh.loc["6535370", "model"] == "ml_class"


def test_http_error_stops_crawl_with_error(tmp_path, monkeypatch):
    response = requests.Response()
    response.status_code = 503
    monkeypatch.setattr(requests, "get", lambda *a, **kw: response)
    with pytest.raises(requests.HTTPError):
        crawl_bonbanh.crawl(1, tmp_path / "bonbanh_raw.csv", delay=(0, 0))
