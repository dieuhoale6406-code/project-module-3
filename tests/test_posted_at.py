import csv
from pathlib import Path

import pytest

from data.collection.common import append_rows


@pytest.mark.parametrize("raw,expected", [
    ("2026-12-01", "2026-12-01"),
    ("2026-11-30T18:10:00Z", "2026-12-01"),
    ("2026-12-01T04:00:00+07:00", "2026-12-01"),
    ("1/12/2026", "2026-12-01"),
    ("01-12-2026 14:30", "2026-12-01"),
    ("10:05 01/12/2026", "2026-12-01"),
    (None, None), ("", None), ("3 hôm trước", None),
    ("2026", None), ("31/02/2026", None),
])
def test_posted_date(raw, expected):
    from data.collection.posted import parse_posted_at
    assert parse_posted_at(raw) == expected


def test_new_raw_keeps_dates_separate(tmp_path):
    path = tmp_path / "raw.csv"
    append_rows(path, [{"listing_id": "1", "posted_at": "2025-11-05", "crawled_at": "2026-01-01"},
                       {"listing_id": "2", "crawled_at": "2026-01-01"}])
    with path.open(encoding="utf-8-sig", newline="") as f:
        a, b = csv.DictReader(f)
    assert a["posted_at"] == "2025-11-05"
    assert a["crawled_at"] == "2026-01-01"
    assert b["posted_at"] == ""


@pytest.mark.parametrize("source", ["bonbanh", "otocomvn", "muaban", "carpla"])
def test_crawler_does_not_append_to_v1(monkeypatch, source):
    from importlib import import_module
    from unittest.mock import Mock

    module = import_module(f"data.collection.crawl_{source}")
    crawl = Mock()
    monkeypatch.setattr(module, "crawl", crawl)
    module.main([])
    args, kwargs = crawl.call_args
    assert Path("data/v2/raw", f"{source}_raw.csv") in [*args, *kwargs.values()]


def test_merge_defaults_to_sibling_processed_dir(tmp_path, monkeypatch):
    from data import merge_sources

    monkeypatch.chdir(tmp_path)
    raw = Path("data/v2/raw")
    append_rows(raw / "bonbanh_raw.csv", [dict(source="bonbanh", listing_id="1", year=2020,
                title="Toyota Vios", brand="Toyota", model="Vios", km=1000, price_vnd=400000000,
                crawled_at="2026-12-20", posted_at="2026-10-01")])
    merge_sources.main(["--raw-dir", str(raw)])
    assert Path("data/v2/processed/cars_merged.csv").is_file()
    assert not Path("data/processed").exists()
