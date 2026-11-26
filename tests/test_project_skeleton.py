"""Kiểm tra sườn dự án: mọi module import được, crawler theo cùng một giao diện,
và các hàm dùng chung trong data/collection/common.py chạy đúng."""
import csv
import importlib

import pytest

CRAWLERS = [
    "data.collection.crawl_muaban",
    "data.collection.crawl_otocomvn",
    "data.collection.crawl_carpla",
    "data.collection.crawl_tinbanxe",
]
MODULES = CRAWLERS + [
    "data.collection.common",
    "data.collection.crawl_new_price",
    "data.merge_sources",
    "src.features",
    "src.preprocessing",
    "src.explain",
    "src.train",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)


@pytest.mark.parametrize("name", CRAWLERS)
def test_crawler_has_common_interface(name):
    mod = importlib.import_module(name)
    assert mod.SOURCE and mod.START_URL.startswith("https://")
    assert callable(mod.parse_listing_page)


def test_common_fields_cover_required_columns():
    from data.collection.common import COMMON_FIELDS, REQUIRED_FIELDS
    assert set(REQUIRED_FIELDS) <= set(COMMON_FIELDS)
    for col in ["source", "listing_id", "brand", "model", "year", "price_vnd", "km"]:
        assert col in REQUIRED_FIELDS


def test_append_rows_writes_header_and_skips_duplicates(tmp_path):
    from data.collection.common import COMMON_FIELDS, append_rows
    out = tmp_path / "x_raw.csv"
    rows = [{"source": "x", "listing_id": "1", "brand": "toyota"},
            {"source": "x", "listing_id": "2", "brand": "kia"}]
    assert append_rows(out, rows) == 2
    # chạy lại (cào tiếp) thì tin đã có không bị ghi lần nữa
    assert append_rows(out, rows + [{"source": "x", "listing_id": "3"}]) == 1
    with out.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == COMMON_FIELDS
        assert [r["listing_id"] for r in reader] == ["1", "2", "3"]
