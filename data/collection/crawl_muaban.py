"""Crawler tin ô tô cũ trên Muaban.

Ghi chú nguồn:
    HTML tĩnh, không cần Playwright. Trang danh sách thiếu nhiều cột -> vào trang chi tiết
    (parse_detail_page) để lấy hộp số, kiểu dáng, số chỗ. Muaban KHÔNG có xuất xứ, màu: để trống.
    Tỉnh/thành lấy từ URL tin.

KHÔNG lưu tên/số điện thoại/địa chỉ người bán.
Viết test parser trước (lưu 1 trang HTML mẫu vào tests/fixtures/muaban_listing_sample.html).

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_muaban --pages 50 --out data/raw/muaban_raw.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data.collection.common import crawl_pages

SOURCE = "muaban"
START_URL = "https://muaban.net/o-to?page={page}"


def parse_listing_page(html: str) -> list[dict]:
    """Trả về list dict, mỗi dict 1 tin, khoá theo COMMON_FIELDS trong common.py
    (listing_id, url, title, brand, model, year, price_vnd, km, fuel, transmission, ...).
    Cột "source" và "crawled_at" được thêm tự động, không cần điền.
    """
    raise NotImplementedError("TODO: parse trang danh sách Muaban")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/raw/muaban_raw.csv"))
    args = ap.parse_args()
    import sys
    crawl_pages(sys.modules[__name__], args.pages, args.out)
