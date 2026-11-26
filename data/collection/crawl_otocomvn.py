"""Crawler tin ô tô cũ trên Oto.com.vn.

Ghi chú nguồn:
    Kiểm tra lại dạng URL phân trang trên trình duyệt trước khi chạy.
    Trang chi tiết có: năm, nhiên liệu, kiểu dáng, km, hộp số, xuất xứ, tỉnh.
    Không có số chỗ, dung tích: để trống (dung tích có thể tách từ tiêu đề bằng regex).

KHÔNG lưu tên/số điện thoại/địa chỉ người bán.
Viết test parser trước (lưu 1 trang HTML mẫu vào tests/fixtures/otocomvn_listing_sample.html).

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_otocomvn --pages 50 --out data/raw/otocomvn_raw.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data.collection.common import crawl_pages

SOURCE = "otocomvn"
START_URL = "https://oto.com.vn/mua-ban-xe-cu/p{page}"


def parse_listing_page(html: str) -> list[dict]:
    """Trả về list dict, mỗi dict 1 tin, khoá theo COMMON_FIELDS trong common.py
    (listing_id, url, title, brand, model, year, price_vnd, km, fuel, transmission, ...).
    Cột "source" và "crawled_at" được thêm tự động, không cần điền.
    """
    raise NotImplementedError("TODO: parse trang danh sách Oto.com.vn")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/raw/otocomvn_raw.csv"))
    args = ap.parse_args()
    import sys
    crawl_pages(sys.modules[__name__], args.pages, args.out)
