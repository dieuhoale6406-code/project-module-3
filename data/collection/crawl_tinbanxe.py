"""Sườn Tinbanxe lưu lại từ phương án nguồn dữ liệu ban đầu.

Nguồn thứ năm trong phân công hiện tại là Chợ Tốt Xe. Chạy
`python -m data.collection.crawl_chotot` để thu tin từ nguồn này.

Ghi chú nguồn:
    Kiểm tra lại dạng URL phân trang. Mô tả ngắn giống Bonbanh -> tham khảo
    parse_description() trong crawl_bonbanh.py. Hộp số/kiểu dáng/tỉnh chưa chắc có ở trang
    danh sách: kiểm tra trang chi tiết.

KHÔNG lưu tên/số điện thoại/địa chỉ người bán.
Viết test parser trước (lưu 1 trang HTML mẫu vào tests/fixtures/tinbanxe_listing_sample.html).

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_tinbanxe --pages 50 --out data/raw/tinbanxe_raw.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data.collection.common import crawl_pages

SOURCE = "tinbanxe"
START_URL = "https://tinbanxe.vn/mua-ban-oto-cu/page/{page}/"


def parse_listing_page(html: str) -> list[dict]:
    """Trả về list dict, mỗi dict 1 tin, khoá theo COMMON_FIELDS trong common.py
    (listing_id, url, title, brand, model, year, price_vnd, km, fuel, transmission, ...).
    Cột "source" và "crawled_at" được thêm tự động, không cần điền.
    """
    raise NotImplementedError("TODO: parse trang danh sách Tinbanxe")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/raw/tinbanxe_raw.csv"))
    args = ap.parse_args()
    import sys
    crawl_pages(sys.modules[__name__], args.pages, args.out)
