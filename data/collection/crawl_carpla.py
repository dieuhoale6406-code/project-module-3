"""Crawler tin ô tô cũ trên Carpla.

Ghi chú nguồn:
    Dữ liệu nằm trong JSON nhúng (thẻ <script id="__NEXT_DATA__">): json.loads rồi đi tới
    danh sách xe, không cần parse HTML. Tìm API phân trang bằng DevTools > Network.
    Không cào URL có ?brand= (robots.txt chặn). Không có dung tích: để trống.

KHÔNG lưu tên/số điện thoại/địa chỉ người bán.
Viết test parser trước (lưu 1 trang HTML mẫu vào tests/fixtures/carpla_listing_sample.html).

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_carpla --pages 50 --out data/raw/carpla_raw.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data.collection.common import crawl_pages

SOURCE = "carpla"
START_URL = "https://carpla.vn/mua-xe/xe-cu?page={page}"


def parse_listing_page(html: str) -> list[dict]:
    """Trả về list dict, mỗi dict 1 tin, khoá theo COMMON_FIELDS trong common.py
    (listing_id, url, title, brand, model, year, price_vnd, km, fuel, transmission, ...).
    Cột "source" và "crawled_at" được thêm tự động, không cần điền.

    Dùng HTML mẫu để tìm đường dẫn tới danh sách xe bên trong __NEXT_DATA__.
    Trả [] khi danh sách thực sự rỗng để crawl_pages biết đã hết trang.
    Nếu trang mất khối JSON dự kiến, báo lỗi để phát hiện khi Carpla đổi bố cục.
    Giữ mã tin gốc làm listing_id để append_rows nhận diện tin khi chạy lại.
    Đối chiếu đơn vị giá và số km trên tin mẫu trước khi gán price_vnd và km.
    Giá trị km bị thiếu để trống vì số 0 mang ý nghĩa xe đã đi 0 km.
    """
    raise NotImplementedError("TODO: parse trang danh sách Carpla")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/raw/carpla_raw.csv"))
    args = ap.parse_args()
    import sys
    crawl_pages(sys.modules[__name__], args.pages, args.out)
