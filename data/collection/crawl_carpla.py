"""Crawler tin ô tô cũ trên Carpla.

Ghi chú nguồn:
    - robots.txt: Allow: / (cho phép cào các trang chi tiết /xe/<slug>; tránh URL lọc *?brand=*).
    - Nguồn vào: https://carpla.vn (~4.184 URL, đời xe 2005–2026).
      Dùng bộ lọc 2 tầng trên slug để loại ~1.330 xe mới (2025–2026), xe tải/xe khách (>9 chỗ)
      và ưu tiên ~2.850 URL xe cũ (2005–2024).
    - Cấu trúc trang chi tiết: Next.js App Router nhúng sẵn JSON gốc từ database vào thẻ
      <script>self.__next_f.push(...)</script> dưới khóa "car" (không cần Playwright).
    - Bảo mật: Tuyệt đối không lưu tên đại lý/người bán, SĐT (phoneNumber) hay địa chỉ chi tiết
      (fullAddress); chỉ lấy tên tỉnh/thành phố (province.label).

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_carpla --pages 50 --out data/raw/carpla_raw.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from bs4 import BeautifulSoup 

from data.collection.common import REQUIRED_FIELDS, append_rows, polite_get

SOURCE = "carpla"
START_URL = "https://carpla.vn"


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
