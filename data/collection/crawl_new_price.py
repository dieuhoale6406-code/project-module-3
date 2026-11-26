"""Crawler bảng giá xe MỚI (dữ liệu bổ trợ) trên oto.com.vn/bang-gia-xe-o-to.

Không phải tin rao bán nên không dùng COMMON_FIELDS. Đầu ra là bảng tra cứu
(brand, model, version, new_price_vnd) để merge_sources.py ghép giá tham chiếu.
Tỉ lệ price_vnd / new_price_vnd chỉ dùng ở bước EDA vì chứa giá rao cần dự đoán.

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_new_price --out data/raw/new_price.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

START_URL = "https://oto.com.vn/bang-gia-xe-o-to"
NEW_PRICE_FIELDS = ["brand", "model", "version", "new_price_vnd", "crawled_at"]


def parse_price_table(html: str) -> list[dict]:
    """Trả về list dict theo NEW_PRICE_FIELDS từ trang bảng giá của 1 hãng."""
    raise NotImplementedError("TODO: parse bảng giá xe mới")


def crawl(out: Path) -> int:
    """Duyệt danh sách hãng trên START_URL -> trang bảng giá từng hãng -> ghi CSV."""
    raise NotImplementedError("TODO: duyệt các hãng và ghi new_price.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw/new_price.csv"))
    crawl(ap.parse_args().out)
