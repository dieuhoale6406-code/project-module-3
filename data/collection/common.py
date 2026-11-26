"""Phần dùng chung cho mọi crawler: lược đồ cột chung, request lịch sự, ghi CSV.

Mỗi crawl_<nguồn>.py chỉ cần viết hàm parse_listing_page(html) -> list[dict]
(và parse_detail_page nếu nguồn cần vào trang chi tiết), phần còn lại dùng file này.
"""
from __future__ import annotations

import csv
import random
import time
from datetime import date
from pathlib import Path

import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (student ML project; polite crawler)"}

# Cột bắt buộc: nguồn nào thiếu thì phải vào trang chi tiết để lấy, không được thì bỏ nguồn.
REQUIRED_FIELDS = [
    "source", "listing_id", "url", "title", "brand", "model", "year",
    "price_vnd", "km", "fuel", "transmission",
]
# Cột tùy chọn: nguồn không có thì để trống (NaN), KHÔNG tự đoán.
OPTIONAL_FIELDS = ["city", "origin", "body_type", "seats", "engine_l", "color"]
COMMON_FIELDS = REQUIRED_FIELDS + OPTIONAL_FIELDS + ["crawled_at"]


def polite_get(url: str, delay: tuple[float, float] = (1.5, 3.0), **kwargs) -> requests.Response:
    """GET kèm User-Agent, timeout và nghỉ ngẫu nhiên 1,5–3 giây sau mỗi request."""
    resp = requests.get(url, headers=HEADERS, timeout=30, **kwargs)
    time.sleep(random.uniform(*delay))
    return resp


def append_rows(out: Path, rows: list[dict]) -> int:
    """Ghi nối các dòng vào CSV theo COMMON_FIELDS, bỏ tin đã có (theo listing_id).

    Cột không có trong dict sẽ để trống; cột thừa bị bỏ qua.
    Trả về số dòng mới thực sự được ghi.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            seen = {r["listing_id"] for r in csv.DictReader(f)}
    new_file = not out.exists()
    written = 0
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COMMON_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for r in rows:
            lid = str(r.get("listing_id", ""))
            if not lid or lid in seen:
                continue
            writer.writerow({"crawled_at": date.today().isoformat(), **r})
            seen.add(lid)
            written += 1
    return written


def crawl_pages(source_module, pages: int, out: Path) -> int:
    """Vòng lặp chung: tải trang 1..pages theo START_URL của crawler, parse, ghi CSV.

    source_module cần có: SOURCE, START_URL (chứa {page}), parse_listing_page(html).
    """
    total = 0
    for page in range(1, pages + 1):
        resp = polite_get(source_module.START_URL.format(page=page))
        if resp.status_code != 200:
            print(f"page {page}: HTTP {resp.status_code}, dừng.")
            break
        rows = [{"source": source_module.SOURCE, **r}
                for r in source_module.parse_listing_page(resp.text)]
        added = append_rows(out, rows)
        total += added
        print(f"page {page}: +{added} (tổng mới {total})")
        if not rows:  # hết dữ liệu
            break
    return total
