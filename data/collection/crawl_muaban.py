"""Crawler tin ô tô cũ trên Muaban.

Ghi chú nguồn:
    HTML tĩnh (Next.js __NEXT_DATA__), không cần Playwright. Trang danh sách thiếu nhiều cột
    -> vào trang chi tiết (parse_detail_page) để lấy hãng, dòng xe, năm, số km, hộp số,
    nhiên liệu, kiểu dáng, số chỗ. Muaban KHÔNG có xuất xứ, màu: để trống.
    Tỉnh/thành lấy từ locations_display (fallback từ location).

KHÔNG lưu tên/số điện thoại/địa chỉ người bán.
Viết test parser trước (lưu HTML mẫu vào tests/fixtures/muaban_listing_sample.html).

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_muaban --pages 50 --out data/raw/muaban_raw.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from data.collection.common import append_rows, polite_get

SOURCE = "muaban"
BASE_URL = "https://muaban.net"
START_URL = "https://muaban.net/o-to?page={page}"
_SESSION = requests.Session()
_DEFAULT_POLITE_GET = polite_get

_PARAM_MAP = {
    "Hãng xe": "brand",
    "Dòng xe": "model",
    "Năm sản xuất": "year",
    "Số km đã đi": "km",
    "Hộp số": "transmission",
    "Nhiên liệu": "fuel",
    "Kiểu dáng": "body_type",
    "Số chỗ": "seats",
}
_INT_FIELDS = {"year", "km", "seats"}
_MAX_PASSENGER_SEATS = 9
_TRUCK_BUS_PATTERN = re.compile(
    r"(?i)(?:\b(?:xe\s+tải|tải\s+thùng|thùng\s+kín|thùng\s+lửng|thùng\s+bạt|"
    r"đầu\s+kéo|xe\s+ben|xe\s+khách|xe\s+bus|xe\s+buýt|xe\s+chuyên\s+dụng|"
    r"rơ\s+moóc|county|universe|solati|transit|fuso|hino|thaco|ollin|"
    r"porter|bongo|mighty|kia\s+k\d+|hyundai\s+hd\d*)\b)"
)


def _is_truck_or_bus(
    *,
    category_name: str = "",
    title: str = "",
    brand: str = "",
    model: str = "",
    seats: int | None = None,
) -> bool:
    """Trả về True nếu tin là xe tải, xe khách, đầu kéo hoặc xe > 9 chỗ."""
    if seats is not None and seats > _MAX_PASSENGER_SEATS:
        return True
    combined = " ".join(part for part in (category_name, title, brand, model) if part)
    return bool(_TRUCK_BUS_PATTERN.search(combined))


def _extract_next_data(html: str) -> dict:
    """Trích JSON từ thẻ script#__NEXT_DATA__ trong HTML."""
    soup = BeautifulSoup(html, "lxml")
    tag = soup.find("script", id="__NEXT_DATA__")
    if not tag or not tag.string:
        return {}
    try:
        return json.loads(tag.string)
    except json.JSONDecodeError:
        return {}


def _parse_int(value: object) -> int | None:
    """Chuyển chuỗi số có dấu phẩy/chấm (vd '31,000') thành int."""
    if value is None:
        return None
    digits = re.sub(r"[^\d]", "", str(value))
    return int(digits) if digits else None


def _extract_city(item: dict) -> str | None:
    """Lấy tên tỉnh/thành từ locations_display hoặc chuỗi location."""
    locs = item.get("locations_display") or []
    if locs and isinstance(locs, list):
        name = locs[-1].get("name")
        if name:
            return str(name).strip()
    location = item.get("location") or ""
    if "," in location:
        return location.rsplit(",", 1)[-1].strip() or None
    return location.strip() or None


def _has_listing_schema(html: str) -> bool:
    """Kiểm tra HTML có chứa __NEXT_DATA__ và danh sách classified.items hợp lệ."""
    data = _extract_next_data(html)
    items = (
        data.get("props", {})
        .get("pageProps", {})
        .get("classified", {})
        .get("items")
    )
    return isinstance(items, list)


def parse_listing_page(html: str) -> list[dict]:
    """Trả về list dict, mỗi dict 1 tin, khoá theo COMMON_FIELDS trong common.py."""
    data = _extract_next_data(html)
    items = (
        data.get("props", {})
        .get("pageProps", {})
        .get("classified", {})
        .get("items", [])
    )
    rows: list[dict] = []
    for item in items:
        if item.get("is_expired"):
            continue
        cat = str(item.get("category_name") or "")
        if cat and not cat.lower().startswith("bán"):
            continue
        lid = item.get("id")
        rel_url = item.get("url")
        title = item.get("title")
        if not (lid and rel_url and title):
            continue
        if _is_truck_or_bus(category_name=cat, title=str(title)):
            continue
        price = item.get("price")
        rows.append({
            "listing_id": str(lid),
            "url": urljoin(BASE_URL, str(rel_url)),
            "title": str(title).strip(),
            "price_vnd": int(price) if isinstance(price, (int, float)) and price > 0 else None,
            "city": _extract_city(item),
        })
    return rows


def parse_detail_page(html: str) -> dict:
    """Trích thông số kỹ thuật từ trang chi tiết tin Muaban."""
    data = _extract_next_data(html)
    params = (
        data.get("props", {})
        .get("pageProps", {})
        .get("classified", {})
        .get("parameters", [])
    )
    result: dict = {}
    for param in params:
        label = str(param.get("label") or "").strip()
        field = _PARAM_MAP.get(label)
        if not field:
            continue
        val = param.get("value")
        if val is None or str(val).strip() == "":
            continue
        result[field] = _parse_int(val) if field in _INT_FIELDS else str(val).strip()
    return result


def _get_with_retry(
    url: str,
    delay: tuple[float, float],
    retry_wait: tuple[float, float] = (5.0, 10.0),
    max_http_retries: int = 5,
) -> requests.Response:
    """Gọi polite_get; rớt mạng thì chờ 5–10s thử lại đến khi có mạng, lỗi HTTP 429/5xx thử lại tối đa `max_http_retries` lần."""
    net_attempt = 0
    http_attempt = 0
    while True:
        try:
            if polite_get is _DEFAULT_POLITE_GET:
                resp = polite_get(url, delay=delay, session=_SESSION)
            else:
                resp = polite_get(url, delay=delay)
            if resp.status_code == 429 or resp.status_code >= 500:
                http_attempt += 1
                if http_attempt > max_http_retries:
                    print(f"[bỏ qua] HTTP {resp.status_code} tại {url} sau {max_http_retries} lần thử.")
                    return resp
                wait_s = random.uniform(*retry_wait)
                print(f"[HTTP {resp.status_code} lần {http_attempt}/{max_http_retries}] tại {url}, chờ {wait_s:.1f}s thử lại...")
                time.sleep(wait_s)
                continue
            return resp
        except requests.RequestException as exc:
            net_attempt += 1
            wait_s = random.uniform(*retry_wait)
            print(f"[lần {net_attempt}] Rớt mạng/lỗi kết nối ({exc}), chờ {wait_s:.1f}s để kiểm tra lại...")
            time.sleep(wait_s)


def crawl(pages: int, out: Path, delay: tuple[float, float] = (1.5, 3.0)) -> int:
    """Cào `pages` trang danh sách và vào trang chi tiết cho tin mới, ghi nối vào CSV."""
    seen: set[str] = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            seen = {r["listing_id"] for r in csv.DictReader(f) if "listing_id" in r}

    total = 0
    for page in range(1, pages + 1):
        resp = _get_with_retry(START_URL.format(page=page), delay=delay)
        if resp.status_code != 200:
            print(f"page {page}: HTTP {resp.status_code}, dừng.")
            break
        listings = parse_listing_page(resp.text)
        if not listings:
            if not _has_listing_schema(resp.text):
                raise ValueError(
                    f"page {page}: thiếu __NEXT_DATA__ hoặc classified.items (có thể bị chặn hoặc đổi cấu trúc HTML)"
                )
            print(f"page {page}: hết dữ liệu, dừng.")
            break

        batch: list[dict] = []
        for row in listings:
            if row["listing_id"] in seen:
                continue
            detail_resp = _get_with_retry(row["url"], delay=delay)
            if detail_resp.status_code == 200:
                row.update(parse_detail_page(detail_resp.text))
            seen.add(row["listing_id"])
            if _is_truck_or_bus(
                title=row.get("title", ""),
                brand=row.get("brand", ""),
                model=row.get("model", ""),
                seats=row.get("seats"),
            ):
                continue
            batch.append({"source": SOURCE, **row})

        added = append_rows(out, batch)
        total += added
        print(f"page {page}: +{added} (tổng mới {total})")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/raw/muaban_raw.csv"))
    args = ap.parse_args()
    crawl(args.pages, args.out)