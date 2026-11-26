"""Crawler tin rao bán ô tô cũ trên bonbanh.com (robots.txt: Allow: /).

Chỉ cào trang DANH SÁCH (mỗi trang ~20 xe), vì ở đó đã có đủ: hãng, dòng xe, năm,
giá, tỉnh/thành, xuất xứ, màu, nhiên liệu, dung tích, hộp số, số chỗ, số km.
KHÔNG lưu tên/số điện thoại người bán (dữ liệu cá nhân).

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_bonbanh --pages 300 --out data/raw/bonbanh_raw.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
from data.collection.common import append_rows, polite_get

BASE_URL = "https://bonbanh.com/oto-cu-da-qua-su-dung/page,{page}"
LEGACY_FIELDS = [
    "listing_id", "url", "title", "brand", "year", "price_vnd", "city",
    "origin", "color", "fuel", "engine_l", "transmission", "seats", "km", "crawled_at",
]


def listing_parts(url: str) -> tuple[str, str, str] | None:
    """Tách hãng, dòng và mã tin từ đường dẫn xe-<hãng>-<dòng>-…-<năm>-<mã>."""
    slug = urlsplit(url).path.strip("/")
    match = re.fullmatch(r"xe-([^-]+)-([^-]+)-(?:.*-)?\d{4}-(\d+)", slug)
    return match.groups() if match else None


def parse_description(text: str) -> dict:
    """Tách thông số từ mô tả ngắn, ví dụ:
    '*Xe nhập khẩu, màu trắng, máy xăng 3.0 L, số tự động, 5 chỗ , đã đi 110,000 km ...'
    """
    t = text.strip().lstrip("*")
    origin = re.search(r"Xe (nhập khẩu|lắp ráp trong nước)", t, re.I)
    color = re.search(r"màu ([^,]+)", t)
    engine = re.search(r"máy (\w+)(?:\s+(\d+(?:[.,]\d+)?)\s*L\b)?", t, re.I)
    electric = re.search(r"xe điện", t, re.I)
    gearbox = re.search(r"(số tự động|số tay|số hỗn hợp)", t, re.I)
    seats = re.search(r"(\d+)\s*chỗ", t)
    km = re.search(r"đã đi\s+(\d+(?:[,.]\d{3})*)\s*km", t, re.I)
    return {
        "origin": origin.group(1)[0].upper() + origin.group(1)[1:] if origin else None,
        "color": color.group(1).strip() if color else None,
        "fuel": engine.group(1) if engine else ("điện" if electric else None),
        "engine_l": float(engine.group(2).replace(",", ".")) if engine and engine.group(2) else None,
        "transmission": gearbox.group(1)[0].upper() + gearbox.group(1)[1:] if gearbox else None,
        "seats": int(seats.group(1)) if seats else None,
        "km": int(re.sub(r"[,.]", "", km.group(1))) if km else None,
    }


def parse_listing_page(html: str) -> list[dict]:
    """Trả về list các dòng (dict) từ HTML một trang danh sách."""
    soup = BeautifulSoup(html, "lxml")
    rows = []
    for li in soup.select("li.car-item"):
        a = li.select_one("a[itemprop=url]")
        name = li.select_one("[itemprop=name]")
        price = li.select_one("[itemprop=price]")
        city = li.select_one(".cb4 b")
        desc = li.select_one("[itemprop=description]")
        if not (a and name and price):
            continue
        href = a.get("href", "")
        parts = listing_parts(href)
        if not parts:
            continue
        brand, model, listing_id = parts
        label = name.get_text(strip=True)
        title, _, year = label.rpartition(" - ")
        desc_text = desc.get_text(" ", strip=True).split("...")[0] if desc else ""
        rows.append({
            "source": "bonbanh",
            "listing_id": listing_id,
            "url": urljoin("https://bonbanh.com/", href),
            "title": title.strip() or label,
            "brand": brand,
            "model": model,
            "year": int(year) if year.isdigit() else None,
            "price_vnd": int(price["content"]) if price.get("content", "").isdigit() else None,
            "city": city.get_text(strip=True) if city else None,
            **parse_description(desc_text),
        })
    return rows


def crawl(pages: int, out: Path, delay: tuple[float, float] = (1.5, 3.0)) -> int:
    """Cào `pages` trang, ghi nối (append) vào CSV, bỏ trùng theo listing_id."""
    if pages < 1:
        raise ValueError("--pages phải là số nguyên dương")
    total = 0
    for page in range(1, pages + 1):
        resp = polite_get(BASE_URL.format(page=page), delay=delay)
        resp.raise_for_status()
        rows = parse_listing_page(resp.text)
        if not rows:
            break
        added = append_rows(out, rows, legacy_fields=LEGACY_FIELDS)
        total += added
        print(f"page {page}: +{added} (tổng mới {total})")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/raw/bonbanh_raw.csv"))
    args = ap.parse_args()
    crawl(args.pages, args.out)
