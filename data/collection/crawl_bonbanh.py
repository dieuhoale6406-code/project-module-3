"""Crawler tin rao bán ô tô cũ trên bonbanh.com (robots.txt: Allow: /).

Chỉ cào trang DANH SÁCH (mỗi trang ~20 xe), vì ở đó đã có đủ: hãng, dòng xe, năm,
giá, tỉnh/thành, xuất xứ, màu, nhiên liệu, dung tích, hộp số, số chỗ, số km.
KHÔNG lưu tên/số điện thoại người bán (dữ liệu cá nhân).

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_bonbanh --pages 300 --out data/raw/bonbanh_raw.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import time
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://bonbanh.com/oto-cu-da-qua-su-dung/page,{page}"
HEADERS = {"User-Agent": "Mozilla/5.0 (student ML project; polite crawler)"}
FIELDS = [
    "listing_id", "url", "title", "brand", "year", "price_vnd", "city",
    "origin", "color", "fuel", "engine_l", "transmission", "seats", "km", "crawled_at",
]


def parse_description(text: str) -> dict:
    """Tách thông số từ mô tả ngắn, ví dụ:
    '*Xe nhập khẩu, màu trắng, máy xăng 3.0 L, số tự động, 5 chỗ , đã đi 110,000 km ...'
    """
    t = text.strip().lstrip("*")
    origin = re.search(r"Xe (nhập khẩu|lắp ráp trong nước)", t, re.I)
    color = re.search(r"màu ([^,]+)", t)
    engine = re.search(r"máy (\w+)\s+([\d.]+)\s*L", t)
    electric = re.search(r"xe điện", t, re.I)
    gearbox = re.search(r"(số tự động|số tay|số hỗn hợp)", t, re.I)
    seats = re.search(r"(\d+)\s*chỗ", t)
    km = re.search(r"đã đi\s+([\d,.]+)\s*km", t, re.I)
    return {
        "origin": origin.group(1)[0].upper() + origin.group(1)[1:] if origin else None,
        "color": color.group(1).strip() if color else None,
        "fuel": engine.group(1) if engine else ("điện" if electric else None),
        "engine_l": float(engine.group(2)) if engine else None,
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
        href = a["href"]  # dạng: xe-<brand>-<model...>-<year>-<id>
        title, _, year = name.get_text(strip=True).rpartition(" - ")
        desc_text = desc.get_text(" ", strip=True).split("...")[0] if desc else ""
        rows.append({
            "listing_id": href.rsplit("-", 1)[-1],
            "url": "https://bonbanh.com/" + href,
            "title": title.strip(),
            "brand": href.split("-")[1],
            "year": int(year) if year.isdigit() else None,
            "price_vnd": int(price["content"]) if price.get("content", "").isdigit() else None,
            "city": city.get_text(strip=True) if city else None,
            **parse_description(desc_text),
        })
    return rows


def crawl(pages: int, out: Path, delay: tuple[float, float] = (1.5, 3.0)) -> int:
    """Cào `pages` trang, ghi nối (append) vào CSV, bỏ trùng theo listing_id."""
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            seen = {r["listing_id"] for r in csv.DictReader(f)}
    new_file = not out.exists()
    total = 0
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for page in range(1, pages + 1):
            resp = requests.get(BASE_URL.format(page=page), headers=HEADERS, timeout=30)
            if resp.status_code != 200:
                print(f"page {page}: HTTP {resp.status_code}, dừng.")
                break
            rows = [r for r in parse_listing_page(resp.text) if r["listing_id"] not in seen]
            for r in rows:
                r["crawled_at"] = date.today().isoformat()
                writer.writerow(r)
                seen.add(r["listing_id"])
            total += len(rows)
            print(f"page {page}: +{len(rows)} (tổng mới {total})")
            time.sleep(random.uniform(*delay))  # lịch sự với server
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/raw/bonbanh_raw.csv"))
    args = ap.parse_args()
    crawl(args.pages, args.out)
