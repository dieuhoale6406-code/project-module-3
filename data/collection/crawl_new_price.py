"""Crawler bảng giá xe MỚI (dữ liệu bổ trợ) trên oto.com.vn/bang-gia-xe-o-to.

Không phải tin rao bán nên không dùng COMMON_FIELDS. Đầu ra là bảng tra cứu
(brand, model, version, new_price_vnd) để merge_sources.py ghép giá tham chiếu.
Tỉ lệ price_vnd / new_price_vnd chỉ dùng ở bước EDA vì chứa giá rao cần dự đoán.

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_new_price --out data/raw/new_price.csv
"""
from __future__ import annotations

import argparse
import csv
import re
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup

from data.collection.common import HEADERS, polite_get

START_URL = "https://oto.com.vn/bang-gia-xe-o-to"
NEW_PRICE_FIELDS = ["brand", "model", "version", "new_price_vnd", "crawled_at"]
PRICE = re.compile(r"\d{1,3}(?:\.\d{3})+|\d{3,5}")  # đơn vị: triệu đồng


def brand_urls(html: str) -> list[str]:
    """Link trang bảng giá theo hãng (bỏ link theo dòng xe)."""
    found = {}
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        url = urljoin(START_URL, a["href"])
        m = re.fullmatch(r"/bang-gia-xe-o-to-([a-z0-9-]+)-moi-nhat", urlsplit(url).path)
        if m:
            found[m.group(1)] = url
    return [url for slug, url in found.items()
            if not any(slug.startswith(other + "-") for other in found)]


def parse_price_table(html: str) -> list[dict]:
    """Trả về list dict theo NEW_PRICE_FIELDS từ trang bảng giá của 1 hãng.

    Đọc theo thứ tự chữ trên trang: tiêu đề "Dòng xe <Hãng>" + "Giá mới (Triệu đồng)",
    dòng nhóm "<Hãng> <Dòng>", rồi từng cặp (phiên bản, giá).
    """
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    lines = [" ".join(s.split()) for s in soup.stripped_strings]
    brand = model = version = None
    started = False
    rows, seen = [], set()
    for i, line in enumerate(lines):
        header = re.match(r"Dòng xe (.+?)(?:\s*\||\s+Giá mới|$)", line)
        if header and "Giá mới" in " ".join(lines[i:i + 3]):
            brand, model, version, started = header.group(1).strip(), None, None, True
            continue
        if not started:
            continue
        low = line.lower()
        if low.startswith(brand.lower() + " ") and len(line) <= 60:
            model, version = line[len(brand):].strip(), None
        elif model and low.startswith(model.lower()):
            version = line
        elif version and PRICE.fullmatch(line):
            millions = int(line.replace(".", ""))
            if 100 <= millions <= 100_000 and (version, millions) not in seen:
                seen.add((version, millions))
                rows.append({"brand": brand, "model": model, "version": version,
                             "new_price_vnd": millions * 1_000_000,
                             "crawled_at": date.today().isoformat()})
            version = None
    return rows


def check_robots(urls: list[str]) -> None:
    resp = polite_get(urljoin(START_URL, "/robots.txt"))
    if resp.status_code == 404:
        return
    resp.raise_for_status()
    rules = RobotFileParser()
    rules.parse(resp.text.splitlines())
    blocked = [u for u in urls if not rules.can_fetch(HEADERS["User-Agent"], u)]
    if blocked:
        raise PermissionError(f"robots.txt không cho phép: {blocked[0]}")


def crawl(out: Path) -> int:
    """Duyệt danh sách hãng trên START_URL -> trang bảng giá từng hãng -> ghi CSV."""
    check_robots([START_URL])
    index = polite_get(START_URL)
    index.raise_for_status()
    urls = brand_urls(index.text)
    check_robots(urls)
    rows = []
    for url in urls:
        resp = polite_get(url)
        if resp.status_code == 404:
            print(f"Bỏ qua (404): {url}")
            continue
        resp.raise_for_status()
        found = parse_price_table(resp.text)
        print(f"{url}: {len(found)} phiên bản")
        rows += found
    if not rows:
        raise RuntimeError("Không đọc được dòng giá nào: kiểm tra lại cấu trúc trang.")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=NEW_PRICE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw/new_price.csv"))
    args = ap.parse_args()
    print(f"{crawl(args.out)} dòng -> {args.out}")
