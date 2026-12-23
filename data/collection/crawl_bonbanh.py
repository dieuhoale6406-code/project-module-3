"""Crawler tin rao bán ô tô cũ trên bonbanh.com (robots.txt: Allow: /).

Hai bước cho mỗi trang danh sách (~20 xe):
  1. Trang DANH SÁCH: hãng, dòng, năm, giá, tỉnh/thành và mô tả ngắn (xuất xứ, màu,
     nhiên liệu, dung tích, hộp số, số chỗ, số km). Mô tả ngắn hay bị cắt nên có thể thiếu.
  2. Trang CHI TIẾT của từng xe: bảng thông số đầy đủ, thêm kiểu dáng, dẫn động,
     màu nội thất, số cửa và lấp các ô bước 1 còn trống. Lỗi trang chi tiết thì vẫn
     giữ dòng từ bước 1.
KHÔNG lưu tên/số điện thoại/địa chỉ người bán, không lưu đoạn mô tả tự do.

Chạy (từ thư mục gốc dự án):
    python -m data.collection.crawl_bonbanh --pages 300 --target 1000
    python -m data.collection.crawl_bonbanh --pages 5 --no-detail   # nhanh, ít cột hơn
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

from data.collection.common import append_rows, polite_get
from data.collection.posted import parse_posted_at

SOURCE = "bonbanh"
BASE_URL = "https://bonbanh.com/oto-cu-da-qua-su-dung/page,{page}"
START_URL = BASE_URL  # giao diện chung với các crawler khác
LEGACY_FIELDS = [
    "listing_id", "url", "title", "brand", "year", "price_vnd", "city",
    "origin", "color", "fuel", "engine_l", "transmission", "seats", "km", "crawled_at",
]

# Nhãn trong bảng thông số trang chi tiết -> tên cột. "Tình trạng" bỏ qua vì
# trang danh sách đã lọc sẵn xe đã qua sử dụng.
DETAIL_LABELS = {
    "Năm sản xuất": "year",
    "Số Km đã đi": "km",
    "Xuất xứ": "origin",
    "Kiểu dáng": "body_type",
    "Hộp số": "transmission",
    "Động cơ": "engine",  # tách thành fuel + engine_l
    "Màu ngoại thất": "color",
    "Màu nội thất": "interior_color",
    "Số chỗ ngồi": "seats",
    "Số cửa": "doors",
    "Dẫn động": "drivetrain",
}
INT_FIELDS = {"year", "km", "seats", "doors"}
LOWER_FIELDS = {"color", "interior_color"}  # cùng kiểu viết thường như mô tả ngắn
BLANK_VALUES = {"", "-", "--", "không rõ", "đang cập nhật"}


# ---------------------------------------------------------------- trang danh sách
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
            "source": SOURCE,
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


# ---------------------------------------------------------------- trang chi tiết
def _parse_engine(value: str) -> dict:
    """'Dầu  2.0 L' -> {'fuel': 'dầu', 'engine_l': 2.0}; 'Điện' -> {'fuel': 'điện'}."""
    out: dict = {}
    fuel = re.match(r"\s*([^\d]+?)\s*(?:\d|$)", value)
    if fuel and fuel.group(1).strip():
        out["fuel"] = fuel.group(1).strip().lower()
    size = re.search(r"(\d+(?:[.,]\d+)?)\s*L\b", value, re.I)
    if size:
        out["engine_l"] = float(size.group(1).replace(",", "."))
    return out


def parse_detail_page(html: str) -> dict:
    """Đọc ngày đăng và bảng thông số ở trang chi tiết. Chỉ trả về các ô có giá trị."""
    soup = BeautifulSoup(html, "lxml")
    details: dict = {}
    for note in soup.select(".notes"):
        match = re.search(r"\bĐăng ngày\s+(\d{1,2}/\d{1,2}/\d{4})\b", note.get_text(" ", strip=True), re.I)
        if match and (posted := parse_posted_at(match[1])):
            details["posted_at"] = posted
            break
    for row in soup.select("#mail_parent"):
        label_node, value_node = row.select_one("label"), row.select_one(".inp")
        if not (label_node and value_node):
            continue
        key = DETAIL_LABELS.get(label_node.get_text(" ", strip=True).rstrip(":").strip())
        value = " ".join(value_node.get_text(" ", strip=True).split())
        if not key or value.lower() in BLANK_VALUES:
            continue
        if key == "engine":
            details.update(_parse_engine(value))
        elif key in INT_FIELDS:
            digits = re.sub(r"\D", "", value)
            if digits:
                details[key] = int(digits)
        elif key == "drivetrain":
            details[key] = value.split(" - ")[0].strip()  # '4WD - Dẫn động 4 bánh' -> '4WD'
        elif key in LOWER_FIELDS:
            details[key] = value.lower()
        else:
            details[key] = value
    return details


def merge_detail(row: dict, detail: dict) -> dict:
    """Ghép kết quả trang chi tiết vào dòng từ trang danh sách.

    Bảng thông số có cấu trúc nên đáng tin hơn mô tả ngắn: giá trị chi tiết thắng;
    ô chi tiết không có thì giữ nguyên giá trị cũ.
    """
    return {**row, **{k: v for k, v in detail.items() if v is not None}}


# ---------------------------------------------------------------- vòng crawl
def _existing_ids(out: Path) -> set[str]:
    """Mã tin đã có trong CSV, để chạy lại không phải tải trang chi tiết lần nữa."""
    if not Path(out).exists():
        return set()
    with Path(out).open(encoding="utf-8-sig", newline="") as f:
        return {r["listing_id"] for r in csv.DictReader(f) if r.get("listing_id")}


def _get_listing(url: str, delay: tuple[float, float], attempts: int = 3):
    """Tải trang danh sách, thử lại khi timeout/mất kết nối (nghỉ 5s, 10s). Hết lượt thì trả None.

    Lỗi HTTP (403/429/5xx: bị chặn hoặc server lỗi) KHÔNG thử lại mà ném lỗi để người chạy biết.
    """
    for attempt in range(attempts):
        try:
            resp = polite_get(url, delay=delay)
            resp.raise_for_status()
            return resp
        except (requests.Timeout, requests.ConnectionError) as exc:
            print(f"  lỗi tải {url} (lần {attempt + 1}/{attempts}): {exc}")
            if attempt < attempts - 1:
                time.sleep(5 * (attempt + 1))
    return None


def crawl(pages: int, out: Path, delay: tuple[float, float] = (1.5, 3.0), detail: bool = True,
          target: int | None = None, *, start_page: int = 1) -> int:
    """Cào tối đa `pages` trang danh sách (+ trang chi tiết nếu detail=True).

    Ghi nối CSV sau mỗi trang (dừng giữa chừng không mất dữ liệu), bỏ trùng theo listing_id.
    Dừng sớm khi đã ghi mới đủ `target` dòng. Thứ tự tin trên bonbanh trôi liên tục
    (tin được đẩy lên đầu), nên có trang toàn tin đã lấy (+0): bình thường, chạy tiếp.
    Trả về số dòng mới đã ghi.
    """
    if pages < 1 or start_page < 1:
        raise ValueError("--pages và --start-page phải là số nguyên dương")
    known = _existing_ids(out)
    total = 0
    for page in range(start_page, start_page + pages):
        resp = _get_listing(BASE_URL.format(page=page), delay)
        if resp is None:
            print(f"dừng ở trang {page}: không tải được sau nhiều lần thử; dữ liệu đã ghi vẫn giữ.")
            break
        rows = parse_listing_page(resp.text)
        if not rows:  # hết dữ liệu
            break
        new_rows = [r for r in rows if r["listing_id"] not in known]
        if detail:
            for i, row in enumerate(new_rows):
                try:
                    d = polite_get(row["url"], delay=delay)
                except requests.RequestException as exc:
                    print(f"  bỏ qua trang chi tiết {row['listing_id']}: {exc}")
                    continue
                if d.status_code in (401, 403, 429):
                    d.raise_for_status()
                try:
                    d.raise_for_status()
                    new_rows[i] = merge_detail(row, parse_detail_page(d.text))
                except requests.RequestException as exc:
                    print(f"  bỏ qua trang chi tiết {row['listing_id']}: {exc}")
        added = append_rows(out, new_rows, legacy_fields=LEGACY_FIELDS)
        known.update(r["listing_id"] for r in new_rows)
        total += added
        print(f"page {page}: +{added} (tổng mới {total})")
        if target and total >= target:
            break
    return total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=5, help="Số trang danh sách tối đa")
    ap.add_argument("--start-page", type=int, default=1, help="Trang đầu trong lượt chạy này")
    ap.add_argument("--target", type=int, default=None, help="Dừng khi đã ghi mới đủ số dòng này")
    ap.add_argument("--out", type=Path, default=Path("data/v2/raw/bonbanh_raw.csv"))
    ap.add_argument("--no-detail", action="store_true", help="Chỉ cào trang danh sách (nhanh hơn ~20 lần)")
    args = ap.parse_args(argv)
    crawl(args.pages, args.out, detail=not args.no_detail, target=args.target,
          start_page=args.start_page)


if __name__ == "__main__":
    main()
