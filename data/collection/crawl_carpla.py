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
    python -m data.collection.crawl_carpla --target 850 --out data/v2/raw/carpla_raw.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import random
import time
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from data.collection.common import REQUIRED_FIELDS, append_rows, polite_get
from data.collection.posted import VIETNAM

SOURCE = "carpla"
START_URL = "https://carpla.vn/sitemap_product.xml"
LOG = logging.getLogger(__name__)

_MAX_PASSENGER_SEATS = 9
# Danh sách từ khóa loại bỏ (xe đời 2025–2026, xe mới 100%, xe tải, xe khách > 9 chỗ)
_SKIP_KEYWORDS = (
    "2025", "2026", "moi-100", "lai-th", "0-km",
    "transit", "solati", "county", "universe", "mighty", "porter",
    "bongo", "fuso", "hino", "thaco", "ollin", "qkr", "npr", "nqrm",
    "frr", "carry", "blind-van", "tourneo", "limousine", "limosine",
    "thung-", "xe-tai", "xe-ti", "xe-khach", "xe-bus", "cuu-thuong",
    "10-gh", "11-cho", "11-gh", "12-cho", "16-cho", "16c", "18-cho",
)

# Danh sách năm sản xuất hợp lệ của xe cũ (2005 đến 2024)
_VALID_YEARS = tuple(str(y) for y in range(2005, 2025))

def _is_valid_used_slug(slug: str) -> bool:
    """Kiểm tra đường dẫn xe có phải là ô tô cũ hợp lệ hay không."""
    slug_lower = slug.lower()
    # Tách slug thành các cụm từ ngăn cách bởi dấu '-' để so sánh chính xác
    tokens = slug_lower.split("-")
    for skip_kw in _SKIP_KEYWORDS:
        if skip_kw.endswith("-"):
            if slug_lower.startswith(skip_kw) or f"-{skip_kw}" in slug_lower:
                return False
        elif "-" in skip_kw:
            if skip_kw in slug_lower:
                return False
        elif skip_kw in tokens or any(t.startswith(skip_kw) and skip_kw in ("qkr", "npr", "nqrm", "frr") for t in tokens):
            return False

    # Giữ lại các URL có chứa năm sản xuất từ 2005 đến 2024
    return any(year in tokens for year in _VALID_YEARS)

def parse_listing_page(xml_text: str) -> list[dict]:
    """Đọc file sitemap_product.xml và lọc lấy danh sách URL xe cũ (2005–2024)."""
    if not xml_text:
        return []
    soup = BeautifulSoup(xml_text, "xml" if "<?xml" in xml_text else "html.parser")
    rows: list[dict] = []
    for loc in soup.find_all("loc"):
        url = loc.get_text(strip=True)
        if not url.startswith("https://carpla.vn/xe/") or "?" in url:
            continue
        slug = url.rsplit("/xe/", 1)[-1]
        if _is_valid_used_slug(slug):
            rows.append({"url": url})
    return rows

_MODEL_TO_BRAND = {
    "vios": "Toyota", "innova": "Toyota", "fortuner": "Toyota", "camry": "Toyota", "cross": "Toyota", "veloz": "Toyota", "raize": "Toyota",
    "ranger": "Ford", "everest": "Ford", "territory": "Ford", "ecosport": "Ford", "explorer": "Ford",
    "xpander": "Mitsubishi", "attrage": "Mitsubishi", "outlander": "Mitsubishi", "triton": "Mitsubishi", "xforce": "Mitsubishi",
    "accent": "Hyundai", "tucson": "Hyundai", "santafe": "Hyundai", "santa fe": "Hyundai", "i10": "Hyundai", "elantra": "Hyundai", "creta": "Hyundai",
    "morning": "Kia", "cerato": "Kia", "k3": "Kia", "seltos": "Kia", "sonet": "Kia", "sorento": "Kia", "carnival": "Kia",
    "mazda": "Mazda", "cx-5": "Mazda", "cx5": "Mazda", "city": "Honda", "civic": "Honda", "cr-v": "Honda", "crv": "Honda", "fadil": "VinFast", "lux": "VinFast", "vf": "VinFast",
}

def _extract_car_json(html: str) -> dict | None:
    """Tìm thẻ script chứa dữ liệu xe của Next.js và chuyển thành dict Python."""
    if not html:
        return None
    soup = BeautifulSoup(html, "html.parser")

    for script in soup.find_all("script"):
        text = script.string or ""
        if "mongoId" not in text or 'self.__next_f.push([1,"' not in text:
            continue

        raw_text = text.split('self.__next_f.push([1,"', 1)[1].rsplit('"])', 1)[0]
        try:
            decoded = json.loads(f'"{raw_text}"')
        except json.JSONDecodeError:
            continue

        start = decoded.find('{"car":')
        if start == -1:
            continue
        try:
            data, _ = json.JSONDecoder().raw_decode(decoded[start:])
            car = data.get("car")
            if isinstance(car, dict):
                return car
        except json.JSONDecodeError:
            continue

    return None

def _extract_km(additional: dict, description: str, title: str) -> int | None:
    """Lấy số km từ trường 'odo', nếu trống thì tìm trong mô tả/tiêu đề ('vạn' hoặc 'km')."""
    odo = additional.get("odo")
    if isinstance(odo, (int, float)) and odo > 0:
        return int(odo)

    text = f"{title} {description}".lower()
    # Tìm dạng "8 vạn", "4,5 vạn", "4.5v"
    m_van = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:vạn|van)\b", text)
    if m_van:
        return int(float(m_van.group(1).replace(",", ".")) * 10_000)

    # Tìm dạng "69.000 km", "69000km"
    m_km = re.search(r"(\d[\d.,]{2,})\s*km\b", text)
    if m_km:
        digits = re.sub(r"\D", "", m_km.group(1))
        if digits and int(digits) > 0:
            return int(digits)
    return None

def _extract_engine_l(title: str) -> float | None:
    """Tách dung tích động cơ từ tiêu đề (vd: '2.4L' -> 2.4)."""
    m = re.search(r"\b([1-5]\.\d)\s*[lL]?\b", title or "")
    return float(m.group(1)) if m else None

def _infer_brand(raw_brand: str, model: str, title: str) -> str:
    """Trả về tên hãng xe, tự suy luận từ model/tiêu đề nếu thiếu."""
    if raw_brand:
        return raw_brand.strip()
    haystack = f"{model} {title}".lower()
    for key, brand_name in _MODEL_TO_BRAND.items():
        if key in haystack:
            return brand_name
    return ""


def _posted_date(value) -> str | None:
    """postedAt là lịch sử đăng tin theo giây Unix. Chọn lần đăng gần nhất."""
    stamps = value if isinstance(value, list) else [value]
    now = datetime.now(VIETNAM).timestamp()
    valid = [t for t in stamps if isinstance(t, (int, float)) and 946684800 <= t <= now]
    if not valid:
        return None
    return datetime.fromtimestamp(max(valid), VIETNAM).date().isoformat()


def parse_detail_page(html: str, url: str) -> dict | None:
    """Phân tích HTML trang chi tiết Carpla thành 1 dòng dữ liệu chuẩn COMMON_FIELDS."""
    car = _extract_car_json(html)
    if not car or car.get("deleted") == 1:
        return None

    title = (car.get("title") or "").strip()
    desc = (car.get("description") or "").strip()
    additional = car.get("additional") or {}

    # Bỏ qua xe mới 100% hoặc xe khách > 9 chỗ
    if "xe mới 100%" in desc.lower():
        return None
    seats = additional.get("seats")
    if isinstance(seats, int) and seats > _MAX_PASSENGER_SEATS:
        return None

    # Bắt buộc phải có số km > 0 (đảm bảo là xe đã qua sử dụng)
    km = _extract_km(additional, desc, title)
    if not km or km <= 0:
        return None

    # Lưu ý cấu trúc Carpla: 'manufacturer' là Hãng xe, 'brand' là Dòng xe
    manufacturer = (additional.get("manufacturer") or {}).get("name") or ""
    model = ((additional.get("brand") or {}).get("name") or "").strip()
    brand = _infer_brand(manufacturer, model, title)

    # Chỉ lấy tên Tỉnh/Thành phố, tuyệt đối không lấy tên đại lý/SĐT/địa chỉ chi tiết
    shop_outer = car.get("shop") or {}
    shop_inner = shop_outer.get("shop") or {}
    province = (shop_inner.get("address") or {}).get("province") or {}

    return {
        "source": SOURCE,
        "listing_id": str(car.get("id") or car.get("mongoId") or "").strip(),
        "url": url,
        "title": title,
        "brand": brand,
        "model": model,
        "year": additional.get("year"),
        "posted_at": _posted_date(car.get("postedAt")),
        "price_vnd": car.get("price"),
        "km": km,
        "fuel": ((additional.get("fuel") or {}).get("type") or "").strip(),
        "transmission": ((additional.get("gear") or {}).get("name") or "").strip(),
        "city": (province.get("label") or "").strip(),
        "origin": ((additional.get("origin") or {}).get("source") or "").strip(),
        "body_type": ((additional.get("figure") or {}).get("name") or "").strip(),
        "seats": seats,
        "engine_l": _extract_engine_l(title),
        "color": ((additional.get("color") or {}).get("color") or "").strip(),
    }

_CAPTCHA_MARKERS = ("captcha", "g-recaptcha", "cf-challenge", "verify you are human")

def _get_with_retry(url: str, max_tries: int = 3) -> requests.Response:
    """Gọi polite_get có tự thử lại khi rớt mạng/lỗi 5xx, dừng nếu gặp 403/CAPTCHA."""
    for attempt in range(1, max_tries + 1):
        try:
            resp = polite_get(url)
            if resp.status_code in (401, 403, 429):
                raise RuntimeError(f"HTTP {resp.status_code} tại {url}")
            if any(m in resp.text.lower() for m in _CAPTCHA_MARKERS):
                raise RuntimeError(f"Gặp CAPTCHA tại {url}")
            if resp.status_code in (500, 502, 503, 504) and attempt < max_tries:
                LOG.warning("HTTP %s tại %s (lần %d), nghỉ 5s...", resp.status_code, url, attempt)
                time.sleep(5)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            if attempt == max_tries:
                raise
            LOG.warning("Lỗi mạng %s (lần %d), nghỉ 3s: %s", url, attempt, exc)
            time.sleep(3)
    raise RuntimeError(f"Không tải được {url} sau {max_tries} lần thử")

def _load_existing_urls(path: Path) -> set[str]:
    """Đọc danh sách URL đã cào sẵn trong file CSV để chạy tiếp (resume)."""
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8", newline="") as f:
        return {row["url"].strip() for row in csv.DictReader(f) if row.get("url")}

def _is_complete(row: dict) -> bool:
    """Kiểm tra tin đăng có đủ 11 cột bắt buộc theo chuẩn REQUIRED_FIELDS."""
    for field in REQUIRED_FIELDS:
        val = row.get(field)
        if val is None or str(val).strip() == "":
            return False
    return True

def crawl(target: int, out_path: Path) -> int:
    """Chạy thu thập dữ liệu xe cũ Carpla từ sitemap tới khi đạt đủ `target` dòng."""
    seen_urls = _load_existing_urls(out_path)
    total_saved = len(seen_urls)
    if total_saved >= target:
        LOG.info("File %s đã có sẵn %d dòng (đạt mục tiêu %d).", out_path, total_saved, target)
        return total_saved

    LOG.info("Đang tải sitemap từ %s ...", START_URL)
    sitemap_resp = _get_with_retry(START_URL)
    candidates = parse_listing_page(sitemap_resp.text)
    pending_urls = list(dict.fromkeys(item["url"] for item in candidates if item["url"] not in seen_urls))
    random.shuffle(pending_urls)  # Xáo trộn để lấy đa dạng các đời xe & hãng xe
    LOG.info("Tìm thấy %d URL xe cũ hợp lệ (%d URL chưa cào).", len(candidates), len(pending_urls))

    for idx, url in enumerate(pending_urls, start=1):
        if total_saved >= target:
            break
        try:
            resp = _get_with_retry(url)
        except requests.RequestException as exc:
            LOG.warning("Bỏ qua %s do lỗi: %s", url, exc)
            continue

        row = parse_detail_page(resp.text, url)
        if not row or not _is_complete(row):
            continue

        added = append_rows(out_path, [row])
        if added > 0:
            seen_urls.add(url)
            total_saved += added
            if total_saved % 20 == 0 or total_saved == target:
                LOG.info("[%d/%d] Đã lưu %d xe sạch (đang duyệt %d/%d)", total_saved, target, total_saved, idx, len(pending_urls))

    LOG.info("Hoàn tất! Tổng số dòng trong %s: %d", out_path, total_saved)
    return total_saved

def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Crawl dữ liệu ô tô cũ trên Carpla.vn")
    parser.add_argument("--target", type=int, default=800, help="Số lượng xe sạch mục tiêu (mặc định: 800)")
    parser.add_argument("--out", type=Path, default=Path("data/v2/raw/carpla_raw.csv"), help="Đường dẫn file CSV đầu ra")
    args = parser.parse_args(argv)
    crawl(target=args.target, out_path=args.out)

if __name__ == "__main__":
    main()
