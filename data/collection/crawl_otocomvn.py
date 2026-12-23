"""Crawler tin rao bán ô tô cũ trên Oto.com.vn.

Chỉ thu thập thông tin xe và địa điểm đăng tin; không lưu dữ liệu người bán.
Chạy từ thư mục gốc dự án:
    python -m data.collection.crawl_otocomvn --target 800
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import time
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from requests import RequestException

from data.collection.common import append_rows, polite_get
from data.collection.posted import parse_posted_at

SOURCE = "otocomvn"
BASE_URL = "https://oto.com.vn/mua-ban-xe"
START_URL = BASE_URL + "/p{page}"
LOG = logging.getLogger(__name__)
AD_TYPES = ("Car", "Vehicle", "Product", "Offer", "ClassifiedAd")


def _number(text: str | None) -> int | None:
    """Đọc số nguyên định dạng Việt Nam, ví dụ 120.000 km."""
    if not text:
        return None
    digits = re.sub(r"\D", "", text)
    return int(digits) if digits else None


def _price_vnd(text: str | None) -> int | None:
    """Chuyển giá dạng '4 tỉ 450 triệu' hoặc '129 triệu' thành VND."""
    if not text:
        return None
    normalized = text.lower().replace(",", ".").strip()
    total = 0.0
    found = False
    for value, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(tỷ|tỉ|triệu|trăm nghìn|nghìn)", normalized):
        amount = float(value)
        multiplier = {
            "tỷ": 1_000_000_000, "tỉ": 1_000_000_000,
            "triệu": 1_000_000, "trăm nghìn": 100_000, "nghìn": 1_000,
        }[unit]
        total += amount * multiplier
        found = True
    return round(total) if found else None


def _clean_city(text: str | None) -> str | None:
    if not text:
        return None
    # Tin thường ghi "quận/huyện - tỉnh/thành"; giữ tỉnh/thành ở vế cuối.
    parts = [part.strip() for part in text.split("-") if part.strip()]
    return parts[-1] if parts else None


def _normalize_fuel(text: str | None) -> str | None:
    if not text:
        return None
    value = text.strip()
    lowered = value.lower()
    if "xăng" in lowered:
        return "Xăng"
    if "dầu" in lowered or "diesel" in lowered:
        return "Dầu"
    if "hybrid" in lowered:
        return "Hybrid"
    if "điện" in lowered:
        return "Điện"
    return value


def _title_parts(title: str, tinrao: str) -> tuple[int | None, str | None, str | None]:
    year_match = re.match(r"\s*(\d{4})\s*-\s*(.+?)\s*", title)
    year = int(year_match.group(1)) if year_match else None
    values = [part.strip() for part in tinrao.split(".")]
    brand = values[0] if len(values) > 1 and values[0] else None
    model = values[1] if len(values) > 2 and values[1] else None
    if not brand and year_match:
        rest = year_match.group(2)
        brand = rest.split(" - ", 1)[0].strip() or None
    return year, brand, model


def extract_engine_l(title: str) -> float | None:
    """Tách dung tích lít từ phần tên xe trong tiêu đề, không đọc phần mô tả tin."""
    vehicle_name = re.sub(r"^\s*\d{4}\s*[-–]\s*", "", title.strip())
    vehicle_name = re.split(r"\s+-\s+", vehicle_name, maxsplit=1)[0]
    match = re.search(r"(?<!\d)(\d{1,2}[.,]\d{1,2})\s*(?:l(?:itre|iter)?\b)?", vehicle_name, re.I)
    return float(match.group(1).replace(",", ".")) if match else None


def _publication_day(node, *, detail: bool = False) -> str | None:
    """Chỉ lấy ngày công bố rõ ràng của tin. Không dùng ngày ảnh hay ngày cập nhật."""
    if day := parse_posted_at(node.get("data-posted-at")):
        return day
    for tag in node.select(
        '[data-posted-at], time[pubdate], meta[property="article:published_time"], '
        '[itemprop="datePosted"], [itemprop="datePublished"]'
    ):
        if detail and tag.find_parent(class_="item-car"):
            continue  # tin khác được gợi ý trên trang chi tiết
        scope = tag.find_parent(attrs={"itemtype": True})
        if scope and scope["itemtype"].rstrip("/").rsplit("/", 1)[-1] not in AD_TYPES:
            continue
        raw = tag.get("data-posted-at") or tag.get("datetime") or tag.get("content")
        if day := parse_posted_at(raw or tag.get_text(strip=True)):
            return day
    if not detail:
        return None

    # Có thể có nhiều đối tượng JSON-LD. Không duyệt danh sách tin liên quan.
    days = set()
    for script in node.select('script[type="application/ld+json"]'):
        if script.find_parent(class_="item-car"):
            continue
        try:
            data = json.loads(script.string or "")
        except ValueError:
            continue
        items = data.get("@graph", [data]) if isinstance(data, dict) else data
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict) or item.get("@type") not in AD_TYPES:
                continue
            if day := parse_posted_at(item.get("datePosted") or item.get("datePublished")):
                days.add(day)
    return days.pop() if len(days) == 1 else None


def parse_listing_page(html: str) -> list[dict]:
    """Trích các trường có trên thẻ tin rao; chi tiết sẽ bổ sung thuộc tính xe."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for card in soup.select(".item-car[data-autoid]"):
        listing_id = str(card.get("data-autoid", "")).strip()
        link = card.select_one("h3.title a[href]") or card.select_one("a[href*='aidxc']")
        title_node = card.select_one(".car-name")
        title = title_node.get_text(" ", strip=True) if title_node else ""
        if not listing_id or not link or not title:
            continue

        year, brand, model = _title_parts(title, str(card.get("data-tinrao", "")))
        tags = [node.get_text(" ", strip=True) for node in card.select(".tag-list li")]
        km = _number(tags[0]) if tags else None
        fuel = _normalize_fuel(next((tag for tag in tags if tag.lower().startswith(("máy xăng", "máy dầu", "hybrid", "điện"))), None))
        transmission = next((tag for tag in tags if tag.lower().startswith("số ")), None)
        price_node = card.select_one(".price")
        city_node = card.select_one(".seller-location")
        rows.append({
            "source": SOURCE,
            "listing_id": listing_id,
            "posted_at": _publication_day(card),
            "url": urljoin(BASE_URL, link.get("href", "")),
            "title": title,
            "brand": brand,
            "model": model,
            "year": year,
            "engine_l": extract_engine_l(title),
            "price_vnd": _price_vnd(price_node.get_text(" ", strip=True) if price_node else None),
            "km": km,
            "fuel": fuel,
            "transmission": transmission,
            "city": _clean_city(city_node.get_text(" ", strip=True) if city_node else None),
        })
    return rows


def parse_detail_page(html: str) -> dict:
    """Đọc thông số trong mục 'Tình trạng xe' của trang chi tiết."""
    soup = BeautifulSoup(html, "html.parser")
    details: dict[str, object] = {}
    if posted := _publication_day(soup, detail=True):
        details["posted_at"] = posted
    labels = {
        "Năm SX": "year", "Nhiên liệu": "fuel", "Kiểu dáng": "body_type",
        "Km đã đi": "km", "Hộp số": "transmission", "Xuất xứ": "origin",
        "Tỉnh thành": "city",
        "Ngày đăng": "posted_at", "Ngày đăng tin": "posted_at",
    }
    for item in soup.select(".box-info-detail li"):
        if item.find_parent(class_="item-car"):
            continue
        label = item.select_one("label")
        if not label:
            continue
        key = labels.get(label.get_text(" ", strip=True).rstrip(":"))
        if not key:
            continue
        value = item.get_text(" ", strip=True)[len(label.get_text(" ", strip=True)):].strip()
        if key == "posted_at":
            if posted := parse_posted_at(value):
                details[key] = posted
        elif key == "year":
            details[key] = _number(value)
        elif key == "km":
            details[key] = _number(value)
        elif key == "city":
            details[key] = _clean_city(value)
        elif key == "fuel":
            details[key] = _normalize_fuel(value)
        else:
            details[key] = value or None
    return details


def _get(url: str):
    """Request lịch sự với retry giới hạn; không tìm cách vượt chặn truy cập."""
    for attempt in range(3):
        try:
            response = polite_get(url)
            if response.status_code in (401, 403, 429):
                raise PermissionError(f"Oto.com.vn từ chối request (HTTP {response.status_code}); dừng crawler.")
            response.raise_for_status()
            # Server hiện có thể khai báo sai charset ISO-8859-1.
            response.encoding = response.apparent_encoding or "utf-8"
            body_start = response.text[:20_000].lower()
            if any(marker in body_start for marker in ("captcha", "verify you are human", "access denied")):
                raise PermissionError("Oto.com.vn trả trang CAPTCHA hoặc từ chối truy cập; dừng crawler.")
            return response
        except PermissionError:
            raise
        except RequestException:
            if attempt == 2:
                raise
            pause = 2 ** attempt + random.uniform(0.5, 1.5)
            LOG.warning("Request lỗi, thử lại sau %.1fs: %s", pause, url)
            time.sleep(pause)
    raise RuntimeError("Request không thành công")


def crawl(target: int, out: Path, max_pages: int = 200) -> int:
    """Đảm bảo CSV có target dòng hợp lệ; bỏ các mã tin đã có khi tiếp tục crawl."""
    if target < 1 or max_pages < 1:
        raise ValueError("target và max_pages phải là số nguyên dương")
    out = Path(out)
    existing: set[str] = set()
    existing_count = 0
    if out.exists():
        import csv
        with out.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            existing = {str(row.get("listing_id", "")).strip() for row in reader if row.get("listing_id")}
            existing_count = len(existing)
    total = existing_count
    if total >= target:
        LOG.info("CSV đã có %d dòng; đạt mục tiêu %d, không cần tải thêm", total, target)
        return 0
    seen_urls: set[str] = set()
    for page in range(1, max_pages + 1):
        page_url = BASE_URL if page == 1 else START_URL.format(page=page)
        response = _get(page_url)
        listing_rows = parse_listing_page(response.text)
        LOG.info("Trang %d: tìm thấy %d tin", page, len(listing_rows))
        if not listing_rows:
            break

        for row in listing_rows:
            if row["listing_id"] in existing:
                continue
            url = row["url"]
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            try:
                detail_response = _get(url)
            except PermissionError:
                raise
            except RequestException as exc:
                LOG.warning("Không tải được chi tiết %s: %s", url, exc)
                continue
            row.update({key: value for key, value in parse_detail_page(detail_response.text).items() if value is not None})
            required = ("listing_id", "url", "title", "brand", "model", "year", "price_vnd", "km", "fuel", "transmission")
            if not all(row.get(key) not in (None, "") for key in required):
                LOG.info("Bỏ tin thiếu trường bắt buộc: %s", row.get("listing_id"))
                continue
            added = append_rows(out, [row])
            total += added
            if added:
                existing.add(row["listing_id"])
            if added:
                LOG.info("Đã có %d/%d tin hợp lệ trong CSV", total, target)
            if total >= target:
                return total
        if len(listing_rows) < 2:
            break
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=100, help="Số trang danh sách tối đa")
    parser.add_argument("--target", type=int, default=800, help="Mục tiêu tổng số tin hợp lệ trong CSV")
    parser.add_argument("--out", type=Path, default=Path("data/v2/raw/otocomvn_raw.csv"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    crawl(args.target, args.out, args.pages)
    LOG.info("Kết thúc thu thập vào %s", args.out)


if __name__ == "__main__":
    main()
