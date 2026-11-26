"""Thu thập ô tô đã sử dụng từ API công khai Chợ Tốt Xe.

Chạy từ gốc dự án: python -m data.collection.crawl_chotot --pages 4
"""
import argparse
import math
from pathlib import Path

from data.collection.common import append_rows, polite_get

SOURCE = "chotot"
START_URL = "https://gateway.chotot.com/v1/public/ad-listing"
PAGE_SIZE = 20

# Các cặp mã/nhãn đã đối chiếu với ad_params tại API chi tiết tin.
# Giữ trống các mã chưa đối chiếu để tránh biến mã danh mục thành thông số xe.
FUELS = {1: "Xăng", 2: "Dầu"}
GEARBOXES = {1: "Tự động", 2: "Số sàn"}
BODY_TYPES = {3: "SUV / Cross over", 4: "Hatchback"}
SEATS = {2: 5, 3: 7}


def parse_listing_page(payload: dict) -> list[dict]:
    """Đọc từng tin từ JSON, chỉ giữ thuộc tính xe dùng trong lược đồ chung."""
    if not isinstance(payload, dict) or not isinstance(payload.get("ads"), list):
        raise ValueError("Phản hồi Chợ Tốt thiếu danh sách ads")

    rows = []
    for ad in payload["ads"]:
        if not isinstance(ad, dict):
            continue
        if ad.get("category") != 2010 or ad.get("condition_ad") != 1:
            continue
        listing_id = ad.get("list_id")
        brand, model, year = ad.get("carbrand_name"), ad.get("carmodel_name"), ad.get("mfdate")
        price = ad.get("price")
        if not all((listing_id, brand, model, year)) or ad.get("is_price_not_valid"):
            continue
        if type(price) not in (int, float) or not math.isfinite(price) or price <= 0:
            continue
        # Tạo tiêu đề từ thông số có cấu trúc, tránh mang thông tin liên hệ vào CSV.
        # mileage là mã khoảng quãng đường. mileage_v2 mới là số km thực tế.
        rows.append({
            "source": SOURCE, "listing_id": str(listing_id), "url": f"{START_URL}/{listing_id}",
            "title": f"{brand} {model} {year}", "brand": brand, "model": model,
            "year": year, "price_vnd": price, "km": ad.get("mileage_v2"),
            "fuel": FUELS.get(ad.get("fuel")), "transmission": GEARBOXES.get(ad.get("gearbox")),
            "body_type": BODY_TYPES.get(ad.get("cartype")), "seats": SEATS.get(ad.get("carseats")),
            "city": ad.get("region_name"),
        })
    return rows


def crawl(pages: int, out: Path) -> int:
    offset, total = 0, 0
    for page in range(1, pages + 1):
        resp = polite_get(START_URL, params={"cg": 2010, "limit": PAGE_SIZE, "o": offset})
        resp.raise_for_status()
        payload = resp.json()
        rows = parse_listing_page(payload)
        if not payload["ads"]:
            break
        # Offset đếm cả xe mới và tin bị loại. Một trang toàn xe mới vẫn có trang kế.
        offset += len(payload["ads"])
        added = append_rows(out, rows)
        total += added
        print(f"Trang {page}: +{added} tin, tổng số tin mới {total}")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("data/raw/chotot_raw.csv"))
    args = parser.parse_args()
    if args.pages < 1:
        parser.error("--pages phải là số nguyên dương")
    crawl(args.pages, args.out)
