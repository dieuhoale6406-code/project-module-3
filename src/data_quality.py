"""Conservative checks for values that contradict basic vehicle-data rules."""
from __future__ import annotations

import pandas as pd

PRICE_MIN = 50_000_000
PRICE_MAX = 20_000_000_000


def find_definitely_invalid_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one audit row per value violating a hard domain constraint.

    IQR outliers are intentionally not considered invalid here: expensive luxury
    cars, older vehicles and high mileage can be legitimate observations.
    """
    records: list[dict] = []
    context_columns = [c for c in ["source", "listing_id", "brand", "model", "title"] if c in frame]

    def add(column: str, mask: pd.Series, reason: str) -> None:
        for idx in frame.index[mask.fillna(False)]:
            record = {"row_index": idx, "column": column, "value": frame.at[idx, column], "reason": reason}
            record.update({name: frame.at[idx, name] for name in context_columns})
            records.append(record)

    if "price_vnd" in frame:
        price = pd.to_numeric(frame["price_vnd"], errors="coerce")
        add("price_vnd", price.notna() & ((price < PRICE_MIN) | (price > PRICE_MAX)),
            f"Giá phải trong khoảng {PRICE_MIN:,}–{PRICE_MAX:,} VND theo miền dữ liệu dự án.")
    if "km" in frame:
        km = pd.to_numeric(frame["km"], errors="coerce")
        add("km", km.notna() & ((km < 0) | (km > 1_000_000)), "Số km âm hoặc vượt giới hạn đồng hồ 1.000.000 km.")
    if "year" in frame:
        year = pd.to_numeric(frame["year"], errors="coerce")
        posted = pd.to_datetime(frame["posted_at"], errors="coerce") if "posted_at" in frame else pd.Series(pd.NaT, index=frame.index)
        crawled = pd.to_datetime(frame["crawled_at"], errors="coerce") if "crawled_at" in frame else pd.Series(pd.NaT, index=frame.index)
        observed_year = posted.combine_first(crawled).dt.year
        add("year", year.notna() & ((year < 1980) | (observed_year.notna() & (year > observed_year))),
            "Năm xe < 1980 hoặc năm sản xuất sau năm đăng tin/thu thập.")
    if "engine_l" in frame:
        engine = pd.to_numeric(frame["engine_l"], errors="coerce")
        add("engine_l", engine.notna() & ((engine <= 0) | (engine > 10)), "Dung tích động cơ phải lớn hơn 0 và không vượt 10 lít.")
    if "seats" in frame:
        seats = pd.to_numeric(frame["seats"], errors="coerce")
        add("seats", seats.notna() & ((seats < 2) | (seats > 9)), "Xe trong phạm vi dự án phải có từ 2 đến 9 chỗ.")
    if "doors" in frame:
        doors = pd.to_numeric(frame["doors"], errors="coerce")
        add("doors", doors.notna() & ((doors <= 0) | (doors > 5)), "Số cửa phải từ 1 đến 5; 0 hoặc trên 5 là không hợp lý.")
    if not records:
        return pd.DataFrame(columns=["row_index", "column", "value", "reason", *context_columns])
    return pd.DataFrame(records)


def remove_definitely_invalid_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove rows with hard-invalid values and return (clean_frame, audit_log)."""
    report = find_definitely_invalid_values(frame)
    if report.empty:
        return frame.copy(), report
    bad_indices = report["row_index"].drop_duplicates()
    return frame.drop(index=bad_indices).copy(), report
