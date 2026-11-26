"""Gộp CSV thô của các nguồn thành 1 bảng sạch: data/processed/cars_merged.csv.

Chỉ làm các bước KHÔNG học từ giá (không gây rò rỉ), nên được chạy trên toàn bộ dữ liệu
trước khi tách train/test. Điền thiếu theo thống kê, encode, scale... để trong Pipeline (src/).

Chạy (từ thư mục gốc dự án):
    python -m data.merge_sources
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from data.collection.crawl_bonbanh import LEGACY_FIELDS, listing_parts

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/cars_merged.csv")


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Đọc mọi data/raw/*_raw.csv và nối lại (cột source cho biết tin từ đâu)."""
    files = sorted(raw_dir.glob("*_raw.csv"))
    if not files:
        raise FileNotFoundError(f"Không có file *_raw.csv trong {raw_dir}")
    frames = []
    for path in files:
        frame = pd.read_csv(path, dtype={"listing_id": "string"})
        if list(frame.columns) == LEGACY_FIELDS:
            frame["source"] = "bonbanh"
            parts = frame["url"].fillna("").map(listing_parts)
            frame["model"] = parts.map(lambda value: value[1] if value else None)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def normalize_values(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hoá cách viết: brand/model chữ thường không dấu cách thừa;
    fuel về {xăng, dầu, hybrid, điện}; transmission về {tự động, số tay};
    city về tên tỉnh chuẩn; origin về {trong nước, nhập khẩu}."""
    raise NotImplementedError


def filter_invalid(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ tin thiếu giá/năm, xe mới (km = 0 và năm hiện tại), giá ngoài khoảng hợp lý."""
    raise NotImplementedError


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ trùng trong cùng nguồn (theo source + listing_id)."""
    return df.drop_duplicates(subset=["source", "listing_id"])


def fill_model_specs(df: pd.DataFrame) -> pd.DataFrame:
    """Bổ sung thông số từ bảng tra độc lập khi xác định được đúng phiên bản xe."""
    raise NotImplementedError


def add_new_price(df: pd.DataFrame, new_price_path: Path = RAW_DIR / "new_price.csv") -> pd.DataFrame:
    """Ghép new_price_vnd theo (brand, model) từ bảng giá xe mới, nếu có file."""
    raise NotImplementedError


def make_group_id(df: pd.DataFrame) -> pd.DataFrame:
    """Gán group_id: các tin nghi là CÙNG 1 chiếc xe đăng trên nhiều trang
    (cùng brand, model, year; km lệch ít; giá lệch <= 5%) có chung group_id.
    Dùng cho GroupShuffleSplit / GroupKFold để tránh rò rỉ."""
    raise NotImplementedError


def build_merged(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Giữ source và listing_id để đối chiếu các bản ghi với từng tệp thô.

    Thống nhất đơn vị và nhãn giữa các nguồn trước khi áp dụng quy tắc lọc.
    Mã tin chỉ duy nhất trong từng trang nên khóa bỏ trùng gồm cả source.
    Nếu phải suy thông số bằng thống kê từ tin rao, hãy fit trong từng fold ở src/.
    Giá mới là dữ liệu tham chiếu; một tin phải vẫn tương ứng với một dòng sau khi ghép.
    Giữ các bản đăng nghi cùng một xe ở cùng phía khi chia train và test.
    """
    df = load_raw(raw_dir)
    df = normalize_values(df)
    df = filter_invalid(df)
    df = drop_duplicates(df)
    df = fill_model_specs(df)
    df = add_new_price(df, raw_dir / "new_price.csv")
    return make_group_id(df)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()
    merged = build_merged()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(f"{len(merged)} dòng -> {args.out}")
