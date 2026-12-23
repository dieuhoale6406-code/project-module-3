"""Gộp CSV thô của các nguồn thành 1 bảng sạch: data/processed/cars_merged.csv.

Chuẩn hóa từng tin, loại tin lỗi và gán nhóm trước khi tách train/test.
Giá rao được dùng để nhận diện tin đăng lại. Không dùng group_id làm đầu vào mô hình.
Điền thiếu theo thống kê, encode và scale chỉ thực hiện trong từng fold huấn luyện.

Chạy (từ thư mục gốc dự án):
    python -m data.merge_sources            # in số dòng còn lại sau từng bước, theo nguồn
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/cars_merged.csv")

# Khoảng hợp lệ (tài liệu dự án, mục 3.1)
PRICE_MIN, PRICE_MAX = 50_000_000, 20_000_000_000
YEAR_MIN = 1980
KM_MAX = 1_000_000                 # trên mức này coi là nhập sai -> để trống
MAX_PASSENGER_SEATS = 9            # > 9 chỗ là xe khách, ngoài phạm vi bài toán

# Cùng một xe đăng trên nhiều trang: cùng hãng, dòng, năm; km lệch <= 1.000; giá lệch <= 5%
GROUP_KM_TOL, GROUP_PRICE_TOL = 1_000, 0.05

BRAND_ALIASES = {"landrover": "land-rover", "mercedes": "mercedes-benz", "mercedesbenz": "mercedes-benz",
                 "vin-fast": "vinfast", "rolls-royce": "rolls-royce", "rollsroyce": "rolls-royce"}
CITY_ALIASES = {"hcm": "Hồ Chí Minh", "tphcm": "Hồ Chí Minh", "hochiminh": "Hồ Chí Minh",
                "saigon": "Hồ Chí Minh", "hanoi": "Hà Nội", "daklak": "Đắk Lắk", "daknong": "Đắk Nông"}
CITY_PREFIX = re.compile(r"^(?:thành phố|tỉnh|tp\.?)\s*", re.I)
TRUCK_PATTERN = re.compile(
    r"\b(?:xe tải|tải thùng|thùng kín|thùng lửng|thùng bạt|đầu kéo|xe ben|xe khách|"
    r"xe bus|xe buýt|xe chuyên dụng|rơ ?moóc)\b", re.I)


# ---------------------------------------------------------------- tiện ích chuỗi
def _ascii(text: str) -> str:
    """Bỏ dấu tiếng Việt: 'Điện' -> 'Dien'."""
    text = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _key(value) -> str | None:
    """Khoá so khớp: không dấu, chữ thường, gọn khoảng trắng."""
    if pd.isna(value):
        return None
    text = " ".join(_ascii(str(value)).lower().split())
    return text or None


def slug(value, aliases: dict[str, str] | None = None) -> str | None:
    """Tên hãng/dòng thống nhất giữa các nguồn: 'Mercedes Benz' / 'mercedes_benz' -> 'mercedes-benz'."""
    text = _key(value)
    if text is None:
        return None
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-") or None
    return (aliases or {}).get(text, text) if text else None


def model_key(model: str | None) -> str | None:
    """Khoá dòng xe bỏ dấu nối, để 'lx-570' (oto.com.vn) khớp 'lx570' (bonbanh)."""
    return model.replace("-", "") if isinstance(model, str) and model else None


# ---------------------------------------------------------------- đọc
def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Đọc mọi data/raw/*_raw.csv và nối lại (cột source cho biết tin từ đâu)."""
    # Backend chỉ dùng chuẩn hóa, không cần cài thư viện của crawler.
    from data.collection.crawl_bonbanh import LEGACY_FIELDS, listing_parts

    files = sorted(Path(raw_dir).glob("*_raw.csv"))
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


# ---------------------------------------------------------------- chuẩn hoá
def _fuel(value) -> str | None:
    k = _key(value)
    if not k:
        return None
    for needle, label in [("hybrid", "hybrid"), ("hybird", "hybrid"), ("dien", "điện"), ("electric", "điện"),
                          ("dau", "dầu"), ("diesel", "dầu"), ("xang", "xăng"), ("gasoline", "xăng")]:
        if needle in k:
            return label
    return None


def _transmission(value) -> str | None:
    k = _key(value)
    if not k:
        return None
    if any(s in k for s in ("tu dong", "hon hop", "automatic")) or k in {"at", "cvt", "dct"}:
        return "tự động"
    if any(s in k for s in ("so san", "so tay", "manual")) or k == "mt":
        return "số tay"
    return None


def _origin(value) -> str | None:
    k = _key(value)
    if not k or k in {"khac", "dang cap nhat", "khong ro", "unknown", "n/a", "?", "-"}:
        return None
    if any(s in k for s in ("trong nuoc", "lap rap", "viet nam")):
        return "trong nước"
    return "nhập khẩu"          # 'Nhập khẩu' hoặc tên nước (Chợ Tốt, Carpla ghi 'Thái Lan', 'Nhật Bản'…)


def _body_type(value) -> str | None:
    k = _key(value)
    if not k:
        return None
    rules = [(("suv", "cross"), "suv"), (("sedan",), "sedan"), (("hatchback",), "hatchback"),
             (("ban tai", "pickup", "pick-up", "pick up"), "pickup"), (("minivan", "mini van", "mpv"), "mpv"),
             (("coupe",), "coupe"), (("convertible", "cabriolet", "mui tran"), "convertible"),
             (("wagon",), "wagon"), (("van",), "van"), (("xe tai", "truck"), "truck")]
    for needles, label in rules:
        if any(n in k for n in needles):
            return label
    return None if k in {"khac", "khong ro", "dang cap nhat"} else k


def _city(value) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    name = " ".join(unicodedata.normalize("NFC", value).split())
    name = CITY_PREFIX.sub("", name).strip(" .-")
    alias = CITY_ALIASES.get(re.sub(r"[^a-z]", "", _key(name) or ""))
    return alias or name or None


def _observed_year(df: pd.DataFrame, current_year: int | None) -> int | pd.Series:
    """Áp dụng quy tắc theo năm thu thập từng tin để chạy lại ổn định qua các năm."""
    if current_year is not None:
        return current_year
    observed = pd.to_datetime(df.get("crawled_at"), format="mixed", errors="coerce")
    if observed is None or observed.isna().any():
        raise ValueError("Cần crawled_at hợp lệ hoặc chỉ định current_year cho lô dữ liệu cũ.")
    return observed.dt.year


def normalize_values(df: pd.DataFrame, current_year: int | None = None) -> pd.DataFrame:
    """Đưa các nguồn về cùng cách viết và đơn vị.

    brand/model: slug chữ thường không dấu ('mercedes-benz', 'corolla-cross');
    fuel về {xăng, dầu, hybrid, điện}; transmission về {tự động, số tay};
    origin về {trong nước, nhập khẩu}; body_type về nhãn chung (suv, sedan, pickup, mpv…);
    city về tên tỉnh không tiền tố ('TP.HCM' -> 'Hồ Chí Minh').
    Nhãn không nhận ra để trống, KHÔNG đoán. km vô lý (0 km với xe trên 1 năm tuổi,
    > 1 triệu km) cũng để trống.
    """
    year_now = _observed_year(df, current_year)
    out = df.copy()
    for col in ["price_vnd", "year", "km", "seats", "engine_l", "doors"]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["brand"] = out["brand"].map(lambda v: slug(v, BRAND_ALIASES))
    out["model"] = out["model"].map(slug)
    if "fuel" in out:
        out["fuel"] = out["fuel"].map(_fuel)
    if "transmission" in out:
        out["transmission"] = out["transmission"].map(_transmission)
    if "origin" in out:
        out["origin"] = out["origin"].map(_origin)
    if "body_type" in out:
        out["body_type"] = out["body_type"].map(_body_type)
    if "city" in out:
        out["city"] = out["city"].map(_city)
    for col in ["color", "interior_color"]:
        if col in out:
            out[col] = out[col].map(_key)
    out.loc[(out.year < YEAR_MIN) | (out.year > year_now), "year"] = np.nan
    if "posted_at" in out:
        posted = pd.to_datetime(out.posted_at, format="%Y-%m-%d", errors="coerce")
        valid = posted.dt.year.between(out.year, year_now)
        if "crawled_at" in out:
            collected = pd.to_datetime(out.crawled_at, format="mixed", errors="coerce")
            valid &= posted <= collected
        out["posted_at"] = posted.where(valid).dt.strftime("%Y-%m-%d")
    stale_zero = (out.km == 0) & (out.year < year_now - 1)
    out.loc[stale_zero | (out.km > KM_MAX) | (out.km < 0), "km"] = np.nan
    return out


# ---------------------------------------------------------------- lọc
def invalid_reasons(df: pd.DataFrame, current_year: int | None = None) -> pd.Series:
    """Trả về lý do đầu tiên khiến mỗi tin bị loại. Tin được giữ có giá trị NA."""
    year_now = _observed_year(df, current_year)
    title = df["title"].fillna("") if "title" in df else pd.Series("", index=df.index)
    seats = df["seats"] if "seats" in df else pd.Series(np.nan, index=df.index)
    body = df["body_type"] if "body_type" in df else pd.Series(None, index=df.index)
    reasons = pd.Series(pd.NA, index=df.index, dtype="string")
    for name, mask in [
        ("missing_price", df.price_vnd.isna()),
        ("missing_year", df.year.isna()),
        ("new_vehicle", (df.km == 0) & (df.year >= year_now)),
        ("price_out_of_range", ~df.price_vnd.between(PRICE_MIN, PRICE_MAX)),
        ("truck_or_bus", title.str.contains(TRUCK_PATTERN) | (seats > MAX_PASSENGER_SEATS) | (body == "truck")),
    ]:
        reasons.loc[reasons.isna() & mask] = name
    return reasons


def filter_invalid(df: pd.DataFrame, current_year: int | None = None) -> pd.DataFrame:
    """Giữ lại các tin hợp lệ theo đúng quy tắc dùng cho báo cáo chất lượng."""
    return df.loc[invalid_reasons(df, current_year).isna()].copy()


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ trùng trong cùng nguồn (theo source + listing_id)."""
    return df.drop_duplicates(subset=["source", "listing_id"])


# ---------------------------------------------------------------- giá xe mới
def add_new_price(df: pd.DataFrame, new_price_path: Path = RAW_DIR / "new_price.csv") -> pd.DataFrame:
    """Ghép new_price_vnd theo (brand, model) từ bảng giá xe mới, nếu có file.

    Tầng 1 'model': trung vị các phiên bản của đúng dòng xe. Tầng 2 'brand': trung vị cả hãng.
    Tầng 3 'none': để trống. Chỉ dùng bảng giá mới (không dùng giá rao) nên không rò rỉ.
    Số dòng không đổi sau khi ghép.
    """
    out = df.copy()
    out["new_price_vnd"] = np.nan
    out["new_price_level"] = "none"
    path = Path(new_price_path)
    if not path.exists():
        return out
    ref = pd.read_csv(path)
    ref["brand"] = ref["brand"].map(lambda v: slug(v, BRAND_ALIASES))
    ref["mkey"] = ref["model"].map(slug).map(model_key)
    ref["new_price_vnd"] = pd.to_numeric(ref["new_price_vnd"], errors="coerce")
    by_model = ref.groupby(["brand", "mkey"])["new_price_vnd"].median()
    by_brand = ref.groupby("brand")["new_price_vnd"].median()
    pairs = list(zip(out["brand"], out["model"].map(model_key)))
    model_price = pd.Series([by_model.get(p, np.nan) for p in pairs], index=out.index)
    brand_price = out["brand"].map(by_brand)
    out["new_price_vnd"] = model_price.fillna(brand_price)
    out.loc[brand_price.notna(), "new_price_level"] = "brand"
    out.loc[model_price.notna(), "new_price_level"] = "model"
    assert len(out) == len(df)
    return out


# ---------------------------------------------------------------- group_id
def make_group_id(df: pd.DataFrame) -> pd.DataFrame:
    """Gán group_id: các tin nghi là CÙNG 1 chiếc xe (cùng brand, model, year; km lệch ≤ 1.000;
    giá lệch ≤ 5%) có chung group_id, kể cả nối bắc cầu. Tin không biết km không được ghép.
    Mã nhóm = 'source:listing_id' nhỏ nhất trong nhóm (ổn định giữa các lần chạy).
    Dùng cho GroupShuffleSplit / GroupKFold để tránh rò rỉ."""
    out = df.copy()
    ids = (out["source"].astype(str) + ":" + out["listing_id"].astype(str)).tolist()
    parent = list(range(len(out)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    km, price = out["km"].to_numpy(float), out["price_vnd"].to_numpy(float)
    block = pd.DataFrame({"b": out["brand"].to_numpy(), "m": out["model"].map(model_key).to_numpy(),
                          "y": out["year"].to_numpy()})
    for _, idx in block.groupby(["b", "m", "y"], dropna=True).indices.items():
        idx = [i for i in idx if not np.isnan(km[i]) and not np.isnan(price[i])]
        for a_pos, a in enumerate(idx):
            for b in idx[a_pos + 1:]:
                if (abs(km[a] - km[b]) <= GROUP_KM_TOL
                        and abs(price[a] - price[b]) <= GROUP_PRICE_TOL * max(price[a], price[b])):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[rb] = ra
    roots = [find(i) for i in range(len(out))]
    label: dict[int, str] = {}
    for i, root in enumerate(roots):
        label[root] = min(label.get(root, ids[i]), ids[i])
    out["group_id"] = [label[r] for r in roots]
    return out


# ---------------------------------------------------------------- cả luồng
def _record(log: list | None, step: str, df: pd.DataFrame) -> None:
    if log is not None:
        log.append((step, {"total": len(df), **df["source"].value_counts().sort_index().to_dict()}))


def build_merged(raw_dir: Path = RAW_DIR, current_year: int | None = None, log: list | None = None) -> pd.DataFrame:
    """Giữ source và listing_id để đối chiếu các bản ghi với từng tệp thô.

    Thống nhất đơn vị và nhãn giữa các nguồn trước khi áp dụng quy tắc lọc.
    Mã tin chỉ duy nhất trong từng trang nên khóa bỏ trùng gồm cả source.
    Nếu phải suy thông số bằng thống kê từ tin rao, hãy fit trong từng fold ở src/.
    Giá mới là dữ liệu tham chiếu; một tin phải vẫn tương ứng với một dòng sau khi ghép.
    Giữ các bản đăng nghi cùng một xe ở cùng phía khi chia train và test.
    `log` (tuỳ chọn) nhận (tên bước, số dòng theo nguồn) sau mỗi bước.
    """
    from data.collection.common import COMMON_FIELDS

    raw_dir = Path(raw_dir)
    steps = [
        ("load", lambda _: load_raw(raw_dir)),
        ("normalize", lambda d: normalize_values(d, current_year)),
        ("filter", lambda d: filter_invalid(d, current_year)),
        ("dedupe", drop_duplicates),
        ("new_price", lambda d: add_new_price(d, raw_dir / "new_price.csv")),
        ("group_id", make_group_id),
    ]
    df = None
    for name, step in steps:
        df = step(df)
        _record(log, name, df)
    first = [c for c in COMMON_FIELDS if c in df] + ["new_price_vnd", "new_price_level", "group_id"]
    return df[first + [c for c in df.columns if c not in first]].reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = args.raw_dir.parent / "processed" / OUT_PATH.name
    steps: list = []
    merged = build_merged(args.raw_dir, log=steps)
    print(pd.DataFrame({name: counts for name, counts in steps}).fillna(0).astype(int).T.to_string())
    print(f"nhóm xe (group_id): {merged['group_id'].nunique()} | tin nghi đăng lại cùng một xe: "
          f"{len(merged) - merged['group_id'].nunique()}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(f"{len(merged)} dòng -> {args.out}")


if __name__ == "__main__":
    main()
