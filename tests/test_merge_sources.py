"""Kiểm tra các quy tắc gộp và luồng chạy trên bốn nguồn đã lưu."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data import merge_sources as ms
from data.collection.common import COMMON_FIELDS, append_rows
from src.splitting import split_by_car

YEAR = 2026


def cars(**cols):
    """DataFrame nhỏ; cột nào không truyền thì để trống."""
    n = len(next(iter(cols.values())))
    base = {"source": ["x"] * n, "listing_id": [str(i) for i in range(n)]}
    return pd.DataFrame({**base, **cols})


# ---------------------------------------------------------------- chuẩn hoá tên
@pytest.mark.parametrize("raw, slug", [
    ("Mercedes-Benz", "mercedes-benz"), ("mercedes_benz", "mercedes-benz"),
    ("Mercedes Benz", "mercedes-benz"), ("  VinFast ", "vinfast"),
    ("Land Rover", "land-rover"), ("landrover", "land-rover"),
    ("Corolla Cross", "corolla-cross"), ("corolla_cross", "corolla-cross"),
    ("Xpander Cross ", "xpander-cross"), ("Mỹ", "my"), (None, None), ("", None),
])
def test_slug_unifies_spelling_across_sources(raw, slug):
    assert ms.slug(raw, ms.BRAND_ALIASES) == slug


def test_model_key_ignores_separators_so_lx570_matches_lx_570():
    assert ms.model_key("lx-570") == ms.model_key("lx570") == "lx570"


# ---------------------------------------------------------------- chuẩn hoá giá trị
def test_normalize_maps_labels_of_every_source_to_one_vocabulary():
    df = cars(
        brand=["mercedes_benz", "Toyota", "Kia", "Ford", "Honda"],
        model=["c_class", "Corolla Cross", "Morning", "Ranger", "CR V"],
        fuel=["xăng", "Dầu", "Máy dầu", "Hybrid", "Điện"],
        transmission=["Số tự động", "Số tay", "Số sàn", "Tự động", "Số hỗn hợp"],
        origin=["Lắp ráp trong nước", "Nhập khẩu", "Việt Nam", "Thái Lan", "Đang cập nhật"],
        body_type=["SUV / Cross over", "Bán tải / Pickup", "Van/Minivan", "Sedan", "Crossover"],
        city=["TP.HCM", "Tp Hồ Chí Minh", "Thành phố Hà Nội", "Hà Nội", "Tỉnh Bình Dương"],
        year=["2020", 2021, 2019, 2018, 2022], km=["50000", 0, 30000, 2_000_000, 10],
        price_vnd=["500000000", 6e8, 7e8, 8e8, 9e8],
    )
    out = ms.normalize_values(df, current_year=YEAR)
    assert out.brand.tolist() == ["mercedes-benz", "toyota", "kia", "ford", "honda"]
    assert out.model.tolist() == ["c-class", "corolla-cross", "morning", "ranger", "cr-v"]
    assert out.fuel.tolist() == ["xăng", "dầu", "dầu", "hybrid", "điện"]
    assert out.transmission.tolist() == ["tự động", "số tay", "số tay", "tự động", "tự động"]
    assert out.origin.tolist()[:4] == ["trong nước", "nhập khẩu", "trong nước", "nhập khẩu"]
    assert pd.isna(out.origin.iloc[4])
    assert out.body_type.tolist() == ["suv", "pickup", "mpv", "sedan", "suv"]
    assert out.city.tolist() == ["Hồ Chí Minh", "Hồ Chí Minh", "Hà Nội", "Hà Nội", "Bình Dương"]
    assert out.year.dtype.kind in "if" and out.price_vnd.iloc[0] == 500_000_000


def test_normalize_marks_impossible_km_as_missing_instead_of_guessing():
    df = cars(brand=["a"] * 4, model=["b"] * 4, year=[2015, 2026, 2020, 2021],
              km=[0, 0, 10_000_000, 45_000], price_vnd=[1e9] * 4)
    km = ms.normalize_values(df, current_year=YEAR).km
    assert pd.isna(km.iloc[0])            # xe 2015 mà 0 km: người bán không điền
    assert km.iloc[1] == 0                # xe năm nay 0 km: xe mới, để bước lọc xử lý
    assert pd.isna(km.iloc[2])            # 10 triệu km: nhập sai
    assert km.iloc[3] == 45_000


def test_normalize_keeps_unknown_labels_missing():
    df = cars(brand=["a"], model=["b"], fuel=["Khác"], transmission=["?"], body_type=["Khác"],
              year=[2020], km=[1], price_vnd=[1e9])
    out = ms.normalize_values(df, current_year=YEAR)
    assert pd.isna(out.fuel.iloc[0]) and pd.isna(out.transmission.iloc[0]) and pd.isna(out.body_type.iloc[0])


def test_normalize_handles_muaban_spellings():
    # Muaban ghi sai chính tả 'Hybird', gọi MPV là 'Van/Mini Van'; tên tỉnh có hai cách bỏ dấu.
    df = cars(brand=["a"] * 3, model=["b"] * 3, fuel=["Hybird", "Xăng", "Dầu"],
              body_type=["Van/Mini Van", "Pick Up", "SUV/Crossover"],
              city=["Đắk Lắk", "Đăk Lăk", "Đắk Nông"], year=[2020] * 3, km=[1] * 3, price_vnd=[1e9] * 3)
    out = ms.normalize_values(df, current_year=YEAR)
    assert out.fuel.tolist() == ["hybrid", "xăng", "dầu"]
    assert out.body_type.tolist() == ["mpv", "pickup", "suv"]
    assert out.city.tolist() == ["Đắk Lắk", "Đắk Lắk", "Đắk Nông"]


# ---------------------------------------------------------------- lọc tin lỗi
def test_filter_drops_missing_price_or_year_new_cars_out_of_range_prices_and_trucks():
    df = ms.normalize_values(cars(
        brand=["toyota"] * 8, model=["vios"] * 7 + ["hiace"],
        title=["Vios"] * 6 + ["XE TẢI Isuzu QKR thùng kín", "Hiace"],
        year=[2020, None, 2026, 2020, 2020, 2020, 2020, 2020],
        km=[5e4, 5e4, 0, 5e4, 5e4, 5e4, 5e4, 5e4],
        price_vnd=[5e8, 5e8, 5e8, None, 3e7, 2.5e10, 5e8, 9e8],
        seats=[5, 5, 5, 5, 5, 5, 3, 16],
    ), current_year=YEAR)
    kept = ms.filter_invalid(df, current_year=YEAR)
    assert kept.listing_id.tolist() == ["0"]


def test_filter_keeps_nearly_new_car_from_previous_year():
    df = ms.normalize_values(cars(brand=["kia"], model=["k3"], year=[2025], km=[0], price_vnd=[6e8]),
                             current_year=YEAR)
    assert len(ms.filter_invalid(df, current_year=YEAR)) == 1


def test_does_not_impute_specs_across_groups_before_split(tmp_path):
    df = cars(brand=["toyota"] * 4, model=["vios"] * 4, year=[2019] * 4,
              body_type=["sedan", "sedan", "sedan", None], seats=[5, 5, 5, None],
              km=[10_000, 20_000, 30_000, 40_000], price_vnd=[4e8] * 4)
    df.to_csv(tmp_path / "test_raw.csv", index=False)
    out = ms.build_merged(tmp_path, current_year=YEAR)
    assert out.iloc[3][["body_type", "seats"]].isna().all()


def test_rules_use_each_observation_year_instead_of_system_clock():
    df = cars(brand=["kia"] * 4, model=["k3"] * 4, km=[0] * 4,
              year=[2020, 2020, 2020, 2020], price_vnd=[4e8] * 4,
              crawled_at=["2019-10-01", "2020-10-01", "2021-01-01", "2022-10-01"])
    normalized = ms.normalize_values(df)
    reasons = ms.invalid_reasons(normalized)
    assert reasons.dropna().tolist() == ["missing_year", "new_vehicle"]
    kept = ms.filter_invalid(normalized)
    assert kept.listing_id.tolist() == ["2", "3"]
    assert kept.km.iloc[0] == 0 and pd.isna(kept.km.iloc[1])


def test_invalid_observation_date_requires_explicit_reference_year():
    df = cars(brand=["kia"], model=["k3"], km=[0], year=[2020],
              price_vnd=[4e8], crawled_at=["bad"])
    with pytest.raises(ValueError, match="crawled_at"):
        ms.normalize_values(df)
    assert pd.isna(ms.normalize_values(df, current_year=YEAR).km.iloc[0])


# ---------------------------------------------------------------- giá xe mới
def test_add_new_price_without_file_adds_empty_columns(tmp_path):
    df = cars(brand=["toyota"], model=["vios"])
    out = ms.add_new_price(df, tmp_path / "new_price.csv")
    assert pd.isna(out.new_price_vnd.iloc[0]) and out.new_price_level.iloc[0] == "none"


def test_add_new_price_matches_model_then_brand_and_keeps_row_count(tmp_path):
    path = tmp_path / "new_price.csv"
    pd.DataFrame({
        "brand": ["Toyota", "Toyota", "Toyota", "Lexus"],
        "model": ["Vios", "Vios", "Corolla Cross", "LX 570"],
        "version": ["1.5E", "1.5G", "1.8V", "Base"],
        "new_price_vnd": [458e6, 545e6, 820e6, 8e9],
        "crawled_at": ["2026-12-09"] * 4,
    }).to_csv(path, index=False)
    df = cars(brand=["toyota", "toyota", "lexus", "bmw"], model=["vios", "innova", "lx570", "x5"])
    out = ms.add_new_price(df, path)
    assert len(out) == len(df)
    assert out.new_price_vnd.iloc[0] == pytest.approx(501.5e6)          # trung vị 2 phiên bản Vios
    assert out.new_price_level.tolist() == ["model", "brand", "model", "none"]
    assert out.new_price_vnd.iloc[1] == pytest.approx(545e6)            # trung vị cả hãng Toyota
    assert out.new_price_vnd.iloc[2] == 8e9                             # lx570 khớp 'LX 570'
    assert pd.isna(out.new_price_vnd.iloc[3])


# ---------------------------------------------------------------- group_id
def test_group_id_links_same_car_across_sources_within_tolerance():
    df = pd.DataFrame({
        "source": ["bonbanh", "otocomvn", "chotot", "muaban", "bonbanh"],
        "listing_id": ["1", "2", "3", "4", "5"],
        "brand": ["toyota"] * 5, "model": ["lx-570", "lx570", "lx570", "lx570", "vios"],
        "year": [2016] * 5,
        "km": [120_000, 120_800, 125_000, 120_500, 120_000],
        "price_vnd": [4.45e9, 4.5e9, 4.45e9, 3.9e9, 4.45e9],
    })
    g = ms.make_group_id(df).set_index("listing_id").group_id
    assert g["1"] == g["2"]                 # km lệch 800, giá lệch 1,1% -> cùng xe
    assert g["3"] != g["1"]                 # km lệch 5.000
    assert g["4"] != g["1"]                 # giá lệch > 5%
    assert g["5"] != g["1"]                 # khác dòng xe
    assert g["1"] == "bonbanh:1"            # mã nhóm ổn định, đọc được


def test_group_id_is_chained_and_every_row_has_one():
    df = pd.DataFrame({
        "source": ["a", "b", "c"], "listing_id": ["1", "1", "1"],
        "brand": ["kia"] * 3, "model": ["k3"] * 3, "year": [2020] * 3,
        "km": [10_000, 10_900, 11_800], "price_vnd": [5e8, 5.1e8, 5.2e8],
    })
    g = ms.make_group_id(df).group_id
    assert g.nunique() == 1 and g.notna().all()


def test_group_id_does_not_link_cars_with_unknown_km():
    df = pd.DataFrame({
        "source": ["a", "b"], "listing_id": ["1", "2"], "brand": ["kia"] * 2, "model": ["k3"] * 2,
        "year": [2020] * 2, "km": [np.nan, np.nan], "price_vnd": [5e8, 5e8],
    })
    assert ms.make_group_id(df).group_id.nunique() == 2


# ---------------------------------------------------------------- cả luồng
def test_build_merged_end_to_end(tmp_path):
    rows_a = [
        {"source": "bonbanh", "listing_id": "1", "url": "u", "title": "Toyota Vios 2020", "brand": "toyota",
         "model": "vios", "year": 2020, "price_vnd": 450_000_000, "km": 50_000, "fuel": "xăng",
         "transmission": "Số tự động", "body_type": "Sedan", "city": "TP.HCM"},
        {"source": "bonbanh", "listing_id": "2", "url": "u", "title": "Toyota Vios 2026", "brand": "toyota",
         "model": "vios", "year": YEAR, "price_vnd": 550_000_000, "km": 0, "fuel": "xăng",
         "transmission": "Số tự động"},
    ]
    rows_b = [
        {"source": "otocomvn", "listing_id": "9", "url": "u", "title": "2020 - Toyota Vios", "brand": "Toyota",
         "model": "Vios", "year": 2020, "price_vnd": 455_000_000, "km": 50_300, "fuel": "Xăng",
         "transmission": "Số tự động", "city": "Hồ Chí Minh"},
    ]
    append_rows(tmp_path / "bonbanh_raw.csv", rows_a)
    append_rows(tmp_path / "otocomvn_raw.csv", rows_b)
    log: list = []
    out = ms.build_merged(tmp_path, current_year=YEAR, log=log)
    assert len(out) == 2                                  # tin xe mới bị loại
    assert out.group_id.nunique() == 1                    # 2 tin cùng một xe ở 2 trang
    assert set(out.city) == {"Hồ Chí Minh"}
    assert {"group_id", "new_price_vnd", "new_price_level"} <= set(out.columns)
    assert out.columns[:2].tolist() == ["source", "listing_id"]
    assert [step for step, _ in log] == ["load", "normalize", "filter", "dedupe", "new_price", "group_id"]


def test_v2_keeps_cars_with_unreliable_publication_dates(tmp_path):
    dates = ["2024-03-01", None, "2019-05-01", "2025-05-02", "2024-02-30"]
    append_rows(tmp_path / "bonbanh_raw.csv", [
        dict(source="bonbanh", listing_id=str(i), brand="Toyota", model="Vios",
             title="Toyota Vios", year=2020, price_vnd=450_000_000, km=50000,
             posted_at=date, crawled_at="2025-05-01")
        for i, date in enumerate(dates)
    ])
    out = ms.build_merged(tmp_path)
    assert out.columns.tolist() == COMMON_FIELDS + ["new_price_vnd", "new_price_level", "group_id"]
    assert len(out) == 5
    assert out.posted_at.dropna().tolist() == ["2024-03-01"]


def test_four_source_build_is_reproducible_and_split_preserves_groups():
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    raw = ms.load_raw(raw_dir)
    out = ms.build_merged(raw_dir)
    pd.testing.assert_frame_equal(out, ms.build_merged(raw_dir))
    v1_fields = [field for field in COMMON_FIELDS if field != "posted_at"]
    assert out.columns.tolist() == v1_fields + ["new_price_vnd", "new_price_level", "group_id"]
    assert set(out.source) == {"bonbanh", "carpla", "muaban", "otocomvn"}
    assert not out.duplicated(["source", "listing_id"]).any()
    assert out[["group_id", "year", "listing_id", "price_vnd"]].notna().all().all()
    assert out.price_vnd.between(50_000_000, 20_000_000_000).all()
    assert out.new_price_vnd.isna().all()
    bad_km = raw.loc[(raw.source == "otocomvn") & (raw.km == 10_000_000), "listing_id"]
    repaired = out.loc[(out.source == "otocomvn") & out.listing_id.isin(bad_km), "km"]
    assert len(repaired) == 1 and repaired.isna().all()
    train, test = split_by_car(out)
    assert set(train.group_id).isdisjoint(test.group_id)
    assert len(train) + len(test) == len(out)
