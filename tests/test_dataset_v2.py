"""Kiểm tra bộ dữ liệu và tài liệu đã đóng gói, không truy cập mạng."""
from pathlib import Path
import shutil

import pandas as pd

from data import profile_dataset
from data.collection.common import COMMON_FIELDS


DATA = Path(__file__).resolve().parents[1] / "data/v2"


def test_v2_published_dates_and_unique_keys():
    frame = pd.read_csv(DATA / "processed/cars_merged.csv", dtype={"listing_id": "string"})
    assert frame.columns.tolist() == COMMON_FIELDS + ["new_price_vnd", "new_price_level", "group_id"]
    assert frame[["group_id", "source", "listing_id", "url", "crawled_at"]].notna().all().all()
    assert not frame.duplicated(["source", "listing_id"]).any()
    assert not frame.url.duplicated().any()
    published = pd.to_datetime(frame.posted_at.dropna(), format="%Y-%m-%d", errors="raise")
    assert published.dt.year.ge(frame.year.loc[published.index]).all()
    assert published.le(pd.to_datetime(frame.crawled_at.loc[published.index])).all()
    assert len(published) > 0


def test_v2_raw_reproduces_published_csv_and_both_reports(tmp_path):
    for directory in ("raw", "processed"):
        shutil.copytree(DATA / directory, tmp_path / directory)
    # generate đối chiếu cả CSV với kết quả của build_merged.
    profile_dataset.generate(tmp_path)
    for name in ("data_dictionary.md", "data_quality_report.md"):
        assert (tmp_path / name).read_text(encoding="utf-8") == (DATA / name).read_text(encoding="utf-8")
