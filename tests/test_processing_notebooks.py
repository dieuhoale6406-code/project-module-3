"""Kiểm tra các hàm dùng chung của notebook xử lý dữ liệu."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import add_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v2" / "processed"


def test_feature_engineering_preserves_export_and_input():
    raw = pd.read_csv(DATA / "cars_merged.csv", dtype={"listing_id": "string"})
    expected = pd.read_csv(DATA / "cars_with_engineered_features.csv", dtype={"listing_id": "string"})
    actual = add_features(raw)
    assert "km_category" not in raw
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_feature_boundaries_and_index():
    data = pd.DataFrame({
        "km": [19999, 20000, 50000, 100000, 150000, 150001, None],
        "engine_l": [0.9, 1, 1.5, 2, 3, 3.1, None],
        "origin": ["nhập khẩu", "trong nước", *([None] * 5)],
    }, index=range(20, 27))
    result = add_features(data)
    assert result.index.equals(data.index)
    assert result.km_category.dropna().tolist() == [
        "very low", "low", "medium", "high", "high", "very high"]
    assert result.engine_category.dropna().tolist() == [
        "under 1.5l", "under 1.5l", "1.5-2l", "2-3l", "2-3l", "over 3l"]
    assert result.km_category.iloc[-1] is not pd.NA and np.isnan(result.km_category.iloc[-1])
    assert result.engine_category.iloc[-1] is not pd.NA and np.isnan(result.engine_category.iloc[-1])


def test_importance_combines_dummies_and_excludes_target():
    from src.feature_selection import rank_features, SELECTED_COLUMNS

    x = pd.DataFrame({"engine_l": [1, 2] * 10, "fuel_dầu": [0, 1] * 10,
                      "fuel_xăng": [1, 0] * 10})
    y = pd.Series([10, 30] * 10)
    by_column, encoded = rank_features(x, y, ["engine_l", "fuel", "price_vnd", "group_id"],
                                       n_estimators=8)
    assert encoded["Thuộc tính gốc"].tolist() == ["engine_l", "fuel", "fuel"]
    scores = by_column.set_index("Thuộc tính")["Feature importance"]
    assert np.isclose(scores.sum(), 1)
    assert scores["price_vnd"] == scores["group_id"] == 0
    assert len(SELECTED_COLUMNS) == 19
    assert SELECTED_COLUMNS[-2:] == ["price_vnd", "group_id"]


def test_exploratory_ranking_does_not_open_holdout():
    path = ROOT / "data/data_processing/feature_selection.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert "rank_features(" in code
    assert "X_test" not in code and "y_test" not in code


def test_export_learning_is_train_only_and_columns_match():
    from src.build_processor import encode_export_frames

    train = pd.DataFrame({"km": [100., 300., 500.], "model": ["A", "A", "B"],
                          "brand": ["Kia", "Kia", "Honda"]}, index=[8, 9, 10])
    other = pd.DataFrame({"km": [np.nan, 1e6], "model": ["A", "new"],
                          "brand": ["Kia", "new"]}, index=[2, 3])
    left, right, meta = encode_export_frames(train, other)
    assert left.index.equals(train.index) and right.index.equals(other.index)
    assert left.columns.equals(right.columns)
    assert right.km.tolist() == [300., 1e6]
    assert right.model.tolist() == [2/3, 0.]
    assert "brand_new" not in right and meta["onehot_columns"] == ["brand"]
    assert pd.isna(other.loc[2, "km"])


def test_iqr_flags_keep_original_index_and_data():
    from src.build_processor import inspect_outliers

    frame = pd.DataFrame({"price_vnd": [100, 100, 120, 120, 1000],
                          "is_imported": [0, 0, 0, 1, 0]}, index=range(4, 9))
    thresholds, flagged, details = inspect_outliers(frame)
    assert thresholds["Cột"].tolist() == ["price_vnd"]
    assert flagged.index[flagged].tolist() == [8]
    assert details[0]["Index dòng"] == 8 and len(frame) == 5

