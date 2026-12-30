"""Xếp hạng thăm dò trên train và danh sách cột xuất CSV của PR #11."""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Raw input attributes in the v2 pipeline. Target and group are never X columns.
SELECTED_COLUMNS = [
    "brand", "year", "fuel", "body_type", "model", "engine_l", "km", "seats",
    "transmission", "drivetrain", "engine_category", "origin", "color",
    "km_category", "city", "car_age", "km_per_year", "price_vnd", "group_id",
]
EXCLUDED = {"price_vnd", "new_price_vnd", "listing_id", "url", "title", "group_id"}
BASE_LABELS = ["brand", "fuel", "transmission", "origin", "body_type", "drivetrain", "color"]
IMPORTANCE_ORDER = BASE_LABELS + ["engine_category", "km_category"]
EXPORT_ORDER = IMPORTANCE_ORDER.copy()

def rank_features(X_train: pd.DataFrame, y_train: pd.Series, source_columns,
                  *, n_estimators: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit duy nhất trên train, cộng độ quan trọng của các cột one-hot theo biến gốc."""
    if not X_train.index.equals(y_train.index):
        raise ValueError("X_train và y_train cần cùng index.")
    eligible = sorted(set(source_columns) - EXCLUDED, key=len, reverse=True)

    def original_attribute(name):
        # ColumnTransformer prefixes branch names such as numeric__year.
        # Check raw name first so values like fuel___missing__ are not split on "__".
        for candidate in (name, name.split("__", 1)[-1]):
            for col in eligible:
                if candidate == col or candidate.startswith(col + "_"):
                    return col
        raise ValueError(f"Cột không thuộc tập đặc trưng thăm dò: {name}")

    original = [original_attribute(name) for name in X_train.columns]
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    encoded = pd.DataFrame({
        "Encoded feature": X_train.columns,
        "Feature importance": model.feature_importances_,
        "Thuộc tính gốc": original,
    })
    totals = encoded.groupby("Thuộc tính gốc")["Feature importance"].sum()
    result = pd.DataFrame({"Thuộc tính": source_columns})
    result["Feature importance"] = result["Thuộc tính"].map(totals).fillna(0.0)
    result["Ghi chú"] = result["Thuộc tính"].map(
        lambda col: "Không dùng làm X" if col in EXCLUDED else ""
    )
    return result.sort_values("Feature importance", ascending=False, ignore_index=True), encoded
