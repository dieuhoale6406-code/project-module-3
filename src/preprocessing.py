"""Shared feature preprocessing for notebooks, model training and the API."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import add_features

TARGET = "price_vnd"
GROUP_COL = "group_id"
NUMERIC_COLS = ["year", "km", "engine_l", "seats", "car_age", "km_per_year"]
LOW_CARD_CAT_COLS = [
    "brand", "model", "city", "fuel", "transmission", "origin", "body_type", "drivetrain",
    "color", "engine_category", "km_category",
]
HIGH_CARD_CAT_COLS: list[str] = []
RAW_FEATURE_COLS = [
    "brand", "model", "year", "km", "fuel", "origin", "transmission",
    "engine_l", "seats", "city", "body_type", "drivetrain", "color",
    "posted_at", "crawled_at",
]


def _clean_value(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    text = str(value).casefold()
    text = "".join(char if char.isalnum() or char.isspace() else " " for char in text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else np.nan


def _normalize_text_matrix(values: Any) -> np.ndarray:
    frame = pd.DataFrame(values)
    return frame.apply(lambda column: column.map(_clean_value)).to_numpy(dtype=object)


def normalize_text_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize text while preserving nulls; this operation has no fitted state."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("normalize_text_columns expects a pandas DataFrame.")
    result = frame.copy()
    columns = result.select_dtypes(include=["object", "string", "category"]).columns
    if len(columns):
        values = _normalize_text_matrix(result.loc[:, columns])
        for i, column in enumerate(columns):
            result[column] = pd.Series(values[:, i], index=result.index, dtype="object")
    return result


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Map each category to its training-set frequency; unseen values map to zero."""

    def fit(self, X, y=None):
        array = np.asarray(X, dtype=object)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        self.n_features_in_ = array.shape[1]
        self.feature_names_in_ = np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        self.frequency_mappings_ = []
        for j in range(self.n_features_in_):
            values = pd.Series([_clean_value(value) for value in array[:, j]], dtype="object").fillna("__missing__")
            self.frequency_mappings_.append(values.value_counts(normalize=True).to_dict())
        return self

    def transform(self, X):
        array = np.asarray(X, dtype=object)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} frequency columns, received {array.shape[1]}.")
        output = np.zeros(array.shape, dtype=float)
        for j, mapping in enumerate(self.frequency_mappings_):
            values = pd.Series([_clean_value(value) for value in array[:, j]], dtype="object").fillna("__missing__")
            output[:, j] = values.map(mapping).fillna(0.0).to_numpy(dtype=float)
        return output

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


def build_preprocessor(
    use_standard_scaler: bool = False,
    *,
    include_km_per_year: bool = True,
) -> ColumnTransformer:
    """Build a fold-safe transformer for the engineered vehicle columns.

    Numeric fields are median-imputed and optionally scaled. Listed categories are
    one-hot encoded. ``model`` and ``city`` use training-frequency encoding. Keep
    this object inside a model Pipeline so every CV fold fits its own mappings.
    """
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
    ]
    if use_standard_scaler:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    numeric_columns = NUMERIC_COLS if include_km_per_year else [c for c in NUMERIC_COLS if c != "km_per_year"]
    categorical = Pipeline([
        ("normalize", FunctionTransformer(_normalize_text_matrix, validate=False, feature_names_out="one-to-one")),
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
    ])
    frequency = Pipeline([
        ("normalize", FunctionTransformer(_normalize_text_matrix, validate=False, feature_names_out="one-to-one")),
        ("frequency", FrequencyEncoder()),
    ])
    transformers = [
        ("numeric", numeric, numeric_columns),
        ("categorical", categorical, LOW_CARD_CAT_COLS),
    ]
    if HIGH_CARD_CAT_COLS:
        transformers.append(("frequency", frequency, HIGH_CARD_CAT_COLS))
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_model_pipeline(
    estimator,
    use_standard_scaler: bool = False,
    *,
    include_km_per_year: bool = True,
) -> Pipeline:
    """Create one pipeline that accepts raw vehicle rows in notebooks and backend."""
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("preprocessor", build_preprocessor(
            use_standard_scaler=use_standard_scaler,
            include_km_per_year=include_km_per_year,
        )),
        ("model", estimator),
    ])
