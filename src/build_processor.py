"""Reusable train-fitted tabular processor for notebook CSV exports."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import GROUP_COL, TARGET, _clean_value, build_preprocessor, normalize_text_columns


def inspect_outliers(train: pd.DataFrame):
    """Compute train-only IQR fences. Flags are for review, not deletion."""
    numeric = train.select_dtypes(include="number").drop(columns="is_imported", errors="ignore")
    if numeric.empty:
        raise ValueError("No numeric columns available for IQR inspection.")
    mask = pd.Series(False, index=train.index)
    thresholds, details = [], []
    for col, values in numeric.items():
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            continue
        q1, q3 = finite.quantile([0.25, 0.75]); iqr = q3-q1
        low, high = q1-1.5*iqr, q3+1.5*iqr
        extremes = finite[(finite < low) | (finite > high)]
        thresholds.append({"Cột":col,"Q1":q1,"Q3":q3,"IQR":iqr,"Ngưỡng dưới":low,"Ngưỡng trên":high,"Số outlier":len(extremes)})
        details.extend({"Index dòng":idx,"Cột":col,"Giá trị outlier":value,"Ngưỡng dưới":low,"Ngưỡng trên":high} for idx,value in extremes.items())
        mask |= values.notna() & ((values < low) | (values > high) | ~np.isfinite(values))
    return pd.DataFrame(thresholds), mask, details


def encode_export_frames(
    train: pd.DataFrame,
    other: pd.DataFrame,
    *,
    onehot_order: Iterable[str] = (),
    use_standard_scaler: bool = False,
    log1p_columns: Iterable[str] = (),
    freq_columns: Iterable[str] = ("model", "city"),
    min_frequency: int | None = None,
):
    """Fit imputation/encoders/scaler on train and transform a matching frame."""
    if not train.columns.equals(other.columns) or not train.columns.is_unique:
        raise ValueError("Input frames must have matching, unique columns.")
    if {TARGET, GROUP_COL, "listing_id", "url", "title"} & set(train):
        raise ValueError("Separate target, group and identifier fields before encoding.")
    left, right = train.copy(), other.copy()
    median = [c for c in ["engine_l", "km", "seats", "doors", "car_age", "km_per_year"] if c in left]
    unknown = [c for c in ["color", "origin", "body_type", "drivetrain"] if c in left]
    freq = [c for c in freq_columns if c in left]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if median:
        left[median] = imputer.fit_transform(left[median])
        right[median] = imputer.transform(right[median])
    log_columns = [c for c in log1p_columns if c in left.columns]
    for column in log_columns:
        for frame in (left, right):
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.dropna().lt(0).any():
                raise ValueError(f"log1p requires nonnegative values; found a negative value in {column}.")
            frame[column] = np.log1p(values)
    for frame in (left, right):
        for column in frame.select_dtypes(include=["object", "string", "category"]).columns:
            frame[column] = frame[column].map(_clean_value)
        for column in unknown:
            frame[column] = frame[column].fillna("unknown")
    text = left.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for column in text:
        for frame in (left, right):
            frame[column] = frame[column].fillna("__missing__").astype(str)
    mappings = {}
    for column in freq:
        mappings[column] = left[column].value_counts(normalize=True, dropna=False).to_dict()
        for frame in (left, right):
            frame[column] = frame[column].map(mappings[column]).fillna(0.0).astype(float)
    onehot = [c for c in onehot_order if c in text and c not in freq]
    onehot += [c for c in text if c not in freq and c not in onehot]
    if min_frequency is not None:
        encoder = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_frequency,
            sparse_output=False,
        )
    else:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if onehot:
        encoder.fit(left[onehot])
    names = encoder.get_feature_names_out(onehot).tolist() if onehot else []
    numeric = [c for c in left if c not in text and c not in freq]
    scaled_columns = numeric + freq
    scaler = StandardScaler() if use_standard_scaler and scaled_columns else None

    def assemble(frame):
        result = frame[numeric + freq].copy()
        if scaler is not None:
            # fit() is done once below on train output; transform uses same train statistics.
            result.loc[:, scaled_columns] = scaler.transform(result[scaled_columns])
        if onehot:
            indicators = pd.DataFrame(encoder.transform(frame[onehot]), index=frame.index, columns=names)
            result = pd.concat([result, indicators], axis=1)
        if not result.columns.is_unique or result.isna().any().any():
            raise ValueError("Encoded frame has duplicate columns or null values.")
        return result

    if scaler is not None:
        scaler.fit(left[scaled_columns])
    metadata = {
        "median_imputer":imputer,"median_columns":median,"unknown_columns":unknown,
        "onehot_encoder":encoder,"onehot_columns":onehot,"onehot_feature_names":names,
        "frequency_mapping":mappings,"frequency_columns":freq,"standard_scaler":scaler,
        "scaled_columns":scaled_columns if scaler is not None else [],
        "use_standard_scaler":bool(use_standard_scaler),
        "log1p_columns":log_columns,
    }
    return assemble(left), assemble(right), metadata


class DataFrameProcessor:
    """Fitted-on-train transform for selected train/test DataFrame pairs."""
    def __init__(
        self,
        *,
        use_standard_scaler: bool = False,
        log1p_columns=(),
        freq_columns=("model", "city"),
        min_frequency: int | None = None,
    ):
        self.use_standard_scaler = use_standard_scaler
        self.log1p_columns = tuple(log1p_columns)
        self.freq_columns = tuple(freq_columns)
        self.min_frequency = min_frequency

    def fit_transform(self, train: pd.DataFrame, other: pd.DataFrame, *, onehot_order=()):
        return encode_export_frames(
            train, other, onehot_order=onehot_order,
            use_standard_scaler=self.use_standard_scaler,
            log1p_columns=self.log1p_columns,
            freq_columns=self.freq_columns,
            min_frequency=self.min_frequency,
        )


def build_processor(
    use_standard_scaler: bool = False,
    *,
    include_km_per_year: bool = True,
    log1p_columns=(),
    freq_columns=("model", "city"),
    min_frequency: int | None = None,
):
    """Build the reusable CSV processor; scaler/log transforms are configurable."""
    # Keep the model-oriented preprocessor available from this module too.
    processor = DataFrameProcessor(
        use_standard_scaler=use_standard_scaler,
        log1p_columns=log1p_columns,
        freq_columns=freq_columns,
        min_frequency=min_frequency,
    )
    processor.model_preprocessor = build_preprocessor(
        use_standard_scaler=use_standard_scaler,
        include_km_per_year=include_km_per_year,
    )
    return processor
