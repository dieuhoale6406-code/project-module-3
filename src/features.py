"""Stateless, row-level feature engineering shared by models and the API."""
from __future__ import annotations

import numpy as np
import pandas as pd

ELECTRIC_FUELS = {"điện", "electric", "ev", "điện thuần"}


def _text_key(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.casefold()


def _observation_year(frame: pd.DataFrame) -> pd.Series:
    """Use listing date first, crawl date as fallback, then current year for API rows."""
    index = frame.index
    posted = pd.to_datetime(frame["posted_at"], errors="coerce") if "posted_at" in frame else pd.Series(pd.NaT, index=index)
    crawled = pd.to_datetime(frame["crawled_at"], errors="coerce") if "crawled_at" in frame else pd.Series(pd.NaT, index=index)
    observed = posted.combine_first(crawled)
    years = observed.dt.year.astype("float64")
    return years.fillna(float(pd.Timestamp.now().year))


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add ``car_age``, ``km_per_year``, ``km_category`` and ``engine_category``.

    ``car_age`` uses the year in ``posted_at``; where it is missing, ``crawled_at``
    is used. Raw API rows without either date use the current calendar year.
    Values that would produce a negative age become missing. Electric cars receive
    their own engine category even when ``engine_l`` is absent. No ``is_imported``
    flag is generated.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("add_features expects a pandas DataFrame.")
    result = frame.copy()
    missing_numeric = pd.Series(np.nan, index=result.index, dtype="float64")
    year = pd.to_numeric(result["year"], errors="coerce") if "year" in result else missing_numeric.copy()
    km = pd.to_numeric(result["km"], errors="coerce") if "km" in result else missing_numeric.copy()
    engine = pd.to_numeric(result["engine_l"], errors="coerce") if "engine_l" in result else missing_numeric.copy()
    fuel = _text_key(result["fuel"]) if "fuel" in result else pd.Series(np.nan, index=result.index, dtype="object")
    electric = fuel.isin(ELECTRIC_FUELS).fillna(False).astype(bool)
    # Electric cars do not have a combustion-engine displacement feature.
    if "engine_l" in result:
        result.loc[electric, "engine_l"] = np.nan
        engine = pd.to_numeric(result["engine_l"], errors="coerce")
    observed_year = _observation_year(result)
    age = observed_year - year
    age = age.where(age >= 0)
    result["car_age"] = age.astype("float64")

    denominator = age.clip(lower=1)
    result["km_per_year"] = km / denominator

    km_category = pd.Series(np.nan, index=result.index, dtype="object")
    km_category.loc[km < 20_000] = "very low"
    km_category.loc[(km >= 20_000) & (km < 50_000)] = "low"
    km_category.loc[(km >= 50_000) & (km < 100_000)] = "medium"
    km_category.loc[(km >= 100_000) & (km <= 150_000)] = "high"
    km_category.loc[km > 150_000] = "very high"
    result["km_category"] = km_category

    engine_category = pd.Series(np.nan, index=result.index, dtype="object")
    engine_category.loc[electric] = "electric"
    combustion = (~electric) & engine.notna()
    engine_category.loc[combustion & (engine < 1.5)] = "under 1.5l"
    engine_category.loc[combustion & (engine >= 1.5) & (engine < 2.0)] = "1.5-2l"
    engine_category.loc[combustion & (engine >= 2.0) & (engine <= 3.0)] = "2-3l"
    engine_category.loc[combustion & (engine > 3.0)] = "over 3l"
    result["engine_category"] = engine_category
    return result
