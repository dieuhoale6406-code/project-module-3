import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from src.error_analysis import error_by, residual_table
from src.explain import explain_one


def fitted():
    X = pd.DataFrame({"km": np.arange(100) * 1000, "fuel": ["xăng", "dầu"] * 50})
    y = 900e6 - X["km"] * 3000 + (X["fuel"] == "dầu") * 50e6
    prep = ColumnTransformer([("num", "passthrough", ["km"]), ("cat", OneHotEncoder(), ["fuel"])])
    pipe = make_pipeline(prep, LGBMRegressor(verbose=-1))
    return TransformedTargetRegressor(pipe, func=np.log1p, inverse_func=np.expm1).fit(X, y), X


def test_explain_one_groups_onehot_columns():
    model, X = fitted()
    result = explain_one(model, X.iloc[[0]])
    assert sorted(r["feature"] for r in result) == ["fuel", "km"]
    assert abs(result[0]["contribution"]) >= abs(result[1]["contribution"])


def test_explain_one_requires_single_row():
    model, X = fitted()
    with pytest.raises(ValueError):
        explain_one(model, X)


def test_error_by_group():
    df = pd.DataFrame({"brand": ["a", "b"], "price_vnd": [100e6, 1e9]})
    summary = error_by(residual_table(df, [150e6, 1e9]), "brand")
    assert summary.index[0] == "a" and summary.loc["a", "mape"] == 50
