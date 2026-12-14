import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import evaluate as cv
from src.splitting import split_by_car


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "CV_DIR", tmp_path / "cv")
    index = range(10, 20)
    X = pd.DataFrame({"km": range(10)}, index=index)
    y = pd.Series([p * k for k in range(1, 6) for p in (100, 200)], index=index)
    groups = pd.Series(list("aabbccddee"), index=index)
    return X, y, groups


def test_metrics_are_summarized_per_fold_and_csv_is_reproducible(sample):
    # Each validation fold has one car with prices 100k and 200k, k = 1..5.
    # Predicting zero yields MAPE 100%, MAE 150k, RMSE sqrt(25000)k and R² -9.
    model = make_pipeline(StandardScaler(), DummyRegressor(strategy="constant", constant=0))
    result = cv.evaluate(model, *sample, name="zero")
    expected = pd.DataFrame([{
        "name": "zero", "mape_mean": 100.0, "mape_std": 0.0,
        "mae_mean": 450.0, "mae_std": 150 * np.sqrt(2),
        "rmse_mean": 3 * np.sqrt(25000), "rmse_std": np.sqrt(50000),
        "r2_mean": -9.0, "r2_std": 0.0,
    }])
    pd.testing.assert_frame_equal(result, expected)
    assert not hasattr(model[0], "mean_")  # each fold fits its own clone
    pd.testing.assert_frame_equal(cv.evaluate(model, *sample, name="zero"), result)
    cv.evaluate(DummyRegressor(strategy="median"), *sample, name="median")
    pd.testing.assert_frame_equal(pd.read_csv(cv.CV_DIR / "zero.csv"), result)
    assert (cv.CV_DIR / "median.csv").is_file()


def test_fit_and_validation_keep_cars_together_and_exclude_holdout(sample, monkeypatch):
    data = pd.DataFrame({"group_id": list("abcdefghij") * 2, "km": range(20),
                         "price_vnd": range(100, 120)})
    train, holdout = split_by_car(data)
    fitted, validated = [], []
    original_fit, original_predict = DummyRegressor.fit, DummyRegressor.predict

    def fit(self, X, y):
        fitted.append(set(X.index))
        return original_fit(self, X, y)

    def predict(self, X):
        validated.append(set(X.index))
        return original_predict(self, X)

    monkeypatch.setattr(DummyRegressor, "fit", fit)
    monkeypatch.setattr(DummyRegressor, "predict", predict)
    cv.evaluate(DummyRegressor(), train[["km"]], train.price_vnd, train.group_id, "dummy")
    assert len(fitted) == len(validated) == 5
    assert sorted(i for fold in validated for i in fold) == sorted(train.index)
    for fit_indices, val_indices in zip(fitted, validated):
        assert fit_indices.isdisjoint(holdout.index)
        assert fit_indices | val_indices == set(train.index)
        assert set(train.loc[list(fit_indices), "group_id"]).isdisjoint(
            train.loc[list(val_indices), "group_id"])


@pytest.mark.parametrize("bad", [" ", None, " b "])
def test_bad_or_insufficient_groups_are_rejected(sample, bad):
    X, y, groups = sample
    groups.iloc[:2] = bad
    with pytest.raises(ValueError, match="group_id"):
        cv.evaluate(DummyRegressor(), X, y, groups, "dummy")
    assert not cv.CV_DIR.exists()


@pytest.mark.parametrize("position", [1, 2])
def test_misaligned_index_is_rejected(sample, position):
    inputs = list(sample)
    inputs[position] = inputs[position].iloc[::-1]
    with pytest.raises(ValueError, match="index"):
        cv.evaluate(DummyRegressor(), *inputs, "dummy")


@pytest.mark.parametrize("column", ["price_vnd", "group_id", "listing_id", "price_ratio",
                                    "depreciation", "title", "url", "new_price_vnd"])
def test_rejects_leakage_and_metadata(sample, column):
    X, y, groups = sample
    X[column] = y
    with pytest.raises(ValueError, match=column):
        cv.evaluate(DummyRegressor(), X, y, groups, "dummy")


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_mape_requires_positive_finite_prices(sample, bad):
    X, y, groups = sample
    y = y.astype(float)
    y.iloc[0] = bad
    with pytest.raises(ValueError, match="price_vnd"):
        cv.evaluate(DummyRegressor(), X, y, groups, "dummy")


def test_invalid_output_path_is_rejected(sample):
    with pytest.raises(ValueError, match="name"):
        cv.evaluate(DummyRegressor(), *sample, "../outside")
