from datetime import date
import io
import warnings

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from backend.main import app
from backend.schemas import CarInput
from src import evaluate as cv
from src.baseline import run_baselines
from src.car_inputs import CAR_COLUMNS, CATEGORIES
from src.compare_models import save_comparison
from src.lightgbm import LightGBMCarPreprocessor, build_lightgbm, run_lightgbm
from src.random_forest import run_random_forest
from src.splitting import split_by_car


@pytest.fixture
def v2_listings():
    rng = np.random.default_rng(42)
    i = np.arange(80)
    years = 2015 + (i % 10)
    kms = 10_000 + (i % 12) * 8_000
    brands = np.where(i % 2 == 0, "Toyota", "Honda")
    models = np.where(i % 2 == 0, "Vios", "City")
    fuels = np.where(i % 5 == 0, "điện", "xăng")
    prices = (
        420_000_000
        + (years - 2015) * 28_000_000
        - kms * 900
        + np.where(brands == "Honda", 25_000_000, 0)
        + rng.integers(-5_000_000, 5_000_000, size=len(i))
    )
    return pd.DataFrame({
        "source": "carpla",
        "listing_id": i.astype(str),
        "url": [f"https://example.com/{v}" for v in i],
        "group_id": (i // 2).astype(str),
        "year": years,
        "crawled_at": "2026-12-15",
        "posted_at": ["2025-06-01", None, "2026-03-10", "2024-11-20"] * 20,
        "price_vnd": prices.astype(float),
        "km": kms,
        "brand": brands,
        "model": models,
        "fuel": fuels,
        "transmission": np.where(i % 3 == 0, "Số tay", "Số tự động"),
        "seats": np.where(i % 4 == 0, 7, 5),
        "engine_l": np.where(fuels == "điện", np.nan, 1.5),
        "origin": np.where(i % 3 == 0, "Nhập khẩu", "Lắp ráp trong nước"),
        "body_type": np.where(i % 4 == 0, "SUV", "Sedan"),
    })


def test_lightgbm_refits_categories_per_fold_and_never_uses_holdout(v2_listings, tmp_path, monkeypatch):
    dest = tmp_path / "v2/cv"
    train, holdout = split_by_car(v2_listings)
    labeled = v2_listings.copy()
    labeled.loc[holdout.index, "model"] = "HoldoutOnlyModel"

    fits: list[set[int]] = []
    seen_models: list[list[str]] = []
    original = LightGBMCarPreprocessor.fit

    def record(self, X, y=None):
        fits.append(set(X.index))
        fitted = original(self, X, y)
        seen_models.append(list(fitted.categories_["model"]))
        return fitted

    monkeypatch.setattr(LightGBMCarPreprocessor, "fit", record)
    result = run_lightgbm(labeled, cv_dir=dest)
    assert result.name.item() == "lightgbm"
    assert len(fits) == 5
    for seen, models in zip(fits, seen_models):
        assert seen <= set(train.index)
        assert set(train.loc[list(seen), "group_id"]).isdisjoint(
            train.drop(index=list(seen)).group_id
        )
        assert "holdoutonlymodel" not in models

    tampered = labeled.copy()
    tampered.loc[holdout.index, "price_vnd"] = -999.0
    pd.testing.assert_frame_equal(result, run_lightgbm(tampered, cv_dir=tmp_path / "v2_check/cv"))


def test_lightgbm_preprocessor_handles_unseen_categories_without_warnings(v2_listings):
    train, _ = split_by_car(v2_listings)
    train_inputs = train[CAR_COLUMNS].assign(
        crawled_at=train.crawled_at, posted_at=train.posted_at,
    )
    unseen = pd.DataFrame([{
        "brand": "UnknownBrand",
        "model": "NeverSeen 99",
        "year": 2022,
        "km": np.nan,
        "origin": None,
        "transmission": "Số tự động",
        "fuel": "điện",
        "engine_l": 2.0,
        "seats": None,
        "body_type": None,
    }])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prep = LightGBMCarPreprocessor().fit(train_inputs)
        transformed = prep.transform(unseen)

    assert not caught
    assert list(transformed.columns) == list(prep.get_feature_names_out())
    for col in CATEGORIES:
        assert isinstance(transformed[col].dtype, pd.CategoricalDtype)
    assert transformed["brand"].isna().all()
    assert transformed["model"].isna().all()
    assert transformed["engine_l"].isna().all()
    assert not {"posted_at", "crawled_at"} & set(transformed.columns)


def test_lightgbm_aligns_with_shared_v2_folds_and_ranks_when_complete(v2_listings, tmp_path):
    dest = tmp_path / "v2/cv"
    run_baselines(v2_listings, cv_dir=dest)
    run_random_forest(v2_listings, cv_dir=dest)
    run_lightgbm(v2_listings, cv_dir=dest)

    rf_folds = pd.read_csv(dest / "folds/random_forest.csv")
    lgb_folds = pd.read_csv(dest / "folds/lightgbm.csv")
    assert rf_folds[["fold", "n_train", "n_valid", "valid_groups", "split_id"]].equals(
        lgb_folds[["fold", "n_train", "n_valid", "valid_groups", "split_id"]]
    )

    partial = save_comparison(v2_listings, dest)
    assert list(partial.name) == [
        "dummy_median", "linear_regression_log", "random_forest", "lightgbm",
    ]
    assert partial.candidate_rank.isna().all()

    train, _ = split_by_car(v2_listings)
    cv.evaluate(
        DummyRegressor(strategy="median"),
        train[CAR_COLUMNS],
        train.price_vnd,
        train.group_id,
        name="ridge",
        crawled_at=train.crawled_at,
        posted_at=train.posted_at,
        dataset_id=cv.training_id(train),
        cv_dir=dest,
    )
    complete = save_comparison(v2_listings, dest).set_index("name")
    assert set(complete.loc[["ridge", "random_forest", "lightgbm"], "candidate_rank"]) <= {1, 2, 3}
    assert complete.loc[["dummy_median", "linear_regression_log"], "candidate_rank"].isna().all()


@pytest.mark.parametrize("payload", [
    {
        "brand": "toyota",
        "model": "Vios",
        "year": 2021,
        "km": 45_000,
        "origin": None,
        "transmission": "Số tự động",
        "fuel": "xăng",
        "engine_l": None,
        "seats": None,
        "city": None,
        "body_type": None,
    },
    {
        "brand": "vinfast",
        "model": "VF 5 Plus",
        "year": date.today().year,
        "km": 5_000,
        "origin": "Lắp ráp trong nước",
        "transmission": "Số tự động",
        "fuel": "điện",
        "engine_l": None,
        "seats": 5,
        "city": "Đà Nẵng",
        "body_type": "SUV",
    },
])
def test_lightgbm_serializes_and_predicts_api_payload_without_historical_dates(
    v2_listings, monkeypatch, payload
):
    train, _ = split_by_car(v2_listings)
    train_inputs = train[CAR_COLUMNS].assign(
        crawled_at=train.crawled_at, posted_at=train.posted_at,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = build_lightgbm().fit(train_inputs, train.price_vnd)
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        buffer.seek(0)
        loaded = joblib.load(buffer)

    assert not caught
    validated = CarInput(**payload)
    assert not hasattr(validated, "posted_at") and not hasattr(validated, "crawled_at")

    monkeypatch.setattr("backend.main.MODEL", loaded)
    response = TestClient(app).post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 50_000_000 <= body["prediction"] <= 20_000_000_000
