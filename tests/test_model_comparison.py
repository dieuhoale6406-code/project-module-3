import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src import evaluate as cv
from src.baseline import DATA_PATH, run_baselines
from src.splitting import split_by_car


@pytest.fixture
def cars(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "CV_DIR", tmp_path / "cv")
    i = np.arange(40)
    return pd.DataFrame({
        "group_id": i // 2, "year": 2010 + i % 10, "crawled_at": "2026-12-15",
        "price_vnd": 200_000_000 + i * 1_000_000, "km": i * 1000,
        "brand": "Toyota", "model": "Vios", "fuel": "xăng",
        "transmission": "tự động", "seats": 5, "engine_l": 1.5,
        "origin": "trong nước", "body_type": "sedan",
    })


def test_v1_has_no_repeated_listing_or_group_across_partitions():
    frame = pd.read_csv(DATA_PATH, dtype={"listing_id": "string"})
    assert not frame.duplicated(["source", "listing_id"]).any()
    train, holdout = split_by_car(frame)
    assert set(train.url.dropna()).isdisjoint(holdout.url.dropna())
    validated = []
    for fit, valid, _ in cv.grouped_folds(train.price_vnd, train.group_id):
        left, right = train.iloc[fit], train.iloc[valid]
        assert set(left.url.dropna()).isdisjoint(right.url.dropna())
        assert set(left.group_id).isdisjoint(right.group_id)
        assert set(right.group_id).isdisjoint(holdout.group_id)
        validated.extend(right.index)
    assert sorted(validated) == sorted(train.index)


def test_folds_are_traceable_and_exclude_holdout(cars):
    run_baselines(cars)
    train, _ = split_by_car(cars)
    details = pd.read_csv(cv.CV_DIR / "folds/dummy_median.csv")
    assert list(details.fold) == [1, 2, 3, 4, 5]
    assert details.n_valid.sum() == len(train)
    assert details.valid_groups.sum() == train.group_id.nunique()
    assert (details.n_train + details.n_valid == len(train)).all()
    assert details.split_id.nunique() == 5


def test_forest_refits_preprocessing_per_fold_and_predicts_vnd(cars, monkeypatch):
    from sklearn.impute import SimpleImputer
    from src.random_forest import run_random_forest, build_random_forest
    from src.car_inputs import CAR_COLUMNS

    train, test = split_by_car(cars)
    fits = []
    original = SimpleImputer.fit

    def record(self, X, *args, **kwargs):
        fits.append(set(X.index))
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(SimpleImputer, "fit", record)
    result = run_random_forest(cars)
    assert result.name.item() == "random_forest"
    assert len(fits) == 5
    for seen in fits:
        assert seen <= set(train.index)
        assert set(train.loc[list(seen), "group_id"]).isdisjoint(
            train.drop(index=list(seen)).group_id)
    cars.loc[test.index, "price_vnd"] = -10
    pd.testing.assert_frame_equal(result, run_random_forest(cars))
    model = build_random_forest().fit(train[CAR_COLUMNS + ["crawled_at"]], train.price_vnd)
    row = train[CAR_COLUMNS].iloc[:1].assign(model="never seen", km=np.nan)
    assert train.price_vnd.min() * .999 <= model.predict(row).item() <= train.price_vnd.max() * 1.001


def test_modeling_notebook_generates_comparison(cars, monkeypatch):
    import json
    from pathlib import Path
    from src import compare_models

    run_baselines(cars)
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    data = cv.CV_DIR.parent / "cars_merged.csv"
    cars.to_csv(data, index=False)
    monkeypatch.setattr(cv, "V2_DATA", data)
    notebook = json.loads((root / "notebooks/04_Modeling.ipynb").read_text(encoding="utf-8"))
    monkeypatch.setattr(compare_models, "save_comparison",
                        lambda frame: compare_models.build_comparison(cars, cv.CV_DIR))
    scope = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), scope)
    assert scope["comparison"].name.tolist() == ["dummy_median", "linear_regression_log"]


def test_no_ranking_until_all_models_have_matching_folds(cars):
    from src.compare_models import build_comparison

    run_baselines(cars)
    partial = build_comparison(cars, cv.CV_DIR)
    assert list(partial.name) == ["dummy_median", "linear_regression_log"]
    assert partial.candidate_rank.isna().all()
    train, _ = split_by_car(cars)
    for name, value in [("ridge", 1), ("random_forest", 2), ("lightgbm", 2)]:
        cv.evaluate(DummyRegressor(strategy="constant", constant=value * 1e6),
                    train[["km"]], train.price_vnd, train.group_id, name)
    table = build_comparison(cars, cv.CV_DIR).set_index("name")
    assert table.loc["ridge", "candidate_rank"] == 3
    assert table.loc["lightgbm", "candidate_rank"] == table.loc["random_forest", "candidate_rank"] == 1
    assert pd.isna(table.loc["dummy_median", "candidate_rank"])


@pytest.mark.parametrize("change", ["split_id", "mape", "missing", "relabel", "summary"])
def test_incompatible_results_are_rejected(cars, change):
    from src.compare_models import build_comparison

    run_baselines(cars)
    path = cv.CV_DIR / "folds/dummy_median.csv"
    folds = pd.read_csv(path)
    if change == "missing":
        path.unlink()
    elif change == "relabel":
        cars.price_vnd += 500
    elif change == "summary":
        summary = cv.CV_DIR / "dummy_median.csv"
        pd.read_csv(summary).assign(mape_mean=np.nan).to_csv(summary, index=False)
    else:
        folds.loc[0, change] = "other" if change == "split_id" else 0
        folds.to_csv(path, index=False)
    with pytest.raises(ValueError, match="dummy_median"):
        build_comparison(cars, cv.CV_DIR)
