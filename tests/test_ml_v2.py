import numpy as np
import pandas as pd
import pytest

from src import evaluate as cv
from src.baseline import baseline_features, run_baselines
from src.car_inputs import car_features
from src.random_forest import run_random_forest
from src.compare_models import save_comparison
from src.splitting import split_by_car


@pytest.fixture
def listings():
    i = np.arange(40)
    return pd.DataFrame({
        "source": "carpla", "listing_id": i.astype(str), "url": [f"/{v}" for v in i],
        "group_id": i // 2, "year": 2020, "crawled_at": "2026-12-15",
        "posted_at": ["2023-05-01", None, "2010-01-01", "2026-12-25"] * 10,
        "price_vnd": 200_000_000 + i * 1_000_000, "km": i * 1200,
        "brand": "Toyota", "model": "Vios", "fuel": "xăng",
        "transmission": "tự động", "seats": 5, "engine_l": 1.5,
        "origin": "trong nước", "body_type": "sedan",
    })


def test_age_uses_posting_year_and_falls_back_to_crawl_year(listings):
    for features in [baseline_features, car_features]:
        out = features(listings)
        # Đăng 2023, thiếu ngày, đăng trước năm sản xuất, đăng sau ngày crawl.
        assert out.car_age.iloc[:4].tolist() == [3, 6, 6, 6]
        assert not {"posted_at", "crawled_at", "price_vnd", "source", "group_id"} & set(out)


def test_missing_posting_date_is_not_a_model_input(listings):
    from src.car_inputs import CAR_COLUMNS, build_car_preprocessor

    # Hai xe cùng tuổi 6, một tin đăng cùng năm crawl và một tin thiếu ngày.
    rows = listings[CAR_COLUMNS].iloc[[0, 0]].assign(
        crawled_at="2026-12-15", posted_at=["2026-01-01", None])
    fitted = build_car_preprocessor().fit(listings)
    known, missing = np.asarray(fitted.transform(rows))
    np.testing.assert_array_equal(known, missing)


def test_posting_date_must_align_with_fold_inputs(listings):
    from sklearn.dummy import DummyRegressor

    with pytest.raises(ValueError, match="posted_at"):
        cv.evaluate(DummyRegressor(), listings[["year"]], listings.price_vnd, listings.group_id,
                    name="invalid", posted_at=listings.posted_at[::-1], crawled_at=listings.crawled_at)


def test_shared_cv_never_writes_v1_results(listings, tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "CV_DIR", tmp_path / "old")
    dest = tmp_path / "v2/cv"
    run_baselines(listings, cv_dir=dest)
    run_random_forest(listings, cv_dir=dest)
    assert not cv.CV_DIR.exists()
    table = save_comparison(listings, dest)
    assert list(table.name) == ["dummy_median", "linear_regression_log", "random_forest"]
    assert table.candidate_rank.isna().all()
    assert np.isfinite(table["mape_mean"]).all()


def test_audit_reports_repeated_listing_and_rejects_cross_split_duplicate(listings):
    from src.leakage_review import review

    train, test = split_by_car(listings)
    prior = test.iloc[:2].copy()
    prior["group_id"] = 1234
    report = review(listings, prior)
    assert report["seen_test"] == 2
    assert report["seen_train"] == 0
    assert report["n_valid"] == len(train)
    partial = review(listings, prior.iloc[:1])
    assert partial["seen_test"] == 1
    assert partial["seen_groups_test"] == 1
    assert partial["unmatched_test_rows"] == len(test) - 2
    assert partial["unmatched_test_groups"] == test.group_id.nunique() - 1
    listings.loc[test.index[0], "url"] = train.url.iloc[0]
    with pytest.raises(ValueError, match="URL"):
        review(listings, prior)


@pytest.mark.parametrize("dates", [["crawled_at"], ["posted_at"], []])
def test_v2_raw_inputs_require_both_dates(listings, dates):
    from src.car_inputs import CAR_COLUMNS
    from src.linear_experiment import build_linear_pipeline

    given = {name: listings[name] for name in dates}
    with pytest.raises(ValueError, match="crawled_at và posted_at"):
        cv.evaluate(build_linear_pipeline(), listings[CAR_COLUMNS], listings.price_vnd,
                    listings.group_id, name="ridge", save=False,
                    dataset_id=cv.training_id(listings), **given)


def test_data_change_invalidates_comparison(listings, tmp_path):
    from src.compare_models import build_comparison

    run_baselines(listings, cv_dir=tmp_path)
    listings["posted_at"] = "2022-01-01"
    with pytest.raises(ValueError, match="dummy_median"):
        build_comparison(listings, tmp_path)


def test_optional_linear_experiments_use_v2_folds_without_ranking(listings, tmp_path):
    from src.linear_experiment import run_v2_linears

    dest = tmp_path / "cv"
    run_baselines(listings, cv_dir=dest)
    run_v2_linears(listings, cv_dir=dest)
    table = save_comparison(listings, dest)
    assert table.name.tolist()[-3:] == ["linear_regression", "linear_specs", "linear_specs_log"]
    assert table.candidate_rank.isna().all()


def test_subsample_preserves_groups_and_is_reproducible(listings):
    from src.sample_size import subsample

    groups = listings.group_id
    positions = np.arange(6, len(groups))
    sub = subsample(positions, groups, 11, 42)
    assert len(sub) in (10, 12)
    assert set(sub) <= set(positions)
    assert set(groups.iloc[sub]).isdisjoint(groups.drop(index=sub))
    np.testing.assert_array_equal(sub, subsample(positions, groups, 11, 42))
    with pytest.raises(ValueError):
        subsample(positions, groups, 50, 42)


def test_size_study_pairs_hold_validation_constant_and_never_fit_test(listings, monkeypatch):
    from sklearn.dummy import DummyRegressor
    from src import sample_size

    train, holdout = split_by_car(listings)
    listings.loc[holdout.index, "price_vnd"] = np.nan
    monkeypatch.setattr(sample_size, "build_random_forest", lambda: DummyRegressor())
    results = sample_size.run_study(listings, small_rows=10, seeds=(7, 8))
    assert set(results.name) == {"linear_regression_log", "linear_specs_log", "random_forest"}
    assert len(results) == 3 * 5 * 3
    assert results.groupby("fold").split_id.nunique().eq(1).all()
    assert results[results["size"] == "small"].n_train.eq(10).all()
    full = results[results["size"] == "full"]
    assert full.groupby("name").n_valid.sum().eq(len(train)).all()
    assert np.isfinite(results[cv.METRICS]).all().all()


def test_v2_comparison_rejects_previously_aggregated_version(listings):
    from src.linear_experiment import run_experiment
    with pytest.raises(ValueError, match="v2"):
        run_experiment(listings)
