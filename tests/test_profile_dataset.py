import pandas as pd
import pytest

from data import profile_dataset as profile


@pytest.fixture
def sample():
    return pd.DataFrame({
        "source": ["bonbanh", "bonbanh", "muaban"],
        "group_id": ["a", "b", "a"],
        "km": [1000, None, None],
        "engine_l": [None, None, None],
        "title": ["private example"] * 3,
    })


def test_profile_uses_source_denominators_and_keeps_empty_columns(sample):
    log = [
        ("load", {"total": 4, "bonbanh": 3, "muaban": 1}),
        ("filter", {"total": 3, "bonbanh": 2, "muaban": 1}),
        ("dedupe", {"total": 3, "bonbanh": 2, "muaban": 1}),
    ]
    report = profile.quality_report(sample, log, {"missing_year": 1})
    assert "| `km` | 66,67% | 50,00% | 100,00% |" in report
    assert "| `engine_l` | 100,00% | 100,00% | 100,00% |" in report
    assert "| bonbanh | 3 | 1 | 0 | 2 |" in report
    assert "| muaban | 1 | 0 | 0 | 1 |" in report
    assert "private example" not in report


def test_v2_dictionary_and_report_track_publication_coverage(sample):
    df = sample.assign(posted_at=["2024-01-01", None, "2024-02-01"])
    log = [(step, {"total": 3, "bonbanh": 2, "muaban": 1}) for step in ("load", "filter", "dedupe")]
    assert "CSV v2" in profile.data_dictionary(df)
    report = profile.quality_report(df, log, {})
    assert "v2" in report and "V1" not in report
    assert "lọc URL" in report
    assert "| `posted_at` | 33,33% | 50,00% | 0,00% |" in report


def test_v2_source_summary_uses_valid_counts_and_independent_groups():
    df = pd.DataFrame({
        "source": ["a", "a", "b"], "group_id": ["g", "g", "g"],
        "brand": ["toyota", "toyota", "ford"], "model": ["vios"] * 3,
        "posted_at": ["2025-02-01", None, None], "year": [2010, 2010, 2010],
        "price_vnd": [100e6, 100e6, 100e6], "km": [10000, None, None],
    })
    log = [(step, {"total": 3, "a": 2, "b": 1}) for step in ("load", "filter", "dedupe")]
    report = profile.quality_report(df, log, {})
    assert "| a | 2 | 1 | 1 | 1 | 1 | 50,00% |" in report
    assert "| **Tổng** | 3 | 1 | 2 | 2 | 1 | 33,33% |" in report
    assert "| b | 2010 / 2010 / 2010 | 100 / 100 / 100 | — |" in report
    assert "P10" in report


def test_dictionary_is_exhaustive_without_exposing_raw_text(sample):
    document = profile.data_dictionary(sample)
    rows = [line for line in document.splitlines() if line.startswith("| `")]
    assert len(rows) == len(sample.columns)
    km = next(row for row in rows if row.startswith("| `km`"))
    assert "bonbanh" in km and "muaban" not in km and "66,67%" in km
    assert any("engine_l" in row and "100,00%" in row for row in rows)
    assert "private example" not in document
    with pytest.raises(ValueError, match="unknown_field"):
        profile.data_dictionary(sample.assign(unknown_field=None))


def test_profile_rejects_stale_csv_before_writing(sample, tmp_path, monkeypatch):
    (tmp_path / "processed").mkdir()
    sample.assign(km=0).to_csv(tmp_path / "processed/cars_merged.csv", index=False)
    monkeypatch.setattr(profile.merge_sources, "build_merged", lambda raw_dir, log: sample)
    with pytest.raises(ValueError, match="cars_merged.csv"):
        profile.generate(tmp_path)
    assert not list(tmp_path.glob("*.md"))
