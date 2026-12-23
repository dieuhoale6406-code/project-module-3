"""Phát hiện nhóm đáng xem lại mà không tự tách hay loại tin."""
import pandas as pd
import pytest

from data import audit_groups as audit
from src.splitting import split_by_car


@pytest.fixture
def sample():
    return pd.DataFrame({
        "group_id": list("aaabbbccd"), "fuel": "xăng", "transmission": "tự động",
        "seats": 5, "origin": "trong nước", "body_type": "sedan",
        "km": [1000, 1500, 2001, 1, 1, 1, 1000, 2000, None],
        "price_vnd": [100, 100, 100, 100, 97, 94, 95, 100, 99],
    })


def test_flags_chain_endpoints_but_not_exact_limits(sample):
    flags = audit.audit_groups(sample)
    assert flags.index.tolist() == list("abcd")
    assert flags.chain_km.tolist() == [True, False, False, False]
    assert flags.chain_price.tolist() == [False, True, False, False]
    assert flags.missing_km.tolist() == [False, False, False, True]
    assert not flags.loc["c"].any()


@pytest.mark.parametrize("field,other", [
    ("fuel", "dầu"), ("transmission", "số tay"), ("seats", 7),
    ("origin", "nhập khẩu"), ("body_type", "suv"),
])
def test_missing_value_is_not_a_conflict(sample, field, other):
    sample.loc[0, field] = None
    sample.loc[3, field] = other
    before = sample.copy()
    flags = audit.audit_groups(sample)
    assert flags[f"conflict_{field}"].tolist() == [False, True, False, False]
    pd.testing.assert_frame_equal(sample, before)


def test_csv_only_lists_flagged_training_groups(tmp_path, monkeypatch):
    frame = pd.DataFrame({
        "group_id": list("abcdefghij"), "fuel": "xăng", "transmission": "tự động",
        "seats": 5, "origin": "trong nước", "body_type": "sedan", "km": None,
        "price_vnd": 123_000_000, "url": "example",
    })
    train, _ = split_by_car(frame)
    frame.loc[train.index[0], "km"] = 1000
    source, out = tmp_path / "cars.csv", tmp_path / "flags.csv"
    frame.to_csv(source, index=False)
    monkeypatch.setattr(audit, "DATA_PATH", source)
    audit.main(["--out", str(out)])
    review = pd.read_csv(out)
    assert list(review) == ["group_id", "reasons"]
    assert set(review.group_id) == set(train.group_id.iloc[1:])
    assert review.reasons.eq("missing_km").all()
