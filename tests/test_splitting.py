import pandas as pd
import pytest

from src.splitting import split_by_car


def test_split_keeps_multiple_ads_for_a_car_together():
    rows = pd.DataFrame({"group_id": list("aabbccddee"), "price_vnd": range(10)})
    train, test = split_by_car(rows)
    assert set(train.group_id).isdisjoint(test.group_id)
    assert len(set(test.group_id)) == 1
    pd.testing.assert_frame_equal(pd.concat([train, test]).sort_index(), rows)
    pd.testing.assert_frame_equal(split_by_car(rows)[1], test)


@pytest.mark.parametrize("groups", [[], ["a", "a"], ["a", None], ["a", "  "]])
def test_split_rejects_insufficient_or_unidentified_groups(groups):
    with pytest.raises(ValueError, match="group_id"):
        split_by_car(pd.DataFrame({"group_id": groups}))


def test_split_requires_group_column():
    with pytest.raises(ValueError, match="group_id"):
        split_by_car(pd.DataFrame({"price_vnd": [1, 2]}))
