import csv

import pytest

from data.collection import crawl_chotot


def sample(**fields):
    return {    
        "list_id": 42, "category": 2010, "condition_ad": 1,
        "carbrand_name": "Ford", "carmodel_name": "Everest", "mfdate": 2018,
        "price": 589000000, "mileage": 18, "mileage_v2": 88000, "fuel": 2,
        "gearbox": 1, "cartype": 3, "carseats": 3, "region_name": "Đà Nẵng",
        **fields,
    }


def test_car_fields_and_privacy():
    ad = sample(subject="Thông tin liên hệ", account_name="Người bán", latitude=16)
    assert crawl_chotot.parse_listing_page({"ads": [ad]}) == [{
        "source": "chotot", "listing_id": "42",
        "url": "https://gateway.chotot.com/v1/public/ad-listing/42",
        "title": "Ford Everest 2018", "brand": "Ford", "model": "Everest",
        "year": 2018, "price_vnd": 589000000, "km": 88000, "fuel": "Dầu",
        "transmission": "Tự động", "body_type": "SUV / Cross over",
        "seats": 7, "city": "Đà Nẵng",
    }]


@pytest.mark.parametrize("changes", [
    {"category": 2020}, {"condition_ad": 2}, {"price": 0},
    {"is_price_not_valid": True}, {"list_id": None}, {"carmodel_name": ""},
    {"price": True}, {"price": float("nan")}, {"price": float("inf")},
])
def test_skips_out_of_scope_ads(changes):
    assert crawl_chotot.parse_listing_page({"ads": [sample(**changes)]}) == []


def test_unknown_fields_remain_missing():
    ad = sample(mileage_v2=None, carseats=999, fuel=999)
    row, = crawl_chotot.parse_listing_page({"ads": [ad]})
    assert row["km"] is None and row["seats"] is None and row["fuel"] is None


def test_non_ad_entry_does_not_discard_following_cars():
    rows = crawl_chotot.parse_listing_page({"ads": [None, sample()]})
    assert [r["listing_id"] for r in rows] == ["42"]


def test_missing_ads_is_a_schema_error():
    with pytest.raises(ValueError, match="ads"):
        crawl_chotot.parse_listing_page({"message": "schema changed"})


def test_pagination_skips_new_cars_and_deduplicates(monkeypatch, tmp_path):
    pages = {0: [sample(condition_ad=2)], 1: [sample(), sample()], 3: []}
    offsets = []

    class Response:
        def __init__(self, ads):
            self.ads = ads

        def raise_for_status(self):
            pass

        def json(self):
            return {"ads": self.ads}

    def get(url, params):
        assert params["cg"] == 2010
        offsets.append(params["o"])
        return Response(pages[params["o"]])

    monkeypatch.setattr(crawl_chotot, "polite_get", get)
    path = tmp_path / "out.csv"
    assert crawl_chotot.crawl(5, path) == 1
    assert crawl_chotot.crawl(5, path) == 0
    assert offsets == [0, 1, 3] * 2
    with path.open(encoding="utf-8", newline="") as f:
        row, = csv.DictReader(f)
    assert row["listing_id"] == "42" and row["crawled_at"]
