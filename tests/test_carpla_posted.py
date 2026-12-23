import pytest
from data.collection import crawl_carpla as carpla


@pytest.mark.parametrize("timestamps,expected", [
    ([1735668000, 1735581600], "2025-01-01"),
    ([1735581600, 1735668000], "2025-01-01"),
    (1735668000, "2025-01-01"),
    ([None, "bad", -10, 0], None),
    ([], None), (None, None),
])
def test_last_publication_date_vietnam_not_creation(monkeypatch, timestamps, expected):
    car = {"id": 12, "title": "Xe", "additional": {"odo": 3000},
           "createdAt": 1688877700, "updatedAt": 1743408494, "postedAt": timestamps}
    monkeypatch.setattr(carpla, "_extract_car_json", lambda html: car)
    row = carpla.parse_detail_page("sample", "https://carpla.vn/xe/sample")
    assert row["posted_at"] == expected


def test_stop_on_denial(monkeypatch, tmp_path):
    class Response:
        status_code = 403
        text = ""
    calls = []
    def get(url):
        calls.append(url)
        if len(calls) == 1:
            return type("Sitemap", (), {
                "status_code": 200, "raise_for_status": lambda self: None,
                "text": "<loc>https://carpla.vn/xe/test-2010</loc>",
            })()
        return Response()
    monkeypatch.setattr(carpla, "polite_get", get)
    with pytest.raises(RuntimeError, match="403"):
        carpla.crawl(1, tmp_path / "test.csv")
    assert len(calls) == 2


def test_server_error_exhaustion_can_skip_one_detail(monkeypatch):
    response = carpla.requests.Response()
    response.status_code = 503
    response._content = b"Service unavailable"
    calls = []
    monkeypatch.setattr(carpla, "polite_get", lambda url: calls.append(url) or response)
    monkeypatch.setattr(carpla.time, "sleep", lambda delay: None)
    with pytest.raises(carpla.requests.HTTPError):
        carpla._get_with_retry("https://carpla.vn/xe/test-2010")
    assert len(calls) == 3
