from data.collection.crawl_new_price import NEW_PRICE_FIELDS, brand_urls, parse_price_table

HTML = """<div><span>Dòng xe Toyota</span><span>Giá mới (Triệu đồng)</span><span>Ưu đãi</span></div>
<div>Toyota Raize</div><div><p>Raize, đỏ/đen</p><p>510</p></div>
<div>Toyota Corolla Cross</div>
<div><p>Corolla Cross 1.8HEV</p><p>865</p><p>Ưu đãi 20 triệu</p></div>
<div><p>Corolla Cross 1.8V</p><p>1.028</p></div><p>500</p>"""


def test_parse_price_table():
    rows = parse_price_table(HTML)
    assert [(r["model"], r["new_price_vnd"]) for r in rows] == [
        ("Raize", 510_000_000), ("Corolla Cross", 865_000_000), ("Corolla Cross", 1_028_000_000)]
    assert list(rows[0]) == NEW_PRICE_FIELDS


def test_brand_urls_skips_model_pages():
    html = ('<a href="/bang-gia-xe-o-to-toyota-moi-nhat">a</a>'
            '<a href="/bang-gia-xe-o-to-toyota-vios-moi-nhat">b</a>')
    assert brand_urls(html) == ["https://oto.com.vn/bang-gia-xe-o-to-toyota-moi-nhat"]
