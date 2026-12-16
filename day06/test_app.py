"""Offline tests: no network. Store data is built from small fake price files."""

import gzip

import pytest

import app as grocery_app
import prices
from app import count_groceries, parse_groceries, suggest_companions


def price_xml(items, root="Root", item_tag="Item"):
    """A minimal price file like the chains publish. items: (code, name, price, weighted)."""
    body = "".join(
        f"<{item_tag}><ItemCode>{c}</ItemCode><ItemName>{n}</ItemName>"
        f"<ItemPrice>{p}</ItemPrice><bIsWeighted>{int(w)}</bIsWeighted></{item_tag}>"
        for c, n, p, w in items
    )
    return f'<?xml version="1.0" encoding="utf-8"?><{root}><Items>{body}</Items></{root}>'.encode()


def store(items):
    return {"items": prices.parse_price_file(gzip.compress(price_xml(items))), "file": "fake.gz"}


@pytest.fixture
def stores():
    return {
        "Cheap": store([
            ("729001", "חלב 3% קרטון 1 ליטר", 6.0, False),
            ("729002", "שוקו בקבוק", 5.0, False),
            ("100", "בננה", 8.0, True),
            ("101", "בננה ציפס במשקל", 40.0, True),
            ("729003", "קוטג' תנובה 3%", 5.5, False),
        ]),
        "Pricey": store([
            ("729001", "חלב 3% קרטון 1 ליטר", 7.0, False),
            ("729099", "חלב עיזים", 20.0, False),
            ("200", "בננות", 11.0, True),
            ("729003", "קוטג תנובה 3%", 6.5, False),
        ]),
        "Down": {"store": "Down", "error": "no price files published"},
    }


# ── Reading price files ───────────────────────────────────────────────────────

def test_parse_price_file_reads_gzip_and_plain():
    xml = price_xml([("1", "  לחם   אחיד ", "7.50", False), ("2", "free", "0", False)])
    for raw in (xml, gzip.compress(xml)):
        assert prices.parse_price_file(raw) == [
            {"code": "1", "name": "לחם אחיד", "price": 7.5, "weighted": False}
        ]


def test_parse_price_file_accepts_product_tags():
    xml = price_xml([("1", "קפה", 20, False)], root="Prices", item_tag="Product")
    assert prices.parse_price_file(xml)[0]["name"] == "קפה"


def test_branch_and_date_from_file_names():
    assert prices._branch_in_name("PriceFull7290058140886-001-039-20261216-060006.gz") == "039"
    assert prices._branch_in_name("pricefull7290058140886-039-202612150521.gz") == "039"
    assert prices._date_in_name("PriceFull7290027600007-001-002-20261216-030111.gz") == "20261216"


def test_pick_prefers_newest_then_largest():
    files = [
        {"name": "PriceFull1-001-001-20261215-0300.gz", "size": 900},
        {"name": "PriceFull1-001-002-20261216-0300.gz", "size": 100},
        {"name": "PriceFull1-001-003-20261216-0300.gz", "size": 300},
    ]
    assert prices._pick(files, None)["name"].endswith("003-20261216-0300.gz")
    assert prices._pick(files, "1")["name"].endswith("001-20261215-0300.gz")
    with pytest.raises(prices.PriceSourceError):
        prices._pick(files, "77")
    with pytest.raises(prices.PriceSourceError):
        prices._pick([], None)


# ── Matching items to products ────────────────────────────────────────────────

def test_hebrew_terms():
    assert prices.hebrew_terms("milk") == ["חלב"]
    assert prices.hebrew_terms("Tomatoes") == prices.HEBREW_NAMES["TOMATO"]
    assert prices.hebrew_terms("שוקו") == ["שוקו"]
    assert prices.hebrew_terms("unicorn") == []


def test_fresh_item_prefers_exact_name_over_banana_chips(stores):
    result = prices.price_list(["banana"], stores)
    assert result["rows"][0]["prices"] == {"Cheap": 8.0, "Pricey": 11.0}
    assert result["rows"][0]["per_kg"]


def test_compares_same_barcodes_when_possible(stores):
    row = prices.price_list(["milk"], stores)["rows"][0]
    assert row["same_products"]
    assert row["prices"] == {"Cheap": 6.0, "Pricey": 7.0}  # goat milk ignored


def test_apostrophes_do_not_block_a_match(stores):
    row = prices.price_list(["cottage cheese"], stores)["rows"][0]
    assert row["prices"] == {"Cheap": 5.5, "Pricey": 6.5}


def test_totals_quantities_missing_items_and_errors(stores):
    result = prices.price_list(["milk", "milk", "שוקו", "unicorn"], stores)
    assert result["totals"] == {"Cheap": 17.0, "Pricey": 14.0}
    assert result["found"] == {"Cheap": 2, "Pricey": 1}
    assert result["complete"] == ["Cheap"]
    assert list(result["totals"])[0] == "Cheap"  # full baskets rank first
    assert result["unknown_items"] == ["UNICORN"]
    assert result["errors"] == {"Down": "no price files published"}


def test_load_store_uses_cache_and_reports_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(prices, "CACHE_DIR", tmp_path)
    calls = []

    def fake_download(name):
        calls.append(name)
        return {"name": "f.gz"}, gzip.compress(price_xml([("1", "חלב", 6, False)]))

    monkeypatch.setattr(prices, "_download", fake_download)
    first = prices.load_store("Rami Levi")
    assert prices.load_store("Rami Levi") == first
    assert calls == ["Rami Levi"]

    def broken(name):
        raise prices.PriceSourceError("site down")

    monkeypatch.setattr(prices, "_download", broken)
    assert prices.load_store("Shufersal") == {"store": "Shufersal", "error": "site down"}


# ── The app ───────────────────────────────────────────────────────────────────

def test_parse_and_count_still_work():
    assert count_groceries(parse_groceries(["milk x2", "3x eggs"])) == [("EGGS", 3), ("MILK", 2)]


def test_suggestions():
    assert suggest_companions(["pita", "hummus"])["PITA"] == ["TAHINI", "LABANEH", "ZAATAR", "FETA"]


def test_page_shows_store_comparison(stores, monkeypatch):
    monkeypatch.setattr(prices, "load_all_stores", lambda: stores)
    client = grocery_app.app.test_client()
    assert client.get("/").status_code == 200
    html = client.post("/", data={"groceries": "milk x2\nbanana\nunicorn"}).get_data(as_text=True)
    assert "₪20.00" in html and "₪25.00" in html  # Cheap: 2×6 + 8, Pricey: 2×7 + 11
    assert "Unicorn" in html
    assert "Down" in html and "no price files published" in html


def test_suggestions_are_clickable_and_reopen_their_tab(stores, monkeypatch):
    monkeypatch.setattr(prices, "load_all_stores", lambda: stores)
    client = grocery_app.app.test_client()
    html = client.post("/", data={"groceries": "pita"}).get_data(as_text=True)
    assert 'class="pill add-pill"' in html and 'data-item="hummus"' in html
    assert 'const reopen = ""' in html

    # Clicking "+ Hummus" submits the list with hummus added and asks for the tab.
    html = client.post("/", data={"groceries": "pita\nhummus", "open_tab": "suggestions"}).get_data(as_text=True)
    assert 'data-item="hummus"' not in html  # no longer suggested
    assert 'const reopen = "suggestions"' in html
