"""
Live supermarket prices from the chains' official price-transparency files.

Israeli law (חוק קידום התחרות בענף המזון) makes every large chain publish the
full price list of every branch, refreshed daily. Each chain uses one of three
portals:

    Shufersal                       prices.shufersal.co.il (public list of links)
    Rami Levi, Osher Ad, Yochananof url.publishedprices.co.il (login with the
                                    chain's public user name, empty password)
    Victory                         laibcatalog.co.il (ASP.NET search form)

For each chain we download one branch's "PriceFull" file (gzipped XML), keep
only item code, name and price, and cache that on disk for the day, so the
download happens at most once a day per chain.
"""

from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import re
import statistics
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

CACHE_DIR = Path(__file__).parent / "price_cache"
TIMEOUT = 60
HEADERS = {"User-Agent": "Mozilla/5.0 (grocery-planner course project)"}

# Branch to price each chain at. None = the branch with the largest price file
# published most recently (usually the biggest store, so the widest range).
# Put a branch number here (e.g. "039") to pin a specific store.
BRANCHES: dict[str, str | None] = {
    "Rami Levi": None,
    "Shufersal": None,
    "Victory": None,
    "Yochananof": None,
    "Osher Ad": None,
}

PUBLISHED_PRICES_USERS = {
    "Rami Levi": "RamiLevi",
    "Osher Ad": "osherad",
    "Yochananof": "yohananof",
}
VICTORY_CHAIN_ID = "7290696200003"

STORES = list(BRANCHES)


class PriceSourceError(Exception):
    """A chain's price files could not be fetched."""


# ── Finding and downloading the files ─────────────────────────────────────────

def _date_in_name(name: str) -> str:
    """The yyyymmdd date inside a price file name, or '' if none."""
    m = re.search(r"(20\d{6})", name)
    return m.group(1) if m else ""


def _branch_in_name(name: str) -> str:
    """Branch number from a name like PriceFull7290058140886-001-039-2026....gz."""
    parts = re.sub(r"(?i)^pricefull\d+", "", name).strip("-").split("-")
    nums = [p for p in parts if p.isdigit() and len(p) <= 4]
    return nums[-1] if nums else ""


def _pick(files: list[dict], branch: str | None) -> dict:
    """files: [{'name', 'url', 'size'}]. Return the file to use."""
    if not files:
        raise PriceSourceError("no price files published")
    if branch:
        mine = [f for f in files if _branch_in_name(f["name"]).lstrip("0") == branch.lstrip("0")]
        if not mine:
            raise PriceSourceError(f"no price file for branch {branch}")
        return max(mine, key=lambda f: _date_in_name(f["name"]))
    newest = max(_date_in_name(f["name"]) for f in files)
    return max((f for f in files if _date_in_name(f["name"]) == newest), key=lambda f: f["size"])


def _shufersal(session: requests.Session, branch: str | None) -> tuple[dict, bytes]:
    store = branch or "0"
    url = f"https://prices.shufersal.co.il/FileObject/UpdateCategory?catID=2&storeId={store}"
    page = session.get(url, timeout=TIMEOUT).text
    files = []
    for row in re.findall(r"<tr.*?</tr>", page, re.S):
        link = re.search(r'href="(https://[^"]+)"', row)
        size = re.search(r"<td>([\d.]+)\s*(KB|MB)</td>", row)
        if link:
            url = link.group(1).replace("&amp;", "&")
            name = url.split("?")[0].rsplit("/", 1)[-1]
            kb = float(size.group(1)) * (1024 if size and size.group(2) == "MB" else 1) if size else 0
            files.append({"name": name, "url": url, "size": kb})
    chosen = _pick(files, branch)
    return chosen, session.get(chosen["url"], timeout=TIMEOUT).content


def _published_prices(session: requests.Session, user: str, branch: str | None) -> tuple[dict, bytes]:
    base = "https://url.publishedprices.co.il"
    token = r'name="csrftoken" content="([^"]+)"'
    login_page = session.get(base + "/login", timeout=TIMEOUT).text
    r = session.post(base + "/login/user", timeout=TIMEOUT, data={
        "username": user, "password": "", "r": "", "Submit": "Sign in",
        "csrftoken": re.search(token, login_page).group(1)})
    if r.url.rstrip("/").endswith("/login/user"):
        raise PriceSourceError("login to publishedprices.co.il failed")
    listing = session.post(base + "/file/json/dir", timeout=TIMEOUT, data={
        "sEcho": 1, "iDisplayStart": 0, "iDisplayLength": 100000, "sSearch": "PriceFull",
        "cd": "/", "csrftoken": re.search(token, r.text).group(1)}).json()
    files = [{"name": f["fname"], "url": base + "/file/d/" + f["fname"], "size": f.get("size") or 0}
             for f in listing.get("aaData", []) if f["fname"].lower().startswith("pricefull")]
    chosen = _pick(files, branch)
    return chosen, session.get(chosen["url"], timeout=TIMEOUT).content


def _victory(session: requests.Session, branch: str | None) -> tuple[dict, bytes]:
    base = "https://laibcatalog.co.il/"
    page = session.get(base, timeout=TIMEOUT).text
    form = dict(re.findall(r'name="(__[A-Z]+)"[^>]*value="([^"]*)"', page))
    files = []
    today = dt.date.today()
    for back in range(3):  # today, then the two days before
        day = (today - dt.timedelta(days=back)).strftime("%d/%m/%Y")
        result = session.post(base, timeout=TIMEOUT, data=dict(form, **{
            "ctl00$MainContent$chain": VICTORY_CHAIN_ID, "ctl00$MainContent$subChain": "-1",
            "ctl00$MainContent$branch": "-1", "ctl00$MainContent$fileType": "pricefull",
            "ctl00$MainContent$txtDate": day, "ctl00$MainContent$btnSearch": "חיפוש"})).text
        for row in re.findall(r"<tr.*?</tr>", result, re.S):
            link = re.search(r"href='(CompetitionRegulationsFiles[^']+)'", row)
            size = re.search(r"<td>([\d.]+)(KB|MB)</td>", row)
            if link:
                path = link.group(1).replace("\\", "/")
                kb = float(size.group(1)) * (1024 if size and size.group(2) == "MB" else 1) if size else 0
                files.append({"name": path.rsplit("/", 1)[-1], "url": base + path, "size": kb})
        if files:
            break
    if not files:
        raise PriceSourceError("Victory has not published price files on laibcatalog.co.il in the last 3 days")
    chosen = _pick(files, branch)
    return chosen, session.get(chosen["url"], timeout=TIMEOUT).content


def _download(store: str) -> tuple[dict, bytes]:
    session = requests.Session()
    session.headers.update(HEADERS)
    branch = BRANCHES.get(store)
    if store == "Shufersal":
        return _shufersal(session, branch)
    if store == "Victory":
        return _victory(session, branch)
    return _published_prices(session, PUBLISHED_PRICES_USERS[store], branch)


# ── Reading a price file ──────────────────────────────────────────────────────

def parse_price_file(raw: bytes) -> list[dict]:
    """Gzipped (or plain) price XML -> [{'code', 'name', 'price', 'weighted'}]."""
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    items = []
    for _, el in ET.iterparse(io.BytesIO(raw)):
        if el.tag.lower() not in ("item", "product"):
            continue
        fields = {child.tag.lower(): (child.text or "").strip() for child in el}
        el.clear()
        try:
            price = float(fields.get("itemprice", ""))
        except ValueError:
            continue
        name = fields.get("itemname") or fields.get("manufactureritemdescription", "")
        if price <= 0 or not name:
            continue
        items.append({
            "code": fields.get("itemcode", ""),
            "name": " ".join(name.split()),
            "price": price,
            "weighted": fields.get("bisweighted", "0") == "1",
        })
    return items


def load_store(store: str, today: dt.date | None = None) -> dict:
    """Today's prices for one chain, from the disk cache or freshly downloaded.

    Returns {'store', 'file', 'items'} or {'store', 'error'}.
    """
    today = today or dt.date.today()
    cache = CACHE_DIR / f"{store.replace(' ', '_')}-{today:%Y%m%d}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    try:
        chosen, raw = _download(store)
        items = parse_price_file(raw)
        if not items:
            raise PriceSourceError(f"{chosen['name']} contained no prices")
    except (PriceSourceError, requests.RequestException, ET.ParseError, OSError, ValueError, AttributeError) as e:
        return {"store": store, "error": str(e) or type(e).__name__}
    data = {"store": store, "file": chosen["name"], "items": items}
    CACHE_DIR.mkdir(exist_ok=True)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def load_all_stores() -> dict[str, dict]:
    """Every chain's prices, downloaded in parallel."""
    with ThreadPoolExecutor(len(STORES)) as pool:
        return dict(zip(STORES, pool.map(load_store, STORES)))


# ── Matching a grocery list item to products ──────────────────────────────────

# English item -> Hebrew words that start the product name in the price files.
HEBREW_NAMES = {
    "APPLE": ["תפוח עץ", "תפוח", "תפוחים"], "BANANA": ["בננה", "בננות"], "ORANGE": ["תפוז", "תפוזים"], "LEMON": ["לימון", "לימונים"],
    "LIME": ["ליים", "לימון ירוק"], "GRAPE": ["ענבים"], "STRAWBERRY": ["תות שדה", "תות"],
    "BLUEBERRY": ["אוכמניות"], "RASPBERRY": ["פטל"], "MANGO": ["מנגו"], "PINEAPPLE": ["אננס"],
    "AVOCADO": ["אבוקדו", "אבוקדו האס"], "TOMATO": ["עגבניה", "עגבנייה", "עגבניות"], "LETTUCE": ["חסה"], "SPINACH": ["תרד"],
    "KALE": ["קייל"], "BROCCOLI": ["ברוקולי"], "CAULIFLOWER": ["כרובית"], "CARROT": ["גזר", "גזר ארוז"],
    "CELERY": ["סלרי"], "CUCUMBER": ["מלפפון", "מלפפונים"], "ZUCCHINI": ["קישוא", "קישואים"], "EGGPLANT": ["חציל", "חצילים"],
    "ONION": ["בצל"], "GARLIC": ["שום"], "POTATO": ["תפוח אדמה", "תפו\"א", "תפוא"],
    "SWEET POTATO": ["בטטה"], "PEPPER": ["פלפל", "פלפל אדום"], "MUSHROOM": ["פטריות", "פטריה"], "CORN": ["תירס"],
    "PARSLEY": ["פטרוזיליה"], "CILANTRO": ["כוסברה"], "MINT": ["נענע"], "SCALLION": ["בצל ירוק"],
    "BEET": ["סלק"], "CABBAGE": ["כרוב"], "DILL": ["שמיר"],
    "MILK": ["חלב"], "BUTTER": ["חמאה"], "CHEESE": ["גבינה צהובה", "גבינה"], "YOGURT": ["יוגורט"],
    "CREAM": ["שמנת מתוקה", "שמנת"], "SOUR CREAM": ["שמנת חמוצה"], "CREAM CHEESE": ["גבינת שמנת"],
    "COTTAGE CHEESE": ["קוטג"], "PARMESAN": ["פרמזן"], "MOZZARELLA": ["מוצרלה"], "CHEDDAR": ["צ'דר", "צדר"],
    "FETA": ["פטה", "בולגרית"], "LEBEN": ["לבן"], "LABANEH": ["לבנה"], "EGGS": ["ביצים"],
    "CHICKEN": ["חזה עוף", "עוף"], "BEEF": ["בשר בקר", "בקר"], "TURKEY": ["הודו"], "LAMB": ["כבש", "טלה"],
    "GROUND BEEF": ["בשר טחון", "בקר טחון"], "GROUND TURKEY": ["הודו טחון"], "SAUSAGE": ["נקניקיות"],
    "SALMON": ["סלמון", "פילה סלמון"], "TUNA": ["טונה"], "SHRIMP": ["שרימפס"], "COD": ["בקלה", "קוד"],
    "SCHNITZEL": ["שניצל"],
    "BREAD": ["לחם"], "CHALLAH": ["חלה"], "PITA": ["פיתה", "פיתות"], "BAGEL": ["בייגל"],
    "TORTILLA": ["טורטיה", "טורטייה"], "MUFFIN": ["מאפין"], "SOURDOUGH": ["לחם מחמצת"], "LAVASH": ["לאפה"],
    "ROLL": ["לחמניה", "לחמנייה", "לחמניות"], "BAGUETTE": ["באגט"],
    "ICE CREAM": ["גלידה"], "FROZEN PIZZA": ["פיצה"], "FROZEN VEGETABLES": ["ירקות קפואים"],
    "FROZEN FRUIT": ["פירות קפואים"], "WAFFLES": ["ופל", "וופל"], "EDAMAME": ["אדממה"], "FROZEN BURRITO": ["בוריטו"],
    "PASTA": ["פסטה", "ספגטי"], "RICE": ["אורז"], "FLOUR": ["קמח"], "SUGAR": ["סוכר"], "SALT": ["מלח"],
    "OIL": ["שמן קנולה", "שמן"], "OLIVE OIL": ["שמן זית"], "VINEGAR": ["חומץ"], "SOY SAUCE": ["רוטב סויה"],
    "HONEY": ["דבש"], "TAHINI": ["טחינה"], "HUMMUS": ["חומוס"], "JAM": ["ריבה", "ריבת"],
    "PEANUT BUTTER": ["חמאת בוטנים"], "CEREAL": ["דגני בוקר", "קורנפלקס"], "OATS": ["שיבולת שועל"],
    "CRACKERS": ["קרקר"], "CHIPS": ["צ'יפס", "תפוצ'יפס"], "BEANS": ["שעועית"], "LENTILS": ["עדשים"],
    "CHICKPEAS": ["גרגרי חומוס"], "BROTH": ["אבקת מרק", "ציר"], "PASTA SAUCE": ["רוטב עגבניות", "רוטב לפסטה"],
    "KETCHUP": ["קטשופ"], "MAYO": ["מיונז"], "MUSTARD": ["חרדל"], "SALSA": ["סלסה"],
    "MAPLE SYRUP": ["סירופ מייפל"], "BAMBA": ["במבה"], "BISLI": ["ביסלי"], "ZAATAR": ["זעתר"],
    "AMBA": ["עמבה"], "HARISSA": ["חריף", "הריסה"], "CUMIN": ["כמון"],
    "WATER": ["מים מינרלים", "מים"], "JUICE": ["מיץ"], "COFFEE": ["קפה"], "TEA": ["תה"],
    "SODA": ["קוקה קולה", "משקה מוגז"], "WINE": ["יין"], "BEER": ["בירה"], "SPARKLING WATER": ["סודה"],
    "LEMONADE": ["לימונדה"],
}

# Items bought loose by weight: produce, meat and fish.
FRESH = {
    "APPLE", "BANANA", "ORANGE", "LEMON", "LIME", "GRAPE", "MANGO", "AVOCADO", "TOMATO",
    "LETTUCE", "BROCCOLI", "CAULIFLOWER", "CARROT", "CELERY", "CUCUMBER", "ZUCCHINI",
    "EGGPLANT", "ONION", "GARLIC", "POTATO", "SWEET POTATO", "PEPPER", "CORN", "BEET",
    "CABBAGE", "PINEAPPLE", "CHICKEN", "BEEF", "TURKEY", "LAMB", "GROUND BEEF",
    "GROUND TURKEY", "SALMON", "COD", "SCHNITZEL",
}

HEBREW = re.compile(r"[֐-׿]")


def _known_key(item: str) -> str | None:
    """The HEBREW_NAMES key for an English item, allowing plurals ('tomatoes')."""
    key = item.strip().upper()
    for k in (key, key[:-2] if key.endswith("ES") else key, key[:-1] if key.endswith("S") else key, key + "S"):
        if k in HEBREW_NAMES:
            return k
    return None


def hebrew_terms(item: str) -> list[str]:
    """Search words for a grocery-list item. Hebrew input is used as-is."""
    item = item.strip()
    if HEBREW.search(item):
        return [item]
    key = _known_key(item)
    return HEBREW_NAMES[key] if key else []


def _plain(text: str) -> str:
    """Drop apostrophes and quote marks, so קוטג' matches קוטג and תפו"א matches תפוא."""
    return re.sub("[\"'`׳״]", "", text)


def _matches(items: list[dict], terms: list[str], fresh: bool = False) -> list[dict]:
    """Products whose name starts with one of the terms.

    For fresh produce, meat and fish, a product named exactly a term (plain
    "בננה" or "בננות") beats products that only start with it ("בננה ציפס" is
    banana chips), and failing that, goods sold by weight beat packaged ones.
    Packaged goods (rice, coffee) get neither rule: a shop's loose deli version
    is priced per kg, which is not comparable with a packet.
    """
    terms = [_plain(t) for t in terms]
    found = [i for i in items
             if any(_plain(i["name"]) == t or _plain(i["name"]).startswith(t + " ") for t in terms)]
    if not fresh:
        return found
    exact = [i for i in found if _plain(i["name"]) in terms]
    weighted = [i for i in found if i["weighted"]]
    return exact or weighted or found


def price_list(groceries: list[str], stores: dict[str, dict]) -> dict:
    """Estimate each item's price and the basket total at every store.

    For each item we look for the same products (same barcode) in all stores
    that carry it, so the stores are compared on identical goods. When the
    stores share no product for that item, each store's own matching products
    are used instead. Either way the item's price at a store is the median
    price of those products, which avoids picking a tiny sample pack or a
    luxury brand. Weighted goods (produce, meat) are priced per kg.
    """
    counts: dict[str, int] = {}
    for g in groceries:
        if g.strip():
            key = g.strip().upper()
            counts[key] = counts.get(key, 0) + 1

    live = {s: d for s, d in stores.items() if "items" in d}
    rows, unknown = [], []
    totals = {s: 0.0 for s in live}
    found_count = {s: 0 for s in live}

    for item, qty in sorted(counts.items()):
        terms = hebrew_terms(item)
        fresh = _known_key(item) in FRESH
        per_store = {s: _matches(d["items"], terms, fresh) for s, d in live.items()} if terms else {}
        if not any(per_store.values()):
            unknown.append(item)
            continue
        carrying = [s for s, m in per_store.items() if m]
        common = set.intersection(*({m["code"] for m in per_store[s]} for s in carrying)) if len(carrying) > 1 else set()
        prices, examples, weighted = {}, {}, False
        for s in carrying:
            chosen = [m for m in per_store[s] if m["code"] in common] or per_store[s]
            unit = statistics.median(m["price"] for m in chosen)
            prices[s] = round(unit * qty, 2)
            mid = min(chosen, key=lambda m: abs(m["price"] - unit))
            examples[s] = mid["name"]
            weighted = weighted or mid["weighted"]
            totals[s] += prices[s]
            found_count[s] += 1
        rows.append({"item": item, "qty": qty, "prices": prices, "examples": examples,
                     "same_products": bool(common), "per_kg": weighted})

    priced_items = len(rows)
    ranking = sorted(live, key=lambda s: (-found_count[s], totals[s]))
    return {
        "rows": rows,
        "unknown_items": unknown,
        "totals": {s: round(totals[s], 2) for s in ranking},
        "found": found_count,
        "complete": [s for s in ranking if found_count[s] == priced_items and priced_items],
        "errors": {s: d["error"] for s, d in stores.items() if "error" in d},
        "files": {s: d["file"] for s, d in live.items()},
    }
