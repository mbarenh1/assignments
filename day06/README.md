# Day 06 – Grocery Planner with Live Store Prices

A Flask website: type a grocery list and it counts the items, sorts them into
store sections, suggests items that go with them, and compares **today's real
prices** at Israeli supermarket chains.

## Run

```
python -m pip install -r requirements.txt
python app.py            # then open http://127.0.0.1:5000
python -m pytest         # tests (run offline, no internet needed)
```

The first search of the day takes about 40 seconds while the price files
download. After that the prices come from `price_cache/` and pages load at once.

## What changed since day 05

| | Day 05 (`day05.py`) | Day 06 (`app.py` + `prices.py`) |
| --- | --- | --- |
| Prices | A fixed table of made-up estimates (`ITEM_PRICES`) | Real prices downloaded daily from the chains' official price files |
| Stores | One total, no store | A total for each chain, cheapest first, plus an item-by-store table |
| Quantities | `milk x2` was counted once in the budget | Quantities are multiplied in |
| Hebrew | English item names only | Type an item in Hebrew (e.g. `שוקו`) and it is searched directly |
| Suggestions | Shown as labels | Click a suggestion to add it to the list and re-plan |
| Tests | Tests for the original functions | 14 offline tests with small fake price files |

### Where the prices come from

Israeli law (the Food Competition Law) requires large chains to publish the full
price list of every branch every day. `prices.py` reads these official files:

| Chain | Source | Status |
| --- | --- | --- |
| Shufersal | prices.shufersal.co.il | working |
| Rami Levi, Osher Ad, Yochananof | url.publishedprices.co.il (public login, no password) | working |
| Victory | laibcatalog.co.il | **no files published there since at least mid-November 2026**; the app shows Victory as "unavailable" |

### How an item gets a price

1. The English item is translated into Hebrew product names (`HEBREW_NAMES` in
   `prices.py`), e.g. `cottage cheese` → `קוטג`.
2. Every product whose name starts with that word is a match. Fresh produce, meat
   and fish prefer the plain, sold-by-weight product (so "banana" is bananas, not
   banana chips) and are priced per kg.
3. If the same products (same barcode) are sold at all stores, only those are
   compared, so the comparison is fair.
4. The item's price at a store is the **median** of its matching products.

These are estimates: each chain is priced at one branch (the one with the largest
price file; set `BRANCHES` in `prices.py` to choose one), and broad items like
"pita" can match different products at different stores.

## Files

| File | What it does |
| --- | --- |
| `app.py` | The Flask website: reads the list, counts and categorizes items, suggests companions, asks `prices.py` for the store comparison |
| `prices.py` | Downloads, reads and caches each chain's daily price file, and matches list items to products |
| `templates/index.html` | The page: input box, tabs, store totals, price table, clickable suggestions |
| `test_app.py` | pytest tests (offline) |
| `requirements.txt` | Third-party libraries: Flask, requests, pytest |

## Working with AI

I built this with Claude Code (an AI coding assistant) by giving it instructions
in plain English, one step at a time:

1. **Housekeeping on day 05:** I asked it to ignore the `__pycache__` folder,
   write a README for day 05, and commit the work.
2. **Live prices:** I asked for a copy of the app in a new `day06` folder that
   gets daily prices from Rami Levi, Shufersal, Victory, Yochananof and Osher Ad
   and estimates the cost at each store. The AI:
   - tested each chain's official price portal before writing code, and found
     that Victory has stopped publishing files on its portal. It searched for a
     new location without success, so the app reports Victory as unavailable
     instead of inventing prices;
   - ran the app on real data and fixed bad matches it found, e.g. "banana"
     matching banana chips, Rami Levi's cottage cheese being missed because of
     an apostrophe (קוטג'), and loose coffee and rice priced per kg being
     compared with packets;
   - wrote offline tests.
3. **Clickable suggestions:** I asked for suggestions to be added to the list
   when clicked.
4. **This README and `requirements.txt`.**

The matching rules and the choice of branch are judgment calls made with the AI
and can be changed in `prices.py`.
