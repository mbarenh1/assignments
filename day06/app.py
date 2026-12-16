"""
Grocery planner with live prices.

Prices come from the official daily price files that Israeli supermarket chains
must publish (see prices.py). Run:  python app.py  and open http://127.0.0.1:5000
"""

import re
import threading
from collections import Counter

from flask import Flask, render_template, request

import prices

app = Flask(__name__)

# ── Data ──────────────────────────────────────────────────────────────────────

GROCERY_CATEGORIES = {
    "PRODUCE": [
        "APPLE", "BANANA", "ORANGE", "LEMON", "LIME", "GRAPE", "STRAWBERRY",
        "BLUEBERRY", "RASPBERRY", "MANGO", "PINEAPPLE", "AVOCADO", "TOMATO",
        "LETTUCE", "SPINACH", "KALE", "BROCCOLI", "CAULIFLOWER", "CARROT",
        "CELERY", "CUCUMBER", "ZUCCHINI", "EGGPLANT", "ONION", "GARLIC",
        "POTATO", "SWEET POTATO", "PEPPER", "MUSHROOM", "CORN", "PARSLEY",
        "CILANTRO", "MINT", "SCALLION", "BEET", "CABBAGE",
    ],
    "DAIRY & EGGS": [
        "MILK", "BUTTER", "CHEESE", "YOGURT", "CREAM", "SOUR CREAM",
        "CREAM CHEESE", "COTTAGE CHEESE", "PARMESAN", "MOZZARELLA",
        "CHEDDAR", "FETA", "LEBEN", "LABANEH", "EGGS",
    ],
    "MEAT & SEAFOOD": [
        "CHICKEN", "BEEF", "TURKEY", "LAMB", "GROUND BEEF", "GROUND TURKEY",
        "SAUSAGE", "SALMON", "TUNA", "SHRIMP", "COD", "SCHNITZEL",
    ],
    "BAKERY": [
        "BREAD", "CHALLAH", "PITA", "BAGEL", "TORTILLA", "MUFFIN",
        "SOURDOUGH", "LAVASH", "ROLL", "BAGUETTE",
    ],
    "FROZEN": [
        "ICE CREAM", "FROZEN PIZZA", "FROZEN VEGETABLES", "FROZEN FRUIT",
        "WAFFLES", "EDAMAME", "FROZEN BURRITO",
    ],
    "PANTRY": [
        "PASTA", "RICE", "FLOUR", "SUGAR", "SALT", "OIL", "OLIVE OIL",
        "VINEGAR", "SOY SAUCE", "HONEY", "TAHINI", "HUMMUS", "JAM",
        "PEANUT BUTTER", "CEREAL", "OATS", "CRACKERS", "CHIPS", "BEANS",
        "LENTILS", "CHICKPEAS", "BROTH", "PASTA SAUCE", "KETCHUP", "MAYO",
        "MUSTARD", "SALSA", "MAPLE SYRUP", "BAMBA", "BISLI", "ZAATAR",
        "AMBA", "HARISSA",
    ],
    "BEVERAGES": [
        "WATER", "JUICE", "COFFEE", "TEA", "SODA", "WINE", "BEER",
        "SPARKLING WATER", "LEMONADE",
    ],
}

# Israeli-relevant pairings: if you have X, you probably want Y
PAIRING_SUGGESTIONS = {
    "PITA":        ["HUMMUS", "TAHINI", "LABANEH", "ZAATAR", "FETA"],
    "HUMMUS":      ["PITA", "OLIVE OIL", "LEMON", "PARSLEY"],
    "TAHINI":      ["LEMON", "GARLIC", "PARSLEY"],
    "LABANEH":     ["OLIVE OIL", "ZAATAR", "TOMATO", "CUCUMBER"],
    "CHALLAH":     ["BUTTER", "HONEY", "EGGS", "JAM"],
    "EGGS":        ["BUTTER", "TOMATO", "ONION", "CHEESE"],
    "CHICKEN":     ["GARLIC", "LEMON", "OLIVE OIL", "ONION"],
    "SCHNITZEL":   ["LEMON", "POTATO", "MAYO", "KETCHUP"],
    "LAMB":        ["GARLIC", "MINT", "LEMON", "ONION"],
    "SALMON":      ["LEMON", "OLIVE OIL", "GARLIC", "DILL"],
    "GROUND BEEF": ["ONION", "GARLIC", "PASTA SAUCE", "PASTA"],
    "PASTA":       ["PASTA SAUCE", "PARMESAN", "GARLIC", "OLIVE OIL"],
    "RICE":        ["BROTH", "ONION", "OLIVE OIL", "CHICKEN"],
    "LENTILS":     ["ONION", "GARLIC", "LEMON", "CUMIN"],
    "CHICKPEAS":   ["TAHINI", "GARLIC", "LEMON", "OLIVE OIL"],
    "COFFEE":      ["MILK", "SUGAR", "CREAM"],
    "TEA":         ["HONEY", "LEMON", "MINT"],
    "WINE":        ["CHEESE", "CRACKERS", "GRAPE"],
    "BEER":        ["CHIPS", "BAMBA"],
    "OATS":        ["HONEY", "BANANA", "MILK"],
    "CEREAL":      ["MILK", "BANANA"],
    "ICE CREAM":   ["BANANA", "HONEY"],
    "EGGPLANT":    ["TAHINI", "GARLIC", "LEMON", "OLIVE OIL"],
    "TOMATO":      ["CUCUMBER", "ONION", "OLIVE OIL", "LEMON"],
    "ZAATAR":      ["OLIVE OIL", "PITA", "LABANEH"],
}

# ── Functions ─────────────────────────────────────────────────────────────────

def count_groceries(groceries: list[str]) -> list[tuple[str, int]]:
    """Count and deduplicate items, returning sorted (item, count) pairs."""
    items = [item.strip().upper() for item in groceries if item.strip()]
    return sorted([(item, count) for item, count in Counter(items).items()])

def parse_groceries(raw_lines: list[str]) -> list[str]:
    """
    Expand quantity notation into repeated items.
    Supports: 'tomatoes x3', 'tomatoes x 3', 'tomatoes 3x', '3x tomatoes', 'tomatoes (3)'
    'milk x2' → ['MILK', 'MILK']
    """
    expanded = []
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue

        qty = 1
        name = line

        patterns = [
            r'^(.+?)\s*[xX]\s*(\d+)$',   # tomatoes x3 / tomatoes X 3
            r'^(.+?)\s*\((\d+)\)$',        # tomatoes (3)
            r'^(\d+)\s*[xX]\s*(.+)$',      # 3x tomatoes
        ]

        for i, pattern in enumerate(patterns):
            match = re.match(pattern, line)
            if match:
                if i == 2:  # quantity-first pattern
                    qty = int(match.group(1))
                    name = match.group(2)
                else:
                    name = match.group(1)
                    qty = int(match.group(2))
                break

        expanded.extend([name.strip()] * qty)

    return expanded


def categorize_groceries(groceries: list[str]) -> dict[str, list[str]]:
    """Sort grocery items into store sections."""
    items = [item.strip().upper() for item in groceries if item.strip()]
    result: dict[str, list[str]] = {cat: [] for cat in GROCERY_CATEGORIES}
    result["OTHER"] = []

    for item in items:
        matched = False
        for category, keywords in GROCERY_CATEGORIES.items():
            if any(keyword in item or item in keyword for keyword in keywords):
                if item not in result[category]:
                    result[category].append(item)
                matched = True
                break
        if not matched and item not in result["OTHER"]:
            result["OTHER"].append(item)

    return {cat: sorted(vals) for cat, vals in result.items() if vals}


def suggest_companions(groceries: list[str]) -> dict[str, list[str]]:
    """Items that usually go with what is on the list but are missing from it."""
    items = [item.strip().upper() for item in groceries if item.strip()]
    item_set = set(items)
    suggestions: dict[str, list[str]] = {}
    for item in items:
        for key, companions in PAIRING_SUGGESTIONS.items():
            if key in item or item in key:
                missing = [c for c in companions if c not in item_set]
                if missing:
                    suggestions[item] = missing
                break
    return suggestions


def compare_stores(groceries: list[str]) -> dict:
    """Today's price of the list at each chain, plus companion suggestions."""
    result = prices.price_list(groceries, prices.load_all_stores())
    result["suggestions"] = suggest_companions(groceries)
    result["stores"] = list(result["totals"])
    return result


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET", "POST"])
def index():
    counts = []
    categories = {}
    budget = {}

    if request.method == "POST":
        grocery_input = request.form.get("groceries", "")
        groceries = parse_groceries(grocery_input.splitlines())
        counts = count_groceries(groceries)
        categories = categorize_groceries(groceries)
        budget = compare_stores(groceries)

    return render_template(
        "index.html",
        counts=counts,
        categories=categories,
        budget=budget,
    )


if __name__ == "__main__":
    # Start downloading today's price files now, so the first search is quick.
    threading.Thread(target=prices.load_all_stores, daemon=True).start()
    app.run(debug=True, use_reloader=False)