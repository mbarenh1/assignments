"""
Yeast and evolution typing game.

Pick a topic and a level, type the passage as fast and as accurately as you can, and get
your speed (words per minute), accuracy, the words you got wrong, and a place
on the high-score table. Run:  python app.py  and open http://127.0.0.1:5000
"""

import json
import random
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

from flask import Flask, redirect, render_template, request, url_for

app = Flask(__name__)
app.config["SCORES_FILE"] = Path(__file__).with_name("scores.json")

# ── Passages ──────────────────────────────────────────────────────────────────

# Two topics: yeast (Saccharomyces cerevisiae) and the yeast lab, and evolution.
# Each has single words (easy), short passages (medium) and passages with
# numbers and punctuation (hard). All of it can be typed on a normal keyboard.

YEAST_WORDS = [
    "yeast", "cell", "bud", "colony", "plate", "agar", "media", "strain",
    "gene", "allele", "spore", "haploid", "diploid", "mating", "growth",
    "culture", "flask", "shaker", "pipette", "tip", "tube", "sterile", "flame",
    "streak", "dilution", "glucose", "sugar", "peptone", "extract", "broth",
    "nucleus", "vacuole", "wall", "membrane", "protein", "enzyme", "genome",
    "chromosome", "mutant", "wild", "type", "marker", "primer", "buffer",
    "freezer", "glycerol", "stock", "incubator", "warm", "count", "density",
    "sample", "replicate", "control", "data", "lab", "bench", "gloves", "notebook",
]

YEAST_MEDIUM = [
    "Baker's yeast is a single cell fungus that divides by budding. A small bud "
    "grows on the mother cell, and when it is large enough it splits off as a daughter.",
    "Yeast can live as a haploid with one set of chromosomes or as a diploid with "
    "two. Two haploid cells of opposite mating type can fuse to form a diploid.",
    "When diploid cells run short of food, they can go through meiosis and form "
    "four spores inside a sac called an ascus. Each spore can grow into a new colony.",
    "The yeast genome was the first eukaryotic genome to be fully sequenced. It has "
    "sixteen chromosomes and about six thousand genes, many shared with human cells.",
    "To get single colonies, streak the culture across a fresh plate so the cells "
    "thin out. After two days in the incubator, round cream colored colonies appear.",
    "Yeast ferments sugar into ethanol and carbon dioxide. That is why it raises "
    "bread dough and why it has been used to brew beer and wine for thousands of years.",
]

YEAST_HARD = [
    "YPD medium: 1% yeast extract, 2% peptone, 2% dextrose (glucose); add 2% agar "
    "for plates. Autoclave at 121 C for 20 min, then pour ~25 ml per plate.",
    "Grow an overnight culture in 5 ml YPD at 30 C (shaking, ~200 rpm). Measure "
    "OD600 the next morning; an OD of 1.0 is roughly 1-3 x 10^7 cells/ml.",
    "For a 10-fold serial dilution, add 100 ul of culture to 900 ul sterile water, "
    "mix, and repeat 5 times; spot 5 ul of each dilution onto the plate.",
    "Store strains long-term at -80 C in 15% glycerol. Label each tube with the "
    "strain ID (e.g. BY4741, MATa his3-delta1 leu2-delta0 met15-delta0 ura3-delta0) and the date.",
    "Haploid yeast doubles about every 90 min in YPD at 30 C; on synthetic medium "
    "(SC/SD) it is slower, often 2-3 h, depending on the strain & carbon source.",
]

EVOLUTION_WORDS = [
    "evolution", "selection", "fitness", "mutation", "drift", "adaptation",
    "species", "ancestor", "lineage", "fossil", "trait", "variation",
    "population", "gene", "allele", "heredity", "offspring", "survival",
    "finch", "island", "niche", "branch", "tree", "clade", "extinction",
    "speciation", "isolation", "hybrid", "genome", "frequency", "generation",
    "inherit", "recombination", "migration", "neutral", "convergent",
    "homolog", "common", "descent", "natural", "predator", "prey",
    "camouflage", "competition", "phylogeny", "duplication", "sexual",
]

EVOLUTION_MEDIUM = [
    "Natural selection happens when some individuals carry traits that help them "
    "survive and reproduce. Those traits become more common in each new generation.",
    "Mutations are random changes in DNA. Most do nothing or cause harm, but a few "
    "are helpful, and selection can carry those through a population over time.",
    "Genetic drift is change by chance alone. In a small population, an allele can "
    "become common or vanish just because of which individuals happen to reproduce.",
    "All living things share a common ancestor. Comparing their DNA lets us build a "
    "family tree of life and estimate when two branches split apart.",
    "New species can form when two groups of a population are kept apart, for example "
    "by a mountain or a sea. Over time they change so much that they can no longer interbreed.",
    "About one hundred million years ago, an ancestor of baker's yeast duplicated its "
    "entire genome. Most extra copies were later lost, but some gene pairs remain today.",
    "Yeast is a favourite organism for watching evolution in the lab. It divides "
    "quickly, so hundreds of generations can pass in just a few weeks of culturing.",
]

EVOLUTION_HARD = [
    "Darwin's \"On the Origin of Species\" was published on 24 November 1859; the "
    "first printing of 1,250 copies sold out almost at once.",
    "Hardy-Weinberg: p^2 + 2pq + q^2 = 1. If q = 0.1, then p = 0.9 and 2pq = 0.18, "
    "so about 18% of the population carries one copy of the allele (Aa).",
    "Lenski's long-term evolution experiment started in 1988 with 12 populations of "
    "E. coli; after about 31,000 generations, one population evolved to use citrate.",
    "Life on Earth is ~3.5-3.8 billion years old; the Cambrian \"explosion\" began "
    "~538 million years ago, and Homo sapiens appeared ~300,000 years ago.",
    "In yeast experimental evolution, a 1:1,000 daily transfer gives ~10 generations "
    "per day (2^10 = 1,024), so 1,000 generations take roughly 100 days.",
]

TOPICS = {
    "yeast": {"words": YEAST_WORDS, "medium": YEAST_MEDIUM, "hard": YEAST_HARD},
    "evolution": {"words": EVOLUTION_WORDS, "medium": EVOLUTION_MEDIUM, "hard": EVOLUTION_HARD},
}
LEVELS = ("easy", "medium", "hard")


def make_passage(topic, level, rng=random):
    """Return a passage for the topic and level: 25 random words, or a set passage."""
    if topic not in TOPICS:
        raise ValueError(f"unknown topic: {topic!r}")
    if level not in LEVELS:
        raise ValueError(f"unknown level: {level!r}")
    pool = TOPICS[topic]
    if level == "easy":
        return " ".join(rng.choice(pool["words"]) for _ in range(25))
    return rng.choice(pool[level])


# ── Scoring ───────────────────────────────────────────────────────────────────

def score(target, typed, seconds):
    """Compare what was typed with the target passage.

    Speed counts 5 characters as one word (the usual typing-test rule).
    gross_wpm uses everything typed; net_wpm counts only correct characters,
    so mistakes lower it. Accuracy is the share of characters that line up
    with the passage, out of the longer of the two texts, so both missing and
    extra characters cost points.
    """
    if seconds <= 0:
        raise ValueError("time must be positive")
    typed = typed.replace("\r\n", "\n").strip()
    target = target.strip()
    minutes = seconds / 60

    matcher = SequenceMatcher(None, target, typed, autojunk=False)
    correct = sum(block.size for block in matcher.get_matching_blocks())
    longest = max(len(target), len(typed)) or 1

    return {
        "seconds": round(seconds, 1),
        "chars_typed": len(typed),
        "correct_chars": correct,
        "accuracy": round(100 * correct / longest, 1),
        "gross_wpm": round(len(typed) / 5 / minutes, 1),
        "net_wpm": round(correct / 5 / minutes, 1),
        "missed_words": missed_words(target, typed),
    }


def missed_words(target, typed):
    """Words of the passage that were mistyped or left out, as (expected, typed) pairs."""
    want, got = target.split(), typed.split()
    mistakes = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, want, got, autojunk=False).get_opcodes():
        if tag == "equal" or tag == "insert":
            continue
        typed_part = got[j1:j2]
        for k, word in enumerate(want[i1:i2]):
            mistakes.append((word, typed_part[k] if k < len(typed_part) else ""))
    return mistakes


def rating(net_wpm, accuracy):
    """A short verdict on the result."""
    if accuracy < 80:
        return "Slow down a little: accuracy first, speed comes later."
    if net_wpm >= 70:
        return "Blazing fast!"
    if net_wpm >= 50:
        return "Great typing, faster than most people."
    if net_wpm >= 35:
        return "Solid, about average speed."
    return "Good start. Keep practising and you'll speed up."


# ── High scores ───────────────────────────────────────────────────────────────

def load_scores():
    path = Path(app.config["SCORES_FILE"])
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def add_score(name, level, result, topic="yeast"):
    """Save a result and return the table, best first, plus this result's rank (1-based)."""
    entry = {
        "name": (name or "Anonymous").strip()[:20] or "Anonymous",
        "topic": topic,
        "level": level,
        "net_wpm": result["net_wpm"],
        "accuracy": result["accuracy"],
        "date": date.today().isoformat(),
    }
    scores = load_scores() + [entry]
    scores.sort(key=lambda s: (s["net_wpm"], s["accuracy"]), reverse=True)
    rank = scores.index(entry) + 1
    Path(app.config["SCORES_FILE"]).write_text(json.dumps(scores[:50], indent=2), encoding="utf-8")
    return scores[:10], rank


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    topic, level = pick(request.args)
    return render_template(
        "index.html", topic=topic, topics=TOPICS, level=level, levels=LEVELS,
        passage=make_passage(topic, level), scores=load_scores()[:10],
    )


def pick(values):
    """The topic and level asked for, falling back to yeast / medium."""
    topic = values.get("topic", "yeast")
    level = values.get("level", "medium")
    return (topic if topic in TOPICS else "yeast"), (level if level in LEVELS else "medium")


@app.route("/result", methods=["POST"])
def result():
    passage = request.form.get("passage", "")
    typed = request.form.get("typed", "")
    topic, level = pick(request.form)
    try:
        seconds = float(request.form.get("seconds", "0"))
    except ValueError:
        seconds = 0
    if not passage or not typed.strip() or seconds <= 0:
        return redirect(url_for("index", topic=topic, level=level))

    res = score(passage, typed, seconds)
    top, rank = add_score(request.form.get("name", ""), level, res, topic)
    return render_template(
        "result.html", res=res, topic=topic, level=level, passage=passage,
        verdict=rating(res["net_wpm"], res["accuracy"]), scores=top, rank=rank,
    )


if __name__ == "__main__":
    app.run(debug=True)
