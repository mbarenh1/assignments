# Day 08 – Yeast & Evolution Typing Game

A Flask website for testing how fast and how accurately you type, while you
learn about yeast or evolution. Pick a topic and a level, type the passage, and get your speed, your accuracy, the words you got wrong,
and a place on the high-score table.

## Run

```
python -m pip install -r requirements.txt
python app.py            # then open http://127.0.0.1:5000
python -m pytest         # tests
```

## How to play

1. Choose a topic and a level:

   | | Yeast | Evolution |
   | --- | --- | --- |
   | **easy**: 25 random words | colony, diploid, agar, glycerol, ... | selection, drift, allele, clade, ... |
   | **medium**: a short passage | budding, mating, spores, the genome, fermentation | natural selection, mutation, drift, common ancestry, speciation, yeast's whole-genome duplication |
   | **hard**: numbers and punctuation | lab protocols: YPD, OD600, dilutions, glycerol stocks | Darwin 1859, Hardy-Weinberg, Lenski's E. coli experiment, the timeline of life, generations in yeast evolution experiments |

   Everything can be typed on a normal keyboard, with no special symbols.
2. Start typing in the box. The clock starts with your first key. Letters turn
   green when they're right and red when they're wrong.
3. The game finishes by itself when you reach the end of the passage. You can
   also press **Finish** to stop early. Pasting is turned off.

## What you get back

| Result | What it means |
| --- | --- |
| Net words per minute | Correct characters ÷ 5 per minute. Mistakes lower it. |
| Raw speed | Everything you typed ÷ 5 per minute, right or wrong |
| Accuracy | Characters that line up with the passage, out of the longer of the two texts. Missing text and extra text both cost points. |
| Words to practise | Each word you mistyped or skipped, next to what you typed instead |
| High scores | The top 10 results with topic and level, saved in `scores.json` |

A "word" is counted as 5 characters, which is the usual rule in typing tests.

The typed text is lined up with the passage using Python's `difflib.SequenceMatcher`.
That way, one skipped letter costs only that letter, and the rest of the text
isn't marked wrong for being shifted over.

## Files

| File | What it does |
| --- | --- |
| `app.py` | Passages for both topics (`TOPICS`), scoring (`score`, `missed_words`, `rating`), high scores, and the Flask routes |
| `templates/index.html` | The game page: the passage with live colouring, a timer and live speed |
| `templates/result.html` | The results page |
| `templates/_scores.html` | The high-score table, used on both pages |
| `test_app.py` | 33 tests for the scoring, passages for both topics, high scores and pages. They write scores to a temporary file. |
