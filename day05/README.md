# Day 05

| File | What it is |
| --- | --- |
| `day05.py` | Grocery planner (Flask): counts, sorts by category and estimates the cost of a grocery list. Page template is in `templates/index.html`. |
| `app.py` | Data Explorer (Streamlit): upload any CSV/TSV/Excel table to see an overview, distributions, correlations, group comparisons, predictions and clusters. Adds extra tabs for NASA's Kepler exoplanet table. |
| `kepler_analysis.py` | Script analysis of the Kepler exoplanet dataset: radius valley, planet vs false-positive classifier, candidate ranking, habitable-zone planets. Writes results to `outputs/`. |
| `test_day05.py`, `test_app.py` | pytest tests for the grocery planner and the Data Explorer. |

## Setup

```
python -m pip install flask streamlit pandas numpy scipy scikit-learn matplotlib altair pytest
```

## Run

```
python day05.py                                          # grocery planner at http://127.0.0.1:5000
python -m streamlit run app.py                           # Data Explorer opens in the browser
python kepler_analysis.py --data data/cumulative.csv     # Kepler analysis
python -m pytest                                         # tests
```

The Kepler data (`cumulative.csv`) comes from Kaggle:
`kaggle datasets download -d nasa/kepler-exoplanet-search-results -p data --unzip`
