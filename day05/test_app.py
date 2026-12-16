"""Tests for app.py (the Streamlit Data Explorer).

Run with:  python -m pytest test_app.py -v

app.py is a Streamlit script: importing it normally also runs the page code at the bottom.
So the unit tests load only the function definitions (everything above the "Page" section),
and the page itself is tested end-to-end with Streamlit's headless AppTest runner.
"""

import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP_PATH = Path(__file__).parent / "app.py"
warnings.filterwarnings("ignore")


def load_app_functions():
    """Load only the functions and settings from app.py, without running its page code."""
    source = APP_PATH.read_text(encoding="utf-8")
    marker = "# Page\n"
    cut = source.index(marker)
    cut = source.rfind("# ====", 0, cut)  # start of the "Page" banner
    module = types.ModuleType("app_functions")
    module.__file__ = str(APP_PATH)
    exec(compile(source[:cut], str(APP_PATH), "exec"), module.__dict__)
    return module


app = load_app_functions()


# ---------------------------------------------------------------------------
# read_table: turning an uploaded file into a table
# ---------------------------------------------------------------------------
class TestReadTable:
    def test_comma_separated(self):
        """A normal comma-separated file is read with the right column names and number of rows."""
        df = app.read_table(b"a,b\n1,2\n3,4\n", "t1.csv")
        assert list(df.columns) == ["a", "b"]
        assert df.shape == (2, 2)

    def test_semicolon_separated(self):
        """A file separated by semicolons (common in European Excel exports) is split correctly."""
        df = app.read_table(b"a;b;c\n1;2;3\n", "t2.csv")
        assert list(df.columns) == ["a", "b", "c"]

    def test_tab_separated(self):
        """A tab-separated file is split correctly."""
        df = app.read_table(b"x\ty\n1\t2\n", "t3.tsv")
        assert list(df.columns) == ["x", "y"]

    def test_skips_comment_lines(self):
        """Lines starting with # (like in NASA archive files) are skipped, so the real header is found."""
        raw = b"# NASA header\n# more comments\nkepid,koi_prad\n1,2.5\n"
        df = app.read_table(raw, "t4.csv")
        assert list(df.columns) == ["kepid", "koi_prad"]
        assert len(df) == 1

    def test_utf8_bom_removed(self):
        """The invisible marker Excel adds at the start of some files does not end up in the first column name."""
        df = app.read_table("﻿name,val\nx,1\n".encode("utf-8"), "t5.csv")
        assert df.columns[0] == "name"

    def test_latin1_fallback(self):
        """A file saved in an older text encoding (latin-1) still reads accented letters correctly."""
        df = app.read_table("city,n\nZürich,1\n".encode("latin-1"), "t6.csv")
        assert df.loc[0, "city"] == "Zürich"


# ---------------------------------------------------------------------------
# clean_columns: tidying the table before analysis
# ---------------------------------------------------------------------------
class TestCleanColumns:
    def test_strips_and_names_blank_columns(self):
        """Extra spaces are removed from column names, and a blank name gets a placeholder like column_1."""
        df = pd.DataFrame([[1, 2]], columns=["  a ", " "])
        assert list(app.clean_columns(df).columns) == ["a", "column_1"]

    def test_drops_duplicate_and_empty_columns(self):
        """A repeated column name is kept only once, and a column with no values at all is removed."""
        df = pd.DataFrame([[1, 2, np.nan]], columns=["a", "a", "empty"])
        out = app.clean_columns(df)
        assert list(out.columns) == ["a"]

    def test_converts_numeric_text_with_commas(self):
        """Numbers stored as text, like "1,000", are turned into real numbers."""
        df = pd.DataFrame({"n": ["1,000", "2,500", " 3 "]})
        out = app.clean_columns(df)
        assert pd.api.types.is_numeric_dtype(out["n"])
        assert out["n"].tolist() == [1000, 2500, 3]

    def test_keeps_real_text(self):
        """A column of real words is left as text even if one entry looks like a number."""
        df = pd.DataFrame({"name": ["cat", "dog", "1"]})
        out = app.clean_columns(df)
        assert out["name"].tolist() == ["cat", "dog", "1"]

    def test_does_not_modify_input(self):
        """Cleaning makes a copy and leaves the original table unchanged."""
        df = pd.DataFrame({" a": ["1", "2"]})
        app.clean_columns(df)
        assert list(df.columns) == [" a"]


# ---------------------------------------------------------------------------
# column_kinds, id_like, top_categories, color_scale: sorting and labelling columns
# ---------------------------------------------------------------------------
class TestColumnHelpers:
    def test_column_kinds(self):
        """Each column is sorted into the right kind: number, category, both, or text/ID."""
        n = 100
        df = pd.DataFrame({
            "temp": np.linspace(0, 1, n),                     # continuous number
            "flag": [0, 1] * (n // 2),                        # 0/1 flag -> category only
            "scale": [1, 2, 3, 4] * (n // 4),                 # small whole-number scale -> both
            "species": ["a", "b", "c", "d"] * (n // 4),       # text with few values -> category
            "name": [f"row{i}" for i in range(n)],            # unique text -> other
            "ok": [True, False] * (n // 2),                   # bool -> category
        })
        numeric, categorical, other = app.column_kinds(df)
        assert "temp" in numeric and "temp" not in categorical
        assert "flag" in categorical and "flag" not in numeric
        assert "scale" in categorical and "scale" in numeric
        assert "species" in categorical
        assert "ok" in categorical
        assert other == ["name"]

    def test_id_like(self):
        """ID columns (by name, or because every value is different) are spotted; measurements and groups are not."""
        df = pd.DataFrame({"patient_id": [1, 1, 2], "id": [1, 2, 2], "code": ["a", "b", "c"],
                           "value": [1.5, 1.5, 2.0], "grp": ["x", "x", "y"], "blank": [None] * 3})
        assert app.id_like(df, "patient_id")
        assert app.id_like(df, "id")
        assert app.id_like(df, "code")          # every value different
        assert not app.id_like(df, "value")     # floats are measurements
        assert not app.id_like(df, "grp")
        assert app.id_like(df, "blank")         # nothing in it

    def test_top_categories(self):
        """Only the k most common categories are kept; the rest, and empty cells, are grouped as "Other"."""
        s = pd.Series(["a"] * 5 + ["b"] * 3 + ["c"] * 2 + ["d"] + [None])
        out = app.top_categories(s, k=2)
        assert set(out) == {"a", "b", "Other"}
        assert (out == "Other").sum() == 4

    def test_top_categories_missing_label(self):
        """Empty cells are labelled "(missing)" when they are common enough to keep."""
        out = app.top_categories(pd.Series([None, None, "a"]), k=5)
        assert out.tolist() == ["(missing)", "(missing)", "a"]

    def test_color_scale_gray_for_other(self):
        """Chart colors list each category once, and "Other" and "(missing)" are drawn in gray."""
        scale = app.color_scale(["a", "Other", "b", "a", "(missing)"])
        assert scale.domain == ["a", "Other", "b", "(missing)"]
        assert scale.range[1] == app.GRAY and scale.range[3] == app.GRAY
        assert scale.range[0] != app.GRAY


# ---------------------------------------------------------------------------
# Machine learning: prediction models and clustering
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def iris():
    """The Iris flower sample dataset (150 flowers, 3 species), shared by several tests."""
    return app.sample_datasets()["Iris flowers (botany)"]()


class TestPrediction:
    def test_classification_iris(self, iris):
        """Predicting flower species: gradient boosting is over 85% accurate and far better than always
        guessing the most common species. The confusion matrix covers all 150 flowers and every input
        gets an importance score."""
        feats = tuple(c for c in iris.columns if c != "species")
        scores, detail, importance, n, note = app.run_prediction(iris, "iris-cls", "species", feats, "classification")
        assert n == 150 and note == ""
        gb = scores.set_index("Model").loc["Gradient boosting"]
        base = scores.set_index("Model").loc["Baseline (most common class)"]
        assert gb["Accuracy"] > 0.85
        assert gb["Accuracy"] > base["Accuracy"] + 0.3
        assert detail["Count"].sum() == 150            # confusion matrix covers every row
        assert set(importance["Feature"]) == set(feats)

    def test_regression_diabetes(self):
        """Predicting diabetes progression (a number): ridge regression explains over 30% of the variation
        (R² > 0.3), while the always-guess-the-average baseline scores about zero, as it should."""
        df = app.sample_datasets()["Diabetes progression (medicine)"]()
        feats = tuple(c for c in df.columns if c != "progression")
        scores, detail, importance, n, _ = app.run_prediction(df, "diab-reg", "progression", feats, "regression")
        s = scores.set_index("Model")
        assert n == len(df) == len(detail)
        assert s.loc["Ridge regression", "R²"] > 0.3
        assert abs(s.loc["Baseline (always the mean)", "R²"]) < 0.1

    def test_classification_needs_two_classes(self):
        """Trying to predict a column that has only one category gives a clear error instead of a crash."""
        df = pd.DataFrame({"x": range(10), "y": ["a"] * 10})
        with pytest.raises(ValueError):
            app.run_prediction(df, "one-class", "y", ("x",), "classification")

    def test_text_feature_is_handled(self, iris):
        """A text input column (here "big"/"small") can be used alongside number columns."""
        df = iris.assign(color=np.where(iris["petal length (cm)"] > 2.5, "big", "small"))
        _, _, importance, _, _ = app.run_prediction(df, "iris-text", "species", ("color", "sepal width (cm)"), "classification")
        assert len(importance) == 2


class TestClusters:
    def test_iris_clusters(self, iris):
        """K-means on Iris: silhouette scores are computed for 2 to 8 clusters, the best one is picked,
        every flower is placed in a cluster, and the 2-axis PCA map keeps over 90% of the variation."""
        cols = tuple(c for c in iris.columns if c != "species")
        sil, best, k, pts, profile, evr = app.run_clusters(iris, "iris-clu", cols, 0)
        assert set(sil) == set(range(2, 9))
        assert k == best == max(sil, key=sil.get)
        assert len(pts) == 150
        assert profile["Rows"].sum() == 150
        assert 0.9 < evr.sum() <= 1.0

    def test_chosen_k_is_used(self, iris):
        """When the user picks a number of clusters (here 4), that number is used."""
        cols = tuple(c for c in iris.columns if c != "species")
        _, _, k, pts, _, _ = app.run_clusters(iris, "iris-clu4", cols, 4)
        assert k == 4 and pts["Cluster"].nunique() == 4


# ---------------------------------------------------------------------------
# Kepler exoplanet analysis
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def kepler_raw():
    """The made-up Kepler demo table, shared by several tests."""
    return pd.read_csv(pd.io.common.BytesIO(app.make_kepler_demo()))


class TestKepler:
    def test_demo_is_recognized(self, kepler_raw):
        """The demo table has the full 9,564 rows and is recognized as a Kepler table,
        even when its column names are in capital letters."""
        assert len(kepler_raw) == 9564
        assert app.is_kepler(kepler_raw)
        assert app.is_kepler(kepler_raw.rename(columns=str.upper))  # case-insensitive

    def test_other_tables_not_kepler(self, iris):
        """A non-Kepler table (Iris) does not get the exoplanet tabs."""
        assert not app.is_kepler(iris)

    def test_demo_is_reproducible(self):
        """The demo data comes out exactly the same every time for the same seed."""
        assert app.make_kepler_demo(seed=1) == app.make_kepler_demo(seed=1)

    def test_prepare_adds_features(self, kepler_raw):
        """Preparing the table adds the physics features (star density, transit depth and duration
        ratios, log values, Earth Similarity Index), with no infinite values and ESI between 0 and 1."""
        df = app.kepler_prepare(kepler_raw)
        for c in ["star_density", "depth_ratio", "duration_ratio", "log_koi_period", "esi", "label"]:
            assert c in df.columns
        assert not np.isinf(df.select_dtypes("number").to_numpy()).any()
        assert df["esi"].dropna().between(0, 1).all()

    def test_prepare_earth_twin_and_bad_values(self, kepler_raw):
        """A planet exactly Earth's size and sunlight gets ESI = 1, and an impossible negative
        orbital period is turned into a missing value."""
        small = kepler_raw.head(3).copy()
        small.loc[0, ["koi_prad", "koi_insol"]] = [1.0, 1.0]   # exactly Earth
        small.loc[1, "koi_period"] = -5                        # impossible value
        df = app.kepler_prepare(small)
        assert df.loc[0, "esi"] == pytest.approx(1.0)
        assert np.isnan(df.loc[1, "koi_period"])

    def test_radius_valley_finds_gap(self):
        """With planet sizes built to have two groups (1.3 and 2.6 Earth radii), the valley is found
        between them, inside its bootstrap uncertainty band; the Gaussian mixture prefers two groups
        over one, and finds the two peaks in the right places."""
        rng = np.random.default_rng(0)
        log_r = np.concatenate([rng.normal(np.log10(1.3), 0.08, 1500), rng.normal(np.log10(2.6), 0.08, 1500)])
        v, ci, frac_ok, bic, peaks, curve = app.radius_valley(log_r, 0.12, 50)
        assert 1.5 < v < 2.3
        assert ci[0] <= v <= ci[1]
        assert bic[2] < bic[1]                                 # two populations beat one
        assert peaks[0] == pytest.approx(1.3, rel=0.1) and peaks[1] == pytest.approx(2.6, rel=0.1)
        assert len(curve) == 512

    def test_kepler_cv(self, kepler_raw):
        """The planet-vs-false-alarm model uses none of NASA's answer-revealing columns, gives every
        object a probability between 0 and 1, and separates planets from false alarms well (AUC > 0.8)."""
        df = app.kepler_prepare(kepler_raw)
        feats = tuple(app.K_FEATURES)
        assert not set(feats) & set(app.K_LEAKY)               # no answer-leaking columns
        scores, rocs, cals, imp, proba, n, rate = app.kepler_cv(
            df, "kepler-cv", feats, ("Gradient boosting", "Logistic regression"), 0.1, 15)
        assert len(proba) == len(df)
        assert ((proba >= 0) & (proba <= 1)).all()
        assert scores.set_index("Model").loc["Gradient boosting", "ROC AUC"] > 0.8
        assert 0 < rate < 1


def test_every_tab_has_an_explanation():
    """Every tab has both a short summary and a longer "how it works" explanation."""
    for topic in ["overview", "dist", "rel", "grp", "pred", "clu", "k_valley", "k_model", "k_cands", "k_hz"]:
        short, long = app.EXPLAIN[topic]
        assert short and long


# ---------------------------------------------------------------------------
# Full page, run headless with Streamlit's AppTest
# ---------------------------------------------------------------------------
from streamlit.testing.v1 import AppTest  # noqa: E402

SAMPLES = ["Iris flowers (botany)", "Wine chemistry (chemistry)", "Breast cancer diagnosis (medicine)",
           "Diabetes progression (medicine)", "Kepler exoplanets (made-up demo, NOT real data)"]


def test_page_starts_with_upload_prompt():
    """The website opens without errors and shows the "Data Explorer" welcome page."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Data Explorer"


@pytest.mark.parametrize("sample", SAMPLES)
def test_page_runs_with_sample(sample):
    """Choosing each sample dataset runs every tab of the website with no crashes or error messages.
    The Kepler demo also gets the extra exoplanet tabs and the "made-up data" warning."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=600).run()
    at.sidebar.radio[0].set_value("Try a sample dataset").run()
    at.sidebar.selectbox[0].set_value(sample).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.title[0].value == sample
    tab_labels = [t.label for t in at.tabs]
    assert "Overview" in tab_labels and "Clusters" in tab_labels
    if "Kepler" in sample:
        assert "🪐 Radius valley" in tab_labels
        assert at.warning  # made-up data warning is shown
