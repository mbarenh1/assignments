"""
Data Explorer: an interactive analysis website for any CSV file (built with Streamlit)
====================================================================================

Install the libraries once (VS Code terminal):

    python -m pip install streamlit pandas numpy scikit-learn scipy

Then press VS Code's Run button, or run:

    python -m streamlit run app.py

Your browser opens the site. Stop it with Ctrl+C in the terminal.

What it does with ANY table you upload (CSV, TSV, TXT or Excel):
  - Overview: size, column types, missing values, summary statistics
  - Distributions: histogram or bar chart of any column, optionally split by a group
  - Relationships: correlation heatmap, strongest pairs, scatter explorer
  - Compare groups: box plots plus ANOVA and Kruskal-Wallis tests with effect size
  - Predict: pick a column to predict; gradient boosting vs a linear model vs a baseline,
    5-fold cross-validation, feature importance
  - Clusters: k-means with silhouette scores and a PCA map

If the file is NASA's Kepler exoplanet table (Kaggle: nasa/kepler-exoplanet-search-results),
extra tabs appear: the radius valley, a planet-vs-false-alarm model grouped by star,
candidate ranking, and habitable-zone planets.
"""

import hashlib
import io
import subprocess
import sys
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit import runtime

# Pressing VS Code's Run button runs "python app.py". Relaunch through Streamlit so the site opens.
if __name__ == "__main__" and not runtime.exists():
    # Skip Streamlit's first-run "enter your email" question by saving a blank answer
    creds = Path.home() / ".streamlit" / "credentials.toml"
    if not creds.exists():
        creds.parent.mkdir(parents=True, exist_ok=True)
        creds.write_text('[general]\nemail = ""\n', encoding="utf-8")
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__,
                              "--browser.gatherUsageStats", "false", *sys.argv[1:]]))

import altair as alt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn import datasets as skdata
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, mean_absolute_error, r2_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (GroupShuffleSplit, KFold, StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Data Explorer", page_icon="🔭", layout="wide")

SEED = 42
APP_DIR = Path(__file__).parent
MAX_MODEL_ROWS = 30_000
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


# ===========================================================================
# Loading data
# ===========================================================================
@st.cache_data(show_spinner="Reading the file...")
def read_table(raw: bytes, name: str) -> pd.DataFrame:
    name = name.lower()
    if name.endswith((".xlsx", ".xls")):
        try:
            return pd.read_excel(io.BytesIO(raw))
        except ImportError:
            raise ValueError("Reading Excel files needs one more library. Run: python -m pip install openpyxl")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    header = lines[0] if lines else ""
    # Pick the separator that appears most in the header row (commas inside numbers can't fool this)
    sep = max([",", ";", "\t", "|"], key=header.count) if header else ","
    comment = "#" if text.lstrip().startswith("#") else None  # NASA archive files start with # comment lines
    return pd.read_csv(io.StringIO(text), sep=sep, comment=comment, low_memory=False)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() or f"column_{i}" for i, c in enumerate(df.columns)]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    df = df.dropna(axis=1, how="all")
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):  # text (object or string dtype)
            s = df[c].astype(str).str.strip().str.replace(",", "", regex=False)
            num = pd.to_numeric(s.where(df[c].notna()), errors="coerce")
            if num.notna().sum() >= 0.9 * df[c].notna().sum() and df[c].notna().any():
                df[c] = num  # text column that is really numbers
    return df


def _frame(loader, **kw) -> pd.DataFrame:
    bunch: Any = loader(as_frame=True, **kw)
    return bunch.frame


def sample_datasets() -> dict:
    iris_names: Any = skdata.load_iris()
    out = {
        "Iris flowers (botany)": lambda: _frame(skdata.load_iris).assign(
            species=lambda d: d["target"].map(dict(enumerate(iris_names.target_names)))).drop(columns="target"),
        "Wine chemistry (chemistry)": lambda: _frame(skdata.load_wine).rename(columns={"target": "cultivar"}).assign(
            cultivar=lambda d: "cultivar " + d["cultivar"].astype(str)),
        "Breast cancer diagnosis (medicine)": lambda: _frame(skdata.load_breast_cancer).assign(
            diagnosis=lambda d: d["target"].map({0: "malignant", 1: "benign"})).drop(columns="target"),
        "Diabetes progression (medicine)": lambda: _frame(skdata.load_diabetes, scaled=False).rename(
            columns={"target": "progression"}),
    }
    kepler_file = APP_DIR / "data" / "cumulative.csv"
    if kepler_file.exists():
        out = {"Your Kepler file (data/cumulative.csv)": lambda: read_table(kepler_file.read_bytes(), "cumulative.csv"), **out}
    out["Kepler exoplanets (made-up demo, NOT real data)"] = lambda: pd.read_csv(io.BytesIO(make_kepler_demo()))
    return out


# ===========================================================================
# Generic analysis helpers
# ===========================================================================
def column_kinds(df: pd.DataFrame):
    numeric, categorical, other = [], [], []
    for c in df.columns:
        s = df[c]
        nun = s.nunique(dropna=True)
        if pd.api.types.is_bool_dtype(s):
            categorical.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            vals = s.dropna()
            whole = bool(len(vals)) and bool((vals % 1 == 0).all())
            if nun <= 10 and whole and nun < len(s) * 0.5:
                categorical.append(c)  # e.g. 0/1 flags, codes like 1, 2, 3
                if nun > 2:
                    numeric.append(c)  # small whole-number scales work as both
            else:
                numeric.append(c)
        elif nun <= 50:
            categorical.append(c)
        else:
            other.append(c)
    return numeric, categorical, other


def id_like(df: pd.DataFrame, c: str) -> bool:
    s = df[c].dropna()
    if len(s) == 0:
        return True
    if pd.api.types.is_float_dtype(s):
        return False
    return s.nunique() > 0.95 * len(s) or any(k in c.lower() for k in ("_id", "id_", "uuid")) or c.lower() in ("id", "index", "unnamed: 0")


def top_categories(s: pd.Series, k: int = 7) -> pd.Series:
    s = s.astype("string").fillna("(missing)")
    keep = s.value_counts().index[:k]
    return s.where(s.isin(keep), "Other")


def color_scale(values) -> alt.Scale:
    vals = list(dict.fromkeys(values))
    return alt.Scale(domain=vals, range=[GRAY if v in ("Other", "(missing)") else CATEGORICAL[i % 8] for i, v in enumerate(vals)])


@st.cache_data(show_spinner="Training and cross-validating models...")
def run_prediction(_df: pd.DataFrame, key: str, target: str, feats: tuple, task: str) -> Any:
    data = _df[list(feats) + [target]].dropna(subset=[target])
    note = ""
    if len(data) > MAX_MODEL_ROWS:
        data = data.sample(MAX_MODEL_ROWS, random_state=SEED)
        note = f"Using a random sample of {MAX_MODEL_ROWS:,} rows to keep it fast."
    X = data[list(feats)].copy()
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cat_cols:
        X[c] = X[c].astype("string").fillna("(missing)").astype("category")
    num_cols = [c for c in X.columns if c not in cat_cols]
    linear_prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", max_categories=30)), cat_cols)])

    if task == "classification":
        y = data[target].astype("string").fillna("(missing)")
        counts = y.value_counts()
        y = y[y.isin(counts[counts >= 2].index)]
        X = X.loc[y.index]
        folds = int(min(5, y.value_counts().min()))
        if folds < 2 or y.nunique() < 2:
            raise ValueError("Each class needs at least 2 rows, and there must be at least 2 classes.")
        cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
        models = {"Gradient boosting": HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=SEED),
                  "Logistic regression": make_pipeline(linear_prep, LogisticRegression(max_iter=3000)),
                  "Baseline (most common class)": DummyClassifier(strategy="most_frequent")}
        rows, preds = [], {}
        classes = sorted(y.unique())
        for name, m in models.items():
            proba = np.asarray(cross_val_predict(m, X, y, cv=cv, method="predict_proba"))
            pred = np.array(classes)[proba.argmax(1)]
            preds[name] = pred
            row = {"Model": name, "Accuracy": accuracy_score(y, pred), "Balanced accuracy": balanced_accuracy_score(y, pred),
                   "F1 (macro)": f1_score(y, pred, average="macro")}
            try:
                row["ROC AUC"] = roc_auc_score(y, proba[:, 1]) if len(classes) == 2 else roc_auc_score(y, proba, multi_class="ovr", labels=classes)
            except ValueError:
                row["ROC AUC"] = np.nan
            rows.append(row)
        cm = confusion_matrix(y, preds["Gradient boosting"], labels=classes)
        detail = pd.DataFrame([(a, p, int(cm[i, j])) for i, a in enumerate(classes) for j, p in enumerate(classes)],
                              columns=["Actual", "Predicted", "Count"])
        scoring = "balanced_accuracy"
    else:
        y = pd.to_numeric(data[target], errors="coerce").dropna()
        X = X.loc[y.index]
        cv = KFold(5, shuffle=True, random_state=SEED)
        models = {"Gradient boosting": HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=SEED),
                  "Ridge regression": make_pipeline(linear_prep, Ridge()),
                  "Baseline (always the mean)": DummyRegressor()}
        rows, preds = [], {}
        for name, m in models.items():
            pred = cross_val_predict(m, X, y, cv=cv)
            preds[name] = pred
            rows.append({"Model": name, "R²": r2_score(y, pred), "MAE": mean_absolute_error(y, pred),
                         "RMSE": float(np.sqrt(np.mean((y - pred) ** 2)))})
        detail = pd.DataFrame({"Actual": y.to_numpy(), "Predicted": preds["Gradient boosting"]})
        scoring = "r2"

    strat = y if task == "classification" else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=strat)
    gb = models["Gradient boosting"].fit(Xtr, ytr)
    imp = permutation_importance(gb, Xte, yte, scoring=scoring, n_repeats=8, random_state=SEED)
    importance = pd.DataFrame({"Feature": list(X.columns), "Importance": np.asarray(imp["importances_mean"]),
                               "sd": np.asarray(imp["importances_std"])}).sort_values("Importance", ascending=False)
    return pd.DataFrame(rows), detail, importance, len(y), note


@st.cache_data(show_spinner="Finding clusters...")
def run_clusters(_df: pd.DataFrame, key: str, cols: tuple, k_choice: int) -> Any:
    data = _df[list(cols)].dropna()
    if len(data) > 5000:
        data = data.sample(5000, random_state=SEED)
    Z = StandardScaler().fit_transform(data)
    sil = {}
    for k in range(2, min(9, len(data))):
        labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)  # pyright: ignore[reportArgumentType]
        sil[k] = silhouette_score(Z, labels, sample_size=min(2000, len(data)), random_state=SEED)
    best = max(sil, key=lambda k: sil[k])
    k = k_choice or best
    labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)  # pyright: ignore[reportArgumentType]
    pca = PCA(2, random_state=SEED).fit(Z)
    xy = pca.transform(Z)
    pts = pd.DataFrame({"PC1": xy[:, 0], "PC2": xy[:, 1], "Cluster": [f"Cluster {i + 1}" for i in labels]}, index=data.index)
    profile = data.assign(Cluster=pts["Cluster"].to_numpy()).groupby("Cluster").mean().round(3)
    profile.insert(0, "Rows", pts["Cluster"].value_counts().sort_index())
    return sil, best, k, pts, profile, pca.explained_variance_ratio_


# ===========================================================================
# Plain-language explanations shown at the top of each tab
# ===========================================================================
EXPLAIN = {
    "overview": (
        "A first look at the table, to check its size and quality before trusting any analysis.",
        """
- **Rows and columns.** Each row is one record (a sample, a patient, a planet); each column is one measurement.
- **Column types.** The site sorts every column into one of three kinds:
  - **number**: measurements like temperature or mass.
  - **category**: a small set of labels like species, site or a 0/1 flag.
  - **text / ID**: names, IDs or dates that are different in almost every row. These are left out of the analyses because they can't be averaged or compared.
- **Missing values.** The share of empty cells. A column with many gaps can bias results, because the rows that are filled in may not be typical.
- **Duplicate rows.** Identical rows, often from copying data twice. They make results look more certain than they are.
- **Summary statistics.**
  - **mean** is the average.
  - **std** (standard deviation) is how far values typically sit from the mean.
  - **min, median and max** are the smallest, middle and largest values.
  - If the mean and median are far apart, the column is skewed by a few very large or very small values.
""",
    ),
    "dist": (
        "Shows how the values of one column are spread out: which values are common, which are rare, and whether there are outliers.",
        """
- **Histogram (number columns).** The range of values is cut into bins. Each bar's height is how many rows fall in that bin, so tall bars are common values.
- **What to look for:**
  - **Shape.** A symmetric bell is "normal". A long tail on one side is "skewed". Two peaks often mean two different groups are mixed together.
  - **Outliers.** Isolated bars far from the rest are either errors or interesting cases.
- **Skewness.** Near 0 means symmetric. Above 1 or below −1 means strongly lopsided.
- **Log scale.** Plots the logarithm of each value, which spreads out data that spans many orders of magnitude (like 0.1 to 10,000).
- **Split by.** Draws one histogram per group on top of each other, so you can see whether groups differ.
- **Bar chart (category columns).** How many rows each category has.
""",
    ),
    "rel": (
        "Measures how strongly pairs of numeric columns move together, and lets you plot any two against each other.",
        """
- **Correlation (r)** runs from −1 to +1:
  - **+1**: both columns always rise together.
  - **−1**: one rises as the other falls.
  - **0**: no steady relationship.
- **Pearson** measures straight-line relationships and can be thrown off by a few extreme values.
- **Spearman** first replaces each value by its rank (1st, 2nd, 3rd...). It catches any steady up or down trend, curved or straight, and isn't fooled by outliers.
- **Heatmap.** Each square is one pair of columns: blue is positive, orange is negative, pale is close to zero.
- **Scatter plot.** Each dot is one row. The dashed line is the best-fitting straight line (least squares).
- **p-value.** How likely a correlation at least this strong would be by pure chance if there were really no relationship. Below 0.05 is usually called "statistically significant". In big datasets even tiny, unimportant correlations become significant, so look at the size of r too.
- **Correlation is not causation.** Two columns can move together because a third thing drives both.
""",
    ),
    "grp": (
        "Tests whether a numeric measurement really differs between groups, or whether the differences could just be chance.",
        """
- **Box plot.** For each group:
  - The **box** covers the middle 50% of values, from the 25th to the 75th percentile.
  - The **white line** is the median.
  - The **whiskers** reach the normal range of the data.
  - **Dots** are outliers.
- **ANOVA (F test).** Compares how far apart the group averages are with how much values vary inside each group. A big F means the groups are clearly separated. It assumes each group is roughly bell-shaped with a similar spread.
- **Kruskal-Wallis (H test).** Asks the same question using ranks instead of raw values, so it is safer with skewed data or outliers. The site's verdict uses this test.
- **p-value.** The chance of seeing differences this large if the groups were really the same. Below 0.05 counts as significant.
- **Effect size (η², "eta squared").** The share of all the variation in the measurement that is explained by which group a row is in: 0.01 is small, 0.06 is medium, 0.14 or more is large. A result can be significant but tiny, so check both.
""",
    ),
    "pred": (
        "Trains machine-learning models to predict the column you choose from the other columns. It shows how predictable that column is and which inputs carry the information.",
        """
- **Classification or regression.** Predicting a category (species, diagnosis) is classification. Predicting a number (temperature, price) is regression.
- **The three models:**
  - **Gradient boosting** builds hundreds of small decision trees, each one correcting the mistakes of the ones before. It can learn curved patterns and interactions between inputs.
  - **Linear model** (logistic regression for categories, ridge regression for numbers) adds up the inputs with a weight for each. It is simpler and easier to interpret.
  - **Baseline** always guesses the most common category, or the average number. A model is only useful if it clearly beats this.
- **5-fold cross-validation.** The rows are split into 5 parts. The models train on 4 parts and predict the 5th, and this repeats until every row has been predicted by a model that never saw it. This measures how well the model works on new data, not how well it memorized.
- **Scores for categories:**
  - **Accuracy** is the share of predictions that are right.
  - **Balanced accuracy** averages the accuracy for each class, which is fairer when one class is much more common.
  - **F1** balances catching every case against raising false alarms.
  - **ROC AUC** measures how well the model ranks rows (0.5 is guessing, 1 is perfect).
- **Scores for numbers:**
  - **R²** is the share of variation explained (1 is perfect, 0 is no better than guessing the average, below 0 is worse).
  - **MAE** is the average size of an error, in the column's own units.
  - **RMSE** is similar but punishes big errors more.
- **Confusion matrix.** Rows are the true classes and columns are the predictions. The diagonal shows the correct predictions.
- **Predicted vs actual.** Dots on the dashed line are perfect predictions.
- **Which inputs matter (permutation importance).** Each input is shuffled on data the model didn't train on, and the drop in score is measured. A big drop means the model relies on that input.
- **Watch out for leakage.** If an input is calculated from the answer, the model looks brilliant but has learned nothing. Remove such columns from the inputs.
""",
    ),
    "clu": (
        "Looks for natural groups in the data without being told any labels (\"unsupervised\" learning).",
        """
- **K-means.** Places k centre points, assigns every row to its nearest centre, moves each centre to the average of its rows, and repeats until nothing changes.
- **Standardizing.** Each column is first rescaled to the same spread, so a column measured in thousands doesn't drown out one measured in decimals.
- **Silhouette score.** For each row, compares how close it is to its own cluster with how close it is to the next nearest cluster, then averages over all rows (−1 to 1):
  - above 0.5 is strong, well-separated groups
  - 0.25 to 0.5 is moderate
  - below 0.25 is weak or no real grouping
  The site tries 2 to 8 clusters and suggests the best one.
- **PCA map.** The data has many columns, so it can't be drawn directly. Principal component analysis combines them into two new axes that keep as much of the variation as possible. The percentage on each axis says how much it keeps.
- **Cluster averages.** The table describes what makes each cluster different from the others.
- **Caution.** K-means always returns clusters, even from data with no real groups, so check the silhouette score before believing them.
""",
    ),
    "k_valley": (
        "Tests a real result in planetary science: planets between about 1.5 and 2 times Earth's size are surprisingly rare.",
        """
- **Background.** Kepler found planets by watching stars dim slightly when a planet passed in front of them (a "transit"). How much the star dims tells us the planet's size.
- **The theory.** Small planets close to their star can lose their gas atmospheres to the star's heat and radiation. This leaves two kinds of planet: bare rocky "super-Earths" below the gap and gas-wrapped "sub-Neptunes" above it. The gap between them is the **radius valley**.
- **Smoothed curve (kernel density estimate).** A smooth version of the histogram, made by placing a small bell curve on every planet and adding them up. Radius is used on a log scale. The deepest dip between 1.3 and 2.6 Earth radii is taken as the valley.
- **Bootstrap.** The planet list is resampled with replacement hundreds of times, and the valley is found again each time. The middle 95% of those answers is the grey band: the uncertainty in the valley's position.
- **Gaussian mixture and BIC.** Fits the sizes with 1, 2 or 3 bell curves. BIC scores each fit, with a penalty for extra complexity, and lower is better. If 2 bell curves beat 1, the data favour two separate populations.
- **Caveat.** Planet sizes depend on estimates of each star's size, which have errors that blur the gap. Specialist studies with refined stars see a sharper valley.
- **Settings** (in the sidebar under Kepler settings): which orbits to include, how much smoothing, and how many bootstrap resamples.
""",
    ),
    "k_model": (
        "Many Kepler signals are not planets. This model learns to tell real planets from false alarms using objects whose answer is already known.",
        """
- **False alarms.** Common causes are two stars eclipsing each other, a background star blending in, or instrument noise.
- **Training data.** Objects NASA has already labelled CONFIRMED or FALSE POSITIVE.
- **Physics features.** From the star's surface gravity and radius, the site calculates the star's mass and density. From those it predicts how deep and how long a real planet's transit should be. False alarms often don't match these predictions (`depth_ratio`, `duration_ratio`).
- **Grouped by star.** Planets around the same star share that star's properties. Keeping them in the same fold stops the model from scoring well just by recognizing the star.
- **Left out on purpose.** NASA's own vetting results (koi_score and the false-positive flags) are excluded, because they contain the answer.
- **ROC curve.** As the model's threshold is lowered, it accepts more real planets (up) but also more false alarms (right). A curve hugging the top-left corner is better, and the area under it is the AUC.
- **Calibration.** Checks whether the probabilities are honest: of objects given 80%, are about 80% really planets? Points near the dashed diagonal mean yes.
- **Importance.** How much the score drops when each measurement is shuffled. A big drop means the model relies on it.
""",
    ),
    "k_cands": (
        "Uses the trained model to rate the signals that are still unconfirmed, ranking which ones most likely are real planets.",
        """
- **Candidates.** Signals that haven't yet been confirmed or ruled out. The model gives each one a probability of being a real planet.
- **Independent check.** NASA's own disposition score was never shown to the model. If the model's ranking agrees with it, that is evidence the model learned something real.
- **A ranking, not a discovery.** Confirming a planet needs follow-up observations, such as measuring the star's wobble.
- Use the search box and minimum score to filter, and download the table as a CSV.
""",
    ),
    "k_hz": (
        "Finds small planets that receive about as much starlight as Earth, where liquid water could exist on a rocky surface.",
        """
- **Habitable zone.** The range of distances from a star where a rocky planet could have liquid water. Instead of distance, the site uses **starlight received relative to Earth** (insolation), which works for stars of any brightness.
- **Default box:**
  - **0.5 to 2 Earth radii**, small enough to probably be rocky (below the radius valley)
  - **0.25 to 1.5 times Earth's sunlight**, an optimistic habitable range
  Move the sliders to change the box.
- **Earth Similarity Index (ESI).** A score from 0 to 1 for how close a planet's size and starlight are to Earth's, where 1 means identical.
- **Limits.** This is not evidence of life or water. It ignores atmospheres, star flares and planet mass, and star size estimates carry 10 to 30% uncertainty.
""",
    ),
}


def explain(topic: str):
    short, long = EXPLAIN[topic]
    st.markdown(f"**What this does:** {short}")
    with st.expander("How it works and how to read the results"):
        st.markdown(long)


# ===========================================================================
# Generic tabs
# ===========================================================================
def generic_tabs(df: pd.DataFrame, key: str, tabs):
    numeric, categorical, other = column_kinds(df)  # widget keys include the dataset hash so settings reset per file
    t_over, t_dist, t_rel, t_grp, t_pred, t_clu = tabs

    with t_over:
        explain("overview")
        c = st.columns(4)
        c[0].metric("Rows", f"{len(df):,}")
        c[1].metric("Columns", f"{df.shape[1]:,}")
        c[2].metric("Missing values", f"{df.isna().mean().mean():.1%}")
        c[3].metric("Duplicate rows", f"{df.duplicated().sum():,}")
        st.write(f"**{len(numeric)}** numeric, **{len(categorical)}** category and **{len(other)}** text or ID columns.")
        summary = pd.DataFrame({
            "Type": ["number" if c in numeric else "category" if c in categorical else "text / ID" for c in df.columns],
            "Missing": df.isna().mean().to_numpy(), "Unique values": df.nunique().to_numpy()}, index=df.columns)
        num_stats = df[numeric].describe().T[["mean", "std", "min", "50%", "max"]].rename(columns={"50%": "median"}) if numeric else pd.DataFrame()
        summary = summary.join(num_stats)
        st.dataframe(summary, width="stretch", column_config={"Missing": st.column_config.ProgressColumn("Missing", min_value=0, max_value=1, format="percent")})
        st.markdown("**First rows**")
        st.dataframe(df.head(50), width="stretch")

    with t_dist:
        explain("dist")
        cols = numeric + [c for c in categorical if c not in numeric]
        if not cols:
            st.info("No numeric or category columns to plot.")
        else:
            a, b, c3 = st.columns([2, 2, 1])
            col = str(a.selectbox("Column", cols, key=f"dist_col_{key[:8]}"))
            split = str(b.selectbox("Split by", ["(none)"] + [c for c in categorical if c != col], key=f"dist_split_{key[:8]}"))
            if col in numeric:
                s = df[col].dropna()
                logx = c3.toggle("Log scale", False, disabled=bool((s <= 0).any()), key=f"dist_log_{key[:8]}")
                d = df[[col]].assign(group=top_categories(df[split]) if split != "(none)" else "all").dropna(subset=[col])
                if logx:
                    d = d.assign(**{col: np.log10(d[col])})
                enc_color = alt.Color("group:N", title=split, scale=color_scale(d["group"])) if split != "(none)" else alt.value(BLUE)
                chart = alt.Chart(d).mark_bar(opacity=0.75 if split != "(none)" else 1, binSpacing=1).encode(
                    x=alt.X(f"{col}:Q", bin=alt.Bin(maxbins=40), title=f"log10({col})" if logx else col),
                    y=alt.Y("count():Q", title="Rows", stack=None), color=enc_color,
                    tooltip=[alt.Tooltip("count():Q", title="Rows")])
                st.altair_chart(chart.properties(height=380), width="stretch")
                sk = stats.skew(s) if len(s) > 2 else np.nan
                st.caption(f"Mean {s.mean():.4g}, median {s.median():.4g}, standard deviation {s.std():.4g}, "
                           f"skewness {sk:.2f}{' (strongly skewed, try the log scale)' if abs(sk) > 1 and not (s <= 0).any() else ''}. "
                           f"{df[col].isna().sum():,} missing.")
            else:
                d = df.assign(value=top_categories(df[col], 15))
                if split != "(none)":
                    d = d.assign(group=top_categories(df[split]))
                    chart = alt.Chart(d).mark_bar().encode(y=alt.Y("value:N", sort="-x", title=col), x=alt.X("count():Q", title="Rows"),
                                                           color=alt.Color("group:N", title=split, scale=color_scale(d["group"])),
                                                           tooltip=["value:N", "group:N", "count():Q"])
                else:
                    chart = alt.Chart(d).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                        y=alt.Y("value:N", sort="-x", title=col), x=alt.X("count():Q", title="Rows"), tooltip=["value:N", "count():Q"])
                st.altair_chart(chart.properties(height=max(200, 28 * d["value"].nunique())), width="stretch")

    with t_rel:
        explain("rel")
        if len(numeric) < 2:
            st.info("Needs at least two numeric columns.")
        else:
            use = df[numeric].loc[:, df[numeric].std() > 0]
            use = use[use.notna().mean().sort_values(ascending=False).index[:30]]
            method = st.radio("Correlation", ["Pearson (straight-line)", "Spearman (rank, robust to outliers)"], horizontal=True)
            corr = use.corr(method="spearman" if method.startswith("Spearman") else "pearson")
            long = corr.stack().reset_index()
            long.columns = ["A", "B", "r"]
            st.altair_chart(alt.Chart(long).mark_rect().encode(
                x=alt.X("A:N", title=None, sort=list(corr.columns)), y=alt.Y("B:N", title=None, sort=list(corr.columns)),
                color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=[ORANGE, "#efefef", BLUE]), title="r"),
                tooltip=["A", "B", alt.Tooltip("r:Q", format=".2f")]).properties(height=max(300, 22 * len(corr))), width="stretch")
            pairs = long[long["A"] < long["B"]].assign(abs_r=lambda d: d["r"].abs()).sort_values("abs_r", ascending=False).head(10)
            st.markdown("**Strongest relationships**")
            st.dataframe(pairs[["A", "B", "r"]], hide_index=True, width="stretch",
                         column_config={"r": st.column_config.NumberColumn("Correlation", format="%.3f")})

            st.markdown("**Scatter explorer** (scroll to zoom, drag to pan)")
            a, b, c3, d4, e5 = st.columns([2, 2, 2, 1, 1])
            first = pairs.iloc[0] if len(pairs) else None
            xcol = str(a.selectbox("X", numeric, index=numeric.index(first["A"]) if first is not None else 0, key=f"sx_{key[:8]}"))
            ycol = str(b.selectbox("Y", numeric, index=numeric.index(first["B"]) if first is not None else 1, key=f"sy_{key[:8]}"))
            ccol = str(c3.selectbox("Color by", ["(none)"] + categorical + numeric, key=f"sc_{key[:8]}"))
            logx, logy = d4.toggle("Log X", False, key=f"lx_{key[:8]}"), e5.toggle("Log Y", False, key=f"ly_{key[:8]}")
            d = df.dropna(subset=[xcol, ycol])
            if logx:
                d = d[d[xcol] > 0]
            if logy:
                d = d[d[ycol] > 0]
            if len(d) > 20000:
                d = d.sample(20000, random_state=SEED)
            if ccol == "(none)":
                color = alt.value(BLUE)
            elif ccol in categorical and ccol not in numeric:
                d = d.assign(**{ccol: top_categories(d[ccol])})
                color = alt.Color(f"{ccol}:N", scale=color_scale(d[ccol]))
            else:
                color = alt.Color(f"{ccol}:Q", scale=alt.Scale(range=["#cce3fd", "#0e3d7e"]))
            tips = [alt.Tooltip(f"{xcol}:Q", format=".4g"), alt.Tooltip(f"{ycol}:Q", format=".4g")] + ([alt.Tooltip(f"{ccol}")] if ccol != "(none)" else [])
            pts = alt.Chart(d).mark_circle(size=28, opacity=0.6).encode(
                x=alt.X(f"{xcol}:Q", scale=alt.Scale(type="log" if logx else "linear", zero=False)),
                y=alt.Y(f"{ycol}:Q", scale=alt.Scale(type="log" if logy else "linear", zero=False)), color=color, tooltip=tips)
            chart = pts
            if not logx and not logy and len(d) > 3:
                chart = pts + pts.transform_regression(xcol, ycol).mark_line(color="#333", strokeDash=[5, 4], size=1.5).encode(color=alt.value("#333"))
            st.altair_chart(chart.properties(height=440).interactive(), width="stretch")
            if len(d) > 3:
                r, p = stats.pearsonr(d[xcol], d[ycol])
                rho, p2 = stats.spearmanr(d[xcol], d[ycol])
                st.caption(f"Pearson r = {r:.3f} (p = {p:.2g}), Spearman ρ = {rho:.3f} (p = {p2:.2g}), n = {len(d):,}. Dashed line: least-squares fit.")

    with t_grp:
        explain("grp")
        groupable = [c for c in categorical if 2 <= df[c].nunique() <= 20]
        if not groupable or not numeric:
            st.info("Needs a category column with 2 to 20 groups and a numeric column.")
        else:
            a, b = st.columns(2)
            g = str(a.selectbox("Group by", groupable, key=f"g_by_{key[:8]}"))
            v = str(b.selectbox("Measure", [c for c in numeric if c != g], key=f"g_val_{key[:8]}"))
            d = df[[g, v]].dropna().assign(**{g: lambda x: x[g].astype(str)})
            groups = [x[v].to_numpy() for _, x in d.groupby(g) if len(x) >= 2]
            st.altair_chart(alt.Chart(d).mark_boxplot(size=36, extent=1.5, median={"color": "white"}).encode(
                x=alt.X(f"{g}:N", title=g, axis=alt.Axis(labelAngle=0)), y=alt.Y(f"{v}:Q", title=v, scale=alt.Scale(zero=False)),
                color=alt.Color(f"{g}:N", scale=color_scale(sorted(d[g].unique())), legend=None)
            ).properties(height=380), width="stretch")
            table = d.groupby(g)[v].agg(["count", "mean", "median", "std"]).round(4)
            st.dataframe(table, width="stretch")
            if len(groups) >= 2:
                f, p_anova = stats.f_oneway(*groups)
                h, p_kw = stats.kruskal(*groups)
                grand = d[v].mean()
                eta2 = sum(len(x) * (x.mean() - grand) ** 2 for x in groups) / ((d[v] - grand) ** 2).sum()
                size = "large" if eta2 >= 0.14 else "medium" if eta2 >= 0.06 else "small" if eta2 >= 0.01 else "negligible"
                verdict = "differ significantly" if p_kw < 0.05 else "do not differ significantly"
                st.markdown(f"The groups **{verdict}** in {v} (Kruskal-Wallis H = {h:.2f}, p = {p_kw:.3g}; "
                            f"ANOVA F = {f:.2f}, p = {p_anova:.3g}). Effect size η² = {eta2:.3f} ({size}): "
                            f"{eta2:.0%} of the variation in {v} is explained by {g}.")

    with t_pred:
        explain("pred")
        candidates = [c for c in df.columns if not id_like(df, c) and c not in other]
        if len(candidates) < 2:
            st.info("Needs at least two usable columns.")
            return
        mostly_full = [c for c in candidates if df[c].notna().mean() >= 0.8]
        default_t = (mostly_full or candidates)[-1]  # datasets usually put the target last
        a, b = st.columns([2, 1])
        target = str(a.selectbox("Column to predict", candidates, index=candidates.index(default_t), key=f"target_{key[:8]}"))
        auto = "classification" if (target in categorical and (target not in numeric or df[target].nunique() <= 10)) else "regression"
        task = str(b.radio("Type", ["classification", "regression"], index=0 if auto == "classification" else 1, horizontal=True, key=f"task_{target}_{key[:8]}",
                       help="Classification predicts a category; regression predicts a number."))
        usable = [c for c in candidates if c != target and (c in numeric or df[c].nunique() <= 50)]
        feats = st.multiselect("Use these columns as inputs", usable, default=usable, key=f"feats_{key[:8]}",
                               help="Remove any column that gives away the answer (for example, a column calculated from the target).")
        if task == "regression" and not pd.api.types.is_numeric_dtype(df[target]):
            st.warning("Regression needs a numeric column to predict.")
        elif not feats:
            st.info("Pick at least one input column.")
        else:
            try:
                metrics, detail, importance, n, note = run_prediction(df, key, target, tuple(feats), task)
            except ValueError as e:
                st.error(str(e))
                return
            main = "Balanced accuracy" if task == "classification" else "R²"
            gb, base = metrics.loc[metrics.iloc[:-1][main].idxmax()], metrics.iloc[-1]  # best real model vs baseline
            if task == "classification":
                st.subheader(f"{gb['Model']} predicts {target} with {gb['Balanced accuracy']:.1%} balanced accuracy "
                             f"(baseline {base['Balanced accuracy']:.1%})")
                fmt = {"Accuracy": "{:.1%}", "Balanced accuracy": "{:.1%}", "F1 (macro)": "{:.3f}", "ROC AUC": "{:.3f}"}
            else:
                st.subheader(f"{gb['Model']} explains {max(gb['R²'], 0):.0%} of the variation in {target} (R² = {gb['R²']:.3f})")
                fmt = {"R²": "{:.3f}", "MAE": "{:.4g}", "RMSE": "{:.4g}"}
            st.write(f"{n:,} rows, 5-fold cross-validation: every prediction comes from a model that never saw that row. {note}")
            st.dataframe(metrics.style.format(fmt, na_rep="–"), hide_index=True, width="stretch")
            if (task == "classification" and gb["Balanced accuracy"] > 0.995) or (task == "regression" and gb["R²"] > 0.995):
                st.warning("Near-perfect scores often mean an input column leaks the answer. Check the most important feature below.")
            l, r = st.columns(2)
            with l:
                if task == "classification":
                    st.markdown("**Confusion matrix** (gradient boosting)")
                    base_c = alt.Chart(detail).encode(x=alt.X("Predicted:N"), y=alt.Y("Actual:N"))
                    st.altair_chart((base_c.mark_rect().encode(color=alt.Color("Count:Q", scale=alt.Scale(range=["#f2f7fd", BLUE]), legend=None),
                                                               tooltip=["Actual", "Predicted", "Count"])
                                     + base_c.mark_text(fontSize=13).encode(text="Count:Q")).properties(height=360), width="stretch")
                else:
                    st.markdown("**Predicted vs actual** (gradient boosting)")
                    lo, hi = float(detail.min().min()), float(detail.max().max())
                    dd = detail.sample(min(len(detail), 5000), random_state=SEED)
                    st.altair_chart((alt.Chart(dd).mark_circle(size=22, opacity=0.5, color=BLUE).encode(
                        x=alt.X("Actual:Q", scale=alt.Scale(domain=[lo, hi])), y=alt.Y("Predicted:Q", scale=alt.Scale(domain=[lo, hi])),
                        tooltip=[alt.Tooltip("Actual:Q", format=".4g"), alt.Tooltip("Predicted:Q", format=".4g")])
                        + alt.Chart(pd.DataFrame({"a": [lo, hi]})).mark_line(color="#333", strokeDash=[5, 4]).encode(x=alt.X("a:Q", title="Actual"), y=alt.Y("a:Q", title="Predicted"))
                    ).properties(height=360), width="stretch")
            with r:
                st.markdown("**Which inputs matter** (drop in score when each is shuffled)")
                imp = importance.head(15)
                st.altair_chart(alt.Chart(imp).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                    x=alt.X("Importance:Q"), y=alt.Y("Feature:N", sort="-x", title=None),
                    tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")]).properties(height=360), width="stretch")

    with t_clu:
        explain("clu")
        if len(numeric) < 2:
            st.info("Needs at least two numeric columns.")
        else:
            default = [c for c in numeric if not id_like(df, c)][:10]
            cols = st.multiselect("Columns to cluster on", numeric, default=default, key=f"clu_cols_{key[:8]}")
            if len(cols) < 2 or len(df[cols].dropna()) < 20:
                st.info("Pick at least two columns with enough complete rows.")
            else:
                k_pick = st.select_slider("Number of clusters", ["Best by silhouette", 2, 3, 4, 5, 6, 7, 8], key=f"k_{key[:8]}")
                sil, best, k, pts, profile, var = run_clusters(df, key, tuple(cols), 0 if k_pick == "Best by silhouette" else int(k_pick))
                st.subheader(f"{k} clusters" + (" (best silhouette score)" if k == best else f" (best by silhouette would be {best})"))
                st.write("K-means on standardized columns. The silhouette score (−1 to 1) measures how well separated the clusters are; "
                         f"above 0.5 is strong structure, below 0.25 is weak. Best here: {sil[best]:.2f} at k = {best}.")
                l, r = st.columns([2, 1])
                with l:
                    st.altair_chart(alt.Chart(pts).mark_circle(size=24, opacity=0.65).encode(
                        x=alt.X("PC1:Q", title=f"Principal component 1 ({var[0]:.0%} of variation)"),
                        y=alt.Y("PC2:Q", title=f"Principal component 2 ({var[1]:.0%})"),
                        color=alt.Color("Cluster:N", scale=color_scale(sorted(pts["Cluster"].unique()))), tooltip=["Cluster"]
                    ).properties(height=400).interactive(), width="stretch")
                with r:
                    sd = pd.DataFrame({"k": list(sil), "Silhouette": list(sil.values())})
                    st.altair_chart(alt.Chart(sd).mark_line(point=True, color=BLUE).encode(
                        x=alt.X("k:O", title="Number of clusters"), y="Silhouette:Q", tooltip=["k", alt.Tooltip("Silhouette:Q", format=".3f")]
                    ).properties(height=400), width="stretch")
                st.markdown("**Cluster averages**")
                st.dataframe(profile, width="stretch")


# ===========================================================================
# Kepler-specific analysis (only when the Kepler columns are present)
# ===========================================================================
K_REQUIRED = ["kepid", "koi_disposition", "koi_period", "koi_prad", "koi_depth",
              "koi_duration", "koi_srad", "koi_slogg", "koi_insol", "koi_teq"]
K_FEATURES = ["log_koi_period", "log_koi_prad", "log_koi_depth", "koi_duration", "koi_impact",
              "koi_model_snr", "koi_teq", "log_koi_insol", "koi_steff", "koi_slogg", "koi_srad",
              "koi_kepmag", "koi_tce_plnt_num", "star_density", "depth_ratio", "duration_ratio"]
K_LEAKY = ["koi_score", "koi_pdisposition", "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"]


def is_kepler(df: pd.DataFrame) -> bool:
    return all(c in [str(x).lower() for x in df.columns] for c in K_REQUIRED)


def make_kepler_demo(seed=0) -> bytes:
    """Made-up table with the same columns as the Kepler cumulative.csv. NOT real data."""
    rng = np.random.default_rng(seed)
    n = 9564
    disp = rng.choice(["CONFIRMED", "FALSE POSITIVE", "CANDIDATE"], n, p=[.24, .53, .23])
    stars = rng.integers(1_000_000, 13_000_000, 6800)
    srad = np.exp(rng.normal(0, .3, n))
    slogg = 4.44 - np.log10(srad ** 2) + rng.normal(0, .05, n)
    period = 10 ** rng.uniform(-0.3, 2.6, n)
    pr = np.where(rng.random(n) < .45, 10 ** rng.normal(np.log10(1.35), .1, n), 10 ** rng.normal(np.log10(2.5), .12, n))
    pr = np.where(rng.random(n) < .12, 10 ** rng.uniform(.6, 1.2, n), pr)
    isfp = disp == "FALSE POSITIVE"
    pr = np.where(isfp, 10 ** rng.uniform(-.2, 1.8, n), pr)
    depth = (pr / (srad * 109.1)) ** 2 * 1e6 * np.where(isfp, 10 ** rng.normal(.3, .5, n), 10 ** rng.normal(0, .1, n))
    rho = (10 ** (slogg - 4.438) * srad ** 2) / srad ** 3
    dur = 13 * (period / 365.25) ** (1 / 3) * rho ** (-1 / 3) * np.where(isfp, 10 ** rng.normal(0, .35, n), 10 ** rng.normal(-.1, .1, n))
    steff = 5600 + rng.normal(0, 600, n)
    insol = srad ** 2 * (steff / 5778) ** 4 * (period / 365.25) ** (-4 / 3)
    d = pd.DataFrame(dict(
        kepid=stars[rng.integers(0, len(stars), n)], kepoi_name=[f"K{i:05d}.01" for i in range(n)],
        kepler_name=[f"Demo-{i} b" if x == "CONFIRMED" else None for i, x in enumerate(disp)],
        koi_disposition=disp, koi_score=np.clip(rng.normal(np.where(isfp, .1, .8), .2), 0, 1),
        koi_period=period, koi_impact=rng.uniform(0, 1.2, n), koi_duration=dur, koi_depth=depth, koi_prad=pr,
        koi_teq=278 * insol ** .25, koi_insol=insol,
        koi_model_snr=np.where(isfp, 10 ** rng.normal(1.5, .7, n), 10 ** rng.normal(1.4, .4, n)),
        koi_tce_plnt_num=rng.integers(1, 4, n), koi_steff=steff, koi_slogg=slogg, koi_srad=srad,
        koi_kepmag=rng.normal(14.5, 1.2, n)))
    d.loc[rng.random(n) < .04, "koi_prad"] = np.nan
    return d.to_csv(index=False).encode()


@st.cache_data(show_spinner="Preparing the Kepler table...")
def kepler_prepare(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df["koi_disposition"] = df["koi_disposition"].astype(str).str.strip().str.upper()
    df = df[[c for c in df.columns if not c.endswith(("_err1", "_err2"))]].copy()
    for c in (set(K_FEATURES + K_REQUIRED + ["koi_score"]) & set(df.columns)) - {"kepid", "koi_disposition"}:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["koi_period", "koi_prad", "koi_depth", "koi_duration", "koi_srad", "koi_insol", "koi_teq"]:
        df.loc[df[c] <= 0, c] = np.nan
    df["star_mass"] = 10 ** (df["koi_slogg"] - 4.438) * df["koi_srad"] ** 2      # g = GM/R^2
    df["star_density"] = df["star_mass"] / df["koi_srad"] ** 3
    df["depth_expected"] = (df["koi_prad"] / (df["koi_srad"] * 109.1)) ** 2 * 1e6
    df["depth_ratio"] = np.log10(df["koi_depth"] / df["depth_expected"])
    df["duration_expected"] = 13.0 * (df["koi_period"] / 365.25) ** (1 / 3) * df["star_density"] ** (-1 / 3)
    df["duration_ratio"] = np.log10(df["koi_duration"] / df["duration_expected"])
    for c in ["koi_period", "koi_prad", "koi_depth", "koi_insol"]:
        df[f"log_{c}"] = np.log10(df[c])
    R, S = df["koi_prad"], df["koi_insol"]
    df["esi"] = 1 - np.sqrt(0.5 * (((R - 1) / (R + 1)) ** 2 + ((S - 1) / (S + 1)) ** 2))
    if "kepler_name" not in df.columns:
        df["kepler_name"] = None
    if "kepoi_name" not in df.columns:
        df["kepoi_name"] = df["kepid"].astype(str)
    df["label"] = df["kepler_name"].where(df["kepler_name"].notna(), df["kepoi_name"])
    return df.replace([np.inf, -np.inf], np.nan)


@st.cache_data(show_spinner="Looking for the radius valley...")
def radius_valley(log_r: np.ndarray, bw: float, n_boot: int) -> Any:
    lo, hi = np.log10(0.7), np.log10(6)
    grid = np.linspace(lo, hi, 512)
    step = grid[1] - grid[0]

    def kde(sample):
        counts, _ = np.histogram(sample, bins=len(grid), range=(lo - step / 2, hi + step / 2))
        sigma = bw * sample.std(ddof=1)
        k = np.arange(-int(4 * sigma / step) - 1, int(4 * sigma / step) + 2) * step
        dens = np.convolve(counts, np.exp(-0.5 * (k / sigma) ** 2), mode="same")
        return dens / (dens.sum() * step)

    def valley(sample):
        d = kde(sample)
        idx = [i for i in range(1, len(d) - 1) if d[i] < d[i - 1] and d[i] < d[i + 1] and 1.3 <= 10 ** grid[i] <= 2.6]
        return (10 ** grid[min(idx, key=lambda j: d[j])] if idx else np.nan), d

    v, dens = valley(log_r)
    rng = np.random.default_rng(SEED)
    boot = np.array([valley(rng.choice(log_r, len(log_r)))[0] for _ in range(n_boot)])
    ok = np.isfinite(boot)
    ci = np.nanpercentile(boot, [2.5, 97.5]) if ok.any() else np.array([np.nan, np.nan])
    X = log_r.reshape(-1, 1)
    bic = {k: GaussianMixture(k, random_state=SEED, n_init=5).fit(X).bic(X) for k in (1, 2, 3)}
    peaks = np.sort(10 ** np.asarray(GaussianMixture(2, random_state=SEED, n_init=5).fit(X).means_).ravel())
    return v, ci, ok.mean(), bic, peaks, pd.DataFrame({"radius": 10 ** grid, "density": dens})


def k_model(name, lr, leaves):
    if name == "Gradient boosting":
        return HistGradientBoostingClassifier(learning_rate=lr, max_iter=400, max_leaf_nodes=leaves, l2_regularization=1.0,
                                              early_stopping=True,  # pyright: ignore[reportArgumentType]
                                              validation_fraction=0.15, random_state=SEED)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))


@st.cache_data(show_spinner="Training the planet-vs-false-alarm models...")
def kepler_cv(_df: pd.DataFrame, key: str, feats: tuple, models: tuple, lr: float, leaves: int) -> Any:
    lab = _df[_df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])]
    X, y = lab[list(feats)], (lab["koi_disposition"] == "CONFIRMED").astype(int).to_numpy()
    groups = lab["kepid"].to_numpy()
    oof = {m: np.zeros(len(y)) for m in models}
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups):
        for m in models:
            oof[m][te] = k_model(m, lr, leaves).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    rows, rocs, cals = [], [], []
    for m, p in oof.items():
        rows.append({"Model": m, "ROC AUC": roc_auc_score(y, p), "Average precision": average_precision_score(y, p),
                     "Brier score": brier_score_loss(y, p), "Accuracy": ((p > 0.5) == y).mean()})
        fpr, tpr, _ = roc_curve(y, p)
        rocs.append(pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr, "Model": m}))
        frac, pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        cals.append(pd.DataFrame({"Predicted": pred, "Actually confirmed": frac, "Model": m}))
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(X, y, groups))
    imp = permutation_importance(k_model(models[0], lr, leaves).fit(X.iloc[tr], y[tr]), X.iloc[te], y[te],
                                 scoring="roc_auc", n_repeats=10, random_state=SEED)
    importance = pd.DataFrame({"Feature": feats, "Drop in AUC": np.asarray(imp["importances_mean"])}).sort_values("Drop in AUC", ascending=False)
    proba = k_model(models[0], lr, leaves).fit(X, y).predict_proba(_df[list(feats)])[:, 1]
    return pd.DataFrame(rows), pd.concat(rocs), pd.concat(cals), importance, proba, len(y), y.mean()


def kepler_tabs(df_raw: pd.DataFrame, key: str, tabs):
    df = kepler_prepare(df_raw)
    with st.sidebar.expander("Kepler settings", expanded=False):
        max_period = st.slider("Radius valley: orbits shorter than (days)", 10, 500, 100, step=10)
        bw = st.slider("Smoothing", 0.05, 0.30, 0.12, 0.01)
        n_boot = st.select_slider("Bootstrap resamples", [100, 250, 500, 1000], value=500)
        models = st.multiselect("Models (first one scores candidates)", ["Gradient boosting", "Logistic regression"],
                                default=["Gradient boosting", "Logistic regression"]) or ["Gradient boosting"]
        lr = st.select_slider("Learning rate", [0.02, 0.05, 0.1, 0.2], value=0.05)
        leaves = st.select_slider("Tree size (leaves)", [7, 15, 31, 63], value=31)
        all_feats = [f for f in K_FEATURES if f in df.columns]
        feats = st.multiselect("Features", all_feats, default=all_feats) or all_feats

    t_v, t_m, t_c, t_h = tabs
    sample = df[df["koi_disposition"].eq("CONFIRMED") & df["koi_period"].lt(max_period)
                & df["koi_prad"].between(0.7, 6)]["log_koi_prad"].dropna().to_numpy()
    metrics, roc, cal, importance, proba, n_lab, pos_rate = kepler_cv(df, key, tuple(feats), tuple(models), lr, leaves)
    df = df.assign(planet_probability=proba)
    top = metrics.iloc[0]
    cands_all = df[df["koi_disposition"] == "CANDIDATE"]

    with t_v:
        explain("k_valley")
        if len(sample) < 30:
            st.error("Too few confirmed planets for the radius-valley analysis with these settings.")
        else:
            v_r, ci, found, bic, peaks, curve = radius_valley(sample, bw, n_boot)
            best_k = min(bic, key=lambda k: bic[k])
            st.subheader(f"Small planets come in two sizes, with a gap near {v_r:.2f} Earth radii"
                         if np.isfinite(v_r) and best_k >= 2 else "No clear radius valley with these settings")
            st.write(f"{len(sample):,} confirmed planets of 0.7 to 6 Earth radii on orbits under {max_period} days. "
                     + (f"Deepest dip: **{v_r:.2f} Earth radii** (95% bootstrap range {ci[0]:.2f} to {ci[1]:.2f}; found in {found:.0%} "
                        f"of {n_boot} resamples). " if np.isfinite(v_r) else "No dip between 1.3 and 2.6 Earth radii. ")
                     + f"Gaussian mixture BIC: 1 group = {bic[1]:.0f}, 2 = {bic[2]:.0f}, 3 = {bic[3]:.0f}, so **{best_k}** "
                     f"group{'s' if best_k > 1 else ''} fit best. Two-group peaks: {peaks[0]:.2f} and {peaks[1]:.2f} Earth radii.")
            st.caption("A gap near 1.5 to 2 Earth radii is the signature of small planets losing their gas atmospheres: bare rocky "
                       "cores below it, gas-wrapped sub-Neptunes above it. Settings are under Kepler settings in the sidebar.")
            xr = alt.Scale(type="log", domain=[0.7, 6])
            counts_, edges = np.histogram(sample, bins=45, range=(np.log10(0.7), np.log10(6)))
            bins = pd.DataFrame({"a": 10 ** edges[:-1], "b": 10 ** edges[1:], "planets": counts_})
            hist = alt.Chart(bins).mark_rect(color=BLUE, opacity=0.25, stroke="white", strokeWidth=1).encode(
                x=alt.X("a:Q", scale=xr, title="Planet radius (Earth radii)", axis=alt.Axis(values=[0.7, 1, 1.5, 2, 3, 4, 6])),
                x2="b:Q", y=alt.Y("planets:Q", title="Planets"), y2=alt.datum(0),
                tooltip=[alt.Tooltip("a:Q", format=".2f", title="From"), alt.Tooltip("b:Q", format=".2f", title="To"), "planets:Q"])
            scale_factor = len(sample) * (np.log10(6) - np.log10(0.7)) / 45
            line = alt.Chart(curve.assign(planets=curve["density"] * scale_factor)).mark_line(color=BLUE, strokeWidth=2.5).encode(
                x=alt.X("radius:Q", scale=xr), y="planets:Q")
            layers = [hist, line]
            if np.isfinite(v_r):
                layers = [alt.Chart(pd.DataFrame({"a": [ci[0]], "b": [ci[1]]})).mark_rect(color=GRAY, opacity=0.18).encode(
                    x=alt.X("a:Q", scale=xr), x2="b:Q")] + layers + [
                    alt.Chart(pd.DataFrame({"r": [v_r]})).mark_rule(strokeDash=[5, 4], color="#444").encode(
                        x=alt.X("r:Q", scale=xr), tooltip=[alt.Tooltip("r:Q", format=".2f", title="Valley")])]
            st.altair_chart(alt.layer(*layers).properties(height=360), width="stretch")
            st.markdown("**Every confirmed planet by orbit and size** (scroll to zoom, drag to pan)")
            conf = df[df["koi_disposition"].eq("CONFIRMED") & df["koi_prad"].between(0.3, 30) & df["koi_period"].notna()]
            chart = alt.Chart(conf).mark_circle(size=18, color=BLUE, opacity=0.5).encode(
                x=alt.X("koi_period:Q", scale=alt.Scale(type="log"), title="Orbital period (days)"),
                y=alt.Y("koi_prad:Q", scale=alt.Scale(type="log"), title="Planet radius (Earth radii)"),
                tooltip=[alt.Tooltip("label:N", title="Planet"), alt.Tooltip("koi_period:Q", format=".2f", title="Period (days)"),
                         alt.Tooltip("koi_prad:Q", format=".2f", title="Radius (Earth radii)")]).interactive()
            chart += alt.Chart(pd.DataFrame({"r": [1, 3.9, 11.2], "name": ["Earth", "Neptune", "Jupiter"]})).mark_rule(color="#bbb").encode(
                y="r:Q", tooltip="name:N")
            if np.isfinite(v_r):
                chart += alt.Chart(pd.DataFrame({"r": [v_r]})).mark_rule(strokeDash=[5, 4], color="#444").encode(y="r:Q")
            st.altair_chart(chart.properties(height=420), width="stretch")

    with t_m:
        explain("k_model")
        st.subheader(f"{top['Model']} separates real planets from false alarms with an ROC AUC of {top['ROC AUC']:.3f}")
        st.write(f"{n_lab:,} objects with a known answer ({pos_rate:.0%} confirmed), 5-fold cross-validation grouped by star, so "
                 f"planets of one system never sit in both training and test data. NASA's own vetting outputs "
                 f"({', '.join(K_LEAKY)}) are left out because they would give away the answer. Physics features compare "
                 "the measured transit depth and duration with what the star's size and density predict.")
        st.dataframe(metrics.style.format({"ROC AUC": "{:.3f}", "Average precision": "{:.3f}", "Brier score": "{:.3f}", "Accuracy": "{:.1%}"}),
                     hide_index=True, width="stretch")
        colors = alt.Scale(domain=["Gradient boosting", "Logistic regression"], range=[BLUE, ORANGE])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[3, 4], color="#bbb").encode(x="x:Q", y="y:Q")
        a, b = st.columns(2)
        with a:
            st.markdown("**ROC curves**")
            st.altair_chart((diag + alt.Chart(roc).mark_line(strokeWidth=2.5).encode(
                x=alt.X("False positive rate:Q", title="False positive rate"), y=alt.Y("True positive rate:Q", title="True positive rate"),
                color=alt.Color("Model:N", scale=colors, legend=alt.Legend(orient="bottom")),
                tooltip=["Model", alt.Tooltip("False positive rate:Q", format=".2f"), alt.Tooltip("True positive rate:Q", format=".2f")]
            )).properties(height=340), width="stretch")
        with b:
            st.markdown("**Are the probabilities honest?**")
            enc: dict[str, Any] = dict(x=alt.X("Predicted:Q", title="Predicted probability of being a planet"),
                                       y=alt.Y("Actually confirmed:Q", title="Fraction actually confirmed"),
                                       color=alt.Color("Model:N", scale=colors, legend=alt.Legend(orient="bottom")))
            st.altair_chart((diag + alt.Chart(cal).mark_line(strokeWidth=2.5).encode(**enc)
                             + alt.Chart(cal).mark_circle(size=70, opacity=1).encode(**enc, tooltip=["Model"])).properties(height=340),
                            width="stretch")
        st.markdown(f"**What gives a false alarm away** ({models[0]})")
        st.altair_chart(alt.Chart(importance).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
            x="Drop in AUC:Q", y=alt.Y("Feature:N", sort="-x", title=None), tooltip=["Feature", alt.Tooltip("Drop in AUC:Q", format=".3f")]
        ).properties(height=28 * len(importance) + 20), width="stretch")

    with t_c:
        explain("k_cands")
        cands = cands_all.sort_values("planet_probability", ascending=False)
        st.subheader(f"{(cands['planet_probability'] > 0.9).sum():,} of {len(cands):,} unconfirmed candidates look like real planets")
        msg = f"Scored by the {models[0].lower()} model. {(cands['planet_probability'] < 0.1).sum():,} score below 10%."
        if "koi_score" in cands.columns and cands["koi_score"].notna().sum() > 10:
            rho = cands[["planet_probability", "koi_score"]].corr(method="spearman").iloc[0, 1]
            msg += f" Rank agreement with NASA's own disposition score, which the model never saw: {rho:.2f}."
        st.write(msg)
        f1, f2 = st.columns([2, 1])
        q = f1.text_input("Search by KOI name", placeholder="e.g. K00752")
        pmin = f2.slider("Minimum model score", 0.0, 1.0, 0.0, 0.05)
        show = cands[cands["planet_probability"] >= pmin]
        if q:
            show = show[show["kepoi_name"].astype(str).str.contains(q, case=False, regex=False)]
        cols = [c for c in ["kepoi_name", "planet_probability", "koi_score", "koi_period", "koi_prad", "koi_insol", "koi_teq"] if c in show.columns]
        st.dataframe(show[cols], hide_index=True, width="stretch", column_config={
            "kepoi_name": "KOI", "planet_probability": st.column_config.ProgressColumn("Model score", min_value=0, max_value=1, format="%.2f"),
            "koi_score": st.column_config.NumberColumn("NASA score", format="%.2f"),
            "koi_period": st.column_config.NumberColumn("Period (days)", format="%.2f"),
            "koi_prad": st.column_config.NumberColumn("Radius (Earth radii)", format="%.2f"),
            "koi_insol": st.column_config.NumberColumn("Sunlight (× Earth)", format="%.2f"),
            "koi_teq": st.column_config.NumberColumn("Temp (K)", format="%.0f")})
        st.download_button("Download this table as CSV", show[cols].to_csv(index=False), "candidates_ranked.csv", "text/csv")

    with t_h:
        explain("k_hz")
        a, b, c3 = st.columns(3)
        r_lo, r_hi = a.slider("Planet radius (Earth radii)", 0.3, 4.0, (0.5, 2.0), 0.1)
        s_lo, s_hi = b.slider("Starlight (× Earth's)", 0.05, 5.0, (0.25, 1.5), 0.05)
        p_cut = c3.slider("Include candidates scored above", 0.0, 1.0, 0.5, 0.05)
        m = (df["koi_prad"].between(r_lo, r_hi) & df["koi_insol"].between(s_lo, s_hi)
             & (df["koi_disposition"].eq("CONFIRMED") | (df["koi_disposition"].eq("CANDIDATE") & (df["planet_probability"] > p_cut))))
        hz = df[m].sort_values("esi", ascending=False)
        st.subheader(f"{len(hz):,} small planets get Earth-like starlight")
        st.write(f"{hz['koi_disposition'].eq('CONFIRMED').sum():,} confirmed, the rest are candidates the model scores above {p_cut:.0%}. "
                 "Star size and temperature estimates carry 10 to 30% uncertainty, so planets near the edges can move in or out.")
        bg = df[df["koi_disposition"].isin(["CONFIRMED", "CANDIDATE"]) & df["koi_insol"].between(0.05, 1e4) & df["koi_prad"].between(0.3, 20)]
        xs = alt.Scale(type="log", reverse=True, domain=[0.05, 1e4])
        ys = alt.Scale(type="log", domain=[0.3, 20])
        tip = [alt.Tooltip("label:N", title="Planet"), alt.Tooltip("koi_disposition:N", title="Status"),
               alt.Tooltip("koi_prad:Q", format=".2f", title="Radius (Earth radii)"),
               alt.Tooltip("koi_insol:Q", format=".2f", title="Sunlight (× Earth)"), alt.Tooltip("esi:Q", format=".2f", title="ESI")]
        box = alt.Chart(pd.DataFrame({"x": [s_lo], "x2": [s_hi], "y": [r_lo], "y2": [r_hi]})).mark_rect(
            color=AQUA, opacity=0.15, stroke=AQUA, strokeWidth=1.5).encode(x=alt.X("x:Q", scale=xs), x2="x2:Q", y=alt.Y("y:Q", scale=ys), y2="y2:Q")
        back = alt.Chart(bg).mark_circle(size=10, color=GRAY, opacity=0.3).encode(
            x=alt.X("koi_insol:Q", scale=xs, title="Starlight received (Earth = 1), hotter on the left",
                    axis=alt.Axis(values=[0.1, 1, 10, 100, 1000, 10000], format="~g")),
            y=alt.Y("koi_prad:Q", scale=ys, title="Planet radius (Earth radii)", axis=alt.Axis(values=[0.5, 1, 2, 5, 10, 20])), tooltip=tip)
        sel = alt.Chart(hz).mark_circle(size=60, color=BLUE, opacity=1, stroke="white", strokeWidth=1).encode(
            x=alt.X("koi_insol:Q", scale=xs), y=alt.Y("koi_prad:Q", scale=ys), tooltip=tip)
        earth = alt.Chart(pd.DataFrame({"x": [1], "y": [1], "name": ["Earth"]})).mark_point(
            shape="diamond", size=140, filled=True, color=ORANGE, stroke="white").encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys), tooltip="name:N")
        st.altair_chart((box + back + sel + earth).properties(height=460).interactive(), width="stretch")
        st.caption("Grey: all confirmed and candidate planets. Blue: your selection. Orange diamond: Earth.")
        hcols = [c for c in ["kepoi_name", "kepler_name", "koi_disposition", "esi", "koi_prad", "koi_insol", "koi_teq", "koi_period", "planet_probability"] if c in hz.columns]
        st.dataframe(hz[hcols], hide_index=True, width="stretch")
        st.download_button("Download this table as CSV", hz[hcols].to_csv(index=False), "habitable_zone.csv", "text/csv")


# ===========================================================================
# Page
# ===========================================================================
st.sidebar.title("🔭 Data Explorer")
source = st.sidebar.radio("Data", ["Upload a file", "Try a sample dataset"], label_visibility="collapsed")
df_raw, name = None, ""
if source == "Upload a file":
    up = st.sidebar.file_uploader("Upload a table", type=["csv", "tsv", "txt", "xlsx", "xls"],
                                  help="Any table with a header row: comma, semicolon or tab separated, or Excel.")
    if up is not None:
        try:
            df_raw, name = read_table(up.getvalue(), up.name), up.name
        except Exception as e:  # show any reading problem on the page instead of crashing
            st.error(f"Couldn't read that file: {e}")
            st.stop()
else:
    samples = sample_datasets()
    pick = st.sidebar.selectbox("Sample dataset", list(samples))
    df_raw, name = samples[pick](), str(pick)

if df_raw is None:
    st.title("Data Explorer")
    st.write("Upload any table (CSV, TSV or Excel) in the sidebar to analyze it: overview, distributions, correlations, "
             "group comparisons with statistical tests, a prediction model and clustering. Every tab starts with a short "
             "explanation of what the analysis does and how to read it.")
    st.write("Or choose **Try a sample dataset** to explore real science data that comes with scikit-learn. "
             "NASA's Kepler exoplanet table "
             "([Kaggle](https://www.kaggle.com/datasets/nasa/kepler-exoplanet-search-results)) unlocks extra exoplanet tabs.")
    st.stop()

df = clean_columns(df_raw)
if df.empty or df.shape[1] < 1:
    st.error("That file has no usable data.")
    st.stop()
key = hashlib.md5(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()
kepler = is_kepler(df)

st.title(name)
st.caption(f"{len(df):,} rows × {df.shape[1]:,} columns" + (" · Kepler exoplanet table recognized: exoplanet tabs added" if kepler else ""))
if "made-up" in name:
    st.warning("**Made-up demo data.** These numbers are not real Kepler results.")

names = ["Overview", "Distributions", "Relationships", "Compare groups", "Predict", "Clusters"]
if kepler:
    names = ["🪐 Radius valley", "🪐 Planet or false alarm", "🪐 Candidates", "🪐 Habitable zone"] + names
tabs = st.tabs(names)
if kepler:
    kepler_tabs(df, key, tabs[:4])
    generic_tabs(df, key, tabs[4:])
else:
    generic_tabs(df, key, tabs)