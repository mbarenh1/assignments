"""
Kepler Exoplanet Analysis
=========================

Dataset: "Kepler Exoplanet Search Results" (NASA) on Kaggle
    kaggle datasets download -d nasa/kepler-exoplanet-search-results -p data --unzip
    -> data/cumulative.csv  (~9,500 Kepler Objects of Interest, "KOIs")

What this script does
---------------------
1. Cleans the KOI table and derives physics-based features from the star and
   transit measurements (stellar density, expected transit depth and duration).
2. RADIUS VALLEY: tests whether small planets split into two populations
   (rocky "super-Earths" vs gassy "sub-Neptunes") with a gap near 1.5-2 Earth
   radii. Uses a kernel density estimate, a 1- vs 2-component Gaussian mixture
   compared by BIC, and a bootstrap confidence interval for where the gap sits.
3. PLANET VS FALSE POSITIVE CLASSIFIER: gradient-boosted trees, compared with a
   logistic-regression baseline. Cross-validation is grouped by star so that
   planets in the same system never sit in both train and test folds.
   The pipeline's own vetting outputs (koi_score, fp flags, pdisposition) are
   excluded on purpose, since they would leak the answer.
4. CANDIDATE RANKING: the trained model scores every unconfirmed CANDIDATE.
5. HABITABLE ZONE: picks out small planets that receive Earth-like starlight
   and ranks them by an Earth Similarity Index.

Outputs go to ./outputs: figures (PNG), ranked candidate CSVs, and report.md.

Run it
------
    pip install pandas numpy scipy scikit-learn matplotlib
    python kepler_analysis.py --data data/cumulative.csv

Or open in VS Code and run cell by cell: each "# %%" line starts a cell
(VS Code shows "Run Cell" above it when the Jupyter extension is installed).
"""

# %% Imports and settings
import argparse
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")  # save figures without a display when run as a script

import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
from scipy.stats import gaussian_kde
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

parser = argparse.ArgumentParser(description="Kepler KOI analysis")
parser.add_argument("--data", default="data/cumulative.csv", help="path to cumulative.csv")
parser.add_argument("--out", default="outputs", help="output folder")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for the radius valley")
args, _ = parser.parse_known_args()  # parse_known_args so it also runs inside Jupyter

DATA_PATH = Path(args.data)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(args.seed)

# Chart styling: one consistent, quiet look across every figure
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_2, "ytick.color": INK_2, "font.size": 10,
    "legend.frameon": False, "legend.labelcolor": INK_2, "lines.linewidth": 2,
})

report = []  # lines for report.md


def log(line=""):
    print(line)
    report.append(line)


def save(fig, name):
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path}")


# %% 1. Load and clean
if not DATA_PATH.exists():
    sys.exit(
        f"Can't find {DATA_PATH}. Download it with:\n"
        "  kaggle datasets download -d nasa/kepler-exoplanet-search-results -p data --unzip"
    )

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip().str.lower()

REQUIRED = ["kepid", "koi_disposition", "koi_period", "koi_prad", "koi_depth",
            "koi_duration", "koi_srad", "koi_slogg", "koi_insol", "koi_teq"]
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    sys.exit(f"Missing expected columns: {missing}. Is this the Kepler cumulative.csv file?")

df["koi_disposition"] = df["koi_disposition"].str.strip().str.upper()

log("# Kepler Exoplanet Analysis\n")
log(f"Rows loaded: {len(df):,} KOIs around {df['kepid'].nunique():,} stars\n")
log("| Disposition | Count |\n|---|---|")
for k, v in df["koi_disposition"].value_counts().items():
    log(f"| {k} | {v:,} |")
log()

# Drop the uncertainty columns (*_err1 / *_err2); keep the measurements themselves
df = df[[c for c in df.columns if not c.endswith(("_err1", "_err2"))]]

# Values that are physically impossible get treated as missing
for c in ["koi_period", "koi_prad", "koi_depth", "koi_duration", "koi_srad", "koi_insol", "koi_teq"]:
    df.loc[df[c] <= 0, c] = np.nan


# %% 2. Physics-based features
# Stellar mass from surface gravity and radius:  g = G M / R^2
# In solar units: M/Msun = 10^(logg - logg_sun) * (R/Rsun)^2, with logg_sun = 4.438
R_EARTH_PER_R_SUN = 109.1
df["star_mass"] = 10 ** (df["koi_slogg"] - 4.438) * df["koi_srad"] ** 2
df["star_density"] = df["star_mass"] / df["koi_srad"] ** 3          # in solar densities

# Expected transit depth if the object really is a planet of the reported size:
#   depth ~ (Rp / R*)^2, in parts per million
df["depth_expected"] = (df["koi_prad"] / (df["koi_srad"] * R_EARTH_PER_R_SUN)) ** 2 * 1e6
df["depth_ratio"] = np.log10(df["koi_depth"] / df["depth_expected"])

# Expected maximum transit duration for a central transit on a circular orbit:
#   T ~ 13 h * (P / 365 d)^(1/3) * (rho* / rho_sun)^(-1/3)
df["duration_expected"] = 13.0 * (df["koi_period"] / 365.25) ** (1 / 3) * df["star_density"] ** (-1 / 3)
df["duration_ratio"] = np.log10(df["koi_duration"] / df["duration_expected"])

for c in ["koi_period", "koi_prad", "koi_depth", "koi_insol"]:
    df[f"log_{c}"] = np.log10(df[c])

confirmed = df[df["koi_disposition"] == "CONFIRMED"]
log("## Physics consistency check\n")
log(
    "For confirmed planets the observed transit duration should roughly match the duration "
    "predicted from the star's density and the orbital period. Median log10(observed/expected) = "
    f"{confirmed['duration_ratio'].median():+.2f} for confirmed planets vs "
    f"{df.loc[df['koi_disposition'] == 'FALSE POSITIVE', 'duration_ratio'].median():+.2f} "
    "for false positives (0 = perfect agreement; negative values are expected for "
    "off-centre transits).\n"
)


# %% 3. Radius valley
log("## 1. The radius valley\n")
valley_sample = confirmed[
    confirmed["koi_period"].lt(100) & confirmed["koi_prad"].between(0.7, 6)
]["log_koi_prad"].dropna().to_numpy()
log(f"Sample: {len(valley_sample):,} confirmed planets, 0.7-6 Earth radii, periods under 100 days.\n")

grid = np.linspace(np.log10(0.7), np.log10(6), 600)


def find_valley(sample, bw=0.12):
    """Location (Earth radii) of the deepest KDE minimum between 1.3 and 2.6 R_earth."""
    kde = gaussian_kde(sample, bw_method=bw)
    dens = kde(grid)
    mins = argrelextrema(dens, np.less)[0]
    mins = [i for i in mins if 1.3 <= 10 ** grid[i] <= 2.6]
    if not mins:
        return np.nan, dens
    i = min(mins, key=lambda j: dens[j])
    return 10 ** grid[i], dens


valley_r, density = find_valley(valley_sample)

boot = []
for _ in range(args.bootstrap):
    r, _ = find_valley(RNG.choice(valley_sample, size=len(valley_sample), replace=True))
    boot.append(r)
boot = np.array(boot)
found = np.isfinite(boot)
lo, hi = np.nanpercentile(boot, [2.5, 97.5]) if found.any() else (np.nan, np.nan)

# One population or two? Compare Gaussian mixtures on log radius by BIC
X_mix = valley_sample.reshape(-1, 1)
bics = {k: GaussianMixture(k, random_state=args.seed, n_init=5).fit(X_mix).bic(X_mix) for k in (1, 2, 3)}
best_k = min(bics, key=lambda k: bics[k])
gm2 = GaussianMixture(2, random_state=args.seed, n_init=5).fit(X_mix)
peaks = np.sort(10 ** np.asarray(gm2.means_).ravel())

log(f"- KDE valley location: **{valley_r:.2f} Earth radii** "
    f"(95% bootstrap CI {lo:.2f}-{hi:.2f}; a valley was found in {found.mean():.0%} of {args.bootstrap} resamples)")
log(f"- Gaussian mixture BIC: 1 component = {bics[1]:.0f}, 2 = {bics[2]:.0f}, 3 = {bics[3]:.0f} "
    f"-> best fit has **{best_k}** components (lower BIC is better)")
log(f"- Two-population peaks: {peaks[0]:.2f} and {peaks[1]:.2f} Earth radii")
log("- How to read this: if the valley sits near 1.5-2 Earth radii and 2 components beat 1, "
    "that matches the known 'radius valley'. A valley there is the signature of small planets "
    "losing their gas atmospheres (photoevaporation or core-powered mass loss), leaving bare "
    "rocky cores below the gap and gas-wrapped sub-Neptunes above it. Kepler's radius errors "
    "blur the gap, so it appears shallower here than in studies with refined stellar radii.\n")

# Figure: radius distribution with valley
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.hist(valley_sample, bins=45, density=True, color=BLUE, alpha=0.25, edgecolor="white", linewidth=1)
ax.plot(grid, density, color=BLUE)
if np.isfinite(lo):
    ax.axvspan(np.log10(lo), np.log10(hi), color=INK_2, alpha=0.10, linewidth=0)
if np.isfinite(valley_r):
    ax.axvline(np.log10(valley_r), color=INK_2, linestyle="--", linewidth=1.2)
    ax.annotate(f"valley ≈ {valley_r:.2f} Earth radii", (np.log10(valley_r), ax.get_ylim()[1] * 0.92),
                xytext=(8, 0), textcoords="offset points", color=INK, fontsize=10)
ticks = [0.7, 1, 1.5, 2, 3, 4, 6]
ax.set_xticks(np.log10(ticks), [str(t) for t in ticks])
ax.set_xlabel("Planet radius (Earth radii, log scale)")
ax.set_ylabel("Density")
ax.set_title("Size distribution of small confirmed planets")
save(fig, "01_radius_valley.png")

# Figure: period-radius diagram
pr = confirmed.dropna(subset=["koi_period", "koi_prad"])
pr = pr[pr["koi_prad"].between(0.3, 30)]
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(pr["koi_period"], pr["koi_prad"], s=10, color=BLUE, alpha=0.45, linewidths=0)
ax.set_xscale("log")
ax.set_yscale("log")
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
if np.isfinite(valley_r):
    ax.axhline(valley_r, color=INK_2, linestyle="--", linewidth=1.2)
    ax.text(pr["koi_period"].max(), valley_r * 1.05, "radius valley", ha="right", color=INK_2,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
for r, name in [(1, "Earth"), (3.9, "Neptune"), (11.2, "Jupiter")]:
    ax.axhline(r, color=GRID, linewidth=1, zorder=0)
    ax.text(pr["koi_period"].min(), r * 1.04, name, color=INK_2, fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
ax.set_xlabel("Orbital period (days)")
ax.set_ylabel("Planet radius (Earth radii)")
ax.set_title(f"Confirmed Kepler planets by orbit and size (n = {len(pr):,})")
save(fig, "02_period_radius.png")


# %% 4. Classifier: real planet vs false positive
log("## 2. Telling real planets from false positives\n")

FEATURES = [
    "log_koi_period", "log_koi_prad", "log_koi_depth", "koi_duration", "koi_impact",
    "koi_model_snr", "koi_teq", "log_koi_insol", "koi_steff", "koi_slogg", "koi_srad",
    "koi_kepmag", "koi_tce_plnt_num", "star_density", "depth_ratio", "duration_ratio",
]
FEATURES = [f for f in FEATURES if f in df.columns]
LEAKY = ["koi_score", "koi_pdisposition", "koi_fpflag_nt", "koi_fpflag_ss",
         "koi_fpflag_co", "koi_fpflag_ec"]
log(f"Features ({len(FEATURES)}): {', '.join(FEATURES)}")
log(f"Deliberately excluded (vetting outputs that would leak the label): {', '.join(LEAKY)}\n")

labelled = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
X = labelled[FEATURES].replace([np.inf, -np.inf], np.nan)
y = (labelled["koi_disposition"] == "CONFIRMED").astype(int).to_numpy()
groups = labelled["kepid"].to_numpy()


def gbm():
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=31, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.15, random_state=args.seed,  # pyright: ignore[reportArgumentType]
    )


def logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000))


cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
oof = {"Gradient boosting": np.zeros(len(y)), "Logistic regression": np.zeros(len(y))}
for train, test in cv.split(X, y, groups):
    for name, make in [("Gradient boosting", gbm), ("Logistic regression", logreg)]:
        model = make().fit(X.iloc[train], y[train])
        oof[name][test] = model.predict_proba(X.iloc[test])[:, 1]

log(f"5-fold cross-validation grouped by star, {len(y):,} labelled KOIs "
    f"({y.mean():.0%} confirmed):\n")
log("| Model | ROC AUC | Average precision | Brier score | Accuracy @ 0.5 |\n|---|---|---|---|---|")
for name, p in oof.items():
    log(f"| {name} | {roc_auc_score(y, p):.3f} | {average_precision_score(y, p):.3f} | "
        f"{brier_score_loss(y, p):.3f} | {((p > 0.5) == y).mean():.3f} |")
log("\nROC AUC: 0.5 is guessing and 1.0 is perfect. Brier score: lower is better.\n")

# Figure: ROC curves
fig, ax = plt.subplots(figsize=(5.5, 5))
for (name, p), color in zip(oof.items(), [BLUE, ORANGE]):
    fpr, tpr, _ = roc_curve(y, p)
    ax.plot(fpr, tpr, color=color, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle=":")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Cross-validated ROC curves")
ax.legend(loc="lower right")
save(fig, "03_roc.png")

# Figure: calibration (do predicted probabilities mean what they say?)
fig, ax = plt.subplots(figsize=(5.5, 5))
for (name, p), color in zip(oof.items(), [BLUE, ORANGE]):
    frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac, color=color, marker="o", markersize=5, label=name)
ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle=":")
ax.set_xlabel("Predicted probability of being a planet")
ax.set_ylabel("Fraction actually confirmed")
ax.set_title("Calibration")
ax.legend(loc="upper left")
save(fig, "04_calibration.png")

# Permutation importance on a held-out set of stars
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=args.seed)
tr, te = next(gss.split(X, y, groups))
holdout_model = gbm().fit(X.iloc[tr], y[tr])
imp: Any = permutation_importance(holdout_model, X.iloc[te], y[te], scoring="roc_auc",
                                  n_repeats=15, random_state=args.seed)
imp_df = (pd.DataFrame({"feature": FEATURES, "drop_in_auc": imp.importances_mean,
                        "sd": imp.importances_std})
          .sort_values("drop_in_auc", ascending=True))

log("Most informative features (drop in held-out ROC AUC when the feature is shuffled):\n")
for _, r in imp_df.sort_values("drop_in_auc", ascending=False).head(6).iterrows():
    log(f"- `{r.feature}`: {r.drop_in_auc:.3f} ± {r.sd:.3f}")
log()

fig, ax = plt.subplots(figsize=(7, 5.5))
ax.barh(imp_df["feature"], imp_df["drop_in_auc"], xerr=imp_df["sd"], color=BLUE, height=0.6,
        error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 0})
ax.grid(axis="y", visible=False)
ax.set_xlabel("Drop in ROC AUC when shuffled")
ax.set_title("Which measurements give false positives away")
save(fig, "05_feature_importance.png")


# %% 5. Score the unconfirmed candidates
log("## 3. Ranking unconfirmed candidates\n")
final_model = gbm().fit(X, y)
df["planet_probability"] = final_model.predict_proba(
    df[FEATURES].replace([np.inf, -np.inf], np.nan))[:, 1]

cands = df[df["koi_disposition"] == "CANDIDATE"].sort_values("planet_probability", ascending=False)
cols = [c for c in ["kepoi_name", "kepid", "planet_probability", "koi_period", "koi_prad",
                    "koi_insol", "koi_teq", "koi_model_snr", "koi_score"] if c in cands.columns]
cands[cols].to_csv(OUT / "candidates_ranked.csv", index=False)

n_c = len(cands)
log(f"{n_c:,} CANDIDATE KOIs scored. {(cands['planet_probability'] > 0.9).sum():,} have a "
    f"predicted probability above 0.9 and {(cands['planet_probability'] < 0.1).sum():,} below 0.1.")
if "koi_score" in cands.columns and cands["koi_score"].notna().sum() > 10:
    rho = cands[["planet_probability", "koi_score"]].corr(method="spearman").iloc[0, 1]
    log(f"Agreement with NASA's own disposition score (never shown to the model): "
        f"Spearman rho = {rho:.2f}.")
log("Full ranking: `candidates_ranked.csv`.\n")

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(cands["planet_probability"], bins=40, range=(0, 1), color=BLUE, edgecolor="white", linewidth=1)
ax.set_xlabel("Predicted probability of being a real planet")
ax.set_ylabel("Candidates")
ax.set_title(f"Model scores for {n_c:,} unconfirmed candidates")
save(fig, "06_candidate_scores.png")


# %% 6. Habitable-zone planets
log("## 4. Potentially habitable planets\n")
# Earth Similarity Index from radius and stellar flux (both relative to Earth):
#   ESI = 1 - sqrt( 0.5 * [((R-1)/(R+1))^2 + ((S-1)/(S+1))^2] )
R, S = df["koi_prad"], df["koi_insol"]
df["esi"] = 1 - np.sqrt(0.5 * (((R - 1) / (R + 1)) ** 2 + ((S - 1) / (S + 1)) ** 2))

hz_mask = (
    df["koi_prad"].between(0.5, 2.0)        # likely rocky (below the radius valley)
    & df["koi_insol"].between(0.25, 1.5)    # optimistic habitable-zone flux range
    & (
        (df["koi_disposition"] == "CONFIRMED")
        | ((df["koi_disposition"] == "CANDIDATE") & (df["planet_probability"] > 0.5))
    )
)
hz = df[hz_mask].sort_values("esi", ascending=False)
hz_cols = [c for c in ["kepoi_name", "kepler_name", "koi_disposition", "planet_probability", "esi",
                       "koi_prad", "koi_insol", "koi_teq", "koi_period", "koi_steff"] if c in hz.columns]
hz[hz_cols].to_csv(OUT / "habitable_zone.csv", index=False)

log("Criteria: 0.5-2.0 Earth radii (rocky side of the valley), 0.25-1.5x Earth's sunlight, "
    "and either confirmed or a candidate the model rates above 50%.\n")
log(f"{len(hz)} objects qualify ({(hz['koi_disposition'] == 'CONFIRMED').sum()} confirmed). "
    "Top 10 by Earth Similarity Index:\n")
show = hz.head(10)
log("| KOI | Name | Status | ESI | Radius (R⊕) | Flux (S⊕) | Teq (K) |\n|---|---|---|---|---|---|---|")
for _, r in show.iterrows():
    name = r.get("kepler_name") if isinstance(r.get("kepler_name"), str) else "-"
    log(f"| {r.get('kepoi_name', '-')} | {name} | {r['koi_disposition'].title()} | {r['esi']:.2f} | "
        f"{r['koi_prad']:.2f} | {r['koi_insol']:.2f} | {r['koi_teq']:.0f} |")
log("\nCaveat: radius and flux depend on the host star's estimated size and temperature, "
    "which carry 10-30% uncertainty in this catalog, so planets near the edges of the box "
    "can move in or out of it.\n")

plot_df = df[df["koi_disposition"].isin(["CONFIRMED", "CANDIDATE"])].dropna(subset=["koi_insol", "koi_prad"])
plot_df = plot_df[plot_df["koi_insol"].between(0.05, 1e4) & plot_df["koi_prad"].between(0.3, 20)]
fig, ax = plt.subplots(figsize=(8, 5))
ax.add_patch(Rectangle((0.25, 0.5), 1.25, 1.5, facecolor=AQUA, alpha=0.12, edgecolor=AQUA, linewidth=1.2))
ax.scatter(plot_df["koi_insol"], plot_df["koi_prad"], s=7, color=INK_2, alpha=0.18, linewidths=0,
           label="All confirmed and candidate KOIs")
ax.scatter(hz["koi_insol"], hz["koi_prad"], s=26, color=BLUE, edgecolors="white", linewidths=1,
           label="Habitable-zone selection", zorder=3)
ax.scatter([1], [1], marker="*", s=180, color=ORANGE, edgecolors="white", linewidths=1, zorder=4, label="Earth")
ax.set_xscale("log")
ax.set_yscale("log")
ax.invert_xaxis()  # hotter (more flux) on the left, cooler on the right
ax.set_xlabel("Starlight received (Earth = 1, log scale; hotter ←  → cooler)")
ax.set_ylabel("Planet radius (Earth radii)")
ax.set_title("Small planets that get Earth-like starlight")
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
leg = ax.legend(loc="lower left", markerscale=1.5)
for h in leg.legend_handles:
    if h is not None:
        h.set_alpha(1)
save(fig, "07_habitable_zone.png")


# %% 7. Write the report
(OUT / "report.md").write_text("\n".join(report) + "\n\n## Figures\n\n" + "\n".join(
    f"![{p.stem}]({p.name})" for p in sorted(OUT.glob("*.png"))) + "\n", encoding="utf-8")
print(f"\nDone. Report written to {OUT / 'report.md'}")