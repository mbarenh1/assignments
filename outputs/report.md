# Kepler Exoplanet Analysis

Rows loaded: 9,564 KOIs around 8,214 stars

| Disposition | Count |
|---|---|
| FALSE POSITIVE | 5,023 |
| CONFIRMED | 2,293 |
| CANDIDATE | 2,248 |

## Physics consistency check

For confirmed planets the observed transit duration should roughly match the duration predicted from the star's density and the orbital period. Median log10(observed/expected) = -0.04 for confirmed planets vs +0.03 for false positives (0 = perfect agreement; negative values are expected for off-centre transits).

## 1. The radius valley

Sample: 2,021 confirmed planets, 0.7-6 Earth radii, periods under 100 days.

- KDE valley location: **1.86 Earth radii** (95% bootstrap CI 1.38-2.00; a valley was found in 100% of 1000 resamples)
- Gaussian mixture BIC: 1 component = -1069, 2 = -1053, 3 = -1032 -> best fit has **1** components (lower BIC is better)
- Two-population peaks: 1.46 and 2.62 Earth radii
- How to read this: if the valley sits near 1.5-2 Earth radii and 2 components beat 1, that matches the known 'radius valley'. A valley there is the signature of small planets losing their gas atmospheres (photoevaporation or core-powered mass loss), leaving bare rocky cores below the gap and gas-wrapped sub-Neptunes above it. Kepler's radius errors blur the gap, so it appears shallower here than in studies with refined stellar radii.

## 2. Telling real planets from false positives

Features (16): log_koi_period, log_koi_prad, log_koi_depth, koi_duration, koi_impact, koi_model_snr, koi_teq, log_koi_insol, koi_steff, koi_slogg, koi_srad, koi_kepmag, koi_tce_plnt_num, star_density, depth_ratio, duration_ratio
Deliberately excluded (vetting outputs that would leak the label): koi_score, koi_pdisposition, koi_fpflag_nt, koi_fpflag_ss, koi_fpflag_co, koi_fpflag_ec

5-fold cross-validation grouped by star, 7,316 labelled KOIs (31% confirmed):

| Model | ROC AUC | Average precision | Brier score | Accuracy @ 0.5 |
|---|---|---|---|---|
| Gradient boosting | 0.981 | 0.957 | 0.045 | 0.941 |
| Logistic regression | 0.876 | 0.682 | 0.134 | 0.806 |

ROC AUC: 0.5 is guessing and 1.0 is perfect. Brier score: lower is better.

Most informative features (drop in held-out ROC AUC when the feature is shuffled):

- `log_koi_prad`: 0.102 ± 0.006
- `koi_model_snr`: 0.057 ± 0.003
- `duration_ratio`: 0.047 ± 0.003
- `log_koi_period`: 0.014 ± 0.001
- `log_koi_depth`: 0.010 ± 0.001
- `depth_ratio`: 0.009 ± 0.001

## 3. Ranking unconfirmed candidates

2,248 CANDIDATE KOIs scored. 379 have a predicted probability above 0.9 and 1,004 below 0.1.
Agreement with NASA's own disposition score (never shown to the model): Spearman rho = 0.30.
Full ranking: `candidates_ranked.csv`.

## 4. Potentially habitable planets

Criteria: 0.5-2.0 Earth radii (rocky side of the valley), 0.25-1.5x Earth's sunlight, and either confirmed or a candidate the model rates above 50%.

21 objects qualify (20 confirmed). Top 10 by Earth Similarity Index:

| KOI | Name | Status | ESI | Radius (R⊕) | Flux (S⊕) | Teq (K) |
|---|---|---|---|---|---|---|
| K01422.05 | Kepler-296 e | Confirmed | 0.95 | 1.06 | 0.89 | 248 |
| K04742.01 | Kepler-442 b | Confirmed | 0.88 | 1.30 | 0.79 | 241 |
| K03010.01 | Kepler-1410 b | Confirmed | 0.87 | 1.39 | 0.84 | 244 |
| K03497.01 | Kepler-1512 b | Confirmed | 0.86 | 0.80 | 1.38 | 276 |
| K00463.01 | Kepler-560 b | Confirmed | 0.83 | 1.55 | 1.21 | 267 |
| K02626.01 | - | Candidate | 0.82 | 1.58 | 0.81 | 242 |
| K04036.01 | Kepler-1544 b | Confirmed | 0.80 | 1.69 | 0.80 | 241 |
| K07016.01 | Kepler-452 b | Confirmed | 0.80 | 1.09 | 0.56 | 220 |
| K00701.03 | Kepler-62 e | Confirmed | 0.80 | 1.72 | 1.24 | 269 |
| K03282.01 | Kepler-1455 b | Confirmed | 0.79 | 1.75 | 1.28 | 271 |

Caveat: radius and flux depend on the host star's estimated size and temperature, which carry 10-30% uncertainty in this catalog, so planets near the edges of the box can move in or out of it.


## Figures

![01_radius_valley](01_radius_valley.png)
![02_period_radius](02_period_radius.png)
![03_roc](03_roc.png)
![04_calibration](04_calibration.png)
![05_feature_importance](05_feature_importance.png)
![06_candidate_scores](06_candidate_scores.png)
![07_habitable_zone](07_habitable_zone.png)
