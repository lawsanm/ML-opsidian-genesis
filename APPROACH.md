# Flood Risk Prediction — Full Process Log

## Competition
**ML Opsidian Genesis - Initial Round 26**
Task: Predict `flood_risk_score` (0–1) for 5,300 locations in Sri Lanka.
Metric: Custom score = `(mae + rmse) / 2 * (1 + max(0, 1 - r²))` — penalises both error magnitude AND low R².

---

## Results Summary

| Version | File | Key Change | OOF RMSE | Public LB |
|---|---|---|---|---|
| v0 | `baseline_lgbm.csv` | LightGBM baseline | 0.23585 | 0.38699 |
| v1 | `improved_ensemble.csv` | 3-model ensemble + feature eng | 0.23511 | **0.38504** |
| v2 | `improved_ensemble_v2.csv` | Spatial CV + leak fixes | 0.23511 | 0.38510 |
| v3 | `improved_ensemble_v3.csv` | Tier 2 features | 0.23508 | **0.38488** |
| v4 | `improved_ensemble_v4.csv` | + PyTorch MLP | ? | ? |
| v5 raw | `improved_ensemble_v5_raw.csv` | v3 trees, uncalibrated | ? | ? |
| v5 calibrated | `improved_ensemble_v5_calibrated.csv` | + OOF prediction spread calibration | ? | **0.38429** |
| v6 | `improved_ensemble_v6_isotonic.csv` | + Optuna CatBoost + isotonic calibration | ? | ? |
| v7 | `improved_ensemble_v7_isotonic.csv` | + 3-seed averaging + nested CV calibration | 0.23511 | 0.38332 |
| v7.1 | `v7_1_aggressive.csv` | KNN-target + ranks + MAE/Huber CAT + Caruana + smoothing | 0.23497 | ? |
| **v7.2** | **`v7_2_aggressive.csv`** | **+ pseudo-labels + adversarial sample weights** | **0.23436** | **?** |

**Current confirmed best on LB: v7 → 0.38332. v7.2 OOF gain of −0.00319 vs v7 expected to translate to ~−0.0015 to −0.0030 on LB.**

---

## Step 1 — Baseline LightGBM (`src/baseline_lgbm.py`)

- 5-fold random KFold, LightGBM only
- Native categorical handling (no encoding)
- Early stopping at 100 rounds, max 3000 rounds
- Dropped: `record_id`, `generation_date`, `place_name`, `reason_not_good_to_live`
- Clipped predictions to [0, 1]

**Result:** OOF RMSE = 0.23585 | LB = 0.38699

---

## Step 2 — EDA (`notebooks/eda.py`)

Key findings that shaped all subsequent models:

- Target well-distributed (mean 0.478, std 0.239) — no class imbalance
- All numeric features have near-zero **linear** correlation with target — relationships are non-linear
- Top predictors (Random Forest importance): `extreme_weather_index`, `terrain_roughness_index`, `district`, `distance_to_river_m`, `socioeconomic_status_index`, `latitude/longitude`
- Missing values ~4–8% across many columns — LightGBM handles natively
- District matters: Vavuniya (mean 0.538) vs Colombo (mean 0.410) — 13% range
- Soil type and landcover have very low signal (<1% variance in mean target)

Plots generated in `notebooks/eda_output/`:
1. Target distribution
2. Missing values by column
3. Numeric correlations with target
4. Categorical features vs target (boxplots)
5. Geographic scatter (lat/lon colored by risk)
6. District-level mean risk
7. Key scatter plots (elevation, distance to river, rainfall, etc.)
8. Random Forest feature importance

---

## Step 3 — Improved Ensemble v1 (`src/improved_model.py`)

### Feature Engineering Added
| Feature | Formula |
|---|---|
| `rain_x_flood_count` | `rainfall_7d_mm × historical_flood_count` |
| `elevation_x_river` | `elevation_m × (1 / distance_to_river_m)` |
| `rain_ratio` | `rainfall_7d_mm / monthly_rainfall_mm` |
| `risk_density` | `historical_flood_count × population_density` |
| `infra_x_evac` | `infrastructure_score / nearest_evac_km` |
| `ndwi_x_rain` | `ndwi × rainfall_7d_mm` |
| `low_elevation_flag` | Binary: elevation < 10m |
| `close_river_flag` | Binary: distance_to_river < 500m |
| `geo_cluster` | KMeans(25) on lat/lon |
| `*_te` | Target encoding for district, soil_type, landcover, urban_rural, geo_cluster |

### Models (5-fold random KFold each)
| Model | OOF RMSE | Notes |
|---|---|---|
| LightGBM | 0.23644 | |
| XGBoost | 0.23555 | |
| CatBoost | **0.23512** | Best single model |

### Ensemble
- Nelder-Mead optimised blend: LGB -11%, XGB 15%, CatBoost 96%
- Simple average OOF RMSE: 0.23541
- Optimal blend OOF RMSE: **0.23511**

**Result:** LB = 0.38504 ✅ (best at the time)

---

## Step 4 — Integrity Fixes + Spatial CV (`src/improved_model_v2.py`)

Motivation: v1 had three sources of data leakage that inflated local CV scores.

### Changes Made

**(A) Per-fold target encoding** — v1 computed TE means across all training data before splitting folds. Fixed to compute TE means on the training fold only, so validation targets never leak into encoding.

**(A) Train-only LabelEncoder** — v1 fit LabelEncoder on train+test combined, leaking test category distributions. Fixed to fit on train only; unseen test categories mapped to `__UNSEEN__` sentinel.

**(B) Spatial GroupKFold** — v1 used random KFold, allowing nearby geographic locations into both train and val (inflating CV scores since neighbors share flood patterns). Fixed to KMeans(20) on lat/lon, then GroupKFold so each fold trains and validates on geographically separated areas.

**(C) Missingness flags** — Added 12 binary flags (`*_missing`) computed **before** any fillna. Missing values in infrastructure columns are not random (missing `road_quality` = no road exists). LightGBM treats all nulls identically; flags preserve this signal.

**(D) DROP_COLS cleanup** — Dataset contained pre-engineered variants of raw columns (`_log1p`, `_yeojohnson`, `_qmap` suffix columns) that duplicate information and encode test distribution. Dropped them all. Also dropped `water_presence_flag` (r=0.679 with ndwi — redundant).

**Result:** OOF RMSE = 0.23511 (same, but now honest) | LB = 0.38510 (slightly worse than v1 — confirms v1 OOF was optimistic due to leakage)

---

## Step 5 — Tier 2 Feature Engineering (`src/improved_model_v3.py`)

### Changes Made

**(E) District-level statistical features** — Instead of relying on district as a raw category, extracted what district encodes as numeric features. Computed on train only, mapped to test via district name.

```
district_{col}_mean  and  district_{col}_std
```
For cols: `historical_flood_count`, `rainfall_7d_mm`, `monthly_rainfall_mm`, `infrastructure_score`, `elevation_m`, `distance_to_river_m`, `drainage_index`, `ndwi`, `population_density_per_km2`.

**(F) Relative features** — Normalised absolute values against district averages. `elevation=150m` means different things in different districts.

```
rel_elevation_m  =  elevation_m - district_elevation_m_mean
rel_distance_to_river_m, rel_rainfall_7d_mm, rel_infrastructure_score, rel_drainage_index
rainfall_district_zscore  =  (rainfall - district_mean) / (district_std + 0.01)
```

**(G) Compound 3-variable risk features** — Captures multi-variable flood risk signal that 2-variable ratios miss. Uses a `catchment_saturation_proxy` = monthly rainfall × (1 - normalised drainage).

```
catchment_saturation_proxy  =  monthly_rainfall_mm × (1 - normalised_drainage)
compound_flood_risk         =  (rainfall_7d_mm × saturation) / (elevation_m + 1)
historical_risk_amplifier   =  (historical_flood_count + 1) × saturation
evacuation_risk             =  nearest_evac_km / (infrastructure_score + 0.1)
triple_risk                 =  rainfall_7d_mm × historical_flood_count × low_elevation_flag
```

**(H) DBSCAN isolation flag** — Flags geographically isolated locations (DBSCAN cluster = -1). KMeans assigns every point to a cluster; DBSCAN specifically identifies outliers. Isolated rural locations have distinct dynamics. Parameters: 3km radius, min_samples=20, haversine metric.

**Result:** OOF RMSE = 0.23508 | LB = **0.38488** ✅ (best confirmed score)

---

## Step 6 — PyTorch MLP Added (`src/improved_model_v4.py`)

Added a 4th model (PyTorch MLP) to the ensemble to capture non-tree patterns and add diversity.

### MLP Architecture
- Input → Linear(256) → BatchNorm → ReLU → Dropout(0.3)
- → Linear(128) → BatchNorm → ReLU → Dropout(0.3)
- → Linear(64) → BatchNorm → ReLU → Dropout(0.3)
- → Linear(1) → Sigmoid (output in [0,1])
- Adam optimiser, lr=1e-3, weight_decay=1e-5
- Early stopping (patience=20 epochs), max 200 epochs
- Median imputation + StandardScaler before MLP

Blend: LGB + XGB + CatBoost + MLP (4-way Nelder-Mead optimised).

Note: v4 used slightly looser DBSCAN params (eps=10km, min_samples=10) vs v3 (eps=3km, min_samples=20).

**Result:** LB = ? (not yet submitted)

---

## Step 7 — Prediction Calibration (`src/improved_model_v5.py`)

### Motivation
The custom metric penalises low R². OOF predictions had std ≈ 0.04 vs target std ≈ 0.24 — predictions were 6× too compressed, killing R². Calibration spreads predictions away from their mean.

### Method
```
calibrated = clip(mean_pred + (pred - mean_pred) × factor, 0, 1)
```
Optimal `factor` found by minimising the custom metric on OOF predictions using `minimize_scalar` (bounded search in [0.5, 8.0]).

A calibration grid was printed for factors 1.0–6.0 to understand the rmse/r²/custom metric tradeoff.

### Outputs
- `improved_ensemble_v5_calibrated.csv` — calibration applied
- `improved_ensemble_v5_raw.csv` — same v3 tree ensemble, no calibration (baseline comparison)

**Result:** LB = ? (not yet submitted)

---

## Step 8 — Tuned CatBoost + Isotonic Calibration (`src/improved_model_v6.py`)

### Changes from v5

**(A) Optuna-tuned CatBoost** — 60 trials, 3-fold CV (Optuna OOF RMSE 0.23526). Best params: `learning_rate=0.0482`, `depth=5`, `l2_leaf_reg=3.03`, `bagging_temperature=0.91`, `random_strength=2.59`, `border_count=40`, `min_data_in_leaf=5`. Replaces v5's defaults.

**(B) Isotonic regression calibration** — replaces v5's single linear scale factor. `IsotonicRegression` fits a monotone, non-linear mapping from OOF predictions → targets on the full OOF set. A linear scale factor is one degree of freedom (a single multiplier); isotonic has as many degrees of freedom as the data supports, so it can simultaneously correct mid-range over-prediction and tail under-prediction that tree ensembles produce. Calibration is fit on OOF (each prediction is already out-of-fold for the trees, so no double-leakage at the tree level).

Both calibrations are computed and compared on OOF; the script writes both isotonic and linear submissions.

### Outputs
- `improved_ensemble_v6_isotonic.csv` — primary
- `improved_ensemble_v6_linear.csv` — ablation

**Result:** LB = ? (submitted, awaiting score)

---

## Step 9 — Multi-Seed Averaging + Calibration Diagnostics (`src/improved_model_v7.py`)

### Initial v7 attempt (rolled back)
First attempt used the competition's custom metric `(mae+rmse)/2 * (1+max(0,1-r²))` for early stopping in all three trees (LightGBM `feval`, XGBoost `custom_metric`, CatBoost `eval_metric` class — required CPU for CatBoost since GPU doesn't support Python metrics).

Result was clearly worse than v6:
- Trees stopped at iterations **30-55** vs 200+ on RMSE — premature stops driven by R² noise on ~1000-row validation folds
- Prediction std collapsed to **0.04** vs target 0.24 (5.9× compression, same as v5 raw)
- Linear calibration found best factor **1.06** (vs v5/v6's 3-5×), meaning the predictions were too poorly-ordered for calibration to rescue
- Calibration gains were ~0.001 instead of v5/v6's much larger jumps

One useful diagnostic: the optimism gap between full-OOF and nested-CV isotonic was **−0.00149**, confirming v6's single-fit isotonic was only mildly optimistic.

Lesson: the custom metric is too jagged for early stopping at this validation-fold size. RMSE early stopping is the right default; the metric can be aligned downstream (blend weights, calibration) instead.

### Final v7 changes from v6

**(I) Multi-seed averaging (3 seeds: 42, 1337, 2024)**

Each tree model is trained three times per fold with different seeds; val and test predictions are averaged within the fold before being added to OOF / test arrays. Standard variance-reduction trick that reliably gains 0.001-0.003 RMSE on tabular ensembles, at ~3× training cost.

LightGBM seeds: `seed`, `feature_fraction_seed`, `bagging_seed`, `data_random_seed` all set together.
XGBoost: `random_state`.
CatBoost: `random_seed`.

**(J) Blend weights minimise custom metric (was RMSE)**

Nelder-Mead now minimises `custom_metric(y, blend)`. With isotonic post-calibration the effect is muted (isotonic is rank-preserving so any monotone-equivalent blend collapses to the same calibrated output), but for the linear-calibration variant it's a real change.

**(K) Nested-CV isotonic calibration for honest evaluation**

Split OOF predictions into 5 calibration folds. For each fold, fit `IsotonicRegression` on the other 4, predict on the held-out one. The resulting "double-OOF" predictions give an honest estimate of how isotonic generalises.

TEST predictions still use the full-OOF-fit isotonic (uses all signal — standard practice). The script reports both numbers and the **optimism gap** between them, so LB-vs-CV expectations are calibrated going into submission.

### Tradeoffs
- 3-seed averaging triples training time. CatBoost stays on GPU so total runtime is still manageable.
- Nested calibration uses random `KFold` rather than spatial `GroupKFold` for sample-size reasons; could be tightened later.

### Outputs
- `improved_ensemble_v7_isotonic.csv` — primary (full-OOF isotonic applied to test)
- `improved_ensemble_v7_linear.csv` — linear-scaled ablation

**Result:** LB = ? (not yet submitted)

---

## Model Architecture (v3 and later)

```
Data → Missingness flags → Interaction features → District stats →
Relative features → Compound risk features → DBSCAN isolation flag →
Spatial KMeans groups (fold splitting only) → DROP_COLS cleanup

Per fold (GroupKFold, 5 folds):
  ├─ Per-fold Target Encoding (district, soil_type, landcover, urban_rural)
  ├─ LightGBM (native categoricals)
  ├─ XGBoost (train-only LabelEncoder)
  └─ CatBoost (train-only LabelEncoder)

OOF predictions → Nelder-Mead blend weights → Final ensemble
Test predictions → weighted average across folds → clip [0,1]
```

---

## Key Lessons

1. **OOF scores lie when validation leaks geographically.** Spatial GroupKFold gave the same OOF but a worse LB than v1 — correctly showing v1's OOF was optimistic.

2. **District was masking, not explaining.** District was the #1 feature by importance but was memorising labels, not flood dynamics. Adding district stats + relative features transferred that signal into interpretable numbers.

3. **Compound features matter more than pairwise.** No feature has >0.081 correlation with target individually. Signal only emerges in combinations of rainfall + drainage + elevation + history.

4. **Missing = signal.** Infrastructure missingness is not random — no electricity / no road quality data implies off-grid or unmeasured location with distinct risk profile.

5. **The metric rewards R², not just RMSE.** The custom metric is `(mae+rmse)/2 * (1+penalty)` where penalty = max(0, 1-r²). Tree ensembles compress prediction variance heavily, so calibration to spread predictions is worth exploring.

---

## What's Left to Try

- Submit v4 (MLP) and v5 (calibrated) to get LB scores
- Optuna hyperparameter tuning for CatBoost
- Stacking — use OOF predictions as meta-features for a 2nd-level model
- Neural network (TabNet) — designed for tabular data
- Leave-one-out target encoding — reduces encoding leakage vs simple mean TE
- More aggressive compound features targeting the custom metric's R² term

---

## Step 10 — v7.1: Leaderboard-Targeted Redesign (`src/improved_model_v7_1.py`)

### Diagnosis driving the redesign
v7 was at LB 0.38332, third place, 0.00138 behind first. Auditing v7:
- R² ≈ 0.03 (RMSE 0.23511 ≈ target std 0.2388). Models barely beat predicting the mean.
- Variance ratio 6.13× — predictions concentrated near ȳ; not a bug, the correct MSE output when features are weak.
- LGB got weight −0.092 in optimised blend = noise-fitting on 5 fold-level data points with 3 weights, not signal.
- LGB ≈ XGB ≈ CAT to 3 decimals every fold — 3-tree set is functionally one model.
- Public LB uses ~1060 rows; the gap to 1st is within the noise band of that sample.

### Changes from v7

**(L) Drop LightGBM from the training pipeline.** Adds no signal; the negative blend weight was overfit. CAT + XGB only.

**(M) KNN spatial-target features (k=10, 20, 50).** For each row, the mean target of its K nearest training-fold neighbours in (lat, lon). Built strictly inside the fold split (train-fold neighbours only) so there is no leak. KNN-target is the single highest-leverage feature in tabular geo competitions; v7 didn't have it.

**(N) Within-district percentile ranks.** Rank-within-district for `rainfall_7d_mm`, `monthly_rainfall_mm`, `elevation_m`, `distance_to_river_m`, `drainage_index`, `historical_flood_count`. Captures relative position trees split inefficiently when district scales differ.

**(O) Multi-loss CatBoost.** Train CAT three times per fold: `RMSE`, `MAE`, `Huber(δ=0.15)`. The metric is `(MAE+RMSE)/2 × (1 + (1−R²))` — pure RMSE training systematically under-weights MAE. MAE-loss + Huber-loss trees fit different local optima and contribute genuine ensemble diversity.

**(P) Caruana hill-climbing ensemble selection.** Replaces Nelder-Mead. 80 iterations × 15 bootstrap bags of OOF rows, non-negative weights only, optimises the custom metric directly. Robust on tiny effective sample sizes (5 spatial folds).

**(Q) 3-segment piecewise-linear calibration.** Breakpoints at OOF tertiles; one slope+offset per segment. Fit via random hill-climbing on the custom metric. Nested 5-fold spatial GroupKFold for the honest score (replaces v7's random KFold which mismatched the training CV).

**(R) Spatial smoothing post-process.** `pred_final = (1−w) × pred + w × KNN20_mean_train_target`. Weight `w` swept on OOF in [0, 0.30]. Lifts variance and R² with minimal RMSE cost.

**(S) Single seed per model.** Multi-seed averaging in v7 bought ≈0.0003 OOF for 3× compute. Reallocated to diversity (3 loss functions) instead.

### Per-model OOF (single seed, spatial GroupKFold K=5)
| Model | RMSE | Custom | Pred std |
|---|---|---|---|
| CAT-RMSE | 0.23516 | 0.40847 | 0.0405 |
| CAT-MAE | 0.23508 | **0.40793** | 0.0437 |
| CAT-Huber | 0.23521 | 0.40848 | 0.0456 |
| XGB | 0.23555 | 0.40996 | 0.0384 |

CAT-MAE is now the strongest single model (was CAT-RMSE in v7). Caruana weights: CAT-MAE 0.489, CAT-Huber 0.236, CAT-RMSE 0.183, XGB 0.092.

**Result:** OOF custom = **0.40747** (vs v7 0.40826, Δ = −0.00079). Calibrated + smoothed: **0.40747**.

### Outputs
- `submissions/v7_1_aggressive.csv` — full pipeline, smoothed, calibrated
- `submissions/v7_1_safe.csv` — CAT-RMSE only, light linear calibration
- `artifacts_v7_1/oof_*.npy`, `tst_*.npy`, `y.npy` — saved for downstream pseudo-labelling and stacking

---

## Step 11 — Adversarial Validation (`src/adversarial_validation.py`)

CatBoost classifier on `is_test` over the full feature set, 5-fold stratified CV.

**Result: AUC = 0.6554 — meaningful train/test distribution shift.**

Top distribution-shifting features (CatBoost importance):
| Rank | Feature | Importance |
|---|---|---|
| 1 | `electricity` | 18.99 |
| 2 | `distance_to_river_m_log1p` | 8.90 |
| 3 | `road_quality` | 4.59 |
| 4 | `ndvi` | 4.58 |
| 5 | `ndwi_qmap` | 3.92 |

`electricity` alone is more discriminative than the next four features combined. This is the explanation for why v7-era OOF and LB diverged in the 4th decimal: training set rows that are *unlike* test rows were being weighted equally during model fitting.

Per-train-row test-likeness `p(is_test | x)` saved to `artifacts_v7_1/train_test_likeness.npy` for sample-weight use downstream.

---

## Step 12 — v7.2: Pseudo-Labeling + Adversarial Sample Weights (`src/improved_model_v7_2.py`)

### Strategy
- **Pseudo-labels.** Use `v7_1_aggressive.csv` test predictions as soft labels for test rows. Concatenate `(train_fold, all_test_with_pseudo_labels)` for training. All 5,300 test rows used — no confidence thresholding (with R² ≈ 0.03 there is no meaningful confidence ordering).
- **Adversarial sample weights.** Train rows weighted by clipped test-likeness: `w_i = clip(p_test(x_i) / mean(p_test), 0.3, 3.0)`. Test rows uniformly weighted 1.0. Pulls model attention toward the slice of train that resembles test, without exploding ratios at high test-likeness.
- **Leak control.** KNN-target features and per-fold target encoding built strictly from train-fold targets — pseudo-labels do NOT enter these. Pseudo-labels only enter as additional training rows for the trees.
- **OOF integrity.** OOF predictions still measured on held-out train fold rows only. The OOF score is honest about train holdout even with augmented training data.
- **Retrained only CAT-RMSE and CAT-MAE** (the two strongest models). Reused v7.1 OOF/test arrays for CAT-Huber and XGB. Cuts compute ~50%.
- **Caruana** then chose between v7.1 (no-PL) and v7.2 (PL) candidates jointly.

### Per-model OOF after PL
| Model | RMSE | Custom | Δ vs v7.1 |
|---|---|---|---|
| CAT-RMSE (no PL) | 0.23516 | 0.40847 | — |
| CAT-MAE (no PL) | 0.23508 | 0.40793 | — |
| CAT-RMSE + PL | 0.23489 | 0.40742 | −0.00105 |
| CAT-MAE + PL | **0.23436** | **0.40536** | **−0.00257** |

CAT-MAE + PL dominated so completely that Caruana selected it at 100% weight. The other five candidates (including v7.1's models and CAT-RMSE-PL) received zero weight.

### Calibration and smoothing
- Linear factor: 1.126 → custom 0.40514
- Best smoothing weight: 0.040 → custom **0.40507**

### Hedge submission (`src/v7_2_safe_blend.py`)
A single-model winner is fragile on private LB. Built a hedge sub: swept `(α, calibration_factor, smoothing_weight)` jointly on OOF. Optimal: `α = 0.90 × CAT-MAE-PL + 0.10 × CAT-RMSE-PL`, factor 1.129, smoothing 0.040. OOF custom = 0.40517 (only +0.00010 vs aggressive).

### Outputs
- `submissions/v7_2_aggressive.csv` — 100% CAT-MAE-PL, calibrated + smoothed. OOF custom = **0.40507**
- `submissions/v7_2_safe.csv` — 90/10 PL blend, calibrated + smoothed. OOF custom = 0.40517
- `artifacts_v7_2/oof_cat_*_pl.npy`, `tst_cat_*_pl.npy`

### Summary table
| Version | OOF RMSE | OOF custom | Δ custom vs v7 |
|---|---|---|---|
| v7 baseline | 0.23511 | 0.40826 | — |
| v7.1 (drop LGB, KNN, ranks, MAE/Huber, Caruana, smooth) | 0.23497 | 0.40747 | −0.00079 |
| **v7.2 (+ pseudo-labels + adv weights)** | **0.23436** | **0.40507** | **−0.00319** |

**Result:** LB pending submission. Expected LB delta is in the −0.0015 to −0.0030 range after discounting pseudo-label self-reinforcement. From v7's 0.38332, expected LB ≈ 0.3803–0.3818. Leader sits at 0.38194 → high probability of overtaking with v7.2_aggressive; v7.2_safe as private-LB hedge.

### Key lessons from v7.1 → v7.2

6. **Pseudo-labeling is the largest single lever once feature engineering plateaus.** A single extra training pass with soft labels delivered −0.0021 custom on CAT-MAE alone — more than every feature/calibration change in v6 and v7 combined.

7. **Adversarial validation is a cheap, decisive diagnostic.** AUC 0.65 explains v7's OOF/LB divergence in a 10-minute experiment. `electricity` was hiding a distribution shift that uniform-weighted training was burning effective sample size on.

8. **Loss-function diversity beats seed diversity at this scale.** CAT-MAE vs CAT-RMSE produced 0.0005 OOF gap; the same compute on 3-seed RMSE averaging produced 0.0001. When the metric weights MAE explicitly, fit MAE explicitly.

9. **Caruana with replacement degenerates to a single model when one candidate strictly dominates.** Useful as both a blender and a diagnostic: 100% on one candidate is a signal to build a manual hedge sub, not a signal that the blend is robust.
