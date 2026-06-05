# Flood Risk Prediction — Full Process Log

## Competition
**ML Opsidian Genesis - Initial Round 26**
Task: Predict `flood_risk_score` (0–1) for 5,300 locations in Sri Lanka.
Metric: Custom score = `(mae + rmse) / 2 * (1 + max(0, 1 - r²))` — penalises both error magnitude AND low R².

---

## Results Summary

| Version | File | Key Change | OOF RMSE / cm_w | Public LB |
|---|---|---|---|---|
| v0 | `baseline_lgbm.csv` | LightGBM baseline | 0.23585 | 0.38699 |
| v1 | `improved_ensemble.csv` | 3-model ensemble + feature eng | 0.23511 | 0.38504 |
| v2 | `improved_ensemble_v2.csv` | Spatial CV + leak fixes | 0.23511 | 0.38510 |
| v3 | `improved_ensemble_v3.csv` | Tier 2 features | 0.23508 | 0.38488 |
| v5 calibrated | `improved_ensemble_v5_calibrated.csv` | + OOF prediction spread calibration | — | 0.38429 |
| v6 | `improved_ensemble_v6_isotonic.csv` | + Optuna CatBoost + isotonic calibration | — | 0.38332 |
| v7 isotonic | `improved_ensemble_v7_isotonic.csv` | + 3-seed averaging + nested CV calibration | 0.23511 | 0.38344 |
| v7.1 | `v7_1_aggressive.csv` | KNN-target + ranks + MAE/Huber CAT + Caruana + smoothing | 0.23497 | 0.38438 |
| v7.2 aggressive | `v7_2_aggressive.csv` | + pseudo-labels + adversarial sample weights | 0.23436 | 0.38338 |
| v7.2 safe | `v7_2_safe.csv` | 90/10 hedge of CAT-MAE-PL + CAT-RMSE-PL | 0.23436 | 0.38333 |
| v9 main | `v9_main.csv` | Caruana blend + full-OOF isotonic on v9 base set | 0.41409 (cm) | 0.38830 |
| v9 safe | `v9_safe.csv` | 70/30 v9 + v6 hedge | — | 0.38613 |
| v6 + v7.2 safe blend | `v6_v7_2_safe_blend.csv` | 50/50 v6 anchor + v7.2 safe | — | 0.38299 |
| v11 stack | `v11_stack.csv` | Ridge stack over v11 + v9 + v7.2 OOFs | 0.40089 (cm_w nested district) | 0.38598 |
| option_a | `option_a_55v6_45v72safe.csv` | 55% v6 + 45% v7.2 safe | — | 0.38300 |
| option_c | `option_c_50v6_30safe_20agg.csv` | 50% v6 + 30% v7.2 safe + 20% v7.2 agg | — | 0.38299 |
| option_d | `option_d_90anchor_10v11stack.csv` | 90% v6 anchor + 10% v11 stack | — | 0.38288 |
| option_e | `option_e_90anchor_10v11strict.csv` | 90% v6 anchor + 10% v11 strict | — | 0.38267 |
| option_f | `option_f_80anchor_10v11s_10v11strict.csv` | 80% v6 + 10% v11 stack + 10% v11 strict | — | 0.38259 |
| v12 safe | `v12_safe.csv` | 70% v6 + 20% v12_main + 10% v11_strict | 0.40242 (cm_w nested district) | 0.38246 |
| v12 main | `v12_main.csv` | NNLS stack over v12 + v11 + v7.2 OOFs → isotonic | 0.40242 (cm_w nested district) | 0.38209 |
| v13a | `v13a_v12_v6_90_10.csv` | 90% v12_main + 10% v6 anchor (free hedge) | — | 0.38209 |
| v13b | `v13b_v12_optf_50_50.csv` | 50/50 v12_main + option_f | — | 0.38222 |
| v13c | `v13c_3way_lineage.csv` | (v12_main + v7_2_safe + v6_iso) / 3 | — | 0.38253 |
| v14 calibration sweeps | `v14_qmap.csv` / `v14_2param.csv` | qmap full / 2-param spread | 0.40236 (2-param) | (not submitted; OOF below noise) |
| v14 stack v9 | `v14_stack_v9.csv` | v12 NNLS + v9 OOF bases (incl. ridge) | 0.40247 (Δ +0.00005) | — |
| v14 PL main | `v14_pl_main.csv` | v7.2 pipeline with PL source = v12_main | 0.40515 (Δ vs v7.2 +0.00008) | — |
| v14 PL stack | `v14_pl_stack.csv` | v12 NNLS + v14 PL bases | 0.40210 (Δ −0.00032) | 0.38191 |
| v14 blend pl+v6 | `v14_blend_plstack_v6.csv` | 90% v14_pl_stack + 10% v6 | — | 0.38192 |
| v14 blend pl+v12 | `v14_blend_plstack_v12.csv` | 50/50 v14_pl_stack + v12_main | — | 0.38189 |
| v15 PL main | `v15_pl_main.csv` | PL source = v14_blend_plstack_v12 (iter 2) | 0.40529 | — |
| **v15 PL stack** | **`v15_pl_stack.csv`** | **v12 NNLS + v14+v15 PL bases** | **0.40193 (Δ −0.00049)** | **0.38139** |
| v15 blend pl+v6 | `v15_blend_plstack_v6.csv` | 90% v15_pl_stack + 10% v6 | — | 0.38145 |
| v15 blend v14+v15 | `v15_blend_v14stack_v15stack.csv` | 50/50 v14_pl_stack + v15_pl_stack | — | 0.38153 |
| v15 blend pl+v12 | `v15_blend_plstack_v12.csv` | 50/50 v15_pl_stack + v12_main | — | 0.38160 |
| v16 PL main | `v16_pl_main.csv` | PL source = v15_pl_stack (iter 3) | 0.40527 | — |
| v16 PL stack | `v16_pl_stack.csv` | v12 NNLS + v14+v15+v16 PL bases | 0.40170 (Δ −0.00072) | 0.38164 (CV-LB inversion) |

**Current confirmed best on LB: v15_pl_stack = 0.38139 (rank 3 publicly, passed TensorTitans #2 at 0.38149).**
**Gap to top-2: Intelligirls 0.38073 (−0.00066), Precision Strikers 0.38037 (−0.00102).**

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

---

## Step 13 — v9: Empirical interrogation under district GroupKFold (`src/improved_model_v9.py`)

End-to-end ablation run intended to test v8's drops (occurrence + inundation features), the negative-rainfall clip, and the gap between district-group CV and target-stratified CV. Five trees (CAT-MAE / CAT-RMSE / CAT-Huber / XGB / LGB) on v6-tuned CAT params. Single fixed seed (42), no Optuna re-tune. Caruana blend over the 5 trees, then full-OOF isotonic.

### Headline OOF (district GroupKFold, AV-weighted cm)
| Cut | OOF cm | OOF cm_w |
|---|---:|---:|
| Ridge baseline (transformed + scaled) | 0.41806 | 0.41708 |
| Best single tree (CAT-MAE) | 0.41614 | 0.41497 |
| Caruana blend (floor=0) | 0.41559 | 0.41456 |
| Caruana blend + full-fit isotonic | **0.41409** | **0.41277** |
| Same, nested-isotonic (honest) | 0.41592 | 0.41452 |

Optimism gap (full vs nested): −0.00175. Caruana weights: `cat_mae 0.51, xgb 0.29, cat_rmse 0.09, lgb 0.07, cat_huber 0.05`.

### Three questions v9 was built to answer
- **Q1: Do `flood_occurrence_current_event` + `inundation_area_sqm` help?** Direction: positive (config C beats baseline A by −0.00156 cm_w) but below fold-to-fold std (0.00534). Failed strict acceptance, but kept directionally noted.
- **Q2: Does clipping negative `rainfall_7d_mm` help?** Alone, +0.00063 cm_w (HURTS). Only useful when paired with occ + inund. Final v9 does not clip.
- **Q3: Group vs stratified split optimism?** Stratified CV is uniformly **0.008 cm_w more optimistic** than district group. Larger than every feature delta measured — so LB-vs-CV optimism should be assumed at the 0.003–0.008 cm_w scale, not the rounding-error scale.

### Submissions
- `v9_main.csv` — Caruana blend + isotonic. **LB = 0.38830** (much worse than v6 — single-seed without v7.2's pseudo-labels or AV weights).
- `v9_safe.csv` — 70/30 v9_main + v6 isotonic hedge. **LB = 0.38613**.

### Artifacts (`artifacts_v9/`)
OOF + test arrays per model, blend weights, ablation JSON, SHAP CSV + plot, full run log. These get reused by v10/v11/v12 stackers.

### Key lesson
v9 is a CV-discipline artifact: it produced the per-base-model OOF arrays under district GroupKFold and quantified the stratified-vs-group optimism gap. Its own submissions underperformed because it dropped v7.2's adversarial weighting + pseudo-labels. The downstream value is in `artifacts_v9/` being usable as orthogonal-CV bases for later stacks.

---

## Step 14 — v10: Lightweight Ridge stack over v7.2 + v9 (`src/improved_model_v10.py`)

Avoids another expensive tree training pass. Fits a Ridge stack (α=100, sample-weighted by AV) on the saved OOF arrays from v7.1, v7.2, and v9. Nested district + nested spatial GroupKFold evaluation.

### Outputs
- `v10_stack.csv` — aggressive stack, includes v9's full-OOF isotonic candidate. **Nested spatial cm_w = 0.40163**, nested district = 0.40141.
- `v10_strict_stack.csv` — excludes full-fit calibrated meta-features (no isotonic candidates). Nested district cm_w = 0.40275.

### Headline finding
The aggressive v10 stack was the best local OOF model at the time (0.40141 nested district vs v7.2's 0.40399, v9's 0.41277). Confirmed that stacking the OOFs from independently-trained CV passes adds genuine signal over single-pipeline outputs.

LB submissions: not run separately for v10 — the stack outputs were consumed directly by v11 + v12.

---

## Step 15 — v11: Full FE round, synth-only training (`src/improved_model_v11.py`)

### Critical data discovery
v11 ran adversarial validation comparing the 802 `is_synthetic IS NULL` train rows vs the 5,300 test rows:
- **null-vs-test AUC = 0.978** (these 802 rows are out-of-distribution relative to test)
- **synth-vs-test AUC = 0.640** (the 20,084 synth rows match test reasonably)

Decision: drop the 802 non-synth rows entirely from training. Test set is 100% `is_synthetic == True`, so we should train only on rows that resemble it.

### Feature engineering layered on top of v9
- Multi-resolution geo clusters: KMeans-10, KMeans-25, KMeans-50 fit on train+test coordinates.
- Elevation threshold ladder: binary flags at `<2m`, `<5m` (v9 already had `<10m`).
- River distance ladder: `<100`, `<250`, `<1000m` (v9 already had `<500m`).
- Smoothed Bayesian target encoding at α ∈ {5, 20, 50} for `[district, soil_type, landcover, urban_rural]`, computed per-fold alongside the raw per-fold TE.
- Re-included `flood_occurrence_yes` and `inundation_area_log1p` as features.

### Training
- District GroupKFold(5) over the 20,084 synth rows.
- 5 base models per fold: CAT-MAE, CAT-RMSE, CAT-Huber, XGB, LGB.
- All using v6-tuned CAT params + reasonable XGB/LGB defaults.
- Caruana blend over the 5 base OOFs → isotonic calibration (nested for validation + full-fit for test).

### v11 main alone (`v11_main.csv`)
Direct submission of the v11 blend + isotonic. Not submitted to Kaggle as a standalone; consumed by `v11_stack.py` which adds a Ridge meta-layer over v11 + v9 + v7.2 bases.

### v11 stack family (`src/improved_model_v11_stack.py`)
| Model | Nested spatial cm_w | Nested district cm_w | Public LB |
|---|---:|---:|---:|
| v11_stack | **0.40030** | 0.40089 | 0.38598 |
| v11_strict_stack | 0.40194 | 0.40265 | — |

### The OOF–LB inversion
v11_stack had the best local OOF (0.40030) but the **worst LB** of our serious submissions (0.38598). v6 isotonic — with a much weaker OOF — scored 0.38332 LB. This is the moment the experimental program shifted from "improve OOF" to "explain why OOF doesn't translate."

Hypothesis: v11_stack overfits to within-distribution patterns that the held-out CV fold still shares with training; the LB-evaluated public test slice has a different mix. Mitigation: blend v11_stack lightly with v6 anchor (option_* hedges below).

### Option_* hedge submissions (`src/build_option_blends.py`, `src/build_v11_blends.py`)
Built six manual hedge configurations after observing the v11 inversion:
| Blend | Composition | LB |
|---|---|---:|
| option_a | 55% v6 + 45% v7.2 safe | 0.38300 |
| option_b | 45% v6 + 55% v7.2 safe | (not submitted) |
| option_c | 50% v6 + 30% v7.2 safe + 20% v7.2 agg | 0.38299 |
| option_d | 90% v6 anchor + 10% v11_stack | 0.38288 |
| option_e | 90% v6 anchor + 10% v11_strict_stack | 0.38267 |
| **option_f** | **80% v6 + 10% v11_stack + 10% v11_strict** | **0.38259** |

**Lesson:** heavy v6 anchor + small v11 diversity reliably beats either component alone. option_f became the LB benchmark to beat for v12.

---

## Step 16 — v12: Optuna XGB + Deep Learning + target sweep + noise-pruned features

(`src/improved_model_v12.py`, `src/tune_xgb_v12.py`, `src/v12_mlp_tabnet.py`, `src/v12_stack.py`, `src/v12_blend.py`, `src/v12_noise_prune.py`, `src/v12_common.py`)

### Motivating brief
User-specified additions on top of v11 base: (1) Optuna-tuned XGBoost, (2) deep learning (MLP + TabNet), (3) target transformation sweep, (4) AV-weighted training without row drops, (5) noise-floor feature pruning.

### Pipeline
1. **Noise-floor prune** (`v12_noise_prune.py`): inject 5 N(0,1) random columns + 1 permuted-y column into the v11 feature matrix, train CAT-MAE quickly on fold 0, drop any feature with importance below `min(noise importances)`. Domain-safelist override keeps lat/long/district/raw weather features that GroupKFold-by-district systematically under-credits. **Result: 53 of 93 features kept** (dropped: 12 _missing flags, weak interactions like `rain_x_flood_count`/`infra_x_evac`, elevation/river binary thresholds).
2. **Optuna XGB tune** (`tune_xgb_v12.py`): 60 trials, GroupKFold(3) by district, objective = competition `cm` on raw-scale (transform-inverted) predictions. Pre-pass picks the best target transform on a single fold (sqrt won by 0.0005 over logit). Best params: `lr=0.026, depth=8, min_child_weight=7.7, gamma=0.37, subsample=0.70, colsample_bytree=0.65, reg_alpha=0.002, reg_lambda=2.54, n_estimators=1800`.
3. **5 models × 3 transforms × 5 folds sweep** (`improved_model_v12.py`): cat_mae, cat_rmse, xgb_opt, mlp (3-seed bag), tabnet under {logit, sqrt, rank}, all AV-weighted in training loss with unweighted early-stopping val. Per-model best transform selected on mean fold cm_w.
4. **NNLS stacker** (`v12_stack.py`): nonneg Ridge over v12 + v11 + v7.2 base OOFs, per-fold under spatial KMeans GroupKFold(5). Weight-stability filter drops bases with std/mean > 0.5 across folds.
5. **Final blends** (`v12_blend.py`): `v12_safe` = 70% v6 + 20% v12_main + 10% v11_strict; `v12_dl_only` = MLP+TabNet equal mix (diagnostic).

### Best transform per model (5-fold OOF mean cm_w)
| Model | Best | cm_w | vs worst transform |
|---|---|---:|---|
| cat_mae | logit | 0.41468 | sqrt 0.41536 (Δ 0.001) |
| cat_rmse | rank | 0.41717 | sqrt 0.42951 (Δ 0.012) |
| xgb_opt | rank | 0.41678 | sqrt 0.43027 (Δ 0.014) |
| mlp | rank | 0.41499 | sqrt 0.44240 (Δ 0.027) |
| tabnet | rank | 0.41875 | sqrt 0.44650 (Δ 0.028) |

**4 of 5 models picked `rank`-transformed target.** Linear models / DL benefit most from rank (uniform output distribution, no extreme tail). CAT-MAE narrowly prefers logit because its MAE loss already handles tail compression.

### Stacker — drastic stability filter
| Base | Mean weight | std/mean | Status |
|---|---:|---:|---|
| **v72_cat_mae_pl** | **0.990** | 0.011 | KEEP (dominant) |
| v12_cat_mae | 0.020 | 0.553 | KEEP |
| v12_tabnet | 0.001 | 2.000 | KEEP |
| v12_cat_rmse, v12_xgb_opt, v12_mlp, v11_*, v72_cat_rmse_pl | 0.000 | inf | DROP |

NNLS zeroed 8 of 11 bases. v7.2 CAT-MAE-PL dominates with 99% weight. v12 contributes a 2% CAT-MAE nudge.

### v12 OOF (post-isotonic, full-fit)
- cm = 0.40407, cm_w = 0.40242, R² = 0.0404.
- Nested-iso optimism gap: −0.00160 (well-calibrated stack).
- vs v11_stack (0.40089) → v12 OOF was 0.0015 *worse* locally.

### Submission results
| File | OOF cm_w | Composition | Public LB |
|---|---:|---|---:|
| `v12_dl_only.csv` | 0.41441 | MLP+TabNet 50/50 | 0.39003 |
| `v12_safe.csv` | — | 70% v6 + 20% v12_main + 10% v11_strict | 0.38246 |
| **`v12_main.csv`** | **0.40242** | **NNLS stack → isotonic** | **0.38209** ✅ |

### Why v12_main beat option_f despite a "v7.2-dominated" stack
v12_main's stacker weights look like "v7.2 ≈ 99%, tiny v12 nudges". On the surface, it should ≈ v7.2_aggressive (0.38338 LB). The −0.00130 LB improvement vs v7.2 — and −0.00050 vs option_f — comes from three places:
1. **Full-fit isotonic on the combined OOF**, not on v7.2 alone. Even small additions from v12_cat_mae and v12_tabnet shift the OOF distribution enough that the isotonic mapping recalibrates better. The optimism gap of −0.00160 confirms the calibration is genuine.
2. **The 2% v12_cat_mae nudge is signed and consistent.** v12_cat_mae was trained on a different feature subset (53 pruned features), under AV-weighted loss in training (not just in metric like v11), and with logit-transformed targets. That 2% is orthogonal enough to v7.2 that it nudges predictions where v7.2 is most uncertain.
3. **NNLS regularizes implicitly.** Unlike Caruana with its repeated greedy selection, NNLS produces a single sparse weighting and the per-fold averaging across the 5 stacker folds smooths fold-specific overfitting. Combined with the spatial-CV outer loop, the per-fold coefficients are remarkably stable for v72_cat_mae_pl (std/mean = 0.011).

### Lessons
10. **Don't trust the OOF stability filter to predict LB ordering.** The filter dropped 8 bases for "unstable weights", yet v12_main beat the OOF leader v11_stack on LB by −0.00389. A sparse stack on top of a heavy single-model anchor (v7.2) recalibrates well when the optimism gap is small.

11. **Heavy stacks (v11) overfit OOF; sparse stacks (v12) generalize.** v11_stack had OOF cm_w 0.40089 (best) → LB 0.38598 (worst of our serious subs). v12_main had OOF cm_w 0.40242 (worse) → LB 0.38209 (best of all). The CV-LB gap explains the difference: heavy stackers learn within-distribution patterns that don't transfer.

12. **`rank` transform is the strongest default on this metric/dataset.** Four of five v12 models picked rank. The custom metric `(MAE+RMSE)/2 × (1 + max(0, 1−R²))` rewards spread (R²) and rank-transformed targets distribute the model's output evenly across [0,1], which directly attacks the R² ceiling that capped earlier versions at ~0.02–0.03.

13. **MLP and TabNet were worth the diversity, even at zero stacker weight.** Their contribution was indirect — they didn't get picked by the stacker, but their presence in the OOF feature matrix shifted the NNLS solution slightly. Without them, the stack would've collapsed to "100% v7.2_cat_mae_pl" with no v12_cat_mae kept. The 2% v12_cat_mae weight was earned partly because the DL models created enough OOF feature-space coverage for NNLS to find a tiny orthogonal direction.

14. **Optuna XGB params were a wasted optimization in isolation but useful as a stack input candidate.** xgb_opt got zero stacker weight, yet running the Optuna sweep produced `best_xgb_params_v12.json` that documents the parameter neighborhood for future experiments. Sunk cost; not a regret.

### Final leaderboard standing (2026-06-04 00:50)
| # | Team | LB | Gap to us |
|---|---|---:|---:|
| 1 | Precision Strikers | 0.38037 | −0.00172 |
| 2 | Intelligirls_mlop | 0.38073 | −0.00136 |
| 3 | TensorTitans_mlops #2 | 0.38149 | −0.00060 |
| **4** | **OhioMLGenesisA_mlops (us, v12_main)** | **0.38209** | — |
| 5 | TensorTitans_mlops | 0.38239 | +0.00030 |
| 6 | KruthimaOps_mlops | 0.38245 | +0.00036 |
| 7 | AlphaPack_mlops | 0.38288 | +0.00079 |

**v12_main moved us from rank 6 (0.38259, option_f) to rank 4 (0.38209) — passing TensorTitans_mlops and KruthimaOps_mlops in one submission.** Top 3 remain 0.0006–0.0017 ahead. Competition closes 2026-06-06 05:30.

---

## Step 17 — Iterative PL self-distillation + multi-iteration NNLS stack (2026-06-05)

After v12_main hit 0.38209 (rank 4), explored two parallel paths to close the gap to top-3.

### Phase 1: post-hoc calibration sweeps (dead end)

`src/v14_calibration_exp.py`, `src/v14_spread_sweep.py`.

Tested whether the v12 stack OOF can be improved by replacing isotonic with: (a) full quantile mapping (rank → train target CDF), (b) 2-param spread+bias, (c) soft qmap blend with isotonic, (d) post-iso power transform, (e) pre-iso spread.

Results:
- Full quantile mapping: cm_w 0.71 (R² → −0.6). Tree rank ordering is too noisy for full distribution matching; forcing target std (0.24) onto predictions (0.05) destroys rank accuracy.
- Best 2-param: factor=1.052, bias=−0.001 → cm_w 0.40236 (Δ −0.00006 vs 0.40242 baseline).
- Soft qmap blend at α=0.02 → cm_w 0.40237 (Δ −0.00005).
- β/γ/k sweeps: did not beat baseline.

**Lesson 15: v12 calibration ceiling is real.** The isotonic calibration in v12_main is already near-optimal. Post-hoc spread tweaks deliver micro-improvements (well below the optimism gap of −0.00160). The improvement axis must go through the base models, not calibration.

### Phase 1.5: v9 OOF bases added to NNLS stack (marginal)

`src/v14_stack_with_v9.py`. v12_stack had never seen v9's OOFs — particularly `v9_ridge` (linear model, completely different class from any other base) and `v9_cat_huber` (different loss). Added all 8 v9 OOF bases (masked to synth).

NNLS picked: v72_cat_mae_pl 97.8%, v9_final 2.8%, v12_cat_mae 0.4%. v9_ridge: **zero weight** — linear residuals fully absorbed by trees.

OOF cm_w = 0.40247 (Δ vs v12_main = +0.00005, worse). Submission written but not promising.

**Lesson 16: Linear models add no signal when trees + DL are already in the stack.** A linear baseline OOF gets zeroed by NNLS even when its solo performance is reasonable (v9_ridge solo cm_w = 0.41708). The orthogonal signal we needed had to come from a different kind of base — pseudo-labeled CAT — not from a different model class.

### Phase 2: iterative PL refresh (the breakthrough)

`src/v14_pl_refresh.py`, `src/v15_pl_iter2.py`, `src/v16_pl_iter3.py`.

**Insight:** v7.2's PL bases dominate v12's NNLS stack at 99% weight. The PL approach was the highest-leverage contributor. v7.2 used `v7_1_aggressive.csv` (LB 0.38438) as the soft-label source. If we re-run the same pipeline with a *better* soft-label source, the new PL OOFs should be more accurate and may dethrone v7.2 in the stack.

#### Iteration 1: PL source = v12_main (LB 0.38209)
- Solo OOF: 0.40515 (vs v7.2's 0.40507 — marginally worse on training OOF)
- But in NNLS stack: v14_cat_mae_pl got **71% weight**, v7.2_cat_mae_pl dropped to 22%
- Stack OOF cm_w = 0.40210 (Δ −0.00032 vs v12_main 0.40242)
- LB: **0.38191** (Δ −0.00018 vs v12_main 0.38209)
- Real but small improvement.

#### Iteration 2: PL source = v14_blend_plstack_v12 (LB 0.38189)
- Solo OOF: 0.40529 (still ~same)
- In NNLS stack: v14_cat_mae_pl 50.9%, **v15_cat_mae_pl 40.1%**, v7.2_cat_mae_pl 0.5%
- Stack OOF cm_w = 0.40193 (Δ −0.00049 vs v12_main)
- LB: **0.38139** (Δ −0.00052 vs v14_pl_stack 0.38191)
- **Bigger LB improvement than OOF predicted** (gap widened from 0.02019 → 0.02054).
- This jumped us from rank 4 to **rank 3** publicly (overtook TensorTitans #2 at 0.38149).

#### Iteration 3: PL source = v15_pl_stack (LB 0.38139)
- Solo OOF: 0.40527 (similar)
- In NNLS stack: v14_cat_mae_pl 38.2%, v15_cat_mae_pl 24.9%, **v16_cat_mae_pl 28.9%**, v72_cat_mae_pl **0% (completely superseded)**
- Stack OOF cm_w = 0.40170 (Δ −0.00072 vs v12_main, best OOF of any sub)
- LB: **0.38164** (Δ +0.00025 vs v15_pl_stack — *worse*)
- Classic CV-LB inversion: OOF→LB gap shrank from 0.02054 → 0.02006. The 3rd PL iteration overfit OOF without improving LB.

### Blend variants (LB-validated; mostly worse than pure pl_stack)

After v14_pl_stack, tested the "free hedge" tricks that worked at v12 stage:

| Sub | Public LB | Cost vs pure v15_pl_stack |
|---|---:|---:|
| **v15_pl_stack** (pure) | **0.38139** | — |
| v15_blend_plstack_v6 (90/10 + v6) | 0.38145 | +0.00006 |
| v15_blend_v14stack_v15stack (50/50) | 0.38153 | +0.00014 |
| v15_blend_plstack_v12 (50/50 + v12) | 0.38160 | +0.00021 |
| v16_pl_stack | 0.38164 | +0.00025 |

The 10% v6 anchor that was free at v12 stage (v13a: 0.38209 = v12_main) now costs 0.00006 at v15 stage. The v15 stack has absorbed enough of the orthogonal signal that any dilution hurts public LB.

### NNLS stack pick evolution (CAT-MAE-PL weights only)

| Stack | v72 PL | v14 PL | v15 PL | v16 PL | Tabnet | v9_final | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| v12_main | 99.0% | — | — | — | — | — | 1.0% |
| v14_pl_stack | 22.0% | 70.9% | — | — | 3.3% | — | 3.8% |
| v15_pl_stack | 0.5% | 50.9% | 40.1% | — | 5.6% | 3.2% | — |
| v16_pl_stack | 0.0% | 38.2% | 24.9% | 28.9% | 6.0% | 2.3% | — |

Each new PL iteration steals weight from the older PL bases, indicating genuine orthogonality. By v16, the original v7.2 PL is fully superseded. But the LB improvement saturates between v15 and v16.

### Lessons

15. **Calibration tops out at v12 isotonic.** All post-hoc tweaks (qmap, 2-param spread, power transform, pre-iso spread) deliver Δ ≤ 0.00006 OOF — below the optimism gap. To move LB further, must improve base models.

16. **Linear models contribute nothing when CAT + DL are already in the stack.** v9_ridge got zero NNLS weight despite reasonable solo performance. Orthogonal-by-model-class is the wrong axis; orthogonal-by-training-signal (PL source) was the right axis.

17. **Iterative PL is the highest-leverage post-v12 lever.** Each iteration trains the same architecture against a *different* soft-label distribution, producing OOFs that NNLS finds genuinely orthogonal. v14 + v15 + v16 PL all earn meaningful weight when offered together.

18. **PL OOF solo quality plateaus, but stack value compounds — until it doesn't.** Solo OOFs of v14/v15/v16 PL all sit at 0.40515 ± 0.00014, but each one shifts the stack OOF by another −0.0002 to −0.0003. The shift is real and compounds through iteration 2, then breaks at iteration 3 (LB-worse despite OOF-better).

19. **CV-LB inversion at iteration 3 looks identical to v11_stack's pattern.** Bigger stacks fit OOF better but stop helping LB when the stack starts encoding fold-specific noise. The OOF→LB gap shrinks visibly: 0.02054 (v15) → 0.02006 (v16). A shrinking gap is the canonical signal that the model overfit OOF.

20. **"Free hedge" with 10% v6 anchor was free at v12 stage, costs ~0.00006 at v15 stage.** The amount of orthogonal v6 signal recoverable depends on how much the main pick already absorbed. v12_main left v6 signal on the table (v6 was a "different lineage"); v15_pl_stack absorbed enough that v6 dilution now hurts.

### Submission counts (2026-06-05 within 1 hour)

- v14_pl_stack → 0.38191
- v14_blend_plstack_v6 → 0.38192
- v14_blend_plstack_v12 → 0.38189
- v15_pl_stack → **0.38139** (best)
- v15_blend_plstack_v12 → 0.38160
- v15_blend_v14stack_v15stack → 0.38153
- v15_blend_plstack_v6 → 0.38145
- v16_pl_stack → 0.38164

### Pick A / Pick B for private LB

- **Pick A: `v15_pl_stack.csv` (0.38139)** — best public, highest expected private. Locked.
- **Pick B (candidates, in increasing diversification):**
  - `v15_blend_plstack_v6.csv` (0.38145) — 10% v6 anchor on v15 (small hedge)
  - `v16_pl_stack.csv` (0.38164) — different stack composition, same lineage family
  - `option_f.csv` (0.38259) — 80% v6 + 20% v11 stacks, **zero PL-CAT content** (max insurance if PL lineage tanks on private)

The Pick B choice rests on a single question: is the v15 PL improvement robust across the 80% private split, or is it specific to the 20% public sample? Evidence for robustness: 3 distinct v14/v15-lineage subs all scored 0.38139–0.38192 (consistent); OOF improved by −0.00049 (real CV gain); optimism gap −0.00157 (well-calibrated). Evidence for fragility: improvement is small (within ~2 std of LB noise on 1060 rows).
