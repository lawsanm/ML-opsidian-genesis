# Improvements to Add to Current Best Model
**Based on findings from parallel experimentation branch**

---

## Context
Current best submission: **0.38504** (LightGBM + XGBoost + CatBoost ensemble)
These are additional improvements identified through separate experimentation
that can be layered on top of the existing pipeline.

---

## 1. Validation Strategy — Switch to Spatial KFold

**What to change:** Replace random KFold with GroupKFold using KMeans spatial clusters.

**Why:** Random KFold allows the model to see nearby locations in both
train and validation. In geographic data this inflates local CV scores
because nearby locations share the same flood patterns.
Spatial KFold forces validation on geographically separated areas,
giving a more honest local score and better generalisation.

**How to implement:**
```python
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold

# After coordinate imputation
kmeans = KMeans(n_clusters=20, random_state=42, n_init=10)
spatial_groups = kmeans.fit_predict(train[['latitude', 'longitude']].values)

# Use as groups in CV
kf = GroupKFold(n_splits=5)
for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y, groups=spatial_groups)):
    ...
```

**Important:** Do NOT pass `spatial_groups` as a feature to the model —
only use it for fold splitting. Adding it as a feature causes leakage.

---

## 2. District-Level Statistical Features

**What to add:** Instead of relying on district as a raw category,
extract what district encodes as explicit numeric features.

**Why:** In our experiments, district was the #1 most important feature
by a large margin. This means the model was memorising district labels
rather than learning actual flood dynamics. These features transfer
that signal into interpretable numbers.

**Features to add:**
```python
# Compute on train+test combined for full geographic coverage
df['district_flood_history_mean'] = df.groupby('district')['historical_flood_count'].transform('mean')
df['district_rainfall_mean']      = df.groupby('district')['rainfall_7d_mm'].transform('mean')
df['district_rainfall_zscore']    = (
    (df['rainfall_7d_mm'] - df['district_rainfall_mean'])
    / (df.groupby('district')['rainfall_7d_mm'].transform('std') + 0.01)
)
df['district_infra_mean'] = df.groupby('district')['infrastructure_score'].transform('mean')
```

**Observed impact:** District importance dropped from 614 → 101 after adding these.

---

## 3. Missingness as Signal

**What to add:** Binary flags before any null filling.

**Why:** Missing values in infrastructure columns are not random —
a missing `road_quality` likely means no road exists.
A missing `electricity` likely means off-grid.
LightGBM treats all nulls the same way; these flags preserve the distinction.

```python
df['electricity_missing']  = df['electricity'].isnull().astype(int)
df['road_quality_missing'] = df['road_quality'].isnull().astype(int)
df['river_dist_missing']   = df['distance_to_river_m'].isnull().astype(int)
df['drainage_missing']     = df['drainage_index'].isnull().astype(int)
```

**Must be computed before any imputation or filling.**

---

## 4. Compound Risk Features (3-Variable Interactions)

**What to add:** Features that combine 3 variables simultaneously.

**Why:** Every feature has under 0.081 correlation with the target individually.
Signal only exists in combinations. Two-variable ratios (which the current
pipeline already has) are not enough — flood risk requires rainfall AND
drainage AND elevation AND history all together.

```python
# Compound flood risk — rainfall load × drainage failure × low elevation
df['compound_flood_risk'] = (
    (df['rainfall_7d_mm'] * df['catchment_saturation'])
    / (df['elevation_m'].clip(lower=0) + 1)
)

# Historical risk under current conditions
df['historical_risk_amplifier'] = (
    (df['historical_flood_count'].fillna(0) + 1) * df['catchment_saturation']
)

# Evacuation difficulty
df['evacuation_risk'] = df['nearest_evac_km'] / (df['infrastructure_score'] + 0.1)
```

---

## 5. Relative Features (District-Normalised)

**What to add:** Normalise absolute values against district averages.

**Why:** Absolute values lose context.
`elevation = 150m` means different things in different districts.
Relative values tell the model whether a location is
unusually low/high/close compared to its neighbours.

```python
# On train+test combined
district_mean_elev  = df.groupby('district')['elevation_m'].transform('mean')
district_mean_river = df.groupby('district')['distance_to_river_m'].transform('mean')

df['relative_elevation']       = df['elevation_m'] - district_mean_elev
df['relative_river_proximity'] = df['distance_to_river_m'] - district_mean_river
```

---

## 6. DBSCAN Isolation Detection

**What to add:** Flag locations that are geographically isolated.

**Why:** Isolated rural locations have distinct flood dynamics —
no nearby infrastructure, harder to evacuate, different drainage patterns.
KMeans cluster from current pipeline assigns every point to a cluster.
DBSCAN specifically identifies outlier points (cluster = -1).

```python
from sklearn.cluster import DBSCAN

coords      = np.radians(df[['latitude', 'longitude']])
eps_radians = 3.0 / 6371.0  # 3km radius
dbscan      = DBSCAN(eps=eps_radians, min_samples=20,
                     algorithm='ball_tree', metric='haversine')
df['is_isolated_location'] = (
    dbscan.fit_predict(coords) == -1
).astype(int)
```

---

## 7. DROP_COLS — Clean Up Pre-Engineered Columns

**Current risk:** The dataset contains pre-engineered versions of raw columns
(log1p, yeojohnson, qmap variants). If these are in the model they
duplicate information and may encode test distribution into train.

**Confirm these are excluded:**
```python
"distance_to_river_m_log1p",
"population_density_per_km2_log1p",
"rainfall_7d_mm_log1p",
"monthly_rainfall_mm_log1p",
"nearest_hospital_km_log1p",
"nearest_evac_km_log1p",
"elevation_m_yeojohnson",
"drainage_index_yeojohnson",
"ndvi_qmap",
"ndwi_qmap",
"built_up_percent_qmap",
"water_presence_flag",   # redundant with ndwi (r=0.679)
```

---

## 8. Label Encoding Fix (if not using target encoding)

**Current risk:** If LabelEncoder is fitted on train+test combined,
test category distributions leak into training.

**Fix:** Fit encoder on train only, handle unseen test labels safely:
```python
le.fit(X_train[col].astype(str))  # train only
known = set(le.classes_)
X_test[col] = X_test[col].astype(str).apply(
    lambda x: x if x in known else le.classes_[0]
)
```
*Not relevant if target encoding is already being used for all categoricals.*

---

## Expected Combined Impact

| Change | Expected Benefit |
|---|---|
| Spatial KFold | More reliable local CV, better geographic generalisation |
| District statistics | Reduces district over-reliance, adds transferable signal |
| Missingness flags | Better predictions for rural/off-grid locations |
| Compound features | Captures multi-variable flood risk signal |
| Relative features | Normalises absolute values against local context |
| DBSCAN isolation | Distinct handling of isolated locations |
| DROP_COLS cleanup | Removes duplicate/leaking pre-engineered columns |

**Most impactful to implement first:** Spatial KFold + District statistics + Compound features.

---

## v10 - Regularized OOF Stack over v7.2 + v9 (2026-06-02)

`src/improved_model_v10.py` adds a lightweight second-level model using the
saved OOF/test arrays from v7.1, v7.2, and v9. It avoids another expensive tree
training pass and instead fits a Ridge stack on OOF predictions.

Outputs:
- `submissions/v10_stack.csv` - aggressive stack, includes v9's full-OOF
  isotonic signal.
- `submissions/v10_strict_stack.csv` - lower-risk stack, excludes full-fit
  calibrated candidates.
- `models/v10_stack_bundle.joblib`
- `models/v10_strict_stack_bundle.joblib`
- `data/processed/artifacts/artifacts_v10/metrics.json`

Validation summary:

| Model | Split | cm | cm_w | RMSE | R2 |
|---|---|---:|---:|---:|---:|
| v9 final | full-OOF diagnostic | 0.41409 | 0.41277 | 0.23656 | 0.01839 |
| v7.2 CAT-MAE-PL | base OOF | 0.40536 | 0.40399 | 0.23436 | 0.03654 |
| v10 strict stack | nested spatial | 0.40475 | 0.40292 | 0.23418 | 0.03805 |
| v10 stack | nested spatial | **0.40354** | **0.40163** | **0.23383** | **0.04095** |
| v10 stack | nested district | **0.40329** | **0.40141** | **0.23375** | **0.04156** |

The aggressive v10 stack is the best local model so far. The strict stack is
kept as a hedge because it excludes full-fit calibrated meta-features.

---

## v9 — Empirical interrogation of v8's drops + Ridge baseline (2026-06-02)

`src/improved_model_v9.py`. Single fixed seed (42), runnable end-to-end in
~25 minutes on an RTX 4050. Five trees (CAT-MAE / CAT-RMSE / CAT-Huber / XGB /
LGB) on hardcoded v6-tuned CAT params and reasonable XGB/LGB defaults — no
full Optuna re-run, since v8 owns that workstream. v9's job is to ask three
empirical questions v8 left answered by assertion.

### Headline

| Cut | OOF cm | OOF cm_w | RMSE | R² | std (pred) |
|---|---|---|---|---|---|
| Ridge baseline (transformed + scaled) | 0.41806 | **0.41708** | 0.23765 | 0.0097 | — |
| Best single tree (CAT-MAE) | 0.41614 | 0.41497 | 0.23712 | 0.0138 | 0.032 |
| Caruana blend (floor=0) | 0.41559 | 0.41456 | 0.23696 | 0.0151 | — |
| Caruana blend + full-fit isotonic | **0.41409** | **0.41277** | — | 0.0184 | — |
| Same, nested-isotonic (honest) | 0.41592 | 0.41452 | — | 0.0142 | — |

Optimism gap (full vs nested isotonic, AV-weighted): **−0.00175**. About one
fold-std's worth, consistent with v6/v7 findings.

Blend Caruana weights (no floor): `cat_mae 0.510, xgb 0.288, cat_rmse 0.087,
lgb 0.067, cat_huber 0.048`. CAT-MAE remains the strongest individual signal;
LGB and Huber survive as small diversifiers.

### Question 1 — Does keeping `flood_occurrence_current_event` and `inundation_area_sqm` actually help?

Both features are 100% populated in train AND test (0 nulls each side, verified).
v8 drops both on a "circularity" argument, but the target is a continuous severity
score, not the event indicator itself, and neither feature is train→test leakage.
Pre-test inspection: occurrence Yes-rate is 0.529 in train, 0.528 in test;
inundation Pearson r = −0.07 with the target. Counter to my initial hypothesis,
the features have a *weakly negative* relationship with target — not the strong
positive that would obviously rescue R².

Ablation under district GroupKFold (5 folds, CAT-MAE single seed):

| Config | n features | cm_w_mean | Δ vs A | cm_w_std | R² mean | RMSE mean |
|---|---:|---:|---:|---:|---:|---:|
| A: baseline (v8's drops) | 82 | 0.41526 | — | 0.00534 | 0.0130 | 0.23725 |
| B: + occ + inund | 85 | 0.41429 | −0.00098 | 0.00549 | 0.0151 | 0.23700 |
| C: + occ + inund + rainfall clip | 85 | 0.41370 | **−0.00156** | 0.00526 | 0.0161 | 0.23688 |
| D: rainfall clip only | 82 | 0.41589 | +0.00063 | 0.00542 | 0.0115 | 0.23743 |

**Acceptance rule** (set in the brief): improvement > fold-to-fold std of the
baseline. Threshold = −0.00534. All three deltas are smaller than that, so
**none pass strict acceptance**. The winning ablation is A. But the direction is
consistently positive for the new features (B and C both improve; the
combined-best C improves by ~30% of the fold std). Reading: the features carry
weak real signal that's swamped by inter-fold noise at this dataset size; the
"circularity drop" in v8 is not demonstrably correct, just not demonstrably
costly. Final v9 honors the rule and ships config A.

### Question 2 — Does clipping `rainfall_7d_mm` at 0 help?

Train has 103 negative values (min −49.2) and 820 nulls; test has 0 of each.
Pure data-quality fix candidate. Result above:

- D (clip only) **hurts** by +0.00063 cm_w.
- C (clip + occ + inund) is the best overall, beating B (no clip) by 0.00058
  cm_w — so clip is a positive when paired with the new features.

Interpretation: CatBoost handles negatives and missing values losslessly, and
the negative-value rows carry their own signal that clipping destroys. The
clip is *only* useful when there's enough other signal (occ + inund) to absorb
the small distributional realignment with test. As an isolated change it's a
small regression. v9 does not clip.

### Question 3 — Group vs random split: how leaky is the easier CV?

Same configs under target-stratified KFold (5 folds, qcut bins of 5):

| Config | district group cm_w | target-strat cm_w | gap |
|---|---:|---:|---:|
| A | 0.41526 | 0.40720 | **0.00806** |
| B | 0.41429 | 0.40631 | 0.00798 |
| C | 0.41370 | 0.40665 | 0.00705 |
| D | 0.41589 | 0.40672 | 0.00917 |

Stratified CV is **uniformly ~0.008 cm_w more optimistic** than district group.
That's larger than the fold-to-fold std (0.005) and larger than every feature
delta measured. Translation: random / stratified-target splits are leaking
spatial structure, and any v8 number measured under KMeans(20) group CV (which
splits at a finer-than-district grain) is sitting between the two — closer to
optimistic than honest. Local CV-to-LB optimism should be assumed at the
0.003–0.008 cm_w scale, not the rounding-error scale.

### Question 4 — How much does the tree stack buy over a regularised linear?

First Ridge baseline added to this project. Transformed + scaled features
(`*_log1p`, `*_yeojohnson`, `*_qmap`, raw lat/lon/indices), median imputation,
α=2.0:

- Ridge OOF: cm_w_mean = 0.41708, R² = 0.0097, RMSE = 0.23765.
- v9 blend + isotonic: cm_w = 0.41277, R² = 0.0184.

Trees + blend + isotonic beat Ridge by **0.0043 cm_w**. That's the entire
return on the tree stack and all the engineered features over a one-line
linear baseline. Useful sanity check: the trees do beat linear, but not by
a wide margin in this synthetic-data regime.

### Top features (CAT-MAE fold-0 SHAP, see `artifacts_v9/shap_summary.png`)

1. `rainfall_7d_mm_district_rank`  (within-district percentile, hazard)
2. `district_te`                    (per-fold target encoding, exposure proxy)
3. `rel_distance_to_river_m`        (hazard, district-normalised)
4. `distance_to_river_m`            (hazard, raw)
5. `terrain_roughness_index`        (hazard)
6. `extreme_weather_index`          (hazard)
7. `ndwi`                            (hazard)
8. `rel_infrastructure_score`        (vulnerability)
9. `road_quality`                    (vulnerability)
10. `seasonal_index`                 (hazard)

Mix of hazard / exposure / vulnerability, as expected for a severity target.
No ID-like or provenance feature near the top. No single feature dominates —
top SHAP magnitude is 0.010, an order of magnitude smaller than what a
dominant ID column would produce on this scale of target.

### Why v9's number is more trustworthy under THIS metric, not just lower error

The competition metric is `(MAE+RMSE)/2 × (1 + max(0, 1−R²))`. v1–v8 lived
with R² ≈ 0.01–0.04, so the multiplier dominates and "minimising RMSE" doesn't
guarantee a lower score. v9 makes three concrete adjustments aligned with the
metric, not with RMSE: **(a)** model selection and Caruana blending optimise
the AV-weighted competition metric (carrying v7.1/v8's adversarial-validation
weighting that approximates LB); **(b)** isotonic calibration is fit against
the metric on full OOF and reported alongside a nested-spatial-CV honest
score, so we know the calibration optimism (−0.00175 cm_w) before submitting;
**(c)** the headline metric is reported on **district** GroupKFold — the
hardest of the three CV strategies — and the stratified-vs-group gap is
quantified (0.008 cm_w) so the LB expectation accounts for the leakage in
softer splits. The submitted prediction has std 0.046 (target std 0.239), so
the R² ceiling is still the bottleneck — but every choice that affects R² is
now made under a metric-aware selection rule rather than an RMSE proxy.

### Comparison to v7 / v7.2 / v8

| Model | CV strategy | OOF cm | LB |
|---|---|---|---|
| v7    | KMeans-20 group | 0.40826 | 0.38332 |
| v7.2  | KMeans-20 group + PL | 0.40507 | pending |
| v8    | KMeans-20 group + Optuna | (Optuna still running, no OOF yet) | n/a |
| v9    | district GroupKFold + isotonic | 0.41409 (cm) / 0.41452 (nested cm_w) | pending |

v9's raw number looks higher than v7.2's, but the CV is **harder** (district
groups are larger and fully separated administrative units; KMeans-20 lets
adjacent locations into both sides of a split). The 0.008 stratified-vs-group
gap above quantifies the optimism KMeans-20 has been carrying. So v9 is not
beating v7.2 in absolute OOF, but it is reporting honestly under a tougher
CV, and v9's pipeline is the one that exposes that gap. To make a direct
v9-vs-v8 comparison the v8 pipeline would need to be (i) finished and
(ii) re-run under district CV — that's the next experiment.

### Submissions

- `submissions/v9_main.csv` — Caruana blend + isotonic on config A.
  Predictions clipped to [0,1]. Mean 0.472, std 0.046, range [0.33, 0.73].
- `submissions/v9_safe.csv` — 70% v9_main + 30% v6 isotonic. Hedge.

### Deliverables checklist

- `src/improved_model_v9.py` — runnable end-to-end, fixed seed 42. ✓
- `artifacts_v9/` — OOF + test arrays per model, blend weights, ablation
  JSON, SHAP CSV + plot, full run log. ✓
- `models/v9_cat_mae_fold{0..4}.cbm` + `models/v9_bundle.joblib`. ✓
- `submissions/v9_main.csv`, `submissions/v9_safe.csv`. ✓
- IMPROVEMENTS.md (this section). ✓

### What's worth trying next

- Re-run v9 with `include_occurrence_inundation=True, clip_rainfall_negatives=True`
  (config C) and produce a third submission. The −0.00156 cm_w delta is below
  noise but consistently positive; a private-LB hedge over A and C may be
  worth the cost.
- Re-fit the AV classifier with the new features included to see whether
  occurrence/inundation themselves shift train→test (i.e., does their inclusion
  raise the AV AUC above 0.655?).
- Run v8 to completion under district GroupKFold (not KMeans-20) so the
  Optuna-tuned hyperparameter benefit can be measured against v9 on an
  apples-to-apples CV.

---

## v12 — Optuna XGB + DL + target sweep + noise-pruned features (2026-06-04)

`src/improved_model_v12.py` and friends (`tune_xgb_v12.py`, `v12_mlp_tabnet.py`,
`v12_stack.py`, `v12_blend.py`, `v12_noise_prune.py`, `v12_common.py`).

User-specified additions on top of v11: (1) Optuna-tuned XGBoost, (2) MLP +
TabNet deep learning, (3) target transformation sweep {logit, sqrt, rank} with
per-model OOF selection, (4) AV-weighted training without row drops,
(5) noise-floor feature pruning. All ran on the v11 synth-only training set
(20,084 rows) under district GroupKFold(5).

### Noise-floor prune
Inject 5 N(0,1) random columns + 1 permuted-y column. Quick CAT-MAE (depth 5,
600 iters) on fold 0 ranks features by SHAP-style importance. Threshold =
`min(noise importances)` (strict noise-floor: a feature must beat every
random column). Domain safelist over `[district, lat, long, raw weather,
infrastructure, KMeans/DBSCAN clusters, TE columns]` because GroupKFold-by-district
systematically under-credits district-correlated features in a single-fold fit.

Result: **53 of 93 features kept.** Dropped: 12 `_missing` flags (redundant
with raw nulls in tree models), weak pairwise interactions (`rain_x_flood_count`,
`infra_x_evac`, `risk_density`), elevation binary thresholds (`elev_lt_2m`,
`elev_lt_5m`, `low_elevation_flag`), river binary thresholds (`river_lt_100m`,
`river_lt_250m`, `river_lt_1000m`). Trees can re-derive these splits from the
continuous source columns.

Sensitivity: threshold = `max(noise)` would have kept only 36 features and
dropped real signal (`compound_flood_risk`, `rel_rainfall_7d_mm`). Threshold =
`median(noise)` kept only 31 and dropped lat/long/district. `min(noise)` plus
the safelist was the only setting that retained the v11 core.

### XGBoost Optuna tuning
60 trials, GroupKFold(3) by district, objective = `cm` on raw-scale predictions
(target transform inverted before scoring). Pre-pass picks the best transform
on a single fold; sqrt won by 0.0005 over logit.

Best params: `lr=0.026, max_depth=8, min_child_weight=7.7, gamma=0.37,
subsample=0.70, colsample_bytree=0.65, colsample_bylevel=0.62, reg_alpha=0.002,
reg_lambda=2.54, n_estimators=1800`. Best Optuna CV cm = 0.43173 (3-fold scale,
not directly comparable to the 5-fold sweep number below).

### 5 models × 3 transforms × 5 folds sweep
All AV-weighted in training loss (not just in metric like v11). Unweighted
early-stopping val (per plan-agent gotcha: don't overfit AV distribution at ES).

| Model | Best transform | OOF cm_w (5-fold) | vs worst transform |
|---|---|---:|---|
| cat_mae | logit | 0.41468 | sqrt 0.41536 (Δ 0.001) |
| cat_rmse | rank | 0.41717 | sqrt 0.42951 (Δ 0.012) |
| xgb_opt | rank | 0.41678 | sqrt 0.43027 (Δ 0.014) |
| mlp | rank | 0.41499 | sqrt 0.44240 (Δ 0.027) |
| tabnet | rank | 0.41875 | sqrt 0.44650 (Δ 0.028) |

**4 of 5 models picked `rank`.** Rank-transformed targets distribute the
model's output evenly across [0,1], which attacks the R² ceiling that capped
v6–v11 at ~0.02–0.03. CAT-MAE narrowly prefers logit because MAE loss already
handles tail compression.

### NNLS stacker + weight-stability filter
Spatial KMeans GroupKFold(5), nonneg Ridge per fold, sample-weighted by AV.
Bases offered to the stacker: v12 (5 best-transform OOFs) + v11 (4 base OOFs)
+ v7.2 (2 PL OOFs) = 11 candidates total.

Stability filter dropped any base with `std/mean > 0.5` across the 5 stacker
folds. Survivors:

| Base | Mean weight | std/mean |
|---|---:|---:|
| **v72_cat_mae_pl** | **0.990** | 0.011 |
| v12_cat_mae | 0.020 | 0.553 |
| v12_tabnet | 0.001 | 2.000 |
| (8 others dropped) | 0.000 | inf |

v7.2 CAT-MAE-PL dominates with 99% weight; v12 contributes a 2% CAT-MAE nudge.
NNLS zeroed every v11 base and 3 of 5 v12 bases.

### v12 OOF (post-isotonic, full-fit)
- cm = 0.40407, cm_w = 0.40242, R² = 0.0404
- Nested-iso optimism gap: −0.00160 (well-calibrated)
- vs v11_stack (0.40089) → v12 OOF was 0.0015 *worse* locally

### Submission results
| File | OOF cm_w | Public LB | vs prior best |
|---|---:|---:|---:|
| `v12_dl_only.csv` | 0.41441 | 0.39003 | +0.00744 (worse) |
| `v12_safe.csv` (70/20/10 v6+v12+v11_strict) | — | 0.38246 | −0.00013 vs option_f |
| **`v12_main.csv`** (NNLS stack → isotonic) | **0.40242** | **0.38209** | **−0.00050 vs option_f, −0.00123 vs v6 anchor** |

### Why v12_main beat option_f despite the "v7.2-dominated" stack
The stacker weights looked like "v7.2 ≈ 99%, tiny v12 nudges." On the surface
this should ≈ v7.2_aggressive (0.38338 LB). The −0.00130 LB improvement over
v7.2 comes from three places:

1. **Full-fit isotonic on the combined OOF**, not on v7.2 alone. Even small
   additions from v12_cat_mae and v12_tabnet shift the OOF distribution
   enough that the isotonic mapping recalibrates better. The optimism gap of
   −0.00160 confirms this is genuine and not OOF-overfit.
2. **The 2% v12_cat_mae nudge is signed and consistent.** v12_cat_mae was
   trained on a different feature subset (53 pruned), under AV-weighted loss
   (v7.2 used AV weights only in the metric, not the training loss), and with
   logit-transformed targets. That 2% is orthogonal enough to v7.2 that it
   nudges predictions where v7.2 is most uncertain.
3. **NNLS regularizes implicitly.** Unlike Caruana with greedy selection, NNLS
   gives a single sparse weighting. Per-fold averaging across 5 stacker folds
   smooths fold-specific overfitting. Combined with the spatial-CV outer loop,
   the per-fold coefficients are remarkably stable for v72_cat_mae_pl (std/mean
   = 0.011).

### Lessons from v12

10. **Heavy stacks (v11) overfit OOF; sparse stacks (v12) generalize.**
    v11_stack: OOF cm_w 0.40089 (best) → LB 0.38598 (worst of serious subs).
    v12_main: OOF cm_w 0.40242 (worse) → LB 0.38209 (best). The CV-LB gap is
    larger than any feature/model intervention we measured. Stack sparsity is
    a leverage point.

11. **`rank` transform is the strongest default on this metric/dataset.** Four
    of five v12 models picked rank. The custom metric `(MAE+RMSE)/2 × (1 +
    max(0, 1−R²))` rewards spread (R²) and rank-transformed targets distribute
    output evenly across [0,1], directly attacking the R² ceiling.

12. **DL contributes indirectly even at near-zero stacker weight.** MLP and
    TabNet got 0% and 0.1% weight respectively, but their presence in the OOF
    feature matrix shifted the NNLS solution. Without them, the stack would
    have collapsed to "100% v7.2_cat_mae_pl" with no v12_cat_mae kept. The 2%
    v12_cat_mae weight was earned partly because the DL models gave NNLS more
    feature-space coverage to find a tiny orthogonal direction.

13. **Don't trust the stability filter to predict LB ordering.** Filter
    dropped 8 of 11 bases for "unstable weights" — yet v12_main beat the OOF
    leader v11_stack on LB by −0.00389. A sparse stack on a heavy anchor +
    isotonic recalibration generalizes better than a "richer" stack.

14. **Optuna XGB tuning was a wasted optimization in isolation but useful as a
    stack input.** xgb_opt got zero stacker weight, yet running the sweep
    produced `best_xgb_params_v12.json` and contributed to NNLS's
    feature-space coverage (lesson 12). Not a regret.

### Deliverables checklist

- `src/v12_common.py` — target transforms (logit/sqrt/rank) + fwd/inv + paths ✓
- `src/v12_noise_prune.py` — random-feature injection + min-noise threshold + domain safelist ✓
- `src/tune_xgb_v12.py` — Optuna 60-trial XGB on pruned features ✓
- `src/v12_mlp_tabnet.py` — MLP 3-seed bag + TabNet, AV-weighted loss ✓
- `src/improved_model_v12.py` — 5 × 3 × 5 sweep, OOF per (model, transform) ✓
- `src/v12_stack.py` — NNLS stacker with stability filter + isotonic ✓
- `src/v12_blend.py` — v12_safe (70/20/10) + v12_dl_only diagnostic ✓
- `data/processed/artifacts/artifacts_v12/` — 15 OOF + 15 tst arrays, metrics.json,
  best_transform_per_model.json, noise_floor_features.json, best_xgb_params_v12.json,
  stack_metrics.json ✓
- `submissions/v12_main.csv`, `v12_safe.csv`, `v12_dl_only.csv` ✓

### What's worth trying next (remaining 2 days)

- **`v12_main + v6 anchor at 90/10`** — light v6 stabilization. If v12_main
  overfits public LB, this gains private-LB robustness. Cheap to build.
- **`v12_main + option_f at 50/50`** — averaging the two best subs. Different
  generation lineages (NNLS stack vs heavy v6 anchor), so the average may
  hedge fold-specific overfitting in either direction.
- **Rerun v12 stack without the stability filter** — keep all 11 bases. The
  filter dropped 8 bases including v11 diversity; a denser stack with isotonic
  recalibration might find more signal at the cost of a higher optimism gap.
  One experiment.
- **Second pass of v12 with no noise-pruning** — keep all 93 features. The
  pruning dropped 40 features; some may have helped DL models that benefit
  from feature-space richness even when individual columns look like noise.
- **Final pick for private LB** — Kaggle takes 2 final-submission selections.
  Current best public is v12_main (0.38209). Second pick should be a hedge
  with low correlation to v12_main — option_f (0.38259, very different
  composition) is the natural insurance against v12_main turning out to be
  public-LB-specific.
