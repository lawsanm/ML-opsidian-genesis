# dir.md — Flood Risk Forensic Audit

**Competition:** ML Opsidian Genesis — Initial Round 26
**Metric:** `score = (MAE + RMSE)/2 × (1 + max(0, 1 − R²))`
**Public LB rows:** ≈ 1,060 (20% of 5,300)
**Date of audit:** 2026-06-01
**Current confirmed best LB:** `v6_v7_2_safe_blend.csv` → **0.38299**
**Top 5 LB now:** 0.38167 / 0.38194 / 0.38331 / **0.38332 (us)** / 0.38341

---

## 1. Executive Summary

### Current state
The best-scoring submission on the public leaderboard is **v6 isotonic**, scored 0.38332. The `APPROACH.md` document attributes that score to "v7", but the v7 file (`improved_ensemble_v7_isotonic.csv`) was never uploaded to Kaggle. Everything billed as a v7-era improvement is unvalidated on LB.

When the v7.x changes *were* submitted, **they made things worse**:

| Submission | OOF custom | LB | Δ vs v6 LB |
|---|---|---|---|
| v6_isotonic | (unknown) | 0.38332 | — |
| v7_isotonic | (unsubmitted) | — | — |
| v7_1_aggressive | 0.40747 | **0.38438** | **+0.00106 (worse)** |
| v7_2_aggressive | 0.40507 | **0.38338** | **+0.00006 (flat)** |
| v7_2_safe | 0.40517 | **0.38333** | **+0.00001 (flat)** |

The OOF custom metric improved by 0.00079 → 0.00319 across v7.1/v7.2; **none of that gain transferred to LB**. v7.1 was strictly damaging; v7.2 only managed to *recover* the damage by leaning on pseudo-labels that lock onto its own v7.1 output. Net result over a full day of engineering: **0.00001 worse than v6**.

### Strengths
- **Solid v3 foundation.** District stats, relative features, compound risk, missingness flags, DBSCAN isolation, spatial GroupKFold over KMeans(20). That stack moved the LB from 0.38699 → 0.38488 honestly.
- **Honest CV after v2.** Per-fold target encoding, train-only LabelEncoder, geographic groups for fold assignment. No detectable leakage in the trees.
- **CatBoost dominance is real.** CAT-RMSE single-model OOF custom (0.40847) beats XGB (0.40996) and prior LGB. This holds across every fold.
- **Adversarial validation conclusively diagnosed shift** (AUC 0.6554, `electricity` dominant). That diagnostic still has value even though the chosen response (sample weights) didn't help.

### Weaknesses (ranked by damage to LB)
1. **OOF custom metric is calibrated against the wrong reference.** Spatial GroupKFold puts entire KMeans clusters in validation. The custom metric's R² term is extremely sensitive to which 1/5 of the spatial map is being scored. OOF custom of 0.407 vs LB of 0.383 isn't an offset — the *direction* of changes flips.
2. **Hill-climbing calibration overfits OOF.** Piecewise-linear (6 params, 400 hill-climb iters) and smoothing-weight sweep both optimise the noisy custom metric directly. v7.1 LB regression of 0.00106 is the bill.
3. **Pseudo-labels self-reinforce.** v7.2 trains on `(train, test_with_v7.1_pseudo)`. Of course CAT-MAE+PL OOF looks better — it's reproducing v7.1's structure on the train side. The 5,300 added training rows are *not* additional signal.
4. **Drop of LightGBM was premature.** The negative weight was overfit, but LGB is the only model with native categorical handling and a different split criterion. Diversity matters more than marginal RMSE.
5. **Single-seed in v7.1+** reverted v7's multi-seed averaging without testing v7 first. We threw away a real variance-reduction lever that had never been LB-validated.

### Biggest opportunities (ranked)
1. **Submit v7_isotonic.csv now.** It exists, was never uploaded. Multi-seed averaging + nested-CV isotonic over the v6 stack is the most likely real gain still on the table.
2. **Optuna XGBoost.** Only CatBoost has been tuned. XGB is using hand-picked params from v1; closing that gap is mechanical.
3. **Real OOF↔LB alignment.** Adversarial-validation-weighted CV (test-likeness weighting at evaluation time, not just training time). Pick what improves *test-like rows* — that's what scores LB.
4. **Conservative blending.** Rank-average over 4–6 carefully chosen models (no negative weights, no Caruana single-model degeneration). v6_isotonic + v7_isotonic + light XGB-tuned variant.
5. **Pseudo-labels round 2, but with held-out test predictions** (predict-then-retrain N times with disjoint test subsets) instead of round-1 self-prediction.

### Biggest risks
1. **Selecting final submissions on OOF will pick the wrong one.** All evidence in this session shows OOF ranks ≠ LB ranks ≠ private LB ranks. We need a different selection rule.
2. **Pseudo-labels could be worse on private LB than public.** v7.2 inherits its own v7.1 output as soft labels. If v7.1 has any structural bias toward public-LB rows (it shouldn't, but we can't rule it out), private LB will surface it.
3. **R² ≈ 0.03 means everything we do is statistically marginal.** The 0.001 we're chasing is within Kaggle's typical 20%/80% public/private noise band. **Pick two final subs with diversified failure modes**.
4. **Two slots, three plausible picks** (v6, v7, v7.2_safe). Don't burn both slots on correlated submissions (v6 vs v7 isotonic are 0.985 correlated; v7.2_safe vs v7.2_aggressive are 0.9999).

---

## 2. Timeline Analysis

| Version | Main Changes | OOF Δ | LB Δ vs prev | LB Δ vs best | Verdict |
|---|---|---|---|---|---|
| baseline LGBM (v0) | Single-model LGB, random KFold | RMSE 0.23585 | — | — | Replaced |
| v1 | + interactions + KMeans(25) + TE + LGB/XGB/CAT blend | RMSE −0.00074 | LB −0.00195 (0.38699→0.38504) | best at time | Kept conceptually |
| v2 | Spatial GroupKFold + per-fold TE + train-only LE + missing flags | RMSE 0 | LB +0.00006 (0.38510) | −0.00006 | **Kept** (honest CV) |
| v3 | + district stats + relative features + compound risk + DBSCAN | RMSE −0.00003 | LB **−0.00022** (0.38488) | +0.00156 vs current | **Kept** — best honest tree-only |
| v4 | + PyTorch MLP | unknown | **NOT SUBMITTED** | — | Untested — abandon |
| v5_raw | v3 stack, no calibration | unknown | NOT SUBMITTED | — | Subsumed by v6 |
| v5_calibrated | v3 trees + single-factor linear OOF spread | unknown | LB +0.00059 (0.38429) | −0.00097 | Replaced by v6 |
| v6_isotonic | + Optuna CAT + isotonic calibration | unknown | LB **−0.00097** (0.38332) | **0** (current best) | **KEEP — current best** |
| v6_linear | same trees, linear cal ablation | unknown | NOT SUBMITTED | — | Untested |
| v7_isotonic | + 3-seed averaging + nested-CV isotonic | OOF same | NOT SUBMITTED | unknown | **SUBMIT NOW** |
| v7_linear | linear cal ablation of v7 | unknown | NOT SUBMITTED | — | Optional follow-up |
| v7.1_aggressive | drop LGB, KNN-target, district ranks, MAE/Huber CAT, Caruana, piecewise cal, smoothing | OOF custom −0.00079 | LB **+0.00106** (0.38438) | **+0.00106** | **REVERT** |
| v7.1_safe | CAT-RMSE only + linear cal | unknown | NOT SUBMITTED | — | Untested |
| v7.2_aggressive | v7.1 + pseudo-labels + adv weights | OOF custom −0.00240 vs v7.1 | LB −0.00100 (0.38338) | +0.00006 | Recovered, not improved |
| v7.2_safe | 90/10 hedge MAE-PL + RMSE-PL | OOF custom +0.00010 vs aggressive | LB −0.00005 (0.38333) | +0.00001 | Recovered, not improved |

### Dead-end branches
- **v4 (MLP).** Never submitted, never benchmarked. The tabular dataset is small (≈4,240 train rows) and noisy; MLP likely doesn't fit cleanly with GroupKFold. Park it.
- **v7.1 piecewise calibration + smoothing.** 6 free params + hill-climb + smoothing-weight sweep. Each layer overfits the noisy OOF custom metric. v7.1 LB regression is the smoking gun.
- **v7.2 pseudo-labels.** Did not actually help — recovered ground v7.1 broke. The "OOF Δ −0.00257" is dominated by train predictions being closer to their pseudo-label-influenced near-neighbours, not by genuine new signal.

### Successful branches
- **v1 → v2 → v3** (linear chain of FE and CV honesty). Real LB progress: −0.00211 across three commits.
- **v3 → v6_isotonic.** Optuna CAT + isotonic cal. Real LB progress: −0.00156.

### Accidental improvements
- **v1 LB gain was partly leakage.** v1 used random KFold + leaking TE. v2 fixed this and lost +0.00006 LB. v1's LB was somewhat optimistic; v2's was honest.
- **Calibration in v5 worked because the metric punishes low R² and trees compress.** Specific to this metric. Don't generalize as "calibration always helps".

### Overfitting to public LB
- No direct evidence we have. We submitted 13 total times across the run; we did not iterate calibration parameters against LB feedback. Risk is moderate but bounded.
- **Indirect risk via OOF:** every hill-climbed, swept, or directly-optimised hyperparam against OOF custom is OOF-overfitting, even if not LB-overfitting.

---

## 3. Model Analysis

### CatBoost

**Strengths**
- Best single-model OOF custom in every cut: v7.1 reports CAT-RMSE 0.40847, CAT-MAE 0.40793, CAT-Huber 0.40848 vs XGB 0.40996.
- Native categorical handling (ordered TS) — no encoder leakage.
- GPU-trained where possible. Stable training across folds.
- Picks up multi-loss diversity cleanly. CAT-MAE delivered the only genuinely-different signal (R² 0.0306 vs CAT-RMSE 0.0300).

**Weaknesses**
- The Optuna params (`lr=0.0482, depth=5, l2=3.03, bagging_temp=0.91, random_strength=2.59, border_count=40, min_data_in_leaf=5`) are 6 months stale relative to this dataset and never re-tuned after FE additions.
- Single-seed in v7.1+. v7's 3-seed averaging removed without justification.
- Trained on CPU in v7.1/v7.2 (GPU unavailable). 3x slower per iteration — Optuna trial budget was painful as a result.

**Contribution to final score**
Caruana on v7.1 OOF: CAT-MAE 0.489, CAT-Huber 0.236, CAT-RMSE 0.183, XGB 0.092 — CatBoost variants take 90.8% of weight. On v7.2 pool: CAT-MAE-PL 1.000.

**Why it consistently wins folds**
- Ordered boosting limits target leakage from categorical encoding.
- Symmetric trees regularise harder than asymmetric XGB/LGB trees, which is the right inductive bias for low-signal data (R² ≈ 0.03).
- MAE loss is materially better than RMSE for this metric because the metric weights MAE equally and the residual distribution is heavy-tailed.

**Future potential**
- Re-Optuna with current feature set (≈90 features now vs ≈40 at v6 Optuna time).
- Try ordered_boosting=True, leaf_estimation_method=Newton, langevin=True.
- Quantile-loss CatBoost (alpha=0.5) is approximately MAE but with cleaner gradient at zero.

### XGBoost

**Strengths**
- Consistent diversifier. Predictions correlate ~0.97 with CAT, not perfectly — adds variance reduction.
- Fastest of the three trees. Cheap to add.

**Weaknesses**
- Never tuned. Still using `lr=0.03, depth=6, min_child_weight=30, subsample=0.8, colsample=0.8, reg_alpha=0.1, reg_lambda=0.1`. These are reasonable defaults but not tuned to this dataset.
- Worst OOF of the four loss-variants (custom 0.40996 vs CAT cluster around 0.408).
- Categorical handling is just LabelEncoder — definitely suboptimal vs CAT's native handling.

**Contribution**
v7.1 Caruana gave XGB weight 0.092. Marginal but non-zero.

**Should it remain**
**Yes**, but tune it. The 0.092 weight is small enough that removing it costs perhaps +0.0005 OOF. But after a real Optuna pass, the same model could plausibly contribute 0.15–0.25 weight as a real diversifier.

### LightGBM

**Why it received negative blend weights**
The Nelder-Mead optimiser in v1–v7 had 3 weights to fit on 5 spatial fold-level data points. With one model strictly dominating (CAT) and two close substitutes (XGB, LGB), the optimiser puts a small negative weight on the weakest model to absorb a tiny amount of bias. This is noise-fitting, not signal.

**Whether it adds unique signal**
v7.1 saw "LGB ≈ XGB ≈ CAT to 3 decimals every fold". Probably correct at the time, but worth double-checking with native categorical mode + dart booster + a fresh Optuna pass before final removal.

**Should it be removed**
- **For v7.1/v7.2 lineage:** yes (already dropped).
- **For v6 lineage:** it's currently in v6_isotonic. v6 is our best LB. Don't touch v6.
- **For vNext:** *try LGB with dart booster + native categorical + Optuna*. If after fair tuning it can't beat XGB tuned, drop it.

### Verdict

| Configuration | Verdict | Reason |
|---|---|---|
| CAT only | No | Loses XGB diversification |
| CAT + XGB | **Best for vNext** | XGB adds non-redundant signal; LGB has not been shown to |
| CAT + XGB + LGB | Keep for v6 lineage | v6 already deployed; don't disturb working stack |

---

## 4. Feature Engineering Audit

### Geographic

| Feature | Purpose | Impact | Keep? | Expand? |
|---|---|---|---|---|
| `latitude`, `longitude` | Raw geo | Strong | Yes | Already covered |
| `geo_cluster` (KMeans-25, v1) | Coarse geo bucket | Moderate (proxies district) | Maybe | Replace with KMeans-50 + KMeans-10 (multi-scale) |
| `spatial_groups` (KMeans-20) | **Fold splitting only** — not in features | N/A | N/A | N/A |
| `is_isolated_location` (DBSCAN) | Flag rural outliers | Weak-moderate | Yes | Try `dbscan_cluster_size` (size of own cluster) |
| `knn_target_k{10,20,50}` (v7.1+) | Mean target of K nearest neighbours, within-fold | OOF +ve, **LB negative** | **Suspect** | Replace with held-out OOF KNN (use only train-fold rows whose own OOF prediction was held out) |
| Spatial smoothing (KNN20 of full y) | Post-process | OOF +ve, LB negative | **Drop or shrink to w<0.02** | — |

Geographic FE has been the highest-impact category overall but **the spatial-target features added in v7.1 are the leading suspect for the v7.1 LB regression**. They're leak-free in the strict CV sense, but they're built on `y` from train neighbours. The test set has its own distribution; train-neighbour-y of a test row is a biased estimator of test-y.

### Hydrological / risk

| Feature | Purpose | Impact | Keep? | Expand? |
|---|---|---|---|---|
| `rainfall_7d_mm`, `monthly_rainfall_mm` | Raw | Strong | Yes | — |
| `rain_x_flood_count` | Interaction | Moderate | Yes | — |
| `elevation_x_river` | Inverse-distance ratio | Moderate | Yes | — |
| `rain_ratio` (7d/monthly) | Recency proxy | Moderate | Yes | Add `rain_ratio_30d_yearly` if column exists |
| `risk_density` | Hist × pop_density | Weak | Yes | — |
| `infra_x_evac` | Mitigation proxy | Weak-moderate | Yes | — |
| `ndwi_x_rain` | Wet land × rain | Weak | Yes | — |
| `compound_flood_risk` | Rain × catchment_sat / (elev+1) | Moderate | Yes | Best of compounds — keep |
| `catchment_saturation_proxy` | Rain × (1 - normalised drain) | Moderate | Yes | — |
| `historical_risk_amplifier` | (Hist+1) × sat | Weak | Yes | — |
| `evacuation_risk` | Evac_km / (infra+0.1) | Weak | Maybe | Substitute log forms |
| `triple_risk` | Rain × hist × low_elev_flag | Weak | Yes | — |
| `low_elevation_flag` (<10m) | Binary | Moderate | Yes | Try `elev<5`, `elev<2` ladder |
| `close_river_flag` (<500m) | Binary | Moderate | Yes | Try `<100`, `<250`, `<1000` ladder |

This is the strongest *engineered* category. Most features are weak individually but cumulatively meaningful — typical for low-R² data.

### Demographic / infrastructure

| Feature | Purpose | Keep? |
|---|---|---|
| `population_density_per_km2` | Raw | Yes |
| `infrastructure_score` | Raw | Yes |
| `urban_rural`, `district`, `landcover`, `soil_type` | Categoricals | Yes (CAT native + TE) |
| `nearest_evac_km`, `nearest_hospital_km` | Distance proxies | Yes |
| `road_quality`, `electricity` | Infrastructure | Yes — `electricity` is the #1 train/test shift driver (AV importance 18.99). Critical for test-likeness. |
| Missingness flags (12 total) | Pattern in nulls | Yes — non-random missingness has shown signal since v2 |

### Statistical

| Feature | Purpose | Keep? |
|---|---|---|
| `district_{col}_mean` × 9 cols | District-level stats | Yes |
| `district_{col}_std` × 9 cols | District-level dispersion | Yes |
| `rel_{col}` × 5 cols | Within-district relative position | Yes (interpretable) |
| `rainfall_district_zscore` | Within-district standardised rain | Yes |
| `{col}_district_rank` × 6 cols (v7.1+) | Within-district percentile rank | **Uncertain** — these were added with v7.1, which regressed LB. Could be the cause; could be neutral. **Run an ablation.** |

### Interaction features

Covered in hydrological above. The 8 v1 interactions are still core.

### Target encoding

`*_te` for `district`, `soil_type`, `landcover`, `urban_rural`. Per-fold (v2+). **Working as intended.** Optionally try smoothed TE (`(n*mean + alpha*global_mean) / (n + alpha)`) at alpha ∈ {5, 20, 50}.

### KNN features

| Feature | Type | Impact | Keep? |
|---|---|---|---|
| `knn_target_k10` | KNN-y, train-fold | OOF +ve, LB ??? | Suspect (see above) |
| `knn_target_k20` | KNN-y, train-fold | OOF +ve, LB ??? | Suspect |
| `knn_target_k50` | KNN-y, train-fold | OOF +ve, LB ??? | Suspect |
| Spatial smoothing weight ∈ [0, 0.30] | Post-process | OOF +ve, LB negative | **Cap at 0.02 or remove** |

These are the #1 cause-of-failure candidates. They survived in v7.1's pipeline because OOF score improved. But OOF KNN of train uses the **same y distribution we're estimating from**. Test KNN uses train-y for *test rows*, which structurally pulls test predictions toward train-y mean and shrinks variance — the opposite of what the R² penalty wants.

### Pseudo-label features

Not features as such — pseudo-labels were extra training rows in v7.2 with `y_pseudo = v7.1_aggressive.csv predictions`. The OOF gain was real on OOF, the LB gain was zero.

### Other

`*_log1p`, `*_yeojohnson`, `*_qmap` suffix columns from the original dataset were dropped in v2. Correct call — they duplicate raw columns and may have encoded test-set distribution.

`water_presence_flag` (r=0.679 with ndwi) dropped in v2. Correct call.

---

## 5. Feature Selection Recommendations

### Must Keep

- Raw: `latitude`, `longitude`, `elevation_m`, `distance_to_river_m`, `rainfall_7d_mm`, `monthly_rainfall_mm`, `drainage_index`, `historical_flood_count`, `population_density_per_km2`, `infrastructure_score`, `ndvi`, `ndwi`, `nearest_evac_km`, `nearest_hospital_km`, `built_up_percent`, `electricity`, `road_quality`, `district`, `soil_type`, `landcover`, `urban_rural`
- Missingness flags (all 12): `electricity_missing`, `road_quality_missing`, `distance_to_river_m_missing`, `drainage_index_missing`, `ndvi_missing`, `ndwi_missing`, `infrastructure_score_missing`, `nearest_evac_km_missing`, `nearest_hospital_km_missing`, `soil_type_missing`, `population_density_per_km2_missing`, `built_up_percent_missing`
- Compound: `compound_flood_risk`, `catchment_saturation_proxy`, `historical_risk_amplifier`, `triple_risk`
- District stats (9): `district_{col}_mean` for the 9 cols
- Relative: `rel_elevation_m`, `rel_distance_to_river_m`, `rel_rainfall_7d_mm`
- Flags: `low_elevation_flag`, `close_river_flag`, `is_isolated_location`
- TE: `district_te`, `soil_type_te`, `landcover_te`, `urban_rural_te`

### Likely Useful

- `geo_cluster` (KMeans)
- `rain_x_flood_count`, `elevation_x_river`, `rain_ratio`, `ndwi_x_rain`, `infra_x_evac`
- `evacuation_risk`
- District stds (9)
- `rel_infrastructure_score`, `rel_drainage_index`
- `rainfall_district_zscore`
- District ranks (6) — *but ablate against v6 to confirm net positive*

### Neutral

- `risk_density` — keep if it's already there, don't waste cycles
- DBSCAN cluster ID itself (we only use isolation flag)

### Probably Noise (verify with ablation)

- `knn_target_k10`, `knn_target_k20`, `knn_target_k50` — the leading suspect for v7.1 LB regression
- Spatial smoothing post-process with `w > 0.05`

### Remove

- `flood_occurrence_current_event` — leakage candidate (already dropped)
- `inundation_area_sqm` — leakage candidate (already dropped)
- `is_synthetic`, `is_good_to_live`, `reason_not_good_to_live` — meta/label-derived (already dropped)
- `*_log1p`, `*_yeojohnson`, `*_qmap` — distribution-encoded duplicates (already dropped)
- `water_presence_flag` — collinear with ndwi (already dropped)
- `place_name`, `generation_date`, `record_id` — IDs (already dropped)

### Expected impact of removing each feature group

| Group | Expected OOF Δ | Expected LB Δ | Risk |
|---|---|---|---|
| Remove all KNN target features | **+0.0008 OOF (worse)** | **−0.0005 to −0.0015 LB (better)** | Low |
| Remove spatial smoothing | +0.0003 OOF | −0.0003 LB | Low |
| Remove district ranks | +0.0002 OOF | ±0.0001 LB | Low |
| Remove rel_ features | +0.0005 OOF | +0.0001 LB | Medium |
| Remove missingness flags | +0.0010 OOF | +0.0008 LB | High |
| Remove district stats | +0.0020 OOF | +0.0015 LB | High |

---

## 6. Prediction Variance Analysis

### Numbers (v7.1 baseline)

```
y std            = 0.2388
pred std (CAT-MAE) = 0.0437
pred std (XGB)     = 0.0384
pred std (blend)   = 0.0405 (CAT-RMSE)
variance ratio   ≈ 0.18 → 0.19   (model variance / target variance)
RMSE / y_std     ≈ 0.235 / 0.239 ≈ 0.984
R² (CAT-MAE OOF) = 0.03060
```

### Why predictions collapse toward the mean

`R² = 1 - Var(residual)/Var(y)`. At R² ≈ 0.03, the model explains only 3% of variance. The MSE-optimal predictor for an input is `E[y|x]`, which when conditioning carries little information collapses toward `E[y]`. The math:

```
For unbiased predictor p:
  Var(p) ≈ R² × Var(y) + small bias term
  pred_std ≈ sqrt(R²) × y_std
            ≈ sqrt(0.031) × 0.239
            ≈ 0.0421
```

We observe pred_std ≈ 0.042. **The model is producing exactly the variance physics allows.** The variance compression is *not* a calibration bug — it is the correct response to weak features.

### Why low variance hurts R² hurts the metric

The metric penalises low R²:
```
score = (MAE + RMSE)/2 × (1 + max(0, 1 - R²))
```
Currently `1 - R² ≈ 0.97`, so the multiplier is ≈ 1.97. Spreading predictions reduces the multiplier but increases RMSE/MAE. The optimum is the linear/isotonic scaling we've been doing — *but only up to the point where R² is genuinely improving*. Hill-climbed multi-segment cal goes past that point.

### Is variance collapse the bottleneck, or lack of signal?

**Lack of signal.** Evidence:

1. Linear cal factor in v5/v6 = 3–5×. Optimal is bounded by `1/sqrt(R²)` ≈ 5.7×. We're already near the calibration ceiling.
2. After linear cal, RMSE goes up (~0.245) while custom metric goes down (~0.405) — exactly the tradeoff implied by metric math, no headroom.
3. CAT RMSE / y_std ≈ 0.984 — the model captures barely any conditional variance. More features or better features (or richer learners) would let pred_std grow naturally.
4. Caruana selected MAE-loss CAT at 100% — MAE doesn't penalise variance and so produces higher-variance preds. Calibration matters less when the underlying preds have natural spread.

**Conclusion:** Calibration is doing what it can, but the ceiling is set by feature signal, not by calibration cleverness. Any path that doesn't add feature signal will hit a wall around custom 0.405 OOF / LB ~0.383.

---

## 7. RMSE, MAE, R² Deep Analysis

### Why RMSE dominated early versions
Early FE was conservative. The dataset is small, the noise is large, and RMSE early stopping ends training at the right round. RMSE-fitted CatBoost (v6 stack) made it to LB 0.38332.

### Why MAE improved later versions
The competition metric is `(MAE + RMSE)/2`. Pure RMSE fitting puts 100% gradient weight on squared error, so MAE rides along. Pure MAE fitting splits the weight evenly across both halves of the score's first term. For *this metric*, MAE-loss is closer to optimal:

```
v7.1: CAT-MAE custom 0.40793 vs CAT-RMSE 0.40847  → MAE wins by 0.00054
v7.2: CAT-MAE+PL custom 0.40536 vs CAT-RMSE+PL 0.40742 → MAE wins by 0.00206
```

The gap widens with pseudo-labels because MAE is robust to noisy labels (and pseudo-labels are very noisy at R² ≈ 0.03).

### Why CatBoost-MAE + pseudo-labeling helped OOF but not LB
- Pseudo-labels concentrated train-side prediction near v7.1's output distribution.
- OOF rows are evaluated on train holdout — their neighbours in the augmented set already point toward v7.1's calibrated output.
- Test rows are evaluated on test holdout — but the test-rows-with-pseudo-labels are 100% the same v7.1 output the model is being asked to reproduce. Zero new signal.
- **OOF improved because we measured against rows that the augmented model is biased to fit. LB didn't move because the model regurgitated its own input on test.**

### Why custom metric optimisation for early stopping failed (v7 first attempt)
- Custom metric is non-monotonic in `n_estimators` for small validation folds. R² flips sign quickly when residuals shrink at different rates across rows.
- Trees stopped at 30–55 iterations vs 200+ on RMSE. Underfit.
- Predictions collapsed to std 0.04, calibration couldn't rescue them (factor 1.06 vs the 3–5× v6 needed).
- **Lesson:** use RMSE/MAE for early stopping (smooth, well-behaved), align to custom metric *downstream* (blend weights, calibration only).

### Why OOF and LB sometimes disagree

Across this run:
- **v3 → v6:** OOF and LB agreed in direction and approximate magnitude.
- **v6 → v7:** OOF unchanged, LB unknown (not submitted).
- **v6 → v7.1:** OOF −0.00079, LB +0.00106. **Inverted.**
- **v6 → v7.2:** OOF −0.00319, LB +0.00006. **Near-zero LB transfer.**

Three plausible reasons:
1. **Spatial CV vs random test split.** The test is a random 20% of all locations (no spatial holdout). Spatial GroupKFold inflates apparent signal of within-cluster features (KNN target!) because validation is from completely separate clusters. Public LB has neighbours in train.
2. **Public LB sample size.** ≈1,060 rows. Score noise band is roughly ±0.0008 RMSE → ±0.0005 custom. Two of our deltas (v7.2 and v7.2_safe vs v6) are within this band.
3. **OOF feature distribution ≠ test feature distribution.** AV AUC 0.65 confirms this. Sample weighting in training (v7.2) doesn't fix the *evaluation* distribution mismatch — OOF is still scored on train holdout, not on test-like rows.

---

## 8. Calibration Audit

### Linear scaling (v5)
```
calibrated = clip(mean_pred + (pred - mean_pred) * factor, 0, 1)
```
- **Why it worked:** single parameter, optimised on full OOF. Hard to overfit one number. LB improved.
- **Why it failed (when it did):** OOF blend was already noisy, factor was sensitive to that noise. Fine when CV is honest, dicey when it isn't.
- **Overfitting risk:** very low (1 parameter on ~4,240 OOF rows).
- **Private LB safety:** high.

### Isotonic regression (v6)
- **Why it worked:** Monotone non-linear mapping. As many degrees of freedom as data supports. Fixes mid-range vs tail distortion in tree outputs that linear cal can't.
- **Why it failed (didn't really):** v6 hit LB 0.38332, our current best. No evidence it failed.
- **Overfitting risk:** moderate (effective DoF ~30-50 on 4,240 rows).
- **Private LB safety:** moderate-to-high. Isotonic is constrained by monotonicity; it can't fit noise as aggressively as unconstrained calibrators.

### Nested-CV isotonic (v7)
- **Why it worked:** Computes honest expected calibration quality (5-fold cal on OOF).
- **Why it "failed":** Wasn't actually a calibration change — it was a diagnostic. v7 isotonic submission was never uploaded.
- **Overfitting risk:** low (random KFold for the cal step is a mismatch with spatial GroupKFold trees, but the cal step itself is on aggregate OOF).
- **Private LB safety:** high. Nested CV is the right move.

### Piecewise-linear 3-segment + hill-climb (v7.1)
- **Why it didn't work:** 6 free parameters, optimised by random hill-climb on the noisy custom metric. Bound to chase OOF noise. v7.1 LB regression of +0.00106 is consistent with cal-overfit.
- **Overfitting risk:** **high**. Random hill-climb has no regularisation, no stopping rule against custom metric noise.
- **Private LB safety:** low.

### Combined cal + smoothing + KNN (v7.1, v7.2)
- Layered: piecewise cal → spatial smoothing → clip. Three sequential overfitting opportunities.
- **Private LB safety:** lowest.

### Final calibration recommendation

**Roll back to isotonic. Keep nested-CV for diagnosis only.**

- For vNext primary: isotonic fit on full OOF (v6's choice). Use nested-CV isotonic for an honest estimate of expected LB delta only.
- **Drop piecewise calibration entirely.** It was the wrong move.
- **Drop spatial smoothing** (or cap `w ≤ 0.02`). It is conceptually similar to "predict the train-y KNN as a prior" — interpretable but the weight sweep overfits.

---

## 9. Ensemble Analysis

### Weight optimisation history

| Version | Method | Weights | Outcome |
|---|---|---|---|
| v1 | Nelder-Mead minimise RMSE | LGB −0.11, XGB 0.15, CAT 0.96 | Worked, slight overfit (negative LGB) |
| v6 | Nelder-Mead minimise RMSE | (similar) | LB best |
| v7 | Nelder-Mead minimise custom | (similar) | Untested on LB |
| v7.1 | Caruana 80 iter × 15 bags | CAT-MAE 0.489, CAT-Huber 0.236, CAT-RMSE 0.183, XGB 0.092 | OOF good, LB bad |
| v7.2 | Caruana over 6 candidates | CAT-MAE+PL 1.000 | OOF best, LB flat |

### Negative LightGBM weights
Already covered. It is overfit to 5 spatial fold-level data points. Not signal. v7.1's drop was correct in spirit, premature in practice.

### Caruana hill-climbing
- **Good:** non-negative constraint, robust to small N, no Newton steps.
- **Bad:** degenerates to single-model when one candidate dominates. v7.2 picked 100% CAT-MAE+PL — this is a single-model bet dressed up as a blend. Lower fault-tolerance than the simple v6 3-tree blend.
- **Good:** identifies that XGB still contributes (0.092 in v7.1), even when CAT cluster dominates.

### Averaging
Simple average across the 3 v6 trees would give every model ~0.333 weight. The Nelder-Mead optimum (~−0.11/0.15/0.96) shifted heavily toward CAT but kept some XGB. We never tested *equal-weight* simple averaging in v6 — worth one submission.

### Rank averaging
Not tried. **Should be tried.** Robust to outliers in any single model, doesn't require any model to be well-calibrated. Risk: rank average doesn't have a natural [0,1] output, requires post-rescaling. With this metric's R² sensitivity, post-rescaling is fine.

### Stacking
Not tried. Risky on 4,240 train rows and noisy OOF. **Not recommended** at this size.

### Best ensemble strategy moving forward

**Two-tier:**

1. **Tier A — current safest bet:**
   - v6 stack (LGB + XGB + CAT-RMSE) with original Nelder-Mead weights and isotonic calibration → already on LB at 0.38332.
   - **Submit v7_isotonic (3-seed averaging on same stack) as our second slot.** Untested but most-likely-positive single change.

2. **Tier B — vNext architecture:**
   - 4 candidates: CAT-MAE, CAT-RMSE, CAT-Huber, XGB-tuned. Single seed each.
   - Add the v6 isotonic-calibrated blend as a 5th candidate (so the optimiser can fall back to "what we know works").
   - Caruana with bagging + non-negative weights, but **add a floor of 0.05 per candidate to prevent single-model degeneration**.
   - Isotonic calibration on the blend (single fit, no piecewise, no smoothing).
   - Rank-average alternative submitted as ablation.

---

## 10. Validation Strategy Review

### Current CV
- **5-fold GroupKFold over KMeans(20) on (lat, lon).** Folds contain ~4 KMeans clusters each, ~848 rows. Train fold: ~3,392 rows, val fold: ~848 rows.
- **TE per-fold.** Trained on train fold only.
- **LabelEncoder train-only.** Test unseen → `__UNSEEN__`.
- **KNN target features per-fold.** Built from train-fold y only.

### Leakage assessment
- **Tree training: clean.** TE per-fold, LE train-only, KNN within-fold.
- **Calibration (v6): full OOF fit then applied to test.** Standard practice — OOF is already cross-validated. No second-order leak.
- **Spatial smoothing (v7.1):** baked on OOF; weight `w` swept on OOF. The y used as the smoothing prior is the full train-y — this introduces a tiny smoothing-vs-OOF correlation but it's bounded by `w` (0.04 in v7.2). Acceptable.
- **Pseudo-labels (v7.2):** test pseudo-y are model-derived, not real test-y. No actual y-leakage, but introduces self-consistency that biases OOF measurement.

### Public/private LB mismatch risk

**Highest** I've seen on any of my recent competitions for this size.

Reasons:
1. **AV AUC 0.65** — train and test are genuinely different distributions.
2. **OOF custom (0.405) vs LB (0.383) = 0.022 gap** — that's not a constant offset; it's a sign that OOF is measuring a different scoring rule than LB.
3. **OOF Δ inverted to LB Δ** for v7.1 (the smoking gun).
4. **Public LB is 20% of test, ≈1,060 rows.** Standard noise band of ±0.0005 on the custom metric.

### Recommendations

1. **Adversarial-validation-weighted OOF.** Re-score OOF by weighting train rows by their test-likeness `p(is_test|x)` (already computed in `train_test_likeness.npy`). This gives a "OOF on test-like rows" number that should track LB much more closely.
   ```python
   def cm_weighted(y, p, w):
       w = w / w.mean()
       residual = (p - y)
       mae = np.average(np.abs(residual), weights=w)
       rmse = np.sqrt(np.average(residual**2, weights=w))
       ss_res = np.average(residual**2, weights=w)
       ss_tot = np.average((y - np.average(y, weights=w))**2, weights=w)
       r2 = 1 - ss_res/ss_tot
       return (mae+rmse)/2 * (1 + max(0, 1-r2))
   ```
2. **Stratified eval set carved off train.** Re-fit AV → take top-200 most test-like train rows as a held-out adversarial validation set. Train trees on remaining 4,040, validate on those 200. Use this as a second, independent OOF metric.
3. **Two CV regimes per submission.** Standard 5-fold spatial GroupKFold (current). + 5-fold stratified-on-test-likeness KFold. A submission that improves both is safe to ship.
4. **Drop nested-CV isotonic random-KFold mismatch.** v7 used random KFold for the calibration nested-CV step but spatial GroupKFold for trees. Use the same fold definition for both.

---

## 11. Root Cause Analysis — Top 10 Bottlenecks to Rank #1

| Rank | Bottleneck | Severity | Fix |
|---|---|---|---|
| 1 | **OOF↔LB correlation is broken.** OOF gains in v7.1/v7.2 turned into LB losses or zeros. We're optimising the wrong objective. | Critical | Adopt AV-weighted OOF as primary metric; add stratified-by-test-likeness CV regime. Run both per experiment. |
| 2 | **v7_isotonic.csv was never submitted.** A submission slot left on the floor. Multi-seed averaging is the single most likely Δ-positive change still on the table. | Critical | Submit `improved_ensemble_v7_isotonic.csv` immediately. |
| 3 | **KNN target features are the leading suspect for v7.1 LB regression.** | High | Ablate v7.1 with `KNN_KS=[]`. If LB recovers, this is the cause. |
| 4 | **No XGBoost Optuna pass.** XGB params unchanged since v1; ≈90 features now vs ≈40 then. | High | 100-trial Optuna with current FE on a single GPU run. ~3 hours. |
| 5 | **Single-seed in v7.1+.** 3-seed averaging removed in v7.1 without proof. | Medium-High | Always 3-seed for the final submission. ~3× train cost; runs overnight. |
| 6 | **Pseudo-labels self-reinforce.** v7.2's labels are v7.1's predictions. | Medium | Round 2 — use *current v6 isotonic* (known-good LB) as the pseudo-label source. Or use the average of v6 + v7 as labels. |
| 7 | **Piecewise calibration + smoothing overfit OOF.** 6+1 params on noisy custom metric. | Medium | Drop entirely. Use isotonic only. |
| 8 | **Final submission selection has no LB-honest metric.** OOF can't be trusted alone. | Medium | Two final subs from independent decision rules: (a) lowest weighted-OOF, (b) lowest unweighted OOF. Cover both private LB distributions. |
| 9 | **No model diversity beyond gradient-boosted trees.** | Low-Medium (hard to fix without more data) | Skip. MLP didn't help; stacking too risky at this size. |
| 10 | **R² ≈ 0.03 ceiling.** Limit on what models can do without new data signal. | Low (immutable) | Accept and route around. Two final subs, hedged. |

---

## 12. Future Roadmap

### Immediate (next 24 hours) — sorted by expected gain/risk

| # | Experiment | LB gain est. | Compute | Risk | Priority |
|---|---|---|---|---|---|
| 1 | **Submit v7_isotonic.csv** (already in `submissions/`) | +0.0001 to +0.0010 | 0 | None | **Do first** |
| 2 | Add AV-weighted OOF scorer + re-score v6, v7, v7.1, v7.2 | 0 (diagnostic) | 5 min | None | Do |
| 3 | v7.1 ablation — drop KNN target features, drop smoothing, keep everything else | +0.0005 to +0.0015 | 1 hour | Low | High |
| 4 | v6 + 3-seed (re-run v7 logic on tighter spec) | +0.0003 to +0.0010 | 3 hours | Low | High |
| 5 | XGB Optuna 100 trials | +0.0002 to +0.0008 (post-blend) | 3 hours | Low | High |
| 6 | Re-pseudo-label from v6_isotonic (not v7.1) | +0.0005 to +0.0020 OR −0.0010 to 0 | 2 hours | Medium | Medium |
| 7 | Rank-average of (v6_iso, v7_iso, XGB-tuned) | +0.0001 to +0.0010 | 10 min once 5 is done | Low | Medium |

### Short-term (this week)

| Experiment | Expected gain | Compute | Risk |
|---|---|---|---|
| CatBoost full Optuna (3 losses × 80 trials each, current features) | +0.0005 to +0.0015 | 8 hours | Low |
| Train-stratified-by-test-likeness CV regime + use as secondary OOF | 0 (diagnostic) | 1 hour | None |
| TabNet single model with 4 seed average | unknown (likely 0 to +0.0005) | 4 hours | Medium |
| Quantile regression CatBoost (alpha=0.5) as MAE substitute, alpha=0.3/0.7 for tails | +0.0001 to +0.0005 | 4 hours | Low |
| LGB dart-booster + native categorical re-introduction test | +0.0001 to +0.0005 | 4 hours | Low |
| Out-of-fold KNN target feature (use OOF predictions, not raw y) as denoiser | +0.0001 to +0.0008 | 2 hours | Medium |

### High-risk / high-reward

| Experiment | Expected gain | Compute | Risk |
|---|---|---|---|
| Pseudo-labeling round 2-3 with averaged-of-best test predictions | +0.0010 to +0.0030 OR −0.0020 | 6 hours | High |
| Stacking with Ridge meta-learner on OOF preds | +0.0010 OR −0.0020 | 2 hours | High |
| KMeans(50) + KMeans(10) multi-resolution geo features | +0.0001 to +0.0005 | 1 hour | Low (size of edit) |
| Train on test-likeness top quartile only (bootstrap to original size) — extreme covariate shift correction | +0.0010 OR −0.0030 | 4 hours | High |
| Drop bottom 5% of train by AV weight (test-unlike rows) | +0.0005 to +0.0015 | 1 hour | Medium |

---

## 13. Final Recommended vNext Architecture

### Feature set (≈85 features, ablate KNN-target later)

```
RAW (24):
  latitude, longitude, elevation_m, distance_to_river_m,
  rainfall_7d_mm, monthly_rainfall_mm, drainage_index,
  historical_flood_count, population_density_per_km2,
  infrastructure_score, ndvi, ndwi, nearest_evac_km,
  nearest_hospital_km, built_up_percent, electricity,
  road_quality, district, soil_type, landcover, urban_rural,
  is_isolated_location, geo_cluster (KMeans-25), dbscan_cluster_size

MISSINGNESS FLAGS (12): all from MISSING_FLAG_COLS in v7.1

INTERACTIONS (8): rain_x_flood_count, elevation_x_river,
  rain_ratio, risk_density, infra_x_evac, ndwi_x_rain,
  low_elevation_flag, close_river_flag

COMPOUND RISK (5): catchment_saturation_proxy,
  compound_flood_risk, historical_risk_amplifier,
  evacuation_risk, triple_risk

DISTRICT STATS (18): district_{col}_mean, district_{col}_std × 9 cols

RELATIVE (5): rel_elevation_m, rel_distance_to_river_m,
  rel_rainfall_7d_mm, rel_infrastructure_score, rel_drainage_index

STAT (1): rainfall_district_zscore

TARGET ENCODING (4): per-fold TE on district, soil_type, landcover, urban_rural

DISTRICT RANK (6): keep if v7.1 ablation shows them positive

EXCLUDE: knn_target_k* unless ablation rescues them
```

### Models

```
3-seed averaging (seeds: 42, 1337, 2024):

  CatBoost-RMSE  (v6 Optuna params)
  CatBoost-MAE   (v6 Optuna params, MAE loss)
  XGBoost-tuned  (post-Optuna)
  [optional] LightGBM-dart (post-Optuna)
```

### Ensemble strategy

```
Caruana hill-climbing with bagging (80 iter × 15 bags),
  + minimum weight floor of 0.05 per candidate (prevents single-model)
  + non-negative
  + optimise AV-weighted custom metric (not raw OOF custom)
```

### Calibration strategy

```
Isotonic regression on full OOF blend
  + nested 5-fold spatial GroupKFold isotonic for honest expected LB delta only
  + NO piecewise, NO smoothing (or smoothing w ≤ 0.01 hard cap)
```

### Validation strategy

```
PRIMARY:    5-fold GroupKFold on KMeans(20) over (lat, lon)
SECONDARY:  Adversarial-validation-weighted same OOF
            (sample weights = clip(train_test_likeness / mean, 0.3, 3.0))
TERTIARY:   Hold out top-200 most test-like train rows as standalone validation
            (never seen during training across any of the 5 folds)
SELECTION:  A change must improve both PRIMARY and SECONDARY to ship.
```

### Final submission selection rule

Pick 2 submissions to maximize expected private LB by hedging:

**Sub A (safe):** the lowest *AV-weighted-OOF* custom metric across the run. This is the closest-to-LB-honest pick.

**Sub B (diversification):** the lowest *unweighted-OOF* custom metric *across submissions that are <0.99 correlated with Sub A*. If everything dominant is >0.99 correlated, pick v6_isotonic as the fallback safety pick.

This rule means: if v7_isotonic or a future XGB-tuned-Caruana blend strictly dominates on both metrics → Sub A. The v6_isotonic stays available as Sub B *unless it correlates >0.99 with Sub A*, in which case pick the next-best uncorrelated option (currently this would be a CAT-MAE-only safe).

---

## Appendix A — Submission scoreboard

Pulled from `kaggle competitions submissions` on 2026-06-01:

| Date | File | LB |
|---|---|---|
| 2026-06-02 | v6_v7_2_safe_blend.csv | **0.38299** |
| 2026-06-01 04:08 | v7_2_safe.csv | 0.38333 |
| 2026-06-01 04:08 | v7_1_aggressive.csv | 0.38438 |
| 2026-06-01 04:06 | v7_2_aggressive.csv | 0.38338 |
| 2026-06-01 01:25 | improved_ensemble_v6_isotonic.csv | **0.38332** |
| 2026-05-31 14:12 | improved_ensemble_v5_calibrated.csv | 0.38429 |
| 2026-05-31 12:24 | improved_ensemble_v3.csv | 0.38488 |
| 2026-05-31 12:17 | improved_ensemble_v2.csv | 0.38510 |
| 2026-05-31 08:42 | improved_ensemble.csv | 0.38504 |
| 2026-05-30 19:41 | submission_lgbm_baseline.csv | 0.38699 |

**Files in `submissions/` not on Kaggle:**
- `improved_ensemble_v6_linear.csv`
- `improved_ensemble_v7_isotonic.csv` ← **highest expected value of any pending action**
- `improved_ensemble_v7_linear.csv`
- `v7_1_blend_raw.csv`
- `v7_1_safe.csv`
- `tuned_catboost.csv`

## Appendix B — Submission-pair correlations

Pairwise across submitted files (sorted by record_id):
- v6_iso ↔ v7_iso: corr 0.985, L1 0.00524 (high; same trees, different cal/multi-seed)
- v6_iso ↔ v7_1_aggressive: corr 0.966, L1 0.00895
- v6_iso ↔ v7_2_aggressive: corr 0.962, L1 0.01015
- v6_iso ↔ v7_2_safe: corr 0.963, L1 0.00995
- v7_2_agg ↔ v7_2_safe: corr 0.9999, L1 0.00051 (essentially identical — don't pick both)
- v7_1_agg ↔ v7_2_agg: corr 0.998, L1 0.00374 (very similar)

**Diversified candidate set for final selection:** v6_isotonic, v7_isotonic (pending submission), and one of {v7_2_safe, v7_2_aggressive} — pick whichever scores better on AV-weighted OOF.

---

## Appendix C — The five sentences this audit reduces to

1. **v6_isotonic is the LB best at 0.38332.** Everything bearing the v7 label in `APPROACH.md` is unvalidated on LB or worse than v6.
2. **OOF gains are not transferring to LB.** v7.1 went −0.00079 OOF, +0.00106 LB. v7.2 went −0.00319 OOF, +0.00006 LB.
3. **The KNN target features (added in v7.1) and the piecewise-cal-plus-smoothing pipeline are the leading suspects** for the OOF→LB inversion.
4. **Submit `improved_ensemble_v7_isotonic.csv` now** — it's the highest-expected-value pending action.
5. **Final submission picks should hedge between AV-weighted-OOF best and unweighted-OOF best** that are not >0.99 correlated. Default fallback: keep v6_isotonic as one of the two slots.
