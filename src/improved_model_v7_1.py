"""v7.1 = leaderboard-targeted redesign of v7.

Targets +0.001 to +0.003 vs v7. Implements gain-per-hour steps 1-7:
  1. Drop LightGBM from training pipeline.
  2. Add KNN spatial target features (K=10,20,50), computed within-fold.
  3. Add within-district percentile-rank features.
  4. Train CAT (RMSE) + CAT (MAE) + CAT (Huber) + XGB (RMSE) per fold.
  5. Caruana hill-climbing ensemble selection on OOF (replaces Nelder-Mead).
  6. 3-segment piecewise-linear calibration optimising custom metric directly.
  7. Spatial smoothing post-process (sweep weight on OOF).

Single seed per model (multi-seed buys ~0.0003 at 3x cost; spend on diversity instead).
Saves OOFs + test preds as .npy for downstream experiments (pseudo-labelling, stacking).

Ships two submissions:
  * v7_1_aggressive.csv  — full pipeline, smoothed, calibrated
  * v7_1_safe.csv        — CAT-RMSE only, light calibration (private-LB hedge)
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import BallTree
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import minimize_scalar
import xgboost as xgb
import catboost as cb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "submissions"
ART = ROOT / "data" / "processed" / "artifacts" / "artifacts_v7_1"
OUT.mkdir(exist_ok=True)
ART.mkdir(exist_ok=True)

TARGET = "flood_risk_score"
ID = "record_id"
SEED = 42
N_FOLDS = 5
N_SPATIAL_CLUSTERS = 20
KNN_KS = [10, 20, 50]


def custom_metric(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    return (mae + rmse) / 2 * (1 + max(0, 1 - r2))


# --- Load -------------------------------------------------------------------
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
for df in (train, test):
    df["nearest_evac_km"] = pd.to_numeric(df["nearest_evac_km"], errors="coerce")
print(f"Train: {train.shape}  Test: {test.shape}")

# --- Missingness flags ------------------------------------------------------
MISSING_FLAG_COLS = [
    "electricity", "road_quality", "distance_to_river_m", "drainage_index",
    "ndvi", "ndwi", "infrastructure_score", "nearest_evac_km",
    "nearest_hospital_km", "soil_type", "population_density_per_km2",
    "built_up_percent",
]
for df in (train, test):
    for c in MISSING_FLAG_COLS:
        if c in df.columns:
            df[f"{c}_missing"] = df[c].isnull().astype(int)


# --- Interactions (carried from v7) -----------------------------------------
def add_interactions(df):
    df = df.copy()
    df["rain_x_flood_count"] = df["rainfall_7d_mm"].fillna(0) * df["historical_flood_count"].fillna(0)
    df["elevation_x_river"] = df["elevation_m"].fillna(0) * (1 / (df["distance_to_river_m"].fillna(1000) + 1))
    df["rain_ratio"] = df["rainfall_7d_mm"].fillna(0) / (df["monthly_rainfall_mm"].fillna(1) + 1)
    df["risk_density"] = df["historical_flood_count"].fillna(0) * df["population_density_per_km2"].fillna(0)
    df["infra_x_evac"] = df["infrastructure_score"].fillna(50) / (df["nearest_evac_km"].fillna(10) + 1)
    df["ndwi_x_rain"] = df["ndwi"].fillna(0) * df["rainfall_7d_mm"].fillna(0)
    df["low_elevation_flag"] = (df["elevation_m"].fillna(100) < 10).astype(int)
    df["close_river_flag"] = (df["distance_to_river_m"].fillna(9999) < 500).astype(int)
    return df


train = add_interactions(train)
test = add_interactions(test)

# --- District stats ---------------------------------------------------------
DIST_STAT_COLS = [
    "historical_flood_count", "rainfall_7d_mm", "monthly_rainfall_mm",
    "infrastructure_score", "elevation_m", "distance_to_river_m",
    "drainage_index", "ndwi", "population_density_per_km2",
]
for col in DIST_STAT_COLS:
    if col not in train.columns:
        continue
    grp = train.groupby("district")[col]
    mean_map, std_map = grp.mean(), grp.std()
    gm, gs = train[col].mean(), train[col].std()
    for df in (train, test):
        df[f"district_{col}_mean"] = df["district"].map(mean_map).fillna(gm)
        df[f"district_{col}_std"] = df["district"].map(std_map).fillna(gs)

# --- Relative features ------------------------------------------------------
for raw, ref in [
    ("elevation_m", "district_elevation_m_mean"),
    ("distance_to_river_m", "district_distance_to_river_m_mean"),
    ("rainfall_7d_mm", "district_rainfall_7d_mm_mean"),
    ("infrastructure_score", "district_infrastructure_score_mean"),
    ("drainage_index", "district_drainage_index_mean"),
]:
    if raw in train.columns and ref in train.columns:
        for df in (train, test):
            df[f"rel_{raw}"] = df[raw] - df[ref]

for df in (train, test):
    df["rainfall_district_zscore"] = (
        (df["rainfall_7d_mm"] - df["district_rainfall_7d_mm_mean"])
        / (df["district_rainfall_7d_mm_std"] + 0.01)
    )

# --- Compound risk ----------------------------------------------------------
drain_min, drain_max = train["drainage_index"].min(), train["drainage_index"].max()
drain_median = train["drainage_index"].median()
for df in (train, test):
    drain = df["drainage_index"].fillna(drain_median)
    sat = df["monthly_rainfall_mm"].fillna(0) * (1 - (drain - drain_min) / (drain_max - drain_min + 1e-9))
    df["catchment_saturation_proxy"] = sat
    df["compound_flood_risk"] = (
        (df["rainfall_7d_mm"].fillna(0) * sat) / (df["elevation_m"].fillna(0).clip(lower=0) + 1)
    )
    df["historical_risk_amplifier"] = (df["historical_flood_count"].fillna(0) + 1) * sat
    df["evacuation_risk"] = df["nearest_evac_km"].fillna(10) / (df["infrastructure_score"].fillna(50) + 0.1)
    df["triple_risk"] = (
        df["rainfall_7d_mm"].fillna(0)
        * df["historical_flood_count"].fillna(0)
        * df["low_elevation_flag"]
    )

# --- NEW: within-district percentile rank features --------------------------
RANK_COLS = ["rainfall_7d_mm", "monthly_rainfall_mm", "elevation_m",
             "distance_to_river_m", "drainage_index", "historical_flood_count"]
all_df = pd.concat([train.assign(_src="tr"), test.assign(_src="te")], ignore_index=True)
for col in RANK_COLS:
    if col not in all_df.columns:
        continue
    all_df[f"{col}_district_rank"] = (
        all_df.groupby("district")[col].rank(pct=True, method="average")
    )
train_part = all_df[all_df["_src"] == "tr"].drop(columns="_src").reset_index(drop=True)
test_part = all_df[all_df["_src"] == "te"].drop(columns="_src").reset_index(drop=True)
new_rank_cols = [f"{c}_district_rank" for c in RANK_COLS if c in train.columns]
for c in new_rank_cols:
    train[c] = train_part[c].values
    test[c] = test_part[c].values

# --- DBSCAN isolation -------------------------------------------------------
all_coords = pd.concat([train[["latitude", "longitude"]], test[["latitude", "longitude"]]])
all_coords = all_coords.fillna(all_coords.median())
dbscan = DBSCAN(eps=3.0 / 6371.0, min_samples=20, algorithm="ball_tree", metric="haversine")
labels = dbscan.fit_predict(np.radians(all_coords.values))
train["is_isolated_location"] = (labels[:len(train)] == -1).astype(int)
test["is_isolated_location"] = (labels[len(train):] == -1).astype(int)

# Spatial folds
coords_train = train[["latitude", "longitude"]].fillna(train[["latitude", "longitude"]].median())
spatial_groups = KMeans(n_clusters=N_SPATIAL_CLUSTERS, random_state=SEED, n_init=10).fit_predict(coords_train)

# Coord matrices for KNN (filled with median)
lat_med = pd.concat([train["latitude"], test["latitude"]]).median()
lon_med = pd.concat([train["longitude"], test["longitude"]]).median()
coords_train_full = np.radians(
    train[["latitude", "longitude"]].fillna({"latitude": lat_med, "longitude": lon_med}).values
)
coords_test_full = np.radians(
    test[["latitude", "longitude"]].fillna({"latitude": lat_med, "longitude": lon_med}).values
)

DROP_COLS = [
    ID, TARGET, "generation_date", "place_name", "reason_not_good_to_live",
    "is_good_to_live", "is_synthetic", "flood_occurrence_current_event",
    "inundation_area_sqm",
    "distance_to_river_m_log1p", "population_density_per_km2_log1p",
    "rainfall_7d_mm_log1p", "monthly_rainfall_mm_log1p",
    "nearest_hospital_km_log1p", "nearest_evac_km_log1p",
    "elevation_m_yeojohnson", "drainage_index_yeojohnson",
    "ndvi_qmap", "ndwi_qmap", "built_up_percent_qmap",
    "water_presence_flag",
]
# KNN-target columns get added inside the CV loop — declare names upfront
KNN_FEATS = [f"knn_target_k{k}" for k in KNN_KS]

features = [c for c in train.columns if c not in DROP_COLS and c in test.columns] + KNN_FEATS
cat_cols = [c for c in features if c in train.columns and not pd.api.types.is_numeric_dtype(train[c])]
print(f"Features: {len(features)}  |  Categoricals: {len(cat_cols)}  |  +KNN: {len(KNN_FEATS)}")

# Initialise KNN columns as NaN — filled per-fold
for c in KNN_FEATS:
    train[c] = np.nan
    test[c] = 0.0

X_full = train[features].copy()
y = train[TARGET].astype(float)
X_test_full = test[features].copy()

TE_SOURCE_COLS = [c for c in ["district", "soil_type", "landcover", "urban_rural"] if c in features]


def per_fold_te(tr_vals, va_vals, te_vals, y_tr):
    df_tr = pd.DataFrame({"col": tr_vals, "y": y_tr.values})
    mp = df_tr.groupby("col")["y"].mean()
    gm = y_tr.mean()
    return (
        pd.Series(tr_vals).map(mp).fillna(gm).values,
        pd.Series(va_vals).map(mp).fillna(gm).values,
        pd.Series(te_vals).map(mp).fillna(gm).values,
    )


def encode_train_apply(X_train, X_val, X_test, cols):
    Xt, Xv, Xe = X_train.copy(), X_val.copy(), X_test.copy()
    for c in cols:
        tr = Xt[c].astype(str).fillna("__MISSING__")
        va = Xv[c].astype(str).fillna("__MISSING__")
        te = Xe[c].astype(str).fillna("__MISSING__")
        le = LabelEncoder()
        le.fit(list(tr.unique()) + ["__UNSEEN__"])
        known = set(le.classes_)
        va = va.where(va.isin(known), "__UNSEEN__")
        te = te.where(te.isin(known), "__UNSEEN__")
        Xt[c] = le.transform(tr); Xv[c] = le.transform(va); Xe[c] = le.transform(te)
    return Xt, Xv, Xe


# --- Model params -----------------------------------------------------------
xgb_params = dict(
    objective="reg:squarederror", eval_metric="rmse",
    learning_rate=0.03, max_depth=6, min_child_weight=30,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
    reg_lambda=0.1, n_estimators=3000,
    early_stopping_rounds=100, verbosity=0, random_state=SEED,
)

cat_params_rmse = dict(
    loss_function="RMSE",
    learning_rate=0.04816260673412846, depth=5,
    l2_leaf_reg=3.0250412944125444, bagging_temperature=0.909674891937747,
    random_strength=2.5943417914394113, border_count=40,
    min_data_in_leaf=5, iterations=3000, early_stopping_rounds=100,
    verbose=0, task_type="CPU", random_seed=SEED,
)
cat_params_mae = {**cat_params_rmse, "loss_function": "MAE"}
cat_params_huber = {**cat_params_rmse, "loss_function": "Huber:delta=0.15"}


# --- CV loop ----------------------------------------------------------------
gkf = GroupKFold(n_splits=N_FOLDS)
oof = {k: np.zeros(len(X_full)) for k in ["cat_rmse", "cat_mae", "cat_huber", "xgb"]}
tst = {k: np.zeros(len(X_test_full)) for k in oof}

print("\nTraining (single seed, 4 models per fold)...")
for fold, (tr, va) in enumerate(gkf.split(X_full, y, groups=spatial_groups), 1):
    print(f"\n--- Fold {fold} ---")
    Xtr_raw = X_full.iloc[tr].copy()
    Xva_raw = X_full.iloc[va].copy()
    Xte_raw = X_test_full.copy()
    ytr, yva = y.iloc[tr], y.iloc[va]

    # -- KNN target features (leak-free: built from train-fold targets only) --
    tree = BallTree(coords_train_full[tr], metric="haversine")
    for k in KNN_KS:
        dist_va, idx_va = tree.query(coords_train_full[va], k=k)
        dist_te, idx_te = tree.query(coords_test_full, k=k)
        # exclude self lookup not needed (va indices ≠ tr indices)
        knn_va = ytr.values[idx_va].mean(axis=1)
        knn_te = ytr.values[idx_te].mean(axis=1)
        # for the training fold itself, k+1 lookup excluding self
        dist_tr, idx_tr = tree.query(coords_train_full[tr], k=k + 1)
        knn_tr = ytr.values[idx_tr[:, 1:]].mean(axis=1)  # drop self
        Xtr_raw[f"knn_target_k{k}"] = knn_tr
        Xva_raw[f"knn_target_k{k}"] = knn_va
        Xte_raw[f"knn_target_k{k}"] = knn_te

    # -- Target encoding (per-fold) ----------------------------------------
    for col in TE_SOURCE_COLS:
        tr_te, va_te, te_te = per_fold_te(
            Xtr_raw[col].values, Xva_raw[col].values, Xte_raw[col].values, ytr,
        )
        Xtr_raw[f"{col}_te"] = tr_te
        Xva_raw[f"{col}_te"] = va_te
        Xte_raw[f"{col}_te"] = te_te

    # -- XGB ----------------------------------------------------------------
    Xtr_e, Xva_e, Xte_e = encode_train_apply(Xtr_raw, Xva_raw, Xte_raw, cat_cols)
    m = xgb.XGBRegressor(**xgb_params)
    m.fit(Xtr_e, ytr, eval_set=[(Xva_e, yva)], verbose=False)
    oof["xgb"][va] = m.predict(Xva_e)
    tst["xgb"] += m.predict(Xte_e) / N_FOLDS
    print(f"  XGB        RMSE={np.sqrt(mean_squared_error(yva, oof['xgb'][va])):.5f}")

    # -- CatBoost RMSE (GPU) -----------------------------------------------
    cat_idx = [Xtr_e.columns.tolist().index(c) for c in cat_cols if c in Xtr_e.columns]
    m = cb.CatBoostRegressor(**cat_params_rmse, cat_features=cat_idx)
    m.fit(Xtr_e, ytr, eval_set=(Xva_e, yva), use_best_model=True)
    oof["cat_rmse"][va] = m.predict(Xva_e)
    tst["cat_rmse"] += m.predict(Xte_e) / N_FOLDS
    print(f"  CAT RMSE   RMSE={np.sqrt(mean_squared_error(yva, oof['cat_rmse'][va])):.5f}")

    # -- CatBoost MAE (CPU) ------------------------------------------------
    m = cb.CatBoostRegressor(**cat_params_mae, cat_features=cat_idx)
    m.fit(Xtr_e, ytr, eval_set=(Xva_e, yva), use_best_model=True)
    oof["cat_mae"][va] = m.predict(Xva_e)
    tst["cat_mae"] += m.predict(Xte_e) / N_FOLDS
    print(f"  CAT MAE    RMSE={np.sqrt(mean_squared_error(yva, oof['cat_mae'][va])):.5f}")

    # -- CatBoost Huber (CPU) ----------------------------------------------
    m = cb.CatBoostRegressor(**cat_params_huber, cat_features=cat_idx)
    m.fit(Xtr_e, ytr, eval_set=(Xva_e, yva), use_best_model=True)
    oof["cat_huber"][va] = m.predict(Xva_e)
    tst["cat_huber"] += m.predict(Xte_e) / N_FOLDS
    print(f"  CAT HUBER  RMSE={np.sqrt(mean_squared_error(yva, oof['cat_huber'][va])):.5f}")


# Persist OOF + test preds for downstream experimentation
for k in oof:
    np.save(ART / f"oof_{k}.npy", oof[k])
    np.save(ART / f"tst_{k}.npy", tst[k])
np.save(ART / "y.npy", y.values)

print("\n" + "=" * 70)
print("Per-model OOF scores")
print("=" * 70)
for k in oof:
    rmse = np.sqrt(mean_squared_error(y, oof[k]))
    cm = custom_metric(y, oof[k])
    print(f"  {k:10s}  RMSE={rmse:.5f}  custom={cm:.5f}  "
          f"std={oof[k].std():.4f}")


# --- Caruana hill-climbing ensemble selection -------------------------------
def caruana_select(oof_dict, y_true, n_iters=100, n_bags=20, seed=SEED):
    """Hill-climbing with replacement. Bagged over bootstrap samples of OOF rows."""
    keys = list(oof_dict.keys())
    oof_mat = np.stack([oof_dict[k] for k in keys], axis=1)  # (N, M)
    N, M = oof_mat.shape
    rng = np.random.default_rng(seed)
    counts_bag = np.zeros(M)
    for _ in range(n_bags):
        rows = rng.choice(N, N, replace=True)
        y_b = y_true[rows]
        cur = np.zeros(N)
        counts = np.zeros(M)
        for it in range(n_iters):
            best_m, best_score = None, np.inf
            for m in range(M):
                trial = (cur * it + oof_mat[rows, m]) / (it + 1)
                s = custom_metric(y_b, trial)
                if s < best_score:
                    best_score, best_m = s, m
            cur = (cur * it + oof_mat[rows, best_m]) / (it + 1)
            counts[best_m] += 1
        counts_bag += counts / counts.sum()
    weights = counts_bag / counts_bag.sum()
    return {k: w for k, w in zip(keys, weights)}, weights


print("\n" + "=" * 70)
print("Caruana hill-climbing blend selection")
print("=" * 70)
weights_dict, w_vec = caruana_select(oof, y.values, n_iters=80, n_bags=15)
for k, w in weights_dict.items():
    print(f"  {k:10s}  w={w:.4f}")

oof_blend = sum(w_vec[i] * oof[k] for i, k in enumerate(oof))
test_blend = sum(w_vec[i] * tst[k] for i, k in enumerate(tst))
print(f"\nBlend OOF RMSE   : {np.sqrt(mean_squared_error(y, oof_blend)):.5f}")
print(f"Blend OOF custom : {custom_metric(y, oof_blend):.5f}")
print(f"Pred std         : {oof_blend.std():.4f}  (target std = {y.std():.4f})")


# --- 3-segment piecewise-linear calibration (optimise custom metric) --------
def piecewise_linear_calibrate(pred, params, breakpoints):
    """params = (a0,b0,a1,b1,a2,b2). Continuous? No — we fit slope+offset per bin."""
    out = np.empty_like(pred)
    seg = np.digitize(pred, breakpoints)
    for i in range(3):
        mask = seg == i
        a, b = params[2 * i], params[2 * i + 1]
        out[mask] = a * pred[mask] + b
    return np.clip(out, 0, 1)


def fit_piecewise(pred, y_true, n_iters=400, seed=SEED):
    # breakpoints at empirical quartiles of pred
    bp = np.quantile(pred, [1/3, 2/3])
    # init: identity per segment
    params = np.array([1, 0, 1, 0, 1, 0], dtype=float)
    rng = np.random.default_rng(seed)
    best = custom_metric(y_true, piecewise_linear_calibrate(pred, params, bp))
    step = 0.5
    for it in range(n_iters):
        cand = params + rng.normal(0, step, size=6)
        s = custom_metric(y_true, piecewise_linear_calibrate(pred, cand, bp))
        if s < best:
            best, params = s, cand
        if it % 50 == 49:
            step *= 0.7
    return params, bp, best


print("\n" + "=" * 70)
print("Calibration")
print("=" * 70)

# Nested 5-fold spatial calibration honest score
cal_kf = GroupKFold(n_splits=5)
oof_piecewise = np.zeros(len(y))
for tr_cal, va_cal in cal_kf.split(oof_blend, y, groups=spatial_groups):
    p, bp, _ = fit_piecewise(oof_blend[tr_cal], y.values[tr_cal])
    oof_piecewise[va_cal] = piecewise_linear_calibrate(oof_blend[va_cal], p, bp)
nested_pw_custom = custom_metric(y, oof_piecewise)
print(f"Nested piecewise calibration: custom={nested_pw_custom:.5f}")

# Linear scale baseline for comparison
mean_pred = oof_blend.mean()
res_lin = minimize_scalar(
    lambda f: custom_metric(y, np.clip(mean_pred + (oof_blend - mean_pred) * f, 0, 1)),
    bounds=(0.5, 8.0), method="bounded", options={"xatol": 1e-3},
)
best_factor = res_lin.x
oof_linear = np.clip(mean_pred + (oof_blend - mean_pred) * best_factor, 0, 1)
test_linear = np.clip(test_blend.mean() + (test_blend - test_blend.mean()) * best_factor, 0, 1)
print(f"Linear calibration (factor={best_factor:.3f}): custom={custom_metric(y, oof_linear):.5f}")

# Full-fit piecewise for test
pw_params, pw_bp, _ = fit_piecewise(oof_blend, y.values, n_iters=600)
oof_piecewise_full = piecewise_linear_calibrate(oof_blend, pw_params, pw_bp)
test_piecewise = piecewise_linear_calibrate(test_blend, pw_params, pw_bp)
print(f"Full-fit piecewise (in-sample): custom={custom_metric(y, oof_piecewise_full):.5f}")


# --- Spatial smoothing post-process -----------------------------------------
print("\n" + "=" * 70)
print("Spatial smoothing sweep (OOF)")
print("=" * 70)
# KNN of test rows into train coords, mean of train target — fixed reference for both
ref_tree = BallTree(coords_train_full, metric="haversine")
_, idx_smooth_train = ref_tree.query(coords_train_full, k=21)
knn_smooth_train = y.values[idx_smooth_train[:, 1:]].mean(axis=1)  # drop self
_, idx_smooth_test = ref_tree.query(coords_test_full, k=20)
knn_smooth_test = y.values[idx_smooth_test].mean(axis=1)

# baseline scoring: linear-calibrated blend (use best-CV calibration)
base_oof, base_test = oof_linear, test_linear
if nested_pw_custom < custom_metric(y, oof_linear):
    base_oof, base_test = oof_piecewise_full, test_piecewise
    print("Using piecewise calibration as baseline for smoothing")
else:
    print("Using linear calibration as baseline for smoothing")

best_w, best_score = 0.0, custom_metric(y, base_oof)
for w in np.linspace(0, 0.30, 31):
    cand = np.clip((1 - w) * base_oof + w * knn_smooth_train, 0, 1)
    s = custom_metric(y, cand)
    if s < best_score:
        best_score, best_w = s, w
print(f"Best smoothing weight: {best_w:.3f}  custom={best_score:.5f}  "
      f"(was {custom_metric(y, base_oof):.5f})")

oof_final = np.clip((1 - best_w) * base_oof + best_w * knn_smooth_train, 0, 1)
test_final = np.clip((1 - best_w) * base_test + best_w * knn_smooth_test, 0, 1)


# --- SAFE submission: CAT-RMSE only, lightly calibrated ---------------------
mean_cat = oof["cat_rmse"].mean()
res_cat = minimize_scalar(
    lambda f: custom_metric(y, np.clip(mean_cat + (oof["cat_rmse"] - mean_cat) * f, 0, 1)),
    bounds=(0.5, 8.0), method="bounded", options={"xatol": 1e-3},
)
f_safe = res_cat.x
oof_safe = np.clip(mean_cat + (oof["cat_rmse"] - mean_cat) * f_safe, 0, 1)
test_safe = np.clip(
    tst["cat_rmse"].mean() + (tst["cat_rmse"] - tst["cat_rmse"].mean()) * f_safe, 0, 1,
)
print(f"\nSAFE  (CAT-RMSE linearly calibrated, factor={f_safe:.3f}): "
      f"custom={custom_metric(y, oof_safe):.5f}")


# --- Write submissions ------------------------------------------------------
sub_agg = pd.DataFrame({ID: test[ID], TARGET: test_final})
sub_agg.to_csv(OUT / "v7_1_aggressive.csv", index=False)
print(f"\nWrote {OUT / 'v7_1_aggressive.csv'}")

sub_safe = pd.DataFrame({ID: test[ID], TARGET: test_safe})
sub_safe.to_csv(OUT / "v7_1_safe.csv", index=False)
print(f"Wrote {OUT / 'v7_1_safe.csv'}")

# Save the blend baseline too for ablations
sub_blend = pd.DataFrame({ID: test[ID], TARGET: np.clip(test_blend, 0, 1)})
sub_blend.to_csv(OUT / "v7_1_blend_raw.csv", index=False)

print("\n" + "=" * 70)
print("Summary")
print("=" * 70)
print(f"v7 baseline (LB)        : 0.38332")
print(f"v7_1 blend raw  OOF cm  : {custom_metric(y, oof_blend):.5f}")
print(f"v7_1 calibrated OOF cm  : {custom_metric(y, base_oof):.5f}")
print(f"v7_1 final      OOF cm  : {custom_metric(y, oof_final):.5f}")
print(f"v7_1 safe       OOF cm  : {custom_metric(y, oof_safe):.5f}")
print("Done.")
