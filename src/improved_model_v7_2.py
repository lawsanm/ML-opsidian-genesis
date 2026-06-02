"""v7.2 = v7.1 + pseudo-labeling + adversarial sample weights.

Strategy:
  - Use v7_1_aggressive test predictions as pseudo-labels for test rows.
  - Retrain CAT-RMSE and CAT-MAE on (train_fold + all_test_with_pseudo_labels).
  - Sample weights: train rows weighted by test-likeness (from adversarial CV);
    test rows weighted by 1.0 (already in target distribution).
  - Reuse v7.1 CAT-Huber and XGB OOF + test arrays (no retraining — saves ~50% compute).
  - Re-run Caruana + calibration + smoothing on the new mix.

AV said AUC=0.6554, meaningful shift. Top shift drivers: electricity, distance_to_river,
ndvi, ndwi, road_quality.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import BallTree
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import minimize_scalar
import catboost as cb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "submissions"
ART = ROOT / "data" / "processed" / "artifacts" / "artifacts_v7_1"
ART2 = ROOT / "data" / "processed" / "artifacts" / "artifacts_v7_2"
ART2.mkdir(exist_ok=True)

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


# --- Load ---
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
for df in (train, test):
    df["nearest_evac_km"] = pd.to_numeric(df["nearest_evac_km"], errors="coerce")

# Pseudo-labels from v7.1 aggressive submission
sub = pd.read_csv(OUT / "v7_1_aggressive.csv")
test = test.merge(sub.rename(columns={TARGET: "pseudo"}), on=ID, how="left")
print(f"Train: {train.shape}  Test (+pseudo): {test.shape}  "
      f"pseudo mean={test['pseudo'].mean():.3f}")

# Adversarial weights
train_likeness = np.load(ART / "train_test_likeness.npy")
# Normalise so mean weight = 1; reweighting train rows by p(test|x)/(1-p(test|x)) is the
# importance-sampling form but with AUC ~0.66 the raw ratios blow up. Use a softer scheme:
# weight = clip(likeness / mean_likeness, 0.3, 3.0). Keeps gradient information broad.
raw_w = train_likeness / train_likeness.mean()
adv_w = np.clip(raw_w, 0.3, 3.0)
print(f"Adversarial weights: mean={adv_w.mean():.3f} min={adv_w.min():.3f} "
      f"max={adv_w.max():.3f}")

# --- Feature engineering (same as v7.1) ---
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

DIST_STAT_COLS = ["historical_flood_count", "rainfall_7d_mm", "monthly_rainfall_mm",
                  "infrastructure_score", "elevation_m", "distance_to_river_m",
                  "drainage_index", "ndwi", "population_density_per_km2"]
for col in DIST_STAT_COLS:
    if col not in train.columns: continue
    grp = train.groupby("district")[col]
    mean_map, std_map = grp.mean(), grp.std()
    gm, gs = train[col].mean(), train[col].std()
    for df in (train, test):
        df[f"district_{col}_mean"] = df["district"].map(mean_map).fillna(gm)
        df[f"district_{col}_std"] = df["district"].map(std_map).fillna(gs)

for raw, ref in [("elevation_m", "district_elevation_m_mean"),
                 ("distance_to_river_m", "district_distance_to_river_m_mean"),
                 ("rainfall_7d_mm", "district_rainfall_7d_mm_mean"),
                 ("infrastructure_score", "district_infrastructure_score_mean"),
                 ("drainage_index", "district_drainage_index_mean")]:
    if raw in train.columns and ref in train.columns:
        for df in (train, test):
            df[f"rel_{raw}"] = df[raw] - df[ref]

for df in (train, test):
    df["rainfall_district_zscore"] = (
        (df["rainfall_7d_mm"] - df["district_rainfall_7d_mm_mean"])
        / (df["district_rainfall_7d_mm_std"] + 0.01))

drain_min, drain_max = train["drainage_index"].min(), train["drainage_index"].max()
drain_median = train["drainage_index"].median()
for df in (train, test):
    drain = df["drainage_index"].fillna(drain_median)
    sat = df["monthly_rainfall_mm"].fillna(0) * (1 - (drain - drain_min) / (drain_max - drain_min + 1e-9))
    df["catchment_saturation_proxy"] = sat
    df["compound_flood_risk"] = (df["rainfall_7d_mm"].fillna(0) * sat) / (df["elevation_m"].fillna(0).clip(lower=0) + 1)
    df["historical_risk_amplifier"] = (df["historical_flood_count"].fillna(0) + 1) * sat
    df["evacuation_risk"] = df["nearest_evac_km"].fillna(10) / (df["infrastructure_score"].fillna(50) + 0.1)
    df["triple_risk"] = (df["rainfall_7d_mm"].fillna(0) * df["historical_flood_count"].fillna(0) * df["low_elevation_flag"])

RANK_COLS = ["rainfall_7d_mm", "monthly_rainfall_mm", "elevation_m",
             "distance_to_river_m", "drainage_index", "historical_flood_count"]
all_df = pd.concat([train.assign(_src="tr"), test.assign(_src="te")], ignore_index=True)
for col in RANK_COLS:
    if col not in all_df.columns: continue
    all_df[f"{col}_district_rank"] = all_df.groupby("district")[col].rank(pct=True, method="average")
train_part = all_df[all_df["_src"] == "tr"].drop(columns="_src").reset_index(drop=True)
test_part = all_df[all_df["_src"] == "te"].drop(columns="_src").reset_index(drop=True)
new_rank_cols = [f"{c}_district_rank" for c in RANK_COLS if c in train.columns]
for c in new_rank_cols:
    train[c] = train_part[c].values
    test[c] = test_part[c].values

all_coords = pd.concat([train[["latitude", "longitude"]], test[["latitude", "longitude"]]])
all_coords = all_coords.fillna(all_coords.median())
dbscan = DBSCAN(eps=3.0 / 6371.0, min_samples=20, algorithm="ball_tree", metric="haversine")
labels = dbscan.fit_predict(np.radians(all_coords.values))
train["is_isolated_location"] = (labels[:len(train)] == -1).astype(int)
test["is_isolated_location"] = (labels[len(train):] == -1).astype(int)

coords_train = train[["latitude", "longitude"]].fillna(train[["latitude", "longitude"]].median())
spatial_groups = KMeans(n_clusters=N_SPATIAL_CLUSTERS, random_state=SEED, n_init=10).fit_predict(coords_train)
lat_med = pd.concat([train["latitude"], test["latitude"]]).median()
lon_med = pd.concat([train["longitude"], test["longitude"]]).median()
coords_train_full = np.radians(train[["latitude", "longitude"]].fillna({"latitude": lat_med, "longitude": lon_med}).values)
coords_test_full = np.radians(test[["latitude", "longitude"]].fillna({"latitude": lat_med, "longitude": lon_med}).values)

DROP_COLS = [ID, TARGET, "pseudo", "generation_date", "place_name", "reason_not_good_to_live",
             "is_good_to_live", "is_synthetic", "flood_occurrence_current_event",
             "inundation_area_sqm",
             "distance_to_river_m_log1p", "population_density_per_km2_log1p",
             "rainfall_7d_mm_log1p", "monthly_rainfall_mm_log1p",
             "nearest_hospital_km_log1p", "nearest_evac_km_log1p",
             "elevation_m_yeojohnson", "drainage_index_yeojohnson",
             "ndvi_qmap", "ndwi_qmap", "built_up_percent_qmap",
             "water_presence_flag"]
KNN_FEATS = [f"knn_target_k{k}" for k in KNN_KS]
features = [c for c in train.columns if c not in DROP_COLS and c in test.columns] + KNN_FEATS
cat_cols = [c for c in features if c in train.columns and not pd.api.types.is_numeric_dtype(train[c])]
print(f"Features: {len(features)}  |  Categoricals: {len(cat_cols)}")

for c in KNN_FEATS:
    train[c] = np.nan
    test[c] = 0.0

X_full = train[features].copy()
y = train[TARGET].astype(float)
X_test_full = test[features].copy()
y_pseudo = test["pseudo"].values

TE_SOURCE_COLS = [c for c in ["district", "soil_type", "landcover", "urban_rural"] if c in features]


def per_fold_te(tr_vals, va_vals, te_vals, y_tr):
    df_tr = pd.DataFrame({"col": tr_vals, "y": y_tr.values})
    mp = df_tr.groupby("col")["y"].mean()
    gm = y_tr.mean()
    return (pd.Series(tr_vals).map(mp).fillna(gm).values,
            pd.Series(va_vals).map(mp).fillna(gm).values,
            pd.Series(te_vals).map(mp).fillna(gm).values)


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


cat_params_rmse = dict(
    loss_function="RMSE", learning_rate=0.04816260673412846, depth=5,
    l2_leaf_reg=3.0250412944125444, bagging_temperature=0.909674891937747,
    random_strength=2.5943417914394113, border_count=40,
    min_data_in_leaf=5, iterations=3000, early_stopping_rounds=100,
    verbose=0, task_type="CPU", random_seed=SEED,
)
cat_params_mae = {**cat_params_rmse, "loss_function": "MAE"}


# --- CV loop with pseudo-labeling ---
gkf = GroupKFold(n_splits=N_FOLDS)
oof_pl = {k: np.zeros(len(X_full)) for k in ["cat_rmse_pl", "cat_mae_pl"]}
tst_pl = {k: np.zeros(len(X_test_full)) for k in oof_pl}

print("\nTraining CAT-RMSE + CAT-MAE with pseudo-labels & adv weights...")
for fold, (tr, va) in enumerate(gkf.split(X_full, y, groups=spatial_groups), 1):
    print(f"\n--- Fold {fold} ---")
    Xtr_raw = X_full.iloc[tr].copy()
    Xva_raw = X_full.iloc[va].copy()
    Xte_raw = X_test_full.copy()
    ytr, yva = y.iloc[tr], y.iloc[va]
    w_tr = adv_w[tr]

    # KNN target features (built from TRAIN-fold targets only; no test leak)
    tree = BallTree(coords_train_full[tr], metric="haversine")
    for k in KNN_KS:
        dist_va, idx_va = tree.query(coords_train_full[va], k=k)
        dist_te, idx_te = tree.query(coords_test_full, k=k)
        knn_va = ytr.values[idx_va].mean(axis=1)
        knn_te = ytr.values[idx_te].mean(axis=1)
        dist_tr, idx_tr = tree.query(coords_train_full[tr], k=k + 1)
        knn_tr = ytr.values[idx_tr[:, 1:]].mean(axis=1)
        Xtr_raw[f"knn_target_k{k}"] = knn_tr
        Xva_raw[f"knn_target_k{k}"] = knn_va
        Xte_raw[f"knn_target_k{k}"] = knn_te

    # TE built on TRAIN fold only (no leak from test pseudo)
    for col in TE_SOURCE_COLS:
        tr_te, va_te, te_te = per_fold_te(
            Xtr_raw[col].values, Xva_raw[col].values, Xte_raw[col].values, ytr)
        Xtr_raw[f"{col}_te"] = tr_te
        Xva_raw[f"{col}_te"] = va_te
        Xte_raw[f"{col}_te"] = te_te

    Xtr_e, Xva_e, Xte_e = encode_train_apply(Xtr_raw, Xva_raw, Xte_raw, cat_cols)

    # AUGMENT training: concat train fold + ALL test with pseudo-labels
    X_aug = pd.concat([Xtr_e, Xte_e], ignore_index=True)
    y_aug = np.concatenate([ytr.values, y_pseudo])
    w_aug = np.concatenate([w_tr, np.ones(len(Xte_e))])

    cat_idx = [X_aug.columns.tolist().index(c) for c in cat_cols if c in X_aug.columns]

    # CAT-RMSE pseudo-labeled
    m = cb.CatBoostRegressor(**cat_params_rmse, cat_features=cat_idx)
    m.fit(X_aug, y_aug, sample_weight=w_aug,
          eval_set=(Xva_e, yva), use_best_model=True)
    oof_pl["cat_rmse_pl"][va] = m.predict(Xva_e)
    tst_pl["cat_rmse_pl"] += m.predict(Xte_e) / N_FOLDS
    print(f"  CAT RMSE+PL  RMSE={np.sqrt(mean_squared_error(yva, oof_pl['cat_rmse_pl'][va])):.5f}")

    # CAT-MAE pseudo-labeled
    m = cb.CatBoostRegressor(**cat_params_mae, cat_features=cat_idx)
    m.fit(X_aug, y_aug, sample_weight=w_aug,
          eval_set=(Xva_e, yva), use_best_model=True)
    oof_pl["cat_mae_pl"][va] = m.predict(Xva_e)
    tst_pl["cat_mae_pl"] += m.predict(Xte_e) / N_FOLDS
    print(f"  CAT MAE+PL   RMSE={np.sqrt(mean_squared_error(yva, oof_pl['cat_mae_pl'][va])):.5f}")


# Save
for k in oof_pl:
    np.save(ART2 / f"oof_{k}.npy", oof_pl[k])
    np.save(ART2 / f"tst_{k}.npy", tst_pl[k])

# Load v7.1 OOF for XGB and CAT-Huber
oof_v71 = {
    "cat_rmse":  np.load(ART / "oof_cat_rmse.npy"),
    "cat_mae":   np.load(ART / "oof_cat_mae.npy"),
    "cat_huber": np.load(ART / "oof_cat_huber.npy"),
    "xgb":       np.load(ART / "oof_xgb.npy"),
}
tst_v71 = {
    "cat_rmse":  np.load(ART / "tst_cat_rmse.npy"),
    "cat_mae":   np.load(ART / "tst_cat_mae.npy"),
    "cat_huber": np.load(ART / "tst_cat_huber.npy"),
    "xgb":       np.load(ART / "tst_xgb.npy"),
}

# Pool for Caruana: keep both v7.1 (no-PL) and PL variants — let it pick
oof_all = {**oof_v71, **oof_pl}
tst_all = {**tst_v71, **tst_pl}

print("\n" + "=" * 70)
print("Per-model OOF scores")
print("=" * 70)
for k in oof_all:
    rmse = np.sqrt(mean_squared_error(y, oof_all[k]))
    cm = custom_metric(y, oof_all[k])
    print(f"  {k:14s}  RMSE={rmse:.5f}  custom={cm:.5f}  std={oof_all[k].std():.4f}")


def caruana_select(oof_dict, y_true, n_iters=80, n_bags=15, seed=SEED):
    keys = list(oof_dict.keys())
    oof_mat = np.stack([oof_dict[k] for k in keys], axis=1)
    N, M = oof_mat.shape
    rng = np.random.default_rng(seed)
    counts_bag = np.zeros(M)
    for _ in range(n_bags):
        rows = rng.choice(N, N, replace=True)
        y_b = y_true[rows]
        cur = np.zeros(N); counts = np.zeros(M)
        for it in range(n_iters):
            best_m, best_score = None, np.inf
            for m in range(M):
                trial = (cur * it + oof_mat[rows, m]) / (it + 1)
                s = custom_metric(y_b, trial)
                if s < best_score: best_score, best_m = s, m
            cur = (cur * it + oof_mat[rows, best_m]) / (it + 1)
            counts[best_m] += 1
        counts_bag += counts / counts.sum()
    weights = counts_bag / counts_bag.sum()
    return dict(zip(keys, weights)), weights


print("\n" + "=" * 70)
print("Caruana blend (v7.1 + PL candidates)")
print("=" * 70)
weights_dict, w_vec = caruana_select(oof_all, y.values)
for k, w in weights_dict.items():
    print(f"  {k:14s}  w={w:.4f}")

oof_blend = sum(w_vec[i] * oof_all[k] for i, k in enumerate(oof_all))
test_blend = sum(w_vec[i] * tst_all[k] for i, k in enumerate(tst_all))
print(f"\nBlend OOF RMSE  : {np.sqrt(mean_squared_error(y, oof_blend)):.5f}")
print(f"Blend OOF custom: {custom_metric(y, oof_blend):.5f}")
print(f"Pred std        : {oof_blend.std():.4f}  (target std = {y.std():.4f})")

# Linear calibration
mean_pred = oof_blend.mean()
res_lin = minimize_scalar(
    lambda f: custom_metric(y, np.clip(mean_pred + (oof_blend - mean_pred) * f, 0, 1)),
    bounds=(0.5, 8.0), method="bounded", options={"xatol": 1e-3})
best_factor = res_lin.x
oof_linear = np.clip(mean_pred + (oof_blend - mean_pred) * best_factor, 0, 1)
test_linear = np.clip(test_blend.mean() + (test_blend - test_blend.mean()) * best_factor, 0, 1)
print(f"Linear cal (factor={best_factor:.3f}): custom={custom_metric(y, oof_linear):.5f}")

# Spatial smoothing
ref_tree = BallTree(coords_train_full, metric="haversine")
_, idx_smooth_train = ref_tree.query(coords_train_full, k=21)
knn_smooth_train = y.values[idx_smooth_train[:, 1:]].mean(axis=1)
_, idx_smooth_test = ref_tree.query(coords_test_full, k=20)
knn_smooth_test = y.values[idx_smooth_test].mean(axis=1)

best_w, best_score = 0.0, custom_metric(y, oof_linear)
for w in np.linspace(0, 0.30, 31):
    cand = np.clip((1 - w) * oof_linear + w * knn_smooth_train, 0, 1)
    s = custom_metric(y, cand)
    if s < best_score: best_score, best_w = s, w
print(f"Best smoothing w: {best_w:.3f}  custom={best_score:.5f}")

oof_final = np.clip((1 - best_w) * oof_linear + best_w * knn_smooth_train, 0, 1)
test_final = np.clip((1 - best_w) * test_linear + best_w * knn_smooth_test, 0, 1)

# Write
sub = pd.DataFrame({ID: test[ID], TARGET: test_final})
sub.to_csv(OUT / "v7_2_aggressive.csv", index=False)
print(f"\nWrote {OUT / 'v7_2_aggressive.csv'}")

print("\n" + "=" * 70)
print("Summary")
print("=" * 70)
print(f"v7  LB              : 0.38332")
print(f"v7.1 final  OOF cm  : 0.40747")
print(f"v7.2 final  OOF cm  : {custom_metric(y, oof_final):.5f}")
print(f"Delta v7.1 -> v7.2  : {custom_metric(y, oof_final) - 0.40747:+.5f}")
print("Done.")
