"""v11 = full FE round on top of v9's pipeline, trained synth-only.

Compared to v9, v11 adds the following feature engineering:
  - Multi-resolution geo clusters: KMeans-10, KMeans-25, KMeans-50 fit on
    train+test coordinates.
  - Elevation threshold ladder: binary flags at <2m and <5m (v9 already has
    <10m via `low_elevation_flag`).
  - River distance threshold ladder: binary flags at <100, <250, <1000m
    (v9 already has <500m via `close_river_flag`).
  - Smoothed Bayesian target encoding at alpha in {5, 20, 50} for each of
    {district, soil_type, landcover, urban_rural}, computed per-fold alongside
    the raw per-fold TE that v9 already produces.
  - Re-includes `flood_occurrence_yes` and `inundation_area_log1p` as
    features. v9's ablation found these directionally positive but below
    the fold-to-fold noise threshold; with more features around them, the
    weak signal may surface.

Compared to v9, v11 changes the training setup:
  - **Synth-only training.** Rows where `is_synthetic` is null in train are
    dropped before training. The test set is 100% `is_synthetic == True`, so
    these 802 train rows are out-of-distribution (verified by adversarial
    validation: null-vs-test AUC = 0.978 vs synth-vs-test AUC = 0.640). All
    OOF and final-fit metrics are over the remaining 20,084 synth rows.
  - **No ablation phase.** v11 commits to the post-v9 feature set rather than
    re-running the 4-way ablation over occurrence/inundation/rainfall-clip.
  - The Ridge baseline is dropped; v9's number is the floor and doesn't
    change with feature additions of this size.

Outputs (under data/processed/artifacts/artifacts_v11):
  oof_{cat_mae,cat_rmse,cat_huber,xgb,lgb}.npy   -- length 20084 (synth-only)
  tst_{cat_mae,cat_rmse,cat_huber,xgb,lgb}.npy   -- length 5300
  oof_blend.npy, tst_blend.npy
  oof_final.npy, tst_final.npy                    -- isotonic-calibrated
  y.npy                                           -- length 20084
  synth_mask.npy                                  -- length 20886 boolean
  district_groups.npy                             -- length 20084
  blend_weights.json, fold_metrics.json

  submissions/v11_main.csv
"""
from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN, KMeans
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder

import catboost as cb
import xgboost as xgb
import lightgbm as lgb


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "submissions"
ART = ROOT / "data" / "processed" / "artifacts" / "artifacts_v11"
ART_V71 = ROOT / "data" / "processed" / "artifacts" / "artifacts_v7_1"
MODELS = ROOT / "models"
OUT.mkdir(exist_ok=True)
ART.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(exist_ok=True)

TARGET = "flood_risk_score"
ID = "record_id"
N_FOLDS = 5
SEED = 42

CAT_BASE = dict(
    learning_rate=0.0482,
    depth=5,
    l2_leaf_reg=3.03,
    bagging_temperature=0.91,
    random_strength=2.59,
    border_count=128,
    min_data_in_leaf=5,
    iterations=3000,
    early_stopping_rounds=100,
    task_type="GPU",
    verbose=0,
)

XGB_BASE = dict(
    objective="reg:squarederror",
    eval_metric="rmse",
    learning_rate=0.04,
    max_depth=6,
    min_child_weight=8.0,
    subsample=0.8,
    colsample_bytree=0.6,
    colsample_bylevel=0.6,
    reg_alpha=0.5,
    reg_lambda=1.5,
    gamma=0.5,
    n_estimators=3000,
    early_stopping_rounds=100,
    tree_method="hist",
    device="cuda",
    verbosity=0,
)

LGB_BASE = dict(
    objective="regression",
    metric="rmse",
    learning_rate=0.04,
    num_leaves=63,
    max_depth=-1,
    min_data_in_leaf=20,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=5,
    lambda_l1=0.1,
    lambda_l2=0.5,
    n_estimators=3000,
    verbose=-1,
    n_jobs=-1,
)


def cm(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    mae = mean_absolute_error(y, p)
    rmse = mean_squared_error(y, p) ** 0.5
    r2 = r2_score(y, p)
    return (mae + rmse) / 2 * (1 + max(0, 1 - r2))


def cm_components(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    return dict(
        mae=float(mean_absolute_error(y, p)),
        rmse=float(mean_squared_error(y, p) ** 0.5),
        r2=float(r2_score(y, p)),
        cm=float(cm(y, p)),
    )


def cm_weighted(y, p, w):
    w = np.asarray(w, dtype=float)
    w = w / w.mean()
    res = np.asarray(p) - np.asarray(y)
    mae = np.average(np.abs(res), weights=w)
    rmse = np.sqrt(np.average(res ** 2, weights=w))
    y_w_mean = np.average(y, weights=w)
    ss_res = np.average(res ** 2, weights=w)
    ss_tot = np.average((np.asarray(y) - y_w_mean) ** 2, weights=w)
    r2 = 1 - ss_res / ss_tot
    return float((mae + rmse) / 2 * (1 + max(0, 1 - r2)))


DROP_BASE_LEAKAGE = [
    ID, TARGET, "generation_date", "place_name", "reason_not_good_to_live",
    "is_good_to_live", "is_synthetic",
    "distance_to_river_m_log1p", "population_density_per_km2_log1p",
    "rainfall_7d_mm_log1p", "monthly_rainfall_mm_log1p",
    "nearest_hospital_km_log1p", "nearest_evac_km_log1p",
    "elevation_m_yeojohnson", "drainage_index_yeojohnson",
    "ndvi_qmap", "ndwi_qmap", "built_up_percent_qmap",
    "water_presence_flag",
]


def build_features(include_occurrence_inundation: bool = True):
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    for df in (train, test):
        df["nearest_evac_km"] = pd.to_numeric(df["nearest_evac_km"], errors="coerce")

    for df in (train, test):
        df["flood_occurrence_yes"] = (
            df["flood_occurrence_current_event"].astype(str).eq("Yes").astype(int)
        )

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

    # v9's pairwise interactions, augmented with threshold ladders (v11).
    def add_interactions(df):
        df = df.copy()
        df["rain_x_flood_count"] = df["rainfall_7d_mm"].fillna(0) * df["historical_flood_count"].fillna(0)
        df["elevation_x_river"] = df["elevation_m"].fillna(0) * (1 / (df["distance_to_river_m"].fillna(1000) + 1))
        df["rain_ratio"] = df["rainfall_7d_mm"].fillna(0) / (df["monthly_rainfall_mm"].fillna(1) + 1)
        df["risk_density"] = df["historical_flood_count"].fillna(0) * df["population_density_per_km2"].fillna(0)
        df["infra_x_evac"] = df["infrastructure_score"].fillna(50) / (df["nearest_evac_km"].fillna(10) + 1)
        df["ndwi_x_rain"] = df["ndwi"].fillna(0) * df["rainfall_7d_mm"].fillna(0)
        # Elevation ladder (v11)
        df["elev_lt_2m"] = (df["elevation_m"].fillna(100) < 2).astype(int)
        df["elev_lt_5m"] = (df["elevation_m"].fillna(100) < 5).astype(int)
        df["low_elevation_flag"] = (df["elevation_m"].fillna(100) < 10).astype(int)
        # River distance ladder (v11)
        df["river_lt_100m"] = (df["distance_to_river_m"].fillna(9999) < 100).astype(int)
        df["river_lt_250m"] = (df["distance_to_river_m"].fillna(9999) < 250).astype(int)
        df["close_river_flag"] = (df["distance_to_river_m"].fillna(9999) < 500).astype(int)
        df["river_lt_1000m"] = (df["distance_to_river_m"].fillna(9999) < 1000).astype(int)
        return df

    train = add_interactions(train)
    test = add_interactions(test)

    # District statistics (computed on TRAIN only, no test leakage).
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

    drain_min = train["drainage_index"].min()
    drain_max = train["drainage_index"].max()
    drain_median = train["drainage_index"].median()
    for df in (train, test):
        drain = df["drainage_index"].fillna(drain_median)
        sat = df["monthly_rainfall_mm"].fillna(0) * (
            1 - (drain - drain_min) / (drain_max - drain_min + 1e-9)
        )
        df["catchment_saturation_proxy"] = sat
        df["compound_flood_risk"] = (
            (df["rainfall_7d_mm"].fillna(0) * sat)
            / (df["elevation_m"].fillna(0).clip(lower=0) + 1)
        )
        df["historical_risk_amplifier"] = (
            (df["historical_flood_count"].fillna(0) + 1) * sat
        )
        df["evacuation_risk"] = (
            df["nearest_evac_km"].fillna(10) / (df["infrastructure_score"].fillna(50) + 0.1)
        )
        df["triple_risk"] = (
            df["rainfall_7d_mm"].fillna(0)
            * df["historical_flood_count"].fillna(0)
            * df["low_elevation_flag"]
        )

    # Within-district percentile ranks (kept from v9; flagged as uncertain).
    RANK_COLS = [
        "rainfall_7d_mm", "monthly_rainfall_mm", "elevation_m",
        "distance_to_river_m", "drainage_index", "historical_flood_count",
    ]
    all_df = pd.concat([train.assign(_src="tr"), test.assign(_src="te")], ignore_index=True)
    for col in RANK_COLS:
        if col not in all_df.columns:
            continue
        all_df[f"{col}_district_rank"] = (
            all_df.groupby("district")[col].rank(pct=True, method="average")
        )
    train_part = all_df[all_df["_src"] == "tr"].drop(columns="_src").reset_index(drop=True)
    test_part = all_df[all_df["_src"] == "te"].drop(columns="_src").reset_index(drop=True)
    for c in [f"{x}_district_rank" for x in RANK_COLS if x in train.columns]:
        train[c] = train_part[c].values
        test[c] = test_part[c].values

    # DBSCAN isolation (haversine over coords).
    all_coords = pd.concat([train[["latitude", "longitude"]], test[["latitude", "longitude"]]])
    all_coords = all_coords.fillna(all_coords.median())
    dbscan = DBSCAN(eps=3.0 / 6371.0, min_samples=20, algorithm="ball_tree", metric="haversine")
    labels = dbscan.fit_predict(np.radians(all_coords.values))
    train["is_isolated_location"] = (labels[: len(train)] == -1).astype(int)
    test["is_isolated_location"] = (labels[len(train):] == -1).astype(int)

    # Multi-resolution KMeans clusters (v11). Fit on train+test combined coords.
    coords_for_km = all_coords.values
    for k in (10, 25, 50):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(coords_for_km)
        train[f"geo_cluster_k{k}"] = km[: len(train)]
        test[f"geo_cluster_k{k}"] = km[len(train):]

    for df in (train, test):
        df["inundation_area_log1p"] = np.log1p(df["inundation_area_sqm"].clip(lower=0))

    district_groups_full = train["district"].fillna("__UNKNOWN_DISTRICT__").astype(str).values
    is_synth_full = (train["is_synthetic"] == True).to_numpy()

    drop_cols = list(DROP_BASE_LEAKAGE)
    drop_cols.append("flood_occurrence_current_event")
    if not include_occurrence_inundation:
        drop_cols += ["flood_occurrence_yes", "inundation_area_sqm", "inundation_area_log1p"]

    features = [c for c in train.columns if c not in drop_cols and c in test.columns]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]

    X = train[features].copy()
    y = train[TARGET].astype(float)
    X_test = test[features].copy()
    test_ids = test[ID].values

    return X, y, X_test, test_ids, features, cat_cols, district_groups_full, is_synth_full


def per_fold_te(tr_vals, va_vals, te_vals, y_tr, alpha: float | None = None):
    """Per-fold target encoding. If `alpha` is None, raw category mean. If alpha>0,
    Bayesian smoothing toward the train-fold global mean."""
    df_tr = pd.DataFrame({"col": tr_vals, "y": y_tr.values if hasattr(y_tr, 'values') else y_tr})
    grp = df_tr.groupby("col")["y"]
    gm = df_tr["y"].mean()
    if alpha is None:
        m = grp.mean()
        out = m
    else:
        m = grp.mean()
        n = grp.count()
        out = (n * m + alpha * gm) / (n + alpha)
    return (
        pd.Series(tr_vals).map(out).fillna(gm).values,
        pd.Series(va_vals).map(out).fillna(gm).values,
        pd.Series(te_vals).map(out).fillna(gm).values,
    )


def encode_categoricals(X_train, X_val, X_test, cols):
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
        Xt[c] = le.transform(tr)
        Xv[c] = le.transform(va)
        Xe[c] = le.transform(te)
    return Xt, Xv, Xe


TE_COLS = ["district", "soil_type", "landcover", "urban_rural"]
TE_ALPHAS = (5, 20, 50)


def fold_prepare(X, y, X_test, tr, va, cat_cols):
    Xtr_raw = X.iloc[tr].copy()
    Xva_raw = X.iloc[va].copy()
    Xte_raw = X_test.copy()
    ytr = y.iloc[tr]
    for col in TE_COLS:
        if col not in X.columns:
            continue
        tr_te, va_te, te_te = per_fold_te(
            Xtr_raw[col].values, Xva_raw[col].values, Xte_raw[col].values, ytr,
        )
        Xtr_raw[f"{col}_te"] = tr_te
        Xva_raw[f"{col}_te"] = va_te
        Xte_raw[f"{col}_te"] = te_te
        for alpha in TE_ALPHAS:
            tr_te, va_te, te_te = per_fold_te(
                Xtr_raw[col].values, Xva_raw[col].values, Xte_raw[col].values, ytr, alpha=alpha,
            )
            Xtr_raw[f"{col}_te_a{alpha}"] = tr_te
            Xva_raw[f"{col}_te_a{alpha}"] = va_te
            Xte_raw[f"{col}_te_a{alpha}"] = te_te
    Xtr, Xva, Xte = encode_categoricals(Xtr_raw, Xva_raw, Xte_raw, cat_cols)
    return Xtr, Xva, Xte


def cv_cat(loss, X, y, X_test, splits, cat_cols, av_w, label=""):
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    fold_metrics = []
    for fold, (tr, va) in enumerate(splits, 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols)
        cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
        params = dict(CAT_BASE)
        params["loss_function"] = "Huber:delta=0.15" if loss == "Huber" else loss
        params["random_seed"] = SEED
        m = cb.CatBoostRegressor(**params, cat_features=cat_idx)
        m.fit(Xtr, y.iloc[tr], eval_set=(Xva, y.iloc[va]), use_best_model=True)
        p_va = m.predict(Xva)
        p_te = m.predict(Xte)
        oof[va] = p_va
        tst += p_te / len(splits)
        comp = cm_components(y.iloc[va].values, p_va)
        comp["cm_w"] = cm_weighted(y.iloc[va].values, p_va, av_w[va])
        comp["fold"] = fold
        fold_metrics.append(comp)
        print(f"    {label} CAT-{loss} fold {fold}  RMSE={comp['rmse']:.5f}  cm={comp['cm']:.5f}  cm_w={comp['cm_w']:.5f}")
    return oof, tst, fold_metrics


def cv_xgb(X, y, X_test, splits, cat_cols, av_w, label=""):
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    fold_metrics = []
    for fold, (tr, va) in enumerate(splits, 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols)
        params = dict(XGB_BASE)
        params["random_state"] = SEED
        m = xgb.XGBRegressor(**params)
        m.fit(Xtr, y.iloc[tr], eval_set=[(Xva, y.iloc[va])], verbose=False)
        p_va = m.predict(Xva)
        p_te = m.predict(Xte)
        oof[va] = p_va
        tst += p_te / len(splits)
        comp = cm_components(y.iloc[va].values, p_va)
        comp["cm_w"] = cm_weighted(y.iloc[va].values, p_va, av_w[va])
        comp["fold"] = fold
        fold_metrics.append(comp)
        print(f"    {label} XGB fold {fold}  RMSE={comp['rmse']:.5f}  cm={comp['cm']:.5f}  cm_w={comp['cm_w']:.5f}")
    return oof, tst, fold_metrics


def cv_lgb(X, y, X_test, splits, cat_cols, av_w, label=""):
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    fold_metrics = []
    for fold, (tr, va) in enumerate(splits, 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols)
        cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
        params = dict(LGB_BASE)
        params["random_state"] = SEED
        params["feature_fraction_seed"] = SEED
        params["bagging_seed"] = SEED
        params["data_random_seed"] = SEED
        m = lgb.LGBMRegressor(**params)
        m.fit(
            Xtr, y.iloc[tr],
            eval_set=[(Xva, y.iloc[va])],
            categorical_feature=cat_idx,
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        p_va = m.predict(Xva)
        p_te = m.predict(Xte)
        oof[va] = p_va
        tst += p_te / len(splits)
        comp = cm_components(y.iloc[va].values, p_va)
        comp["cm_w"] = cm_weighted(y.iloc[va].values, p_va, av_w[va])
        comp["fold"] = fold
        fold_metrics.append(comp)
        print(f"    {label} LGB fold {fold}  RMSE={comp['rmse']:.5f}  cm={comp['cm']:.5f}  cm_w={comp['cm_w']:.5f}")
    return oof, tst, fold_metrics


def caruana_with_floor(oof_dict, y_true, av_w, floor=0.05, n_iters=120, n_bags=25, seed=42):
    keys = list(oof_dict.keys())
    oof_mat = np.stack([oof_dict[k] for k in keys], axis=1)
    N, M = oof_mat.shape
    rng = np.random.default_rng(seed)
    counts_bag = np.zeros(M)
    for _ in range(n_bags):
        rows = rng.choice(N, N, replace=True)
        y_b = y_true[rows]
        w_b = av_w[rows]
        cur = np.zeros(N)
        counts = np.zeros(M)
        for it in range(n_iters):
            best_m, best_s = None, np.inf
            for m in range(M):
                trial = (cur * it + oof_mat[rows, m]) / (it + 1)
                s = cm_weighted(y_b, trial, w_b)
                if s < best_s:
                    best_s, best_m = s, m
            cur = (cur * it + oof_mat[rows, best_m]) / (it + 1)
            counts[best_m] += 1
        counts_bag += counts / counts.sum()
    raw = counts_bag / counts_bag.sum()
    if floor > 0:
        n_models = len(raw)
        floored = floor * np.ones(n_models) + (1 - n_models * floor) * raw
        floored = np.clip(floored, 0, None)
        floored = floored / floored.sum()
    else:
        floored = raw
    return dict(zip(keys, floored)), floored


def nested_isotonic_oof(oof_blend, y, district_groups, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    out = np.zeros_like(oof_blend)
    for tr, va in gkf.split(oof_blend, y, groups=district_groups):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(oof_blend[tr], y[tr])
        out[va] = iso.predict(oof_blend[va])
    return out


def main():
    print("=" * 70)
    print("v11 PIPELINE (full FE round, synth-only training)")
    print("=" * 70)

    if not (ART_V71 / "train_test_likeness.npy").exists():
        raise SystemExit("Run src/adversarial_validation.py first to produce train_test_likeness.npy")
    train_likeness_full = np.load(ART_V71 / "train_test_likeness.npy")

    X_full, y_full, X_test, test_ids, features, cat_cols, district_groups_full, synth_mask = build_features(
        include_occurrence_inundation=True,
    )
    print(f"  features={len(features)}  cat={len(cat_cols)}  X_full={X_full.shape}")
    print(f"  synth rows: {synth_mask.sum()}  null rows: {(~synth_mask).sum()}")

    # Synth-only filter applied at training time.
    X = X_full.loc[synth_mask].reset_index(drop=True)
    y = y_full.loc[synth_mask].reset_index(drop=True)
    district_groups = district_groups_full[synth_mask]
    train_likeness = train_likeness_full[synth_mask]
    av_w = np.clip(train_likeness / train_likeness.mean(), 0.3, 3.0)
    print(f"  post-filter X={X.shape}  AV weight mean={av_w.mean():.3f}  std={av_w.std():.3f}")

    gkf = GroupKFold(n_splits=N_FOLDS)
    splits = list(gkf.split(np.zeros(len(y)), y, groups=district_groups))
    print(f"  folds: {[(len(tr), len(va)) for tr, va in splits]}")

    print("\n" + "=" * 70)
    print("Base model CV")
    print("=" * 70)
    oof = {}
    tst = {}
    fold_metrics = {}

    print("\n  CAT-MAE:")
    oof["cat_mae"], tst["cat_mae"], fold_metrics["cat_mae"] = cv_cat("MAE", X, y, X_test, splits, cat_cols, av_w)
    print("\n  CAT-RMSE:")
    oof["cat_rmse"], tst["cat_rmse"], fold_metrics["cat_rmse"] = cv_cat("RMSE", X, y, X_test, splits, cat_cols, av_w)
    print("\n  CAT-Huber:")
    oof["cat_huber"], tst["cat_huber"], fold_metrics["cat_huber"] = cv_cat("Huber", X, y, X_test, splits, cat_cols, av_w)
    print("\n  XGB:")
    oof["xgb"], tst["xgb"], fold_metrics["xgb"] = cv_xgb(X, y, X_test, splits, cat_cols, av_w)
    print("\n  LGB:")
    oof["lgb"], tst["lgb"], fold_metrics["lgb"] = cv_lgb(X, y, X_test, splits, cat_cols, av_w)

    for k in oof:
        np.save(ART / f"oof_{k}.npy", oof[k])
        np.save(ART / f"tst_{k}.npy", tst[k])
    np.save(ART / "y.npy", y.values)
    np.save(ART / "synth_mask.npy", synth_mask)
    np.save(ART / "district_groups.npy", district_groups)

    print("\n  Per-model OOF (over 20,084 synth rows):")
    print(f"    {'model':<10s}  {'RMSE':>9s}  {'R2':>8s}  {'cm':>9s}  {'cm_w':>9s}  {'pred_std':>9s}")
    summary_table = []
    for k in oof:
        comp = cm_components(y.values, oof[k])
        wsc = cm_weighted(y.values, oof[k], av_w)
        summary_table.append({"name": k, **comp, "cm_w": wsc, "pred_std": float(oof[k].std())})
        print(f"    {k:<10s}  {comp['rmse']:>9.5f}  {comp['r2']:>8.4f}  {comp['cm']:>9.5f}  {wsc:>9.5f}  {oof[k].std():>9.4f}")

    print("\n" + "=" * 70)
    print("Caruana blend")
    print("=" * 70)
    best_blend = None
    best_score = np.inf
    best_floor = None
    for floor in (0.0, 0.05, 0.10):
        wts, vec = caruana_with_floor(oof, y.values, av_w, floor=floor)
        oof_b = sum(vec[i] * oof[k] for i, k in enumerate(oof))
        score = cm_weighted(y.values, oof_b, av_w)
        wstr = {k: round(float(v), 3) for k, v in wts.items()}
        print(f"  floor={floor:.2f}  cm_w={score:.5f}  weights={wstr}")
        if score < best_score:
            best_score = score
            best_floor = floor
            best_blend = (wts, vec)
    wts, vec = best_blend
    print(f"  PICKED floor={best_floor}")

    oof_blend = sum(vec[i] * oof[k] for i, k in enumerate(oof))
    tst_blend = sum(vec[i] * tst[k] for i, k in enumerate(tst))
    np.save(ART / "oof_blend.npy", oof_blend)
    np.save(ART / "tst_blend.npy", tst_blend)
    with open(ART / "blend_weights.json", "w") as f:
        json.dump({"weights": {k: float(v) for k, v in wts.items()}, "floor": float(best_floor)}, f, indent=2)

    blend_comp = cm_components(y.values, oof_blend)
    blend_w = cm_weighted(y.values, oof_blend, av_w)
    print(f"\n  Blend OOF: RMSE={blend_comp['rmse']:.5f}  R2={blend_comp['r2']:.4f}  cm={blend_comp['cm']:.5f}  cm_w={blend_w:.5f}")

    print("\n" + "=" * 70)
    print("Isotonic calibration")
    print("=" * 70)
    nested = nested_isotonic_oof(oof_blend, y.values, district_groups, n_splits=N_FOLDS)
    nested_comp = cm_components(y.values, nested)
    nested_w = cm_weighted(y.values, nested, av_w)
    print(f"  nested:    cm={nested_comp['cm']:.5f}  cm_w={nested_w:.5f}  R2={nested_comp['r2']:.4f}")

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(oof_blend, y.values)
    oof_final = iso.predict(oof_blend)
    tst_final = iso.predict(np.clip(tst_blend, 0, 1))
    final_comp = cm_components(y.values, oof_final)
    final_w = cm_weighted(y.values, oof_final, av_w)
    print(f"  full-fit:  cm={final_comp['cm']:.5f}  cm_w={final_w:.5f}  R2={final_comp['r2']:.4f}")
    print(f"  optimism gap (full vs nested, AV-weighted): {final_w - nested_w:+.5f}")
    np.save(ART / "oof_final.npy", oof_final)
    np.save(ART / "oof_nested_iso.npy", nested)
    np.save(ART / "tst_final.npy", tst_final)

    with open(ART / "fold_metrics.json", "w") as f:
        json.dump({
            "base_models": fold_metrics,
            "blend_oof": {**blend_comp, "cm_w": blend_w},
            "nested_iso": {**nested_comp, "cm_w": nested_w},
            "full_iso": {**final_comp, "cm_w": final_w},
            "optimism_gap_cm_w": final_w - nested_w,
            "base_summary": summary_table,
        }, f, indent=2)

    sub = pd.DataFrame({ID: test_ids, TARGET: np.clip(tst_final, 0, 1)})
    sub.to_csv(OUT / "v11_main.csv", index=False)
    print(f"\nWrote {OUT / 'v11_main.csv'}")

    print("\n" + "=" * 70)
    print("v11 COMPLETE")
    print("=" * 70)
    print(f"  Final (+iso) honest nested cm_w = {nested_w:.5f}  R²={nested_comp['r2']:.4f}")
    print(f"  v9 reference final nested cm_w  = 0.41452     (from IMPROVEMENTS.md)")
    print(f"  v10 strict honest district cm_w = 0.40275")
    print(f"  v10 aggressive honest district  = 0.40141")


if __name__ == "__main__":
    main()
