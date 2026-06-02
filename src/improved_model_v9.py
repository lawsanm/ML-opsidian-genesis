"""v9 = empirical interrogation of v8's drops, plus the missing Ridge baseline.

Hypothesis to test (from project brief, not asserted by code):
  v8 drops `flood_occurrence_current_event` and `inundation_area_sqm` on a
  "circularity" argument. Both are 100% populated in train AND test, so they
  are not train->test leakage. The target is a continuous SEVERITY score, not
  an event indicator, so dropping them on circularity grounds is unsound. The
  drop must be justified or rejected by group-aware CV under the competition
  metric. v9 measures the delta either way.

Secondary experiments:
  - rainfall_7d_mm has 103 negative values and 820 nulls in train, but 0 of
    each in test. Clip negatives at 0 (data-quality fix that aligns the train
    range with test). Ablate.
  - Stratified-by-target-bin KFold reported next to district GroupKFold to
    diagnose whether the spatial split is leaking structure.
  - Regularised linear (Ridge) baseline on transformed features -- v1..v8 has
    no linear floor, so we don't actually know how much the tree stack buys.

Design rules:
  - Competition metric = (MAE + RMSE) / 2 * (1 + max(0, 1 - R^2)).
  - AV-weighted variant uses v7.1's train_test_likeness as sample weights.
  - District GroupKFold = primary spatial CV (25 districts, K=5 -> 5/fold).
  - All ablation runs share fold splits, single seed, single CAT-MAE config.
  - Final training keeps v6's Optuna-tuned CAT params (proven on LB at 0.38488)
    and reasonable XGB/LGB defaults -- no full Optuna re-run (v8 is still mid-
    Optuna; that's its job, not v9's).
  - Trees see raw + categorical-encoded features only; transformed copies are
    for Ridge.

Outputs:
  artifacts_v9/  ablation_results.json, oof/test arrays, blend weights,
                 shap_summary.png, importance.csv
  models/v9_cat_mae_fold{0..4}.cbm
  submissions/v9_main.csv  (Caruana + isotonic)
  submissions/v9_safe.csv  (70% v9_main + 30% v6_isotonic if present)
"""
from pathlib import Path
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression

import catboost as cb
import xgboost as xgb
import lightgbm as lgb


# ============================================================================
# Constants and IO
# ============================================================================
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "submissions"
ART = ROOT / "data" / "processed" / "artifacts" / "artifacts_v9"
ART_V71 = ROOT / "data" / "processed" / "artifacts" / "artifacts_v7_1"
MODELS = ROOT / "models"
OUT.mkdir(exist_ok=True)
ART.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

TARGET = "flood_risk_score"
ID = "record_id"
N_FOLDS = 5
SEED = 42

# v6 Optuna-tuned CAT params (proven on LB)
CAT_BASE = dict(
    learning_rate=0.0482,
    depth=5,
    l2_leaf_reg=3.03,
    bagging_temperature=0.91,
    random_strength=2.59,
    border_count=128,  # widened from v6's 40 since GPU likes larger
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


# ============================================================================
# Competition metric
# ============================================================================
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
        mae=mean_absolute_error(y, p),
        rmse=mean_squared_error(y, p) ** 0.5,
        r2=r2_score(y, p),
        cm=cm(y, p),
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
    return (mae + rmse) / 2 * (1 + max(0, 1 - r2))


# ============================================================================
# Feature engineering (toggleable for ablation)
# ============================================================================
DROP_BASE_LEAKAGE = [
    ID, TARGET, "generation_date", "place_name", "reason_not_good_to_live",
    "is_good_to_live", "is_synthetic",
    # pre-engineered duplicates of raw columns
    "distance_to_river_m_log1p", "population_density_per_km2_log1p",
    "rainfall_7d_mm_log1p", "monthly_rainfall_mm_log1p",
    "nearest_hospital_km_log1p", "nearest_evac_km_log1p",
    "elevation_m_yeojohnson", "drainage_index_yeojohnson",
    "ndvi_qmap", "ndwi_qmap", "built_up_percent_qmap",
    "water_presence_flag",
]


def build_features(include_occurrence_inundation: bool, clip_rainfall_negatives: bool):
    """Build the feature matrix.

    Two toggles control the ablation:
      include_occurrence_inundation: keep flood_occurrence_current_event and
        inundation_area_sqm as predictors (v8 drops both).
      clip_rainfall_negatives: clip rainfall_7d_mm at 0 (test min is 0,
        train min is -49.2 -- physical impossibility).
    """
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    for df in (train, test):
        df["nearest_evac_km"] = pd.to_numeric(df["nearest_evac_km"], errors="coerce")

    # Encode occurrence as numeric BEFORE the feature pipeline (string Yes/No)
    for df in (train, test):
        df["flood_occurrence_yes"] = (
            df["flood_occurrence_current_event"].astype(str).eq("Yes").astype(int)
        )

    # Rainfall clip
    if clip_rainfall_negatives:
        for df in (train, test):
            df["rainfall_7d_mm"] = df["rainfall_7d_mm"].clip(lower=0)

    # Missingness flags (must be before any fillna)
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

    # Pairwise interactions (v8's set)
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

    # District statistics (computed on train only)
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

    # Relative-to-district features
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

    # Compound (3-variable) risk features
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

    # Within-district percentile ranks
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

    # DBSCAN isolation
    all_coords = pd.concat([train[["latitude", "longitude"]], test[["latitude", "longitude"]]])
    all_coords = all_coords.fillna(all_coords.median())
    dbscan = DBSCAN(eps=3.0 / 6371.0, min_samples=20, algorithm="ball_tree", metric="haversine")
    labels = dbscan.fit_predict(np.radians(all_coords.values))
    train["is_isolated_location"] = (labels[: len(train)] == -1).astype(int)
    test["is_isolated_location"] = (labels[len(train) :] == -1).astype(int)

    # Optional log1p of inundation (kept regardless of include flag; will be
    # filtered out in the drop list below if include_occurrence_inundation=False)
    for df in (train, test):
        df["inundation_area_log1p"] = np.log1p(df["inundation_area_sqm"].clip(lower=0))

    # Districts as groups for GroupKFold; ~4% of train districts are NaN, fill
    # with a sentinel so GroupKFold accepts them (becomes one extra group).
    district_groups = train["district"].fillna("__UNKNOWN_DISTRICT__").astype(str).values

    # Drop columns
    drop_cols = list(DROP_BASE_LEAKAGE)
    # Always drop the raw "Yes/No" string; we have the numeric copy
    drop_cols.append("flood_occurrence_current_event")
    if not include_occurrence_inundation:
        drop_cols += ["flood_occurrence_yes", "inundation_area_sqm", "inundation_area_log1p"]

    features = [c for c in train.columns if c not in drop_cols and c in test.columns]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]

    X = train[features].copy()
    y = train[TARGET].astype(float)
    X_test = test[features].copy()
    test_ids = test[ID].values

    return X, y, X_test, test_ids, features, cat_cols, district_groups


# ============================================================================
# Fold prep: per-fold TE + label encoding (same as v8)
# ============================================================================
def per_fold_te(tr_vals, va_vals, te_vals, y_tr):
    df_tr = pd.DataFrame({"col": tr_vals, "y": y_tr.values})
    mp = df_tr.groupby("col")["y"].mean()
    gm = y_tr.mean()
    return (
        pd.Series(tr_vals).map(mp).fillna(gm).values,
        pd.Series(va_vals).map(mp).fillna(gm).values,
        pd.Series(te_vals).map(mp).fillna(gm).values,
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


def fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols):
    Xtr_raw = X.iloc[tr].copy()
    Xva_raw = X.iloc[va].copy()
    Xte_raw = X_test.copy()
    ytr = y.iloc[tr]
    for col in te_cols:
        tr_te, va_te, te_te = per_fold_te(
            Xtr_raw[col].values, Xva_raw[col].values, Xte_raw[col].values, ytr,
        )
        Xtr_raw[f"{col}_te"] = tr_te
        Xva_raw[f"{col}_te"] = va_te
        Xte_raw[f"{col}_te"] = te_te
    Xtr, Xva, Xte = encode_categoricals(Xtr_raw, Xva_raw, Xte_raw, cat_cols)
    return Xtr, Xva, Xte


# ============================================================================
# Model trainers (single seed, single-model CV)
# ============================================================================
def cv_cat_mae(X, y, X_test, splits, cat_cols, te_cols, av_w, label=""):
    """Single CAT-MAE over the given splits. Returns (oof, tst, per-fold metrics)."""
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    fold_metrics = []
    for fold, (tr, va) in enumerate(splits, 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols)
        cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
        params = dict(CAT_BASE)
        params["loss_function"] = "MAE"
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
        print(f"    {label} fold {fold}  MAE={comp['mae']:.5f}  RMSE={comp['rmse']:.5f}  R2={comp['r2']:.4f}  cm={comp['cm']:.5f}  cm_w={comp['cm_w']:.5f}")
    return oof, tst, fold_metrics


def cv_cat_loss(loss, X, y, X_test, splits, cat_cols, te_cols, av_w, label=""):
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    fold_metrics = []
    for fold, (tr, va) in enumerate(splits, 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols)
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
        # Save fold model for SHAP later (MAE only)
        if loss == "MAE":
            m.save_model(str(MODELS / f"v9_cat_mae_fold{fold-1}.cbm"))
        print(f"    {label} {loss} fold {fold}  RMSE={comp['rmse']:.5f}  cm={comp['cm']:.5f}  cm_w={comp['cm_w']:.5f}")
    return oof, tst, fold_metrics


def cv_xgb(X, y, X_test, splits, cat_cols, te_cols, av_w, label=""):
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    fold_metrics = []
    for fold, (tr, va) in enumerate(splits, 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols)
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


def cv_lgb(X, y, X_test, splits, cat_cols, te_cols, av_w, label=""):
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    fold_metrics = []
    for fold, (tr, va) in enumerate(splits, 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols)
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


# ============================================================================
# Ridge baseline (uses transformed cols + scaled raw)
# ============================================================================
def ridge_baseline(splits, av_w):
    """Ridge on transformed + scaled features. The competition's pre-engineered
    log1p/yeojohnson/qmap copies are used here (rationale: trees prefer raw,
    linear models need symmetrised inputs)."""
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    # Choose features: pre-engineered transforms where they exist; raw numeric otherwise
    transformed = [
        "distance_to_river_m_log1p", "population_density_per_km2_log1p",
        "rainfall_7d_mm_log1p", "monthly_rainfall_mm_log1p",
        "nearest_hospital_km_log1p", "nearest_evac_km_log1p",
        "elevation_m_yeojohnson", "drainage_index_yeojohnson",
        "ndvi_qmap", "ndwi_qmap", "built_up_percent_qmap",
    ]
    raw_extras = [
        "latitude", "longitude", "historical_flood_count",
        "infrastructure_score", "seasonal_index",
        "terrain_roughness_index", "socioeconomic_status_index",
        "extreme_weather_index",
    ]
    cols = [c for c in transformed + raw_extras if c in train.columns]
    Xt = train[cols].copy().apply(pd.to_numeric, errors="coerce")
    Xe = test[cols].copy().apply(pd.to_numeric, errors="coerce")
    y = train[TARGET].astype(float).values

    imp = SimpleImputer(strategy="median").fit(pd.concat([Xt, Xe]))
    Xt = pd.DataFrame(imp.transform(Xt), columns=cols)
    Xe = pd.DataFrame(imp.transform(Xe), columns=cols)
    scaler = StandardScaler().fit(pd.concat([Xt, Xe]))
    Xt_s = scaler.transform(Xt)
    Xe_s = scaler.transform(Xe)

    oof = np.zeros(len(y))
    tst = np.zeros(len(Xe))
    fold_metrics = []
    for fold, (tr, va) in enumerate(splits, 1):
        m = Ridge(alpha=2.0, random_state=SEED)
        m.fit(Xt_s[tr], y[tr])
        p_va = m.predict(Xt_s[va])
        p_te = m.predict(Xe_s)
        oof[va] = p_va
        tst += p_te / len(splits)
        comp = cm_components(y[va], p_va)
        comp["cm_w"] = cm_weighted(y[va], p_va, av_w[va])
        comp["fold"] = fold
        fold_metrics.append(comp)
        print(f"    ridge fold {fold}  RMSE={comp['rmse']:.5f}  R2={comp['r2']:.4f}  cm={comp['cm']:.5f}  cm_w={comp['cm_w']:.5f}")
    return oof, tst, fold_metrics


# ============================================================================
# Caruana with floor (same as v8)
# ============================================================================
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


# ============================================================================
# Isotonic calibration (full + nested district GroupKFold)
# ============================================================================
def nested_isotonic_oof(oof_blend, y, district_groups, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    out = np.zeros_like(oof_blend)
    for tr, va in gkf.split(oof_blend, y, groups=district_groups):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(oof_blend[tr], y[tr])
        out[va] = iso.predict(oof_blend[va])
    return out


# ============================================================================
# CV splits
# ============================================================================
def make_splits(y, district_groups, n_folds=N_FOLDS, seed=SEED):
    gkf = GroupKFold(n_splits=n_folds)
    group_splits = list(gkf.split(np.zeros(len(y)), y, groups=district_groups))

    bins = pd.qcut(y, q=5, labels=False, duplicates="drop").values
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    strat_splits = list(skf.split(np.zeros(len(y)), bins))

    return group_splits, strat_splits


# ============================================================================
# Ablation
# ============================================================================
def summarise(fold_metrics):
    arr = {k: np.array([fm[k] for fm in fold_metrics]) for k in ("mae", "rmse", "r2", "cm", "cm_w")}
    return {
        "mae_mean": float(arr["mae"].mean()),
        "mae_std": float(arr["mae"].std()),
        "rmse_mean": float(arr["rmse"].mean()),
        "rmse_std": float(arr["rmse"].std()),
        "r2_mean": float(arr["r2"].mean()),
        "r2_std": float(arr["r2"].std()),
        "cm_mean": float(arr["cm"].mean()),
        "cm_std": float(arr["cm"].std()),
        "cm_w_mean": float(arr["cm_w"].mean()),
        "cm_w_std": float(arr["cm_w"].std()),
    }


def run_ablation(av_w):
    configs = [
        ("A_baseline_v8",            False, False),
        ("B_with_occ_inund",         True,  False),
        ("C_with_occ_inund_clip",    True,  True),
        ("D_clip_only",              False, True),
    ]
    results = {}
    for name, inc, clip in configs:
        print(f"\n--- Ablation config: {name}  (occ/inund={inc}, rainfall_clip={clip}) ---")
        X, y, X_test, test_ids, features, cat_cols, district_groups = build_features(inc, clip)
        print(f"    features={len(features)}  cat={len(cat_cols)}  X={X.shape}")
        te_cols = [c for c in ["district", "soil_type", "landcover", "urban_rural"] if c in features]
        group_splits, strat_splits = make_splits(y, district_groups)

        print("  district GroupKFold:")
        _, _, gm = cv_cat_mae(X, y, X_test, group_splits, cat_cols, te_cols, av_w, label="    grp")
        print("  target-stratified KFold:")
        _, _, sm = cv_cat_mae(X, y, X_test, strat_splits, cat_cols, te_cols, av_w, label="    str")

        results[name] = {
            "n_features": len(features),
            "group": summarise(gm),
            "strat": summarise(sm),
        }

    # Choose winner: minimum AV-weighted CM under district GroupKFold
    print("\n--- Ablation summary (district GroupKFold) ---")
    print(f"{'config':<25s}  {'cm_w_mean':>10s}  {'cm_w_std':>9s}  {'r2_mean':>9s}  {'rmse_mean':>9s}")
    for name, res in results.items():
        g = res["group"]
        print(f"{name:<25s}  {g['cm_w_mean']:>10.5f}  {g['cm_w_std']:>9.5f}  {g['r2_mean']:>9.4f}  {g['rmse_mean']:>9.5f}")

    print("\n--- Same under target-stratified KFold ---")
    print(f"{'config':<25s}  {'cm_w_mean':>10s}  {'cm_w_std':>9s}  {'r2_mean':>9s}  {'rmse_mean':>9s}")
    for name, res in results.items():
        s = res["strat"]
        print(f"{name:<25s}  {s['cm_w_mean']:>10.5f}  {s['cm_w_std']:>9.5f}  {s['r2_mean']:>9.4f}  {s['rmse_mean']:>9.5f}")

    baseline = results["A_baseline_v8"]["group"]["cm_w_mean"]
    baseline_std = results["A_baseline_v8"]["group"]["cm_w_std"]
    print(f"\nBaseline (A) cm_w_mean = {baseline:.5f}  fold-to-fold std = {baseline_std:.5f}")
    print("Acceptance rule: improvement > fold-to-fold std of baseline.")
    winner = "A_baseline_v8"
    best_delta = 0.0
    for name in ("B_with_occ_inund", "C_with_occ_inund_clip", "D_clip_only"):
        delta = results[name]["group"]["cm_w_mean"] - baseline
        passes = delta < -baseline_std
        status = "PASS" if passes else "fail"
        print(f"  {name}  delta cm_w = {delta:+.5f}  vs threshold {-baseline_std:+.5f}  [{status}]")
        if passes and delta < best_delta:
            best_delta = delta
            winner = name
    print(f"\nWinner: {winner}")
    return results, winner


# ============================================================================
# SHAP via CatBoost
# ============================================================================
def compute_shap(X, y, cat_cols, te_cols, district_groups, model_path):
    """Run SHAP on the first fold's CAT-MAE model. Produces summary plot and a
    feature-importance CSV."""
    gkf = GroupKFold(n_splits=N_FOLDS)
    tr, va = next(iter(gkf.split(X, y, groups=district_groups)))
    Xtr, Xva, _ = fold_prepare(X, y, X.iloc[[0]], tr, va, cat_cols, te_cols)
    cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
    m = cb.CatBoostRegressor()
    m.load_model(model_path)
    pool = cb.Pool(Xva, label=y.iloc[va].values, cat_features=cat_idx)
    shap_vals = m.get_feature_importance(pool, type="ShapValues")
    # Last column = base value; drop it
    shap_mat = shap_vals[:, :-1]
    abs_mean = np.abs(shap_mat).mean(axis=0)
    feat_imp = pd.DataFrame({"feature": Xva.columns.tolist(), "mean_abs_shap": abs_mean})
    feat_imp = feat_imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    feat_imp.to_csv(ART / "shap_importance.csv", index=False)

    # Bar plot of top-25
    top = feat_imp.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.barh(top["feature"], top["mean_abs_shap"])
    ax.set_xlabel("mean |SHAP|")
    ax.set_title("v9 CAT-MAE  top-25 features (fold 0)")
    fig.tight_layout()
    fig.savefig(ART / "shap_summary.png", dpi=130)
    plt.close(fig)
    print(f"  SHAP importance CSV + plot written to {ART}")
    return feat_imp


# ============================================================================
# Main
# ============================================================================
def main():
    print("=" * 70)
    print("v9 PIPELINE")
    print("=" * 70)

    # AV weights (reuse v7.1's adversarial validation output)
    if not (ART_V71 / "train_test_likeness.npy").exists():
        raise SystemExit("Run src/adversarial_validation.py first to produce train_test_likeness.npy")
    train_likeness = np.load(ART_V71 / "train_test_likeness.npy")
    av_w = np.clip(train_likeness / train_likeness.mean(), 0.3, 3.0)
    print(f"AV weights: mean={av_w.mean():.3f} std={av_w.std():.3f}")

    # --------- Phase 1: Ablation ---------
    print("\n" + "=" * 70)
    print("Phase 1  ABLATION")
    print("=" * 70)
    ablation_results, winner = run_ablation(av_w)
    with open(ART / "ablation_results.json", "w") as f:
        json.dump({"results": ablation_results, "winner": winner}, f, indent=2)
    print(f"\nablation_results.json saved.  Winning config: {winner}")

    # Decide feature toggles for final training
    inc_oi = winner in ("B_with_occ_inund", "C_with_occ_inund_clip")
    clip_rain = winner in ("C_with_occ_inund_clip", "D_clip_only")
    print(f"\nFinal-training toggles: include_occurrence_inundation={inc_oi}  clip_rainfall_negatives={clip_rain}")

    X, y, X_test, test_ids, features, cat_cols, district_groups = build_features(inc_oi, clip_rain)
    te_cols = [c for c in ["district", "soil_type", "landcover", "urban_rural"] if c in features]
    group_splits, _ = make_splits(y, district_groups)

    # --------- Phase 2: Ridge baseline ---------
    print("\n" + "=" * 70)
    print("Phase 2  RIDGE BASELINE")
    print("=" * 70)
    ridge_oof, ridge_tst, ridge_metrics = ridge_baseline(group_splits, av_w)
    rs = summarise(ridge_metrics)
    print(f"  ridge overall: cm_w_mean={rs['cm_w_mean']:.5f}  rmse_mean={rs['rmse_mean']:.5f}  r2_mean={rs['r2_mean']:.4f}")
    np.save(ART / "oof_ridge.npy", ridge_oof)
    np.save(ART / "tst_ridge.npy", ridge_tst)

    # --------- Phase 3: Final training (4 models, single seed) ---------
    print("\n" + "=" * 70)
    print("Phase 3  FINAL TRAINING")
    print("=" * 70)
    oof = {}
    tst = {}

    print("\n  CAT-MAE:")
    oof["cat_mae"], tst["cat_mae"], _ = cv_cat_loss("MAE", X, y, X_test, group_splits, cat_cols, te_cols, av_w, label="")
    print("\n  CAT-RMSE:")
    oof["cat_rmse"], tst["cat_rmse"], _ = cv_cat_loss("RMSE", X, y, X_test, group_splits, cat_cols, te_cols, av_w, label="")
    print("\n  CAT-Huber:")
    oof["cat_huber"], tst["cat_huber"], _ = cv_cat_loss("Huber", X, y, X_test, group_splits, cat_cols, te_cols, av_w, label="")
    print("\n  XGB:")
    oof["xgb"], tst["xgb"], _ = cv_xgb(X, y, X_test, group_splits, cat_cols, te_cols, av_w, label="")
    print("\n  LGB:")
    oof["lgb"], tst["lgb"], _ = cv_lgb(X, y, X_test, group_splits, cat_cols, te_cols, av_w, label="")

    for k in oof:
        np.save(ART / f"oof_{k}.npy", oof[k])
        np.save(ART / f"tst_{k}.npy", tst[k])
    np.save(ART / "y.npy", y.values)
    np.save(ART / "district_groups.npy", district_groups)

    print("\n  Per-model OOF (district GroupKFold):")
    print(f"    {'model':<12s}  {'RMSE':>9s}  {'R2':>8s}  {'cm':>9s}  {'cm_w':>9s}  {'pred_std':>9s}")
    for k in oof:
        comp = cm_components(y.values, oof[k])
        w = cm_weighted(y.values, oof[k], av_w)
        print(f"    {k:<12s}  {comp['rmse']:>9.5f}  {comp['r2']:>8.4f}  {comp['cm']:>9.5f}  {w:>9.5f}  {oof[k].std():>9.4f}")

    # --------- Phase 4: Caruana blend ---------
    print("\n" + "=" * 70)
    print("Phase 4  CARUANA BLEND")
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
        json.dump({k: float(v) for k, v in wts.items()}, f, indent=2)

    blend_comp = cm_components(y.values, oof_blend)
    blend_w = cm_weighted(y.values, oof_blend, av_w)
    print(f"\n  Blend OOF: RMSE={blend_comp['rmse']:.5f}  R2={blend_comp['r2']:.4f}  cm={blend_comp['cm']:.5f}  cm_w={blend_w:.5f}")

    # --------- Phase 5: Isotonic calibration ---------
    print("\n" + "=" * 70)
    print("Phase 5  ISOTONIC CALIBRATION")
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
    np.save(ART / "tst_final.npy", tst_final)

    # --------- Phase 6: SHAP ---------
    print("\n" + "=" * 70)
    print("Phase 6  SHAP")
    print("=" * 70)
    shap_path = MODELS / "v9_cat_mae_fold0.cbm"
    if shap_path.exists():
        feat_imp = compute_shap(X, y, cat_cols, te_cols, district_groups, str(shap_path))
        print("  Top 10 features by mean |SHAP|:")
        for _, r in feat_imp.head(10).iterrows():
            print(f"    {r['feature']:<40s}  {r['mean_abs_shap']:.5f}")
    else:
        print(f"  fold0 model not found at {shap_path}; skipping SHAP")

    # --------- Phase 7: Submissions ---------
    print("\n" + "=" * 70)
    print("Phase 7  SUBMISSIONS")
    print("=" * 70)
    sub_main = pd.DataFrame({ID: test_ids, TARGET: np.clip(tst_final, 0, 1)})
    sub_main.to_csv(OUT / "v9_main.csv", index=False)
    print(f"  Wrote {OUT / 'v9_main.csv'}")

    v6_path = OUT / "improved_ensemble_v6_isotonic.csv"
    if v6_path.exists():
        v6 = pd.read_csv(v6_path).rename(columns={TARGET: "v6"})
        merged = sub_main.rename(columns={TARGET: "v9"}).merge(v6, on=ID)
        sub_safe = pd.DataFrame({
            ID: merged[ID],
            TARGET: np.clip(0.7 * merged["v9"] + 0.3 * merged["v6"], 0, 1),
        })
        sub_safe.to_csv(OUT / "v9_safe.csv", index=False)
        print(f"  Wrote {OUT / 'v9_safe.csv'} (70/30 v9/v6 hedge)")
    else:
        print(f"  [warn] {v6_path} not found - skipping v9_safe.csv")

    # Final summary
    print("\n" + "=" * 70)
    print("v9 COMPLETE")
    print("=" * 70)
    print(f"  Ridge cm_w={rs['cm_w_mean']:.5f}  (baseline floor)")
    print(f"  Blend cm_w={blend_w:.5f}  R2={blend_comp['r2']:.4f}")
    print(f"  Final (+iso) cm_w={final_w:.5f}  R2={final_comp['r2']:.4f}")
    print(f"  Winning ablation config: {winner}")


if __name__ == "__main__":
    main()
