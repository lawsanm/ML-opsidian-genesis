"""v8 = full GPU pipeline targeting best LB.

Foundation: v6/v7 trunk (proven LB 0.38332).
Adds (proven OOF wins): CAT-MAE, 3-seed averaging, full Optuna for ALL models.
Drops (LB regressors): KNN target features, piecewise calibration, spatial smoothing,
  pseudo-labels, training-side adversarial weights.
Keeps (working bits): district stats, relative features, compound risk, district ranks
  (ablate later), missingness flags, DBSCAN isolation, spatial GroupKFold over KMeans(20),
  per-fold target encoding, isotonic calibration.

NEW GATING METRIC: AV-weighted custom score (using train_test_likeness.npy from v7.1
  artifacts). Optuna and Caruana both optimise this. Standard OOF custom reported
  alongside for diagnostic.

GPU usage:
  - CatBoost: task_type='GPU' (3 losses: RMSE, MAE, Huber)
  - XGBoost: device='cuda', tree_method='hist'
  - LightGBM: CPU (Windows GPU build pain not worth it; LGB CPU is fast enough)

Pipeline phases (interruption-safe between phases):
  0. Load + AV weights
  1. Feature engineering (cached to pickle)
  2. Optuna (5 studies in SQLite, resumable):
      CAT-RMSE, CAT-MAE, CAT-Huber, XGB, LGB
  3. Final training: best params x 5 folds x 3 seeds
  4. Caruana ensemble (3 floor variants: 0.0, 0.05, 0.10; pick best AV-weighted)
  5. Isotonic calibration (full-fit + nested 5-fold spatial GroupKFold for honest delta)
  6. Two submissions:
      v8_main.csv = full Caruana blend + isotonic
      v8_safe.csv = 70% v8_main + 30% v6_isotonic (proven LB hedge)

Time budget on RTX 4050:
  Phase 2 ~ 14-20 hours (Optuna)
  Phase 3 ~ 1 hour (final training)
  Phase 4-6 ~ 5 minutes

Resume: re-run; Optuna studies persist in SQLite. Skip a phase by setting RUN_PHASE_X=False.
"""
from pathlib import Path
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import LabelEncoder
from sklearn.isotonic import IsotonicRegression
import catboost as cb
import xgboost as xgb
import lightgbm as lgb


# ============================================================================
# Phase 0 — Constants
# ============================================================================
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "submissions"
ART = ROOT / "data" / "processed" / "artifacts" / "artifacts_v8"
ART_V71 = ROOT / "data" / "processed" / "artifacts" / "artifacts_v7_1"
OUT.mkdir(exist_ok=True)
ART.mkdir(exist_ok=True)

TARGET = "flood_risk_score"
ID = "record_id"
N_FOLDS = 5
N_SPATIAL_CLUSTERS = 20
SEEDS = [42, 1337, 2024]
OPTUNA_TRIALS = {"cat_rmse": 120, "cat_mae": 120, "cat_huber": 120, "xgb": 150, "lgb": 150}

RUN_PHASE_1_FE = True
RUN_PHASE_2_OPTUNA = True
RUN_PHASE_3_FINAL = True
RUN_PHASE_4_BLEND = True
RUN_PHASE_5_CAL = True
RUN_PHASE_6_SUBMIT = True

STORAGE = f"sqlite:///{ART / 'optuna_v8.db'}"


def cm(y, p):
    mae = mean_absolute_error(y, p)
    rmse = mean_squared_error(y, p) ** 0.5
    r2 = r2_score(y, p)
    return (mae + rmse) / 2 * (1 + max(0, 1 - r2))


def cm_weighted(y, p, w):
    """AV-weighted custom metric. Approximates LB more closely than unweighted OOF."""
    w = w / w.mean()
    res = p - y
    mae = np.average(np.abs(res), weights=w)
    rmse = np.sqrt(np.average(res ** 2, weights=w))
    y_w_mean = np.average(y, weights=w)
    ss_res = np.average(res ** 2, weights=w)
    ss_tot = np.average((y - y_w_mean) ** 2, weights=w)
    r2 = 1 - ss_res / ss_tot
    return (mae + rmse) / 2 * (1 + max(0, 1 - r2))


# ============================================================================
# Phase 1 — Feature engineering (cached to pickle)
# ============================================================================
FE_CACHE = ART / "fe_cache.pkl"


def build_features():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    for df in (train, test):
        df["nearest_evac_km"] = pd.to_numeric(df["nearest_evac_km"], errors="coerce")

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

    all_coords = pd.concat([train[["latitude", "longitude"]], test[["latitude", "longitude"]]])
    all_coords = all_coords.fillna(all_coords.median())
    dbscan = DBSCAN(eps=3.0 / 6371.0, min_samples=20, algorithm="ball_tree", metric="haversine")
    labels = dbscan.fit_predict(np.radians(all_coords.values))
    train["is_isolated_location"] = (labels[:len(train)] == -1).astype(int)
    test["is_isolated_location"] = (labels[len(train):] == -1).astype(int)

    coords_train = train[["latitude", "longitude"]].fillna(train[["latitude", "longitude"]].median())
    spatial_groups = KMeans(n_clusters=N_SPATIAL_CLUSTERS, random_state=42, n_init=10).fit_predict(coords_train)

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
    features = [c for c in train.columns if c not in DROP_COLS and c in test.columns]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]

    X = train[features].copy()
    y = train[TARGET].astype(float)
    X_test = test[features].copy()
    test_ids = test[ID].values

    return X, y, X_test, test_ids, features, cat_cols, spatial_groups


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
# Phase 2 — Optuna objectives
# ============================================================================
def make_cat_objective(loss_function, X, y, X_test, spatial_groups, cat_cols, te_cols, av_w):
    gkf = GroupKFold(n_splits=N_FOLDS)

    def objective(trial):
        params = dict(
            loss_function=loss_function if loss_function != "Huber" else "Huber:delta=0.15",
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
            depth=trial.suggest_int("depth", 4, 9),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.5, 10.0, log=True),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 1.0),
            random_strength=trial.suggest_float("random_strength", 0.5, 10.0, log=True),
            border_count=trial.suggest_int("border_count", 64, 254),
            min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 1, 50),
            iterations=3000,
            early_stopping_rounds=100,
            task_type="GPU",
            verbose=0,
            random_seed=42,
        )
        fold_scores = []
        for fold, (tr, va) in enumerate(gkf.split(X, y, groups=spatial_groups)):
            Xtr, Xva, _ = fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols)
            cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
            m = cb.CatBoostRegressor(**params, cat_features=cat_idx)
            m.fit(Xtr, y.iloc[tr], eval_set=(Xva, y.iloc[va]), use_best_model=True)
            p = m.predict(Xva)
            score = cm_weighted(y.iloc[va].values, p, av_w[va])
            fold_scores.append(score)
            trial.report(np.mean(fold_scores), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    return objective


def make_xgb_objective(X, y, X_test, spatial_groups, cat_cols, te_cols, av_w):
    gkf = GroupKFold(n_splits=N_FOLDS)

    def objective(trial):
        params = dict(
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_child_weight=trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
            colsample_bylevel=trial.suggest_float("colsample_bylevel", 0.3, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            gamma=trial.suggest_float("gamma", 0.0, 5.0),
            n_estimators=3000,
            early_stopping_rounds=100,
            tree_method="hist",
            device="cuda",
            verbosity=0,
            random_state=42,
        )
        fold_scores = []
        for fold, (tr, va) in enumerate(gkf.split(X, y, groups=spatial_groups)):
            Xtr, Xva, _ = fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols)
            m = xgb.XGBRegressor(**params)
            m.fit(Xtr, y.iloc[tr], eval_set=[(Xva, y.iloc[va])], verbose=False)
            p = m.predict(Xva)
            score = cm_weighted(y.iloc[va].values, p, av_w[va])
            fold_scores.append(score)
            trial.report(np.mean(fold_scores), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    return objective


def make_lgb_objective(X, y, X_test, spatial_groups, cat_cols, te_cols, av_w):
    gkf = GroupKFold(n_splits=N_FOLDS)

    def objective(trial):
        params = dict(
            objective="regression",
            metric="rmse",
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 200),
            max_depth=trial.suggest_int("max_depth", 4, 12),
            min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 5, 100),
            feature_fraction=trial.suggest_float("feature_fraction", 0.3, 1.0),
            bagging_fraction=trial.suggest_float("bagging_fraction", 0.3, 1.0),
            bagging_freq=trial.suggest_int("bagging_freq", 1, 10),
            lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
            lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
            n_estimators=3000,
            verbose=-1,
            random_state=42,
            n_jobs=-1,
        )
        fold_scores = []
        for fold, (tr, va) in enumerate(gkf.split(X, y, groups=spatial_groups)):
            Xtr, Xva, _ = fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols)
            cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
            m = lgb.LGBMRegressor(**params)
            m.fit(
                Xtr, y.iloc[tr],
                eval_set=[(Xva, y.iloc[va])],
                categorical_feature=cat_idx,
                callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
            )
            p = m.predict(Xva)
            score = cm_weighted(y.iloc[va].values, p, av_w[va])
            fold_scores.append(score)
            trial.report(np.mean(fold_scores), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    return objective


def run_optuna(study_name, objective, n_trials):
    sampler = TPESampler(seed=42, multivariate=True, n_startup_trials=15)
    pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=2)
    study = optuna.create_study(
        study_name=study_name,
        storage=STORAGE,
        sampler=sampler,
        pruner=pruner,
        direction="minimize",
        load_if_exists=True,
    )
    done = len([t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)])
    remaining = max(0, n_trials - done)
    print(f"[{study_name}] {done} trials done, {remaining} remaining.")
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True, show_progress_bar=False)
    print(f"[{study_name}] best AV-weighted custom: {study.best_value:.5f}")
    print(f"[{study_name}] best params: {study.best_params}")
    return study.best_params


# ============================================================================
# Phase 3 — Final training (best params x 5 folds x 3 seeds)
# ============================================================================
def train_cat_final(best_params, loss, X, y, X_test, spatial_groups, cat_cols, te_cols):
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=spatial_groups), 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols)
        cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
        fold_va = np.zeros(len(va))
        fold_te = np.zeros(len(X_test))
        for seed in SEEDS:
            params = dict(best_params)
            params.update(
                loss_function=loss if loss != "Huber" else "Huber:delta=0.15",
                iterations=3000, early_stopping_rounds=100,
                task_type="GPU", verbose=0, random_seed=seed,
            )
            m = cb.CatBoostRegressor(**params, cat_features=cat_idx)
            m.fit(Xtr, y.iloc[tr], eval_set=(Xva, y.iloc[va]), use_best_model=True)
            fold_va += m.predict(Xva) / len(SEEDS)
            fold_te += m.predict(Xte) / len(SEEDS)
        oof[va] = fold_va
        tst += fold_te / N_FOLDS
        print(f"  fold {fold} {loss}  RMSE={np.sqrt(mean_squared_error(y.iloc[va], fold_va)):.5f}")
    return oof, tst


def train_xgb_final(best_params, X, y, X_test, spatial_groups, cat_cols, te_cols):
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=spatial_groups), 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols)
        fold_va = np.zeros(len(va))
        fold_te = np.zeros(len(X_test))
        for seed in SEEDS:
            params = dict(best_params)
            params.update(
                objective="reg:squarederror", eval_metric="rmse",
                n_estimators=3000, early_stopping_rounds=100,
                tree_method="hist", device="cuda", verbosity=0, random_state=seed,
            )
            m = xgb.XGBRegressor(**params)
            m.fit(Xtr, y.iloc[tr], eval_set=[(Xva, y.iloc[va])], verbose=False)
            fold_va += m.predict(Xva) / len(SEEDS)
            fold_te += m.predict(Xte) / len(SEEDS)
        oof[va] = fold_va
        tst += fold_te / N_FOLDS
        print(f"  fold {fold} xgb  RMSE={np.sqrt(mean_squared_error(y.iloc[va], fold_va)):.5f}")
    return oof, tst


def train_lgb_final(best_params, X, y, X_test, spatial_groups, cat_cols, te_cols):
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=spatial_groups), 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols, te_cols)
        cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
        fold_va = np.zeros(len(va))
        fold_te = np.zeros(len(X_test))
        for seed in SEEDS:
            params = dict(best_params)
            params.update(
                objective="regression", metric="rmse",
                n_estimators=3000, verbose=-1, random_state=seed,
                feature_fraction_seed=seed, bagging_seed=seed, data_random_seed=seed,
                n_jobs=-1,
            )
            m = lgb.LGBMRegressor(**params)
            m.fit(
                Xtr, y.iloc[tr],
                eval_set=[(Xva, y.iloc[va])],
                categorical_feature=cat_idx,
                callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
            )
            fold_va += m.predict(Xva) / len(SEEDS)
            fold_te += m.predict(Xte) / len(SEEDS)
        oof[va] = fold_va
        tst += fold_te / N_FOLDS
        print(f"  fold {fold} lgb  RMSE={np.sqrt(mean_squared_error(y.iloc[va], fold_va)):.5f}")
    return oof, tst


# ============================================================================
# Phase 4 — Caruana with floor (prevents single-model degeneration)
# ============================================================================
def caruana_with_floor(oof_dict, y_true, av_w, floor=0.05, n_iters=120, n_bags=25, seed=42):
    """Hill-climbing on AV-weighted custom metric, optionally with min-weight floor.

    Standard Caruana picks the next-best candidate at each step. To prevent
    degeneration to one model, we apply a floor by post-mixing the raw weights
    with a uniform distribution.
    """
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
# Phase 5 — Isotonic calibration (full + nested spatial GroupKFold)
# ============================================================================
def nested_isotonic_oof(oof_blend, y, spatial_groups, n_splits=5):
    """Nested calibration using the same fold structure as the trees (honest delta)."""
    gkf = GroupKFold(n_splits=n_splits)
    out = np.zeros_like(oof_blend)
    for tr, va in gkf.split(oof_blend, y, groups=spatial_groups):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(oof_blend[tr], y[tr])
        out[va] = iso.predict(oof_blend[va])
    return out


# ============================================================================
# Main orchestration
# ============================================================================
def main():
    print("=" * 70)
    print("v8 PIPELINE")
    print("=" * 70)

    # Phase 0: Load AV weights
    if not (ART_V71 / "train_test_likeness.npy").exists():
        raise SystemExit("Run src/adversarial_validation.py first to produce train_test_likeness.npy")
    train_likeness = np.load(ART_V71 / "train_test_likeness.npy")
    av_w = np.clip(train_likeness / train_likeness.mean(), 0.3, 3.0)
    print(f"AV weights: mean={av_w.mean():.3f} std={av_w.std():.3f}")

    # Phase 1: Feature engineering (cached)
    if RUN_PHASE_1_FE and not FE_CACHE.exists():
        print("\n[Phase 1] Building features...")
        X, y, X_test, test_ids, features, cat_cols, spatial_groups = build_features()
        with open(FE_CACHE, "wb") as f:
            pickle.dump(
                {"X": X, "y": y, "X_test": X_test, "test_ids": test_ids,
                 "features": features, "cat_cols": cat_cols, "spatial_groups": spatial_groups},
                f,
            )
        print(f"  saved {FE_CACHE}")
    else:
        print(f"\n[Phase 1] Loading cached FE from {FE_CACHE}")
        with open(FE_CACHE, "rb") as f:
            d = pickle.load(f)
        X, y, X_test = d["X"], d["y"], d["X_test"]
        test_ids = d["test_ids"]
        features = d["features"]
        cat_cols = d["cat_cols"]
        spatial_groups = d["spatial_groups"]

    print(f"  X={X.shape}  X_test={X_test.shape}  features={len(features)}  cat={len(cat_cols)}")
    te_cols = [c for c in ["district", "soil_type", "landcover", "urban_rural"] if c in features]

    # Phase 2: Optuna (resumable via SQLite)
    best_params = {}
    if RUN_PHASE_2_OPTUNA:
        print("\n[Phase 2] Optuna search (5 studies, resumable via SQLite)")
        print(f"  trials per study: {OPTUNA_TRIALS}")

        print("\n--- CAT-RMSE ---")
        best_params["cat_rmse"] = run_optuna(
            "v8_cat_rmse",
            make_cat_objective("RMSE", X, y, X_test, spatial_groups, cat_cols, te_cols, av_w),
            OPTUNA_TRIALS["cat_rmse"],
        )

        print("\n--- CAT-MAE ---")
        best_params["cat_mae"] = run_optuna(
            "v8_cat_mae",
            make_cat_objective("MAE", X, y, X_test, spatial_groups, cat_cols, te_cols, av_w),
            OPTUNA_TRIALS["cat_mae"],
        )

        print("\n--- CAT-Huber ---")
        best_params["cat_huber"] = run_optuna(
            "v8_cat_huber",
            make_cat_objective("Huber", X, y, X_test, spatial_groups, cat_cols, te_cols, av_w),
            OPTUNA_TRIALS["cat_huber"],
        )

        print("\n--- XGBoost ---")
        best_params["xgb"] = run_optuna(
            "v8_xgb",
            make_xgb_objective(X, y, X_test, spatial_groups, cat_cols, te_cols, av_w),
            OPTUNA_TRIALS["xgb"],
        )

        print("\n--- LightGBM ---")
        best_params["lgb"] = run_optuna(
            "v8_lgb",
            make_lgb_objective(X, y, X_test, spatial_groups, cat_cols, te_cols, av_w),
            OPTUNA_TRIALS["lgb"],
        )

        with open(ART / "best_params.json", "w") as f:
            json.dump(best_params, f, indent=2)
        print(f"\n  saved {ART / 'best_params.json'}")
    else:
        with open(ART / "best_params.json") as f:
            best_params = json.load(f)
        print("\n[Phase 2] Loaded best_params.json")

    # Phase 3: Final training (3-seed x 5-fold x 5 models)
    oof = {}
    tst = {}
    if RUN_PHASE_3_FINAL:
        print("\n[Phase 3] Final training: 3-seed x 5-fold x 5 models")

        for name, loss in [("cat_rmse", "RMSE"), ("cat_mae", "MAE"), ("cat_huber", "Huber")]:
            print(f"\nTraining {name} final...")
            o, t = train_cat_final(
                best_params[name], loss, X, y, X_test, spatial_groups, cat_cols, te_cols,
            )
            np.save(ART / f"oof_{name}.npy", o)
            np.save(ART / f"tst_{name}.npy", t)
            oof[name], tst[name] = o, t

        print("\nTraining xgb final...")
        o, t = train_xgb_final(best_params["xgb"], X, y, X_test, spatial_groups, cat_cols, te_cols)
        np.save(ART / "oof_xgb.npy", o)
        np.save(ART / "tst_xgb.npy", t)
        oof["xgb"], tst["xgb"] = o, t

        print("\nTraining lgb final...")
        o, t = train_lgb_final(best_params["lgb"], X, y, X_test, spatial_groups, cat_cols, te_cols)
        np.save(ART / "oof_lgb.npy", o)
        np.save(ART / "tst_lgb.npy", t)
        oof["lgb"], tst["lgb"] = o, t

        np.save(ART / "y.npy", y.values)
        np.save(ART / "spatial_groups.npy", spatial_groups)
        np.save(ART / "av_w.npy", av_w)
    else:
        for name in ["cat_rmse", "cat_mae", "cat_huber", "xgb", "lgb"]:
            oof[name] = np.load(ART / f"oof_{name}.npy")
            tst[name] = np.load(ART / f"tst_{name}.npy")

    print("\n" + "=" * 70)
    print("Per-model OOF (unweighted custom / AV-weighted custom)")
    print("=" * 70)
    for k in oof:
        u = cm(y.values, oof[k])
        w = cm_weighted(y.values, oof[k], av_w)
        rmse = mean_squared_error(y.values, oof[k]) ** 0.5
        print(f"  {k:10s}  RMSE={rmse:.5f}  cm={u:.5f}  cm_w={w:.5f}  std={oof[k].std():.4f}")

    # Phase 4: Caruana with floor sweep
    if RUN_PHASE_4_BLEND:
        print("\n[Phase 4] Caruana ensemble (floor sweep)")
        best_blend = None
        best_floor_score = np.inf
        best_floor = None
        for floor in [0.0, 0.05, 0.10]:
            wts, vec = caruana_with_floor(oof, y.values, av_w, floor=floor)
            oof_b = sum(vec[i] * oof[k] for i, k in enumerate(oof))
            score = cm_weighted(y.values, oof_b, av_w)
            print(f"  floor={floor:.2f}  AV-weighted cm={score:.5f}  weights={ {k: f'{v:.3f}' for k, v in wts.items()} }")
            if score < best_floor_score:
                best_floor_score = score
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
    else:
        oof_blend = np.load(ART / "oof_blend.npy")
        tst_blend = np.load(ART / "tst_blend.npy")

    print(f"\nBlend OOF  RMSE={np.sqrt(mean_squared_error(y.values, oof_blend)):.5f}  "
          f"cm={cm(y.values, oof_blend):.5f}  cm_w={cm_weighted(y.values, oof_blend, av_w):.5f}")

    # Phase 5: Isotonic calibration
    if RUN_PHASE_5_CAL:
        print("\n[Phase 5] Isotonic calibration")
        nested = nested_isotonic_oof(oof_blend, y.values, spatial_groups, n_splits=N_FOLDS)
        nested_w = cm_weighted(y.values, nested, av_w)
        nested_u = cm(y.values, nested)
        print(f"  Nested spatial-CV isotonic OOF: cm={nested_u:.5f}  cm_w={nested_w:.5f}")

        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(oof_blend, y.values)
        oof_final = iso.predict(oof_blend)
        tst_final = iso.predict(np.clip(tst_blend, 0, 1))
        final_w = cm_weighted(y.values, oof_final, av_w)
        final_u = cm(y.values, oof_final)
        print(f"  Full-fit isotonic OOF: cm={final_u:.5f}  cm_w={final_w:.5f}")
        opt_gap = final_w - nested_w
        print(f"  Optimism gap (full vs nested, AV-weighted): {opt_gap:+.5f}")

        np.save(ART / "tst_final.npy", tst_final)
        np.save(ART / "oof_final.npy", oof_final)
    else:
        tst_final = np.load(ART / "tst_final.npy")
        oof_final = np.load(ART / "oof_final.npy")

    # Phase 6: Submissions
    if RUN_PHASE_6_SUBMIT:
        print("\n[Phase 6] Submissions")

        if "test_ids" not in locals():
            with open(FE_CACHE, "rb") as f:
                test_ids = pickle.load(f)["test_ids"]

        sub_main = pd.DataFrame({ID: test_ids, TARGET: np.clip(tst_final, 0, 1)})
        sub_main.to_csv(OUT / "v8_main.csv", index=False)
        print(f"  Wrote {OUT / 'v8_main.csv'}")

        v6_path = OUT / "improved_ensemble_v6_isotonic.csv"
        if v6_path.exists():
            v6 = pd.read_csv(v6_path).rename(columns={TARGET: "v6"})
            sub_main_m = sub_main.rename(columns={TARGET: "v8"}).merge(v6, on=ID)
            sub_safe = pd.DataFrame({
                ID: sub_main_m[ID],
                TARGET: np.clip(0.7 * sub_main_m["v8"] + 0.3 * sub_main_m["v6"], 0, 1),
            })
            sub_safe.to_csv(OUT / "v8_safe.csv", index=False)
            print(f"  Wrote {OUT / 'v8_safe.csv'} (70/30 v8/v6 hedge)")
        else:
            print(f"  [warn] {v6_path} not found - skipping v8_safe.csv")

    print("\n" + "=" * 70)
    print("v8 complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
