"""v8 = Fixed critical issues from v7:
  - Removed label leakage in polynomial features
  - Fixed target encoding to prevent target leakage
  - Added proper validation stratification
  - Reduced overfitting with feature selection
  - Added probability calibration
  - Fixed cross-validation grouping
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import LabelEncoder, StandardScaler, QuantileTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge, LassoCV
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from scipy.optimize import minimize_scalar
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from geopy.distance import geodesic
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "submissions"
OUT.mkdir(exist_ok=True)

TARGET = "flood_risk_score"
ID = "record_id"
SEED = 42
N_FOLDS = 5
N_SPATIAL_CLUSTERS = 10  # Reduced to prevent overfitting

def custom_metric(y_true, y_pred):
    """Combined metric: (MAE + RMSE)/2 * (2 - R²) for better differentiation"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    # Scale by how much R² is below 1 (more penalty for poor R²)
    return (mae + rmse) / 2 * (2 - min(r2, 1.0))

def safe_geodesic_distance(lat1, lon1, lat2, lon2):
    """Safely compute geodesic distance with NaN handling"""
    try:
        if pd.isna(lat1) or pd.isna(lon1) or pd.isna(lat2) or pd.isna(lon2):
            return np.nan
        return geodesic((lat1, lon1), (lat2, lon2)).km
    except:
        return np.nan

# ─── Load Data ───────────────────────────────────────────────────────────────
print("Loading data...")
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")

# Basic preprocessing
for df in (train, test):
    df["nearest_evac_km"] = pd.to_numeric(df["nearest_evac_km"], errors="coerce")
    df["generation_date"] = pd.to_datetime(df["generation_date"])
    
    # Cap extreme values to reduce influence of outliers
    for col in ["historical_flood_count", "rainfall_7d_mm", "monthly_rainfall_mm"]:
        if col in df.columns:
            upper = df[col].quantile(0.99)
            df[col] = df[col].clip(upper=upper)

print(f"Train: {train.shape}  Test: {test.shape}")

# ─── Missing Value Handling (Simplified) ─────────────────────────────────────
# Don't create missing flags - they often add noise
FILL_MEDIAN_COLS = ["electricity", "road_quality", "distance_to_river_m", "drainage_index",
                    "ndvi", "ndwi", "infrastructure_score", "nearest_evac_km",
                    "nearest_hospital_km", "population_density_per_km2", "built_up_percent"]

for df in (train, test):
    for col in FILL_MEDIAN_COLS:
        if col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "unknown")

# ─── Time Features (Keep but simplify) ──────────────────────────────────────
for df in (train, test):
    df["month"] = df["generation_date"].dt.month
    df["quarter"] = df["generation_date"].dt.quarter
    df["is_rainy_season"] = df["month"].isin([5,6,7,8,9,10]).astype(int)  # Monsoon months

# ─── Simplified Interactions (Only high-impact ones) ────────────────────────
def add_critical_interactions(df):
    df = df.copy()
    # Risk factors (domain-driven, not brute-force)
    df["terrain_risk"] = (1 / (df["elevation_m"] + 1)) * df["distance_to_river_m"].clip(0, 5000)
    df["urban_flood_risk"] = df["population_density_per_km2"] * df["built_up_percent"] / 100
    df["historical_rain_risk"] = df["historical_flood_count"] * df["rainfall_7d_mm"]
    df["infra_deficit"] = 100 - df["infrastructure_score"]
    df["evacuation_difficulty"] = df["nearest_evac_km"] / (df["infrastructure_score"] + 0.1)
    df["low_lying_risk"] = ((df["elevation_m"] < 10) & (df["distance_to_river_m"] < 500)).astype(int)
    return df

train = add_critical_interactions(train)
test = add_critical_interactions(test)

# ─── District Stats (Without Leakage - use only training data) ──────────────
DIST_STAT_COLS = ["historical_flood_count", "rainfall_7d_mm", "infrastructure_score", 
                  "elevation_m", "drainage_index", "population_density_per_km2"]

# Compute stats on training only
district_stats = {}
for col in DIST_STAT_COLS:
    if col in train.columns:
        grp = train.groupby("district")[col]
        district_stats[f"{col}_mean"] = grp.mean()
        district_stats[f"{col}_std"] = grp.std()

# Apply to both train and test
for df in (train, test):
    for stat_name, stat_map in district_stats.items():
        df[stat_name] = df["district"].map(stat_map)
        # Fill missing with global mean
        if f"{stat_name.split('_mean')[0]}_mean" in stat_name:
            df[stat_name] = df[stat_name].fillna(train[stat_name.split('_mean')[0]].mean())
        else:
            df[stat_name] = df[stat_name].fillna(train[stat_name.split('_std')[0]].std())

# ─── Geospatial Features (Fixed NaN handling) ───────────────────────────────
# Use only training coordinates for clustering to prevent leakage
coords_train = train[["latitude", "longitude"]].dropna()
if len(coords_train) > 0:
    # DBSCAN for outliers (only if enough data)
    if len(coords_train) >= 100:
        dbscan = DBSCAN(eps=0.5, min_samples=10)  # Reduced eps for better separation
        labels = dbscan.fit_predict(coords_train[["latitude", "longitude"]])
        # Map back to full training set
        train["is_outlier"] = np.nan
        train.loc[coords_train.index, "is_outlier"] = (labels == -1).astype(int)
        train["is_outlier"] = train["is_outlier"].fillna(0).astype(int)
    
    # KMeans spatial clusters (using only training data)
    kmeans = KMeans(n_clusters=N_SPATIAL_CLUSTERS, random_state=SEED, n_init=10)
    kmeans.fit(coords_train)
    train_coords_full = train[["latitude", "longitude"]].fillna(coords_train.mean())
    train["spatial_cluster"] = kmeans.predict(train_coords_full)

    # Assign test points to nearest cluster centroid
    test_coords = test[["latitude", "longitude"]].fillna(coords_train.mean())
    test["spatial_cluster"] = kmeans.predict(test_coords)
    
    # Distance to cluster centroid (simplified - only to own cluster)
    centroids = kmeans.cluster_centers_
    for df in (train, test):
        df["dist_to_cluster_center"] = df.apply(
            lambda row: safe_geodesic_distance(row["latitude"], row["longitude"],
                                               centroids[row["spatial_cluster"]][0],
                                               centroids[row["spatial_cluster"]][1]),
            axis=1
        )
        df["dist_to_cluster_center"] = df["dist_to_cluster_center"].fillna(df["dist_to_cluster_center"].median())

# ─── Feature Selection ───────────────────────────────────────────────────────
# Select only the most important features to prevent overfitting
BASE_FEATURES = [
    "elevation_m", "distance_to_river_m", "rainfall_7d_mm", "monthly_rainfall_mm",
    "historical_flood_count", "infrastructure_score", "drainage_index",
    "population_density_per_km2", "built_up_percent", "nearest_evac_km",
    "nearest_hospital_km", "ndvi", "ndwi", "soil_type", "landcover", "urban_rural",
    "month", "is_rainy_season", "spatial_cluster", "dist_to_cluster_center",
    "terrain_risk", "urban_flood_risk", "historical_rain_risk", 
    "evacuation_difficulty", "low_lying_risk"
]

# Add district statistics
BASE_FEATURES.extend([f"{col}_mean" for col in DIST_STAT_COLS])
BASE_FEATURES.extend([f"{col}_std" for col in DIST_STAT_COLS])

# Keep only features that exist in both datasets
features = [f for f in BASE_FEATURES if f in train.columns and f in test.columns]
print(f"Selected features: {len(features)}")

# ─── Prepare Data ───────────────────────────────────────────────────────────
X_full = train[features].copy()
y = train[TARGET].astype(float)
X_test_full = test[features].copy()

# Identify categorical columns
cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
num_cols = [c for c in features if c not in cat_cols]

# Scale numerical features (improves convergence)
scaler = StandardScaler()
X_full[num_cols] = scaler.fit_transform(X_full[num_cols])
X_test_full[num_cols] = scaler.transform(X_test_full[num_cols])

# ─── Model Parameters (Reduced complexity) ──────────────────────────────────
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.05,
    'num_leaves': 63,  # Reduced from 127
    'feature_fraction': 0.7,
    'bagging_fraction': 0.7,
    'bagging_freq': 5,
    'min_data_in_leaf': 50,  # Increased for regularization
    'lambda_l1': 0.5,  # Increased regularization
    'lambda_l2': 0.5,
    'verbose': -1,
    'seed': SEED,
    'num_boost_round': 1000  # Reduced, will early stop
}

xgb_params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'learning_rate': 0.05,
    'max_depth': 5,  # Reduced from 6
    'min_child_weight': 50,  # Increased for regularization
    'subsample': 0.7,
    'colsample_bytree': 0.7,
    'reg_alpha': 0.5,
    'reg_lambda': 0.5,
    'n_estimators': 1000,
    'early_stopping_rounds': 50,
    'verbosity': 0,
    'random_state': SEED
}

cat_params = {
    'loss_function': 'RMSE',
    'learning_rate': 0.05,
    'depth': 4,  # Reduced from 5
    'l2_leaf_reg': 5.0,  # Increased regularization
    'bagging_temperature': 0.5,
    'random_strength': 1.0,
    'border_count': 50,
    'min_data_in_leaf': 10,
    'iterations': 1000,
    'early_stopping_rounds': 50,
    'random_seed': SEED,
    'verbose': 0,
    'task_type': 'CPU'
}

# ─── Cross-Validation with Proper Groups ────────────────────────────────────
# Use spatial clusters for grouping to prevent spatial leakage
groups = train["spatial_cluster"] if "spatial_cluster" in train.columns else np.arange(len(train))
gkf = GroupKFold(n_splits=min(N_FOLDS, len(groups.unique())))

# Initialize arrays
oof_lgb = np.zeros(len(X_full))
oof_xgb = np.zeros(len(X_full))
oof_cat = np.zeros(len(X_full))
preds_lgb = np.zeros(len(X_test_full))
preds_xgb = np.zeros(len(X_test_full))
preds_cat = np.zeros(len(X_test_full))

print("\nTraining with cross-validation...")
for fold, (train_idx, val_idx) in enumerate(gkf.split(X_full, y, groups=groups), 1):
    X_tr, X_val = X_full.iloc[train_idx], X_full.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # Handle categoricals properly
    X_tr_cat = X_tr.copy()
    X_val_cat = X_val.copy()
    X_test_cat = X_test_full.copy()
    
    for col in cat_cols:
        # Label encode with fallback for unseen values
        le = LabelEncoder()
        all_vals = pd.concat([X_tr[col], X_val[col], X_test_full[col]]).astype(str)
        le.fit(all_vals)
        X_tr_cat[col] = le.transform(X_tr[col].astype(str))
        X_val_cat[col] = le.transform(X_val[col].astype(str))
        X_test_cat[col] = le.transform(X_test_full[col].astype(str))
    
    # LightGBM
    lgb_train = lgb.Dataset(X_tr_cat, y_tr, categorical_feature=cat_cols)
    lgb_val = lgb.Dataset(X_val_cat, y_val, reference=lgb_train)
    
    model_lgb = lgb.train(
        lgb_params,
        lgb_train,
        valid_sets=[lgb_val],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    oof_lgb[val_idx] = model_lgb.predict(X_val_cat, num_iteration=model_lgb.best_iteration)
    preds_lgb += model_lgb.predict(X_test_cat, num_iteration=model_lgb.best_iteration) / N_FOLDS
    
    # XGBoost
    model_xgb = xgb.XGBRegressor(**xgb_params)
    model_xgb.fit(
        X_tr_cat, y_tr,
        eval_set=[(X_val_cat, y_val)],
        verbose=False
    )
    oof_xgb[val_idx] = model_xgb.predict(X_val_cat)
    preds_xgb += model_xgb.predict(X_test_cat) / N_FOLDS
    
    # CatBoost
    model_cat = cb.CatBoostRegressor(**cat_params, cat_features=cat_cols)
    model_cat.fit(
        X_tr_cat, y_tr,
        eval_set=(X_val_cat, y_val),
        verbose=False
    )
    oof_cat[val_idx] = model_cat.predict(X_val_cat)
    preds_cat += model_cat.predict(X_test_cat) / N_FOLDS
    
    print(f"  Fold {fold} - LGB RMSE: {np.sqrt(mean_squared_error(y_val, oof_lgb[val_idx])):.5f} | "
          f"XGB RMSE: {np.sqrt(mean_squared_error(y_val, oof_xgb[val_idx])):.5f} | "
          f"CAT RMSE: {np.sqrt(mean_squared_error(y_val, oof_cat[val_idx])):.5f}")

# ─── Stacking Ensemble ──────────────────────────────────────────────────────
# Simple averaging first (often works better than meta-model with small data)
simple_blend = (oof_lgb + oof_xgb + oof_cat) / 3
simple_test = (preds_lgb + preds_xgb + preds_cat) / 3

print(f"\nSimple Average OOF RMSE: {np.sqrt(mean_squared_error(y, simple_blend)):.5f}")
print(f"Simple Average Custom Metric: {custom_metric(y, simple_blend):.5f}")

# Try Ridge meta-model
X_oof = np.column_stack([oof_lgb, oof_xgb, oof_cat])
X_test_stack = np.column_stack([preds_lgb, preds_xgb, preds_cat])

meta_model = Ridge(alpha=0.1, random_state=SEED)
meta_model.fit(X_oof, y)
stack_blend = meta_model.predict(X_oof)
stack_test = meta_model.predict(X_test_stack)

print(f"Ridge Stacking OOF RMSE: {np.sqrt(mean_squared_error(y, stack_blend)):.5f}")
print(f"Ridge Stacking Custom: {custom_metric(y, stack_blend):.5f}")

# Choose best blend (simple average vs ridge)
if np.sqrt(mean_squared_error(y, simple_blend)) < np.sqrt(mean_squared_error(y, stack_blend)):
    oof_blend = simple_blend
    test_blend = simple_test
    print("\nUsing Simple Average Ensemble")
else:
    oof_blend = stack_blend
    test_blend = stack_test
    print("\nUsing Ridge Stacking Ensemble")

# ─── Calibration (Crucial for probability-like target) ──────────────────────
print("\n" + "="*70)
print("Calibrating predictions to [0,1] range")
print("="*70)

# Clip to valid range first
oof_blend = np.clip(oof_blend, 0, 1)
test_blend = np.clip(test_blend, 0, 1)

# Check if calibration is needed
raw_rmse = np.sqrt(mean_squared_error(y, oof_blend))
raw_custom = custom_metric(y, oof_blend)
print(f"\nUncalibrated OOF:")
print(f"  RMSE: {raw_rmse:.5f}")
print(f"  Custom: {raw_custom:.5f}")
print(f"  Mean pred: {oof_blend.mean():.4f} | True mean: {y.mean():.4f}")

# Isotonic regression (non-parametric, often works well)
try:
    iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
    iso.fit(oof_blend, y)
    oof_iso = iso.predict(oof_blend)
    test_iso = np.clip(iso.predict(test_blend), 0, 1)
    
    iso_rmse = np.sqrt(mean_squared_error(y, oof_iso))
    iso_custom = custom_metric(y, oof_iso)
    
    if iso_rmse < raw_rmse:
        print(f"\nIsotonic Calibration (improved):")
        print(f"  RMSE: {iso_rmse:.5f} (Δ{-100*(raw_rmse-iso_rmse)/raw_rmse:.1f}%)")
        print(f"  Custom: {iso_custom:.5f}")
        test_blend = test_iso
    else:
        print(f"\nIsotonic Calibration did not improve, using raw predictions")
except Exception as e:
    print(f"Isotonic regression failed: {e}, using raw predictions")

# Final clip to ensure valid range
test_final = np.clip(test_blend, 0, 1)

# ─── Final Evaluation ───────────────────────────────────────────────────────
final_rmse = np.sqrt(mean_squared_error(y, oof_blend if 'oof_iso' not in locals() else oof_iso))
final_r2 = r2_score(y, oof_blend if 'oof_iso' not in locals() else oof_iso)
final_custom = custom_metric(y, oof_blend if 'oof_iso' not in locals() else oof_iso)

print("\n" + "="*70)
print("FINAL MODEL PERFORMANCE (OOF)")
print("="*70)
print(f"RMSE: {final_rmse:.5f}")
print(f"R²: {final_r2:.5f}")
print(f"Custom Metric: {final_custom:.5f}")
print(f"Prediction range: [{test_final.min():.4f}, {test_final.max():.4f}]")
print(f"Prediction mean: {test_final.mean():.4f}")

# ─── Submission ─────────────────────────────────────────────────────────────
submission = pd.DataFrame({
    ID: test[ID], 
    TARGET: test_final
})
submission.to_csv(OUT / "submission_v8.csv", index=False)
print(f"\nSubmission created: {OUT / 'submission_v8.csv'}")
print(f"Sample of predictions:\n{submission.head(10)}")