"""v12 step 1: noise-floor feature pruning.

Adds 5 N(0,1) random columns + 1 permuted-y column to the feature matrix, fits
one CAT-MAE on the synth rows using a single district GroupKFold split, ranks
features by CatBoost's PredictionValuesChange importance, and drops any real
feature whose importance is at or below the median of the 6 noise columns.

Writes data/processed/artifacts/artifacts_v12/noise_floor_features.json with the
surviving feature names so downstream scripts can read it once.

Run-once. Idempotent if seed is fixed (SEED=42).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import catboost as cb

warnings.filterwarnings("ignore")

from improved_model_v11 import (
    build_features, fold_prepare, SEED,
)
from sklearn.model_selection import GroupKFold

from v12_common import ART_V12


N_NOISE = 5
QUICK_ITERS = 600  # enough to surface signal vs noise; not full training

# Features that must never be pruned. GroupKFold-by-district systematically
# under-credits district-correlated features in a single-fold importance, and
# some features (lat/long, raw weather) carry domain-essential signal that
# becomes useful only in interactions a fold-0 model can't surface in 600 iters.
NEVER_PRUNE = {
    "district", "latitude", "longitude", "soil_type", "landcover",
    "urban_rural", "water_supply", "electricity", "road_quality",
    "rainfall_7d_mm", "monthly_rainfall_mm", "elevation_m",
    "distance_to_river_m", "drainage_index", "ndvi", "ndwi",
    "historical_flood_count", "infrastructure_score", "nearest_evac_km",
    "nearest_hospital_km", "population_density_per_km2", "built_up_percent",
    "flood_occurrence_yes", "inundation_area_sqm",
    "terrain_roughness_index", "extreme_weather_index", "seasonal_index",
    "socioeconomic_status_index",
}


def main():
    print("=" * 70)
    print("v12 STEP 1 — noise-floor feature prune")
    print("=" * 70)

    X_full, y_full, X_test, _, features, cat_cols, district_groups_full, synth_mask = build_features(
        include_occurrence_inundation=True,
    )
    X = X_full.loc[synth_mask].reset_index(drop=True)
    y = y_full.loc[synth_mask].reset_index(drop=True)
    district_groups = district_groups_full[synth_mask]
    print(f"  features pre-prune: {len(features)}  X={X.shape}")

    rng = np.random.default_rng(SEED)
    noise_names = [f"__noise_{i}__" for i in range(N_NOISE)] + ["__perm_y__"]
    X_aug = X.copy()
    X_test_aug = X_test.copy()
    for i in range(N_NOISE):
        col = f"__noise_{i}__"
        X_aug[col] = rng.standard_normal(len(X_aug))
        X_test_aug[col] = rng.standard_normal(len(X_test_aug))
    perm_y = y.sample(frac=1.0, random_state=SEED).reset_index(drop=True).values
    X_aug["__perm_y__"] = perm_y
    X_test_aug["__perm_y__"] = rng.standard_normal(len(X_test_aug))

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(np.zeros(len(y)), y, groups=district_groups))
    tr, va = splits[0]
    Xtr, Xva, _ = fold_prepare(X_aug, y, X_test_aug, tr, va, cat_cols)
    cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
    print(f"  fold0 train={len(tr)} val={len(va)}  total feats with noise: {Xtr.shape[1]}")

    params = dict(
        learning_rate=0.05,
        depth=5,
        l2_leaf_reg=3.0,
        iterations=QUICK_ITERS,
        early_stopping_rounds=80,
        loss_function="MAE",
        task_type="GPU",
        verbose=0,
        random_seed=SEED,
    )
    model = cb.CatBoostRegressor(**params, cat_features=cat_idx)
    model.fit(Xtr, y.iloc[tr], eval_set=(Xva, y.iloc[va]), use_best_model=True)

    fi = pd.Series(model.get_feature_importance(), index=Xtr.columns).sort_values(ascending=False)
    fi_dict = fi.to_dict()
    # Threshold = MIN of the 5 N(0,1) noise columns (excl. perm_y). Strict
    # noise-floor: only drop features that are weaker than every random N(0,1)
    # column. We add a domain safelist on top because GroupKFold-by-district
    # systematically under-credits district-correlated features.
    noise_only = [fi_dict.get(f"__noise_{i}__", 0.0) for i in range(N_NOISE)]
    perm_y_imp = fi_dict.get("__perm_y__", 0.0)
    threshold = float(min(noise_only))
    print(f"\n  noise importances (N(0,1)): {[round(v, 4) for v in noise_only]}")
    print(f"  perm_y importance: {perm_y_imp:.4f}")
    print(f"  threshold = min(noise): {threshold:.5f}")

    keep, drop = [], []
    for feat in Xtr.columns:
        if feat in noise_names:
            continue
        imp = fi_dict.get(feat, 0.0)
        if feat in NEVER_PRUNE or feat.endswith("_te") or "_te_a" in feat:
            keep.append((feat, float(imp)))
            continue
        (keep if imp > threshold else drop).append((feat, float(imp)))

    print(f"\n  kept {len(keep)}, dropped {len(drop)} (of {Xtr.shape[1] - len(noise_names)} real features)")
    if drop:
        print(f"  dropped (lowest 10): {[f for f, _ in drop[:10]]}")
        print(f"  dropped (highest 5 below threshold): {sorted(drop, key=lambda x: -x[1])[:5]}")

    # The pruned list is expressed against the post-fold-prepare column names,
    # which include the per-fold TE columns. To make the prune apply universally,
    # we map back to the build_features() output feature list and drop only those.
    raw_features_kept = [f for f in features if f in dict(keep) or f in cat_cols or f not in fi_dict]
    raw_features_dropped = [f for f in features if f not in raw_features_kept]
    print(f"\n  pre-TE features kept: {len(raw_features_kept)}  dropped: {len(raw_features_dropped)}")
    if raw_features_dropped:
        print(f"  raw drops: {raw_features_dropped[:20]}")

    out = {
        "noise_threshold_median": threshold,
        "noise_importances": {f"__noise_{i}__": noise_only[i] for i in range(N_NOISE)} | {"__perm_y__": perm_y_imp},
        "kept_features": raw_features_kept,
        "dropped_features": raw_features_dropped,
        "kept_importances": {f: i for f, i in keep},
        "dropped_importances": {f: i for f, i in drop},
        "raw_feature_count_input": len(features),
        "raw_feature_count_kept": len(raw_features_kept),
    }
    out_path = ART_V12 / "noise_floor_features.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
