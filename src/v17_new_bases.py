"""v17 new base models for the NNLS stack pool.

Trains 3 new bases on synth-only training data with district GroupKFold(5):
  - HistGradientBoosting (sklearn): different histogram binning vs LGB/XGB
  - RandomForest: bagging-not-boosting, full-depth trees
  - CatBoost Quantile(alpha=0.7): asymmetric loss (different from MAE)

Saves length-20084 OOFs + length-5300 test predictions to artifacts_v17/.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import catboost as cb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

from improved_model_v11 import (
    build_features, cm as cm_fn, SEED, N_FOLDS, ID, TARGET,
)
from v12_common import ART_V12

ROOT = Path(__file__).resolve().parents[1]
ART_V17 = ROOT / "data" / "processed" / "artifacts" / "artifacts_v17"
ART_V17.mkdir(parents=True, exist_ok=True)
SUB = ROOT / "submissions"


def encode_categoricals(Xtr, Xva, Xte, cat_cols):
    """Train-only LabelEncoder with __UNSEEN__ fallback for HGB/RF."""
    Xtr, Xva, Xte = Xtr.copy(), Xva.copy(), Xte.copy()
    for c in cat_cols:
        if c not in Xtr.columns:
            continue
        tr = Xtr[c].astype(str).fillna("__MISSING__")
        va = Xva[c].astype(str).fillna("__MISSING__")
        te = Xte[c].astype(str).fillna("__MISSING__")
        le = LabelEncoder()
        le.fit(list(tr.unique()) + ["__UNSEEN__"])
        known = set(le.classes_)
        va = va.where(va.isin(known), "__UNSEEN__")
        te = te.where(te.isin(known), "__UNSEEN__")
        Xtr[c] = le.transform(tr)
        Xva[c] = le.transform(va)
        Xte[c] = le.transform(te)
    return Xtr, Xva, Xte


def per_fold_te(tr_vals, va_vals, te_vals, y_tr):
    df_tr = pd.DataFrame({"col": tr_vals, "y": y_tr})
    mp = df_tr.groupby("col")["y"].mean()
    gm = y_tr.mean()
    return (
        pd.Series(tr_vals).map(mp).fillna(gm).values,
        pd.Series(va_vals).map(mp).fillna(gm).values,
        pd.Series(te_vals).map(mp).fillna(gm).values,
    )


def main():
    print("=" * 70)
    print("v17 — HGB + RF + CAT-Q7 new bases on synth-only")
    print("=" * 70)
    X_full, y_full, X_test, test_ids, features, cat_cols, district_groups_full, synth_mask = build_features(
        include_occurrence_inundation=True,
    )
    X = X_full.loc[synth_mask].reset_index(drop=True)
    y = y_full.loc[synth_mask].reset_index(drop=True).values
    Xte = X_test.copy().reset_index(drop=True)
    groups = district_groups_full[synth_mask]
    print(f"  X={X.shape}  Xte={Xte.shape}")

    TE_COLS = [c for c in ["district", "soil_type", "landcover", "urban_rural"] if c in features]

    gkf = GroupKFold(n_splits=N_FOLDS)
    oof_hgb = np.zeros(len(y))
    oof_rf  = np.zeros(len(y))
    oof_q7  = np.zeros(len(y))
    tst_hgb = np.zeros(len(Xte))
    tst_rf  = np.zeros(len(Xte))
    tst_q7  = np.zeros(len(Xte))

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=groups), 1):
        print(f"\n--- Fold {fold} ---")
        Xtr_raw = X.iloc[tr].copy()
        Xva_raw = X.iloc[va].copy()
        Xte_raw = Xte.copy()
        ytr, yva = y[tr], y[va]

        for col in TE_COLS:
            tr_te, va_te, te_te = per_fold_te(Xtr_raw[col].values, Xva_raw[col].values, Xte_raw[col].values, ytr)
            Xtr_raw[f"{col}_te"] = tr_te
            Xva_raw[f"{col}_te"] = va_te
            Xte_raw[f"{col}_te"] = te_te

        Xtr_e, Xva_e, Xte_e = encode_categoricals(Xtr_raw, Xva_raw, Xte_raw, cat_cols)

        imp = SimpleImputer(strategy="median")
        Xtr_i = imp.fit_transform(Xtr_e.values)
        Xva_i = imp.transform(Xva_e.values)
        Xte_i = imp.transform(Xte_e.values)

        # HistGradientBoosting
        hgb = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.05, max_iter=2000, max_depth=8,
            min_samples_leaf=30, l2_regularization=0.1, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=100, random_state=SEED,
        )
        hgb.fit(Xtr_i, ytr)
        oof_hgb[va] = hgb.predict(Xva_i)
        tst_hgb += hgb.predict(Xte_i) / N_FOLDS
        print(f"  HGB    RMSE={np.sqrt(mean_squared_error(yva, oof_hgb[va])):.5f}")

        # RandomForest
        rf = RandomForestRegressor(
            n_estimators=500, max_depth=None, min_samples_leaf=5,
            n_jobs=-1, random_state=SEED,
        )
        rf.fit(Xtr_i, ytr)
        oof_rf[va] = rf.predict(Xva_i)
        tst_rf += rf.predict(Xte_i) / N_FOLDS
        print(f"  RF     RMSE={np.sqrt(mean_squared_error(yva, oof_rf[va])):.5f}")

        # CatBoost Quantile(0.7) — asymmetric loss; reuses v6 params skeleton
        cat_idx = [Xtr_e.columns.tolist().index(c) for c in cat_cols if c in Xtr_e.columns]
        m = cb.CatBoostRegressor(
            loss_function="Quantile:alpha=0.7",
            learning_rate=0.04816260673412846, depth=5,
            l2_leaf_reg=3.0250412944125444, bagging_temperature=0.909674891937747,
            random_strength=2.5943417914394113, border_count=40,
            min_data_in_leaf=5, iterations=3000, early_stopping_rounds=100,
            verbose=0, task_type="GPU", devices="0", random_seed=SEED,
            cat_features=cat_idx,
        )
        m.fit(Xtr_e, ytr, eval_set=(Xva_e, yva), use_best_model=True)
        oof_q7[va] = m.predict(Xva_e)
        tst_q7 += m.predict(Xte_e) / N_FOLDS
        print(f"  CAT-Q7 RMSE={np.sqrt(mean_squared_error(yva, oof_q7[va])):.5f}")

    # Clip predictions and save
    for name, oof, tst in (("hgb", oof_hgb, tst_hgb), ("rf", oof_rf, tst_rf), ("cat_q7", oof_q7, tst_q7)):
        oof_c = np.clip(oof, 0.0, 1.0)
        tst_c = np.clip(tst, 0.0, 1.0)
        np.save(ART_V17 / f"oof_{name}.npy", oof_c)
        np.save(ART_V17 / f"tst_{name}.npy", tst_c)
        print(f"  {name:6s} solo OOF cm={cm_fn(y, oof_c):.5f}  mean={oof_c.mean():.4f}  std={oof_c.std():.4f}")

    print(f"\nWrote {ART_V17}/oof_{{hgb,rf,cat_q7}}.npy and tst_*.npy")


if __name__ == "__main__":
    main()
