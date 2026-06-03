"""v12 main pipeline.

Runs 5 models × 3 transforms × 5 folds with AV-weighted training and synth-only
filtering. Picks the best transform per model on AV-weighted cm. Saves
OOF/test arrays per (model, transform) and a `best_transform_per_model.json`
manifest for the downstream stacker.

Models: cat_mae, cat_rmse, xgb_opt (Optuna-tuned), mlp (3-seed bag), tabnet.
Transforms: logit, sqrt, rank.

Prerequisites:
  - data/processed/artifacts/artifacts_v12/noise_floor_features.json  (run v12_noise_prune.py)
  - data/processed/artifacts/artifacts_v12/best_xgb_params_v12.json   (run tune_xgb_v12.py)
  - data/processed/artifacts/artifacts_v7_1/train_test_likeness.npy   (already present)
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import catboost as cb
import xgboost as xgb

from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression

from improved_model_v11 import (
    build_features, fold_prepare,
    cm as cm_fn, cm_components, cm_weighted,
    nested_isotonic_oof, SEED, N_FOLDS, ID, TARGET,
)

from v12_common import (
    ART_V11, ART_V12, ART_V71, SUB, TRANSFORMS,
    transform_y, inverse_transform, rank_fwd,
)
from v12_mlp_tabnet import train_mlp_bag, train_tabnet


TRANSFORM_NAMES = ("logit", "sqrt", "rank")
MODEL_NAMES = ("cat_mae", "cat_rmse", "xgb_opt", "mlp", "tabnet")


def load_pruned(features_all):
    p = ART_V12 / "noise_floor_features.json"
    if not p.exists():
        print(f"  WARN: {p} missing — using all {len(features_all)} features.")
        return features_all
    d = json.loads(p.read_text())
    keep = set(d["kept_features"])
    out = [f for f in features_all if f in keep]
    print(f"  pruned features: {len(out)} of {len(features_all)}  (dropped {len(features_all) - len(out)})")
    return out


def load_xgb_params():
    p = ART_V12 / "best_xgb_params_v12.json"
    if not p.exists():
        print(f"  WARN: {p} missing — using XGB_BASE defaults from v11.")
        from improved_model_v11 import XGB_BASE
        return dict(XGB_BASE), None
    d = json.loads(p.read_text())
    params = dict(
        objective="reg:squarederror", eval_metric="rmse",
        tree_method="hist", device="cuda", verbosity=0,
        early_stopping_rounds=100, random_state=SEED,
    )
    params.update(d["best_params"])
    return params, d.get("transform")


def transform_for_val(name, state, y_va):
    """Apply the train-fit state to validation targets so the model's output
    space matches the val target space (matters for rank's empirical-CDF state)."""
    if name == "rank":
        return rank_fwd(y_va, state)
    fit, fwd, _ = TRANSFORMS[name]
    return fwd(y_va, None)


def cv_cat(loss_name, X, y, X_test, splits, cat_cols, av_w, transform_name, label=""):
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    fold_log = []
    for fold, (tr, va) in enumerate(splits, 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols)
        cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
        y_tr = y.iloc[tr].values
        y_va = y.iloc[va].values
        state, y_tr_t = transform_y(transform_name, y_tr)
        y_va_t = transform_for_val(transform_name, state, y_va)
        params = dict(
            learning_rate=0.0482, depth=5, l2_leaf_reg=3.03,
            bagging_temperature=0.91, random_strength=2.59,
            border_count=128, min_data_in_leaf=5,
            iterations=3000, early_stopping_rounds=100,
            task_type="GPU", verbose=0, random_seed=SEED,
            loss_function=("MAE" if loss_name == "MAE" else "RMSE"),
        )
        m = cb.CatBoostRegressor(**params, cat_features=cat_idx)
        m.fit(Xtr, y_tr_t, sample_weight=av_w[tr],
              eval_set=(Xva, y_va_t), use_best_model=True)
        p_va = inverse_transform(transform_name, m.predict(Xva), state)
        p_te = inverse_transform(transform_name, m.predict(Xte), state)
        oof[va] = p_va
        tst += p_te / len(splits)
        comp = cm_components(y_va, p_va)
        comp["cm_w"] = cm_weighted(y_va, p_va, av_w[va])
        comp["fold"] = fold
        fold_log.append(comp)
        print(f"    {label} CAT-{loss_name} t={transform_name} fold {fold}  "
              f"RMSE={comp['rmse']:.5f}  cm={comp['cm']:.5f}  cm_w={comp['cm_w']:.5f}")
    return oof, tst, fold_log


def cv_xgb(X, y, X_test, splits, cat_cols, av_w, transform_name, xgb_params, label=""):
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    fold_log = []
    for fold, (tr, va) in enumerate(splits, 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols)
        y_tr = y.iloc[tr].values
        y_va = y.iloc[va].values
        state, y_tr_t = transform_y(transform_name, y_tr)
        y_va_t = transform_for_val(transform_name, state, y_va)
        m = xgb.XGBRegressor(**xgb_params)
        m.fit(Xtr, y_tr_t, eval_set=[(Xva, y_va_t)],
              sample_weight=av_w[tr], verbose=False)
        p_va = inverse_transform(transform_name, m.predict(Xva), state)
        p_te = inverse_transform(transform_name, m.predict(Xte), state)
        oof[va] = p_va
        tst += p_te / len(splits)
        comp = cm_components(y_va, p_va)
        comp["cm_w"] = cm_weighted(y_va, p_va, av_w[va])
        comp["fold"] = fold
        fold_log.append(comp)
        print(f"    {label} XGB-opt t={transform_name} fold {fold}  "
              f"RMSE={comp['rmse']:.5f}  cm={comp['cm']:.5f}  cm_w={comp['cm_w']:.5f}")
    return oof, tst, fold_log


def cv_dl(kind, X, y, X_test, splits, cat_cols, av_w, transform_name, label=""):
    oof = np.zeros(len(X))
    tst = np.zeros(len(X_test))
    fold_log = []
    for fold, (tr, va) in enumerate(splits, 1):
        Xtr, Xva, Xte = fold_prepare(X, y, X_test, tr, va, cat_cols)
        y_tr = y.iloc[tr].values
        y_va = y.iloc[va].values
        state, y_tr_t = transform_y(transform_name, y_tr)
        y_va_t = transform_for_val(transform_name, state, y_va)
        if kind == "mlp":
            z_va, z_te = train_mlp_bag(Xtr, y_tr_t, Xva, y_va_t, Xte, av_w[tr], transform_name)
        elif kind == "tabnet":
            z_va, z_te = train_tabnet(Xtr, y_tr_t, Xva, y_va_t, Xte, av_w[tr], transform_name)
        else:
            raise ValueError(kind)
        p_va = inverse_transform(transform_name, z_va, state)
        p_te = inverse_transform(transform_name, z_te, state)
        oof[va] = p_va
        tst += p_te / len(splits)
        comp = cm_components(y_va, p_va)
        comp["cm_w"] = cm_weighted(y_va, p_va, av_w[va])
        comp["fold"] = fold
        fold_log.append(comp)
        print(f"    {label} {kind.upper()} t={transform_name} fold {fold}  "
              f"RMSE={comp['rmse']:.5f}  cm={comp['cm']:.5f}  cm_w={comp['cm_w']:.5f}")
    return oof, tst, fold_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODEL_NAMES),
                    help="Subset of models to run.")
    ap.add_argument("--transforms", nargs="*", default=list(TRANSFORM_NAMES),
                    help="Subset of transforms to sweep.")
    ap.add_argument("--smoke", action="store_true",
                    help="Smoke mode: 1 fold, lower iterations. Skips full save.")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 70)
    print("v12 MAIN — 5 models × 3 transforms × 5 folds (AV-weighted, synth-only)")
    print("=" * 70)

    X_full, y_full, X_test, test_ids, features_all, cat_cols_all, district_groups_full, synth_mask = build_features(
        include_occurrence_inundation=True,
    )
    features = load_pruned(features_all)
    cat_cols = [c for c in cat_cols_all if c in features]
    X_full = X_full[features]
    X_test = X_test[features]

    X = X_full.loc[synth_mask].reset_index(drop=True)
    y = y_full.loc[synth_mask].reset_index(drop=True)
    district_groups = district_groups_full[synth_mask]
    likeness = np.load(ART_V71 / "train_test_likeness.npy")[synth_mask]
    av_w = np.clip(likeness / likeness.mean(), 0.3, 3.0)
    print(f"  X={X.shape}  cats={len(cat_cols)}  av_w mean={av_w.mean():.3f}")

    xgb_params, xgb_tune_transform = load_xgb_params()
    if xgb_tune_transform:
        print(f"  XGB tuned with transform={xgb_tune_transform}; will still sweep all selected transforms.")

    gkf = GroupKFold(n_splits=N_FOLDS)
    splits = list(gkf.split(np.zeros(len(y)), y, groups=district_groups))
    if args.smoke:
        splits = [splits[0]]
        print(f"  SMOKE: using 1 fold only.")

    results = {}     # (model, transform) -> {"oof": arr, "tst": arr, "folds": list, "cm_w_mean": float}
    for model in args.models:
        for transform in args.transforms:
            key = f"{model}__{transform}"
            print(f"\n  === {key} ===")
            t_start = time.time()
            try:
                if model == "cat_mae":
                    oof, tst, folds = cv_cat("MAE", X, y, X_test, splits, cat_cols, av_w, transform, key)
                elif model == "cat_rmse":
                    oof, tst, folds = cv_cat("RMSE", X, y, X_test, splits, cat_cols, av_w, transform, key)
                elif model == "xgb_opt":
                    oof, tst, folds = cv_xgb(X, y, X_test, splits, cat_cols, av_w, transform, xgb_params, key)
                elif model == "mlp":
                    oof, tst, folds = cv_dl("mlp", X, y, X_test, splits, cat_cols, av_w, transform, key)
                elif model == "tabnet":
                    oof, tst, folds = cv_dl("tabnet", X, y, X_test, splits, cat_cols, av_w, transform, key)
                else:
                    print(f"    skipped unknown model {model}")
                    continue
            except Exception as e:
                print(f"    {key} FAILED: {e}")
                continue

            cm_w_mean = float(np.mean([f["cm_w"] for f in folds]))
            cm_mean = float(np.mean([f["cm"] for f in folds]))
            print(f"    {key} mean cm={cm_mean:.5f}  cm_w={cm_w_mean:.5f}  in {time.time() - t_start:.0f}s")
            results[key] = {
                "model": model, "transform": transform,
                "oof": oof, "tst": tst, "folds": folds,
                "cm_mean": cm_mean, "cm_w_mean": cm_w_mean,
            }
            if not args.smoke:
                np.save(ART_V12 / f"oof_{key}.npy", oof)
                np.save(ART_V12 / f"tst_{key}.npy", tst)

    if not args.smoke:
        np.save(ART_V12 / "y.npy", y.values)
        np.save(ART_V12 / "district_groups.npy", district_groups)
        np.save(ART_V12 / "synth_mask.npy", synth_mask)
        np.save(ART_V12 / "av_w.npy", av_w)

    # Best transform per model
    best_per_model = {}
    print("\n" + "=" * 70)
    print("Best transform per model (by mean cm_w across folds)")
    print("=" * 70)
    for model in args.models:
        cands = [(k, v["cm_w_mean"]) for k, v in results.items() if v["model"] == model]
        if not cands:
            continue
        cands.sort(key=lambda x: x[1])
        winner = cands[0]
        loser = cands[-1]
        best_per_model[model] = {
            "transform": results[winner[0]]["transform"],
            "cm_w_mean": winner[1],
            "all": {results[k]["transform"]: cm for k, cm in cands},
        }
        print(f"  {model:>10s} -> {results[winner[0]]['transform']:>5s}  cm_w={winner[1]:.5f}  "
              f"(vs worst {results[loser[0]]['transform']:>5s} {loser[1]:.5f})")

    if not args.smoke:
        with open(ART_V12 / "best_transform_per_model.json", "w") as f:
            json.dump(best_per_model, f, indent=2)

    # Pull together full metrics dump
    summary = {
        "duration_sec": round(time.time() - t0, 1),
        "models_run": list(args.models),
        "transforms_run": list(args.transforms),
        "best_transform_per_model": best_per_model,
        "per_combo": {k: {"cm_mean": v["cm_mean"], "cm_w_mean": v["cm_w_mean"]}
                       for k, v in results.items()},
    }
    if not args.smoke:
        with open(ART_V12 / "metrics.json", "w") as f:
            json.dump(summary, f, indent=2)

    print(f"\n  Total wall time: {summary['duration_sec']:.0f}s")
    print(f"  Saved to: {ART_V12}")


if __name__ == "__main__":
    main()
