"""v14: extend the v12 NNLS stack with v9's saved OOFs.

v9 trained 5 trees + a Ridge baseline on full train, district GroupKFold, single
seed 42, no pseudo-labels, no adversarial weights. Its LB sub (0.38830) was
weaker than v6/v7.2/v12 because it lacked PL+AV, but the OOF arrays themselves
contain diverse signal — particularly:

  - v9_ridge: a LINEAR model (NO other base in the current stack is linear)
  - v9_cat_huber: NEW loss class (v11 only had RMSE+MAE; v12 dropped huber)
  - v9_cat_mae / v9_cat_rmse: different fold structure than v11's same-loss bases
  - v9_blend: Caruana over 5 trees, pre-iso
  - v9_final: same after full-fit isotonic

All v9 OOFs are length 20886 (full train, including 802 non-synth rows). We
mask to synth (same as v7.2 PL bases in v12_stack). This adds 8 candidates
to the NNLS stack; the stability filter will prune ones that don't earn weight.

Output: submissions/v14_stack_v9.csv
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.cluster import KMeans
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from scipy.optimize import nnls

from improved_model_v11 import (
    build_features, cm as cm_fn, cm_components, cm_weighted, SEED, N_FOLDS, ID, TARGET,
)
from v12_common import ART_V11, ART_V12, ART_V72, SUB

ART_V9 = ART_V12.parent / "artifacts_v9"


STABILITY_THRESHOLD = 0.5


def load_v12_oofs():
    manifest = json.loads((ART_V12 / "best_transform_per_model.json").read_text())
    oofs, tsts = {}, {}
    for model, info in manifest.items():
        t = info["transform"]
        key = f"{model}__{t}"
        oof_p = ART_V12 / f"oof_{key}.npy"
        tst_p = ART_V12 / f"tst_{key}.npy"
        if oof_p.exists() and tst_p.exists():
            oofs[f"v12_{model}"] = np.load(oof_p)
            tsts[f"v12_{model}"] = np.load(tst_p)
    return oofs, tsts


def load_legacy_oofs(n_synth, synth_mask):
    oofs, tsts = {}, {}
    # v11 (length n_synth)
    for k in ("cat_mae", "cat_rmse", "xgb", "lgb"):
        oof_p = ART_V11 / f"oof_{k}.npy"
        tst_p = ART_V11 / f"tst_{k}.npy"
        if oof_p.exists() and tst_p.exists():
            arr = np.load(oof_p)
            if len(arr) == n_synth:
                oofs[f"v11_{k}"] = arr
                tsts[f"v11_{k}"] = np.load(tst_p)
    # v7.2 PL (length full)
    for k in ("cat_mae_pl", "cat_rmse_pl"):
        oof_p = ART_V72 / f"oof_{k}.npy"
        tst_p = ART_V72 / f"tst_{k}.npy"
        if oof_p.exists() and tst_p.exists():
            arr_full = np.load(oof_p)
            if len(arr_full) == len(synth_mask):
                oofs[f"v72_{k}"] = arr_full[synth_mask]
                tsts[f"v72_{k}"] = np.load(tst_p)
    return oofs, tsts


def load_v9_oofs(synth_mask):
    """v9 OOFs are length 20886 (full train). Mask to synth."""
    oofs, tsts = {}, {}
    candidates = ("cat_mae", "cat_rmse", "cat_huber", "lgb", "xgb", "ridge", "blend", "final")
    for k in candidates:
        oof_p = ART_V9 / f"oof_{k}.npy"
        tst_p = ART_V9 / f"tst_{k}.npy"
        if oof_p.exists() and tst_p.exists():
            arr_full = np.load(oof_p, allow_pickle=True)
            if len(arr_full) == len(synth_mask):
                oofs[f"v9_{k}"] = arr_full[synth_mask]
                tsts[f"v9_{k}"] = np.load(tst_p, allow_pickle=True)
    return oofs, tsts


def spatial_kmeans_groups(X, n=20):
    coords = X[["latitude", "longitude"]].copy()
    coords = coords.fillna(coords.median()).values
    return KMeans(n_clusters=n, random_state=SEED, n_init=10).fit_predict(coords)


def stack_fold_coefs(oof_mat, y, w, splits):
    n_folds = len(splits)
    n_models = oof_mat.shape[1]
    oof_pred = np.zeros(len(y))
    coefs = np.zeros((n_folds, n_models + 1))
    for i, (tr, va) in enumerate(splits):
        A = np.column_stack([np.ones(len(tr)), oof_mat[tr]])
        b = y[tr]
        sw = np.sqrt(np.asarray(w, dtype=float))[tr]
        Aw = A * sw[:, None]
        bw = b * sw
        x, _ = nnls(Aw, bw)
        coefs[i] = x
        oof_pred[va] = np.column_stack([np.ones(len(va)), oof_mat[va]]).dot(x)
    return coefs, oof_pred


def weight_stability_filter(coefs, keys, thresh=STABILITY_THRESHOLD):
    fc = coefs[:, 1:]
    mean = fc.mean(axis=0)
    std = fc.std(axis=0)
    ratio = np.where(mean > 1e-8, std / np.maximum(mean, 1e-8), np.inf)
    keep = ratio <= thresh
    if keep.sum() < 3:
        top = np.argsort(-mean)[:3]
        for i in top:
            keep[i] = True
    table = []
    for j, k in enumerate(keys):
        table.append(dict(
            name=k, mean=float(mean[j]), std=float(std[j]),
            std_over_mean=float(ratio[j]) if np.isfinite(ratio[j]) else None,
            keep=bool(keep[j]),
        ))
    return np.where(keep)[0], table


def stack_predict_test(tst_mat, coefs):
    A = np.column_stack([np.ones(len(tst_mat)), tst_mat])
    out = np.zeros(len(tst_mat))
    for i in range(coefs.shape[0]):
        out += A.dot(coefs[i]) / coefs.shape[0]
    return out


def main():
    print("=" * 70)
    print("v14 STACK — v12 + v11 + v7.2 + v9 (NEW) bases")
    print("=" * 70)

    X_full, y_full, X_test, test_ids, _, _, district_groups_full, synth_mask = build_features(
        include_occurrence_inundation=True,
    )
    X = X_full.loc[synth_mask].reset_index(drop=True)
    y_arr = y_full.loc[synth_mask].reset_index(drop=True).values
    av_w = np.load(ART_V12 / "av_w.npy")
    print(f"  X={X.shape}  synth y len={len(y_arr)}")

    v12_oof, v12_tst = load_v12_oofs()
    legacy_oof, legacy_tst = load_legacy_oofs(len(y_arr), synth_mask)
    v9_oof, v9_tst = load_v9_oofs(synth_mask)

    all_oof = {**v12_oof, **legacy_oof, **v9_oof}
    all_tst = {**v12_tst, **legacy_tst, **v9_tst}
    print(f"  total bases: {len(all_oof)}")
    print(f"    v12 ({len(v12_oof)}): {list(v12_oof.keys())}")
    print(f"    legacy ({len(legacy_oof)}): {list(legacy_oof.keys())}")
    print(f"    v9 NEW ({len(v9_oof)}): {list(v9_oof.keys())}")

    keys = list(all_oof.keys())
    oof_mat = np.column_stack([all_oof[k] for k in keys])
    tst_mat = np.column_stack([all_tst[k] for k in keys])

    sp_groups = spatial_kmeans_groups(X)
    gkf = GroupKFold(n_splits=N_FOLDS)
    splits = list(gkf.split(np.zeros(len(y_arr)), y_arr, groups=sp_groups))

    print("\n  Pass 1: full base set")
    coefs1, oof_pred1 = stack_fold_coefs(oof_mat, y_arr, av_w, splits)
    keep_idx, stability = weight_stability_filter(coefs1, keys)
    print("  Stability table:")
    for row in stability:
        flag = "KEEP" if row["keep"] else "DROP"
        sm = row["std_over_mean"]
        sm_str = f"{sm:.3f}" if sm is not None and np.isfinite(sm) else "inf"
        print(f"    {flag}  {row['name']:>20s}  mean={row['mean']:+.4f}  std={row['std']:.4f}  std/mean={sm_str}")

    keys2 = [keys[i] for i in keep_idx]
    print(f"\n  Pass 2: refit on {len(keys2)} stable bases")
    oof_mat2 = oof_mat[:, keep_idx]
    tst_mat2 = tst_mat[:, keep_idx]
    coefs2, oof_pred2 = stack_fold_coefs(oof_mat2, y_arr, av_w, splits)

    comp_full = cm_components(y_arr, oof_pred1)
    cmw_full = cm_weighted(y_arr, oof_pred1, av_w)
    comp_stable = cm_components(y_arr, oof_pred2)
    cmw_stable = cm_weighted(y_arr, oof_pred2, av_w)
    print(f"\n  Full-set  OOF: cm={comp_full['cm']:.5f}  cm_w={cmw_full:.5f}  R^2={comp_full['r2']:.4f}")
    print(f"  Stable    OOF: cm={comp_stable['cm']:.5f}  cm_w={cmw_stable:.5f}  R^2={comp_stable['r2']:.4f}")
    print(f"  v12_main reference: cm=0.40407  cm_w=0.40242")

    if cmw_stable <= cmw_full:
        chosen_keys, chosen_coefs, chosen_oof, chosen_tst_mat = keys2, coefs2, oof_pred2, tst_mat2
        chosen_label = "stable"
    else:
        chosen_keys, chosen_coefs, chosen_oof, chosen_tst_mat = keys, coefs1, oof_pred1, tst_mat
        chosen_label = "full"
    print(f"  Picked: {chosen_label} ({len(chosen_keys)} bases)")

    chosen_tst = np.clip(stack_predict_test(chosen_tst_mat, chosen_coefs), 0, 1)

    # Nested + full-fit isotonic
    nested = np.zeros_like(chosen_oof)
    for tr, va in gkf.split(chosen_oof, y_arr, groups=sp_groups):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(chosen_oof[tr], y_arr[tr])
        nested[va] = iso.predict(chosen_oof[va])
    nested_w = cm_weighted(y_arr, nested, av_w)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(chosen_oof, y_arr)
    oof_final = iso.predict(np.clip(chosen_oof, 0, 1))
    tst_final = iso.predict(chosen_tst)
    final_w = cm_weighted(y_arr, oof_final, av_w)
    print(f"\n  nested iso : cm_w={nested_w:.5f}")
    print(f"  fullfit iso: cm_w={final_w:.5f}")
    print(f"  optimism gap: {final_w - nested_w:+.5f}")
    print(f"  delta vs v12_main: {final_w - 0.40242:+.5f}")

    out = SUB / "v14_stack_v9.csv"
    pd.DataFrame({ID: test_ids, TARGET: np.clip(tst_final, 0, 1)}).to_csv(out, index=False)
    print(f"\nWrote {out}")

    # Save weights for inspection
    with open(ART_V12 / "v14_stack_v9_metrics.json", "w") as f:
        json.dump({
            "chosen_label": chosen_label,
            "chosen_keys": chosen_keys,
            "fold_coefs_mean": chosen_coefs.mean(axis=0).tolist(),
            "stability": stability,
            "full_cm_w": cmw_full,
            "stable_cm_w": cmw_stable,
            "nested_iso_cm_w": nested_w,
            "full_iso_cm_w": final_w,
            "v12_main_baseline_cm_w": 0.40242,
            "delta_vs_v12_main": final_w - 0.40242,
        }, f, indent=2)


if __name__ == "__main__":
    main()
