"""v17 Caruana ensemble over all available OOFs.

Alternative to NNLS: Caruana hill-climbing with bagging is more robust on
small effective sample sizes. May find a denser mix than NNLS's sparse pick.

Loads ALL OOF arrays from artifacts_v12/v11/v7.2/v9/v14/v15/v16/v17 and
runs 80 iters x 15 bags optimizing the AV-weighted custom metric.

Output: submissions/v17_caruana.csv
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold

from improved_model_v11 import (
    build_features, cm as cm_fn, cm_components, cm_weighted, SEED, N_FOLDS, ID, TARGET,
)
from v12_common import ART_V11, ART_V12, ART_V72, SUB

ART_V14_PL = ART_V12.parent / "artifacts_v14_pl"
ART_V15_PL = ART_V12.parent / "artifacts_v15_pl"
ART_V16_PL = ART_V12.parent / "artifacts_v16_pl"
ART_V17    = ART_V12.parent / "artifacts_v17"
ART_V9     = ART_V12.parent / "artifacts_v9"


def load_v12_oofs():
    manifest = json.loads((ART_V12 / "best_transform_per_model.json").read_text())
    oofs, tsts = {}, {}
    for model, info in manifest.items():
        key = f"{model}__{info['transform']}"
        oof_p = ART_V12 / f"oof_{key}.npy"
        tst_p = ART_V12 / f"tst_{key}.npy"
        if oof_p.exists() and tst_p.exists():
            oofs[f"v12_{model}"] = np.load(oof_p)
            tsts[f"v12_{model}"] = np.load(tst_p)
    return oofs, tsts


def load_legacy(n_synth, synth_mask):
    oofs, tsts = {}, {}
    for k in ("cat_mae", "cat_rmse", "xgb", "lgb"):
        oof_p = ART_V11 / f"oof_{k}.npy"
        tst_p = ART_V11 / f"tst_{k}.npy"
        if oof_p.exists() and tst_p.exists():
            arr = np.load(oof_p)
            if len(arr) == n_synth:
                oofs[f"v11_{k}"] = arr
                tsts[f"v11_{k}"] = np.load(tst_p)
    for k in ("cat_mae_pl", "cat_rmse_pl"):
        oof_p = ART_V72 / f"oof_{k}.npy"
        tst_p = ART_V72 / f"tst_{k}.npy"
        if oof_p.exists() and tst_p.exists():
            arr = np.load(oof_p)
            if len(arr) == len(synth_mask):
                oofs[f"v72_{k}"] = arr[synth_mask]
                tsts[f"v72_{k}"] = np.load(tst_p)
    return oofs, tsts


def load_pl(art, prefix, synth_mask):
    oofs, tsts = {}, {}
    for k in ("cat_mae_pl", "cat_rmse_pl"):
        oof_p = art / f"oof_{k}.npy"
        tst_p = art / f"tst_{k}.npy"
        if oof_p.exists() and tst_p.exists():
            arr = np.load(oof_p)
            if len(arr) == len(synth_mask):
                oofs[f"{prefix}_{k}"] = arr[synth_mask]
                tsts[f"{prefix}_{k}"] = np.load(tst_p)
    return oofs, tsts


def load_v17(n_synth):
    oofs, tsts = {}, {}
    for k in ("hgb", "rf", "cat_q7"):
        oof_p = ART_V17 / f"oof_{k}.npy"
        tst_p = ART_V17 / f"tst_{k}.npy"
        if oof_p.exists() and tst_p.exists():
            arr = np.load(oof_p)
            if len(arr) == n_synth:
                oofs[f"v17_{k}"] = arr
                tsts[f"v17_{k}"] = np.load(tst_p)
    return oofs, tsts


def load_v9(synth_mask):
    oofs, tsts = {}, {}
    for k in ("cat_mae", "cat_rmse", "cat_huber", "lgb", "xgb", "ridge", "blend", "final"):
        oof_p = ART_V9 / f"oof_{k}.npy"
        tst_p = ART_V9 / f"tst_{k}.npy"
        if oof_p.exists() and tst_p.exists():
            arr = np.load(oof_p, allow_pickle=True)
            if len(arr) == len(synth_mask):
                oofs[f"v9_{k}"] = arr[synth_mask]
                tsts[f"v9_{k}"] = np.load(tst_p, allow_pickle=True)
    return oofs, tsts


def caruana_select(oof_dict, y, w, n_iters=200, n_bags=15, seed=SEED):
    """Caruana hill-climbing with bagging.
    Each bag: bootstrap row sample, greedy ensemble selection on bag rows.
    Aggregate by averaging per-bag selection frequencies.
    """
    keys = list(oof_dict.keys())
    M = np.stack([oof_dict[k] for k in keys], axis=1)
    N, K = M.shape
    rng = np.random.default_rng(seed)
    bag_counts = np.zeros(K)

    def score_bag(pred, rows):
        return cm_weighted(y[rows], pred[rows], w[rows])

    for bag in range(n_bags):
        rows = rng.choice(N, N, replace=True)
        cur = np.zeros(N)
        counts = np.zeros(K)
        for it in range(n_iters):
            best_m, best_s = None, np.inf
            for m in range(K):
                trial = (cur * it + M[:, m]) / (it + 1)
                s = score_bag(trial, rows)
                if s < best_s:
                    best_s, best_m = s, m
            cur = (cur * it + M[:, best_m]) / (it + 1)
            counts[best_m] += 1
        bag_counts += counts / counts.sum()
        print(f"    bag {bag+1}/{n_bags}: top model {keys[int(counts.argmax())]} ({int(counts.max())} picks)")
    weights = bag_counts / bag_counts.sum()
    blended = (M * weights[None, :]).sum(axis=1)
    return dict(zip(keys, weights)), blended, weights


def main():
    print("=" * 70)
    print("v17 Caruana over all OOFs")
    print("=" * 70)
    X_full, y_full, X_test, test_ids, _, _, district_groups_full, synth_mask = build_features(
        include_occurrence_inundation=True,
    )
    X = X_full.loc[synth_mask].reset_index(drop=True)
    y_arr = y_full.loc[synth_mask].reset_index(drop=True).values
    av_w = np.load(ART_V12 / "av_w.npy")

    all_oof, all_tst = {}, {}
    for loader in (load_v12_oofs(), load_legacy(len(y_arr), synth_mask),
                   load_v9(synth_mask), load_v17(len(y_arr))):
        all_oof.update(loader[0]); all_tst.update(loader[1])
    for prefix, art in (("v14pl", ART_V14_PL), ("v15pl", ART_V15_PL), ("v16pl", ART_V16_PL)):
        a, t = load_pl(art, prefix, synth_mask)
        all_oof.update(a); all_tst.update(t)

    print(f"  total OOFs: {len(all_oof)}")
    for k in all_oof:
        print(f"    {k:22s}  solo cm_w={cm_weighted(y_arr, all_oof[k], av_w):.5f}")

    weights_dict, oof_blend, w_vec = caruana_select(all_oof, y_arr, av_w)

    print("\nCaruana weights:")
    for k, w in sorted(weights_dict.items(), key=lambda x: -x[1]):
        if w > 0.005:
            print(f"  {k:22s}  w={w:.4f}")

    keys = list(all_oof.keys())
    tst_blend = sum(weights_dict[k] * all_tst[k] for k in keys)

    print(f"\nCaruana OOF cm_w (pre-iso): {cm_weighted(y_arr, oof_blend, av_w):.5f}")

    sp_groups = KMeans(n_clusters=20, random_state=SEED, n_init=10).fit_predict(
        X[["latitude", "longitude"]].fillna(X[["latitude", "longitude"]].median()).values
    )
    gkf = GroupKFold(n_splits=N_FOLDS)
    nested = np.zeros_like(oof_blend)
    for tr, va in gkf.split(oof_blend, y_arr, groups=sp_groups):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(oof_blend[tr], y_arr[tr])
        nested[va] = iso.predict(oof_blend[va])
    nested_w = cm_weighted(y_arr, nested, av_w)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(oof_blend, y_arr)
    oof_final = iso.predict(np.clip(oof_blend, 0, 1))
    tst_final = iso.predict(np.clip(tst_blend, 0, 1))
    full_w = cm_weighted(y_arr, oof_final, av_w)

    print(f"\n  nested iso cm_w : {nested_w:.5f}")
    print(f"  full-fit iso cm_w: {full_w:.5f}")
    print(f"  optimism gap     : {full_w - nested_w:+.5f}")
    print(f"  v15_pl_stack baseline cm_w: 0.40193")
    print(f"  delta vs v15_pl_stack    : {full_w - 0.40193:+.5f}")

    out = SUB / "v17_caruana.csv"
    pd.DataFrame({ID: test_ids, TARGET: np.clip(tst_final, 0, 1)}).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
