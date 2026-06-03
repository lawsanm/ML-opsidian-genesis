"""v12 stacker — nonneg Ridge over v12 + v11 + v7.2 base OOFs.

Per-fold NNLS coefficients on the spatial KMeans GroupKFold(5) split. After
the first stacker pass, applies a weight-stability filter: drop any base
whose Ridge weight std across the 5 stacker folds is > 50% of its mean weight.
Refit stacker on the reduced base set. Then nested-isotonic for validation +
full-fit isotonic for the submission.

Writes submissions/v12_main.csv and metrics into artifacts_v12/.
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
from v12_common import ART_V11, ART_V12, ART_V72, ART_V71, SUB


STABILITY_THRESHOLD = 0.5  # drop base if weight std/mean > 0.5


def load_v12_oofs():
    manifest_p = ART_V12 / "best_transform_per_model.json"
    if not manifest_p.exists():
        raise SystemExit("v12 manifest missing — run improved_model_v12.py first.")
    manifest = json.loads(manifest_p.read_text())
    oofs, tsts = {}, {}
    for model, info in manifest.items():
        t = info["transform"]
        key = f"{model}__{t}"
        oof_p = ART_V12 / f"oof_{key}.npy"
        tst_p = ART_V12 / f"tst_{key}.npy"
        if not (oof_p.exists() and tst_p.exists()):
            print(f"  WARN: missing {oof_p.name} or {tst_p.name}, skipping {model}.")
            continue
        oofs[f"v12_{model}"] = np.load(oof_p)
        tsts[f"v12_{model}"] = np.load(tst_p)
    return oofs, tsts


def load_legacy_oofs(n_synth):
    """Load v11 base OOFs (length n_synth) and v7.2 PL OOFs (length n_full)."""
    oofs, tsts = {}, {}
    for k in ("cat_mae", "cat_rmse", "xgb", "lgb"):
        oof_p = ART_V11 / f"oof_{k}.npy"
        tst_p = ART_V11 / f"tst_{k}.npy"
        if oof_p.exists() and tst_p.exists():
            arr = np.load(oof_p)
            if len(arr) == n_synth:
                oofs[f"v11_{k}"] = arr
                tsts[f"v11_{k}"] = np.load(tst_p)
            else:
                print(f"  v11 oof_{k} length {len(arr)} ≠ synth {n_synth}, skip.")
    # v7.2 PL arrays — these are full-train length (20886), so we apply synth mask.
    synth_mask = np.load(ART_V12 / "synth_mask.npy")
    for k in ("cat_mae_pl", "cat_rmse_pl"):
        oof_p = ART_V72 / f"oof_{k}.npy"
        tst_p = ART_V72 / f"tst_{k}.npy"
        if oof_p.exists() and tst_p.exists():
            arr_full = np.load(oof_p)
            if len(arr_full) == len(synth_mask):
                oofs[f"v72_{k}"] = arr_full[synth_mask]
                tsts[f"v72_{k}"] = np.load(tst_p)
            elif len(arr_full) == n_synth:
                oofs[f"v72_{k}"] = arr_full
                tsts[f"v72_{k}"] = np.load(tst_p)
    return oofs, tsts


def spatial_kmeans_groups(X, y_len, seed=SEED, n_clusters=20):
    """Approximate v10/v11 spatial GroupKFold groups using KMeans-20 on lat/lon."""
    coords = X[["latitude", "longitude"]].copy()
    coords = coords.fillna(coords.median()).values
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(coords)
    assert len(km) == y_len
    return km


def stack_fold_coefs(oof_mat, y, w, splits):
    """Fit per-fold NNLS coefficients with intercept. Returns (coefs (folds, M+1), oof_pred (N,))."""
    n_folds = len(splits)
    n_models = oof_mat.shape[1]
    oof_pred = np.zeros(len(y))
    coefs = np.zeros((n_folds, n_models + 1))
    for i, (tr, va) in enumerate(splits):
        A = np.column_stack([np.ones(len(tr)), oof_mat[tr]])  # bias + features
        b = y[tr]
        # Weighted NNLS via scaling
        sw = np.sqrt(np.asarray(w, dtype=float))[tr]
        Aw = A * sw[:, None]
        bw = b * sw
        x, _ = nnls(Aw, bw)
        coefs[i] = x
        oof_pred[va] = A[:0].shape[1]  # placeholder
        oof_pred[va] = np.column_stack([np.ones(len(va)), oof_mat[va]]).dot(x)
    return coefs, oof_pred


def weight_stability_filter(coefs, keys):
    """Returns (kept_indices, stability_table). Drops bases whose std/mean > threshold."""
    feature_coefs = coefs[:, 1:]  # drop bias
    mean = feature_coefs.mean(axis=0)
    std = feature_coefs.std(axis=0)
    ratio = np.where(mean > 1e-8, std / np.maximum(mean, 1e-8), np.inf)
    keep = ratio <= STABILITY_THRESHOLD
    # Always keep at least 3 of the largest-mean bases as a fallback
    if keep.sum() < 3:
        top = np.argsort(-mean)[:3]
        for i in top:
            keep[i] = True
    table = []
    for j, k in enumerate(keys):
        table.append({
            "name": k, "mean": float(mean[j]), "std": float(std[j]),
            "std_over_mean": float(ratio[j]) if np.isfinite(ratio[j]) else None,
            "keep": bool(keep[j]),
        })
    return np.where(keep)[0], table


def stack_predict_test(tst_mat, coefs):
    """Final prediction = mean over fold coefs (more stable than refitting full)."""
    A = np.column_stack([np.ones(len(tst_mat)), tst_mat])
    out = np.zeros(len(tst_mat))
    for i in range(coefs.shape[0]):
        out += A.dot(coefs[i]) / coefs.shape[0]
    return out


def main():
    print("=" * 70)
    print("v12 STACKER")
    print("=" * 70)

    # Load data state matching v12 pipeline
    X_full, y_full, X_test, test_ids, _, _, district_groups_full, synth_mask = build_features(
        include_occurrence_inundation=True,
    )
    X = X_full.loc[synth_mask].reset_index(drop=True)
    y_arr = y_full.loc[synth_mask].reset_index(drop=True).values
    district_groups = district_groups_full[synth_mask]
    av_w = np.load(ART_V12 / "av_w.npy")
    print(f"  X={X.shape}  synth y len={len(y_arr)}")

    # Load bases
    v12_oof, v12_tst = load_v12_oofs()
    legacy_oof, legacy_tst = load_legacy_oofs(len(y_arr))
    all_oof = {**v12_oof, **legacy_oof}
    all_tst = {**v12_tst, **legacy_tst}
    print(f"  base models: {len(all_oof)} ({list(all_oof.keys())})")

    keys = list(all_oof.keys())
    oof_mat = np.column_stack([all_oof[k] for k in keys])
    tst_mat = np.column_stack([all_tst[k] for k in keys])

    # Spatial KMeans GroupKFold (matches v10/v11 stack pattern)
    sp_groups = spatial_kmeans_groups(X, len(y_arr))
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
        print(f"    {flag}  {row['name']:>22s}  mean={row['mean']:+.4f}  std={row['std']:.4f}  std/mean={sm_str}")

    keys2 = [keys[i] for i in keep_idx]
    print(f"\n  Pass 2: refit on {len(keys2)} stable bases: {keys2}")
    oof_mat2 = oof_mat[:, keep_idx]
    tst_mat2 = tst_mat[:, keep_idx]
    coefs2, oof_pred2 = stack_fold_coefs(oof_mat2, y_arr, av_w, splits)

    comp_full = cm_components(y_arr, oof_pred1)
    cmw_full = cm_weighted(y_arr, oof_pred1, av_w)
    comp_stable = cm_components(y_arr, oof_pred2)
    cmw_stable = cm_weighted(y_arr, oof_pred2, av_w)
    print(f"\n  Full-set  OOF: cm={comp_full['cm']:.5f}  cm_w={cmw_full:.5f}  R²={comp_full['r2']:.4f}")
    print(f"  Stable    OOF: cm={comp_stable['cm']:.5f}  cm_w={cmw_stable:.5f}  R²={comp_stable['r2']:.4f}")

    # Use the better one
    if cmw_stable <= cmw_full:
        chosen_keys = keys2
        chosen_coefs = coefs2
        chosen_oof = oof_pred2
        chosen_tst_mat = tst_mat2
        chosen_label = "stable"
    else:
        chosen_keys = keys
        chosen_coefs = coefs1
        chosen_oof = oof_pred1
        chosen_tst_mat = tst_mat
        chosen_label = "full"
    print(f"\n  Picked: {chosen_label} ({len(chosen_keys)} bases)")

    # Test predictions averaged across the per-fold coefs
    chosen_tst = stack_predict_test(chosen_tst_mat, chosen_coefs)
    chosen_tst = np.clip(chosen_tst, 0, 1)

    # Isotonic
    nested = np.zeros_like(chosen_oof)
    for tr, va in gkf.split(chosen_oof, y_arr, groups=sp_groups):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(chosen_oof[tr], y_arr[tr])
        nested[va] = iso.predict(chosen_oof[va])
    nested_comp = cm_components(y_arr, nested)
    nested_w = cm_weighted(y_arr, nested, av_w)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(chosen_oof, y_arr)
    oof_final = iso.predict(np.clip(chosen_oof, 0, 1))
    tst_final = iso.predict(chosen_tst)
    final_comp = cm_components(y_arr, oof_final)
    final_w = cm_weighted(y_arr, oof_final, av_w)
    print(f"  nested iso : cm={nested_comp['cm']:.5f}  cm_w={nested_w:.5f}  R²={nested_comp['r2']:.4f}")
    print(f"  fullfit iso: cm={final_comp['cm']:.5f}  cm_w={final_w:.5f}  R²={final_comp['r2']:.4f}")
    print(f"  optimism gap: {final_w - nested_w:+.5f}")

    # Save artifacts
    np.save(ART_V12 / "oof_stack.npy", chosen_oof)
    np.save(ART_V12 / "tst_stack.npy", chosen_tst)
    np.save(ART_V12 / "oof_final.npy", oof_final)
    np.save(ART_V12 / "tst_final.npy", tst_final)
    np.save(ART_V12 / "oof_nested_iso.npy", nested)

    sub = pd.DataFrame({ID: test_ids, TARGET: np.clip(tst_final, 0, 1)})
    sub.to_csv(SUB / "v12_main.csv", index=False)
    print(f"\nWrote {SUB / 'v12_main.csv'}")

    out = {
        "chosen_label": chosen_label,
        "chosen_keys": chosen_keys,
        "fold_coefs": chosen_coefs.tolist(),
        "stability": stability,
        "metrics": {
            "full_set_oof": {"cm_w": cmw_full, **comp_full},
            "stable_set_oof": {"cm_w": cmw_stable, **comp_stable},
            "nested_iso": {"cm_w": nested_w, **nested_comp},
            "full_iso": {"cm_w": final_w, **final_comp},
            "optimism_gap": final_w - nested_w,
        },
    }
    with open(ART_V12 / "stack_metrics.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
