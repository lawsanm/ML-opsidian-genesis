"""v14: Two post-hoc calibration experiments on top of the v12 stack OOF.

Phase 1 #2 — Quantile-matching: rank predictions, map ranks through the
                empirical CDF of train target. Forces output distribution
                to match target's (std 0.24 not 0.045). Attacks R² ceiling.

Phase 1 #6 — 2-param calibration: f(p) = mean(p) + factor*(p - mean(p)) + bias.
                Search (factor, bias) to minimize the AV-weighted custom
                metric on OOF. Spread-then-shift.

Reuses oof_stack (pre-iso), oof_final (post-iso), tst_stack, tst_final, y, av_w
from artifacts_v12/. Writes:
  submissions/v14_qmap.csv       — quantile mapping over pre-iso stack
  submissions/v14_2param.csv     — 2-param over post-iso stack
  submissions/v14_qmap_iso.csv   — quantile mapping over post-iso stack
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "data" / "processed" / "artifacts" / "artifacts_v12"
SUB = ROOT / "submissions"
DATA = ROOT / "data" / "raw"

ID, TARGET = "record_id", "flood_risk_score"


def cm(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    return (mae + rmse) / 2 * (1 + max(0, 1 - r2))


def cm_w(y_true, y_pred, w):
    w = np.asarray(w, dtype=float)
    w = w / w.mean()
    err = y_true - y_pred
    mae = np.average(np.abs(err), weights=w)
    rmse = np.sqrt(np.average(err ** 2, weights=w))
    ybar = np.average(y_true, weights=w)
    ss_res = np.sum(w * err ** 2)
    ss_tot = np.sum(w * (y_true - ybar) ** 2)
    r2 = 1 - ss_res / ss_tot
    return (mae + rmse) / 2 * (1 + max(0, 1 - r2))


def report(label, y, pred, w):
    print(
        f"  {label:>22s}  cm={cm(y, pred):.5f}  cm_w={cm_w(y, pred, w):.5f}  "
        f"R²={r2_score(y, pred):.4f}  std={pred.std():.4f}  "
        f"mean={pred.mean():.4f}"
    )


def quantile_map(oof_pred, tst_pred, y_train):
    """Map predicted ranks → empirical CDF of train target.

    OOF: rank within OOF → train target sorted by rank.
    Test: insert test predictions into combined (OOF+test) distribution,
          take per-row rank, map to train target via percentile interp.
    """
    n_train = len(y_train)
    y_sorted = np.sort(y_train)

    def map_to_target(arr_to_calibrate, ref_dist):
        ref_sorted = np.sort(ref_dist)
        ranks = np.searchsorted(ref_sorted, arr_to_calibrate, side="left")
        ranks = np.clip(ranks, 0, len(ref_sorted) - 1)
        pct = (ranks + 0.5) / len(ref_sorted)
        idx = np.clip((pct * n_train).astype(int), 0, n_train - 1)
        return y_sorted[idx]

    oof_q = map_to_target(oof_pred, oof_pred)
    tst_q = map_to_target(tst_pred, oof_pred)
    return oof_q, tst_q


def two_param_cal(oof_pred, tst_pred, y, w):
    mean_p = oof_pred.mean()

    def f(params, arr):
        factor, bias = params
        return np.clip(mean_p + factor * (arr - mean_p) + bias, 0.0, 1.0)

    def obj(params):
        return cm_w(y, f(params, oof_pred), w)

    best = None
    for f0 in (1.0, 1.5, 2.0, 3.0):
        for b0 in (0.0, -0.02, 0.02):
            res = minimize(obj, x0=[f0, b0], method="Nelder-Mead",
                           options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 2000})
            if best is None or res.fun < best.fun:
                best = res
    factor, bias = best.x
    print(f"  [2-param] best factor={factor:.4f}  bias={bias:+.5f}  cm_w(OOF)={best.fun:.5f}")
    return f(best.x, oof_pred), f(best.x, tst_pred)


def main():
    print("=" * 70)
    print("v14 — calibration experiments on v12 stack OOF")
    print("=" * 70)
    y = np.load(ART / "y.npy")
    av_w = np.load(ART / "av_w.npy")
    oof_stack = np.load(ART / "oof_stack.npy")
    tst_stack = np.load(ART / "tst_stack.npy")
    oof_final = np.load(ART / "oof_final.npy")
    tst_final = np.load(ART / "tst_final.npy")

    # Test IDs from v12_main.csv to write aligned outputs
    base = pd.read_csv(SUB / "v12_main.csv")
    ids = base[ID].values
    assert len(ids) == len(tst_stack), f"mismatch: ids={len(ids)} stack={len(tst_stack)}"

    print(f"\nBaselines (synth-only y, n={len(y)}):")
    report("v12 raw (NNLS)", y, oof_stack, av_w)
    report("v12 post-iso", y, oof_final, av_w)

    # --- #2: Quantile mapping ---
    print("\n[#2 quantile mapping over pre-iso NNLS stack]")
    oof_q, tst_q = quantile_map(oof_stack, tst_stack, y)
    report("qmap(pre-iso)", y, oof_q, av_w)

    print("[#2 quantile mapping over post-iso stack]")
    oof_qi, tst_qi = quantile_map(oof_final, tst_final, y)
    report("qmap(post-iso)", y, oof_qi, av_w)

    # --- #6: 2-param calibration on post-iso ---
    print("\n[#6 2-param calibration on post-iso stack]")
    oof_2p, tst_2p = two_param_cal(oof_final, tst_final, y, av_w)
    report("2-param(post-iso)", y, oof_2p, av_w)

    # --- Diagnostics: what does v12_main predict ---
    print(f"\nv12_main test mean={base[TARGET].mean():.4f}  std={base[TARGET].std():.4f}")
    print(f"Target train      mean={y.mean():.4f}  std={y.std():.4f}")

    # --- Write submissions ---
    for name, arr in (("v14_qmap.csv", tst_q),
                      ("v14_qmap_iso.csv", tst_qi),
                      ("v14_2param.csv", tst_2p)):
        out = SUB / name
        pd.DataFrame({ID: ids, TARGET: np.clip(arr, 0, 1)}).to_csv(out, index=False)
        print(f"  wrote {name}  mean={arr.mean():.4f}  std={arr.std():.4f}  "
              f"range=[{arr.min():.4f}, {arr.max():.4f}]")


if __name__ == "__main__":
    main()
