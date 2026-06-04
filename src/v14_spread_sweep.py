"""v14b: Soft-quantile spread sweep on top of v12 post-iso stack.

Hypothesis: full quantile mapping destroys rank info (R²=-0.6), pure isotonic
preserves it but has low std (0.045 vs target 0.24). A blend of the two might
buy R² without trashing MAE/RMSE.

Calibrations tested:
  cal_α(p) = (1-α) * iso(p) + α * qmap(iso(p))     for α ∈ [0.00, 0.30]
  cal_β(p) = mean + β * (iso(p) - mean)            for β ∈ [1.0, 3.0]
  cal_γ(p) = mean + γ * (p - mean) where p = pre-iso
  cal_pow(p) = sign(p-mean) * |p-mean|^k * scale   for k ∈ [0.5, 2.0]
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "data" / "processed" / "artifacts" / "artifacts_v12"
SUB = ROOT / "submissions"

ID, TARGET = "record_id", "flood_risk_score"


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


def quantile_map(arr, ref, y_train):
    n_train = len(y_train)
    y_sorted = np.sort(y_train)
    ref_sorted = np.sort(ref)
    ranks = np.searchsorted(ref_sorted, arr, side="left")
    ranks = np.clip(ranks, 0, len(ref_sorted) - 1)
    pct = (ranks + 0.5) / len(ref_sorted)
    idx = np.clip((pct * n_train).astype(int), 0, n_train - 1)
    return y_sorted[idx]


def main():
    y = np.load(ART / "y.npy")
    av_w = np.load(ART / "av_w.npy")
    oof_stack = np.load(ART / "oof_stack.npy")
    tst_stack = np.load(ART / "tst_stack.npy")
    oof_final = np.load(ART / "oof_final.npy")
    tst_final = np.load(ART / "tst_final.npy")

    base = pd.read_csv(SUB / "v12_main.csv")
    ids = base[ID].values

    baseline = cm_w(y, oof_final, av_w)
    print(f"Baseline (v12 post-iso): cm_w={baseline:.5f}\n")

    print("Sweep alpha: (1-a)*iso + a*qmap(iso)")
    qm_iso = quantile_map(oof_final, oof_final, y)
    best = (None, baseline)
    rows = []
    for alpha in np.arange(0.00, 0.31, 0.02):
        blend = (1 - alpha) * oof_final + alpha * qm_iso
        c = cm_w(y, blend, av_w)
        rows.append((alpha, c))
        if c < best[1]:
            best = (alpha, c)
    for a, c in rows:
        mark = "  <-- best" if (a == best[0] and best[0] is not None) else ""
        print(f"  a={a:.2f}  cm_w={c:.5f}{mark}")

    print("\nSweep beta: spread on post-iso only")
    mean_p = oof_final.mean()
    best_b = (None, baseline)
    for beta in np.arange(1.0, 3.01, 0.1):
        cal = np.clip(mean_p + beta * (oof_final - mean_p), 0, 1)
        c = cm_w(y, cal, av_w)
        if c < best_b[1]:
            best_b = (beta, c)
    if best_b[0] is None:
        print(f"  no beta beat baseline ({baseline:.5f})")
    else:
        print(f"  best beta={best_b[0]:.2f}  cm_w={best_b[1]:.5f}")

    print("\nSweep gamma: spread on pre-iso (NNLS) stack")
    mean_pre = oof_stack.mean()
    best_g = (None, baseline)
    for gamma in np.arange(1.0, 5.01, 0.1):
        cal = np.clip(mean_pre + gamma * (oof_stack - mean_pre), 0, 1)
        c = cm_w(y, cal, av_w)
        if c < best_g[1]:
            best_g = (gamma, c)
    if best_g[0] is None:
        print(f"  no gamma beat baseline ({baseline:.5f})")
    else:
        print(f"  best gamma={best_g[0]:.2f}  cm_w={best_g[1]:.5f}")

    print("\nSweep k: power transform around mean on post-iso")
    best_k = (None, baseline)
    for k in np.arange(0.4, 2.01, 0.1):
        centered = oof_final - mean_p
        cal = np.clip(mean_p + np.sign(centered) * (np.abs(centered) ** k) * (oof_final.std() ** (1 - k)), 0, 1)
        c = cm_w(y, cal, av_w)
        if c < best_k[1]:
            best_k = (k, c)
    if best_k[0] is None:
        print(f"  no k beat baseline ({baseline:.5f})")
    else:
        print(f"  best k={best_k[0]:.2f}  cm_w={best_k[1]:.5f}")

    # Build the single best candidate submission
    print(f"\nOverall best: ", end="")
    cands = []
    if best[0] is not None: cands.append(("alpha", best[0], best[1]))
    if best_b[0] is not None: cands.append(("beta", best_b[0], best_b[1]))
    if best_g[0] is not None: cands.append(("gamma", best_g[0], best_g[1]))
    if best_k[0] is not None: cands.append(("k", best_k[0], best_k[1]))
    if not cands:
        print("no calibration beat baseline. Skipping submission.")
        return
    name, param, score = min(cands, key=lambda t: t[2])
    # Also write the best alpha sub if it's >baseline (for hedge purposes)
    if best[0] is not None and best[1] < cm_w(y, oof_final, av_w):
        qm_tst_h = quantile_map(tst_final, oof_final, y)
        tst_alpha = (1 - best[0]) * tst_final + best[0] * qm_tst_h
        hp = SUB / "v14_qmap_blend.csv"
        pd.DataFrame({ID: ids, TARGET: np.clip(tst_alpha, 0, 1)}).to_csv(hp, index=False)
        print(f"  (also wrote v14_qmap_blend.csv: alpha={best[0]:.2f})")
    print(f"{name}={param:.2f}  cm_w={score:.5f}  (delta vs baseline {score - baseline:+.5f})")

    if name == "alpha":
        qm_tst = quantile_map(tst_final, oof_final, y)
        tst_cal = (1 - param) * tst_final + param * qm_tst
    elif name == "beta":
        tst_cal = np.clip(mean_p + param * (tst_final - mean_p), 0, 1)
    elif name == "gamma":
        tst_cal = np.clip(mean_pre + param * (tst_stack - mean_pre), 0, 1)
    else:
        centered = tst_final - mean_p
        tst_cal = np.clip(mean_p + np.sign(centered) * (np.abs(centered) ** param) * (oof_final.std() ** (1 - param)), 0, 1)

    out = SUB / "v14_best_cal.csv"
    pd.DataFrame({ID: ids, TARGET: np.clip(tst_cal, 0, 1)}).to_csv(out, index=False)
    print(f"\nWrote {out.name}  mean={tst_cal.mean():.4f}  std={tst_cal.std():.4f}  "
          f"range=[{tst_cal.min():.4f}, {tst_cal.max():.4f}]")


if __name__ == "__main__":
    main()
