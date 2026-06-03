"""Produce the cross-version comparison report: v6/v7/v9/v10 vs v11 vs v11-stack.

Run after v11 + v11_stack have completed. Loads OOF arrays from every
artifacts_v* directory, slices to synth-only for the LB-honest metric, prints
a sorted table by cm_w_synth, and writes a markdown report.
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "data" / "processed" / "artifacts"
SUBS = ROOT / "submissions"
OUT = ROOT / "data" / "processed" / "score_reports"


def cm(y, p):
    mae = mean_absolute_error(y, p)
    rmse = mean_squared_error(y, p) ** 0.5
    r2 = r2_score(y, p)
    return float((mae + rmse) / 2 * (1 + max(0, 1 - r2)))


def cm_weighted(y, p, w):
    w = np.asarray(w, float); w = w / w.mean()
    res = np.asarray(p) - np.asarray(y)
    mae = np.average(np.abs(res), weights=w)
    rmse = np.sqrt(np.average(res ** 2, weights=w))
    y_mean = np.average(y, weights=w)
    ss_res = np.average(res ** 2, weights=w)
    ss_tot = np.average((np.asarray(y) - y_mean) ** 2, weights=w)
    r2 = 1 - ss_res / ss_tot
    return float((mae + rmse) / 2 * (1 + max(0, 1 - r2)))


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
    synth_mask = (train["is_synthetic"] == True).to_numpy()
    y_full = train["flood_risk_score"].astype(float).to_numpy()
    y_synth = y_full[synth_mask]

    likeness = np.load(ART / "artifacts_v7_1" / "train_test_likeness.npy")
    av_w_full = np.clip(likeness / likeness.mean(), 0.3, 3.0)
    av_w_synth_raw = av_w_full[synth_mask]

    rows = []
    for art_dir in sorted(ART.glob("artifacts_*")):
        version = art_dir.name.replace("artifacts_", "")
        for oof_path in sorted(art_dir.glob("oof_*.npy")):
            name = oof_path.stem.replace("oof_", "")
            oof = np.load(oof_path)
            if len(oof) == len(y_full):
                # Full-length; slice to synth.
                oof_synth = oof[synth_mask]
                full_cm = cm(y_full, oof)
                full_cm_w = cm_weighted(y_full, oof, av_w_full)
            elif len(oof) == len(y_synth):
                oof_synth = oof
                full_cm = float("nan")
                full_cm_w = float("nan")
            else:
                continue
            synth_cm = cm(y_synth, oof_synth)
            synth_cm_w = cm_weighted(y_synth, oof_synth, av_w_synth_raw)
            r2_full = (
                r2_score(y_full, oof) if len(oof) == len(y_full) else float("nan")
            )
            r2_synth = r2_score(y_synth, oof_synth)
            rows.append({
                "version": version,
                "name": f"{version}/{name}",
                "cm_full": full_cm,
                "cm_synth": synth_cm,
                "cm_w_full": full_cm_w,
                "cm_w_synth": synth_cm_w,
                "r2_full": r2_full,
                "r2_synth": r2_synth,
                "pred_std": float(oof_synth.std()),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        print("No OOF artifacts found.")
        return
    df = df.sort_values("cm_w_synth").reset_index(drop=True)
    print("Per-model OOF (sorted by cm_w_synth, lower better):")
    show_cols = ["name", "cm_synth", "cm_w_synth", "cm_w_full", "r2_synth", "pred_std"]
    print(df[show_cols].to_string(index=False))

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "v11_oof_compare.csv", index=False)

    # Submission distribution comparison.
    sub_rows = []
    for sub_path in sorted(SUBS.glob("*.csv")):
        try:
            sub = pd.read_csv(sub_path)
            if "flood_risk_score" not in sub.columns:
                continue
            p = sub["flood_risk_score"].astype(float)
            sub_rows.append({
                "name": sub_path.name,
                "pred_mean": float(p.mean()),
                "pred_std": float(p.std()),
                "pred_min": float(p.min()),
                "pred_max": float(p.max()),
                "n": len(p),
            })
        except Exception:
            continue
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(OUT / "v11_submission_stats.csv", index=False)

    # Correlation matrix between key submissions.
    anchors = [
        "v6_v7_2_safe_blend.csv",
        "improved_ensemble_v6_isotonic.csv",
        "v7_2_safe.csv",
        "v7_2_aggressive.csv",
        "v10_stack.csv",
        "v10_strict_stack.csv",
        "v11_main.csv",
        "v11_stack.csv",
        "v11_strict_stack.csv",
    ]
    available = [a for a in anchors if (SUBS / a).exists()]
    if len(available) >= 2:
        m = {}
        for a in available:
            s = pd.read_csv(SUBS / a).sort_values("record_id").set_index("record_id")
            m[a] = s["flood_risk_score"]
        mat = pd.concat(m, axis=1)
        corr = mat.corr()
        corr.to_csv(OUT / "v11_corr.csv")
        print("\nPearson correlation matrix:")
        print(corr.round(4).to_string())

        if "v6_v7_2_safe_blend.csv" in available:
            anchor = mat["v6_v7_2_safe_blend.csv"]
            print("\nL1 distance vs v6_v7_2_safe_blend (current best LB 0.38299):")
            for col in available:
                if col == "v6_v7_2_safe_blend.csv":
                    continue
                l1 = (mat[col] - anchor).abs().mean()
                c = anchor.corr(mat[col])
                print(f"  {col:<35s}  corr={c:.4f}  L1={l1:.5f}")

    print(f"\nWrote {OUT / 'v11_oof_compare.csv'}, {OUT / 'v11_submission_stats.csv'}, {OUT / 'v11_corr.csv'}")


if __name__ == "__main__":
    main()
