"""Build three candidate blend submissions on top of v6_iso / v7.2_safe / v7.2_aggressive.

Outputs in submissions/:
  option_a_55v6_45v72safe.csv         (0.55 v6_iso + 0.45 v7.2_safe)
  option_b_45v6_55v72safe.csv         (0.45 v6_iso + 0.55 v7.2_safe)
  option_c_50v6_30safe_20agg.csv      (0.50 v6_iso + 0.30 v7.2_safe + 0.20 v7.2_aggressive)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUBS = ROOT / "submissions"

ID = "record_id"
TARGET = "flood_risk_score"


def load(name: str) -> pd.Series:
    df = pd.read_csv(SUBS / name).sort_values(ID).set_index(ID)
    return df[TARGET].astype(float)


def save_blend(out_name: str, series: pd.Series) -> Path:
    out = pd.DataFrame({TARGET: series.values}, index=series.index).reset_index()
    out = out[[ID, TARGET]]
    out[TARGET] = out[TARGET].clip(0.0, 1.0)
    path = SUBS / out_name
    out.to_csv(path, index=False)
    return path


def stats(p: pd.Series) -> dict:
    return {
        "n": len(p),
        "mean": float(p.mean()),
        "std": float(p.std()),
        "min": float(p.min()),
        "max": float(p.max()),
        "pct_gt_07": float((p > 0.7).mean() * 100),
    }


def main() -> None:
    v6 = load("improved_ensemble_v6_isotonic.csv")
    v72_safe = load("v7_2_safe.csv")
    v72_agg = load("v7_2_aggressive.csv")
    anchor = load("v6_v7_2_safe_blend.csv")  # current best LB 0.38299

    # Sanity check: identical index ordering and length
    assert v6.index.equals(v72_safe.index), "index mismatch v6 vs v7.2_safe"
    assert v6.index.equals(v72_agg.index), "index mismatch v6 vs v7.2_aggressive"
    assert v6.index.equals(anchor.index), "index mismatch v6 vs anchor"

    # Option A: 0.55 v6 + 0.45 v7.2_safe (slight tilt toward v6)
    blend_a = 0.55 * v6 + 0.45 * v72_safe
    path_a = save_blend("option_a_55v6_45v72safe.csv", blend_a)

    # Option B: 0.45 v6 + 0.55 v7.2_safe (slight tilt toward v7.2)
    blend_b = 0.45 * v6 + 0.55 * v72_safe
    path_b = save_blend("option_b_45v6_55v72safe.csv", blend_b)

    # Option C: 3-way with v7.2_aggressive
    blend_c = 0.50 * v6 + 0.30 * v72_safe + 0.20 * v72_agg
    path_c = save_blend("option_c_50v6_30safe_20agg.csv", blend_c)

    print("=" * 72)
    print("OPTION BLEND BUILD COMPLETE")
    print("=" * 72)
    rows = [
        ("v6_v7_2_safe_blend.csv (anchor LB 0.38299)", anchor),
        ("improved_ensemble_v6_isotonic.csv (LB 0.38332)", v6),
        ("v7_2_safe.csv (LB 0.38333)", v72_safe),
        ("v7_2_aggressive.csv (LB 0.38338)", v72_agg),
        ("option_a_55v6_45v72safe.csv (predicted ~0.38299)", blend_a),
        ("option_b_45v6_55v72safe.csv (predicted ~0.38299)", blend_b),
        ("option_c_50v6_30safe_20agg.csv (predicted ~0.38300)", blend_c),
    ]
    print(f"\n{'name':<55s}  {'mean':>7s}  {'std':>7s}  {'min':>7s}  {'max':>7s}  {'%>.7':>6s}")
    for name, p in rows:
        s = stats(p)
        print(f"  {name:<53s}  {s['mean']:>7.4f}  {s['std']:>7.4f}  {s['min']:>7.4f}  {s['max']:>7.4f}  {s['pct_gt_07']:>6.2f}")

    print("\nCorrelation and L1 vs current best (v6_v7_2_safe_blend, LB 0.38299):")
    for name, p in rows[1:]:  # skip anchor itself
        corr = float(np.corrcoef(p.values, anchor.values)[0, 1])
        l1 = float(np.abs(p.values - anchor.values).mean())
        print(f"  {name:<55s}  corr={corr:.5f}  L1={l1:.6f}")

    print(f"\nWrote {path_a.name}, {path_b.name}, {path_c.name}")


if __name__ == "__main__":
    main()
