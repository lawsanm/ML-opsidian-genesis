"""Build three v11-inclusion blends on top of the current best (v6+v7.2_safe_blend).

Outputs in submissions/:
  option_d_90anchor_10v11stack.csv          (90% anchor + 10% v11_stack)
  option_e_90anchor_10v11strict.csv         (90% anchor + 10% v11_strict_stack)
  option_f_80anchor_10v11s_10v11strict.csv  (80% anchor + 10% v11_stack + 10% v11_strict_stack)

The anchor is v6_v7_2_safe_blend.csv (LB 0.38299), itself 0.5*v6_iso + 0.5*v7.2_safe.
v11_stack.csv has confirmed LB 0.38598. v11_strict_stack.csv LB is unknown.

Linear LB estimates (assume no anti-correlation cancellation):
  Option D: 0.9 * 0.38299 + 0.1 * 0.38598   = 0.38329  (worse than anchor)
  Option E: 0.9 * 0.38299 + 0.1 * <unknown>
  Option F: 0.8 * 0.38299 + 0.1 * 0.38598 + 0.1 * <unknown>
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
        "mean": float(p.mean()),
        "std": float(p.std()),
        "min": float(p.min()),
        "max": float(p.max()),
        "pct_gt_07": float((p > 0.7).mean() * 100),
        "pct_gt_065": float((p > 0.65).mean() * 100),
    }


def main() -> None:
    anchor = load("v6_v7_2_safe_blend.csv")
    v11s = load("v11_stack.csv")
    v11ss = load("v11_strict_stack.csv")
    v6 = load("improved_ensemble_v6_isotonic.csv")
    v72 = load("v7_2_safe.csv")

    assert anchor.index.equals(v11s.index)
    assert anchor.index.equals(v11ss.index)

    # Option D: 90% anchor + 10% v11_stack (light dose of LB-known-bad v11_stack)
    blend_d = 0.90 * anchor + 0.10 * v11s
    path_d = save_blend("option_d_90anchor_10v11stack.csv", blend_d)

    # Option E: 90% anchor + 10% v11_strict_stack (light dose of LB-unknown v11_strict)
    blend_e = 0.90 * anchor + 0.10 * v11ss
    path_e = save_blend("option_e_90anchor_10v11strict.csv", blend_e)

    # Option F: 80% anchor + 10% v11_stack + 10% v11_strict_stack
    blend_f = 0.80 * anchor + 0.10 * v11s + 0.10 * v11ss
    path_f = save_blend("option_f_80anchor_10v11s_10v11strict.csv", blend_f)

    print("=" * 78)
    print("V11-INCLUSION BLENDS BUILT")
    print("=" * 78)
    rows = [
        ("anchor: v6_v7_2_safe_blend.csv (LB 0.38299)", anchor, "verified"),
        ("v11_stack.csv (LB 0.38598)", v11s, "verified worse"),
        ("v11_strict_stack.csv (LB unknown)", v11ss, "unknown"),
        ("option_d_90anchor_10v11stack.csv", blend_d, "linear LB ~0.38329"),
        ("option_e_90anchor_10v11strict.csv", blend_e, "linear LB unknown"),
        ("option_f_80anchor_10v11s_10v11strict.csv", blend_f, "linear LB unknown"),
    ]
    print(f"\n{'name':<46s}  {'mean':>7s}  {'std':>7s}  {'min':>7s}  {'max':>7s}  {'%>.65':>6s}  {'%>.7':>6s}")
    for name, p, _ in rows:
        s = stats(p)
        print(f"  {name:<44s}  {s['mean']:>7.4f}  {s['std']:>7.4f}  {s['min']:>7.4f}  {s['max']:>7.4f}  {s['pct_gt_065']:>6.2f}  {s['pct_gt_07']:>6.2f}")

    print("\nCorrelation, L1 dist, max |diff| vs anchor (v6+v7.2_safe_blend, LB 0.38299):")
    for name, p, label in rows[1:]:
        corr = float(np.corrcoef(p.values, anchor.values)[0, 1])
        l1 = float(np.abs(p.values - anchor.values).mean())
        maxd = float(np.abs(p.values - anchor.values).max())
        print(f"  {name:<46s}  corr={corr:.5f}  L1={l1:.5f}  max|d|={maxd:.4f}  [{label}]")

    print("\nLinear LB arithmetic (assumes no anti-correlation cancellation):")
    print(f"  Option D (90% anchor + 10% v11_stack)             : 0.9 x 0.38299 + 0.1 x 0.38598 = {0.9*0.38299+0.1*0.38598:.5f}")
    print(f"  Option E (90% anchor + 10% v11_strict_stack)      : 0.9 x 0.38299 + 0.1 x ? = depends on v11_strict LB")
    print(f"  Option F (80% anchor + 10% each v11/v11_strict)   : 0.8 x 0.38299 + 0.1 x 0.38598 + 0.1 x ? = depends on v11_strict LB")
    print()
    print("Anti-correlation can drop LB ~0.0005-0.0010 below the linear estimate IF")
    print("v11's errors cancel anchor's errors. v11_stack at 0.38598 means most v11 errors")
    print("don't cancel - they ADD - so linear estimate is closer to a lower bound on LB.")

    print(f"\nWrote: {path_d.name}")
    print(f"Wrote: {path_e.name}")
    print(f"Wrote: {path_f.name}")


if __name__ == "__main__":
    main()
