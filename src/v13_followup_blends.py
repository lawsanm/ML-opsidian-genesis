"""v13: two follow-up hedges built on v12_main.

After v12_main hit LB 0.38209 (new best), two private-LB-robust candidates:

  v13a_v12_v6_90_10.csv  = 0.90 * v12_main + 0.10 * v6_isotonic_anchor
    - Light v6 stabilization. If v12_main overfits public, this hedges back
      toward the v6 distribution.

  v13b_v12_optf_50_50.csv = 0.50 * v12_main + 0.50 * option_f
    - Average of our two best submissions (LB 0.38209 and 0.38259). Different
      lineages: v12_main is NNLS-stacked over v7.2+v12 base OOFs;
      option_f is a manual 80/10/10 blend of v6 + v11_stack + v11_strict_stack.
      Fold-specific overfitting in one is unlikely to align with the other.

Prints predicted std/mean/correlation diagnostics. Submission is left to the user.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from improved_model_v11 import ID, TARGET
from v12_common import SUB


def load_aligned(name, ids):
    p = SUB / name
    df = pd.read_csv(p).set_index(ID).reindex(ids).reset_index()
    if df[TARGET].isna().any():
        raise SystemExit(f"{name}: missing {df[TARGET].isna().sum()} IDs after alignment.")
    return df[TARGET].values


def main():
    base = pd.read_csv(SUB / "v12_main.csv")
    ids = base[ID].values
    v12 = base[TARGET].values
    v6 = load_aligned("improved_ensemble_v6_isotonic.csv", ids)
    optf = load_aligned("option_f_80anchor_10v11s_10v11strict.csv", ids)

    print("Source diagnostics:")
    for name, arr in (("v12_main", v12), ("v6_iso", v6), ("option_f", optf)):
        print(f"  {name:>10s}  mean={arr.mean():.4f}  std={arr.std():.4f}  min={arr.min():.4f}  max={arr.max():.4f}")
    print(f"\nCorrelations:")
    print(f"  v12_main vs v6_iso   : {np.corrcoef(v12, v6)[0, 1]:.4f}")
    print(f"  v12_main vs option_f : {np.corrcoef(v12, optf)[0, 1]:.4f}")
    print(f"  v6_iso   vs option_f : {np.corrcoef(v6, optf)[0, 1]:.4f}")

    v13a = np.clip(0.90 * v12 + 0.10 * v6, 0.0, 1.0)
    v13b = np.clip(0.50 * v12 + 0.50 * optf, 0.0, 1.0)

    pd.DataFrame({ID: ids, TARGET: v13a}).to_csv(SUB / "v13a_v12_v6_90_10.csv", index=False)
    pd.DataFrame({ID: ids, TARGET: v13b}).to_csv(SUB / "v13b_v12_optf_50_50.csv", index=False)

    print(f"\nWrote:")
    for name, arr in (("v13a_v12_v6_90_10.csv", v13a), ("v13b_v12_optf_50_50.csv", v13b)):
        print(f"  {name}  mean={arr.mean():.4f}  std={arr.std():.4f}  range=[{arr.min():.4f}, {arr.max():.4f}]")

    # Distance from v12_main (smaller = more conservative hedge)
    print(f"\nRMS distance from v12_main (predictions only):")
    print(f"  v13a (90% v12 + 10% v6)  : {np.sqrt(((v13a - v12)**2).mean()):.4f}")
    print(f"  v13b (50% v12 + 50% opt_f): {np.sqrt(((v13b - v12)**2).mean()):.4f}")


if __name__ == "__main__":
    main()
