"""v13c: equal-weight 3-way lineage average.

  v13c_3way_lineage.csv = (v12_main + v7_2_safe + v6_isotonic) / 3

Each component is the best-of-class from a different generation lineage:
  - v12_main         : NNLS-stacked over v7.2+v12 base OOFs (LB 0.38209)
  - v7_2_safe        : 90/10 pseudo-label CAT-MAE blend       (LB 0.38333)
  - v6_isotonic      : Optuna CatBoost + isotonic calibration (LB 0.38332)

Equal weights avoid biasing toward any single lineage. The point is maximum
lineage diversification, not best public LB. Prints diagnostics so we can
decide whether to swap in as Pick B.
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
    v72 = load_aligned("v7_2_safe.csv", ids)
    v6 = load_aligned("improved_ensemble_v6_isotonic.csv", ids)

    print("Source diagnostics:")
    for name, arr in (("v12_main", v12), ("v7_2_safe", v72), ("v6_iso", v6)):
        print(f"  {name:>10s}  mean={arr.mean():.4f}  std={arr.std():.4f}  min={arr.min():.4f}  max={arr.max():.4f}")
    print(f"\nPairwise correlations:")
    print(f"  v12 vs v72 : {np.corrcoef(v12, v72)[0, 1]:.4f}")
    print(f"  v12 vs v6  : {np.corrcoef(v12, v6)[0, 1]:.4f}")
    print(f"  v72 vs v6  : {np.corrcoef(v72, v6)[0, 1]:.4f}")

    v13c = np.clip((v12 + v72 + v6) / 3.0, 0.0, 1.0)

    out = SUB / "v13c_3way_lineage.csv"
    pd.DataFrame({ID: ids, TARGET: v13c}).to_csv(out, index=False)

    print(f"\nWrote {out.name}:")
    print(f"  mean={v13c.mean():.4f}  std={v13c.std():.4f}  range=[{v13c.min():.4f}, {v13c.max():.4f}]")
    print(f"\nRMS distance from each source (smaller = closer):")
    print(f"  vs v12_main  : {np.sqrt(((v13c - v12)**2).mean()):.4f}")
    print(f"  vs v7_2_safe : {np.sqrt(((v13c - v72)**2).mean()):.4f}")
    print(f"  vs v6_iso    : {np.sqrt(((v13c - v6)**2).mean()):.4f}")


if __name__ == "__main__":
    main()
