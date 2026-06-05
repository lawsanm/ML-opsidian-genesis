"""v14 final blend: sweep weights across all v14 + best legacy candidates.

Inputs (one row per test ID):
  v12_main.csv         (LB 0.38209)  — anchor of best public lineage
  v14_pl_main.csv      (TBD)         — refreshed PL solo
  v14_pl_stack.csv     (TBD)         — refreshed PL stack
  v14_stack_v9.csv     (LB pending)  — v9-augmented stack
  improved_ensemble_v6_isotonic.csv (LB 0.38332) — most orthogonal lineage anchor
  option_f_80anchor_10v11s_10v11strict.csv (LB 0.38259) — heavy v6 anchor

Method:
  1. Compute pairwise correlations
  2. Print sub means / stds
  3. Generate three candidate blends:
     - v14_blend_v12_pl90_10 : 0.90 * v12_main + 0.10 * v14_pl_main (light PL boost)
     - v14_blend_plstack_v6  : 0.90 * v14_pl_stack + 0.10 * v6_iso  (anchor hedge)
     - v14_blend_3way        : (v12_main + v14_pl_main + v6_iso) / 3

User submits the strongest candidates to LB.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
ID, TARGET = "record_id", "flood_risk_score"


def load_aligned(name, ids):
    p = SUB / name
    if not p.exists():
        return None
    df = pd.read_csv(p).set_index(ID).reindex(ids).reset_index()
    return df[TARGET].values


def diag(name, arr):
    if arr is None:
        print(f"  {name:>32s}  <missing>")
        return
    print(f"  {name:>32s}  mean={arr.mean():.4f}  std={arr.std():.4f}  "
          f"min={arr.min():.4f}  max={arr.max():.4f}")


def main():
    base = pd.read_csv(SUB / "v12_main.csv")
    ids = base[ID].values
    sources = {
        "v12_main":         load_aligned("v12_main.csv", ids),
        "v14_pl_main":      load_aligned("v14_pl_main.csv", ids),
        "v14_pl_stack":     load_aligned("v14_pl_stack.csv", ids),
        "v15_pl_main":      load_aligned("v15_pl_main.csv", ids),
        "v15_pl_stack":     load_aligned("v15_pl_stack.csv", ids),
        "v14_stack_v9":     load_aligned("v14_stack_v9.csv", ids),
        "v6_iso":           load_aligned("improved_ensemble_v6_isotonic.csv", ids),
        "option_f":         load_aligned("option_f_80anchor_10v11s_10v11strict.csv", ids),
        "v13a":             load_aligned("v13a_v12_v6_90_10.csv", ids),
    }
    print("Source diagnostics:")
    for n, a in sources.items():
        diag(n, a)

    print("\nPairwise correlations (only available subs):")
    avail = {k: v for k, v in sources.items() if v is not None}
    keys = list(avail.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = avail[keys[i]], avail[keys[j]]
            print(f"  {keys[i]:>16s} vs {keys[j]:<16s}  r={np.corrcoef(a, b)[0,1]:.4f}")

    out_list = []
    if avail.get("v14_pl_main") is not None and avail.get("v12_main") is not None:
        blend = np.clip(0.90 * avail["v12_main"] + 0.10 * avail["v14_pl_main"], 0, 1)
        out_list.append(("v14_blend_v12_pl90_10.csv", blend))
    if avail.get("v14_pl_stack") is not None and avail.get("v6_iso") is not None:
        blend = np.clip(0.90 * avail["v14_pl_stack"] + 0.10 * avail["v6_iso"], 0, 1)
        out_list.append(("v14_blend_plstack_v6.csv", blend))
    if all(avail.get(k) is not None for k in ("v12_main", "v14_pl_main", "v6_iso")):
        blend = np.clip((avail["v12_main"] + avail["v14_pl_main"] + avail["v6_iso"]) / 3.0, 0, 1)
        out_list.append(("v14_blend_3way.csv", blend))
    if avail.get("v14_pl_stack") is not None and avail.get("v12_main") is not None:
        blend = np.clip(0.50 * avail["v14_pl_stack"] + 0.50 * avail["v12_main"], 0, 1)
        out_list.append(("v14_blend_plstack_v12.csv", blend))

    # v15 blend candidates
    if avail.get("v15_pl_stack") is not None:
        if avail.get("v12_main") is not None:
            blend = np.clip(0.50 * avail["v15_pl_stack"] + 0.50 * avail["v12_main"], 0, 1)
            out_list.append(("v15_blend_plstack_v12.csv", blend))
        if avail.get("v6_iso") is not None:
            blend = np.clip(0.90 * avail["v15_pl_stack"] + 0.10 * avail["v6_iso"], 0, 1)
            out_list.append(("v15_blend_plstack_v6.csv", blend))
        if avail.get("v14_pl_stack") is not None:
            blend = np.clip(0.50 * avail["v15_pl_stack"] + 0.50 * avail["v14_pl_stack"], 0, 1)
            out_list.append(("v15_blend_v14stack_v15stack.csv", blend))
        # 3-way diversity: v15 stack + v6 + option_f
        if avail.get("v6_iso") is not None and avail.get("option_f") is not None:
            blend = np.clip(0.70 * avail["v15_pl_stack"] + 0.20 * avail["v6_iso"] + 0.10 * avail["option_f"], 0, 1)
            out_list.append(("v15_blend_70stack_20v6_10optf.csv", blend))

    if not out_list:
        print("\nNo blend candidates can be built — at least v14_pl_main or v14_pl_stack must exist.")
        return

    print("\nWrote blend candidates:")
    for name, arr in out_list:
        pd.DataFrame({ID: ids, TARGET: arr}).to_csv(SUB / name, index=False)
        print(f"  {name}  mean={arr.mean():.4f}  std={arr.std():.4f}  "
              f"range=[{arr.min():.4f}, {arr.max():.4f}]")


if __name__ == "__main__":
    main()
