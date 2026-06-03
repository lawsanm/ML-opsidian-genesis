"""v12 final blends.

Writes:
  - submissions/v12_safe.csv      = 0.70 v6_isotonic + 0.20 v12_main + 0.10 v11_strict_stack
  - submissions/v12_dl_only.csv   = equal blend of best-transform MLP + best-transform TabNet,
                                    isotonic-calibrated. Diagnostic only.
  - submissions/v12_aggressive.csv = pure v12_main (already produced by v12_stack.py, copied/renamed here)

Prints a comparison table vs option_f (0.38259 best LB) and v6_anchor (0.38332).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.isotonic import IsotonicRegression

from improved_model_v11 import (
    build_features, cm as cm_fn, cm_components, cm_weighted, ID, TARGET,
)
from v12_common import ART_V11, ART_V12, ART_V71, SUB


def load_v6_iso_aligned(test_ids):
    """Read submissions/improved_ensemble_v6_isotonic.csv and align to current test order."""
    v6 = pd.read_csv(SUB / "improved_ensemble_v6_isotonic.csv")
    v6 = v6.set_index(ID).reindex(test_ids).reset_index()
    if v6[TARGET].isna().any():
        raise SystemExit("v6 csv missing some test IDs after alignment.")
    return v6[TARGET].values


def load_v11_strict_aligned(test_ids):
    v11s = pd.read_csv(SUB / "v11_strict_stack.csv")
    v11s = v11s.set_index(ID).reindex(test_ids).reset_index()
    if v11s[TARGET].isna().any():
        raise SystemExit("v11_strict_stack csv missing some test IDs.")
    return v11s[TARGET].values


def main():
    print("=" * 70)
    print("v12 FINAL BLENDS")
    print("=" * 70)

    _, _, _, test_ids, _, _, district_groups_full, synth_mask = build_features(
        include_occurrence_inundation=True,
    )
    y = np.load(ART_V12 / "y.npy")
    av_w = np.load(ART_V12 / "av_w.npy")
    oof_final_v12 = np.load(ART_V12 / "oof_final.npy")
    tst_final_v12 = np.load(ART_V12 / "tst_final.npy")

    # v12_aggressive = v12_main (already written)
    v12_main_path = SUB / "v12_main.csv"
    if not v12_main_path.exists():
        raise SystemExit("v12_main.csv missing — run v12_stack.py first.")

    v6 = load_v6_iso_aligned(test_ids)
    v11s = load_v11_strict_aligned(test_ids)
    v12 = pd.read_csv(v12_main_path).set_index(ID).reindex(test_ids)[TARGET].values

    safe = np.clip(0.70 * v6 + 0.20 * v12 + 0.10 * v11s, 0.0, 1.0)
    sub_safe = pd.DataFrame({ID: test_ids, TARGET: safe})
    sub_safe.to_csv(SUB / "v12_safe.csv", index=False)
    print(f"  wrote v12_safe.csv  mean={safe.mean():.4f}  std={safe.std():.4f}")

    # v12_dl_only — pick best (mlp, transform) and (tabnet, transform) from manifest
    manifest_p = ART_V12 / "best_transform_per_model.json"
    if manifest_p.exists():
        manifest = json.loads(manifest_p.read_text())
        mlp_info = manifest.get("mlp")
        tn_info = manifest.get("tabnet")
        if mlp_info and tn_info:
            mlp_oof = np.load(ART_V12 / f"oof_mlp__{mlp_info['transform']}.npy")
            mlp_tst = np.load(ART_V12 / f"tst_mlp__{mlp_info['transform']}.npy")
            tn_oof = np.load(ART_V12 / f"oof_tabnet__{tn_info['transform']}.npy")
            tn_tst = np.load(ART_V12 / f"tst_tabnet__{tn_info['transform']}.npy")
            dl_oof = 0.5 * mlp_oof + 0.5 * tn_oof
            dl_tst = 0.5 * mlp_tst + 0.5 * tn_tst
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(dl_oof, y)
            dl_oof_iso = iso.predict(dl_oof)
            dl_tst_iso = iso.predict(np.clip(dl_tst, 0, 1))
            sub_dl = pd.DataFrame({ID: test_ids, TARGET: np.clip(dl_tst_iso, 0, 1)})
            sub_dl.to_csv(SUB / "v12_dl_only.csv", index=False)
            comp_dl = cm_components(y, dl_oof_iso)
            print(f"  wrote v12_dl_only.csv  OOF cm={comp_dl['cm']:.5f}  R²={comp_dl['r2']:.4f}")
        else:
            print("  skipped v12_dl_only (mlp or tabnet missing from manifest)")
    else:
        print("  skipped v12_dl_only (manifest missing)")

    # Comparison table on OOF (v6 isotonic and option_f have no v12-aligned OOF, so we just
    # report v12 OOFs and refer to LB scores from prior submissions).
    print("\n  Comparison (OOF on v12 synth y; LB ref from kaggle):")
    rows = []
    comp_v12 = cm_components(y, oof_final_v12)
    cmw_v12 = cm_weighted(y, oof_final_v12, av_w)
    rows.append(("v12_main (OOF)", comp_v12["cm"], cmw_v12, comp_v12["r2"], "?"))
    rows.append(("v6_isotonic (LB)", "—", "—", "—", "0.38332"))
    rows.append(("option_f (LB)", "—", "—", "—", "0.38259"))
    rows.append(("v11_stack (LB)", "—", "—", "—", "0.38598"))
    print(f"  {'submission':<25s}  {'cm':>9s}  {'cm_w':>9s}  {'R²':>7s}  {'LB':>8s}")
    for r in rows:
        name, cm, cmw, r2, lb = r
        cm_s = f"{cm:.5f}" if isinstance(cm, float) else f"{cm:>9s}"
        cmw_s = f"{cmw:.5f}" if isinstance(cmw, float) else f"{cmw:>9s}"
        r2_s = f"{r2:.4f}" if isinstance(r2, float) else f"{r2:>7s}"
        print(f"  {name:<25s}  {cm_s:>9s}  {cmw_s:>9s}  {r2_s:>7s}  {lb:>8s}")

    print(f"\nDone. Submissions ready under {SUB}/")
    print("  - v12_main.csv      (stacker output, pure v12)")
    print("  - v12_safe.csv      (70/20/10 v6+v12+v11_strict hedge — LB-shape match)")
    print("  - v12_dl_only.csv   (diagnostic: MLP+TabNet only)")


if __name__ == "__main__":
    main()
