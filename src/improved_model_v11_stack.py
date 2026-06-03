"""v11 stack = Ridge meta-learner over synth-only OOF arrays, including v11.

Mirrors src/improved_model_v10.py but with two changes:
  - The OOF / target arrays are sliced to the 20,084 synth rows (consistent
    with how v11 was trained). v7.1, v7.2, v9 OOF arrays are sliced using the
    synth_mask saved by v11.
  - The candidate feature set includes the v11 base outputs.

Outputs:
  submissions/v11_stack.csv          -- aggressive variant
  submissions/v11_strict_stack.csv   -- strict variant (no v9/v11 full-fit
                                        calibrated meta-features)
  models/v11_stack_bundle.joblib
  models/v11_strict_stack_bundle.joblib
  data/processed/artifacts/artifacts_v11_stack/metrics.json
"""
from __future__ import annotations

from pathlib import Path
import json
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "submissions"
ART = ROOT / "data" / "processed" / "artifacts"
ART_OUT = ART / "artifacts_v11_stack"
MODELS = ROOT / "models"

TARGET = "flood_risk_score"
ID = "record_id"
SEED = 42
N_FOLDS = 5

OUT.mkdir(exist_ok=True)
ART_OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(exist_ok=True)


# Aggressive: every available OOF including v9's & v11's calibrated outputs.
AGGRESSIVE_FEATURES = [
    "v72_cat_mae_pl",
    "v72_cat_rmse_pl",
    "v71_cat_mae",
    "v71_cat_huber",
    "v71_cat_rmse",
    "v71_xgb",
    "v9_final",
    "v9_blend",
    "v9_cat_mae",
    "v9_xgb",
    "v9_ridge",
    "v11_final",
    "v11_blend",
    "v11_cat_mae",
    "v11_xgb",
]

# Strict: exclude full-fit calibrated meta-features from both v9 and v11.
STRICT_FEATURES = [
    "v72_cat_mae_pl",
    "v72_cat_rmse_pl",
    "v71_cat_mae",
    "v71_cat_huber",
    "v71_cat_rmse",
    "v71_xgb",
    "v9_blend",
    "v9_cat_mae",
    "v9_cat_rmse",
    "v9_cat_huber",
    "v9_xgb",
    "v9_lgb",
    "v9_ridge",
    "v11_cat_mae",
    "v11_cat_rmse",
    "v11_cat_huber",
    "v11_xgb",
    "v11_lgb",
]

STACK_CONFIGS = {
    "v11_stack": {
        "features": AGGRESSIVE_FEATURES,
        "alpha": 100.0,
        "sample_weight": True,
    },
    "v11_strict_stack": {
        "features": STRICT_FEATURES,
        "alpha": 100.0,
        "sample_weight": True,
    },
}


def cm(y, p):
    mae = mean_absolute_error(y, p)
    rmse = mean_squared_error(y, p) ** 0.5
    r2 = r2_score(y, p)
    return float((mae + rmse) / 2 * (1 + max(0, 1 - r2)))


def cm_weighted(y, p, w):
    w = np.asarray(w, dtype=float)
    w = w / w.mean()
    res = np.asarray(p) - np.asarray(y)
    mae = np.average(np.abs(res), weights=w)
    rmse = np.sqrt(np.average(res ** 2, weights=w))
    y_mean = np.average(y, weights=w)
    ss_res = np.average(res ** 2, weights=w)
    ss_tot = np.average((np.asarray(y) - y_mean) ** 2, weights=w)
    r2 = 1 - ss_res / ss_tot
    return float((mae + rmse) / 2 * (1 + max(0, 1 - r2)))


def score_dict(y, p, w):
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(mean_squared_error(y, p) ** 0.5),
        "r2": float(r2_score(y, p)),
        "cm": cm(y, p),
        "cm_w": cm_weighted(y, p, w),
        "pred_mean": float(np.mean(p)),
        "pred_std": float(np.std(p)),
        "pred_min": float(np.min(p)),
        "pred_max": float(np.max(p)),
    }


def load_synth_preds(synth_mask: np.ndarray, test_len: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load OOF + test arrays, slicing OOF to synth rows for v7.1/v7.2/v9.

    v11 artifacts are already synth-only (length 20084) so we use them as-is.
    """
    full_len = len(synth_mask)
    roots = {
        "v71": ART / "artifacts_v7_1",
        "v72": ART / "artifacts_v7_2",
        "v9":  ART / "artifacts_v9",
        "v11": ART / "artifacts_v11",
    }
    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for prefix, root in roots.items():
        if not root.exists():
            raise FileNotFoundError(f"Missing artifact directory: {root}")
        for oof_path in root.glob("oof_*.npy"):
            name = oof_path.stem.replace("oof_", "")
            # Skip diagnostic artifacts; we only want raw base/blend OOFs.
            if name.endswith("_district") or name.endswith("_spatial") or name.endswith("_fullfit_diag") or name.endswith("_nested_iso"):
                continue
            tst_path = root / f"tst_{name}.npy"
            if not tst_path.exists():
                continue
            oof = np.load(oof_path)
            tst = np.load(tst_path)
            if len(tst) != test_len:
                continue
            # Align OOF length to synth-only.
            if len(oof) == full_len:
                oof = oof[synth_mask]
            elif len(oof) == int(synth_mask.sum()):
                pass  # already synth-only (v11)
            else:
                continue
            preds[f"{prefix}_{name}"] = (oof, tst)
    return preds


def make_groups(district_groups_synth: np.ndarray) -> np.ndarray:
    """Synth-only district groups are loaded directly from v11's artifacts."""
    return district_groups_synth


def make_model(alpha: float):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def fit_model(X, y, alpha, sample_weight):
    model = make_model(alpha)
    if sample_weight is None:
        model.fit(X, y)
    else:
        model.fit(X, y, ridge__sample_weight=sample_weight)
    return model


def nested_stack_oof(X, y, groups, alpha, sample_weight):
    oof = np.zeros(len(y), dtype=float)
    fold_rows = []
    gkf = GroupKFold(n_splits=N_FOLDS)
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=groups), 1):
        weights = None if sample_weight is None else sample_weight[tr]
        model = fit_model(X[tr], y[tr], alpha, weights)
        pred = np.clip(model.predict(X[va]), 0, 1)
        oof[va] = pred
        ridge = model[-1]
        fold_rows.append({
            "fold": fold,
            "n_train": int(len(tr)),
            "n_valid": int(len(va)),
            "intercept": float(ridge.intercept_),
            "coef": [float(x) for x in ridge.coef_],
        })
    return oof, fold_rows


def build_matrix(preds, feature_names):
    missing = [n for n in feature_names if n not in preds]
    if missing:
        raise FileNotFoundError(f"Missing required artifacts: {missing}")
    X_oof = np.column_stack([preds[n][0] for n in feature_names])
    X_test = np.column_stack([preds[n][1] for n in feature_names])
    return X_oof, X_test


def run_stack(name, feature_names, alpha, use_sample_weight, preds, y, test_ids, av_weight, district_groups):
    X_oof, X_test = build_matrix(preds, feature_names)
    sample_weight = av_weight if use_sample_weight else None

    oof_district, fold_rows = nested_stack_oof(X_oof, y, district_groups, alpha, sample_weight)

    # Spatial groups using train-side coords on synth-only rows. v11 stores
    # district_groups but not spatial; we can recover them by re-running KMeans
    # on lat/lon. For consistency with v10, do KMeans-20 on synth rows.
    train = pd.read_csv(DATA / "train.csv")
    synth_mask = (train["is_synthetic"] == True).to_numpy()
    coords = train[["latitude", "longitude"]].fillna(train[["latitude", "longitude"]].median())
    spatial_all = KMeans(n_clusters=20, random_state=SEED, n_init=10).fit_predict(coords)
    spatial_groups = spatial_all[synth_mask]
    oof_spatial, _ = nested_stack_oof(X_oof, y, spatial_groups, alpha, sample_weight)

    full_model = fit_model(X_oof, y, alpha, sample_weight)
    oof_full = np.clip(full_model.predict(X_oof), 0, 1)
    test_pred = np.clip(full_model.predict(X_test), 0, 1)

    np.save(ART_OUT / f"oof_{name}_district.npy", oof_district)
    np.save(ART_OUT / f"oof_{name}_spatial.npy", oof_spatial)
    np.save(ART_OUT / f"oof_{name}_fullfit_diag.npy", oof_full)
    np.save(ART_OUT / f"tst_{name}.npy", test_pred)

    sub = pd.DataFrame({ID: test_ids, TARGET: test_pred})
    sub_path = OUT / f"{name}.csv"
    sub.to_csv(sub_path, index=False)

    bundle = {
        "name": name,
        "feature_names": feature_names,
        "alpha": alpha,
        "sample_weight": use_sample_weight,
        "model": full_model,
        "metrics": {
            "nested_district": score_dict(y, oof_district, av_weight),
            "nested_spatial": score_dict(y, oof_spatial, av_weight),
            "fullfit_diagnostic": score_dict(y, oof_full, av_weight),
            "test_prediction": {
                "mean": float(np.mean(test_pred)),
                "std": float(np.std(test_pred)),
                "min": float(np.min(test_pred)),
                "max": float(np.max(test_pred)),
            },
        },
    }
    joblib.dump(bundle, MODELS / f"{name}_bundle.joblib")

    return {
        "name": name,
        "submission": str(sub_path),
        "bundle": str(MODELS / f"{name}_bundle.joblib"),
        "feature_names": feature_names,
        "alpha": float(alpha),
        "sample_weight": bool(use_sample_weight),
        "metrics": bundle["metrics"],
        "fold_coefs": fold_rows,
    }


def main():
    print("=" * 70)
    print("v11 STACK")
    print("=" * 70)

    # v11 artifacts must exist (script will fail loudly otherwise).
    v11_root = ART / "artifacts_v11"
    if not (v11_root / "y.npy").exists():
        raise SystemExit(f"v11 artifacts not found at {v11_root}. Run improved_model_v11.py first.")

    synth_mask = np.load(v11_root / "synth_mask.npy")
    y = np.load(v11_root / "y.npy")
    district_groups = np.load(v11_root / "district_groups.npy", allow_pickle=True)
    assert len(y) == int(synth_mask.sum()), f"y/synth size mismatch: {len(y)} vs {synth_mask.sum()}"

    train_likeness = np.load(ART / "artifacts_v7_1" / "train_test_likeness.npy")
    av_weight = np.clip(train_likeness / train_likeness.mean(), 0.3, 3.0)
    av_weight_synth = av_weight[synth_mask]
    print(f"  synth rows: {len(y)}  av_w mean={av_weight_synth.mean():.3f}")

    test = pd.read_csv(DATA / "test.csv")
    test_ids = test[ID].values
    test_len = len(test)

    preds = load_synth_preds(synth_mask, test_len)
    print(f"  loaded {len(preds)} base OOF/test arrays:")
    for k in sorted(preds.keys()):
        oof, tst = preds[k]
        print(f"    {k:<25s}  oof shape={oof.shape}  tst shape={tst.shape}")

    base_scores = {}
    for k, (oof, _) in sorted(preds.items()):
        base_scores[k] = score_dict(y, oof, av_weight_synth)
    print("\n  Per-base OOF (synth-only, AV-weighted):")
    for k, s in sorted(base_scores.items(), key=lambda kv: kv[1]["cm_w"]):
        print(f"    {k:<25s}  cm_w={s['cm_w']:.5f}  cm={s['cm']:.5f}  r2={s['r2']:.4f}")

    metrics = {"base_scores": base_scores, "stacks": {}}

    for name, cfg in STACK_CONFIGS.items():
        print(f"\n--- {name} ---")
        result = run_stack(
            name=name,
            feature_names=cfg["features"],
            alpha=cfg["alpha"],
            use_sample_weight=cfg["sample_weight"],
            preds=preds,
            y=y,
            test_ids=test_ids,
            av_weight=av_weight_synth,
            district_groups=district_groups,
        )
        metrics["stacks"][name] = result
        m = result["metrics"]
        print(f"  nested district: cm={m['nested_district']['cm']:.5f}  cm_w={m['nested_district']['cm_w']:.5f}  r2={m['nested_district']['r2']:.5f}")
        print(f"  nested spatial : cm={m['nested_spatial']['cm']:.5f}  cm_w={m['nested_spatial']['cm_w']:.5f}  r2={m['nested_spatial']['r2']:.5f}")
        print(f"  fullfit diag   : cm={m['fullfit_diagnostic']['cm']:.5f}  cm_w={m['fullfit_diagnostic']['cm_w']:.5f}  r2={m['fullfit_diagnostic']['r2']:.5f}")
        print(f"  wrote {result['submission']}")

    with open(ART_OUT / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    print("\n" + "=" * 70)
    print("v11 STACK COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
