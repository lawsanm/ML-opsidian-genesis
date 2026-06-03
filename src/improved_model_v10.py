"""v10 = regularized OOF stack over the strongest saved models.

This script does not retrain the expensive base learners. It uses the saved
OOF/test arrays from v7.1, v7.2, and v9, then fits a Ridge meta-model on those
OOF predictions. Two submissions are produced:

  submissions/v10_stack.csv
      Aggressive stack. Includes v9's full-OOF isotonic signal because that is
      the current deployed submission style in v9.

  submissions/v10_strict_stack.csv
      Lower-risk stack. Excludes full-fit calibrated candidates and uses raw
      base OOF arrays only.

Validation reports both KMeans spatial GroupKFold and district GroupKFold.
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
ART10 = ART / "artifacts_v10"
MODELS = ROOT / "models"

TARGET = "flood_risk_score"
ID = "record_id"
SEED = 42
N_FOLDS = 5

OUT.mkdir(exist_ok=True)
ART10.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(exist_ok=True)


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
]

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
]

STACK_CONFIGS = {
    "v10_stack": {
        "features": AGGRESSIVE_FEATURES,
        "alpha": 100.0,
        "sample_weight": True,
    },
    "v10_strict_stack": {
        "features": STRICT_FEATURES,
        "alpha": 100.0,
        "sample_weight": True,
    },
}


def cm(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    return float((mae + rmse) / 2 * (1 + max(0, 1 - r2)))


def cm_weighted(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    w = np.asarray(w, dtype=float)
    w = w / w.mean()
    res = np.asarray(y_pred) - np.asarray(y_true)
    mae = np.average(np.abs(res), weights=w)
    rmse = np.sqrt(np.average(res ** 2, weights=w))
    y_mean = np.average(y_true, weights=w)
    ss_res = np.average(res ** 2, weights=w)
    ss_tot = np.average((np.asarray(y_true) - y_mean) ** 2, weights=w)
    r2 = 1 - ss_res / ss_tot
    return float((mae + rmse) / 2 * (1 + max(0, 1 - r2)))


def score_dict(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
        "cm": cm(y_true, y_pred),
        "cm_w": cm_weighted(y_true, y_pred, w),
        "pred_mean": float(np.mean(y_pred)),
        "pred_std": float(np.std(y_pred)),
        "pred_min": float(np.min(y_pred)),
        "pred_max": float(np.max(y_pred)),
    }


def load_base_predictions(y: np.ndarray, test_len: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    roots = {
        "v71": ART / "artifacts_v7_1",
        "v72": ART / "artifacts_v7_2",
        "v9": ART / "artifacts_v9",
    }
    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for prefix, root in roots.items():
        if not root.exists():
            raise FileNotFoundError(f"Missing required artifact directory: {root}")
        for oof_path in root.glob("oof_*.npy"):
            name = oof_path.stem.replace("oof_", "")
            tst_path = root / f"tst_{name}.npy"
            if not tst_path.exists():
                continue
            oof = np.load(oof_path)
            tst = np.load(tst_path)
            if len(oof) == len(y) and len(tst) == test_len:
                preds[f"{prefix}_{name}"] = (oof, tst)
    return preds


def make_groups(train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    coords = train[["latitude", "longitude"]].fillna(
        train[["latitude", "longitude"]].median()
    )
    spatial_groups = KMeans(
        n_clusters=20,
        random_state=SEED,
        n_init=10,
    ).fit_predict(coords)
    district_groups = train["district"].fillna("__MISSING__").astype(str).values
    return spatial_groups, district_groups


def make_model(alpha: float) -> object:
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def fit_model(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    sample_weight: np.ndarray | None,
) -> object:
    model = make_model(alpha)
    if sample_weight is None:
        model.fit(X, y)
    else:
        model.fit(X, y, ridge__sample_weight=sample_weight)
    return model


def nested_stack_oof(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alpha: float,
    sample_weight: np.ndarray | None,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    oof = np.zeros(len(y), dtype=float)
    fold_rows: list[dict[str, object]] = []
    gkf = GroupKFold(n_splits=N_FOLDS)
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=groups), 1):
        weights = None if sample_weight is None else sample_weight[tr]
        model = fit_model(X[tr], y[tr], alpha, weights)
        pred = np.clip(model.predict(X[va]), 0, 1)
        oof[va] = pred
        ridge = model[-1]
        fold_rows.append(
            {
                "fold": fold,
                "n_train": int(len(tr)),
                "n_valid": int(len(va)),
                "intercept": float(ridge.intercept_),
                "coef": [float(x) for x in ridge.coef_],
            }
        )
    return oof, fold_rows


def build_matrix(
    preds: dict[str, tuple[np.ndarray, np.ndarray]],
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    missing = [name for name in feature_names if name not in preds]
    if missing:
        raise FileNotFoundError(f"Missing required prediction artifacts: {missing}")
    X_oof = np.column_stack([preds[name][0] for name in feature_names])
    X_test = np.column_stack([preds[name][1] for name in feature_names])
    return X_oof, X_test


def run_stack(
    name: str,
    feature_names: list[str],
    alpha: float,
    use_sample_weight: bool,
    preds: dict[str, tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
    test_ids: np.ndarray,
    av_weight: np.ndarray,
    spatial_groups: np.ndarray,
    district_groups: np.ndarray,
) -> dict[str, object]:
    X_oof, X_test = build_matrix(preds, feature_names)
    sample_weight = av_weight if use_sample_weight else None

    oof_spatial, spatial_folds = nested_stack_oof(
        X_oof, y, spatial_groups, alpha, sample_weight
    )
    oof_district, district_folds = nested_stack_oof(
        X_oof, y, district_groups, alpha, sample_weight
    )

    full_model = fit_model(X_oof, y, alpha, sample_weight)
    oof_full = np.clip(full_model.predict(X_oof), 0, 1)
    test_pred = np.clip(full_model.predict(X_test), 0, 1)

    np.save(ART10 / f"oof_{name}_spatial.npy", oof_spatial)
    np.save(ART10 / f"oof_{name}_district.npy", oof_district)
    np.save(ART10 / f"oof_{name}_fullfit_diag.npy", oof_full)
    np.save(ART10 / f"tst_{name}.npy", test_pred)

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
            "nested_spatial": score_dict(y, oof_spatial, av_weight),
            "nested_district": score_dict(y, oof_district, av_weight),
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
        "folds": {
            "spatial": spatial_folds,
            "district": district_folds,
        },
    }


def main() -> None:
    print("=" * 70)
    print("v10 STACK")
    print("=" * 70)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y = np.load(ART / "artifacts_v9" / "y.npy")

    av_raw = np.load(ART / "artifacts_v7_1" / "train_test_likeness.npy")
    av_weight = np.clip(av_raw / av_raw.mean(), 0.3, 3.0)

    preds = load_base_predictions(y, len(test))
    spatial_groups, district_groups = make_groups(train)

    base_scores = {}
    for key, (oof, _) in sorted(preds.items()):
        base_scores[key] = score_dict(y, oof, av_weight)

    metrics: dict[str, object] = {
        "base_scores": base_scores,
        "stacks": {},
    }

    for name, cfg in STACK_CONFIGS.items():
        print(f"\n--- {name} ---")
        result = run_stack(
            name=name,
            feature_names=cfg["features"],
            alpha=cfg["alpha"],
            use_sample_weight=cfg["sample_weight"],
            preds=preds,
            y=y,
            test_ids=test[ID].values,
            av_weight=av_weight,
            spatial_groups=spatial_groups,
            district_groups=district_groups,
        )
        metrics["stacks"][name] = result
        s = result["metrics"]["nested_spatial"]
        d = result["metrics"]["nested_district"]
        f = result["metrics"]["fullfit_diagnostic"]
        print(
            f"  nested spatial : cm={s['cm']:.5f} cm_w={s['cm_w']:.5f} "
            f"rmse={s['rmse']:.5f} r2={s['r2']:.5f}"
        )
        print(
            f"  nested district: cm={d['cm']:.5f} cm_w={d['cm_w']:.5f} "
            f"rmse={d['rmse']:.5f} r2={d['r2']:.5f}"
        )
        print(
            f"  fullfit diag   : cm={f['cm']:.5f} cm_w={f['cm_w']:.5f} "
            f"rmse={f['rmse']:.5f} r2={f['r2']:.5f}"
        )
        print(f"  wrote {result['submission']}")

    with open(ART10 / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    print("\n" + "=" * 70)
    print("v10 COMPLETE")
    print("=" * 70)
    print(f"Metrics written to {ART10 / 'metrics.json'}")


if __name__ == "__main__":
    main()
