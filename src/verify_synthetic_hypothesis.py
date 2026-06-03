"""Verify the is_synthetic hypothesis.

Train two adversarial-validation classifiers:
  (a) test  vs  train rows where is_synthetic == True (synth-train)
  (b) test  vs  train rows where is_synthetic is null (null-train)

If the hypothesis is correct, (a) AUC should be near 0.5 (indistinguishable)
and (b) AUC should be high (cleanly separable). Feature importances are
reported for both.

Also recomputes the synth-vs-null split of the existing
train_test_likeness.npy as a sanity reference.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import catboost as cb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
ART = ROOT / "data" / "processed" / "artifacts" / "artifacts_v7_1"
OUT_DIR = ROOT / "data" / "processed" / "artifacts" / "artifacts_synth_hypothesis"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def prep(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = df[features].copy()
    for c in features:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(str).fillna("__M__")
    return X


def run_av(
    X_a: pd.DataFrame,
    X_b: pd.DataFrame,
    features: list[str],
    label: str,
    n_iter: int = 1500,
) -> dict:
    """Train AV: rows in X_a → 0, rows in X_b → 1."""
    X = pd.concat([X_a, X_b], ignore_index=True).copy()
    y = np.concatenate([np.zeros(len(X_a)), np.ones(len(X_b))])
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cat_cols:
        X[c] = LabelEncoder().fit_transform(X[c].astype(str))
    cat_idx = [features.index(c) for c in cat_cols]

    oof = np.zeros(len(X))
    fold_aucs: list[float] = []
    imp = np.zeros(len(features))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        m = cb.CatBoostClassifier(
            iterations=n_iter,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=3.0,
            random_seed=42,
            task_type="CPU",
            verbose=0,
            early_stopping_rounds=80,
            eval_metric="AUC",
        )
        m.fit(
            X.iloc[tr],
            y[tr],
            eval_set=(X.iloc[va], y[va]),
            cat_features=cat_idx,
            use_best_model=True,
        )
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        imp += m.get_feature_importance() / 5
        fold_aucs.append(roc_auc_score(y[va], oof[va]))

    overall_auc = roc_auc_score(y, oof)
    top_idx = np.argsort(imp)[::-1][:20]
    top = [
        {"feature": features[i], "importance": float(imp[i])} for i in top_idx
    ]
    print(f"\n[{label}]  overall AUC = {overall_auc:.4f}  "
          f"folds = {[f'{a:.4f}' for a in fold_aucs]}")
    print(f"[{label}]  n_class_0 = {int((y==0).sum())}, n_class_1 = {int((y==1).sum())}")
    print(f"[{label}]  top features:")
    for row in top[:10]:
        print(f"   {row['feature']:40s}  imp={row['importance']:.2f}")
    return {
        "label": label,
        "overall_auc": overall_auc,
        "fold_aucs": fold_aucs,
        "top_features": top,
    }


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    for df in (train, test):
        df["nearest_evac_km"] = pd.to_numeric(df["nearest_evac_km"], errors="coerce")

    DROP = {
        "record_id", "flood_risk_score", "generation_date", "place_name",
        "reason_not_good_to_live", "is_good_to_live", "is_synthetic",
        "flood_occurrence_current_event", "inundation_area_sqm",
    }
    features = [c for c in train.columns if c not in DROP and c in test.columns]

    synth_mask = (train["is_synthetic"] == True).values
    null_mask = train["is_synthetic"].isna().values
    print(f"train: synth={synth_mask.sum()}  null={null_mask.sum()}  test={len(test)}")

    X_test = prep(test, features)
    X_synth = prep(train.loc[synth_mask], features)
    X_null = prep(train.loc[null_mask], features)

    res_a = run_av(X_synth, X_test, features, label="A: test vs synth-train")
    res_b = run_av(X_null, X_test, features, label="B: test vs null-train")

    likeness_path = ART / "train_test_likeness.npy"
    likeness_summary: dict = {"present": False}
    if likeness_path.exists():
        l = np.load(likeness_path)
        likeness_summary = {
            "present": True,
            "synth_mean": float(l[synth_mask].mean()),
            "null_mean": float(l[null_mask].mean()),
            "synth_median": float(np.median(l[synth_mask])),
            "null_median": float(np.median(l[null_mask])),
            "gap": float(l[synth_mask].mean() - l[null_mask].mean()),
            "ratio": float(l[synth_mask].mean() / l[null_mask].mean()),
        }
        print("\nExisting train_test_likeness.npy split by is_synthetic:")
        for k, v in likeness_summary.items():
            print(f"  {k}: {v}")

    target_col = "flood_risk_score"
    target_summary = {
        "synth_mean": float(train.loc[synth_mask, target_col].mean()),
        "null_mean": float(train.loc[null_mask, target_col].mean()),
        "synth_std": float(train.loc[synth_mask, target_col].std()),
        "null_std": float(train.loc[null_mask, target_col].std()),
    }
    print("\nflood_risk_score by population:")
    for k, v in target_summary.items():
        print(f"  {k}: {v:.4f}")

    verdict_a = res_a["overall_auc"]
    verdict_b = res_b["overall_auc"]
    gap = verdict_b - verdict_a
    if verdict_b > 0.90 and gap > 0.25:
        verdict = (
            "STRONGLY CONFIRMED: null-train is near-perfectly separable from test "
            f"(AUC={verdict_b:.3f}) while synth-train is only modestly so "
            f"(AUC={verdict_a:.3f}); gap {gap:+.3f}. Test matches synth distribution."
        )
    elif verdict_b > verdict_a + 0.15:
        verdict = (
            f"CONFIRMED: synth-train (AUC={verdict_a:.3f}) is much closer to test "
            f"than null-train (AUC={verdict_b:.3f}); gap {gap:+.3f}."
        )
    elif verdict_b > verdict_a + 0.05:
        verdict = (
            f"WEAKLY CONFIRMED: directionally as predicted, gap {gap:+.3f}."
        )
    else:
        verdict = (
            f"NOT CONFIRMED: synth-train is no closer to test than null-train "
            f"(gap {gap:+.3f})."
        )
    print(f"\nVERDICT: {verdict}")

    summary = {
        "test_vs_synth_train": res_a,
        "test_vs_null_train": res_b,
        "existing_likeness_split": likeness_summary,
        "target_summary": target_summary,
        "verdict": verdict,
    }
    out_path = OUT_DIR / "verdict.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
