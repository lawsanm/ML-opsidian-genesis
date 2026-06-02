"""Adversarial validation: train vs test distribution check.

If AUC > 0.55, distribution shift is meaningful → use test-likeness as sample weight
in retraining. If <= 0.55, distributions are similar enough that uniform weighting is fine.
"""
from pathlib import Path
import warnings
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
ART.mkdir(exist_ok=True)

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
for df in (train, test):
    df["nearest_evac_km"] = pd.to_numeric(df["nearest_evac_km"], errors="coerce")

DROP = ["record_id", "flood_risk_score", "generation_date", "place_name",
        "reason_not_good_to_live", "is_good_to_live", "is_synthetic",
        "flood_occurrence_current_event", "inundation_area_sqm"]
features = [c for c in train.columns if c not in DROP and c in test.columns]

X = pd.concat([train[features], test[features]], ignore_index=True).copy()
y = np.concatenate([np.zeros(len(train)), np.ones(len(test))])
cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(X[c])]
for c in cat_cols:
    X[c] = X[c].astype(str).fillna("__M__")
    X[c] = LabelEncoder().fit_transform(X[c])
cat_idx = [X.columns.tolist().index(c) for c in cat_cols]

oof_prob = np.zeros(len(X))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_aucs = []
imp = np.zeros(len(features))
for fold, (tr, va) in enumerate(skf.split(X, y), 1):
    m = cb.CatBoostClassifier(
        iterations=1500, learning_rate=0.05, depth=6,
        l2_leaf_reg=3.0, random_seed=42, task_type="CPU",
        verbose=0, early_stopping_rounds=80, eval_metric="AUC",
    )
    m.fit(X.iloc[tr], y[tr], eval_set=(X.iloc[va], y[va]),
          cat_features=cat_idx, use_best_model=True)
    oof_prob[va] = m.predict_proba(X.iloc[va])[:, 1]
    imp += m.get_feature_importance() / 5
    auc = roc_auc_score(y[va], oof_prob[va])
    fold_aucs.append(auc)
    print(f"  fold {fold}  AUC={auc:.4f}")

overall_auc = roc_auc_score(y, oof_prob)
print(f"\nOverall train-vs-test AUC: {overall_auc:.4f}")
print(f"Fold AUCs: {[f'{a:.4f}' for a in fold_aucs]}")

# Top-shifting features
order = np.argsort(imp)[::-1][:15]
print("\nTop 15 distribution-shifting features:")
for i in order:
    print(f"  {features[i]:40s}  imp={imp[i]:.2f}")

# Save train-row test-likeness for sample-weighting downstream
train_likeness = oof_prob[:len(train)]
np.save(ART / "train_test_likeness.npy", train_likeness)
print(f"\nSaved train test-likeness (mean={train_likeness.mean():.3f}, "
      f"std={train_likeness.std():.3f}) to artifacts_v7_1/train_test_likeness.npy")

verdict = "MEANINGFUL SHIFT - use sample weights" if overall_auc > 0.55 else "NO MEANINGFUL SHIFT - uniform weights fine"
print(f"\nVerdict: AUC={overall_auc:.4f}  {verdict}")
