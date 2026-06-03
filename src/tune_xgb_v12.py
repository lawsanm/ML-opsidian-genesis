"""v12 step 2: Optuna tuning for XGBoost on the pruned feature set.

60 trials, GroupKFold(3) by district, objective = competition `cm` measured on
raw-scale predictions after inverting the target transform. The training
transform is the one that wins a quick CAT-MAE pre-pass on a single fold:
sweep {logit, sqrt, rank}, pick the lowest cm. This means Optuna tunes XGB on
whichever transform XGB is most likely to want.

Writes data/processed/artifacts/artifacts_v12/best_xgb_params_v12.json with the
tuned hyperparameters plus the selected transform name.

AV sample weights from artifacts_v7_1/train_test_likeness.npy are applied to
training only (not to eval_set, per plan-agent gotcha).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
import catboost as cb

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import GroupKFold

from improved_model_v11 import (
    build_features, fold_prepare, cm as cm_fn, cm_weighted, SEED,
)
from v12_common import (
    ART_V11, ART_V12, ART_V71, TRANSFORMS, transform_y, inverse_transform,
)


N_TRIALS = 60
TUNE_FOLDS = 3
PRE_PASS_ITERS = 500


def load_pruned_features(features_all):
    p = ART_V12 / "noise_floor_features.json"
    if not p.exists():
        print(f"  WARN: {p} missing — using all {len(features_all)} features.")
        return features_all
    d = json.loads(p.read_text())
    keep = d["kept_features"]
    print(f"  pruned features: keeping {len(keep)} of {len(features_all)} (dropped {len(features_all) - len(keep)})")
    return [f for f in features_all if f in set(keep)]


def quick_transform_pick(X, y, X_test, splits, cat_cols, av_w):
    """One-fold CAT-MAE on each transform, pick the lowest cm winner."""
    print("\n  Pre-pass: pick best transform with quick CAT-MAE (1 fold)...")
    tr, va = splits[0]
    Xtr, Xva, _ = fold_prepare(X, y, X_test, tr, va, cat_cols)
    cat_idx = [Xtr.columns.tolist().index(c) for c in cat_cols if c in Xtr.columns]
    y_tr = y.iloc[tr].values
    y_va = y.iloc[va].values

    best_name, best_cm = None, np.inf
    for name in ("logit", "sqrt", "rank"):
        state, y_tr_t = transform_y(name, y_tr)
        params = dict(
            learning_rate=0.05, depth=5, l2_leaf_reg=3.0, iterations=PRE_PASS_ITERS,
            early_stopping_rounds=60, loss_function="MAE", task_type="GPU",
            verbose=0, random_seed=SEED,
        )
        m = cb.CatBoostRegressor(**params, cat_features=cat_idx)
        # Eval set uses transformed y too so early stopping is consistent with training.
        _, y_va_t = transform_y(name, y_va)  # only for ES; but state is val's own — that's a small contamination
        # Cleaner: ES on the train-state-transformed val (since the model output is in train-transformed space).
        if name == "rank":
            # apply train state to val for ES space alignment
            from v12_common import rank_fwd
            y_va_t = rank_fwd(y_va, state)
        m.fit(Xtr, y_tr_t, eval_set=(Xva, y_va_t), use_best_model=True)
        z_va = m.predict(Xva)
        p_va = inverse_transform(name, z_va, state)
        score = cm_fn(y_va, p_va)
        print(f"    transform={name:>5s}  cm={score:.5f}")
        if score < best_cm:
            best_cm, best_name = score, name
    print(f"  picked transform: {best_name}  (cm={best_cm:.5f})")
    return best_name


def objective_factory(X, y, X_test, splits, cat_cols, av_w, transform_name):
    def objective(trial):
        params = dict(
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            device="cuda",
            verbosity=0,
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            max_depth=trial.suggest_int("max_depth", 4, 9),
            min_child_weight=trial.suggest_float("min_child_weight", 1.0, 15.0, log=True),
            gamma=trial.suggest_float("gamma", 0.0, 2.0),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            colsample_bylevel=trial.suggest_float("colsample_bylevel", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 0.0, 2.0),
            reg_lambda=trial.suggest_float("reg_lambda", 0.0, 5.0),
            n_estimators=trial.suggest_int("n_estimators", 800, 3000, step=200),
            early_stopping_rounds=100,
            random_state=SEED,
        )

        fold_cms = []
        for fold, (tr, va) in enumerate(splits):
            Xtr, Xva, _ = fold_prepare(X, y, X_test, tr, va, cat_cols)
            y_tr = y.iloc[tr].values
            y_va = y.iloc[va].values
            state, y_tr_t = transform_y(transform_name, y_tr)
            if transform_name == "rank":
                from v12_common import rank_fwd
                y_va_t = rank_fwd(y_va, state)
            else:
                _, y_va_t = transform_y(transform_name, y_va)
            w_tr = av_w[tr]
            m = xgb.XGBRegressor(**params)
            m.fit(
                Xtr, y_tr_t,
                eval_set=[(Xva, y_va_t)],
                sample_weight=w_tr,
                verbose=False,
            )
            z_va = m.predict(Xva)
            p_va = inverse_transform(transform_name, z_va, state)
            fold_cms.append(cm_fn(y_va, p_va))

            trial.report(np.mean(fold_cms), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_cms))

    return objective


def main():
    print("=" * 70)
    print("v12 STEP 2 — Optuna XGB tuning on pruned features")
    print("=" * 70)

    X_full, y_full, X_test, _, features_all, cat_cols_all, district_groups_full, synth_mask = build_features(
        include_occurrence_inundation=True,
    )
    features = load_pruned_features(features_all)
    cat_cols = [c for c in cat_cols_all if c in features]
    X_full = X_full[features]
    X_test = X_test[features]

    X = X_full.loc[synth_mask].reset_index(drop=True)
    y = y_full.loc[synth_mask].reset_index(drop=True)
    district_groups = district_groups_full[synth_mask]
    likeness = np.load(ART_V71 / "train_test_likeness.npy")[synth_mask]
    av_w = np.clip(likeness / likeness.mean(), 0.3, 3.0)
    print(f"  synth X={X.shape}  cats={len(cat_cols)}  av_w mean={av_w.mean():.3f}")

    gkf = GroupKFold(n_splits=TUNE_FOLDS)
    splits = list(gkf.split(np.zeros(len(y)), y, groups=district_groups))

    transform_name = quick_transform_pick(X, y, X_test, splits, cat_cols, av_w)

    print(f"\n  Optuna with transform={transform_name}, {N_TRIALS} trials, {TUNE_FOLDS}-fold...")
    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    obj = objective_factory(X, y, X_test, splits, cat_cols, av_w, transform_name)
    study.optimize(obj, n_trials=N_TRIALS, show_progress_bar=False)

    print(f"\n  Best trial: cm={study.best_value:.5f}")
    print(f"  Best params:")
    for k, v in study.best_params.items():
        if isinstance(v, float):
            print(f"    {k}={v:.5f}")
        else:
            print(f"    {k}={v}")

    out = {
        "transform": transform_name,
        "best_cm": float(study.best_value),
        "best_params": study.best_params,
        "n_trials": N_TRIALS,
        "n_tune_folds": TUNE_FOLDS,
        "n_features": len(features),
    }
    out_path = ART_V12 / "best_xgb_params_v12.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
