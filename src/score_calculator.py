"""Score and rank local predictions for the flood-risk competition.

What this can score:
  1. OOF .npy artifacts, because their true train targets are saved locally.
  2. Submission CSVs if you provide a truth CSV with record_id + target.
  3. Submission CSVs with documented leaderboard scores in dir.md.

What this cannot score:
  Test submission CSVs without test labels. In that case the script reports
  prediction diagnostics only: mean/std/range and known leaderboard score if
  one is documented.

Examples:
  python src/score_calculator.py
  python src/score_calculator.py --truth path/to/private_labels.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
TARGET = "flood_risk_score"
ID = "record_id"


def competition_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    return float((mae + rmse) / 2 * (1 + max(0, 1 - r2)))


def competition_metric_weighted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: np.ndarray,
) -> float:
    w = np.asarray(sample_weight, dtype=float)
    w = w / w.mean()
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    res = y_pred - y_true
    mae = np.average(np.abs(res), weights=w)
    rmse = np.sqrt(np.average(res ** 2, weights=w))
    y_mean = np.average(y_true, weights=w)
    ss_res = np.average(res ** 2, weights=w)
    ss_tot = np.average((y_true - y_mean) ** 2, weights=w)
    r2 = 1 - ss_res / ss_tot
    return float((mae + rmse) / 2 * (1 + max(0, 1 - r2)))


def load_synth_mask(n_rows: int) -> np.ndarray | None:
    """Boolean mask: True for train rows with is_synthetic == True.

    Returned aligned with the original train.csv row order so that it lines up
    with the saved OOF arrays (which are written in train order). Returns None
    if the train file isn't reachable or the length doesn't match.
    """
    train_path = ROOT / "data" / "raw" / "train.csv"
    if not train_path.exists():
        return None
    train = pd.read_csv(train_path, usecols=["is_synthetic"])
    if len(train) != n_rows:
        return None
    return (train["is_synthetic"] == True).to_numpy()


def prediction_stats(pred: np.ndarray) -> dict[str, float]:
    return {
        "pred_mean": float(np.mean(pred)),
        "pred_std": float(np.std(pred)),
        "pred_min": float(np.min(pred)),
        "pred_max": float(np.max(pred)),
    }


def score_array(
    y_true: np.ndarray,
    pred: np.ndarray,
    sample_weight: np.ndarray | None = None,
    synth_mask: np.ndarray | None = None,
) -> dict[str, float]:
    pred = np.asarray(pred, dtype=float)
    out = {
        "mae": float(mean_absolute_error(y_true, pred)),
        "rmse": float(mean_squared_error(y_true, pred) ** 0.5),
        "r2": float(r2_score(y_true, pred)),
        "cm": competition_metric(y_true, pred),
        **prediction_stats(pred),
    }
    if sample_weight is not None:
        out["cm_w"] = competition_metric_weighted(y_true, pred, sample_weight)
    if synth_mask is not None and synth_mask.any():
        y_s = np.asarray(y_true)[synth_mask]
        p_s = pred[synth_mask]
        out["cm_synth"] = competition_metric(y_s, p_s)
        out["r2_synth"] = float(r2_score(y_s, p_s))
        if sample_weight is not None:
            # Renormalize AV weights within the synth subset so the weighted
            # mean still equals 1 on the rows we're actually scoring.
            w_s = np.asarray(sample_weight)[synth_mask]
            out["cm_synth_w"] = competition_metric_weighted(y_s, p_s, w_s)
    return out


def load_y(artifacts_dir: Path) -> np.ndarray:
    candidates = [
        artifacts_dir / "artifacts_v9" / "y.npy",
        artifacts_dir / "artifacts_v7_1" / "y.npy",
    ]
    for path in candidates:
        if path.exists():
            return np.load(path)
    raise FileNotFoundError("Could not find y.npy in artifacts_v9 or artifacts_v7_1")


def load_av_weights(artifacts_dir: Path, n_rows: int) -> np.ndarray | None:
    path = artifacts_dir / "artifacts_v7_1" / "train_test_likeness.npy"
    if not path.exists():
        return None
    raw = np.load(path)
    if len(raw) != n_rows:
        return None
    return np.clip(raw / raw.mean(), 0.3, 3.0)


def score_oof_artifacts(artifacts_dir: Path) -> pd.DataFrame:
    y = load_y(artifacts_dir)
    weights = load_av_weights(artifacts_dir, len(y))
    synth_mask = load_synth_mask(len(y))
    rows: list[dict[str, object]] = []

    for path in sorted(artifacts_dir.glob("artifacts_*/oof_*.npy")):
        pred = np.load(path)
        if len(pred) != len(y):
            continue
        artifact_version = path.parent.name.replace("artifacts_", "")
        model_name = path.stem.replace("oof_", "")
        row: dict[str, object] = {
            "rank_source": "local_oof",
            "artifact_version": artifact_version,
            "name": f"{artifact_version}_{model_name}",
            "path": str(path.relative_to(ROOT)),
        }
        row.update(score_array(y, pred, weights, synth_mask=synth_mask))
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Synth-only metric is the LB-honest target; sort by it when available.
    for col in ("cm_synth_w", "cm_synth", "cm_w", "cm"):
        if col in df.columns:
            sort_col = col
            break
    return df.sort_values(sort_col, ascending=True).reset_index(drop=True)


def parse_known_leaderboard_scores(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="ignore")
    scores: dict[str, float] = {}
    pattern = re.compile(
        r"\|\s*\d{4}-\d{2}-\d{2}[^|]*\|\s*([^|]+?\.csv)\s*\|\s*\**([0-9.]+)\**\s*\|"
    )
    for name, score in pattern.findall(text):
        scores[name.strip()] = float(score)
    aliases = {
        "submission_lgbm_baseline.csv": "baseline_lgbm.csv",
    }
    for old, new in aliases.items():
        if old in scores and new not in scores:
            scores[new] = scores[old]
    return scores


def score_submission_csvs(
    submissions_dir: Path,
    known_scores: dict[str, float],
    truth_path: Path | None,
) -> pd.DataFrame:
    truth = None
    if truth_path is not None:
        truth = pd.read_csv(truth_path)
        required = {ID, TARGET}
        if not required.issubset(truth.columns):
            raise ValueError(f"Truth CSV must contain columns: {sorted(required)}")
        truth = truth[[ID, TARGET]].rename(columns={TARGET: "y_true"})

    rows: list[dict[str, object]] = []
    for path in sorted(submissions_dir.glob("*.csv")):
        try:
            sub = pd.read_csv(path)
        except Exception as exc:
            rows.append({"name": path.name, "path": str(path.relative_to(ROOT)), "error": str(exc)})
            continue
        if TARGET not in sub.columns:
            rows.append({
                "name": path.name,
                "path": str(path.relative_to(ROOT)),
                "error": f"missing {TARGET}",
            })
            continue

        pred = sub[TARGET].astype(float).to_numpy()
        row: dict[str, object] = {
            "rank_source": "truth_csv" if truth is not None else "known_lb_or_diagnostics",
            "name": path.name,
            "path": str(path.relative_to(ROOT)),
            "rows": int(len(sub)),
            "known_lb": known_scores.get(path.name),
            **prediction_stats(pred),
        }

        if truth is not None:
            if ID not in sub.columns:
                row["error"] = f"missing {ID}"
            else:
                merged = sub[[ID, TARGET]].merge(truth, on=ID, how="inner")
                if len(merged) != len(truth):
                    row["error"] = f"truth merge matched {len(merged)} rows, expected {len(truth)}"
                else:
                    row.update(
                        score_array(
                            merged["y_true"].to_numpy(),
                            merged[TARGET].to_numpy(),
                        )
                    )
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if truth is not None and "cm" in df.columns:
        return df.sort_values("cm", ascending=True, na_position="last").reset_index(drop=True)
    if "known_lb" in df.columns:
        return df.sort_values("known_lb", ascending=True, na_position="last").reset_index(drop=True)
    return df.sort_values("name").reset_index(drop=True)


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def load_submission_matrix(submissions_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    series: dict[str, pd.Series] = {}
    stats: list[dict[str, object]] = []
    for path in sorted(submissions_dir.glob("*.csv")):
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if ID not in df.columns or TARGET not in df.columns:
            continue
        pred = df[[ID, TARGET]].copy()
        pred[TARGET] = pred[TARGET].astype(float)
        pred = pred.sort_values(ID).drop_duplicates(ID, keep="last")
        series[path.name] = pred.set_index(ID)[TARGET]
        stats.append({"name": path.name, **prediction_stats(pred[TARGET].to_numpy())})

    if not series:
        return pd.DataFrame(), pd.DataFrame(stats)
    matrix = pd.concat(series, axis=1, join="inner")
    return matrix, pd.DataFrame(stats)


def convex_reconstruct(
    target: np.ndarray,
    anchors: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Approximate one submission as a non-negative blend of known LB anchors."""
    from scipy.optimize import minimize

    n_anchors = len(anchors)
    x0 = np.ones(n_anchors, dtype=float) / n_anchors
    bounds = [(0.0, 1.0)] * n_anchors
    constraints = {"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}

    def objective(w: np.ndarray) -> float:
        residual = w @ anchors - target
        return float(np.mean(residual ** 2))

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12, "disp": False},
    )
    weights = result.x if result.success else x0
    weights = np.clip(weights, 0.0, 1.0)
    weights = weights / weights.sum()
    recon = weights @ anchors
    l1 = float(np.mean(np.abs(recon - target)))
    rmse = float(np.sqrt(np.mean((recon - target) ** 2)))
    return weights, l1, rmse


def tune_convex_proxy_params(
    known_preds: np.ndarray,
    known_scores: np.ndarray,
) -> dict[str, object]:
    best: dict[str, object] | None = None
    n = len(known_scores)
    for penalty in np.linspace(0.0, 0.5, 101):
        preds = []
        residuals = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            weights, l1, _ = convex_reconstruct(known_preds[i], known_preds[mask])
            preds.append(float(weights @ known_scores[mask] + penalty * l1))
            residuals.append(l1)
        preds_arr = np.asarray(preds)
        residuals_arr = np.asarray(residuals)
        mae = float(np.mean(np.abs(preds_arr - known_scores)))
        sp = spearman_corr(known_scores, preds_arr)
        # Rank fidelity is the explicit goal; MAE only breaks ties.
        rank_term = 1.0 if np.isnan(sp) else (1.0 - sp)
        loss = rank_term + mae * 0.1
        if best is None or loss < float(best["loss"]):
            best = {
                "method": "convex_anchor_blend",
                "penalty": float(penalty),
                "loo_mae": mae,
                "loo_spearman": float(sp),
                "loss": float(loss),
                "loo_residual_l1_mean": float(residuals_arr.mean()),
                "loo_residual_l1_p33": float(np.percentile(residuals_arr, 33)),
                "loo_residual_l1_p75": float(np.percentile(residuals_arr, 75)),
            }
    assert best is not None
    return best


def kaggle_proxy_scores(
    submissions_dir: Path,
    known_scores_by_name: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, float]]:
    matrix, stats = load_submission_matrix(submissions_dir)
    if matrix.empty:
        return pd.DataFrame(), {}

    names = list(matrix.columns)
    preds = matrix.to_numpy(dtype=float).T
    known_names = [name for name in names if name in known_scores_by_name]
    if len(known_names) < 2:
        return pd.DataFrame(), {"error": "Need at least two known LB anchors"}

    known_idx = np.array([names.index(name) for name in known_names])
    known_lb = np.array([known_scores_by_name[name] for name in known_names], dtype=float)
    known_preds = preds[known_idx]

    # Mean absolute prediction difference is stable and interpretable for this
    # target scale. It also matches the L1 correlation diagnostics already used
    # in dir.md.
    dist_to_known = np.zeros((len(names), len(known_names)), dtype=float)
    corr_to_known = np.zeros((len(names), len(known_names)), dtype=float)
    for i in range(len(names)):
        for j, kidx in enumerate(known_idx):
            dist_to_known[i, j] = float(np.mean(np.abs(preds[i] - preds[kidx])))
            corr_to_known[i, j] = float(np.corrcoef(preds[i], preds[kidx])[0, 1])

    params = tune_convex_proxy_params(known_preds, known_lb)
    penalty = float(params["penalty"])
    if len(known_names) < 5:
        params["few_anchor_warning"] = (
            f"Only {len(known_names)} anchors — proxy ranking variance is high; "
            "treat 'medium'/'low' confidence rows skeptically."
        )

    loo_proxy_by_name: dict[str, float] = {}
    loo_residual_by_name: dict[str, float] = {}
    for pos, name in enumerate(known_names):
        mask = np.ones(len(known_names), dtype=bool)
        mask[pos] = False
        weights, l1, _ = convex_reconstruct(known_preds[pos], known_preds[mask])
        loo_proxy_by_name[name] = float(weights @ known_lb[mask] + penalty * l1)
        loo_residual_by_name[name] = l1

    # Confidence buckets calibrated on the LOO reconstruction-residual
    # distribution — same quantity as recon_l1, so the comparison is meaningful.
    q33 = float(params.get("loo_residual_l1_p33", 0.006))
    q75 = float(params.get("loo_residual_l1_p75", 0.012))
    loo_resid_mean = float(params.get("loo_residual_l1_mean", q33 or 1.0)) or 1.0

    stat_map = stats.set_index("name").to_dict(orient="index") if not stats.empty else {}
    rows: list[dict[str, object]] = []
    for i, name in enumerate(names):
        distances = dist_to_known[i]
        blend_weights, recon_l1, recon_rmse = convex_reconstruct(preds[i], known_preds)
        proxy = float(blend_weights @ known_lb + penalty * recon_l1)
        nearest = int(np.argmin(distances))
        nearest_name = known_names[nearest]
        nearest_dist = float(distances[nearest])

        top_weight_idx = np.argsort(-blend_weights)[:4]
        anchor_mix = "; ".join(
            f"{known_names[j]}={blend_weights[j]:.3f}"
            for j in top_weight_idx
            if blend_weights[j] > 1e-4
        )

        if recon_l1 <= q33:
            confidence = "high"
        elif recon_l1 <= q75:
            confidence = "medium"
        else:
            confidence = "low"

        known_lb_value = known_scores_by_name.get(name)
        aligned_score = known_lb_value if known_lb_value is not None else proxy
        row: dict[str, object] = {
            "name": name,
            "kaggle_aligned_score": float(aligned_score),
            "score_source": "known_lb" if known_lb_value is not None else "proxy",
            "known_lb": known_lb_value,
            "proxy_lb": float(proxy),
            "loo_proxy_lb": loo_proxy_by_name.get(name),
            "loo_reconstruction_l1": loo_residual_by_name.get(name),
            "proxy_uncertainty": float(
                float(params["loo_mae"]) * (recon_l1 / loo_resid_mean)
                + penalty * recon_l1
            ),
            "confidence": confidence,
            "anchor_mix": anchor_mix,
            "reconstruction_l1": recon_l1,
            "reconstruction_rmse": recon_rmse,
            "nearest_anchor": nearest_name,
            "nearest_anchor_lb": float(known_lb[nearest]),
            "nearest_l1": nearest_dist,
            "nearest_corr": float(corr_to_known[i, nearest]),
            **stat_map.get(name, {}),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values("kaggle_aligned_score", ascending=True).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df, params


def oof_vs_proxy_disagreement(
    oof_df: pd.DataFrame,
    proxy_df: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """Match OOF rows to submission rows by name-substring containment and
    compare local CM rank vs Kaggle-aligned-score rank. Submissions that rank
    very differently are CV-overfit suspects."""
    if oof_df.empty or proxy_df.empty:
        return pd.DataFrame(), float("nan")
    oof_sort_col = "cm_w" if "cm_w" in oof_df.columns else "cm"
    oof_local = oof_df[["name", oof_sort_col]].copy()
    oof_local = oof_local.rename(columns={oof_sort_col: "local_cm"})
    oof_local["local_rank"] = oof_local["local_cm"].rank(method="min")

    proxy_local = proxy_df[["name", "kaggle_aligned_score", "confidence"]].copy()
    proxy_local["proxy_rank"] = proxy_local["kaggle_aligned_score"].rank(method="min")

    rows: list[dict[str, object]] = []
    for _, o in oof_local.iterrows():
        oof_name = str(o["name"])
        key = oof_name.lower()
        # Conservative match: require the full oof name (e.g. "v9_blend") to
        # appear in the submission filename. Avoids false-positive matches like
        # "v9_blend" ~ "v6_v7_2_safe_blend.csv" through a shared suffix.
        matches = proxy_local[proxy_local["name"].str.lower().str.contains(key, regex=False)]
        if matches.empty:
            continue
        m = matches.iloc[0]
        rows.append({
            "oof_name": oof_name,
            "submission": m["name"],
            "local_cm": float(o["local_cm"]),
            "local_rank": float(o["local_rank"]),
            "kaggle_aligned_score": float(m["kaggle_aligned_score"]),
            "proxy_rank": float(m["proxy_rank"]),
            "rank_delta": float(o["local_rank"] - m["proxy_rank"]),
            "confidence": m["confidence"],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df, float("nan")
    sp = spearman_corr(df["local_cm"].to_numpy(), df["kaggle_aligned_score"].to_numpy())
    df = df.reindex(df["rank_delta"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return df, sp


def write_markdown_report(
    out_path: Path,
    oof_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    proxy_df: pd.DataFrame,
    proxy_params: dict[str, float],
    truth_path: Path | None,
    disagreement_df: pd.DataFrame | None = None,
    disagreement_spearman: float = float("nan"),
) -> None:
    def as_markdown_table(df: pd.DataFrame) -> str:
        if df.empty:
            return ""
        clean = df.copy()
        for col in clean.columns:
            if pd.api.types.is_float_dtype(clean[col]):
                clean[col] = clean[col].map(lambda x: "" if pd.isna(x) else f"{x:.6f}")
            else:
                clean[col] = clean[col].map(lambda x: "" if pd.isna(x) else str(x))
        header = "| " + " | ".join(clean.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(clean.columns)) + " |"
        body = [
            "| " + " | ".join(str(row[col]) for col in clean.columns) + " |"
            for _, row in clean.iterrows()
        ]
        return "\n".join([header, sep, *body])

    lines = [
        "# Score Report",
        "",
        "Lower score is better.",
        "",
    ]

    if truth_path is None:
        lines.extend([
            "Submission CSVs are test predictions, so they cannot be truly scored",
            "without a truth file containing `record_id` and `flood_risk_score`.",
            "The CSV table below ranks only rows with documented leaderboard scores;",
            "the rest are diagnostics.",
            "",
        ])

    if not oof_df.empty:
        cols = ["name", "cm", "cm_w", "cm_synth", "cm_synth_w", "r2", "r2_synth", "rmse", "pred_std"]
        cols = [c for c in cols if c in oof_df.columns]
        for candidate in ("cm_synth_w", "cm_synth", "cm_w", "cm"):
            if candidate in oof_df.columns:
                sort_col = candidate
                break
        lines.extend([
            "## Local OOF Ranking",
            "",
            f"Sorted ascending by `{sort_col}` (lower is better). "
            "`cm_synth` and `cm_synth_w` are the LB-honest variants — "
            "they score only the 20,084 `is_synthetic == True` train rows, "
            "since test is 100% synthetic.",
            "",
            as_markdown_table(oof_df[cols].head(30)),
            "",
        ])

    if not sub_df.empty:
        score_cols = ["name", "known_lb", "cm", "rmse", "r2", "pred_mean", "pred_std", "pred_min", "pred_max"]
        score_cols = [c for c in score_cols if c in sub_df.columns]
        lines.extend(["## Submission CSVs", "", as_markdown_table(sub_df[score_cols]), ""])

    if not proxy_df.empty:
        lines.extend([
            "## Kaggle-Aligned Proxy Ranking",
            "",
            f"Leave-one-out anchor MAE: {proxy_params.get('loo_mae', float('nan')):.6f}",
            f"Leave-one-out Spearman: {proxy_params.get('loo_spearman', float('nan')):.3f}",
            f"Method: {proxy_params.get('method', 'unknown')}",
            f"Novelty penalty: {proxy_params.get('penalty', float('nan')):.6f}",
            "",
        ])
        warning = proxy_params.get("few_anchor_warning")
        if warning:
            lines.extend([f"> **Warning:** {warning}", ""])
        proxy_cols = [
            "rank", "name", "kaggle_aligned_score", "score_source",
            "known_lb", "proxy_lb", "proxy_uncertainty", "confidence",
            "anchor_mix", "reconstruction_l1", "nearest_anchor", "nearest_l1", "nearest_corr",
        ]
        proxy_cols = [c for c in proxy_cols if c in proxy_df.columns]
        lines.extend([as_markdown_table(proxy_df[proxy_cols]), ""])

    if disagreement_df is not None and not disagreement_df.empty:
        lines.extend([
            "## OOF vs Proxy Disagreement",
            "",
            f"Spearman(local OOF cm, proxy LB) over matched rows: {disagreement_spearman:.3f}",
            "Large absolute `rank_delta` flags CV-overfit suspects.",
            "",
            as_markdown_table(disagreement_df.head(20)),
            "",
        ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", type=Path, default=None, help="Optional truth CSV for scoring submissions")
    parser.add_argument("--submissions-dir", type=Path, default=ROOT / "submissions")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "data" / "processed" / "artifacts")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "score_reports")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    known_scores = parse_known_leaderboard_scores(ROOT / "dir.md")

    oof_df = score_oof_artifacts(args.artifacts_dir)
    sub_df = score_submission_csvs(args.submissions_dir, known_scores, args.truth)
    proxy_df, proxy_params = kaggle_proxy_scores(args.submissions_dir, known_scores)
    disagreement_df, disagreement_sp = oof_vs_proxy_disagreement(oof_df, proxy_df)

    oof_path = args.out_dir / "oof_scores.csv"
    sub_path = args.out_dir / "submission_scores.csv"
    proxy_path = args.out_dir / "kaggle_proxy_scores.csv"
    disagree_path = args.out_dir / "oof_vs_proxy_disagreement.csv"
    report_path = args.out_dir / "score_report.md"

    oof_df.to_csv(oof_path, index=False)
    sub_df.to_csv(sub_path, index=False)
    proxy_df.to_csv(proxy_path, index=False)
    if not disagreement_df.empty:
        disagreement_df.to_csv(disagree_path, index=False)
    write_markdown_report(
        report_path,
        oof_df,
        sub_df,
        proxy_df,
        proxy_params,
        args.truth,
        disagreement_df=disagreement_df,
        disagreement_spearman=disagreement_sp,
    )

    print(f"Wrote {oof_path}")
    print(f"Wrote {sub_path}")
    print(f"Wrote {proxy_path}")
    print(f"Wrote {report_path}")

    if not oof_df.empty:
        for candidate in ("cm_synth_w", "cm_synth", "cm_w", "cm"):
            if candidate in oof_df.columns:
                sort_col = candidate
                break
        print(f"\nTop local OOF scores (sorted by {sort_col}):")
        show_cols = ["name", "cm", "cm_w", "cm_synth", "cm_synth_w", "r2", "r2_synth"]
        show_cols = [c for c in show_cols if c in oof_df.columns]
        print(oof_df.sort_values(sort_col).head(20)[show_cols].to_string(index=False))

    if not sub_df.empty:
        print("\nSubmission CSV ranking/diagnostics:")
        show_cols = ["name", "known_lb", "cm", "rmse", "r2", "pred_mean", "pred_std"]
        show_cols = [c for c in show_cols if c in sub_df.columns]
        print(sub_df[show_cols].to_string(index=False))

    if not proxy_df.empty:
        print("\nKaggle-aligned proxy ranking:")
        print(
            f"LOO MAE={proxy_params.get('loo_mae', float('nan')):.6f}  "
            f"Spearman={proxy_params.get('loo_spearman', float('nan')):.3f}"
        )
        show_cols = [
            "rank", "name", "kaggle_aligned_score", "score_source",
            "known_lb", "proxy_lb", "confidence", "reconstruction_l1",
            "anchor_mix",
        ]
        show_cols = [c for c in show_cols if c in proxy_df.columns]
        print(proxy_df[show_cols].to_string(index=False))
        if proxy_params.get("few_anchor_warning"):
            print(f"\nWARNING: {proxy_params['few_anchor_warning']}")

    if not disagreement_df.empty:
        print(
            f"\nOOF vs proxy Spearman (matched rows): {disagreement_sp:.3f}"
        )
        print("Top rank disagreements (large |rank_delta| = CV-overfit suspect):")
        show_cols = [
            "oof_name", "submission", "local_cm", "local_rank",
            "kaggle_aligned_score", "proxy_rank", "rank_delta", "confidence",
        ]
        show_cols = [c for c in show_cols if c in disagreement_df.columns]
        print(disagreement_df.head(10)[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
