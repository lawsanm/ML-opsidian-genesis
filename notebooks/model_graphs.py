"""Model performance and prediction analysis graphs.

Run:
    python notebooks/model_graphs.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUBS = ROOT / "submissions"
OUT = ROOT / "notebooks" / "eda_output"
OUT.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

# ── Version performance table (from APPROACH.md) ───────────────────────────
versions = pd.DataFrame([
    {"version": "v0 baseline",    "oof_rmse": 0.23585, "lb_score": 0.38699},
    {"version": "v1 ensemble",    "oof_rmse": 0.23511, "lb_score": 0.38504},
    {"version": "v2 spatial-cv",  "oof_rmse": 0.23511, "lb_score": 0.38510},
    {"version": "v3 tier2-feats", "oof_rmse": 0.23508, "lb_score": 0.38488},
    {"version": "v5 calibrated",  "oof_rmse": np.nan,  "lb_score": 0.38429},
])

# ── 09. Version comparison (LB score + OOF RMSE) ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# LB score (lower is better)
colors_lb = ["#e74c3c" if v == versions["lb_score"].min() else "#5b9bd5"
             for v in versions["lb_score"]]
bars = axes[0].bar(versions["version"], versions["lb_score"], color=colors_lb, edgecolor="white", width=0.6)
axes[0].set_ylim(versions["lb_score"].min() * 0.999, versions["lb_score"].max() * 1.001)
axes[0].set_title("Public Leaderboard Score by Version\n(lower is better)", fontsize=12)
axes[0].set_ylabel("LB Score")
axes[0].tick_params(axis="x", rotation=25)
for bar, val in zip(bars, versions["lb_score"]):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.00003,
                 f"{val:.5f}", ha="center", va="bottom", fontsize=8)
best_patch = mpatches.Patch(color="#e74c3c", label="best")
axes[0].legend(handles=[best_patch], fontsize=9)

# OOF RMSE (lower is better)
oof_data = versions.dropna(subset=["oof_rmse"])
colors_oof = ["#e74c3c" if v == oof_data["oof_rmse"].min() else "#5b9bd5"
              for v in oof_data["oof_rmse"]]
bars2 = axes[1].bar(oof_data["version"], oof_data["oof_rmse"], color=colors_oof, edgecolor="white", width=0.6)
axes[1].set_ylim(oof_data["oof_rmse"].min() * 0.9995, oof_data["oof_rmse"].max() * 1.0005)
axes[1].set_title("OOF RMSE by Version\n(lower is better)", fontsize=12)
axes[1].set_ylabel("OOF RMSE")
axes[1].tick_params(axis="x", rotation=25)
for bar, val in zip(bars2, oof_data["oof_rmse"]):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.000002,
                 f"{val:.5f}", ha="center", va="bottom", fontsize=8)
axes[1].legend(handles=[best_patch], fontsize=9)

plt.suptitle("Model Version Comparison — Flood Risk Prediction", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(OUT / "09_version_comparison.png", dpi=130, bbox_inches="tight")
plt.close()
print("Saved 09_version_comparison.png")

# ── 10. Prediction distributions across all submission versions ─────────────
submission_files = {
    "v0 baseline":    "baseline_lgbm.csv",
    "v1 ensemble":    "improved_ensemble.csv",
    "v2 spatial-cv":  "improved_ensemble_v2.csv",
    "v3 tier2-feats": "improved_ensemble_v3.csv",
    "v5 raw":         "improved_ensemble_v5_raw.csv",
    "v5 calibrated":  "improved_ensemble_v5_calibrated.csv",
}

preds = {}
for label, fname in submission_files.items():
    path = SUBS / fname
    if path.exists():
        preds[label] = pd.read_csv(path)["flood_risk_score"]

if len(preds) >= 2:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    palette = sns.color_palette("tab10", len(preds))

    for ax, (label, series), color in zip(axes, preds.items(), palette):
        ax.hist(series, bins=50, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(series.mean(), color="black", linewidth=1.2, linestyle="--", label=f"mean={series.mean():.3f}")
        ax.set_title(f"{label}\nstd={series.std():.4f}", fontsize=10)
        ax.set_xlabel("flood_risk_score")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=8)

    for ax in axes[len(preds):]:
        ax.set_visible(False)

    plt.suptitle("Prediction Distributions Across Versions", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT / "10_prediction_distributions.png", dpi=130, bbox_inches="tight")
    plt.close()
    print("Saved 10_prediction_distributions.png")

# ── 11. Calibration: v5 raw vs calibrated overlay ──────────────────────────
raw_path = SUBS / "improved_ensemble_v5_raw.csv"
cal_path = SUBS / "improved_ensemble_v5_calibrated.csv"

if raw_path.exists() and cal_path.exists():
    raw = pd.read_csv(raw_path)["flood_risk_score"]
    cal = pd.read_csv(cal_path)["flood_risk_score"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Overlaid histograms
    axes[0].hist(raw, bins=50, alpha=0.6, label=f"raw  std={raw.std():.4f}", color="#5b9bd5", edgecolor="white")
    axes[0].hist(cal, bins=50, alpha=0.6, label=f"calib std={cal.std():.4f}", color="#e74c3c", edgecolor="white")
    axes[0].set_title("v5: raw vs calibrated\nprediction distributions")
    axes[0].set_xlabel("flood_risk_score")
    axes[0].legend()

    # KDE overlay
    raw.plot.kde(ax=axes[1], label=f"raw  std={raw.std():.4f}", color="#5b9bd5", linewidth=2)
    cal.plot.kde(ax=axes[1], label=f"calib std={cal.std():.4f}", color="#e74c3c", linewidth=2)
    axes[1].set_title("v5: raw vs calibrated KDE")
    axes[1].set_xlabel("flood_risk_score")
    axes[1].legend()

    # Scatter: raw vs calibrated (sorted)
    idx = raw.argsort().values
    axes[2].scatter(raw.iloc[idx].values, cal.iloc[idx].values, s=3, alpha=0.3, color="#555")
    axes[2].plot([0, 1], [0, 1], "r--", linewidth=1, label="y=x (no change)")
    axes[2].set_title("raw vs calibrated predictions\n(per sample)")
    axes[2].set_xlabel("raw prediction")
    axes[2].set_ylabel("calibrated prediction")
    axes[2].legend(fontsize=8)

    plt.suptitle("Calibration Effect — v5 Raw vs Calibrated", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT / "11_calibration_analysis.png", dpi=130, bbox_inches="tight")
    plt.close()
    print("Saved 11_calibration_analysis.png")

# ── 12. Prediction std evolution across versions ────────────────────────────
std_data = []
for label, fname in submission_files.items():
    path = SUBS / fname
    if path.exists():
        s = pd.read_csv(path)["flood_risk_score"]
        std_data.append({"version": label, "std": s.std(), "mean": s.mean(),
                         "p10": s.quantile(0.10), "p90": s.quantile(0.90)})

if std_data:
    std_df = pd.DataFrame(std_data)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = range(len(std_df))
    axes[0].plot(x, std_df["std"], marker="o", color="#e74c3c", linewidth=2, markersize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(std_df["version"], rotation=25, ha="right")
    axes[0].set_title("Prediction Std Dev Across Versions\n(low std = compressed = bad R²)")
    axes[0].set_ylabel("std of predictions")
    axes[0].axhline(0.239, color="gray", linestyle="--", linewidth=1, label="train target std=0.239")
    axes[0].legend(fontsize=8)

    axes[1].plot(x, std_df["p90"] - std_df["p10"], marker="s", color="#5b9bd5", linewidth=2, markersize=8, label="p90-p10 range")
    axes[1].plot(x, std_df["mean"], marker="^", color="#27ae60", linewidth=2, markersize=8, label="mean prediction")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(std_df["version"], rotation=25, ha="right")
    axes[1].set_title("Prediction Range (P90–P10) & Mean")
    axes[1].set_ylabel("value")
    axes[1].legend(fontsize=8)

    plt.suptitle("Prediction Spread Evolution Across Versions", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT / "12_prediction_spread_evolution.png", dpi=130, bbox_inches="tight")
    plt.close()
    print("Saved 12_prediction_spread_evolution.png")

# ── 13. Custom metric sensitivity: RMSE vs R² tradeoff ─────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Surface: how metric changes with r2 for different RMSE levels
r2_vals = np.linspace(-0.5, 1.0, 200)
for rmse_val in [0.15, 0.20, 0.24, 0.30]:
    mae_val = rmse_val * 0.85
    metric = (mae_val + rmse_val) / 2 * (1 + np.maximum(0, 1 - r2_vals))
    axes[0].plot(r2_vals, metric, label=f"RMSE={rmse_val:.2f}")
axes[0].set_xlabel("R² score")
axes[0].set_ylabel("custom metric")
axes[0].set_title("Custom Metric vs R²\nfor different RMSE levels")
axes[0].legend(fontsize=9)
axes[0].axvline(0.0, color="gray", linestyle="--", linewidth=0.8)

# Surface: calibration factor effect on metric components
calib_factors = np.linspace(0.5, 6.0, 100)
base_std = 0.04
target_std = 0.239
base_mean = 0.478
for label_txt, base_rmse in [("optimistic RMSE=0.18", 0.18), ("realistic RMSE=0.235", 0.235)]:
    spread = base_std * calib_factors
    r2_approx = np.clip(1 - (base_rmse ** 2) / (target_std ** 2) * (target_std / spread) ** 0.5, -1, 1)
    metric_approx = base_rmse * (1 + np.maximum(0, 1 - r2_approx))
    axes[1].plot(calib_factors, metric_approx, label=label_txt)
axes[1].axvline(1.0, color="gray", linestyle="--", linewidth=0.8, label="factor=1 (no calibration)")
axes[1].set_xlabel("calibration factor")
axes[1].set_ylabel("approx custom metric")
axes[1].set_title("Custom Metric vs Calibration Factor\n(approximate, illustrative)")
axes[1].legend(fontsize=9)

plt.suptitle("Custom Metric Sensitivity Analysis", fontsize=13)
plt.tight_layout()
plt.savefig(OUT / "13_metric_sensitivity.png", dpi=130, bbox_inches="tight")
plt.close()
print("Saved 13_metric_sensitivity.png")

print(f"\nAll model graphs saved to: {OUT}")
