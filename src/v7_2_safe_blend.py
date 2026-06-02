"""Build a safer v7.2 submission: 0.6 * CAT-MAE-PL + 0.4 * CAT-RMSE-PL,
linearly calibrated. Reduces single-model risk of the aggressive submission."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.neighbors import BallTree
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "submissions"
ART2 = ROOT / "data" / "processed" / "artifacts" / "artifacts_v7_2"
ART1 = ROOT / "data" / "processed" / "artifacts" / "artifacts_v7_1"

def cm(y, p):
    mae = mean_absolute_error(y, p); rmse = mean_squared_error(y, p) ** 0.5
    r2 = r2_score(y, p)
    return (mae + rmse) / 2 * (1 + max(0, 1 - r2))

y = np.load(ART1 / "y.npy")
oof_mae = np.load(ART2 / "oof_cat_mae_pl.npy")
oof_rmse = np.load(ART2 / "oof_cat_rmse_pl.npy")
tst_mae = np.load(ART2 / "tst_cat_mae_pl.npy")
tst_rmse = np.load(ART2 / "tst_cat_rmse_pl.npy")

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
lat_med = pd.concat([train["latitude"], test["latitude"]]).median()
lon_med = pd.concat([train["longitude"], test["longitude"]]).median()
ctr = np.radians(train[["latitude", "longitude"]].fillna({"latitude": lat_med, "longitude": lon_med}).values)
cte = np.radians(test[["latitude", "longitude"]].fillna({"latitude": lat_med, "longitude": lon_med}).values)

# Sweep blend weight + calibration + smoothing
ref = BallTree(ctr, metric="haversine")
_, idx_train = ref.query(ctr, k=21)
knn_train = y[idx_train[:, 1:]].mean(axis=1)
_, idx_test = ref.query(cte, k=20)
knn_test = y[idx_test].mean(axis=1)

best = (None, np.inf)
for a in np.linspace(0.3, 0.9, 13):
    oof = a * oof_mae + (1 - a) * oof_rmse
    tst = a * tst_mae + (1 - a) * tst_rmse
    m = oof.mean()
    r = minimize_scalar(
        lambda f: cm(y, np.clip(m + (oof - m) * f, 0, 1)),
        bounds=(0.5, 8.0), method="bounded")
    f = r.x
    oof_c = np.clip(m + (oof - m) * f, 0, 1)
    tst_c = np.clip(tst.mean() + (tst - tst.mean()) * f, 0, 1)
    # smoothing sweep
    for w in np.linspace(0, 0.20, 21):
        cand_oof = np.clip((1 - w) * oof_c + w * knn_train, 0, 1)
        s = cm(y, cand_oof)
        if s < best[1]:
            best = ((a, f, w), s)
            best_tst = np.clip((1 - w) * tst_c + w * knn_test, 0, 1)

a, f, w = best[0]
print(f"Best safer blend: a(MAE)={a:.2f}  cal_factor={f:.3f}  smooth_w={w:.3f}")
print(f"OOF custom: {best[1]:.5f}")
print(f"Aggressive (100% MAE+PL) OOF: 0.40507")
print(f"Single-model risk reduced; OOF cost: {best[1] - 0.40507:+.5f}")

sub = pd.DataFrame({"record_id": test["record_id"], "flood_risk_score": best_tst})
sub.to_csv(OUT / "v7_2_safe.csv", index=False)
print(f"Wrote {OUT / 'v7_2_safe.csv'}")
