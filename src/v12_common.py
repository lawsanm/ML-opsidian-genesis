"""Shared v12 helpers: target transforms + paths.

Transforms used by v12: logit / sqrt / rank. Each registers a forward function
that maps y -> y' (used as training target) and an inverse function that maps
the model's raw output back to [0,1] space for metric calculation and submission.

Rank uses an empirical CDF fitted on the training fold's targets so inversion
is exact-piecewise-constant; for transforms that don't need state ('logit',
'sqrt') the fit_state is a passthrough.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
ART_BASE = ROOT / "data" / "processed" / "artifacts"
ART_V12 = ART_BASE / "artifacts_v12"
ART_V11 = ART_BASE / "artifacts_v11"
ART_V72 = ART_BASE / "artifacts_v7_2"
ART_V71 = ART_BASE / "artifacts_v7_1"
SUB = ROOT / "submissions"
MODELS = ROOT / "models"

for p in (ART_V12, SUB, MODELS):
    p.mkdir(parents=True, exist_ok=True)


EPS = 1e-3


def logit_fit(_y):
    return None


def logit_fwd(y, _state=None):
    y = np.clip(np.asarray(y, dtype=float), EPS, 1.0 - EPS)
    return np.log(y / (1.0 - y))


def logit_inv(z, _state=None):
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-z))


def sqrt_fit(_y):
    return None


def sqrt_fwd(y, _state=None):
    y = np.clip(np.asarray(y, dtype=float), 0.0, 1.0)
    return np.sqrt(y)


def sqrt_inv(z, _state=None):
    z = np.clip(np.asarray(z, dtype=float), 0.0, 1.0)
    return z * z


def rank_fit(y):
    """Sort the training targets so we can map between rank percentile and y
    via linear interpolation in both directions."""
    y = np.asarray(y, dtype=float)
    sorted_y = np.sort(y)
    n = len(sorted_y)
    # Anchor percentile at each sorted position so inv(fwd(y))=y for training y.
    pcts = np.arange(n, dtype=float) / max(n - 1, 1)
    return {"sorted_y": sorted_y, "pcts": pcts, "n": n}


def rank_fwd(y, state):
    """Map y -> its training-set empirical percentile in (0,1).
    Uses linear interpolation over sorted train y; values outside the train
    range clamp to the [eps, 1-eps] bounds."""
    sorted_y = state["sorted_y"]
    pcts = state["pcts"]
    y = np.asarray(y, dtype=float)
    p = np.interp(y, sorted_y, pcts, left=pcts[0], right=pcts[-1])
    return np.clip(p, EPS, 1.0 - EPS)


def rank_inv(z, state):
    """Inverse: given a percentile in (0,1), return the corresponding quantile
    of the training target distribution via linear interpolation."""
    sorted_y = state["sorted_y"]
    pcts = state["pcts"]
    z = np.clip(np.asarray(z, dtype=float), 0.0, 1.0)
    y = np.interp(z, pcts, sorted_y, left=sorted_y[0], right=sorted_y[-1])
    return np.clip(y, 0.0, 1.0)


TRANSFORMS = {
    "raw": (lambda y: None, lambda y, s: np.asarray(y, dtype=float), lambda z, s: np.asarray(z, dtype=float)),
    "logit": (logit_fit, logit_fwd, logit_inv),
    "sqrt": (sqrt_fit, sqrt_fwd, sqrt_inv),
    "rank": (rank_fit, rank_fwd, rank_inv),
}


def transform_y(name, y_train):
    """Returns (state, y_transformed)."""
    fit, fwd, _ = TRANSFORMS[name]
    state = fit(y_train)
    return state, fwd(y_train, state)


def inverse_transform(name, z, state):
    _, _, inv = TRANSFORMS[name]
    return np.clip(inv(z, state), 0.0, 1.0)
