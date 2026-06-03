"""v12 step 3: DL building blocks — PyTorch MLP (3-seed bag) and TabNet.

Both accept the per-fold prepared+encoded feature matrices (from v11 fold_prepare),
median-impute + standard-scale internally, train on transformed y, and return
predictions in transformed-y space (the caller inverts the transform before
metric computation).

AV sample weights are applied in the loss for both models. Early-stopping
metric is UNWEIGHTED to avoid overfitting the AV distribution (per plan-agent
gotcha).
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from pytorch_tabnet.tab_model import TabNetRegressor


def _scale_block(Xtr_df, Xva_df, Xte_df):
    imp = SimpleImputer(strategy="median")
    sca = StandardScaler()
    Xtr = sca.fit_transform(imp.fit_transform(Xtr_df.values.astype(np.float32)))
    Xva = sca.transform(imp.transform(Xva_df.values.astype(np.float32)))
    Xte = sca.transform(imp.transform(Xte_df.values.astype(np.float32)))
    return Xtr.astype(np.float32), Xva.astype(np.float32), Xte.astype(np.float32)


class MLP(nn.Module):
    def __init__(self, in_dim, head_activation: str):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1),
        )
        if head_activation == "sigmoid":
            self.head_act = nn.Sigmoid()
        else:
            self.head_act = nn.Identity()

    def forward(self, x):
        return self.head_act(self.body(x)).squeeze(-1)


def _train_one_mlp(Xtr, y_tr_t, Xva, y_va_t, w_tr, head_activation, device, seed,
                   max_epochs=200, patience=20, batch_size=512, lr=1e-3, wd=1e-5):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = MLP(in_dim=Xtr.shape[1], head_activation=head_activation).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    Xtr_t = torch.from_numpy(Xtr).to(device)
    ytr_t = torch.from_numpy(np.asarray(y_tr_t, dtype=np.float32)).to(device)
    wtr_t = torch.from_numpy(np.asarray(w_tr, dtype=np.float32)).to(device)
    Xva_t = torch.from_numpy(Xva).to(device)
    yva_t = torch.from_numpy(np.asarray(y_va_t, dtype=np.float32)).to(device)

    ds = TensorDataset(Xtr_t, ytr_t, wtr_t)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    best_val = np.inf
    best_state = None
    bad = 0
    for ep in range(1, max_epochs + 1):
        model.train()
        for xb, yb, wb in dl:
            opt.zero_grad()
            pred = model(xb)
            loss = (wb * (pred - yb).pow(2)).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xva_t)
            val_mse = ((pv - yva_t) ** 2).mean().item()
        if val_mse + 1e-6 < best_val:
            best_val = val_mse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_mlp(model, X, device, bs=4096):
    model.eval()
    out = np.zeros(len(X), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(device)
            out[i:i + bs] = model(xb).cpu().numpy()
    return out


def train_mlp_bag(Xtr_df, y_tr_t, Xva_df, y_va_t, Xte_df, w_tr, transform_name, seeds=(42, 1337, 2024)):
    """3-seed MLP bag. Returns (p_va_mean, p_te_mean) in transformed-y space."""
    Xtr, Xva, Xte = _scale_block(Xtr_df, Xva_df, Xte_df)
    head_activation = "linear" if transform_name in ("logit",) else "sigmoid"
    # rank ∈ (0,1), sqrt ∈ [0,1], raw ∈ [0,1] → sigmoid head fits all those.
    # logit ∈ (-∞,∞) → linear head.

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_va_sum = np.zeros(len(Xva), dtype=np.float32)
    p_te_sum = np.zeros(len(Xte), dtype=np.float32)
    for s in seeds:
        m = _train_one_mlp(Xtr, y_tr_t, Xva, y_va_t, w_tr, head_activation, device, s)
        p_va_sum += predict_mlp(m, Xva, device)
        p_te_sum += predict_mlp(m, Xte, device)
    return p_va_sum / len(seeds), p_te_sum / len(seeds)


def train_tabnet(Xtr_df, y_tr_t, Xva_df, y_va_t, Xte_df, w_tr, transform_name, seed=42):
    """Single-seed TabNet. Returns (p_va, p_te) in transformed-y space.

    TabNet's `weights` arg accepts a numpy array of per-sample weights when set
    to a numpy array. We pass that for AV reweighting.
    """
    Xtr, Xva, Xte = _scale_block(Xtr_df, Xva_df, Xte_df)
    y_tr_t = np.asarray(y_tr_t, dtype=np.float32).reshape(-1, 1)
    y_va_t = np.asarray(y_va_t, dtype=np.float32).reshape(-1, 1)
    w_tr = np.asarray(w_tr, dtype=np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = TabNetRegressor(
        n_d=64, n_a=64, n_steps=5, gamma=1.5,
        lambda_sparse=1e-4,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={"step_size": 50, "gamma": 0.9},
        mask_type="entmax",
        device_name=device,
        seed=seed,
        verbose=0,
    )

    model.fit(
        X_train=Xtr, y_train=y_tr_t,
        eval_set=[(Xva, y_va_t)],
        eval_name=["val"], eval_metric=["mse"],
        max_epochs=200, patience=20,
        batch_size=1024, virtual_batch_size=128,
        num_workers=0,
        drop_last=False,
        weights=w_tr,
    )
    p_va = model.predict(Xva).flatten()
    p_te = model.predict(Xte).flatten()
    return p_va, p_te
