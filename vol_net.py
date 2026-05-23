"""
models/vol_net.py
Deep feedforward networks for volatility forecasting.

Two architectures:
  - VolNet       : deep MLP trained on current log-vol + market features
  - ShallowVolNet: 2-layer MLP in log-space (mirrors the linear LogHAR setup)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from features.engineering import FEATURES_ADVANCED, FEATURES_LOG_FULL


# ── Architecture definitions ──────────────────────────────────────────────────

class VolNet(nn.Module):
    """
    Deep MLP for point vol forecasting.

    Input  : [log_rv_t, vix_lag_t, rv20_lag_t, vrp_t, vvix_lag_t]  (5 features)
    Output : log_rv_{t+5} (single scalar)

    Trained in normalised log-vol space; predictions are exponentiated back.
    """

    def __init__(
        self,
        input_dim: int  = 5,
        hidden_dim: int = config.VOLNET_HIDDEN_DIM,
        n_layers: int   = config.VOLNET_N_LAYERS,
        dropout: float  = config.VOLNET_DROPOUT,
    ):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout)]
        for _ in range(n_layers - 1):
            layers += [
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ShallowVolNet(nn.Module):
    """
    2-hidden-layer MLP — direct neural analogue of the LogHAR linear model.
    Operates entirely in log-space (log HAR features → log target).
    """

    def __init__(self, input_dim: int = 6, hidden_dim: int = config.SHALLOW_HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Generic training loop ─────────────────────────────────────────────────────

def _train(
    model: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int = 64,
    verbose: bool   = True,
    label: str      = "model",
) -> None:
    opt   = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    for epoch in range(epochs):
        model.train()
        idx        = torch.randperm(len(X_tr))
        epoch_loss = 0.0

        for i in range(0, len(X_tr), batch_size):
            b = idx[i : i + batch_size]
            opt.zero_grad()
            pred = model(X_tr[b]).squeeze()
            loss = nn.MSELoss()(pred, y_tr[b].squeeze())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item()

        sched.step()
        if verbose and epoch % (epochs // 5) == 0:
            print(f"  [{label}] epoch {epoch:4d}: loss={epoch_loss / len(X_tr) * batch_size:.6f}")


# ── VolNet pipeline ───────────────────────────────────────────────────────────

def train_volnet(
    df: pd.DataFrame,
    features: list[str] = FEATURES_ADVANCED,
    verbose: bool       = True,
) -> tuple[VolNet, np.ndarray, np.ndarray, float, float]:
    """
    Train VolNet in normalised log-vol space.

    Input features: [log(realized_vol)] + market features (level, not log).
    Target        : log(realized_vol) shifted 5 days ahead.

    Returns
    -------
    model       : trained VolNet
    preds_vol   : predictions in annualized vol space
    targets_vol : targets   in annualized vol space
    r2          : R²
    ic          : Spearman IC
    """
    log_rv = np.log(df["realized_vol"].values).astype(np.float32)
    mean_rv, std_rv = log_rv.mean(), log_rv.std()
    log_rv_norm = (log_rv - mean_rv) / std_rv

    feat_vals = df[features].values.astype(np.float32)
    feat_mean, feat_std = feat_vals.mean(0), feat_vals.std(0)
    feat_norm = (feat_vals - feat_mean) / feat_std

    log_rv_t = torch.tensor(log_rv_norm).unsqueeze(-1)
    feat_t   = torch.tensor(feat_norm)

    # Align: current [log_rv, features] → log_rv 5 days ahead
    horizon = config.FORECAST_HORIZON
    X_flat  = torch.cat([log_rv_t[:-horizon], feat_t[:-horizon]], dim=-1)
    y_flat  = log_rv_t[horizon:].squeeze()

    split = int(len(X_flat) * config.TRAIN_RATIO)
    X_tr, X_te = X_flat[:split], X_flat[split:]
    y_tr, y_te = y_flat[:split], y_flat[split:]

    input_dim = 1 + len(features)
    model     = VolNet(input_dim=input_dim)

    if verbose:
        print(f"VolNet | params: {sum(p.numel() for p in model.parameters()):,}")

    _train(model, X_tr, y_tr, epochs=config.VOLNET_EPOCHS,
           lr=config.VOLNET_LR, verbose=verbose, label="VolNet")

    model.eval()
    with torch.no_grad():
        preds_log = model(X_te).squeeze().numpy()

    preds_vol   = np.exp(preds_log   * std_rv + mean_rv)
    targets_vol = np.exp(y_te.numpy() * std_rv + mean_rv)

    r2 = r2_score(targets_vol, preds_vol)
    ic, _ = spearmanr(preds_vol, targets_vol)

    if verbose:
        print(f"VolNet  R²={r2:.4f}  IC={ic:.4f}")

    return model, preds_vol, targets_vol, r2, ic


# ── ShallowVolNet pipeline ────────────────────────────────────────────────────

def train_shallow_volnet(
    df: pd.DataFrame,
    log_features: list[str] = FEATURES_LOG_FULL[:6],   # 6 log-space features
    verbose: bool           = True,
) -> tuple[ShallowVolNet, np.ndarray, np.ndarray, float, float]:
    """
    Train ShallowVolNet in full log-space.
    Features and target are both log-transformed before training.
    Jensen-correction applied when exponentiating predictions back.

    Returns
    -------
    model       : trained ShallowVolNet
    preds_vol   : predictions in annualized vol space
    targets_vol : targets   in annualized vol space
    r2          : R²
    ic          : Spearman IC
    """
    df_log = df[log_features + ["log_target", "target"]].dropna().copy()
    split  = int(len(df_log) * config.TRAIN_RATIO)
    train  = df_log.iloc[:split]
    test   = df_log.iloc[split:]

    scaler  = StandardScaler()
    X_tr_np = scaler.fit_transform(train[log_features])
    X_te_np = scaler.transform(test[log_features])

    X_tr = torch.tensor(X_tr_np, dtype=torch.float32)
    y_tr = torch.tensor(train["log_target"].values, dtype=torch.float32)
    X_te = torch.tensor(X_te_np, dtype=torch.float32)

    model = ShallowVolNet(input_dim=len(log_features))

    if verbose:
        print(f"ShallowVolNet | params: {sum(p.numel() for p in model.parameters()):,}")

    _train(model, X_tr, y_tr, epochs=config.SHALLOW_EPOCHS,
           lr=config.SHALLOW_LR, verbose=verbose, label="Shallow")

    model.eval()
    with torch.no_grad():
        preds_log = model(X_te).squeeze().numpy()

    # Jensen correction
    resid_var   = float(np.var(y_tr.numpy() - model(X_tr).detach().squeeze().numpy()))
    preds_vol   = np.exp(preds_log + 0.5 * resid_var)
    targets_vol = test["target"].values

    r2 = r2_score(targets_vol, preds_vol)
    ic, _ = spearmanr(preds_vol, targets_vol)

    if verbose:
        print(f"ShallowVolNet  R²={r2:.4f}  IC={ic:.4f}")

    return model, preds_vol, targets_vol, r2, ic
