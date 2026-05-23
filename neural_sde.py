"""
models/neural_sde.py
Neural SDE with fractional Brownian motion noise for volatility forecasting.

Architecture
------------
The log-volatility process is modelled as:
    d log σ = [−κ(log σ − θ(X)) + f_corr(log σ, X)] dt + g(log σ, X) dW^H

where:
  - κ          : learnable mean-reversion speed
  - θ(X)       : learnable long-run mean (depends on macro features X)
  - f_corr     : neural correction to the mean-reversion term
  - g          : neural diffusion (Softplus-constrained positive)
  - dW^H       : fractional Brownian increment with Hurst H ≈ 0.134
                 (rough volatility, consistent with Gatheral et al. 2018)

Training uses the Milstein discretisation scheme with Monte-Carlo averaging.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from features.engineering import FEATURES_ADVANCED


# ── fBm noise sampler ─────────────────────────────────────────────────────────

class FBMNoise:
    """
    Exact fractional Brownian motion increment sampler.
    Covariance matrix built via the Cholesky decomposition — exact but O(T^2).
    Precomputed once at init, reused for all training batches.

    Parameters
    ----------
    seq_len : length of the path
    H       : Hurst exponent (0.5 = standard BM; < 0.5 = rough/anti-persistent)
    """

    def __init__(self, seq_len: int, H: float):
        self.H       = H
        self.seq_len = seq_len
        self.L       = self._build_cholesky(seq_len, H)

    def _build_cholesky(self, seq_len: int, H: float) -> torch.Tensor:
        i  = torch.arange(seq_len, dtype=torch.float64)
        j  = torch.arange(seq_len, dtype=torch.float64)
        ii, jj = torch.meshgrid(i, j, indexing="ij")

        C = 0.5 * (
            torch.abs(ii - jj + 1) ** (2 * H)
            + torch.abs(ii - jj - 1) ** (2 * H)
            - 2 * torch.abs(ii - jj) ** (2 * H)
        )
        C = C + 1e-6 * torch.eye(seq_len, dtype=torch.float64)
        return torch.linalg.cholesky(C).float()

    def sample(self, batch_size: int) -> torch.Tensor:
        """Return (batch_size, seq_len) fBm increments."""
        z = torch.randn(self.seq_len, batch_size)
        return (self.L @ z).T


# ── Network building blocks ───────────────────────────────────────────────────

class FeedForward(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, n_layers: int):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Neural SDE ────────────────────────────────────────────────────────────────

class NeuralSDE(nn.Module):
    """
    Conditional Neural SDE for log volatility.

    Parameters
    ----------
    hidden_dim   : width of all sub-networks
    feature_dim  : number of external conditioning features (VIX, VRP, …)
    """

    def __init__(
        self,
        hidden_dim: int  = config.SDE_HIDDEN_DIM,
        feature_dim: int = config.SDE_FEATURE_DIM,
    ):
        super().__init__()

        self.feature_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Mean-reversion speed κ > 0
        self.log_kappa = nn.Parameter(torch.tensor(0.0))

        # Long-run mean θ(X)
        self.theta_net = FeedForward(hidden_dim, 1, hidden_dim, 2)

        # Neural correction to drift
        self.drift_correction = FeedForward(1 + hidden_dim, 1, hidden_dim, 4)

        # Diffusion coefficient g(σ, X) > 0
        self.diffusion_net = nn.Sequential(
            FeedForward(1 + hidden_dim, 1, hidden_dim, 3),
            nn.Softplus(),
        )

        self.current_features: torch.Tensor | None = None

    def set_features(self, features: torch.Tensor) -> None:
        self.current_features = features

    def _encode(self) -> torch.Tensor:
        assert self.current_features is not None, "Call set_features() before forward."
        return self.feature_encoder(self.current_features)

    def drift(self, y: torch.Tensor) -> torch.Tensor:
        """f(y, X) = mean-reversion + neural correction."""
        enc  = self._encode()
        kappa = torch.exp(self.log_kappa)
        theta = self.theta_net(enc)
        mr    = -kappa * (y - theta)
        corr  = self.drift_correction(torch.cat([y, enc], dim=-1))
        return mr + corr

    def diffusion(self, y: torch.Tensor) -> torch.Tensor:
        """g(y, X) > 0."""
        enc = self._encode()
        return self.diffusion_net(torch.cat([y, enc], dim=-1))


# ── Milstein step with fBm noise ─────────────────────────────────────────────

def milstein_step(
    model: NeuralSDE,
    x_t: torch.Tensor,
    feat: torch.Tensor,
    dW: torch.Tensor,
    dt: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    One step of the Milstein scheme:
        x_{t+1} = x_t + f·dt + g·dW + ½g·g'·(dW²−dt)

    The g' derivative is approximated by a finite difference.
    """
    model.set_features(feat)
    drift     = model.drift(x_t)
    diffusion = model.diffusion(x_t)
    g_prime   = (model.diffusion(x_t + eps) - diffusion) / eps

    return (
        x_t
        + drift * dt
        + diffusion * dW
        + 0.5 * diffusion * g_prime * (dW ** 2 - dt)
    )


# ── Sequence dataset construction ─────────────────────────────────────────────

def build_sequences(
    log_rv: torch.Tensor,
    features: torch.Tensor,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sliding window sequences.

    Returns
    -------
    X        : (N, seq_len, 1)   input paths
    y_true   : (N, seq_len, 1)   target paths (shifted by 1)
    feat_seq : (N, seq_len, F)   feature context
    """
    X, y, feat = [], [], []
    for i in range(len(log_rv) - seq_len):
        X.append(log_rv[i : i + seq_len])
        y.append(log_rv[i + 1 : i + seq_len + 1])
        feat.append(features[i : i + seq_len])
    return torch.stack(X), torch.stack(y), torch.stack(feat)


# ── Training ──────────────────────────────────────────────────────────────────

def train_epoch(
    model: NeuralSDE,
    fbm: FBMNoise,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    feat_train: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    batch_size: int  = config.SDE_BATCH_SIZE,
    seq_len: int     = config.SDE_SEQ_LEN,
    n_mc: int        = config.SDE_N_MC,
) -> float:
    model.train()
    idx = torch.randperm(len(X_train))

    # Exponential step weights: later timesteps count more
    step_weights = torch.exp(torch.linspace(-1, 0, seq_len - 1))
    step_weights = step_weights / step_weights.sum()

    epoch_loss = 0.0
    n_batches  = 0

    for i in range(0, len(X_train), batch_size):
        batch_idx  = idx[i : i + batch_size]
        x_batch    = X_train[batch_idx]
        y_batch    = y_train[batch_idx]
        feat_batch = feat_train[batch_idx]
        bs         = x_batch.shape[0]

        optimizer.zero_grad()
        total_loss = torch.tensor(0.0)

        for _ in range(n_mc):
            fbm_path = fbm.sample(bs)          # (bs, seq_len)
            x_t      = x_batch[:, 0, :]
            step_losses = []

            for t in range(seq_len - 1):
                dW     = fbm_path[:, t].unsqueeze(-1)
                x_next = milstein_step(model, x_t, feat_batch[:, t, :], dW)
                step_losses.append(
                    ((x_next - y_batch[:, t + 1, :]) ** 2).mean() * step_weights[t]
                )
                x_t = x_next

            total_loss = total_loss + sum(step_losses)

        loss = total_loss / n_mc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        epoch_loss += loss.item()
        n_batches  += 1

    return epoch_loss / n_batches


def train_sde(
    df: pd.DataFrame,
    features: list[str] = FEATURES_ADVANCED,
    verbose: bool       = True,
) -> tuple[NeuralSDE, np.ndarray, np.ndarray, float, float]:
    """
    Full training pipeline.

    Returns
    -------
    model         : trained NeuralSDE
    preds_vol     : predictions in annualized vol space
    targets_vol   : targets   in annualized vol space
    r2            : R²
    ic            : Spearman IC
    """
    # ── Normalise ─────────────────────────────────────────────────────────────
    log_rv = np.log(df["realized_vol"].values).astype(np.float32)
    mean_rv, std_rv = log_rv.mean(), log_rv.std()
    log_rv_norm = (log_rv - mean_rv) / std_rv

    feat_vals = df[features].values.astype(np.float32)
    feat_mean, feat_std = feat_vals.mean(0), feat_vals.std(0)
    feat_norm = (feat_vals - feat_mean) / feat_std

    log_rv_t  = torch.tensor(log_rv_norm).unsqueeze(-1)
    feat_t    = torch.tensor(feat_norm)

    # ── Sequences ─────────────────────────────────────────────────────────────
    seq_len = config.SDE_SEQ_LEN
    X, y_true, feat_seq = build_sequences(log_rv_t, feat_t, seq_len)

    split = int(len(X) * config.TRAIN_RATIO)
    X_tr, X_te         = X[:split],        X[split:]
    y_tr, y_te         = y_true[:split],   y_true[split:]
    feat_tr, feat_te   = feat_seq[:split], feat_seq[split:]

    # ── Model ─────────────────────────────────────────────────────────────────
    model   = NeuralSDE(hidden_dim=config.SDE_HIDDEN_DIM, feature_dim=len(features))
    fbm     = FBMNoise(seq_len=seq_len, H=config.HURST_EXPONENT)
    opt     = Adam(model.parameters(), lr=config.SDE_LR, weight_decay=config.SDE_WEIGHT_DECAY)
    sched   = CosineAnnealingLR(opt, T_max=config.SDE_EPOCHS, eta_min=1e-5)

    if verbose:
        print(f"Neural SDE | params: {sum(p.numel() for p in model.parameters()):,}"
              f" | H={config.HURST_EXPONENT}")

    for epoch in range(config.SDE_EPOCHS):
        loss = train_epoch(
            model, fbm, X_tr, y_tr, feat_tr, opt,
            batch_size=config.SDE_BATCH_SIZE, seq_len=seq_len,
        )
        sched.step()
        if verbose and epoch % 20 == 0:
            print(f"  epoch {epoch:3d}: loss={loss:.6f}  lr={opt.param_groups[0]['lr']:.2e}")

    # ── Evaluate (mean prediction — no noise at test time) ────────────────────
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for i in range(0, len(X_te), config.SDE_BATCH_SIZE):
            xb  = X_te[i : i + config.SDE_BATCH_SIZE]
            yb  = y_te[i : i + config.SDE_BATCH_SIZE]
            fb  = feat_te[i : i + config.SDE_BATCH_SIZE]
            x_t = xb[:, 0, :]

            for t in range(seq_len - 1):
                model.set_features(fb[:, t, :])
                x_t = x_t + model.drift(x_t) * 1.0   # no stochastic term

            all_preds.extend(x_t.squeeze().numpy())
            all_targets.extend(yb[:, -1, :].squeeze().numpy())

    preds_vol   = np.exp(np.array(all_preds)   * std_rv + mean_rv)
    targets_vol = np.exp(np.array(all_targets) * std_rv + mean_rv)

    r2 = r2_score(targets_vol, preds_vol)
    ic, _ = spearmanr(preds_vol, targets_vol)

    if verbose:
        print(f"\nNeural SDE R²={r2:.4f}  IC={ic:.4f}")

    return model, preds_vol, targets_vol, r2, ic
