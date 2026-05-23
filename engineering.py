"""
features/engineering.py
Build the full feature DataFrame used by all models.
All features are properly lagged to avoid look-ahead bias.
"""

import numpy as np
import pandas as pd

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def log_returns(prices: pd.Series) -> pd.Series:
    """Log returns of a price series."""
    return np.log(prices / prices.shift(1)).dropna()


def realized_vol(returns: pd.Series, window: int, annualize: bool = True) -> pd.Series:
    """Rolling realized volatility.  annualize=True multiplies by sqrt(252)."""
    rv = returns.rolling(window).std()
    return rv * np.sqrt(252) if annualize else rv


def build_features(
    spy_close: pd.Series,
    spy_volume: pd.Series,
    vix_close: pd.Series,
    vvix_close: pd.Series,
    horizon: int = config.FORECAST_HORIZON,
) -> pd.DataFrame:
    """
    Construct the master feature DataFrame.

    Target
    ------
    target : annualized realized vol over the NEXT `horizon` trading days
             (5-day forward rolling std, shifted -horizon).

    Features (all lagged by ≥1 day — no look-ahead)
    --------
    returns         : daily log return
    realized_vol    : 5-day RV (contemporaneous, used internally)
    rolling_vol_20_lag : 20-day RV lagged 1 day
    rolling_vol_5_lag  : 5-day RV lagged 1 day
    abs_return_lag     : |r_{t-1}| × sqrt(252)
    vix_lag            : VIX_{t-1} / 100
    vvix_lag           : VVIX_{t-1} / 100
    vrp                : vix_lag − rolling_vol_20_lag  (variance risk premium proxy)
    RV_daily           : |r_{t-1}| × sqrt(252)   (HAR daily component)
    RV_weekly          : 5-day RV lagged 1 day   (HAR weekly)
    RV_monthly         : 22-day RV lagged 1 day  (HAR monthly)
    vol_5_ratio        : RV_weekly / RV_monthly
    vix_ratio          : vix_lag / rolling_vol_20_lag
    target_ratio       : target / rolling_vol_20_lag  (regime-normalised target)
    log_RV_daily/weekly/monthly : log-space HAR features
    log_vix / log_vvix          : log-space implied vol features
    log_target                  : log of target vol
    momentum_1w                 : 5-day cumulative log return (lagged)
    log_volume_diff             : first diff of log(volume) (lagged)
    """
    returns = log_returns(spy_close)

    # ── Target ────────────────────────────────────────────────────────────────
    rv_5d = returns.rolling(horizon).std() * np.sqrt(252)
    target = rv_5d.shift(-horizon)

    # ── Level features (lagged) ───────────────────────────────────────────────
    rv20_lag = returns.rolling(20).std().shift(1) * np.sqrt(252)
    rv5_lag  = returns.rolling(5).std().shift(1)  * np.sqrt(252)
    abs_ret  = returns.abs().shift(1) * np.sqrt(252)
    vix_lag  = vix_close.shift(1) / 100
    vvix_lag = vvix_close.shift(1) / 100

    # ── Derived features ──────────────────────────────────────────────────────
    vrp       = vix_lag - rv20_lag
    vol5_ratio = rv5_lag  / rv20_lag
    vix_ratio  = vix_lag  / rv20_lag

    # ── HAR components ────────────────────────────────────────────────────────
    rv_daily   = returns.abs().shift(1)               * np.sqrt(252)
    rv_weekly  = returns.rolling(5).std().shift(1)    * np.sqrt(252)
    rv_monthly = returns.rolling(22).std().shift(1)   * np.sqrt(252)

    # ── Momentum & volume ─────────────────────────────────────────────────────
    momentum_1w = returns.rolling(5).sum().shift(1)
    log_volume  = np.log(spy_volume.shift(1))
    log_vol_diff = log_volume.diff()

    df = pd.DataFrame({
        "returns":             returns,
        "realized_vol":        rv_5d,
        "rolling_vol_20_lag":  rv20_lag,
        "rolling_vol_5_lag":   rv5_lag,
        "abs_return_lag":      abs_ret,
        "vix_lag":             vix_lag,
        "vvix_lag":            vvix_lag,
        "vrp":                 vrp,
        "RV_daily":            rv_daily,
        "RV_weekly":           rv_weekly,
        "RV_monthly":          rv_monthly,
        "vol_5_ratio":         vol5_ratio,
        "vix_ratio":           vix_ratio,
        "momentum_1w":         momentum_1w,
        "log_volume_diff":     log_vol_diff,
        "target":              target,
    }).dropna()

    # ── Ratio target (regime-normalised) ─────────────────────────────────────
    df["target_ratio"] = df["target"] / df["rolling_vol_20_lag"]
    df = df[df["target_ratio"] < 10]          # remove extreme outliers

    # ── Log-space features ────────────────────────────────────────────────────
    _clip = 1e-8
    df["log_RV_daily"]   = np.log(df["RV_daily"].clip(lower=_clip))
    df["log_RV_weekly"]  = np.log(df["RV_weekly"].clip(lower=_clip))
    df["log_RV_monthly"] = np.log(df["RV_monthly"].clip(lower=_clip))
    df["log_vix"]        = np.log(df["vix_lag"].clip(lower=_clip))
    df["log_vvix"]       = np.log(df["vvix_lag"].clip(lower=_clip))
    df["log_target"]     = np.log(df["target"].clip(lower=_clip))

    df = df.dropna()
    return df


# ── Feature-set registries used by models ────────────────────────────────────

FEATURES_BASE      = ["rolling_vol_20_lag", "rolling_vol_5_lag", "abs_return_lag"]
FEATURES_VIX       = FEATURES_BASE + ["vix_lag"]
FEATURES_ADVANCED  = ["vix_lag", "rolling_vol_20_lag", "vrp", "vvix_lag"]
FEATURES_HAR       = ["RV_daily", "RV_weekly", "RV_monthly"]
FEATURES_HAR_VIX   = FEATURES_HAR + ["vix_lag"]
FEATURES_RATIO     = ["vol_5_ratio", "vix_ratio", "abs_return_lag"]
FEATURES_LOG_HAR   = ["log_RV_daily", "log_RV_weekly", "log_RV_monthly"]
FEATURES_LOG_FULL  = [
    "log_RV_daily", "log_RV_weekly", "log_RV_monthly",
    "log_vix", "log_vvix", "vrp",
    "momentum_1w", "log_volume_diff",
]
