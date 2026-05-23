"""
evaluation/strategy.py
Variance Risk Premium (VRP) volatility-selling strategy.

The VRP is defined as:
    VRP_t = VIX_{t-1} − RV_{t-1,20d}   (implied minus realized vol)

The strategy takes a long position in the VRP (i.e. short realized vol)
when the VRP exceeds its expanding historical 75th percentile.

P&L proxy:
    pnl_t = VIX_{t-1} − RV_{t,5d}    (what you collected minus what you paid)

The demeaned version strips out the unconditional vol risk premium so
performance reflects timing skill, not the structural short-vol carry.

References
----------
Bollerslev, Tauchen & Zhou (2009) — VRP as a predictor of equity returns.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def run_vrp_strategy(
    df: pd.DataFrame,
    signal_quantile: float       = config.VRP_SIGNAL_QUANTILE,
    rolling_quantile_days: int   = config.VRP_ROLLING_QUANTILE_DAYS,
) -> dict:
    """
    Backtest the VRP timing strategy.

    Parameters
    ----------
    df                   : feature DataFrame (must contain vix_lag,
                           rolling_vol_20_lag, vrp, target columns)
    signal_quantile      : quantile threshold for signal activation
    rolling_quantile_days: minimum history before threshold is computed

    Returns
    -------
    dict with keys:
      results        : DataFrame with signal, pnl columns
      sharpe         : annualised Sharpe of the timed strategy
      sharpe_always  : annualised Sharpe of always-short-vol benchmark
      hit_rate       : fraction of signal-on days with positive pnl
      pct_active     : fraction of days signal is on
    """
    df = df.copy()

    # Expanding-window threshold — no look-ahead
    threshold = df["vrp"].expanding(min_periods=rolling_quantile_days).quantile(signal_quantile)

    # Raw PnL: collected implied − paid realized
    df["vrp_pnl"] = df["vix_lag"] - df["target"]

    # Demeaned PnL — isolates timing skill from structural carry
    df["vrp_pnl_demeaned"] = df["vrp_pnl"] - df["vrp_pnl"].expanding().mean()

    # Signal: 1 when VRP is unusually high, 0 otherwise
    df["signal"] = (df["vrp"] > threshold).astype(int)

    # Strategy PnL — signal lagged by 1 to avoid look-ahead
    df["strategy_pnl"] = df["signal"].shift(1) * df["vrp_pnl_demeaned"]
    df = df.dropna(subset=["strategy_pnl"])

    sharpe = (
        df["strategy_pnl"].mean() / df["strategy_pnl"].std() * np.sqrt(252)
    )
    sharpe_always = (
        df["vrp_pnl"].mean() / df["vrp_pnl"].std() * np.sqrt(252)
    )

    active_days = df[df["signal"] == 1]
    hit_rate    = (active_days["vrp_pnl"] > 0).mean() if len(active_days) > 0 else np.nan

    return {
        "results":       df[["vrp", "signal", "vrp_pnl", "strategy_pnl"]],
        "sharpe":        round(float(sharpe), 4),
        "sharpe_always": round(float(sharpe_always), 4),
        "hit_rate":      round(float(hit_rate), 4),
        "pct_active":    round(float(df["signal"].mean()), 4),
    }


def vrp_return_predictor(
    df: pd.DataFrame,
    returns: pd.Series,
    horizon: int = 30,
) -> dict:
    """
    Test whether VRP predicts future SPY returns (Bollerslev et al. 2009).

    Builds a long/short signal: long SPY when VRP is in the top quartile,
    short otherwise.  Uses a train/test split to avoid in-sample bias.

    Returns
    -------
    dict with IC, p-value, and strategy Sharpe.
    """
    df = df.copy()
    df["future_return"] = returns.rolling(horizon).sum().shift(-horizon)
    df = df.dropna(subset=["vrp", "future_return"])

    split = int(len(df) * config.TRAIN_RATIO)
    train, test = df.iloc[:split], df.iloc[split:]

    ic, pval = spearmanr(test["vrp"], test["future_return"])

    threshold = train["vrp"].quantile(0.75)
    signal    = (test["vrp"] > threshold).astype(int) * 2 - 1   # ±1
    strat_ret = signal.shift(1) * test["future_return"] / horizon
    strat_ret = strat_ret.dropna()

    sharpe = strat_ret.mean() / strat_ret.std() * np.sqrt(252)

    return {
        "ic":     round(float(ic), 4),
        "pval":   round(float(pval), 4),
        "sharpe": round(float(sharpe), 4),
    }
