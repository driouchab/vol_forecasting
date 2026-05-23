"""
evaluation/metrics.py
Model evaluation utilities:
  - walk_forward_r2      : expanding/rolling walk-forward validation
  - diebold_mariano      : Diebold-Mariano predictive accuracy test
  - ic_by_horizon        : Spearman IC of VIX across forecast horizons
  - hurst_exponent       : R/S analysis estimate of H for log-RV
  - summarise_wf         : pretty-print walk-forward stats by year
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy import stats
from scipy.stats import spearmanr

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ── Walk-forward validation ───────────────────────────────────────────────────

def walk_forward_r2(
    df: pd.DataFrame,
    features: list[str],
    target: str   = "target",
    window: int   = config.WF_WINDOW_DAYS,
    step: int     = config.WF_STEP_DAYS,
) -> pd.DataFrame:
    """
    Rolling walk-forward R² for a LinearRegression model.

    At each step:
      - train on the most recent `window` days
      - predict the next `step` days
      - record the R²

    Returns a DataFrame with columns ['r2', 'year'] indexed by test-window start date.
    """
    results = []

    for start in range(window, len(df) - step, step):
        train_w = df.iloc[start - window : start]
        test_w  = df.iloc[start : start + step]

        m = LinearRegression()
        m.fit(train_w[features], train_w[target])
        preds = m.predict(test_w[features])

        r2 = r2_score(test_w[target], preds)
        results.append({"date": test_w.index[0], "r2": r2})

    out = pd.DataFrame(results).set_index("date")
    out["year"] = out.index.year
    return out


def summarise_wf(results_df: pd.DataFrame, label: str = "") -> None:
    """Print walk-forward summary statistics."""
    r = results_df["r2"]
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Walk-forward R²")
    print(f"  Mean   : {r.mean():.4f}")
    print(f"  Median : {r.median():.4f}")
    print(f"  Std    : {r.std():.4f}")
    print(f"  Min    : {r.min():.4f}")
    print(f"  Max    : {r.max():.4f}")
    print(f"  % > 0  : {(r > 0).mean():.1%}")
    print(f"  % > 0.1: {(r > 0.1).mean():.1%}")
    print()
    print("  By year:")
    print(results_df.groupby("year")["r2"].mean().round(4).to_string())
    print()


# ── Diebold-Mariano test ──────────────────────────────────────────────────────

def diebold_mariano(
    errors1: np.ndarray,
    errors2: np.ndarray,
    h: int = 1,
) -> tuple[float, float]:
    """
    Diebold-Mariano (1995) test for equal predictive accuracy.

    Uses Newey-West HAC variance with bandwidth `h` to account for
    serial correlation in overlapping forecast errors.

    H₀ : the two models have equal MSE.
    H₁ : model 1 has lower MSE (dm_stat < 0 means model 1 is better).

    Parameters
    ----------
    errors1, errors2 : forecast error arrays (actual − predicted)
    h                : forecast horizon (used for NW bandwidth)

    Returns
    -------
    dm_stat : test statistic
    p_value : two-sided p-value
    """
    d = errors1 ** 2 - errors2 ** 2
    T = len(d)
    d_mean = d.mean()

    # Newey-West covariance
    gamma = [d.var()] + [
        np.cov(d[i:], d[:-i])[0, 1] for i in range(1, h)
    ]
    nw_var = gamma[0] + 2 * sum(gamma[1:])
    nw_std = np.sqrt(max(nw_var, 1e-12) / T)

    dm_stat = d_mean / nw_std
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return float(dm_stat), float(p_value)


# ── IC by horizon ─────────────────────────────────────────────────────────────

def ic_by_horizon(
    returns: pd.Series,
    test_df: pd.DataFrame,
    signal_col: str    = "vix_lag",
    horizons: list[int] = [1, 5, 10, 20, 30],
) -> pd.DataFrame:
    """
    Spearman IC of a signal column against realized vol at multiple horizons.

    For horizon=1 we proxy realized vol by |r_{t+1}| × sqrt(252)
    (rolling(1).std() is undefined for a single observation).
    """
    rows = []
    for h in horizons:
        if h == 1:
            target_h = returns.abs().shift(-1) * np.sqrt(252)
        else:
            target_h = returns.rolling(h).std().shift(-h) * np.sqrt(252)

        target_h = target_h.reindex(test_df.index)
        valid    = target_h.dropna()
        signal   = test_df[signal_col].reindex(valid.index).dropna()
        common   = valid.index.intersection(signal.index)

        ic, pval = spearmanr(signal.loc[common], valid.loc[common])
        rows.append({"horizon": h, "IC": round(ic, 4), "p_value": round(pval, 4)})

    return pd.DataFrame(rows)


# ── Hurst exponent ────────────────────────────────────────────────────────────

def hurst_exponent(ts: np.ndarray) -> float:
    """
    Estimate the Hurst exponent via R/S (rescaled range) analysis.

    H ≈ 0.5  → standard Brownian motion (unpredictable)
    H < 0.5  → anti-persistent (mean-reverting, rough)
    H > 0.5  → persistent (trending)

    Gatheral et al. (2018) find H ≈ 0.1 for realized vol of equity indices.
    """
    lags = range(2, 100)
    tau  = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
    reg  = np.polyfit(np.log(lags), np.log(tau), 1)
    return float(reg[0])
