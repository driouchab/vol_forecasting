"""
models/garch_model.py
GARCH(1,1) volatility model using the arch library.
"""

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.metrics import r2_score

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def fit_garch(
    returns: pd.Series,
    test_index: pd.DatetimeIndex,
    p: int = config.GARCH_P,
    q: int = config.GARCH_Q,
) -> tuple[object, pd.Series, pd.Series, float]:
    """
    Fit GARCH(p,q) on percentage returns, extract conditional vol forecast.
    Uses a 1-day lag to avoid look-ahead bias.

    Parameters
    ----------
    returns    : log returns series (full sample, in decimal, e.g. 0.01)
    test_index : index of the test set for alignment
    p, q       : GARCH order

    Returns
    -------
    result         : arch ModelResult
    garch_test     : conditional vol predictions on the test set
    y_test_aligned : realized vol target aligned to garch_test index
    r2             : R² on the test set
    """
    returns_pct = returns * 100
    model = arch_model(returns_pct, vol="Garch", p=p, q=q)
    result = model.fit(disp="off")

    # Annualized conditional vol, lagged by 1 day
    cond_vol = result.conditional_volatility / 100 * np.sqrt(252)
    garch_forecast = pd.Series(cond_vol, index=returns_pct.index).shift(1)

    garch_test = garch_forecast.loc[test_index].dropna()
    return result, garch_test
