"""
models/probabilistic.py
Gaussian Process Regressor and Random Forest for volatility forecasting.
"""

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from features.engineering import FEATURES_ADVANCED, FEATURES_RATIO


def fit_gp(
    df: pd.DataFrame,
    features: list[str]   = FEATURES_ADVANCED,
    train_cutoff: str     = config.GP_TRAIN_CUTOFF,
    n_restarts: int       = config.GP_N_RESTARTS,
    noise_level: float    = config.GP_NOISE_LEVEL,
) -> tuple:
    """
    Gaussian Process with Matérn(ν=1.5) kernel.
    Uses a date-based split so that the COVID vol spike is in the test set,
    making the uncertainty estimates more informative.

    Returns
    -------
    gp           : fitted GaussianProcessRegressor
    preds        : point predictions (posterior mean)
    std          : posterior standard deviations
    y_test       : realized vol target
    r2           : R²
    test_df      : test DataFrame with gp_pred and gp_std columns attached
    """
    train = df[df.index < train_cutoff]
    test  = df[df.index >= train_cutoff]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[features])
    X_test  = scaler.transform(test[features])

    kernel = Matern(nu=1.5) + WhiteKernel(noise_level=noise_level)
    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=n_restarts,
        normalize_y=True,
    )
    gp.fit(X_train, train["target"])
    preds, std = gp.predict(X_test, return_std=True)

    r2 = r2_score(test["target"], preds)

    test_out = test.copy()
    test_out["gp_pred"] = preds
    test_out["gp_std"]  = std

    return gp, preds, std, test["target"], r2, test_out


def fit_random_forest(
    df: pd.DataFrame,
    features: list[str]        = FEATURES_RATIO,
    target: str                = "target_ratio",
    n_estimators: int          = config.RF_N_ESTIMATORS,
    max_depth: int             = config.RF_MAX_DEPTH,
    min_samples_leaf: int      = config.RF_MIN_SAMPLES_LEAF,
    random_state: int          = config.RF_RANDOM_STATE,
) -> tuple:
    """
    Walk-forward Random Forest on regime-normalised target_ratio.
    Shallow trees (max_depth=4) and high min_samples_leaf to avoid overfitting
    on the limited financial time series.

    Returns per-window R² results DataFrame.
    """
    results = []
    window = config.WF_WINDOW_DAYS
    step   = config.WF_STEP_DAYS

    for start in range(window, len(df) - step, step):
        train = df.iloc[start - window : start]
        test  = df.iloc[start : start + step]

        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        rf.fit(train[features], train[target])
        preds = rf.predict(test[features])

        r2 = r2_score(test[target], preds)
        results.append({"date": test.index[0], "r2": r2})

    results_df = pd.DataFrame(results).set_index("date")
    return results_df
