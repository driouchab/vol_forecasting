"""
models/baseline.py
Linear, HAR, LogHAR, and Elastic-Net volatility models.
All return (predictions, r2) tuples for easy comparison.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from features.engineering import (
    FEATURES_BASE, FEATURES_VIX, FEATURES_ADVANCED,
    FEATURES_HAR, FEATURES_HAR_VIX, FEATURES_LOG_HAR, FEATURES_LOG_FULL,
)


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/test split."""
    n = int(len(df) * config.TRAIN_RATIO)
    return df.iloc[:n], df.iloc[n:]


# ── 1. Simple linear regression ───────────────────────────────────────────────

def fit_linear(df: pd.DataFrame, features: list[str], target: str = "target"):
    train, test = _split(df)
    model = LinearRegression()
    model.fit(train[features], train[target])
    preds = model.predict(test[features])
    r2 = r2_score(test[target], preds)
    return model, preds, test[target], r2


# ── 2. HAR model ──────────────────────────────────────────────────────────────

def fit_har(df: pd.DataFrame):
    """HAR model (Corsi, 2009): RV_daily + RV_weekly + RV_monthly."""
    return fit_linear(df, FEATURES_HAR)


def fit_har_vix(df: pd.DataFrame):
    """HAR + VIX."""
    return fit_linear(df, FEATURES_HAR_VIX)


# ── 3. LogHAR ─────────────────────────────────────────────────────────────────

def fit_loghar(df: pd.DataFrame, log_features: list[str] = FEATURES_LOG_HAR):
    """
    Predict log(RV) with linear regression, exponentiate back to vol space.
    Applies Jensen-correction: exp(pred + 0.5 * sigma_eps^2).
    """
    train, test = _split(df)

    model = LinearRegression()
    model.fit(train[log_features], train["log_target"])
    preds_log = model.predict(test[log_features])

    resid_var = np.var(train["log_target"].values - model.predict(train[log_features]))
    preds = np.exp(preds_log + 0.5 * resid_var)

    r2 = r2_score(test["target"], preds)
    ic, pval = spearmanr(preds, test["target"])
    return model, preds, test["target"], r2, ic


# ── 4. Elastic Net on log features ───────────────────────────────────────────

def fit_elasticnet(
    df: pd.DataFrame,
    log_features: list[str] = FEATURES_LOG_FULL,
    l1_ratios: list[float]  = config.ENET_L1_RATIOS,
    cv: int                 = config.ENET_CV,
) -> tuple:
    """
    ElasticNetCV on log-space features predicting log(RV).
    Jensen-corrected back to vol space.
    Also adds a lagged-residual AR correction term.
    """
    # ── Step 1: initial fit ──────────────────────────────────────────────────
    df = df[log_features + ["log_target", "target"]].dropna().copy()
    train, test = _split(df)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train[log_features])
    X_full = scaler.transform(df[log_features])

    enet_init = ElasticNetCV(l1_ratio=l1_ratios, cv=cv, max_iter=config.ENET_MAX_ITER)
    enet_init.fit(X_tr, train["log_target"])

    # ── Step 2: lagged residual ───────────────────────────────────────────────
    full_preds_log = enet_init.predict(X_full)
    df["lagged_resid"] = (df["log_target"].values - full_preds_log)
    df["lagged_resid"] = df["lagged_resid"].shift(1)

    features_ar = log_features + ["lagged_resid"]
    df_clean = df.dropna(subset=features_ar + ["log_target", "target"])
    train2, test2 = _split(df_clean)

    scaler2 = StandardScaler()
    X_tr2 = scaler2.fit_transform(train2[features_ar])
    X_te2 = scaler2.transform(test2[features_ar])

    # ── Step 3: final model ───────────────────────────────────────────────────
    enet = ElasticNetCV(l1_ratio=l1_ratios, cv=cv, max_iter=config.ENET_MAX_ITER)
    enet.fit(X_tr2, train2["log_target"])
    preds_log_ar = enet.predict(X_te2)

    resid_var = np.var(train2["log_target"].values - enet.predict(X_tr2))
    preds = np.exp(preds_log_ar + 0.5 * resid_var)

    r2 = r2_score(test2["target"], preds)
    ic, _ = spearmanr(preds, test2["target"])
    coefs = pd.Series(enet.coef_, index=features_ar)
    return enet, preds, test2["target"], r2, ic, coefs
