"""
main.py
End-to-end pipeline for SPY volatility forecasting.

Run:
    python main.py [--no-neural]

Flags
-----
--no-neural  : skip Neural SDE and VolNet (fast CPU run, ~30 sec)
               omit flag to run all models including neural ones (~10 min)
"""

import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

import config
from data.loader import load_all
from features.engineering import (
    build_features, log_returns,
    FEATURES_BASE, FEATURES_VIX, FEATURES_ADVANCED,
    FEATURES_HAR, FEATURES_LOG_FULL,
)
from models.baseline import fit_linear, fit_har, fit_har_vix, fit_loghar, fit_elasticnet
from models.garch_model import fit_garch
from models.probabilistic import fit_gp, fit_random_forest
from evaluation.metrics import (
    walk_forward_r2, summarise_wf, diebold_mariano,
    ic_by_horizon, hurst_exponent,
)
from evaluation.strategy import run_vrp_strategy, vrp_return_predictor


def print_section(title: str) -> None:
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


def main(run_neural: bool = True) -> None:

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print_section("1 · Loading data")
    spy_close, spy_volume, vix_close, vvix_close = load_all()
    returns = log_returns(spy_close)
    print(f"SPY: {spy_close.index[0].date()} → {spy_close.index[-1].date()}  ({len(spy_close):,} days)")

    # ── 2. Feature engineering ────────────────────────────────────────────────
    print_section("2 · Building features")
    df = build_features(spy_close, spy_volume, vix_close, vvix_close)
    print(f"Feature matrix: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(df[["rolling_vol_20_lag", "vix_lag", "vrp", "target"]].describe().round(4))

    split = int(len(df) * config.TRAIN_RATIO)
    train, test = df.iloc[:split], df.iloc[split:]
    print(f"Train: {train.index[0].date()} → {train.index[-1].date()}  ({len(train):,} days)")
    print(f"Test : {test.index[0].date()} → {test.index[-1].date()}   ({len(test):,} days)")

    # ── 3. Hurst exponent ─────────────────────────────────────────────────────
    print_section("3 · Roughness of realized vol")
    log_rv = np.log(df["realized_vol"].dropna().values)
    H = hurst_exponent(log_rv)
    print(f"Hurst exponent (R/S):  H = {H:.4f}")
    print("  H < 0.5 → rough/anti-persistent (consistent with Gatheral et al. 2018)")

    # ── 4. Baseline linear models ─────────────────────────────────────────────
    print_section("4 · Baseline linear models")
    scores = {}

    _, _, _, r2 = fit_linear(df, FEATURES_BASE)
    scores["Linear (rolling vols)"] = r2
    print(f"Linear (rolling vols)          R² = {r2:.4f}")

    _, _, _, r2 = fit_linear(df, FEATURES_VIX)
    scores["Linear + VIX"] = r2
    print(f"Linear + VIX                   R² = {r2:.4f}")

    _, _, _, r2 = fit_har(df)
    scores["HAR"] = r2
    print(f"HAR                            R² = {r2:.4f}")

    _, _, _, r2 = fit_har_vix(df)
    scores["HAR + VIX"] = r2
    print(f"HAR + VIX                      R² = {r2:.4f}")

    _, preds_adv, y_test_adv, r2 = fit_linear(df, FEATURES_ADVANCED)
    scores["Advanced linear"] = r2
    print(f"Advanced linear (VIX,RV,VRP,VVIX) R² = {r2:.4f}")

    _, _, _, r2, ic = fit_loghar(df)
    scores["LogHAR"] = r2
    print(f"LogHAR                         R² = {r2:.4f}  IC = {ic:.4f}")

    # ── 5. Elastic Net ────────────────────────────────────────────────────────
    print_section("5 · Elastic Net (log features + AR correction)")
    _, preds_enet, y_test_enet, r2, ic, coefs = fit_elasticnet(df)
    scores["ElasticNet (LogHAR)"] = r2
    print(f"ElasticNet (LogHAR)            R² = {r2:.4f}  IC = {ic:.4f}")
    print("Feature coefficients (sorted):")
    print(coefs.sort_values().to_string())

    # ── 6. GARCH ──────────────────────────────────────────────────────────────
    print_section("6 · GARCH(1,1)")
    garch_result, garch_test = fit_garch(returns, test.index)
    common  = test.index.intersection(garch_test.index)
    r2_garch = r2_score(
        df.loc[common, "target"],
        garch_test.loc[common],
    )
    scores["GARCH(1,1)"] = r2_garch
    print(f"GARCH(1,1)                     R² = {r2_garch:.4f}")

    # ── 7. Walk-forward validation ────────────────────────────────────────────
    print_section("7 · Walk-forward validation (LinearRegression)")
    wf_results = walk_forward_r2(df, FEATURES_ADVANCED)
    summarise_wf(wf_results, label="Advanced linear")

    # ── 8. Diebold-Mariano test ───────────────────────────────────────────────
    print_section("8 · Diebold-Mariano: Advanced linear vs GARCH")
    adv_model, preds_adv_dm, _, _ = fit_linear(df, FEATURES_ADVANCED)
    common_dm = test.index.intersection(garch_test.index)
    errors_adv  = (df.loc[common_dm, "target"].values
                   - adv_model.predict(df.loc[common_dm, FEATURES_ADVANCED]))
    errors_garch = (df.loc[common_dm, "target"].values
                    - garch_test.loc[common_dm].values)

    dm_stat, p_val = diebold_mariano(errors_adv, errors_garch, h=5)
    print(f"DM statistic : {dm_stat:.4f}")
    print(f"p-value      : {p_val:.4f}")
    verdict = "significantly better" if p_val < 0.05 and dm_stat < 0 else "not significantly better"
    print(f"Advanced linear is {verdict} than GARCH at 5%")

    # ── 9. IC by forecast horizon ─────────────────────────────────────────────
    print_section("9 · VIX IC by forecast horizon")
    ic_df = ic_by_horizon(returns, test)
    print(ic_df.to_string(index=False))

    # ── 10. Gaussian Process ──────────────────────────────────────────────────
    print_section("10 · Gaussian Process Regressor")
    gp, preds_gp, std_gp, y_test_gp, r2_gp, test_gp_df = fit_gp(df)
    scores["GP (Matérn)"] = r2_gp
    print(f"GP R²                          R² = {r2_gp:.4f}")
    print(f"Optimised kernel : {gp.kernel_}")

    covid = test_gp_df["2020-01-01":"2021-01-01"]
    calm  = test_gp_df["2022-01-01":"2023-01-01"]
    if len(covid) and len(calm):
        print(f"Posterior std — COVID period : {covid['gp_std'].mean():.4f}")
        print(f"Posterior std — Calm period  : {calm['gp_std'].mean():.4f}")

    # ── 11. Random Forest ─────────────────────────────────────────────────────
    print_section("11 · Random Forest (regime-normalised target)")
    rf_results = fit_random_forest(df)
    print(f"Walk-forward mean R² (target_ratio) : {rf_results['r2'].mean():.4f}")
    print(f"Walk-forward median R²              : {rf_results['r2'].median():.4f}")

    # ── 12. Neural models ─────────────────────────────────────────────────────
    if run_neural:
        from models.neural_sde import train_sde
        from models.vol_net import train_volnet, train_shallow_volnet

        print_section("12a · Neural SDE (rough vol, H=0.134)")
        _, preds_sde, targets_sde, r2_sde, ic_sde = train_sde(df)
        scores["Neural SDE (fBm)"] = r2_sde
        print(f"Neural SDE R² = {r2_sde:.4f}  IC = {ic_sde:.4f}")

        print_section("12b · VolNet (deep MLP)")
        _, preds_vn, targets_vn, r2_vn, ic_vn = train_volnet(df)
        scores["VolNet"] = r2_vn
        print(f"VolNet         R² = {r2_vn:.4f}  IC = {ic_vn:.4f}")

        print_section("12c · ShallowVolNet (log-space 2-layer MLP)")
        _, preds_svn, targets_svn, r2_svn, ic_svn = train_shallow_volnet(df)
        scores["ShallowVolNet"] = r2_svn
        print(f"ShallowVolNet  R² = {r2_svn:.4f}  IC = {ic_svn:.4f}")

    # ── 13. VRP strategy ──────────────────────────────────────────────────────
    print_section("13 · VRP volatility-selling strategy")
    strat = run_vrp_strategy(df)
    print(f"Timed VRP Sharpe          : {strat['sharpe']:.4f}")
    print(f"Always-short-vol Sharpe   : {strat['sharpe_always']:.4f}")
    print(f"Hit rate (signal-on days) : {strat['hit_rate']:.2%}")
    print(f"Fraction of days active   : {strat['pct_active']:.2%}")

    vrp_ret = vrp_return_predictor(df, returns)
    print(f"\nVRP → 30d SPY return IC    : {vrp_ret['ic']:.4f}  (p={vrp_ret['pval']:.3f})")
    print(f"VRP return strategy Sharpe : {vrp_ret['sharpe']:.4f}")

    # ── 14. Model comparison ──────────────────────────────────────────────────
    print_section("14 · Full model comparison")
    comparison = pd.Series(scores).sort_values(ascending=False)
    for name, r2 in comparison.items():
        bar = "█" * int(max(r2, 0) * 40)
        print(f"  {name:<35} R²={r2:+.4f}  {bar}")

    print(f"\n{'═'*60}\nDone.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-neural",
        action="store_true",
        help="Skip neural models (Neural SDE, VolNet) for a fast run",
    )
    args = parser.parse_args()
    main(run_neural=not args.no_neural)
