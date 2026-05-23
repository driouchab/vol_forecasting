"""
Central configuration for vol_forecasting.
All hyperparameters and paths live here.
"""

# ── Data ──────────────────────────────────────────────────────────────────────
TICKER       = "SPY"
VIX_TICKER   = "^VIX"
VVIX_TICKER  = "^VVIX"
START_DATE   = "2010-01-01"
END_DATE     = "2024-01-01"

# ── Target ────────────────────────────────────────────────────────────────────
FORECAST_HORIZON = 5          # trading days ahead

# ── Walk-forward validation ───────────────────────────────────────────────────
WF_WINDOW_DAYS = 504          # ~2 trading years
WF_STEP_DAYS   = 21           # ~1 month

# ── Train/test split ──────────────────────────────────────────────────────────
TRAIN_RATIO = 0.80

# ── GARCH ─────────────────────────────────────────────────────────────────────
GARCH_P = 1
GARCH_Q = 1

# ── Neural SDE ────────────────────────────────────────────────────────────────
SDE_HIDDEN_DIM   = 128
SDE_FEATURE_DIM  = 4
SDE_SEQ_LEN      = 20
SDE_BATCH_SIZE   = 64
SDE_EPOCHS       = 200
SDE_LR           = 3e-4
SDE_WEIGHT_DECAY = 1e-5
SDE_N_MC         = 4           # Monte-Carlo paths per batch step
HURST_EXPONENT   = 0.134       # empirically estimated from SPY log-RV

# ── VolNet (deep feedforward) ─────────────────────────────────────────────────
VOLNET_HIDDEN_DIM = 128
VOLNET_N_LAYERS   = 4
VOLNET_DROPOUT    = 0.10
VOLNET_EPOCHS     = 200
VOLNET_LR         = 3e-4

# ── Shallow NN (log-space) ────────────────────────────────────────────────────
SHALLOW_HIDDEN_DIM = 32
SHALLOW_EPOCHS     = 300
SHALLOW_LR         = 1e-3

# ── Elastic Net ───────────────────────────────────────────────────────────────
ENET_L1_RATIOS = [0.1, 0.5, 0.9]
ENET_CV        = 5
ENET_MAX_ITER  = 10_000

# ── VRP strategy ──────────────────────────────────────────────────────────────
VRP_SIGNAL_QUANTILE       = 0.75
VRP_ROLLING_QUANTILE_DAYS = 252

# ── GP ────────────────────────────────────────────────────────────────────────
GP_N_RESTARTS     = 3
GP_NOISE_LEVEL    = 0.10
GP_TRAIN_CUTOFF   = "2019-01-01"  # date-based split to include COVID in test

# ── Random Forest ─────────────────────────────────────────────────────────────
RF_N_ESTIMATORS    = 100
RF_MAX_DEPTH       = 4
RF_MIN_SAMPLES_LEAF = 20
RF_RANDOM_STATE    = 42
