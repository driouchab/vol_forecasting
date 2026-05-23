"""
data/loader.py
Download and cache market data from Yahoo Finance.
"""

import numpy as np
import pandas as pd
import yfinance as yf

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def download_prices(ticker: str, start: str, end: str) -> pd.Series:
    """Download adjusted close prices and return a squeezed Series."""
    raw = yf.download(ticker, start=start, end=end, progress=False)
    return raw["Close"].squeeze()


def load_all(
    ticker: str       = config.TICKER,
    vix_ticker: str   = config.VIX_TICKER,
    vvix_ticker: str  = config.VVIX_TICKER,
    start: str        = config.START_DATE,
    end: str          = config.END_DATE,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Download SPY, VIX, VVIX and SPY volume.

    Returns
    -------
    spy_close   : pd.Series  adjusted close prices
    spy_volume  : pd.Series  daily volume
    vix_close   : pd.Series  VIX index
    vvix_close  : pd.Series  VVIX index
    """
    spy_raw  = yf.download(ticker,      start=start, end=end, progress=False)
    vix_raw  = yf.download(vix_ticker,  start=start, end=end, progress=False)
    vvix_raw = yf.download(vvix_ticker, start=start, end=end, progress=False)

    spy_close  = spy_raw["Close"].squeeze()
    spy_volume = spy_raw["Volume"].squeeze()
    vix_close  = vix_raw["Close"].squeeze()
    vvix_close = vvix_raw["Close"].squeeze()

    return spy_close, spy_volume, vix_close, vvix_close
