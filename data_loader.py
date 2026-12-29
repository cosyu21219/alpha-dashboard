"""Market data loader using yfinance with Streamlit caching."""

from __future__ import annotations

import pandas as pd
import streamlit as st
import yfinance as yf


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_adjusted_close(tickers: list[str], period: str = "2y") -> pd.DataFrame:
    """Fetch adjusted close prices for a list of tickers."""
    unique_tickers = sorted(set(tickers))
    raw = yf.download(
        tickers=unique_tickers,
        period=period,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = unique_tickers

    return prices.dropna(how="all")
