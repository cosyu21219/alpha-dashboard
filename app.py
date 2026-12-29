"""Streamlit Core-Satellite US Stock & ETF Alpha Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_loader import fetch_adjusted_close
from metrics import compute_drawdown, compute_portfolio_series, compute_risk_metrics
from portfolio_config import (
    BENCHMARK_TICKER,
    DEFAULT_CAPITAL_HKD,
    DEFAULT_HKD_PER_USD,
    DEFAULT_HOLDINGS,
    RISK_FREE_RATE_ANNUAL,
)

st.set_page_config(
    page_title="US Stock & ETF Alpha Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 US Stock & ETF Alpha Dashboard (Core-Satellite)")
st.caption("Prototype using yfinance data • HKD 1.5M Core-Satellite starter allocation")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Portfolio Settings")
    capital_hkd = st.number_input(
        "Initial Capital (HKD)",
        min_value=10_000.0,
        value=DEFAULT_CAPITAL_HKD,
        step=50_000.0,
        format="%.0f",
    )
    hkd_per_usd = st.number_input(
        "HKD / USD Rate",
        min_value=7.0,
        max_value=8.5,
        value=DEFAULT_HKD_PER_USD,
        step=0.01,
        format="%.2f",
    )
    capital_usd = capital_hkd / hkd_per_usd
    st.metric("Capital (USD)", f"${capital_usd:,.0f}")

    lookback = st.selectbox("Backtest Lookback", ["6mo", "1y", "2y", "5y"], index=2)
    rf_rate = st.slider(
        "Risk-Free Rate (Annual %)",
        min_value=0.0,
        max_value=7.0,
        value=RISK_FREE_RATE_ANNUAL * 100,
        step=0.25,
    ) / 100.0

# --- Holdings & Weights ---
holdings_df = pd.DataFrame(DEFAULT_HOLDINGS)
holdings_df["Allocation (USD)"] = holdings_df["target_weight"] * capital_usd
holdings_df["Allocation (HKD)"] = holdings_df["target_weight"] * capital_hkd

weights_map = dict(zip(holdings_df["ticker"], holdings_df["target_weight"]))
all_tickers = list(weights_map.keys()) + [BENCHMARK_TICKER]

with st.spinner("Fetching market data from Yahoo Finance..."):
    prices = fetch_adjusted_close(all_tickers, period=lookback)

if prices.empty or BENCHMARK_TICKER not in prices.columns:
    st.error("Could not load market data. Please check your internet connection or try again.")
    st.stop()

port_index = compute_portfolio_series(prices, weights_map)
bench_index = prices[BENCHMARK_TICKER] / prices[BENCHMARK_TICKER].dropna().iloc[0]
metrics = compute_risk_metrics(port_index, bench_index, risk_free_annual=rf_rate)

# --- KPI Row ---
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Portfolio Return", f"{metrics.get('port_total_return', 0):.1%}")
col2.metric(f"Benchmark ({BENCHMARK_TICKER})", f"{metrics.get('bench_total_return', 0):.1%}")
col3.metric("Annualized Alpha", f"{metrics.get('alpha', 0):.2%}")
col4.metric("Sharpe Ratio", f"{metrics.get('sharpe', 0):.2f}")
col5.metric("Max Drawdown", f"{metrics.get('max_drawdown', 0):.1%}")

# --- Charts ---
chart_left, chart_right = st.columns([2, 1])

with chart_left:
    st.subheader(f"Cumulative Performance vs. {BENCHMARK_TICKER}")
    perf_df = pd.DataFrame(
        {
            "Portfolio": (port_index - 1.0) * 100,
            BENCHMARK_TICKER: (bench_index - 1.0) * 100,
        }
    ).dropna()
    fig_perf = px.line(
        perf_df,
        labels={"value": "Return (%)", "index": "Date", "variable": ""},
    )
    fig_perf.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_perf, use_container_width=True)

with chart_right:
    st.subheader("Sleeve Allocation")
    sleeve_df = holdings_df.groupby("sleeve", as_index=False)["target_weight"].sum()
    fig_pie = px.pie(
        sleeve_df,
        names="sleeve",
        values="target_weight",
        hole=0.45,
    )
    fig_pie.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_pie, use_container_width=True)

# --- Drawdown Chart ---
st.subheader("Drawdown Profile")
dd_df = pd.DataFrame(
    {
        "Portfolio": compute_drawdown(port_index) * 100,
        BENCHMARK_TICKER: compute_drawdown(bench_index) * 100,
    }
).dropna()
fig_dd = go.Figure()
fig_dd.add_trace(go.Scatter(x=dd_df.index, y=dd_df["Portfolio"], name="Portfolio", fill="tozeroy"))
fig_dd.add_trace(go.Scatter(x=dd_df.index, y=dd_df[BENCHMARK_TICKER], name=BENCHMARK_TICKER))
fig_dd.update_layout(
    height=240,
    yaxis_title="Drawdown (%)",
    margin=dict(l=10, r=10, t=10, b=10),
)
st.plotly_chart(fig_dd, use_container_width=True)

# --- Holdings Table ---
st.subheader("Target Core-Satellite Holdings")
display_df = holdings_df.copy()
display_df["Target Weight"] = (display_df["target_weight"] * 100).map("{:.1f}%".format)
display_df["Allocation (USD)"] = display_df["Allocation (USD)"].map("${:,.0f}".format)
display_df["Allocation (HKD)"] = display_df["Allocation (HKD)"].map("HK${:,.0f}".format)
st.dataframe(
    display_df[["ticker", "name", "sleeve", "Target Weight", "Allocation (USD)", "Allocation (HKD)"]],
    use_container_width=True,
    hide_index=True,
)
