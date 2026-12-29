"""Streamlit Core-Satellite US Stock & ETF Alpha Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents import ExecutionAgent
from backtest import generate_current_signals, run_rotation_backtest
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

st.divider()
st.header("⚡ Active Alpha Backtest & Signals")
st.caption("Dual-Momentum + Trend-Filter: buys top-N momentum assets above their SMA; rotates to Cash (SGOV) when trend breaks.")

p1, p2, p3, p4, p5 = st.columns(5)
mom_win = p1.slider("Momentum (days)", 21, 252, 126, step=21)
sma_win = p2.slider("Trend SMA (days)", 50, 250, 200, step=25)
top_n = p3.slider("Top N Holdings", 1, 5, 3)
rebal_label = p4.selectbox("Rebalance", ["Monthly", "Weekly"], index=0)
cost_bps = p5.number_input("Cost (bps)", 0.0, 50.0, 5.0, step=1.0)

rebal_freq = "ME" if rebal_label == "Monthly" else "W-FRI"
universe = [h["ticker"] for h in DEFAULT_HOLDINGS if h["sleeve"] != "Cash"]

bt_prices = fetch_adjusted_close(universe + ["SGOV", BENCHMARK_TICKER], period="5y")
signals_df = generate_current_signals(bt_prices, universe, mom_win, sma_win, top_n)

st.subheader("Current Actionable Signals (BUY / HOLD / SELL)")
if not signals_df.empty:
    sig_display = signals_df.copy()
    sig_display["Price"] = sig_display["Price"].map("${:,.2f}".format)
    sig_display[f"SMA ({sma_win}d)"] = sig_display[f"SMA ({sma_win}d)"].map("${:,.2f}".format)
    sig_display[f"Momentum ({mom_win}d)"] = sig_display[f"Momentum ({mom_win}d)"].map("{:+.1%}".format)
    st.dataframe(sig_display, use_container_width=True, hide_index=True)

eq_curve, trades_df = run_rotation_backtest(
    bt_prices, universe, cash_ticker="SGOV",
    mom_window=mom_win, sma_window=sma_win, top_n=top_n,
    rebalance_freq=rebal_freq, cost_bps=cost_bps,
)

if not eq_curve.empty:
    bt_bench = bt_prices[BENCHMARK_TICKER].loc[eq_curve.index[0]:]
    bt_bench = bt_bench / bt_bench.iloc[0]
    bt_metrics = compute_risk_metrics(eq_curve, bt_bench, risk_free_annual=rf_rate)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Strategy Return", f"{bt_metrics.get('port_total_return', 0):.1%}")
    m2.metric(f"{BENCHMARK_TICKER} Return", f"{bt_metrics.get('bench_total_return', 0):.1%}")
    m3.metric("Alpha", f"{bt_metrics.get('alpha', 0):.2%}")
    m4.metric("Sharpe", f"{bt_metrics.get('sharpe', 0):.2f}")
    m5.metric("Total Trades", f"{len(trades_df)}")

    bt_perf = pd.DataFrame({
        "Active Strategy": (eq_curve - 1.0) * 100,
        BENCHMARK_TICKER: (bt_bench - 1.0) * 100,
    }).dropna()
    st.plotly_chart(px.line(bt_perf, labels={"value": "Return (%)", "index": "Date"}), use_container_width=True)

    st.subheader("Simulated Trade Log")
    if not trades_df.empty:
        st.dataframe(trades_df.sort_values("Date", ascending=False), use_container_width=True, hide_index=True)
    else:
        st.info("No trades triggered for the selected parameters.")

st.divider()
st.header("🤖 Multi-Agent Alpha Engine (Kelly + Staged Execution)")
st.caption("Divides decisions into Signal Agent → Risk & Kelly Sizing Agent → Staged Execution Agent (no all-in/all-out).")

a1, a2, a3, a4 = st.columns(4)
strategy_choice = a1.selectbox(
    "Strategy",
    ["Cup & Handle Breakout", "Multi-Factor Ensemble", "Dual Momentum + Trend", "RSI Mean-Reversion + Trend"],
)
freq_choice = a2.selectbox("Trading Frequency", ["Daily", "Weekly", "Monthly"], index=1)
kelly_mult = a3.slider("Kelly Multiplier (0.5 = Half-Kelly)", 0.1, 1.0, 0.5, step=0.1)
step_size = a4.slider("Staging Step Size (No All-In/Out)", 0.1, 1.0, 0.5, step=0.1)

freq_map = {"Daily": "D", "Weekly": "W-FRI", "Monthly": "ME"}
ma_eq, ma_trades, ma_stats = ExecutionAgent.run(
    bt_prices,
    universe,
    cash_ticker="SGOV",
    strategy=strategy_choice,
    rebalance_freq=freq_map[freq_choice],
    mom_window=mom_win,
    sma_window=sma_win,
    kelly_mult=kelly_mult,
    step_size=step_size,
    cost_bps=cost_bps,
)

if not ma_eq.empty:
    ma_bench = bt_prices[BENCHMARK_TICKER].loc[ma_eq.index[0]:]
    ma_bench = ma_bench / ma_bench.iloc[0]
    ma_metrics = compute_risk_metrics(ma_eq, ma_bench, risk_free_annual=rf_rate)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Multi-Agent Return", f"{ma_metrics.get('port_total_return', 0):.1%}")
    k2.metric("Sharpe Ratio", f"{ma_metrics.get('sharpe', 0):.2f}")
    k3.metric("Max Drawdown", f"{ma_metrics.get('max_drawdown', 0):.1%}")
    k4.metric("Win Rate", f"{ma_stats.get('win_rate', 0):.1%}")
    k5.metric("Profit/Loss Ratio", f"{ma_stats.get('pl_ratio', 0):.2f}")
    k6.metric("Max Kelly Position", f"{ma_stats.get('kelly_cap', 0):.1%}")

    ma_perf = pd.DataFrame({
        "Multi-Agent Strategy": (ma_eq - 1.0) * 100,
        BENCHMARK_TICKER: (ma_bench - 1.0) * 100,
    }).dropna()
    st.plotly_chart(px.line(ma_perf, labels={"value": "Return (%)", "index": "Date"}), use_container_width=True)

    if not ma_trades.empty:
        st.subheader("Staged Execution Trade Log")
        st.dataframe(ma_trades.sort_values("Date", ascending=False), use_container_width=True, hide_index=True)
