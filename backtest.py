"""Active alpha backtesting, BUY/HOLD/SELL signal generation, and trade log."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_current_signals(
    prices: pd.DataFrame,
    tickers: list[str],
    mom_window: int = 126,
    sma_window: int = 200,
    top_n: int = 3,
) -> pd.DataFrame:
    """Compute current Momentum, Trend (SMA), and BUY/HOLD/SELL signals."""
    rows = []
    for t in tickers:
        if t not in prices.columns:
            continue
        s = prices[t].dropna()
        if len(s) < max(mom_window, sma_window) + 1:
            continue

        last_price = float(s.iloc[-1])
        sma_val = float(s.rolling(sma_window).mean().iloc[-1])
        mom_ret = float(s.iloc[-1] / s.iloc[-mom_window - 1] - 1.0)
        above_sma = last_price > sma_val

        rows.append(
            {
                "Ticker": t,
                "Price": last_price,
                f"SMA ({sma_window}d)": sma_val,
                f"Momentum ({mom_window}d)": mom_ret,
                "Trend": "Above SMA" if above_sma else "Below SMA",
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.sort_values(f"Momentum ({mom_window}d)", ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1

    def _signal(row: pd.Series) -> str:
        if row["Trend"] == "Below SMA":
            return "SELL / CASH"
        if row["Rank"] <= top_n:
            return "BUY / HOLD"
        return "SELL / ROTATE"

    df["Signal"] = df.apply(_signal, axis=1)
    return df


def run_rotation_backtest(
    prices: pd.DataFrame,
    tickers: list[str],
    cash_ticker: str = "SGOV",
    mom_window: int = 126,
    sma_window: int = 200,
    top_n: int = 3,
    rebalance_freq: str = "ME",
    cost_bps: float = 5.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Run a monthly/weekly Dual-Momentum + SMA-filter rotation backtest.

    Returns:
        equity_curve: Daily cumulative wealth index starting at 1.0.
        trades_df: DataFrame of simulated BUY/SELL trades.
    """
    valid = [t for t in tickers if t in prices.columns]
    if not valid:
        return pd.Series(dtype=float), pd.DataFrame()

    px = prices[valid + ([cash_ticker] if cash_ticker in prices.columns else [])].ffill().dropna()
    min_len = max(mom_window, sma_window) + 5
    if len(px) <= min_len:
        return pd.Series(dtype=float), pd.DataFrame()

    rets = px.pct_change().fillna(0.0)
    sma = px[valid].rolling(sma_window).mean()
    mom = px[valid].pct_change(mom_window)

    rebal_dates = set(px.resample(rebalance_freq).last().index)
    current_holdings: set[str] = set()
    equity = [1.0]
    dates = [px.index[min_len - 1]]
    trades: list[dict] = []
    cost_rate = cost_bps / 10_000.0

    for i in range(min_len, len(px)):
        dt = px.index[i]
        # Daily return from yesterday's holdings
        if current_holdings:
            day_ret = float(rets.iloc[i][list(current_holdings)].mean())
        elif cash_ticker in rets.columns:
            day_ret = float(rets.iloc[i][cash_ticker])
        else:
            day_ret = 0.0

        new_eq = equity[-1] * (1.0 + day_ret)

        if dt in rebal_dates:
            # Score assets: must be above SMA and ranked in top_n by momentum
            scores = mom.iloc[i].dropna()
            above = sma.iloc[i]
            eligible = [t for t in scores.index if px.iloc[i][t] > above[t]]
            ranked = scores[eligible].sort_values(ascending=False)
            target_holdings = set(ranked.head(top_n).index)

            sells = current_holdings - target_holdings
            buys = target_holdings - current_holdings
            turnover = len(sells) + len(buys)
            if turnover > 0:
                new_eq *= 1.0 - (turnover / max(top_n, 1)) * cost_rate

            for t in sorted(sells):
                trades.append({"Date": dt.date(), "Ticker": t, "Action": "SELL", "Price": round(float(px.iloc[i][t]), 2)})
            for t in sorted(buys):
                trades.append({"Date": dt.date(), "Ticker": t, "Action": "BUY", "Price": round(float(px.iloc[i][t]), 2)})

            current_holdings = target_holdings

        equity.append(new_eq)
        dates.append(dt)

    equity_curve = pd.Series(equity, index=pd.DatetimeIndex(dates), name="Strategy")
    trades_df = pd.DataFrame(trades)
    return equity_curve, trades_df
