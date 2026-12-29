"""Portfolio performance, risk, and alpha metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def compute_portfolio_series(
    prices: pd.DataFrame,
    weights: dict[str, float],
) -> pd.Series:
    """Compute daily portfolio value index (starting at 1.0) using static target weights."""
    valid_tickers = [t for t in weights if t in prices.columns]
    if not valid_tickers:
        return pd.Series(dtype=float)

    returns = prices[valid_tickers].pct_change().dropna()
    w = np.array([weights[t] for t in valid_tickers], dtype=float)
    w = w / w.sum()
    port_returns = returns.dot(w)
    return (1.0 + port_returns).cumprod()


def compute_drawdown(series: pd.Series) -> pd.Series:
    """Compute percentage drawdown series from a cumulative wealth index."""
    if series.empty:
        return series
    running_max = series.cummax()
    return (series / running_max) - 1.0


def compute_risk_metrics(
    port_index: pd.Series,
    bench_index: pd.Series,
    risk_free_annual: float = 0.045,
) -> dict[str, float]:
    """Compute annualized return, volatility, Sharpe, Max Drawdown, Beta, and Alpha."""
    if port_index.empty or bench_index.empty:
        return {}

    df = pd.concat([port_index.rename("port"), bench_index.rename("bench")], axis=1).dropna()
    rets = df.pct_change().dropna()
    if rets.empty:
        return {}

    n_days = len(rets)
    port_total = df["port"].iloc[-1] / df["port"].iloc[0] - 1.0
    bench_total = df["bench"].iloc[-1] / df["bench"].iloc[0] - 1.0

    port_cagr = (1.0 + port_total) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0
    bench_cagr = (1.0 + bench_total) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0

    port_vol = rets["port"].std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = (port_cagr - risk_free_annual) / port_vol if port_vol > 0 else 0.0

    cov = np.cov(rets["port"], rets["bench"])[0, 1]
    bench_var = np.var(rets["bench"], ddof=1)
    beta = cov / bench_var if bench_var > 0 else 1.0
    alpha = port_cagr - (risk_free_annual + beta * (bench_cagr - risk_free_annual))

    max_dd = compute_drawdown(df["port"]).min()

    return {
        "port_total_return": float(port_total),
        "bench_total_return": float(bench_total),
        "port_cagr": float(port_cagr),
        "port_vol": float(port_vol),
        "sharpe": float(sharpe),
        "beta": float(beta),
        "alpha": float(alpha),
        "max_drawdown": float(max_dd),
    }
