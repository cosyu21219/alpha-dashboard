"""Multi-agent decision architecture for alpha generation, Kelly sizing, and staged execution."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


class SignalAgent:
    """Generates raw conviction scores [0.0, 1.0] per asset for the chosen strategy."""

    @staticmethod
    def score_universe(
        prices: pd.DataFrame,
        tickers: list[str],
        strategy: str,
        mom_window: int = 126,
        sma_window: int = 200,
    ) -> pd.DataFrame:
        px = prices[tickers].ffill()
        if strategy == "Dual Momentum + Trend":
            mom = px.pct_change(mom_window)
            sma = px.rolling(sma_window).mean()
            # Score 1.0 if above SMA and positive momentum, else 0.0
            trend_ok = (px > sma).astype(float)
            rank_score = mom.rank(axis=1, pct=True)
            return (trend_ok * rank_score).fillna(0.0)

        if strategy == "RSI Mean-Reversion + Trend":
            sma = px.rolling(sma_window).mean()
            rsi_df = px.apply(lambda col: _rsi(col, 14))
            # Buy pullbacks (RSI < 40) while in long-term uptrend (Price > SMA)
            trend_ok = (px > sma).astype(float)
            pullback = ((55.0 - rsi_df).clip(lower=0.0) / 35.0).clip(upper=1.0)
            return (trend_ok * pullback).fillna(0.0)

        if strategy == "Cup & Handle Breakout":
            sma = px.rolling(sma_window).mean()
            trend_ok = (px > sma).astype(float)
            # Cup: 90-day high, cup low (10%-35% drawdown), handle: 15-day shallow pullback (<12%)
            cup_high = px.rolling(90).max()
            cup_low = px.rolling(90).min()
            cup_depth = (cup_high - cup_low) / cup_high
            valid_cup = ((cup_depth >= 0.10) & (cup_depth <= 0.35)).astype(float)

            handle_high = px.rolling(15).max()
            handle_low = px.rolling(15).min()
            handle_depth = (handle_high - handle_low) / handle_high
            valid_handle = (handle_depth <= 0.12).astype(float)

            # Breakout trigger: price within 2% of 90-day high or breaking above 15-day handle high
            breakout = (px >= handle_high * 0.99).astype(float)
            return (trend_ok * valid_cup * valid_handle * breakout).fillna(0.0)

        # Multi-Factor Ensemble (Momentum + Trend + Low-Vol)
        mom = px.pct_change(mom_window).rank(axis=1, pct=True)
        sma = px.rolling(sma_window).mean()
        trend_ok = (px > sma).astype(float)
        vol = px.pct_change().rolling(63).std()
        low_vol = (1.0 - vol.rank(axis=1, pct=True))
        return (trend_ok * (0.65 * mom + 0.35 * low_vol)).fillna(0.0)


class RiskSizingAgent:
    """Applies Fractional Kelly Criterion, P/L ratio, and staged caps (no all-in/all-out)."""

    @staticmethod
    def kelly_fraction(win_rate: float, pl_ratio: float, kelly_mult: float = 0.5) -> float:
        """Compute bounded fractional Kelly: f* = kelly_mult * (W - (1-W)/R)."""
        if pl_ratio <= 0:
            return 0.1
        raw_kelly = win_rate - ((1.0 - win_rate) / pl_ratio)
        return float(np.clip(raw_kelly * kelly_mult, 0.05, 0.35))

    @staticmethod
    def target_weights(
        scores_row: pd.Series,
        kelly_cap: float,
        max_total_exposure: float = 0.90,
    ) -> pd.Series:
        """Convert conviction scores into staged weights capped by Kelly & max exposure."""
        positive = scores_row[scores_row > 0.0]
        if positive.empty:
            return scores_row * 0.0
        raw_w = positive / positive.sum() * max_total_exposure
        capped = raw_w.clip(upper=kelly_cap)
        return capped.reindex(scores_row.index, fill_value=0.0)


class ExecutionAgent:
    """Executes staged rebalancing (Daily/Weekly/Monthly) and logs trades & P/L stats."""

    @staticmethod
    def run(
        prices: pd.DataFrame,
        tickers: list[str],
        cash_ticker: str = "SGOV",
        strategy: str = "Multi-Factor Ensemble",
        rebalance_freq: str = "W-FRI",
        mom_window: int = 126,
        sma_window: int = 200,
        kelly_mult: float = 0.5,
        step_size: float = 0.5,
        cost_bps: float = 5.0,
    ) -> tuple[pd.Series, pd.DataFrame, dict[str, float]]:
        valid = [t for t in tickers if t in prices.columns]
        cols = valid + ([cash_ticker] if cash_ticker in prices.columns else [])
        px = prices[cols].ffill().dropna()
        min_len = max(mom_window, sma_window) + 5
        if len(px) <= min_len:
            return pd.Series(dtype=float), pd.DataFrame(), {}

        scores = SignalAgent.score_universe(px, valid, strategy, mom_window, sma_window)
        rets = px.pct_change().fillna(0.0)

        if rebalance_freq == "D":
            rebal_dates = set(px.index[min_len:])
        else:
            rebal_dates = set(px.resample(rebalance_freq).last().index)

        weights = pd.Series(0.0, index=valid)
        equity = [1.0]
        dates = [px.index[min_len - 1]]
        trades: list[dict] = []
        closed_pnls: list[float] = []
        entry_prices: dict[str, float] = {}
        cost_rate = cost_bps / 10_000.0

        for i in range(min_len, len(px)):
            dt = px.index[i]
            cash_w = max(0.0, 1.0 - float(weights.sum()))
            day_ret = float((weights * rets.iloc[i][valid]).sum())
            if cash_ticker in rets.columns:
                day_ret += cash_w * float(rets.iloc[i][cash_ticker])

            new_eq = equity[-1] * (1.0 + day_ret)

            if dt in rebal_dates:
                # Estimate rolling Win Rate & P/L Ratio from closed trades (default prior if < 5 trades)
                if len(closed_pnls) >= 5:
                    wins = [p for p in closed_pnls if p > 0]
                    losses = [abs(p) for p in closed_pnls if p < 0]
                    win_rate = len(wins) / len(closed_pnls)
                    pl_ratio = (np.mean(wins) / np.mean(losses)) if losses and wins else 1.5
                else:
                    win_rate, pl_ratio = 0.55, 1.5

                kelly_cap = RiskSizingAgent.kelly_fraction(win_rate, pl_ratio, kelly_mult)
                target_w = RiskSizingAgent.target_weights(scores.iloc[i], kelly_cap)

                # Staged adjustment (no all-in / all-out): move step_size toward target_w
                new_weights = weights + step_size * (target_w - weights)
                delta = new_weights - weights
                turnover = float(delta.abs().sum())
                if turnover > 0.01:
                    new_eq *= 1.0 - turnover * cost_rate
                    for t in valid:
                        d = float(delta[t])
                        if abs(d) < 0.02:
                            continue
                        price_now = float(px.iloc[i][t])
                        action = "SCALE IN" if d > 0 else "SCALE OUT"
                        if d > 0 and t not in entry_prices:
                            entry_prices[t] = price_now
                        elif d < 0 and t in entry_prices:
                            closed_pnls.append(price_now / entry_prices[t] - 1.0)
                            if new_weights[t] < 0.02:
                                entry_prices.pop(t, None)
                        trades.append({
                            "Date": dt.date(),
                            "Ticker": t,
                            "Action": action,
                            "Weight": f"{new_weights[t]:.1%}",
                            "Price": round(price_now, 2),
                        })
                    weights = new_weights

            equity.append(new_eq)
            dates.append(dt)

        wins = [p for p in closed_pnls if p > 0]
        losses = [abs(p) for p in closed_pnls if p < 0]
        stats = {
            "win_rate": (len(wins) / len(closed_pnls)) if closed_pnls else 0.0,
            "pl_ratio": (float(np.mean(wins)) / float(np.mean(losses))) if wins and losses else 0.0,
            "kelly_cap": RiskSizingAgent.kelly_fraction(
                (len(wins) / len(closed_pnls)) if closed_pnls else 0.55,
                (float(np.mean(wins)) / float(np.mean(losses))) if wins and losses else 1.5,
                kelly_mult,
            ),
        }
        return pd.Series(equity, index=pd.DatetimeIndex(dates), name="Multi-Agent Strategy"), pd.DataFrame(trades), stats
