"""Performance and risk metrics for a backtest, computed the same way for the strategy and buy-and-hold.

Conventions (written down because results differ silently if they change):
    * Returns are daily, from end-of-day portfolio value (close to close).
    * Annualising uses ``periods_per_year`` trading days (252 by default; ~248 for NSE).
    * CAGR uses calendar time between the first and last date, so weekends/holidays don't matter.
    * Sharpe and Sortino use a risk-free rate of 0 unless given (annual, e.g. 0.04 for 4%).
    * Drawdown is the fall from the highest portfolio value so far, as a negative fraction.
    * Undefined values (Sharpe with zero volatility, win rate with no closed trades) are NaN,
      never 0, so the UI can show "n/a" instead of a misleading number.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from engine.buy_the_dip import BacktestResult

TRADING_DAYS = 252


def daily_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().dropna()


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Fall from the running peak at each date: 0 at a new high, -0.25 when 25% below it."""
    return equity / equity.cummax() - 1


def max_drawdown(equity: pd.Series) -> dict:
    """Worst drawdown, with when it started (peak), bottomed (trough) and recovered (or None)."""
    dd = drawdown_series(equity)
    trough = dd.idxmin()
    if dd.loc[trough] == 0:
        return {"max_drawdown": 0.0, "peak": None, "trough": None, "recovery": None}
    peak = equity.loc[:trough].idxmax()
    after = equity.loc[trough:]
    recovered = after[after >= equity.loc[peak]]
    return {
        "max_drawdown": float(dd.loc[trough]),
        "peak": peak,
        "trough": trough,
        "recovery": recovered.index[0] if len(recovered) else None,
    }


def cagr(equity: pd.Series) -> float:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0 or equity.iloc[0] <= 0:
        return math.nan
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def annual_volatility(equity: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    r = daily_returns(equity)
    return float(r.std(ddof=1) * math.sqrt(periods_per_year)) if len(r) > 1 else math.nan


def sharpe(equity: pd.Series, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    r = daily_returns(equity) - risk_free / periods_per_year
    sd = r.std(ddof=1)
    if len(r) < 2 or not sd > 1e-12:
        return math.nan
    return float(r.mean() / sd * math.sqrt(periods_per_year))


def sortino(equity: pd.Series, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    """Like Sharpe, but only penalises downside moves (target = risk-free)."""
    r = daily_returns(equity) - risk_free / periods_per_year
    downside = math.sqrt((np.minimum(r, 0) ** 2).mean()) if len(r) else 0.0
    if len(r) < 2 or downside <= 1e-12:
        return math.nan
    return float(r.mean() / downside * math.sqrt(periods_per_year))


def equity_metrics(equity: pd.Series, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS) -> dict:
    dd = max_drawdown(equity)
    growth = cagr(equity)
    return {
        "final_value": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": growth,
        "volatility": annual_volatility(equity, periods_per_year),
        "sharpe": sharpe(equity, risk_free, periods_per_year),
        "sortino": sortino(equity, risk_free, periods_per_year),
        "max_drawdown": dd["max_drawdown"],
        "calmar": growth / -dd["max_drawdown"] if dd["max_drawdown"] < 0 else math.nan,
        "drawdown_peak": dd["peak"],
        "drawdown_trough": dd["trough"],
        "drawdown_recovery": dd["recovery"],
    }


def trade_metrics(result: BacktestResult) -> dict:
    """Stats about the ladders (first buy -> full exit) and fills. Only closed ladders count as wins/losses."""
    c, t, d = result.cycles, result.trades, result.daily
    wins, losses = c[c.pnl > 0], c[c.pnl <= 0]
    gross_loss = -losses.pnl.sum()
    holding_days = (c.exit_date - c.entry_date).dt.days if len(c) else pd.Series(dtype=float)
    return {
        "closed_trades": len(c),
        "win_rate": len(wins) / len(c) if len(c) else math.nan,
        "avg_win_pct": float(wins.return_pct.mean()) if len(wins) else math.nan,
        "avg_loss_pct": float(losses.return_pct.mean()) if len(losses) else math.nan,
        "profit_factor": float(wins.pnl.sum() / gross_loss) if gross_loss > 0 else math.nan,
        "stop_outs": int((c.exit_reason == "stop-loss").sum()),
        "take_profits": int((c.exit_reason == "take profit").sum()),
        "avg_buys_per_trade": float(c.buys.mean()) if len(c) else math.nan,
        "avg_holding_days": float(holding_days.mean()) if len(c) else math.nan,
        "fills": len(t),
        "total_costs": float(t.cost.sum()),
        "time_in_market": float(d.in_market.mean()),
        "open_position": bool(d.shares.iloc[-1] > 0),
    }


def compute_metrics(result: BacktestResult, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS) -> dict:
    """Everything the UI shows: strategy, buy-and-hold, and trade stats."""
    return {
        "strategy": equity_metrics(result.daily.equity, risk_free, periods_per_year),
        "buy_hold": equity_metrics(result.daily.buy_hold, risk_free, periods_per_year),
        "trades": trade_metrics(result),
    }


COMPARISON_ROWS = [
    ("Final value", "final_value", "money"),
    ("Total return", "total_return", "pct"),
    ("CAGR", "cagr", "pct"),
    ("Volatility (annual)", "volatility", "pct"),
    ("Sharpe ratio", "sharpe", "ratio"),
    ("Sortino ratio", "sortino", "ratio"),
    ("Max drawdown", "max_drawdown", "pct"),
    ("Calmar ratio", "calmar", "ratio"),
]


def _fmt(value, kind: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if kind == "pct":
        return f"{value * 100:+.1f}%"
    if kind == "money":
        return f"{value:,.0f}"
    return f"{value:.2f}"


def comparison_table(metrics: dict) -> pd.DataFrame:
    """Strategy vs buy-and-hold, formatted for display."""
    rows = [
        {"Metric": label, "Strategy": _fmt(metrics["strategy"][key], kind), "Buy and hold": _fmt(metrics["buy_hold"][key], kind)}
        for label, key, kind in COMPARISON_ROWS
    ]
    return pd.DataFrame(rows).set_index("Metric")
