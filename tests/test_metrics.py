"""Metric tests on series small enough to work out by hand."""

import math

import numpy as np
import pandas as pd
import pytest

from engine.buy_the_dip import DipParams, run_backtest
from engine.metrics import (
    annual_volatility,
    cagr,
    comparison_table,
    compute_metrics,
    drawdown_series,
    max_drawdown,
    sharpe,
    sortino,
)


def eq(values, start="2024-01-01", freq="B"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float)


def test_drawdown_by_hand():
    e = eq([100, 120, 90, 130, 117])
    assert list(drawdown_series(e).round(4)) == [0, 0, -0.25, 0, -0.1]
    dd = max_drawdown(e)
    assert dd["max_drawdown"] == pytest.approx(-0.25)
    assert dd["peak"] == e.index[1] and dd["trough"] == e.index[2] and dd["recovery"] == e.index[3]


def test_drawdown_not_recovered():
    dd = max_drawdown(eq([100, 80, 90]))
    assert dd["max_drawdown"] == pytest.approx(-0.2) and dd["recovery"] is None


def test_no_drawdown_when_only_rising():
    assert max_drawdown(eq([100, 101, 102]))["max_drawdown"] == 0


def test_cagr_doubling_over_two_years():
    e = pd.Series([100.0, 200.0], index=pd.to_datetime(["2020-01-01", "2022-01-01"]))
    assert cagr(e) == pytest.approx(math.sqrt(2) - 1, rel=1e-3)


def test_flat_equity_has_no_sharpe():
    e = eq([100] * 50)
    assert annual_volatility(e) == 0
    assert math.isnan(sharpe(e)) and math.isnan(sortino(e))


def test_sharpe_matches_formula():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, 500)
    e = eq(100 * np.cumprod(1 + r))
    r = pd.Series(r[1:])  # pct_change drops the first value
    expected = r.mean() / r.std(ddof=1) * math.sqrt(252)
    assert sharpe(e) == pytest.approx(expected, rel=1e-9)


def test_risk_free_lowers_sharpe():
    rng = np.random.default_rng(2)
    e = eq(100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 500)))
    assert sharpe(e, risk_free=0.05) < sharpe(e)


def test_sortino_ignores_upside_volatility():
    # Same downside, bigger upside jumps -> Sortino rises, Sharpe falls or rises less.
    calm = eq(100 * np.cumprod([1, 1.01, 0.99, 1.01, 0.99, 1.01] * 20))
    jumpy = eq(100 * np.cumprod([1, 1.05, 0.99, 1.05, 0.99, 1.01] * 20))
    assert sortino(jumpy) > sortino(calm)


def series(closes):
    closes = np.asarray(closes, float)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    return pd.DataFrame({"open": opens, "close": closes}, index=pd.bdate_range("2024-01-01", periods=len(closes)))


def test_trade_metrics_from_a_known_run():
    # Ladder 1: buy 95 -> take profit at 120 (win).
    # Ladder 2: buy 114, add at 100; close 85 is below 114 * 0.75 = 85.5 -> stop wins over adding (loss).
    # Then the recent high restarts at the 85 exit, so the close of 80 (5.9% lower) opens a new ladder.
    closes = [100, 95, 95, 120, 120, 114, 114, 100, 85, 80, 80, 80]
    r = run_backtest(series(closes), DipParams(cost_bps=0, stop_pct=25))
    m = compute_metrics(r)["trades"]
    assert m["closed_trades"] == 2
    assert m["win_rate"] == 0.5
    assert m["stop_outs"] == 1 and m["take_profits"] == 1
    assert m["fills"] == 6
    assert m["avg_buys_per_trade"] == 1.5  # (1 + 2) / 2 closed ladders
    assert m["total_costs"] == 0
    assert m["open_position"] is True
    in_market_days = r.daily.in_market.sum()
    assert m["time_in_market"] == pytest.approx(in_market_days / len(closes))


def test_no_trades_gives_nan_not_zero():
    r = run_backtest(series([100, 101, 102, 103]), DipParams())
    m = compute_metrics(r)
    assert math.isnan(m["trades"]["win_rate"])
    assert m["strategy"]["total_return"] == 0
    assert m["trades"]["time_in_market"] == 0


def test_comparison_table_formats_and_shows_na():
    r = run_backtest(series([100, 101, 102, 103]), DipParams())
    table = comparison_table(compute_metrics(r))
    assert list(table.columns) == ["Strategy", "Buy and hold"]
    assert table.loc["Total return", "Strategy"] == "+0.0%"
    assert table.loc["Sharpe ratio", "Strategy"] == "n/a"
