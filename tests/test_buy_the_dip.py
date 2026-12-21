"""Engine tests on tiny hand-built price series where the right answer is known in advance.

Helper convention: each day's open equals the previous day's close (no overnight gaps),
unless a test sets opens explicitly. So a signal on day t fills at closes[t].
"""

import math

import numpy as np
import pandas as pd
import pytest

from engine.buy_the_dip import DipParams, max_ladder_buys, run_backtest

NO_COST = DipParams(cost_bps=0)


def series(closes, opens=None):
    closes = np.asarray(closes, float)
    if opens is None:
        opens = np.concatenate([[closes[0]], closes[:-1]])
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    return pd.DataFrame({"open": opens, "close": closes}, index=idx)


def test_no_dip_no_trades():
    r = run_backtest(series([100, 101, 102, 103, 104]), NO_COST)
    assert r.trades.empty
    assert (r.daily["equity"] == 100_000).all()


def test_first_buy_on_5pct_dip_fills_next_open():
    #          day0 day1 day2(-5%) day3
    r = run_backtest(series([100, 100, 95, 96]), NO_COST)
    buy = r.trades.iloc[0]
    assert buy.side == "buy"
    assert buy.signal_date == pd.Timestamp("2024-01-03")  # day 2: the close that triggered it
    assert buy.fill_date == pd.Timestamp("2024-01-04")  # day 3: filled at its open
    assert buy.price == 95  # day 3 open = day 2 close
    assert buy.shares == 15_000 // 95  # 15% of 100k, whole shares


def test_4_9_pct_dip_does_not_buy():
    r = run_backtest(series([100, 95.1, 95.2, 95.3]), NO_COST)
    assert r.trades.empty


def test_recent_high_is_tracked():
    # Rises to 120 first; 114 is exactly 5% below 120, 100 would be 5% below the start.
    r = run_backtest(series([100, 110, 120, 116, 114, 114]), NO_COST)
    assert r.trades.iloc[0].signal_date == pd.Timestamp("2024-01-05")
    assert r.trades.iloc[0].price == 114


def test_ladder_adds_on_each_further_dip_below_last_buy():
    closes = [100, 95, 95, 90.25, 90.25, 85.7375, 85.7375]
    r = run_backtest(series(closes), NO_COST)
    buys = r.trades[r.trades.side == "buy"]
    assert list(buys.price) == [95, 90.25, 85.7375]


def test_take_profit_sells_everything_at_25pct_above_average():
    # Buy at 95 and 90.25 -> average ~92.6; +25% ~115.8 triggers the exit.
    closes = [100, 95, 95, 90.25, 90.25, 100, 116, 117]
    r = run_backtest(series(closes), NO_COST)
    sell = r.trades.iloc[-1]
    assert sell.side == "sell" and sell.reason == "take profit"
    assert sell.price == 116 and sell.shares_after == 0
    assert r.daily["shares"].iloc[-1] == 0
    assert len(r.cycles) == 1 and r.cycles.iloc[0].pnl > 0


def test_stop_loss_is_measured_from_first_buy():
    # First buy at 95 -> stop at 71.25. Buys at 90.25, 85.74, 81.45, 77.38 happen first.
    closes = [100, 95]
    while closes[-1] > 71:
        closes += [closes[-1] * 0.95, closes[-1] * 0.95]
    closes += [70, 70]
    r = run_backtest(series(closes), NO_COST)
    sells = r.trades[r.trades.side == "sell"]
    assert list(sells.reason) == ["stop-loss"]
    first_stop_close = next(c for c in closes[2:] if c <= 95 * 0.75)
    assert sells.iloc[0].price == pytest.approx(first_stop_close)
    assert r.cycles.iloc[0].pnl < 0


def test_ladder_depth_matches_formula():
    assert max_ladder_buys(5, 25) == 6
    assert max_ladder_buys(10, 25) == 3  # 1, 0.9, 0.81 ; 0.729 is past the stop


def test_recent_high_resets_after_exit():
    # Exit at 120 (take profit), then a 5% dip from 120 (not from the older peak) re-enters.
    closes = [100, 95, 95, 119, 120, 114, 114]
    r = run_backtest(series(closes), DipParams(cost_bps=0, take_profit_pct=25))
    assert list(r.trades.side) == ["buy", "sell", "buy"]
    assert r.trades.iloc[2].price == 114


def test_signal_on_last_day_is_never_filled():
    r = run_backtest(series([100, 100, 100, 95]), NO_COST)
    assert r.trades.empty


def test_fill_uses_next_open_even_after_a_gap():
    closes = [100, 95, 96]
    opens = [100, 100, 90]  # gaps down overnight after the signal
    r = run_backtest(series(closes, opens), NO_COST)
    assert r.trades.iloc[0].price == 90


def test_costs_are_charged_on_both_sides():
    closes = [100, 95, 95, 120, 120]
    with_cost = run_backtest(series(closes), DipParams(cost_bps=10))
    t = with_cost.trades
    assert t.cost.tolist() == pytest.approx((t.value * 0.001).tolist())
    no_cost = run_backtest(series(closes), NO_COST)
    assert with_cost.daily.equity.iloc[-1] < no_cost.daily.equity.iloc[-1]


def test_cash_and_shares_always_add_up():
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 1000)))
    r = run_backtest(series(closes))
    d = r.daily
    assert (d.cash >= -1e-6).all()
    assert np.allclose(d.equity, d.cash + d.shares * d.close)
    # Every buy and sell is accounted for in the final cash.
    t = r.trades
    spent = (t[t.side == "buy"].value + t[t.side == "buy"].cost).sum()
    received = (t[t.side == "sell"].value - t[t.side == "sell"].cost).sum()
    assert d.cash.iloc[-1] == pytest.approx(100_000 - spent + received)


def test_buy_and_hold_benchmark():
    r = run_backtest(series([100, 110, 120]), NO_COST)
    assert r.daily.buy_hold.iloc[-1] == pytest.approx(1000 * 120)


@pytest.mark.parametrize("bad", [dict(dip_pct=0), dict(stop_pct=100), dict(tranche_pct=0)])
def test_invalid_params_rejected(bad):
    with pytest.raises(ValueError):
        run_backtest(series([100, 101]), DipParams(**bad))
