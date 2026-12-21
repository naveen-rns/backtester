"""Correctness properties of the engine, checked on many random price paths and settings.

test_buy_the_dip.py checks hand-made cases with known answers. This file checks rules that must
hold for ANY prices and ANY settings:

* No look-ahead: what happens up to day k never depends on prices after day k.
* Timing: every fill happens at the open of the trading day right after its signal.
* Every trade is justified by the rule it claims, using only the signal day's close.
* Accounting: cash, shares, costs and P&L always reconcile to the cent.
"""

import numpy as np
import pandas as pd
import pytest

from engine.buy_the_dip import DipParams, max_ladder_buys, run_backtest

SEEDS = range(12)
PARAM_SETS = [
    DipParams(),
    DipParams(dip_pct=3, stop_pct=15, take_profit_pct=10, tranche_pct=10, cost_bps=5),
    DipParams(dip_pct=10, stop_pct=40, take_profit_pct=50, tranche_pct=30, cost_bps=25),
    DipParams(dip_pct=2, stop_pct=50, take_profit_pct=5, tranche_pct=50, cost_bps=0),
]
CASES = [(s, p) for s in SEEDS for p in PARAM_SETS]


def random_prices(seed, n=750):
    """A random walk with fat tails, volatility regimes and overnight gaps (open != prior close)."""
    rng = np.random.default_rng(seed)
    vol = np.where(rng.random(n) < 0.15, 0.04, 0.015)
    rets = rng.standard_t(4, n) * vol / np.sqrt(2) + rng.normal(0.0002, 0.0002)
    close = 100 * np.exp(np.cumsum(rets))
    gap = np.exp(rng.normal(0, 0.008, n))
    open_ = np.concatenate([[100.0], close[:-1]]) * gap
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"open": open_, "close": close}, index=idx)


# ---------------------------------------------------------------- no look-ahead


@pytest.mark.parametrize("seed,params", CASES)
def test_future_prices_never_change_the_past(seed, params):
    """Replace everything after day k with different prices: days 0..k must be identical."""
    prices = random_prices(seed)
    base = run_backtest(prices, params)
    rng = np.random.default_rng(1000 + seed)
    for k in rng.integers(50, len(prices) - 50, size=5):
        altered = prices.copy()
        altered.iloc[k + 1 :] = altered.iloc[k + 1 :].to_numpy() * rng.uniform(0.3, 3.0)
        alt = run_backtest(altered, params)
        cutoff = prices.index[k]
        pd.testing.assert_frame_equal(base.daily.loc[:cutoff], alt.daily.loc[:cutoff])
        pd.testing.assert_frame_equal(
            base.trades[base.trades.fill_date <= cutoff].reset_index(drop=True),
            alt.trades[alt.trades.fill_date <= cutoff].reset_index(drop=True),
        )


@pytest.mark.parametrize("seed,params", CASES)
def test_truncated_history_gives_the_same_past(seed, params):
    """Running on the first k days equals the first k days of the full run (same idea, no future at all)."""
    prices = random_prices(seed)
    full = run_backtest(prices, params)
    k = len(prices) // 2
    part = run_backtest(prices.iloc[:k], params)
    cutoff = prices.index[k - 1]
    pd.testing.assert_frame_equal(part.daily, full.daily.loc[:cutoff])
    pd.testing.assert_frame_equal(
        part.trades.reset_index(drop=True),
        full.trades[full.trades.fill_date <= cutoff].reset_index(drop=True),
    )


# ---------------------------------------------------------------- timing


@pytest.mark.parametrize("seed,params", CASES)
def test_every_fill_is_next_day_open(seed, params):
    prices = random_prices(seed)
    t = run_backtest(prices, params).trades
    pos = prices.index.get_indexer
    assert (pos(t.fill_date) == pos(t.signal_date) + 1).all()
    assert np.allclose(t.price, prices.open.loc[t.fill_date].to_numpy())


# ---------------------------------------------------------------- each trade follows its rule


@pytest.mark.parametrize("seed,params", CASES)
def test_every_trade_is_justified_by_the_signal_day_close(seed, params):
    prices = random_prices(seed)
    r = run_backtest(prices, params)
    dip, stop, tp = params.dip_pct / 100, params.stop_pct / 100, params.take_profit_pct / 100
    ladder, last_exit_fill = [], None
    for tr in r.trades.itertuples():
        close = prices.close.loc[tr.signal_date]
        if tr.side == "buy" and not ladder:
            # First buy: close is dip% below the highest close since the start / last exit.
            since = prices.close.loc[last_exit_fill:tr.signal_date] if last_exit_fill else prices.close.loc[:tr.signal_date]
            high = since.max() if last_exit_fill is None else max(since.max(), exit_price)
            assert close <= high * (1 - dip) + 1e-9
            ladder.append(tr.price)
        elif tr.side == "buy":
            assert close <= ladder[-1] * (1 - dip) + 1e-9
            ladder.append(tr.price)
        else:
            avg = r.trades[(r.trades.side == "buy") & (r.trades.fill_date <= tr.signal_date)].avg_price_after.iloc[-1]
            if tr.reason == "stop-loss":
                assert close <= ladder[0] * (1 - stop) + 1e-9
            else:
                assert tr.reason == "take profit"
                assert close >= avg * (1 + tp) - 1e-9
                assert close > ladder[0] * (1 - stop)  # stop-loss would have won otherwise
            ladder, last_exit_fill, exit_price = [], tr.fill_date, tr.price


@pytest.mark.parametrize("seed,params", CASES)
def test_ladder_never_deeper_than_the_stop_allows(seed, params):
    r = run_backtest(random_prices(seed), params)
    if len(r.cycles):
        assert r.cycles.buys.max() <= max_ladder_buys(params.dip_pct, params.stop_pct)


# ---------------------------------------------------------------- accounting


@pytest.mark.parametrize("seed,params", CASES)
def test_accounting_reconciles(seed, params):
    prices = random_prices(seed)
    r = run_backtest(prices, params)
    d, t = r.daily, r.trades
    fee = params.cost_bps / 10_000

    assert (d.cash >= -1e-6).all()
    assert (d.shares >= 0).all() and (d.shares == d.shares.round()).all()
    assert np.allclose(d.equity, d.cash + d.shares * d.close)
    assert np.allclose(t.cost, t.value * fee)
    assert np.allclose(t.value, t.price * t.shares)

    # Final equity = start + realised P&L of closed ladders + unrealised P&L of the open one.
    after_last_exit = t.iloc[(t.index[t.side == "sell"].max() + 1) if (t.side == "sell").any() else 0 :]
    open_invested = (after_last_exit.value + after_last_exit.cost).sum()
    unrealised = d.shares.iloc[-1] * d.close.iloc[-1] - open_invested
    expected = params.initial_capital + r.cycles.pnl.sum() + unrealised
    assert d.equity.iloc[-1] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_costs_only_ever_hurt_when_trades_are_the_same(seed):
    prices = random_prices(seed)
    free = run_backtest(prices, DipParams(cost_bps=0))
    paid = run_backtest(prices, DipParams(cost_bps=20))
    same_trades = (
        len(free.trades) == len(paid.trades)
        and (free.trades.fill_date.to_numpy() == paid.trades.fill_date.to_numpy()).all()
    )
    if same_trades and len(free.trades):
        assert paid.daily.equity.iloc[-1] < free.daily.equity.iloc[-1]
