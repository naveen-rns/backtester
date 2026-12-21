"""Buy-the-dip ladder strategy: the backtest engine.

Rules (all percentages are settings):
    1. While in cash, track the highest close since the start (or since the last exit).
       When the close is ``dip_pct`` below that high, buy one tranche.
    2. While holding, buy another tranche each time the close is a further ``dip_pct`` below
       the LAST buy price.
    3. Stop-loss: sell everything when the close is ``stop_pct`` below the FIRST buy price
       (the highest buy of the ladder).
    4. Take profit: sell everything when the close is ``take_profit_pct`` above the average
       buy price.
    After a full exit the "recent high" starts again from the exit price.

Timing (this is what prevents look-ahead bias):
    A decision is made from day t's CLOSE and filled at day t+1's OPEN. Nothing on day t
    uses any price after day t's close. A signal on the last day is never filled.

Realism:
    * Whole shares only; a buy that can't afford one share is skipped.
    * ``cost_bps`` (basis points, 1 bp = 0.01%) is charged on the value of every buy and sell.
    * Each tranche is a fixed share of the STARTING capital; the last one shrinks if cash runs out.
    * Stop-loss is checked before take profit and before adding, so it always wins.

Why a day-by-day loop and not vectorised pandas: each decision depends on the position
(first buy, last buy, average cost) built by earlier decisions, so the state is path-dependent.
A loop over ~5,000 days takes milliseconds.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DipParams:
    dip_pct: float = 5.0
    stop_pct: float = 25.0
    take_profit_pct: float = 25.0
    tranche_pct: float = 15.0  # % of starting capital per buy
    cost_bps: float = 10.0  # per trade, on traded value
    initial_capital: float = 100_000.0

    def validate(self) -> None:
        checks = [
            (0 < self.dip_pct < 100, "dip_pct must be between 0 and 100"),
            (0 < self.stop_pct < 100, "stop_pct must be between 0 and 100"),
            (self.take_profit_pct > 0, "take_profit_pct must be above 0"),
            (0 < self.tranche_pct <= 100, "tranche_pct must be between 0 and 100"),
            (0 <= self.cost_bps < 1000, "cost_bps must be between 0 and 1000"),
            (self.initial_capital > 0, "initial_capital must be above 0"),
        ]
        for ok, msg in checks:
            if not ok:
                raise ValueError(msg)


@dataclass
class BacktestResult:
    params: DipParams
    daily: pd.DataFrame  # one row per day: close, cash, shares, equity, buy_hold, in_market
    trades: pd.DataFrame  # one row per fill
    cycles: pd.DataFrame  # one row per closed ladder (first buy -> full exit)


def max_ladder_buys(dip_pct: float, stop_pct: float) -> int:
    """How many buys fit before the stop: buys sit at (1-dip)^k below the first; stop at (1-stop)."""
    d, s = dip_pct / 100, stop_pct / 100
    return int(math.floor(math.log(1 - s) / math.log(1 - d) + 1e-9)) + 1


TRADE_COLUMNS = [
    "signal_date", "fill_date", "side", "reason", "price", "shares", "value", "cost",
    "cash_after", "shares_after", "avg_price_after",
]
CYCLE_COLUMNS = [
    "entry_date", "exit_date", "buys", "invested", "proceeds", "pnl", "return_pct", "exit_reason",
]


def run_backtest(prices: pd.DataFrame, params: DipParams = DipParams()) -> BacktestResult:
    """Run the strategy over ``prices`` (needs ``open`` and ``close`` columns, sorted by date)."""
    params.validate()
    if not {"open", "close"} <= set(prices.columns):
        raise ValueError("prices needs 'open' and 'close' columns")
    if len(prices) < 2 or not prices.index.is_monotonic_increasing:
        raise ValueError("prices needs at least 2 rows, sorted by date")

    dates = prices.index
    opens = prices["open"].to_numpy(float)
    closes = prices["close"].to_numpy(float)
    n = len(prices)

    dip, stop, tp = params.dip_pct / 100, params.stop_pct / 100, params.take_profit_pct / 100
    fee_rate = params.cost_bps / 10_000
    tranche = params.initial_capital * params.tranche_pct / 100

    # Position state
    cash = params.initial_capital
    shares = 0
    cost_basis = 0.0  # sum of shares * buy price, excluding costs -> average buy price
    invested = 0.0  # cash spent in this ladder, including costs -> P&L
    ladder: list[float] = []  # buy prices of the current ladder, in order
    entry_date = None
    peak = -math.inf  # highest close while in cash

    pending: tuple[str, str, pd.Timestamp] | None = None  # (side, reason, signal_date)
    trades, cycles, daily = [], [], []

    for t in range(n):
        # 1) Fill yesterday's decision at today's open.
        if pending is not None:
            side, reason, signal_date = pending
            px = opens[t]
            if side == "buy":
                qty = int((min(tranche, cash)) // (px * (1 + fee_rate)))
                if qty > 0:
                    value = qty * px
                    fee = value * fee_rate
                    cash -= value + fee
                    shares += qty
                    cost_basis += value
                    invested += value + fee
                    ladder.append(px)
                    entry_date = entry_date or dates[t]
                    trades.append([signal_date, dates[t], "buy", reason, px, qty, value, fee,
                                   cash, shares, cost_basis / shares])
            else:
                value = shares * px
                fee = value * fee_rate
                cash += value - fee
                proceeds = value - fee
                trades.append([signal_date, dates[t], "sell", reason, px, shares, value, fee,
                               cash, 0, np.nan])
                cycles.append([entry_date, dates[t], len(ladder), invested, proceeds,
                               proceeds - invested, (proceeds / invested - 1) * 100, reason])
                shares, cost_basis, invested, ladder, entry_date = 0, 0.0, 0.0, [], None
                peak = px  # the recent high restarts from the exit price
            pending = None

        # 2) End of day: mark to market.
        close = closes[t]
        if shares == 0:
            peak = max(peak, close)
        daily.append([close, cash, shares, cash + shares * close, shares > 0])

        # 3) Decide using today's close only; fill tomorrow. No decision on the last day.
        if t == n - 1:
            break
        if shares == 0:
            if close <= peak * (1 - dip):
                pending = ("buy", f"{params.dip_pct:g}% below recent high", dates[t])
        else:
            avg_price = cost_basis / shares
            if close <= ladder[0] * (1 - stop):
                pending = ("sell", "stop-loss", dates[t])
            elif close >= avg_price * (1 + tp):
                pending = ("sell", "take profit", dates[t])
            elif close <= ladder[-1] * (1 - dip) and cash >= close * (1 + fee_rate):
                pending = ("buy", f"another {params.dip_pct:g}% dip", dates[t])

    daily_df = pd.DataFrame(daily, index=dates, columns=["close", "cash", "shares", "equity", "in_market"])
    daily_df["buy_hold"] = _buy_and_hold(opens, closes, params.initial_capital, fee_rate)

    return BacktestResult(
        params=params,
        daily=daily_df,
        trades=pd.DataFrame(trades, columns=TRADE_COLUMNS),
        cycles=pd.DataFrame(cycles, columns=CYCLE_COLUMNS),
    )


def _buy_and_hold(opens: np.ndarray, closes: np.ndarray, capital: float, fee_rate: float) -> np.ndarray:
    """Benchmark: buy as many whole shares as possible at the first open, same costs, then hold."""
    qty = int(capital // (opens[0] * (1 + fee_rate)))
    cash = capital - qty * opens[0] * (1 + fee_rate)
    return cash + qty * closes


def params_dict(params: DipParams) -> dict:
    return asdict(params)
