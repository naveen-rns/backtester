"""Strategy backtester: Streamlit UI.

All logic lives in data/ and engine/; this file only collects settings and displays results.
Run with:  streamlit run app.py
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from data import prices as price_data
from engine.buy_the_dip import DipParams, max_ladder_buys, run_backtest
from engine.metrics import comparison_table, compute_metrics
from ui.charts import equity_chart, price_chart

st.set_page_config(page_title="Strategy backtester", page_icon="📈", layout="wide")


# ---------------------------------------------------------------- data


@st.cache_data(ttl=60 * 60, show_spinner="Downloading prices…")
def get_prices(ticker: str, start: date, end: date) -> tuple[pd.DataFrame, str, str]:
    """Live prices, or saved ones if Yahoo can't be reached. Returns (prices, "live"/"saved", currency code).

    Cached for an hour per (ticker, start, end), so moving a slider never re-downloads.
    """
    try:
        df, source = price_data.fetch_prices(ticker, start, end), "live"
    except price_data.PriceDownloadError as err:
        try:
            df, source = price_data.load_sample(ticker, start, end), "saved"
        except price_data.PriceDataError:
            raise err from None
    return df, source, df.attrs.get("currency") or price_data.guess_currency(ticker)


# ---------------------------------------------------------------- formatting


def pct(x: float, signed: bool = True) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.0f}%"


def num(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


# ---------------------------------------------------------------- sidebar: settings

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker", "AAPL", help="US: AAPL, MSFT. India: add .NS (NSE) or .BO (BSE), e.g. RELIANCE.NS").strip().upper()
    start = st.date_input("From", date.today() - timedelta(days=5 * 365), max_value=date.today())
    end = st.date_input("To", date.today(), max_value=date.today())

    st.selectbox("Strategy", ["Buy the dip (ladder)"], help="More strategy templates are coming.")
    dip = st.slider("Buy on every dip of", 1.0, 15.0, 5.0, 0.5, format="%.1f%%",
                    help="First buy: this far below the recent high. Each further buy: this far below the last buy.")
    stop = st.slider("Stop-loss below first buy", 5, 50, 25, 1, format="%d%%",
                     help="Sell everything if the price falls this far below the first (highest) buy.")
    tp = st.slider("Take profit above average buy", 5, 60, 25, 1, format="%d%%",
                   help="Sell everything when the price is this far above the average buy price.")
    tranche = st.slider("Size of each buy", 5, 50, 15, 1, format="%d%% of capital")
    cost = st.slider("Trading cost per trade", 0, 50, 10, 1, format="%d bps",
                     help="Brokerage, fees and spread, charged on every buy and sell. 10 bps = 0.10%.")
    capital = st.number_input(f"Starting capital ({price_data.currency_symbol(price_data.guess_currency(ticker)).strip()})", 1_000, 100_000_000, 100_000, 10_000)

    buys = max_ladder_buys(dip, stop)
    needed = buys * tranche
    st.caption(f"Up to **{buys} buys** fit before the stop triggers, using **{needed}%** of capital.")
    if needed > 100:
        st.warning("That's more than your capital, so the deepest buys will be smaller or skipped.")


# ---------------------------------------------------------------- run

st.title("Strategy backtester")
st.caption("Buy the dip in steps, take profit above the average price, cut losses at a stop.")

if start >= end:
    st.error("The start date must be before the end date.")
    st.stop()

try:
    prices, source, currency = get_prices(ticker, start, end)
except price_data.PriceDataError as err:
    st.error(str(err))
    samples = price_data.available_samples()
    if samples and isinstance(err, price_data.PriceDownloadError):
        st.info("Saved prices are available for: " + ", ".join(samples))
    st.stop()

params = DipParams(dip_pct=dip, stop_pct=stop, take_profit_pct=tp, tranche_pct=tranche,
                   cost_bps=cost, initial_capital=float(capital))
result = run_backtest(prices, params)
m = compute_metrics(result)
s, b, t = m["strategy"], m["buy_hold"], m["trades"]
cur = price_data.currency_symbol(currency)

if source == "saved":
    st.warning(f"Couldn't reach Yahoo Finance, so these are **saved prices** up to {prices.index[-1]:%d %b %Y}.")
st.caption(
    f"{ticker} · prices in {currency} · {len(prices):,} trading days · {prices.index[0]:%d %b %Y} to {prices.index[-1]:%d %b %Y} · "
    f"{'live' if source == 'live' else 'saved'} daily prices from Yahoo Finance, adjusted for splits and dividends"
)

# ---------------------------------------------------------------- headline numbers

cols = st.columns(5)
cols[0].metric("Strategy return", pct(s["total_return"]),
               delta=f"{(s['total_return'] - b['total_return']) * 100:+.1f} pts vs buy and hold")
cols[1].metric("Buy and hold", pct(b["total_return"]))
cols[2].metric("Max drawdown", pct(s["max_drawdown"]), help=f"Buy and hold: {pct(b['max_drawdown'])}")
cols[3].metric("Sharpe ratio", num(s["sharpe"]), help=f"Buy and hold: {num(b['sharpe'])}. Risk-free rate 0%.")
cols[4].metric("Win rate", pct(t["win_rate"], signed=False),
               help=f"{t['closed_trades']} closed trades (first buy to full exit)")

# ---------------------------------------------------------------- charts

st.subheader("Price and trades")
st.plotly_chart(price_chart(prices, result.trades, cur), width="stretch")

st.subheader("Portfolio value and drawdown")
st.plotly_chart(equity_chart(result.daily, cur), width="stretch")

# ---------------------------------------------------------------- detail

left, right = st.columns(2)
with left:
    st.subheader("Strategy vs buy and hold")
    st.dataframe(comparison_table(m), width="stretch")
with right:
    st.subheader("Trades")
    st.dataframe(pd.DataFrame({"Value": [
        f"{t['closed_trades']} ({t['take_profits']} take profit, {t['stop_outs']} stop-loss)",
        pct(t["avg_win_pct"] / 100 if not math.isnan(t["avg_win_pct"]) else math.nan),
        pct(t["avg_loss_pct"] / 100 if not math.isnan(t["avg_loss_pct"]) else math.nan),
        num(t["profit_factor"]),
        num(t["avg_buys_per_trade"]),
        "n/a" if math.isnan(t["avg_holding_days"]) else f"{t['avg_holding_days']:.0f} days",
        pct(t["time_in_market"], signed=False),
        f"{cur}{t['total_costs']:,.0f}",
        "Yes, valued at last close" if t["open_position"] else "No",
    ]}, index=["Closed trades", "Average win", "Average loss", "Profit factor", "Buys per trade",
               "Average holding time", "Time in market", "Total costs paid", "Position still open"]),
        width="stretch")

st.subheader("Trade log")
log = result.trades.rename(columns={
    "signal_date": "Signal", "fill_date": "Filled", "side": "Side", "reason": "Reason", "price": "Price",
    "shares": "Shares", "value": "Value", "cost": "Cost", "cash_after": "Cash after",
    "avg_price_after": "Avg buy price after",
})
log["Side"] = log["Side"].str.title()
if log.empty:
    st.info("No trades in this period: the price never fell far enough below its high.")
else:
    st.dataframe(
        log.drop(columns=["shares_after"]), width="stretch", hide_index=True,
        column_config={
            "Signal": st.column_config.DateColumn(format="YYYY-MM-DD"),
            "Filled": st.column_config.DateColumn(format="YYYY-MM-DD"),
            **{c: st.column_config.NumberColumn(format="%.2f") for c in ["Price", "Avg buy price after"]},
            **{c: st.column_config.NumberColumn(format="%,.0f") for c in ["Value", "Cost", "Cash after"]},
        },
    )
    st.download_button("Download trade log (CSV)", result.trades.to_csv(index=False),
                       file_name=f"{ticker}_trades.csv", mime="text/csv")

with st.expander("How this backtest works"):
    st.markdown(f"""
- **Rules:** while in cash, buy when the close is {dip:g}% below the highest close since the start or the last exit.
  Then buy again each time the close is another {dip:g}% below the last buy. Sell everything when the close is
  {tp}% above the average buy price (take profit) or {stop}% below the first buy (stop-loss, checked first).
- **No look-ahead:** every decision uses that day's close and is filled at the **next day's open**,
  so gaps overnight are included. A signal on the last day is not filled.
- **Realistic trading:** whole shares only; {cost} bps cost on every buy and sell; each buy is {tranche}% of
  starting capital, smaller if cash runs low.
- **Benchmark:** buy and hold buys as many whole shares as possible at the first open, with the same cost.
- **Metrics:** 252 trading days a year, risk-free rate 0%, CAGR on calendar time. Values that can't be computed show "n/a".
- **Data:** daily prices from Yahoo Finance via yfinance (unofficial, fine for research and demos), adjusted for
  splits and dividends. Survivorship bias applies: you can only test stocks that still trade today.
""")
