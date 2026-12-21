"""Streamlit entry point. For now: a price-data preview to check step 2. The full UI comes in step 6."""
from datetime import date, timedelta

import streamlit as st

from data.prices import PriceDataError, fetch_prices

st.set_page_config(page_title="Strategy backtester", layout="wide")


@st.cache_data(ttl=60 * 60, show_spinner="Downloading prices…")
def get_prices(ticker: str, start: date, end: date):
    """Cached for an hour per (ticker, start, end), so moving sliders never re-downloads."""
    return fetch_prices(ticker, start, end)


st.title("Strategy backtester")

with st.sidebar:
    ticker = st.text_input("Ticker", "AAPL", help="Indian stocks need .NS or .BO, e.g. RELIANCE.NS")
    start = st.date_input("Start", date.today() - timedelta(days=3 * 365))
    end = st.date_input("End", date.today())

try:
    prices = get_prices(ticker, start, end)
except PriceDataError as err:
    st.error(str(err))
    st.stop()

st.caption(f"{len(prices)} trading days · {prices.index[0]:%d %b %Y} to {prices.index[-1]:%d %b %Y}")
st.line_chart(prices["close"])
st.dataframe(prices.tail(10), use_container_width=True)
