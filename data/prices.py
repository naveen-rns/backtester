"""Load daily stock prices.

Two layers, kept separate on purpose:

* ``clean_prices`` is pure pandas. It takes whatever yfinance (or a CSV) returns and turns it
  into one predictable shape. It needs no network, so it is fully unit-tested.
* ``fetch_prices`` is the only function that talks to yfinance. It is thin, so there is little
  that can go wrong in code we can't test offline.

Caching (``st.cache_data``) is added in the Streamlit app, not here, so this module never imports
Streamlit and can be reused in scripts, notebooks and tests.

Output shape (every function here returns this):
    index   : DatetimeIndex named "date", timezone-naive, sorted, no duplicates
    columns : open, high, low, close, volume  (floats; prices adjusted for splits and dividends)
    attrs   : {"currency": "USD" | "INR" | "SGD" ...} on fetch_prices / load_sample results
"""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]

# Fewer rows than this and a 50-day indicator or a multi-step dip ladder has nothing to work with.
MIN_ROWS = 30


class PriceDataError(Exception):
    """A problem the user can fix (bad ticker, empty date range...). The message is shown in the UI."""


# ---------------------------------------------------------------- currency
# Yahoo reports each ticker's currency with its prices; this table is the fallback for saved prices
# (and anything Yahoo doesn't say), keyed on the exchange suffix of the ticker.
SUFFIX_CURRENCY = {
    ".NS": "INR", ".BO": "INR", ".SI": "SGD", ".HK": "HKD", ".L": "GBp", ".T": "JPY", ".AX": "AUD",
    ".TO": "CAD", ".V": "CAD", ".DE": "EUR", ".PA": "EUR", ".AS": "EUR", ".MI": "EUR", ".MC": "EUR",
    ".SS": "CNY", ".SZ": "CNY", ".KS": "KRW", ".TW": "TWD", ".SW": "CHF",
}
CURRENCY_SYMBOLS = {
    "USD": "$", "INR": "₹", "SGD": "S$", "HKD": "HK$", "GBP": "£", "GBp": "GBp ", "EUR": "€", "JPY": "¥",
    "CNY": "CN¥", "AUD": "A$", "CAD": "C$", "KRW": "₩", "TWD": "NT$", "CHF": "CHF ",
}


def guess_currency(ticker: str) -> str:
    """Currency code from the exchange suffix (RELIANCE.NS -> INR); no suffix means a US listing (USD)."""
    t = (ticker or "").strip().upper()
    for suffix, code in SUFFIX_CURRENCY.items():
        if t.endswith(suffix.upper()):
            return code
    return "USD"


def currency_symbol(code: str) -> str:
    """Display prefix for a currency code. London prices are in pence (GBp), not pounds."""
    return CURRENCY_SYMBOLS.get(code, f"{code} ")


class PriceDownloadError(PriceDataError):
    """Yahoo could not be reached or failed. The app may fall back to saved sample prices."""


# Saved real prices for a few tickers, so the demo works when Yahoo is down or rate-limited.
# Created by scripts/save_samples.py. Overridable for tests.
SAMPLE_DIR = Path(__file__).parent / "samples"


def sample_path(ticker: str, sample_dir: Path | None = None) -> Path:
    folder = Path(os.environ.get("BACKTESTER_SAMPLE_DIR", sample_dir or SAMPLE_DIR))
    return folder / f"{ticker.strip().upper()}.csv"


def available_samples(sample_dir: Path | None = None) -> list[str]:
    folder = sample_path("x", sample_dir).parent
    return sorted(p.stem for p in folder.glob("*.csv")) if folder.exists() else []


def load_sample(ticker: str, start: date, end: date, sample_dir: Path | None = None) -> pd.DataFrame:
    """Saved prices for ``ticker`` between start and end (inclusive). Raises PriceDataError if none."""
    ticker = _validate_request(ticker, start, end)
    path = sample_path(ticker, sample_dir)
    if not path.exists():
        raise PriceDataError(f"No saved prices for {ticker}.")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = df.loc[pd.Timestamp(start) : pd.Timestamp(end)]
    if df.empty:
        raise PriceDataError(f"Saved prices for {ticker} don't cover that date range.")
    df = clean_prices(df)
    df.attrs["currency"] = guess_currency(ticker)
    return df


def clean_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw OHLCV table into the shape described in the module docstring.

    Accepts yfinance's capitalised columns (Open, Close, ...) or lower-case ones from a CSV.
    Drops rows with a missing or non-positive close, and extra columns such as Dividends.
    """
    if raw is None or raw.empty:
        raise PriceDataError("No price data returned.")

    df = raw.copy()

    # yf.download can return two-level columns like ("Close", "AAPL"); keep the field name only.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if "close" not in df.columns:
        raise PriceDataError("Price data has no 'close' column.")
    # Volume and the other prices are optional in a CSV; fill what's missing rather than fail.
    for col in ("open", "high", "low"):
        if col not in df.columns:
            df[col] = df["close"]
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[COLUMNS].apply(pd.to_numeric, errors="coerce").astype(float)

    # Index: real dates, no time zone (yfinance uses exchange-local tz), one row per day, in order.
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Rows we can't trade on: no close, or a zero/negative price (bad ticks in free data).
    df = df[df["close"].notna() & (df["close"] > 0)]
    # A missing open/high/low falls back to the close of that day, never to a future value.
    for col in ("open", "high", "low"):
        df[col] = df[col].where(df[col] > 0, df["close"])
    df["volume"] = df["volume"].fillna(0.0)

    if len(df) < MIN_ROWS:
        raise PriceDataError(
            f"Only {len(df)} trading days of data; pick a longer date range (at least {MIN_ROWS} days)."
        )
    return df


def _validate_request(ticker: str, start: date, end: date) -> str:
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise PriceDataError("Enter a ticker, for example AAPL or RELIANCE.NS.")
    if start >= end:
        raise PriceDataError("The start date must be before the end date.")
    return ticker


def _yahoo_session():
    """HTTP session for yfinance that connects over IPv4 only.

    On some networks Yahoo's IPv6 route resets the connection during the TLS handshake
    ("curl: (35) Recv failure: Connection reset by peer"), while IPv4 works. Forcing IPv4
    costs nothing where IPv6 is fine, so it is always on.
    """
    from curl_cffi import CurlOpt
    from curl_cffi import requests as curl_requests

    ipv4_only = 1  # libcurl's CURL_IPRESOLVE_V4
    return curl_requests.Session(impersonate="chrome", curl_options={CurlOpt.IPRESOLVE: ipv4_only})


def fetch_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Download daily prices from Yahoo Finance via yfinance, adjusted for splits and dividends.

    ``end`` is inclusive here (yfinance treats it as exclusive, so we add a day).
    Indian stocks need the exchange suffix: RELIANCE.NS (NSE) or RELIANCE.BO (BSE).
    """
    ticker = _validate_request(ticker, start, end)

    import yfinance as yf  # imported here so the offline tests don't need it

    yahoo = yf.Ticker(ticker, session=_yahoo_session())
    try:
        raw = yahoo.history(
            start=start,
            end=end + timedelta(days=1),
            interval="1d",
            auto_adjust=True,  # adjusted prices: splits and dividends don't look like dips
            actions=False,
        )
    except Exception as exc:  # yfinance raises many different types on network/API trouble
        raise PriceDownloadError(f"Could not download {ticker}: {exc}") from exc

    if raw is None or raw.empty:
        hint = " Indian stocks need .NS or .BO, e.g. RELIANCE.NS." if "." not in ticker else ""
        raise PriceDataError(f"No data found for {ticker} in that date range.{hint}")
    df = clean_prices(raw)
    df.attrs["currency"] = _yahoo_currency(yahoo) or guess_currency(ticker)
    return df


def _yahoo_currency(yahoo) -> str | None:
    """The currency Yahoo reports for the ticker. Comes with the price download: no extra request."""
    try:
        return (yahoo.history_metadata or {}).get("currency") or None
    except Exception:
        return None


def load_prices_csv(path: str | Path) -> pd.DataFrame:
    """Load prices saved with ``save_prices_csv`` (used for offline tests and demos)."""
    raw = pd.read_csv(path, index_col=0, parse_dates=True)
    return clean_prices(raw)


def save_prices_csv(df: pd.DataFrame, path: str | Path) -> None:
    df.to_csv(path, float_format="%.6f")
