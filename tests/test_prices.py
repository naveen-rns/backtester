"""Tests for data/prices.py. All offline except the one marked `network`."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from data.prices import (
    COLUMNS,
    PriceDataError,
    clean_prices,
    fetch_prices,
    load_prices_csv,
    save_prices_csv,
)


def make_raw(n=40, start="2024-01-01", tz="America/New_York"):
    """A table shaped like yfinance's output: capitalised columns, tz-aware index, extra columns."""
    idx = pd.bdate_range(start, periods=n, tz=tz)
    close = np.linspace(100, 120, n)
    return pd.DataFrame(
        {
            "Open": close - 1,
            "High": close + 1,
            "Low": close - 2,
            "Close": close,
            "Volume": 1_000_000,
            "Dividends": 0.0,
            "Stock Splits": 0.0,
        },
        index=idx,
    )


def test_output_shape():
    df = clean_prices(make_raw())
    assert list(df.columns) == COLUMNS
    assert df.index.name == "date"
    assert df.index.tz is None
    assert df.index.is_monotonic_increasing
    assert (df.dtypes == float).all()


def test_sorts_and_drops_duplicate_days():
    raw = make_raw()
    shuffled = pd.concat([raw.iloc[::-1], raw.iloc[[5]]])  # reversed, plus one day twice
    df = clean_prices(shuffled)
    assert df.index.is_monotonic_increasing
    assert not df.index.duplicated().any()
    assert len(df) == len(raw)


def test_drops_missing_and_non_positive_closes():
    raw = make_raw()
    raw.iloc[3, raw.columns.get_loc("Close")] = np.nan
    raw.iloc[7, raw.columns.get_loc("Close")] = 0.0
    df = clean_prices(raw)
    assert len(df) == len(raw) - 2
    assert (df["close"] > 0).all()


def test_bad_open_falls_back_to_same_day_close():
    raw = make_raw()
    raw.iloc[4, raw.columns.get_loc("Open")] = 0.0
    df = clean_prices(raw)
    assert df["open"].iloc[4] == df["close"].iloc[4]


def test_multiindex_columns_from_yf_download():
    raw = make_raw()
    raw.columns = pd.MultiIndex.from_product([raw.columns, ["AAPL"]])
    assert list(clean_prices(raw).columns) == COLUMNS


def test_close_only_csv_is_accepted():
    raw = make_raw()[["Close"]]
    df = clean_prices(raw)
    assert (df["open"] == df["close"]).all()
    assert (df["volume"] == 0).all()


def test_too_little_data_is_a_clear_error():
    with pytest.raises(PriceDataError, match="trading days"):
        clean_prices(make_raw(n=10))


def test_empty_data_is_a_clear_error():
    with pytest.raises(PriceDataError):
        clean_prices(pd.DataFrame())


@pytest.mark.parametrize(
    "ticker,start,end,msg",
    [
        ("", date(2024, 1, 1), date(2024, 6, 1), "Enter a ticker"),
        ("AAPL", date(2024, 6, 1), date(2024, 1, 1), "start date"),
    ],
)
def test_bad_requests_fail_before_any_download(ticker, start, end, msg):
    with pytest.raises(PriceDataError, match=msg):
        fetch_prices(ticker, start, end)


def test_csv_round_trip(tmp_path):
    df = clean_prices(make_raw())
    path = tmp_path / "prices.csv"
    save_prices_csv(df, path)
    pd.testing.assert_frame_equal(load_prices_csv(path), df, check_freq=False)


@pytest.mark.network
def test_live_download_aapl():
    df = fetch_prices("aapl", date(2024, 1, 1), date(2024, 6, 30))
    assert len(df) > 100
    assert df.index[0] >= pd.Timestamp("2024-01-01")
    assert df.index[-1] <= pd.Timestamp("2024-06-30")
