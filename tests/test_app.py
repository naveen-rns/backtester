"""End-to-end tests of the Streamlit page, run headless with streamlit.testing (no browser, no internet).

Yahoo is replaced by a fake that fails, so the page must fall back to saved prices. The saved prices
are a synthetic CSV written to a temporary folder.
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from data import prices as price_data
from engine.buy_the_dip import DipParams, run_backtest
from ui.charts import equity_chart, price_chart

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def synthetic(n=900):
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, n)))
    idx = pd.bdate_range(date.today() - pd.Timedelta(days=int(n * 1.45)), periods=n)
    return pd.DataFrame({"open": np.r_[close[0], close[:-1]], "high": close, "low": close, "close": close,
                         "volume": 1e6}, index=idx).loc[: pd.Timestamp(date.today())]


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """Yahoo unreachable; saved prices exist for AAPL only."""
    synthetic().to_csv(tmp_path / "AAPL.csv")
    monkeypatch.setenv("BACKTESTER_SAMPLE_DIR", str(tmp_path))

    def no_network(*args, **kwargs):
        raise price_data.PriceDownloadError("Could not download: no network in tests")

    monkeypatch.setattr(price_data, "fetch_prices", no_network)
    st.cache_data.clear()
    yield
    st.cache_data.clear()



def test_page_renders_with_saved_prices(offline):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert any("prices in USD" in c.value for c in at.caption)
    assert not at.exception
    assert not at.error
    assert any("saved prices" in w.value for w in at.warning)
    labels = [m.label for m in at.metric]
    assert labels == ["Strategy return", "Buy and hold", "Max drawdown", "Sharpe ratio", "Win rate"]
    assert all(m.value for m in at.metric)


def test_sliders_change_the_result(offline):
    at = AppTest.from_file(APP, default_timeout=30).run()
    before = at.metric[0].value
    at.slider[0].set_value(2.0).run()  # buy on every 2% dip instead of 5%
    assert not at.exception
    assert at.metric[0].value != before


def test_unknown_ticker_without_saved_prices_shows_error(offline):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input[0].set_value("ZZZZ").run()
    assert not at.exception
    assert at.error and "Could not download" in at.error[0].value
    assert at.info and "AAPL" in at.info[0].value  # tells the user which tickers have saved data


def test_start_after_end_is_rejected(offline):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.date_input[0].set_value(date.today()).run()
    at.date_input[1].set_value(date(2020, 1, 1)).run()
    assert at.error and "start date" in at.error[0].value


def test_charts_have_expected_traces():
    prices = synthetic()
    r = run_backtest(prices, DipParams())
    fig = price_chart(prices, r.trades, "₹")
    names = [tr.name for tr in fig.data]
    assert names[0] == "Close" and "Buy" in names
    assert fig.layout.yaxis.tickprefix == "₹"
    assert fig.layout.xaxis.hoverformat == "%a %d %b %Y"  # hover shows the exact day, not just month
    eq = equity_chart(r.daily, "S$")
    assert [tr.name for tr in eq.data[::2]] == ["Strategy", "Buy and hold"]
    assert eq.layout.xaxis.hoverformat == eq.layout.xaxis2.hoverformat == "%a %d %b %Y"
    assert eq.layout.yaxis.tickprefix == "S$"


def test_load_sample_filters_dates(tmp_path):
    synthetic().to_csv(tmp_path / "AAPL.csv")
    start, end = date.today() - pd.Timedelta(days=400), date.today() - pd.Timedelta(days=100)
    df = price_data.load_sample("aapl", start, end, sample_dir=tmp_path)
    assert df.index[0] >= pd.Timestamp(start) and df.index[-1] <= pd.Timestamp(end)
    with pytest.raises(price_data.PriceDataError):
        price_data.load_sample("MSFT", start, end, sample_dir=tmp_path)


def test_singapore_ticker_shows_singapore_dollars(tmp_path, monkeypatch):
    synthetic().to_csv(tmp_path / "D05.SI.csv")
    monkeypatch.setenv("BACKTESTER_SAMPLE_DIR", str(tmp_path))

    def no_network(*args, **kwargs):
        raise price_data.PriceDownloadError("no network in tests")

    monkeypatch.setattr(price_data, "fetch_prices", no_network)
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.text_input[0].set_value("D05.SI").run()
    assert not at.exception and not at.error
    assert any("prices in SGD" in c.value for c in at.caption)
    assert at.number_input[0].label == "Starting capital (S$)"
    st.cache_data.clear()
