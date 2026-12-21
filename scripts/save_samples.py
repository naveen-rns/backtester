"""Download real prices for a few tickers and save them to data/samples/ (committed to git).

The app falls back to these when Yahoo can't be reached, so the public demo never shows an error.
Run from the project root, on a machine that can reach Yahoo:

    python scripts/save_samples.py
"""

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.prices import SAMPLE_DIR, fetch_prices, save_prices_csv  # noqa: E402

TICKERS = ["AAPL", "MSFT", "NVDA", "SPY", "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]
START = date(2015, 1, 1)


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        df = fetch_prices(ticker, START, date.today())
        save_prices_csv(df, SAMPLE_DIR / f"{ticker}.csv")
        print(f"{ticker:12s} {len(df):5d} days  {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")


if __name__ == "__main__":
    main()
