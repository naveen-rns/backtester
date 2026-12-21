# Strategy backtester

A web app for backtesting rule-based trading strategies on daily stock prices,
with a focus on correctness: no look-ahead bias, realistic trading costs and clear risk stats.

First strategy: **buy the dip** — buy in steps on each 5% dip, sell when price is 25% above the
average buy price, stop out when price falls 25% below the first buy.

## Project layout

```
data/      price download (yfinance) + saved sample prices used if Yahoo is unreachable
engine/    backtest logic and metrics (no Streamlit code)
ui/        Plotly charts (no Streamlit code)
scripts/   save_samples.py: refresh the saved sample prices
tests/     unit tests, correctness properties, and headless tests of the app page
app.py     Streamlit UI
```

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                        # offline tests
pytest -m network             # live Yahoo download
python scripts/save_samples.py   # refresh saved prices in data/samples/
streamlit run app.py
```

## Status

- [x] 1. Project setup
- [x] 2. Price data
- [x] 3. Backtest engine
- [x] 4. Correctness tests
- [x] 5. Metrics
- [x] 6. Streamlit UI
- [ ] 7. Deploy
