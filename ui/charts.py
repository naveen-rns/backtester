"""Plotly figures for the app. Pure functions: data in, figure out (no Streamlit), so they're testable."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from engine.metrics import drawdown_series

BLUE, ORANGE, RED, GREY = "#60A5FA", "#F59E0B", "#F43F5E", "#C9D1DC"
MARKERS = {  # fill reason -> (label, colour, symbol). Shapes differ too, not just colours.
    "buy": ("Buy", BLUE, "circle"),
    "take profit": ("Take profit", ORANGE, "diamond"),
    "stop-loss": ("Stop-loss", RED, "square"),
}


def currency_for(ticker: str) -> str:
    return "₹" if ticker.upper().endswith((".NS", ".BO")) else "$"


def _layout(fig: go.Figure, height: int) -> go.Figure:
    # Colours of the background, grid and text come from Streamlit's theme (light or dark),
    # so only the data colours are set here.
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),  # left: clear of the toolbar
        hovermode="x unified",
    )
    # The axis ticks show months/years; the hover label shows the exact trading day.
    fig.update_xaxes(hoverformat="%a %d %b %Y")
    return fig


def price_chart(prices: pd.DataFrame, trades: pd.DataFrame, ticker: str) -> go.Figure:
    """Closing price with a marker at each fill (placed at the fill price on the fill day)."""
    cur = currency_for(ticker)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=prices.index, y=prices["close"], name="Close", line=dict(color=GREY, width=1.4),
        hovertemplate=f"{cur}%{{y:,.2f}}<extra>Close</extra>",
    ))
    kind = trades["side"].where(trades["side"] == "buy", trades["reason"]) if len(trades) else pd.Series(dtype=str)
    for key, (label, colour, symbol) in MARKERS.items():
        t = trades[kind == key] if len(trades) else trades
        if t.empty:
            continue
        fig.add_trace(go.Scatter(
            x=t["fill_date"], y=t["price"], mode="markers", name=label,
            marker=dict(color=colour, symbol=symbol, size=10, line=dict(color="white", width=1)),
            customdata=t[["shares", "reason"]].to_numpy(),
            hovertemplate=f"{label}: %{{customdata[0]:,}} @ {cur}%{{y:,.2f}}<br>%{{customdata[1]}}<extra></extra>",
        ))
    fig.update_yaxes(tickprefix=cur)
    return _layout(fig, 420)


def equity_chart(daily: pd.DataFrame, ticker: str) -> go.Figure:
    """Portfolio value (strategy vs buy-and-hold) on top, drawdown from peak below."""
    cur = currency_for(ticker)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
    for col, name, colour, dash in [("equity", "Strategy", BLUE, None), ("buy_hold", "Buy and hold", ORANGE, "dash")]:
        fig.add_trace(go.Scatter(
            x=daily.index, y=daily[col], name=name, line=dict(color=colour, width=2, dash=dash),
            hovertemplate=f"{cur}%{{y:,.0f}}<extra>{name}</extra>",
        ), row=1, col=1)
        dd = drawdown_series(daily[col]) * 100
        fig.add_trace(go.Scatter(
            x=daily.index, y=dd, name=f"{name} drawdown", showlegend=False,
            line=dict(color=colour, width=1, dash=dash), fill="tozeroy" if col == "equity" else None,
            fillcolor="rgba(96,165,250,0.15)", hovertemplate="%{y:.1f}%<extra>" + name + " drawdown</extra>",
        ), row=2, col=1)
    fig.update_yaxes(tickprefix=cur, row=1, col=1)
    fig.update_yaxes(ticksuffix="%", title_text="Drawdown", row=2, col=1)
    return _layout(fig, 480)
