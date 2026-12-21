"""Smoke test: confirms the environment and packages are installed correctly."""


def test_packages_import():
    import pandas, numpy, yfinance, plotly, streamlit  # noqa: F401


def test_project_packages_import():
    import data, engine  # noqa: F401
