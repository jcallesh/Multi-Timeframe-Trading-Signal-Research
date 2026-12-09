'''
===============================================================================
Name        : test_app.py
Author      : Juan Calles Hansen
Description : Tests of the API in app.py. They replace the Yahoo download with
              synthetic prices, so they run without internet

example:
    pytest -q
===============================================================================
'''

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import trading
from app import app

client = TestClient(app)

SEEDS = {"TSLA": 0, "SPY": 1}   # the only symbols the fake Yahoo knows
STATS = {"total return", "volatility", "sharpe", "max drawdown", "trades", "fees", "time in market"}


def fake_download(symbol, interval, period):
    """Stands in for trading.download with a random walk of 1,000 hourly bars."""
    if symbol not in SEEDS:
        # Same error as trading.download when Yahoo has no data
        raise ValueError(f"no {interval} data for {symbol}")
    rng = np.random.default_rng(SEEDS[symbol])
    index = pd.date_range("2025-01-02 09:30", periods=1_000, freq="h")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(index))))
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1_000},
                      index=index)
    df["ret"] = np.log(df["Close"]).diff()
    return df.dropna()


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    # autouse=True runs this before every test, so no test reaches Yahoo
    monkeypatch.setattr(trading, "download", fake_download)


def test_backtest():
    response = client.get("/backtest/TSLA")
    assert response.status_code == 200
    table = response.json()
    assert list(table) == ["SPY buy & hold", "TSLA buy & hold", "SMA cross", "Momentum", "Mean reversion"]
    for row in table.values():
        assert set(row) == STATS


def test_signals():
    response = client.get("/signals/TSLA")
    assert response.status_code == 200
    signals = response.json()["signals"]
    assert set(signals) == set(trading.RULES)
    for value in signals.values():
        assert value in (-1, 0, 1)


def test_unknown_symbol():
    response = client.get("/signals/NOEXISTE")
    assert response.status_code == 404
