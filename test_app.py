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
STATS = {
    "total return",
    "gross return",
    "cost drag",
    "volatility",
    "sharpe",
    "max drawdown",
    "trades",
    "fees",
    "time in market",
}
BAR_KEYS = {"Datetime", "Open", "High", "Low", "Close", "Volume"}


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
    trading.clear_cache()
    monkeypatch.setattr(trading, "download", fake_download)


def test_index_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Multi-Timeframe Trading Signals" in response.text


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_backtest():
    response = client.get("/backtest/TSLA")
    assert response.status_code == 200
    assert response.headers["X-Test-Bars"] == "300"
    table = response.json()
    assert list(table) == ["SPY buy & hold", "TSLA buy & hold", "SMA cross", "Momentum", "Mean reversion"]
    for row in table.values():
        assert set(row) == STATS
        assert row["cost drag"] == pytest.approx(row["gross return"] - row["total return"], abs=1e-12)


def test_backtest_with_cost_and_rf_params():
    base = client.get("/backtest/TSLA").json()["SMA cross"]
    stressed = client.get("/backtest/TSLA?slippage_bps=10&risk_free_rate=0.04").json()["SMA cross"]
    assert stressed["fees"] > base["fees"]
    assert stressed["total return"] < base["total return"]
    assert stressed["sharpe"] < base["sharpe"]


def test_signals():
    response = client.get("/signals/TSLA")
    assert response.status_code == 200
    signals = response.json()["signals"]
    assert set(signals) == set(trading.RULES)
    for value in signals.values():
        assert value in (-1, 0, 1)


def test_bars():
    response = client.get("/bars/TSLA")
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 999
    assert set(rows[0]) == BAR_KEYS


def test_bars_unknown_symbol():
    response = client.get("/bars/NOEXISTE")
    assert response.status_code == 404


def test_bars_provider_unavailable(monkeypatch):
    def broken_download(symbol, interval, period):
        raise RuntimeError("Yahoo timed out")

    monkeypatch.setattr(trading, "download", broken_download)
    response = client.get("/bars/TSLA")
    assert response.status_code == 503


def test_unknown_symbol():
    response = client.get("/signals/NOEXISTE")
    assert response.status_code == 404


def test_backtest_no_lookahead():
    index = pd.date_range("2025-01-02 09:30", periods=4, freq="h")
    df = pd.DataFrame({"ret": [0.05, 0.02, -0.01, 0.0]}, index=index)
    signal = pd.Series([1.0, 1.0, 0.0, 0.0], index=index)

    bt = trading.backtest(signal, df, fee=0.0)
    # Signal seen at bar 0 close is executed on bar 1, not bar 0
    assert bt["position"].iloc[0] == 0.0
    assert bt["equity"].iloc[0] == pytest.approx(trading.CAPITAL)
    assert bt["position"].iloc[1] == 1.0
    assert bt["equity"].iloc[1] == pytest.approx(trading.CAPITAL * np.exp(0.02))


def test_backtest_reversal_charges_two_fees():
    index = pd.date_range("2025-01-02 09:30", periods=4, freq="h")
    df = pd.DataFrame({"ret": [0.0, 0.0, 0.0, 0.0]}, index=index)
    signal = pd.Series([1.0, -1.0, -1.0, -1.0], index=index)

    bt = trading.backtest(signal, df, fee=5.0)
    assert bt["trades"].tolist() == [0, 1, 2, 0]
    assert bt["cost"].sum() == pytest.approx(15.0)
    assert bt["equity"].iloc[-1] == pytest.approx(trading.CAPITAL - 15.0)


def test_stats_flat_strategy_sharpe_is_none():
    index = pd.date_range("2025-01-02 09:30", periods=5, freq="h")
    df = pd.DataFrame({"ret": [0.01, -0.02, 0.03, -0.01, 0.0]}, index=index)
    signal = pd.Series(0.0, index=index)

    result = trading.stats(trading.backtest(signal, df))
    assert result["sharpe"] is None
    assert result["max drawdown"] == 0.0
    assert result["total return"] == 0.0
    assert result["fees"] == 0.0


def test_stats_max_drawdown_includes_initial_capital():
    index = pd.date_range("2025-01-02 09:30", periods=3, freq="h")
    # First bar drops 10% immediately from initial CAPITAL
    df = pd.DataFrame({"ret": [0.0, np.log(0.9), 0.0]}, index=index)
    signal = pd.Series([1.0, 1.0, 1.0], index=index)

    result = trading.stats(trading.backtest(signal, df, fee=0.0))
    assert result["max drawdown"] == pytest.approx(-0.10)


def test_stats_net_vs_gross_return_and_slippage():
    index = pd.date_range("2025-01-02 09:30", periods=3, freq="h")
    df = pd.DataFrame({"ret": [0.0, 0.01, 0.0]}, index=index)
    signal = pd.Series([1.0, 1.0, 0.0], index=index)

    bt = trading.backtest(signal, df, fee=5.0, slippage_bps=10.0)
    result = trading.stats(bt)
    assert result["gross return"] > result["total return"]
    assert result["cost drag"] == pytest.approx(result["gross return"] - result["total return"], abs=1e-12)
    assert result["fees"] == pytest.approx(5.0 + trading.CAPITAL * 0.001, abs=1e-9)


def test_backtest_other_hours(monkeypatch):
    def download_on_the_hour(symbol, interval, period):
        # Like BTC-USD, whose hourly bars start on the hour while SPY bars start at :30
        if symbol == "BTC-USD":
            df = fake_download("TSLA", interval, period)
            df.index = df.index + pd.Timedelta(minutes=30)
            return df
        return fake_download(symbol, interval, period)

    monkeypatch.setattr(trading, "download", download_on_the_hour)
    response = client.get("/backtest/BTC-USD")
    assert response.status_code == 422
    assert "same hours" in response.json()["detail"]


def test_backtest_rejects_short_intersection(monkeypatch):
    def short_download(symbol, interval, period):
        index = pd.date_range("2025-01-02 09:30", periods=20, freq="h")
        return pd.DataFrame(
            {"Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0, "Volume": 100, "ret": 0.0},
            index=index,
        )

    monkeypatch.setattr(trading, "download", short_download)
    response = client.get("/backtest/TSLA")
    assert response.status_code == 404
