'''
===============================================================================
Name        : trading.py
Author      : Juan Calles Hansen
Description : The functions of research_pipeline.ipynb, ready to be used by
              the API in app.py

example:
    from trading import run_backtest
    run_backtest("TSLA")
===============================================================================
'''

import numpy as np
import pandas as pd
import yfinance as yf

BENCHMARK = "SPY"

CAPITAL = 10_000
FEE = 5.0
BARS_PER_YEAR = 252 * 7   # about 7 hourly bars per trading day
TEST_SHARE = 0.30         # the last 30% of the data is kept for testing


def download(symbol, interval, period):
    df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
    # Yahoo answers an unknown symbol with an empty table, so we stop here (same check as plot_chart.ipynb)
    if df.empty:
        raise ValueError(f"no {interval} data for {symbol}")
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df["ret"] = np.log(df["Close"]).diff()
    return df.dropna()


def sma_cross(df, fast=20, slow=100):
    diff = df["Close"].rolling(fast).mean() - df["Close"].rolling(slow).mean()
    return np.sign(diff).fillna(0)


def momentum(df, lookback=60):
    return np.sign(df["Close"].pct_change(lookback)).fillna(0)


def mean_reversion(df, period=20, threshold=0.01):
    gap = df["Close"] / df["Close"].rolling(period).mean() - 1
    signal = pd.Series(0.0, index=df.index)
    signal[gap < -threshold] = 1
    signal[gap > threshold] = -1
    return signal


RULES = {"SMA cross": sma_cross, "Momentum": momentum, "Mean reversion": mean_reversion}


def backtest(signal, df):
    position = signal.shift(1).fillna(0)
    changed = position.diff().fillna(position) != 0
    reversed_ = position * position.shift(1).fillna(0) < 0
    trades = changed.astype(int) + reversed_.astype(int)

    growth = np.exp(position.values * df["ret"].values)
    equity = np.empty(len(df))
    value = CAPITAL
    for i in range(len(df)):
        value = max(value * growth[i] - FEE * trades.iloc[i], 1.0)
        equity[i] = value
    return pd.DataFrame({"position": position, "trades": trades, "equity": equity}, index=df.index)


def stats(bt):
    eq = bt["equity"]
    ret = np.log(eq / eq.shift(1).fillna(CAPITAL))
    return {
        "total return": eq.iloc[-1] / CAPITAL - 1,
        "volatility": ret.std() * np.sqrt(BARS_PER_YEAR),
        "sharpe": ret.mean() / ret.std() * np.sqrt(BARS_PER_YEAR),
        "max drawdown": (eq / eq.cummax() - 1).min(),
        "trades": int(bt["trades"].sum()),
        "fees": bt["trades"].sum() * FEE,
        "time in market": (bt["position"] != 0).mean(),
    }


def latest_signals(symbol):
    """What each rule says on the last hourly bar of symbol (+1 long, -1 short, 0 out)."""
    hourly = download(symbol, "1h", "730d")
    # During market hours the last bar is still open, so we return its time with the signals
    return {
        "symbol": symbol,
        "bar": str(hourly.index[-1]),
        "signals": {name: int(rule(hourly).iloc[-1]) for name, rule in RULES.items()},
    }


def run_backtest(symbol):
    """The stats of each strategy on the test part, like the table in cell 26 of the notebook."""

    hourly = download(symbol, "1h", "730d")
    bench = download(BENCHMARK, "1h", "730d")

    common = hourly.index.intersection(bench.index)
    hourly, bench = hourly.loc[common].copy(), bench.loc[common].copy()

    split = int(len(hourly) * (1 - TEST_SHARE))
    test = hourly.iloc[split:]

    results = {
        f"{BENCHMARK} buy & hold": backtest(
            pd.Series(1.0, index=test.index),
            bench.loc[test.index]
        ),
        f"{symbol} buy & hold": backtest(
            pd.Series(1.0, index=test.index),
            test
        ),
    }

    for name, rule in RULES.items():
        signal = rule(hourly).loc[test.index]
        results[name] = backtest(signal, test)

    return {name: stats(bt) for name, bt in results.items()}
