'''
===============================================================================
Name        : trading.py
Author      : Juan Calles Hansen
Description : The rules and the backtest of research_pipeline.ipynb, used by
              the API in app.py. The backtest also takes slippage and a
              risk-free rate

example:
    from trading import run_backtest
    run_backtest("TSLA")
===============================================================================
'''

import time

import numpy as np
import pandas as pd
import yfinance as yf

BENCHMARK = "SPY"

CAPITAL = 10_000.0
FEE = 5.0
BARS_PER_YEAR = 252 * 7   # ~7 regular-session hourly bars/day for US equities (last bar is 30 min)
TEST_SHARE = 0.30         # the last 30% of the data is kept for testing
MIN_TEST_BARS = 30        # minimum overlapping bars required to score a test window
CACHE_TTL_SECONDS = 50    # a bit less than the 1-minute refresh of the dashboard, so each refresh gets new bars

_cache: dict[tuple[str, str, str], tuple[float, pd.DataFrame]] = {}


class OtherHours(ValueError):
    """The symbol has data, but none of its hourly bars falls on the hours of the benchmark."""


def clear_cache():
    """Clear the in-memory Yahoo Finance download cache."""
    _cache.clear()


def download(symbol, interval, period):
    key = (symbol.upper(), interval, period)
    now = time.monotonic()
    cached = _cache.get(key)
    if cached is not None and (now - cached[0]) < CACHE_TTL_SECONDS:
        return cached[1].copy()

    df = yf.Ticker(key[0]).history(period=period, interval=interval, auto_adjust=True)
    # Yahoo answers an unknown symbol with an empty table, so we stop here (same check as plot_chart.ipynb)
    if df.empty:
        raise ValueError(f"no {interval} data for {key[0]}")
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df["ret"] = np.log(df["Close"]).diff()
    df = df.dropna()
    if df.empty:
        raise ValueError(f"not enough {interval} data for {key[0]}")

    _cache[key] = (now, df)
    return df.copy()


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


def backtest(signal, df, fee=FEE, slippage_bps=0.0):
    """A signal seen at the close of bar t is traded on bar t+1. Equity is kept with and without costs."""
    if df.empty:
        raise ValueError("cannot run backtest on empty price data")
    if fee < 0 or slippage_bps < 0:
        raise ValueError("fee and slippage_bps must be non-negative")

    position = signal.shift(1).fillna(0.0).astype(float)
    prev_pos = position.shift(1).fillna(0.0)
    delta = (position - prev_pos).abs()

    changed = delta > 0
    reversed_ = (position * prev_pos) < 0
    trades = changed.astype(int) + reversed_.astype(int)

    # Simple returns, because a short earns -R on each bar and exp(-r) - 1 = -R / (1 + R) would overstate it
    bar_ret = np.exp(df["ret"].to_numpy()) - 1.0
    pos_arr = position.to_numpy()
    trade_arr = trades.to_numpy()
    delta_arr = delta.to_numpy()
    slippage_rate = slippage_bps / 10_000.0

    gross_equity = np.empty(len(df), dtype=float)
    equity = np.empty(len(df), dtype=float)
    costs = np.empty(len(df), dtype=float)
    gross_val = float(CAPITAL)
    net_val = float(CAPITAL)

    for i in range(len(df)):
        # Charge execution cost before applying bar i return so spent cash does not compound
        cost = float(fee * trade_arr[i] + net_val * delta_arr[i] * slippage_rate)
        charged = min(cost, net_val)
        net_val = max(net_val - charged, 0.0) * (1.0 + pos_arr[i] * bar_ret[i])
        net_val = max(net_val, 0.0)
        gross_val = max(gross_val * (1.0 + pos_arr[i] * bar_ret[i]), 0.0)

        costs[i] = charged
        gross_equity[i] = gross_val
        equity[i] = net_val

    return pd.DataFrame(
        {
            "position": position,
            "trades": trades,
            "cost": costs,
            "gross_equity": gross_equity,
            "equity": equity,
        },
        index=df.index,
    )


def stats(bt, risk_free_rate=0.0):
    """The stats of a backtest. The Sharpe ratio uses simple returns over the risk-free rate."""
    if bt.empty:
        raise ValueError("cannot compute stats on an empty backtest")

    eq = bt["equity"]
    prev_eq = eq.shift(1).fillna(CAPITAL)
    ret = ((eq - prev_eq) / prev_eq.replace(0.0, np.nan)).dropna()

    rf_per_bar = (1.0 + risk_free_rate) ** (1.0 / BARS_PER_YEAR) - 1.0
    excess = ret - rf_per_bar
    std = float(ret.std()) if len(ret) >= 2 else 0.0
    sharpe = (
        float(excess.mean() / std * np.sqrt(BARS_PER_YEAR))
        if std > 0.0 and np.isfinite(std)
        else None
    )

    # Include initial CAPITAL as starting peak so a first-bar loss counts in max drawdown
    peak = eq.cummax().clip(lower=CAPITAL)
    max_dd = float((eq / peak - 1.0).min())

    total_ret = float(eq.iloc[-1] / CAPITAL - 1.0)
    gross_ret = float(bt["gross_equity"].iloc[-1] / CAPITAL - 1.0) if "gross_equity" in bt.columns else total_ret
    fees = float(bt["cost"].sum()) if "cost" in bt.columns else float(bt["trades"].sum() * FEE)

    return {
        "total return": total_ret,
        "gross return": gross_ret,
        "cost drag": float(gross_ret - total_ret),
        "volatility": float(std * np.sqrt(BARS_PER_YEAR)),
        "sharpe": sharpe,
        "max drawdown": max_dd,
        "trades": int(bt["trades"].sum()),
        "fees": fees,
        "time in market": float((bt["position"] != 0).mean()),
    }


def latest_bars(symbol, interval="1h", period="60d"):
    """Recent bars for the chart. The index is called Datetime for hourly bars and Date for daily ones."""
    df = download(symbol, interval, period)
    time_col = df.index.name or "index"
    records = df.reset_index()
    records["Datetime"] = records[time_col].astype(str)
    cols = ["Datetime", "Open", "High", "Low", "Close", "Volume"]
    return records[cols].to_dict("records")


def latest_signals(symbol):
    """What each rule says on the last hourly bar of symbol (+1 long, -1 short, 0 out)."""
    # 60 days (~400 bars) are enough for the 100-bar average, and /bars downloads the same data
    hourly = download(symbol, "1h", "60d")
    # During market hours the last bar is still open, so we return its time with the signals
    return {
        "symbol": symbol,
        "bar": str(hourly.index[-1]),
        "signals": {name: int(rule(hourly).iloc[-1]) for name, rule in RULES.items()},
    }


def run_backtest_with_meta(symbol, fee=FEE, slippage_bps=0.0, risk_free_rate=0.0):
    """Run the test-window backtest and return (stats_by_strategy, evaluation_metadata)."""
    hourly = download(symbol, "1h", "730d")
    bench = download(BENCHMARK, "1h", "730d")

    common = hourly.index.intersection(bench.index)
    if common.empty:
        # Crypto and currencies trade around the clock with bars on the hour, and SPY bars start at :30 in New York
        raise OtherHours(f"{symbol} does not trade on the same hours as {BENCHMARK}, so it has no backtest")
    hourly, bench = hourly.loc[common].copy(), bench.loc[common].copy()

    split = int(len(hourly) * (1 - TEST_SHARE))
    test = hourly.iloc[split:]
    if len(test) < MIN_TEST_BARS:
        raise ValueError(
            f"not enough overlapping hourly bars for {symbol} and {BENCHMARK} "
            f"(got {len(test)}, need at least {MIN_TEST_BARS})"
        )

    results = {
        f"{BENCHMARK} buy & hold": backtest(
            pd.Series(1.0, index=test.index),
            bench.loc[test.index],
            fee=fee,
            slippage_bps=slippage_bps,
        ),
        f"{symbol} buy & hold": backtest(
            pd.Series(1.0, index=test.index),
            test,
            fee=fee,
            slippage_bps=slippage_bps,
        ),
    }

    for name, rule in RULES.items():
        signal = rule(hourly).loc[test.index]
        results[name] = backtest(signal, test, fee=fee, slippage_bps=slippage_bps)

    table = {name: stats(bt, risk_free_rate=risk_free_rate) for name, bt in results.items()}
    meta = {
        "test_start": str(test.index[0]),
        "test_end": str(test.index[-1]),
        "test_bars": len(test),
        "fee": float(fee),
        "slippage_bps": float(slippage_bps),
        "risk_free_rate": float(risk_free_rate),
    }
    return table, meta


def run_backtest(symbol, fee=FEE, slippage_bps=0.0, risk_free_rate=0.0):
    """The stats of each strategy on the test part, next to SPY and symbol buy & hold."""
    table, _ = run_backtest_with_meta(
        symbol,
        fee=fee,
        slippage_bps=slippage_bps,
        risk_free_rate=risk_free_rate,
    )
    return table
