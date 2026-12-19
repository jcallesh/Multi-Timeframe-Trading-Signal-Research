# Multi-Timeframe Trading Signal Research

A small self-study project that tests whether simple rules on hourly TSLA bars can beat holding SPY once fees are paid.

## Content

`plot_chart.ipynb` draws a market chart with candles, moving averages and the levels of the previous day.

`research_pipeline.ipynb` runs the study.

- Hourly TSLA and SPY bars and daily TSLA bars from Yahoo Finance, with TSLA and SPY cut to the same hours.
- Three rules (SMA crossover, momentum and mean reversion) that return +1 (long), -1 (short) or 0 (out) on each bar.
- A bar by bar backtest on a 10,000 dollar account with a flat fee of 5 dollars per trade, scored with the Sharpe ratio, the max drawdown and the fees paid.
- A grid search of the settings of each rule on the train part, compared with the default settings on the test part.
- A daily trend state from the 20-day moving average, used first to compare the next-hour return when it agrees with the signal and then as a filter.
- Position sizing by volatility, with a 30% target and steps of 0.25 so small changes do not pay a fee.
- A `HistGradientBoostingClassifier` from scikit-learn that predicts whether the price will be higher 20 hours later. Its accuracy is compared with always guessing the most common direction.
- Buying and holding SPY over the same test hours as the benchmark for every strategy.

To avoid data leakage

- A signal seen at the close of bar `t` is traded on bar `t+1`.
- Each hourly bar only sees the daily trend state of the previous day.
- The split is in time order. Settings are chosen on the first 70% of the bars and scored on the last 30%.
- The model labels look 20 hours ahead, so the last 20 labels of the train part are dropped.

## Limitations

- The data comes live from Yahoo Finance, so the numbers change every time you run the notebook.
- The study uses one stock, one test period and a flat fee. The API can add slippage, but the notebook does not.

## How to run

```
pip install -r requirements.txt
jupyter notebook
```

Then open `research_pipeline.ipynb` and run the cells from top to bottom.

## API and dashboard

`trading.py` holds the rules and the backtest of the notebook, and `app.py` serves them with FastAPI. The page at `/` draws the hourly chart of any symbol with TradingView Lightweight Charts and shows its signals and its backtest.

| Endpoint | What it returns |
|---|---|
| `GET /` | The dashboard in `index.html` |
| `GET /health` | A short answer while the server is up |
| `GET /bars/{symbol}` | The hourly bars of the last 60 days, for the chart |
| `GET /signals/{symbol}` | The signal of each rule on the last hourly bar (+1 long, -1 short, 0 out) |
| `GET /backtest/{symbol}` | The stats of each rule on the test part, next to buying and holding the symbol and SPY |

`/backtest` also takes a slippage in basis points (`slippage_bps`) and a yearly risk-free rate for the Sharpe ratio (`risk_free_rate`). Its `total return` pays fees and slippage, and `gross return` is the same return before them. The test dates come in the `X-Test-Start` and `X-Test-End` headers.

While the New York market is open and the tab is visible, the page asks for the bars and the signals again every minute and only redraws the last candles. Downloads from Yahoo Finance stay in memory for 50 seconds, so each refresh gets new bars and several tabs share one download. A symbol that Yahoo Finance does not know gets a 404. If Yahoo Finance does not answer, the API returns a 503. Crypto and currencies like BTC-USD trade on other hours than SPY, so `/backtest` answers them with a 422, but the chart and the signals still work.

Start the server from the repo folder.

```
uvicorn app:app --reload
```

It also runs in Docker.

```
docker build -t trading-api .
docker run -p 8000:8000 trading-api
```

Open http://127.0.0.1:8000/ for the dashboard, or http://127.0.0.1:8000/docs to try all endpoints. A call to `/signals/TSLA` returns something like this.

```json
{"symbol": "TSLA", "bar": "2026-12-09 15:30:00-05:00", "signals": {"SMA cross": -1, "Momentum": -1, "Mean reversion": 1}}
```

The tests in `test_app.py` replace the Yahoo Finance download with synthetic prices, so they run without internet.

```
pytest -q
```

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, yfinance, FastAPI, pytest and Docker.

This is for learning only. It is not financial advice.
