# Multi-Timeframe Trading Signal Research

A small study project on trading signals. It trades TSLA on hourly bars and uses the daily chart as context.

**The question.** Can a few simple rules on the hourly chart beat simply holding SPY once fees are paid?

**The short answer.** No. On the test period, which no rule or setting was chosen on, none of the strategies beat holding SPY. The best one, mean reversion, reached a Sharpe ratio of 0.29 with its default settings and 0.61 with the settings chosen on the train part, against 0.99 for SPY. The project is about how to test an idea honestly.

## What the study does

`research_pipeline.ipynb` goes in order, and each step adds one idea on top of the previous one.

1. Download hourly TSLA and SPY bars and daily TSLA bars from Yahoo Finance.
2. Build a daily trend state (up, down or neutral) from the 20-day moving average.
3. Define three simple rules: SMA crossover, momentum and mean reversion.
4. Backtest each rule bar by bar on a 10,000 dollar account, with a flat fee of 5 dollars per trade.
5. Pick each rule's settings on the train part and score them on the test part.
6. Test whether the daily trend helps, first as a diagnostic and then as a filter.
7. Size positions by recent volatility.
8. Train a small machine learning model (scikit-learn `HistGradientBoostingClassifier`) that predicts whether the price will be higher 20 hours later.
9. Compare everything with buying and holding SPY over the same test hours.

`plot_chart.ipynb` draws a market chart with candles, moving averages and the levels of the previous day.

## How the study avoids looking into the future

- A signal seen at the close of bar `t` is traded on bar `t+1`.
- Each hourly bar only sees the daily trend state of the previous day, because the current day's close is not known yet.
- The split is in time order. The first 70% of the bars is used for training and for choosing settings. The last 30% is only used for scoring.
- The machine learning labels look 20 hours ahead. The last 20 labels of the train part would look into the test part, so they are dropped before training.
- Every trade pays a 5 dollar fee, and a reversal from long to short counts as two trades.
- The benchmark is SPY on exactly the same hours.

## Results

These numbers come from the run saved in the notebook, with 5,075 hourly bars from 2023-12-04 to 2026-10-30. The table covers the test period only, which is the last 30% of the bars.

| Strategy | Total return | Sharpe | Max drawdown | Trades |
|---|---:|---:|---:|---:|
| SPY buy & hold | +11.8% | 0.99 | -9.6% | 1 |
| TSLA buy & hold | -15.9% | -0.45 | -39.5% | 1 |
| SMA cross | -10.0% | -0.27 | -30.1% | 41 |
| Momentum | -58.2% | -2.26 | -63.1% | 197 |
| Mean reversion | +9.1% | 0.29 | -31.0% | 257 |
| SMA cross + daily filter | -13.6% | -0.38 | -32.1% | 45 |
| SMA cross + volatility sizing | -13.5% | -0.50 | -27.2% | 72 |
| ML model | -37.9% | -1.51 | -54.6% | 531 |

## What I learned

- **Good results on the train part did not carry over.** Momentum had a Sharpe of 1.17 on the train part and -2.26 on the test part.
- **The daily trend filter was mixed.** It helped momentum (Sharpe from -2.26 to -1.35) but hurt the SMA crossover and mean reversion.
- **Volatility sizing lowered the risk but not the result.** It reduced the max drawdown of every rule, but it also lowered every Sharpe ratio.
- **Accuracy alone can fool you.** The ML model was right 44.8% of the time on the test part, while 47.7% of the bars went up. It did worse than always guessing "down", and its 531 trades cost 2,655 dollars in fees.
- **Fees matter.** Mean reversion paid 1,285 dollars in fees on a 10,000 dollar account.
- **Two years of hourly data is short.** The more rules and settings you try, the more likely one of them looks good by chance.

## Limitations

- The data comes live from Yahoo Finance, so the numbers change every time you run the notebook. The table above is the saved run.
- Yahoo Finance only gives about two years of hourly data, which is the main limit of the study.
- The study uses one stock, one test period and a flat fee, with no slippage model.

## How to run

```
pip install -r requirements.txt
jupyter notebook
```

Then open `research_pipeline.ipynb` and run the cells from top to bottom.

## API

`trading.py` holds the functions of the notebook, and `app.py` serves two of them with FastAPI.

| Endpoint | What it returns |
|---|---|
| `GET /signals/{symbol}` | The signal of each rule on the last hourly bar (+1 long, -1 short, 0 out) |
| `GET /backtest/{symbol}` | The stats of each rule on the test part, next to buying and holding the symbol and SPY |

A symbol that Yahoo Finance does not know gets a 404. If Yahoo Finance does not answer, the API returns a 503.

Start the server from the repo folder.

```
uvicorn app:app --reload
```

It also runs in Docker.

```
docker build -t trading-api .
docker run -p 8000:8000 trading-api
```

Then open http://127.0.0.1:8000/docs to try both endpoints, or call them from a terminal.

```
curl http://127.0.0.1:8000/signals/TSLA
curl http://127.0.0.1:8000/backtest/TSLA
```

The first call returns something like this.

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
