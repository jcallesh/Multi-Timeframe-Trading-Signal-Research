'''
===============================================================================
Name        : app.py
Author      : Juan Calles Hansen
Description : A small FastAPI app that serves the signals and the backtest of
              trading.py

example:
    uvicorn app:app --reload
    then open http://127.0.0.1:8000/docs
===============================================================================
'''

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse

import trading

logger = logging.getLogger(__name__)
INDEX_FILE = Path(__file__).parent / "index.html"

app = FastAPI(title="Multi-timeframe trading signals")


def _call_provider(action, context: str):
    """Run a call that downloads from Yahoo Finance and turn its errors into HTTP codes."""
    try:
        return action()
    except trading.OtherHours as error:
        # The symbol exists but cannot be compared with SPY, so it is not a 404
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        # download() and validation raise ValueError when Yahoo has no usable data
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Exception as error:
        # Anything else means Yahoo did not answer or an unexpected provider failure occurred
        logger.exception("Provider failure while serving %s", context)
        raise HTTPException(
            status_code=503,
            detail="Yahoo Finance is not available, try again later",
        ) from error


@app.get("/", include_in_schema=False)
def index():
    """Serve the single-page dashboard."""
    return FileResponse(INDEX_FILE)


@app.get("/health")
def health():
    """A short answer while the server is up."""
    return {"status": "ok"}


@app.get("/signals/{symbol}")
def signals(symbol: str):
    """The signal of each rule on the last hourly bar (+1 long, -1 short, 0 out)."""
    sym = symbol.upper()
    return _call_provider(lambda: trading.latest_signals(sym), f"signals/{sym}")


@app.get("/backtest/{symbol}")
def backtest(
    symbol: str,
    response: Response,
    risk_free_rate: float = Query(default=0.0, ge=0.0, le=1.0),
    slippage_bps: float = Query(default=0.0, ge=0.0, le=500.0),
):
    """The stats of each strategy on the test part (the last 30% of the hourly bars)."""
    sym = symbol.upper()
    table, meta = _call_provider(
        lambda: trading.run_backtest_with_meta(
            sym,
            slippage_bps=slippage_bps,
            risk_free_rate=risk_free_rate,
        ),
        f"backtest/{sym}",
    )
    response.headers["X-Test-Start"] = meta["test_start"]
    response.headers["X-Test-End"] = meta["test_end"]
    response.headers["X-Test-Bars"] = str(meta["test_bars"])
    response.headers["X-Fee"] = str(meta["fee"])
    response.headers["X-Slippage-Bps"] = str(meta["slippage_bps"])
    response.headers["X-Risk-Free-Rate"] = str(meta["risk_free_rate"])
    return table


@app.get("/bars/{symbol}")
def bars(symbol: str):
    """Recent hourly OHLCV bars (60d) for charting."""
    sym = symbol.upper()
    return _call_provider(lambda: trading.latest_bars(sym), f"bars/{sym}")