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

from fastapi import FastAPI, HTTPException

import trading

app = FastAPI(title="Multi-timeframe trading signals")


@app.get("/signals/{symbol}")
def signals(symbol: str):
    """The signal of each rule on the last hourly bar (+1 long, -1 short, 0 out)."""
    try:
        return trading.latest_signals(symbol.upper())
    except ValueError as error:
        # download() raises ValueError when Yahoo has no data for the symbol
        raise HTTPException(status_code=404, detail=str(error))
    except Exception:
        # Anything else means Yahoo did not answer (network, rate limit), so the client can try later
        raise HTTPException(status_code=503, detail="Yahoo Finance is not available, try again later")


@app.get("/backtest/{symbol}")
def backtest(symbol: str):
    """The stats of each strategy on the test part (the last 30% of the hourly bars)."""
    try:
        return trading.run_backtest(symbol.upper())
    except ValueError as error:
        # download() raises ValueError when Yahoo has no data for the symbol
        raise HTTPException(status_code=404, detail=str(error))
    except Exception:
        # Anything else means Yahoo did not answer (network, rate limit), so the client can try later
        raise HTTPException(status_code=503, detail="Yahoo Finance is not available, try again later")

