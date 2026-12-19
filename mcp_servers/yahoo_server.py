"""MCP Server 1 (PRIMARY) - market data from Yahoo Finance (yfinance).

Official MCP Python SDK. Tools: get_history, get_quote. Runs over stdio (launched by the gateway) or as a
network service with `--http` (see _serve.py). Tools are async and run the blocking provider call in a worker
thread, so several symbols are fetched in parallel; a per-symbol lock stops two callers fetching the same symbol twice.

MARKET_PROVIDER=synthetic switches to simulated prices (tests and CI only).
MARKET_FAIL=1 makes every tool fail; used by tests and to demonstrate failover.
"""
import asyncio
import os
import re
import threading
import time
from datetime import datetime, timezone

from mcp.server.fastmcp import FastMCP

import _serve
import synthetic

mcp = FastMCP("market-yahoo", transport_security=_serve.security())
PROVIDER = os.environ.get("MARKET_PROVIDER", "yfinance")
HISTORY_CACHE_SECONDS = 300      # daily bars change once a day
QUOTE_CACHE_SECONDS = 15
_HIST, _QUOTE = {}, {}
_LOCKS, _GUARD = {}, threading.Lock()


def _lock(key):
    with _GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def _check(symbol, days):
    if os.environ.get("MARKET_FAIL") == "1":
        raise RuntimeError("Yahoo Finance server: simulated outage (MARKET_FAIL=1)")
    if not re.fullmatch(r"[A-Z]{1,5}", symbol):
        raise ValueError("invalid symbol")
    if not 5 <= days <= 500:
        raise ValueError("days must be 5..500")


def _history(symbol, days):
    if PROVIDER != "yfinance":
        d, c = synthetic.series(symbol, days)
        return d, c, "synthetic"
    import yfinance as yf
    with _lock("h" + symbol):
        hit = _HIST.get(symbol)
        if not hit or time.time() - hit[0] > HISTORY_CACHE_SECONDS:
            h = yf.Ticker(symbol).history(period="2y", auto_adjust=True)["Close"].dropna()
            if len(h) < 30:
                raise RuntimeError(f"Yahoo Finance returned too little data for {symbol}")
            hit = _HIST[symbol] = (time.time(), [d.strftime("%Y-%m-%d") for d in h.index],
                                   [round(float(x), 2) for x in h.values])
    return hit[1][-days:], hit[2][-days:], "yfinance"


def _quote(symbol):
    """Latest traded price (fast_info). Falls back to the last daily close and says so in `basis`."""
    if PROVIDER != "yfinance":
        d, c, src = _history(symbol, 30)
        return synthetic.live_price(symbol, c[-1]), d[-1], src, "simulated"
    import yfinance as yf
    with _lock("q" + symbol):
        hit = _QUOTE.get(symbol)
        if hit and time.time() - hit[0] < QUOTE_CACHE_SECONDS:
            return hit[1]
        try:
            px = float(yf.Ticker(symbol).fast_info["last_price"])
            if not px > 0:
                raise ValueError("no price")
            out = (round(px, 2), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "yfinance", "live")
        except Exception:
            d, c, src = _history(symbol, 30)
            out = (c[-1], d[-1], src, "last_close")
        _QUOTE[symbol] = (time.time(), out)
        return out


@mcp.tool()
async def get_history(symbol: str, days: int = 120) -> dict:
    """Daily closing prices for a US ticker (oldest first)."""
    _check(symbol, days)
    dates, closes, src = await asyncio.to_thread(_history, symbol, days)
    return {"symbol": symbol, "dates": dates, "closes": closes, "source": src}


@mcp.tool()
async def get_quote(symbol: str) -> dict:
    """Latest available price for a US ticker."""
    _check(symbol, 30)
    price, as_of, src, basis = await asyncio.to_thread(_quote, symbol)
    return {"symbol": symbol, "price": price, "as_of": as_of, "source": src, "basis": basis}


if __name__ == "__main__":
    _serve.serve(mcp)
