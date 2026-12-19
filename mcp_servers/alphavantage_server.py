"""MCP Server 2 (BACKUP) - market data from Alpha Vantage.

Official MCP Python SDK. Same tools and the same output format as the Yahoo server (get_history, get_quote),
so the gateway can switch to it transparently. Runs over stdio or as a network service with `--http`.

Free API key: https://www.alphavantage.co/support/#api-key (about 25 requests/day).
To save that quota, one TIME_SERIES_DAILY call per symbol is cached for an hour and serves both tools.
A free key returns at most 100 daily bars.
"""
import asyncio
import os
import re
import threading
import time

import httpx
from mcp.server.fastmcp import FastMCP

import _serve
import synthetic

mcp = FastMCP("market-alphavantage", transport_security=_serve.security())
PROVIDER = os.environ.get("MARKET_PROVIDER", "yfinance")
API_URL = "https://www.alphavantage.co/query"
CACHE_SECONDS = 3600
_CACHE = {}
_LOCKS, _GUARD = {}, threading.Lock()


def _lock(key):
    with _GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def _check(symbol, days):
    if os.environ.get("MARKET_FAIL") == "1":
        raise RuntimeError("Alpha Vantage server: simulated outage (MARKET_FAIL=1)")
    if not re.fullmatch(r"[A-Z]{1,5}", symbol):
        raise ValueError("invalid symbol")
    if not 5 <= days <= 500:
        raise ValueError("days must be 5..500")


def parse_daily(payload, symbol):
    """Turn an Alpha Vantage TIME_SERIES_DAILY response into (dates, closes), oldest first."""
    for key in ("Error Message", "Note", "Information"):
        if key in payload:
            raise RuntimeError(f"Alpha Vantage: {str(payload[key])[:200]}")
    rows = payload.get("Time Series (Daily)") or {}
    if len(rows) < 30:
        raise RuntimeError(f"Alpha Vantage returned too little data for {symbol}")
    dates = sorted(rows)
    return dates, [round(float(rows[d]["4. close"]), 2) for d in dates]


def _series(symbol, days):
    if PROVIDER != "yfinance":                      # simulated path (tests and CI only), same as the primary server
        d, c = synthetic.series(symbol, days)
        return d, c, "synthetic"
    key = os.environ.get("ALPHAVANTAGE_API_KEY", "")
    if not key:
        raise RuntimeError("ALPHAVANTAGE_API_KEY is not set in .env, so the backup data server cannot be used")
    with _lock(symbol):
        hit = _CACHE.get(symbol)
        if not hit or time.time() - hit[0] > CACHE_SECONDS:
            params = {"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "compact", "apikey": key}
            resp = httpx.get(API_URL, params=params, timeout=20)
            resp.raise_for_status()
            dates, closes = parse_daily(resp.json(), symbol)
            hit = _CACHE[symbol] = (time.time(), dates, closes)
    return hit[1][-days:], hit[2][-days:], "alphavantage"


@mcp.tool()
async def get_history(symbol: str, days: int = 120) -> dict:
    """Daily closing prices for a US ticker (oldest first; at most 100 days on a free key)."""
    _check(symbol, days)
    dates, closes, src = await asyncio.to_thread(_series, symbol, days)
    return {"symbol": symbol, "dates": dates, "closes": closes, "source": src}


@mcp.tool()
async def get_quote(symbol: str) -> dict:
    """Latest available price for a US ticker (latest daily close on a free key)."""
    _check(symbol, 30)
    dates, closes, src = await asyncio.to_thread(_series, symbol, 30)
    simulated = src == "synthetic"
    price = synthetic.live_price(symbol, closes[-1]) if simulated else closes[-1]
    return {"symbol": symbol, "price": price, "as_of": dates[-1], "source": src,
            "basis": "simulated" if simulated else "last_close"}


if __name__ == "__main__":
    _serve.serve(mcp)
