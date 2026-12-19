"""Deterministic simulated prices, shared by both MCP servers in demo mode.

Both servers generate the same path for a given (symbol, day), so a failover in demo mode
returns consistent prices. Simulated data is always labelled source="synthetic" and is
blocked by governance unless demo mode is switched on.
"""
import hashlib
import math
import os
import time
from datetime import date, timedelta

import numpy as np

BASES = {"AAPL": 190, "MSFT": 420, "GOOGL": 170, "AMZN": 185, "NVDA": 140, "TSLA": 250, "META": 520, "JPM": 200,
         "KO": 62, "JNJ": 155, "XOM": 115, "WMT": 70, "NFLX": 650, "AMD": 160}


def series(symbol, days):
    """(dates, closes) for the last `days` trading days of a 500-day simulated path."""
    seed = int(hashlib.sha256(f"{symbol}{date.today()}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    r = rng.normal(float(os.environ.get("MARKET_DRIFT", "0.0004")), 0.014, 500)
    base = BASES.get(symbol, 50 + seed % 400) * (1 + ((seed % 100) - 50) / 1000)
    walk = np.cumsum(r)
    prices = base * np.exp(walk - walk[-1])
    dates = [(date.today() - timedelta(days=499 - i)).isoformat() for i in range(500)]
    return dates[-days:], [round(float(x), 2) for x in prices[-days:]]


def live_price(symbol, last_close):
    """Small intraday wobble around the last close so the demo portfolio shows moving P&L."""
    phase = int(hashlib.sha256(symbol.encode()).hexdigest()[:4], 16) / 65535 * 6.283
    return round(last_close * (1 + 0.003 * math.sin(time.time() / 1800 * 6.283 + phase)), 2)
