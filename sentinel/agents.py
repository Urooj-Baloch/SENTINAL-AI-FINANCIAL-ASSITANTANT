"""The four Sentinel agents. Each runs under an agent contract (ContractRuntime) and can reach
tools only through the MCP gateway.

  1. MarketDataAgent        fetch + validate prices (MCP, with automatic failover between servers)
  2. StockPredictorAgent    multi-factor BUY / SELL / HOLD view, calibrated by a walk-forward backtest
  3. TradeExecutionAgent    paper order, only after a different human approves
  4. Assistant (assistant.py)  read-only question answering over the same tools

Position sizing is NOT an agent. It is deterministic arithmetic (build_proposal + the governance engine), so it
needs no model, no tools and no contract: fewer moving parts and nothing that can hallucinate with money.
"""
import asyncio
import math
import time
from datetime import date, timedelta

import numpy as np
from .contracts import ContractViolation

HISTORY_DAYS = 250      # about a trading year: enough for a 200-day regime filter and a meaningful backtest


class DataIntegrityError(ContractViolation):
    pass


class MarketDataAgent:
    """Fetches history and a quote through the 'market' server group (in parallel). If the primary MCP server fails,
    the gateway answers from the backup, so the pipeline keeps running. The data is then validated."""
    async def run(self, gw, rt, symbol, run_id):
        h, q = await _both(gw.call(rt, "market", "get_history", {"symbol": symbol, "days": HISTORY_DAYS}, run_id),
                           gw.call(rt, "market", "get_quote", {"symbol": symbol}, run_id))
        closes = np.asarray(with_live(h, q), float)
        if len(closes) < 30 or not np.isfinite(closes).all() or (closes <= 0).any():
            raise DataIntegrityError(f"{symbol}: invalid price history")
        age = (date.today() - date.fromisoformat(h["dates"][-1])).days
        if age > 5:                                             # stale-data guard (weekends/holidays tolerated)
            raise DataIntegrityError(f"{symbol}: latest bar is {age} days old")
        if abs(q["price"] - h["closes"][-1]) / h["closes"][-1] > 0.10:   # cross-source sanity check
            raise DataIntegrityError(f"{symbol}: quote disagrees with history by >10%")
        return {"symbol": symbol, "closes": closes.tolist(), "price": q["price"], "source": h["source"],
                "served_by": h.get("served_by"), "quote_served_by": q.get("served_by"), "quote_basis": q.get("basis"), **forecast_dates(h, q)}


def add_trading_days(iso, n):
    """The date n trading days after `iso` (weekends skipped; exchange holidays are not modelled)."""
    d = date.fromisoformat(str(iso)[:10])
    while n > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d.isoformat()


def forecast_dates(h, q):
    """Which day's price the prediction is based on, and which day it is a forecast for."""
    base = str(q["as_of"])[:10] if q.get("basis") == "live" else h["dates"][-1]
    return {"price_date": base, "target_date": add_trading_days(base, H), "made_at": round(time.time())}


def with_live(h, q):
    """Closing prices plus today's live quote as the newest point, so the model sees today's move.
    If the history already has a bar for the quote's day, that bar is replaced by the live price."""
    closes = list(h["closes"])
    if q.get("basis") == "live":
        if str(q.get("as_of", ""))[:10] > h["dates"][-1]:
            closes.append(q["price"])
        else:
            closes[-1] = q["price"]
    return closes


async def _both(a, b):
    """Run two awaitables together; if one fails, still collect the other, then raise the first error."""
    ra, rb = await asyncio.gather(a, b, return_exceptions=True)
    for r in (ra, rb):
        if isinstance(r, BaseException):
            raise r
    return ra, rb


# ---------------------------------------------------------------- prediction
H = 5                     # forecast horizon in trading days
BUY_AT = 0.25             # |signal| needed to leave HOLD
WARMUP = 40               # days of history a backtest point needs
PRIOR = 10                # pseudo-observations pulling a hit rate toward the base rate (stops tiny samples looking skilful)
MIN_EDGE = 0.52           # a BUY/SELL is downgraded to HOLD when its calibrated hit rate is below this
WEIGHTS = {"trend": 0.25, "momentum": 0.25, "cross": 0.15, "regime": 0.15, "reversion": 0.10, "overheat": 0.10}
LABELS = {"trend": "Trend slope", "momentum": "Momentum", "cross": "Moving-average cross", "regime": "Long-term regime",
          "reversion": "Stretch vs 20-day mean", "overheat": "Overbought / oversold"}


def _stats(closes):
    c = np.asarray(closes, float)
    r = np.diff(np.log(c))
    return {"last_price": float(c[-1]), "ma20": float(c[-20:].mean()),
            "vol_daily": float(r[-30:].std()), "momentum_20d": float(c[-1] / c[-21] - 1),
            "period_high": float(c[-60:].max()), "period_low": float(c[-60:].min())}


def _rsi(c, n=14):
    d = np.diff(c[-(n + 1):])
    up, dn = float(d[d > 0].sum()), float(-d[d < 0].sum())
    return 100.0 if dn == 0 else 100.0 - 100.0 / (1.0 + up / dn)


def _factors(c):
    """Six transparent factors, each squashed to [-1, 1]. Uses only the data it is given (no look-ahead)."""
    c = np.asarray(c, float)
    n = len(c)
    r = np.diff(np.log(c))
    vol = float(r[-30:].std()) + 1e-9
    k = min(30, n)
    slope = np.polyfit(np.arange(k), np.log(c[-k:]), 1)[0]
    f = {"trend": math.tanh(6.0 * slope / vol)}
    z = (c[-1] / c[-21] - 1) / (vol * math.sqrt(20))
    if n >= 61:
        z = 0.5 * (z + (c[-1] / c[-61] - 1) / (vol * math.sqrt(60)))
    f["momentum"] = math.tanh(z / 1.5)
    f["cross"] = math.tanh(2.0 * (c[-10:].mean() - c[-30:].mean()) / c[-1] / (vol * math.sqrt(10)))
    if n >= 100:
        f["regime"] = math.tanh((c[-1] / c[-min(n, 200):].mean() - 1) / (vol * math.sqrt(20)))
    f["reversion"] = -math.tanh((c[-1] - c[-20:].mean()) / (c[-20:].std() + 1e-9) / 2)
    rsi = _rsi(c)
    f["overheat"] = -max(0.0, (rsi - 70) / 30) + max(0.0, (30 - rsi) / 30)
    return f, vol, r


def _signal(c):
    """Weighted factor vote in [-1, 1], shrunk when volatility is spiking (a risk-off damper)."""
    f, vol, r = _factors(c)
    s = sum(WEIGHTS[k] * v for k, v in f.items()) / sum(WEIGHTS[k] for k in f)
    v_long = float(r[-90:].std()) + 1e-9 if len(r) >= 90 else vol
    return float(s / (1.0 + max(0.0, vol / v_long - 1.5))), {k: float(v) for k, v in f.items()}


def _walk_forward(c):
    """Replay the model through history: at each past day use only the data up to that day, then compare with what
    the price really did over the next H days. Returns (signals, forward_returns)."""
    sig, fwd = [], []
    for t in range(WARMUP, len(c) - H):
        sig.append(_signal(c[:t + 1])[0])
        fwd.append(c[t + H] / c[t] - 1)
    return np.asarray(sig), np.asarray(fwd)


def _calibrate(sig, fwd, side):
    """How often was a signal like today's right, on this stock? Shrunk toward the base rate. side: +1 BUY, -1 SELL, 0 none."""
    base_up = float((fwd > 0).mean()) if len(fwd) else 0.5
    if side == 0 or not len(fwd):
        return {"n": 0, "hits": 0, "hit_rate": None, "p": base_up, "base_rate": round(base_up, 3), "avg_return": 0.0}
    mask = sig > BUY_AT if side > 0 else sig < -BUY_AT
    wins = (fwd[mask] > 0) if side > 0 else (fwd[mask] < 0)
    m, w = int(mask.sum()), int(wins.sum())
    base = base_up if side > 0 else 1 - base_up
    return {"n": m, "hits": w, "hit_rate": round(w / m, 3) if m else None, "p": (w + PRIOR * base) / (m + PRIOR),
            "base_rate": round(base, 3), "avg_return": float(fwd[mask].mean()) if m else 0.0}


class StockPredictorAgent:
    """Multi-factor ensemble whose confidence is EARNED, not asserted: the stated probability is the walk-forward hit
    rate of the same signal on the same stock, shrunk toward the base rate. A signal that has not worked recently
    on this stock is downgraded to HOLD."""
    def run(self, rt, b):
        c = np.asarray(b["closes"], float)
        n = len(c)
        st = _stats(c)
        s, f = _signal(c)
        sig, fwd = _walk_forward(c)
        side = 1 if s > BUY_AT else -1 if s < -BUY_AT else 0
        bt = _calibrate(sig, fwd, side)
        direction = "BUY" if side > 0 else "SELL" if side < 0 else "HOLD"
        gated = side != 0 and bt["p"] < MIN_EDGE
        if gated:
            direction = "HOLD"
        base_up = _calibrate(sig, fwd, 0)["p"]
        p_up = bt["p"] if side > 0 else (1 - bt["p"]) if side < 0 else base_up
        if direction == "HOLD":
            conf = 0.5 + 0.3 * (1 - min(1.0, abs(s) / BUY_AT))
        else:
            conf = min(0.92, 0.5 * bt["p"] + 0.5 * (0.5 + 0.5 * abs(s))) * (0.85 + 0.15 * min(1.0, bt["n"] / 20))
        confidence = round(conf * min(1.0, n / 60), 3)
        slope = np.polyfit(np.arange(30), np.log(c[-30:]), 1)[0]
        claims = {k: round(v, 4) for k, v in st.items() if k in ("last_price", "ma20", "vol_daily", "momentum_20d")}
        risk = rt.enforce_output(claims, _stats(c), confidence, n)  # grounding check vs raw data
        heuristic = s * st["vol_daily"] * math.sqrt(H) * 0.5
        k = bt["n"] / (bt["n"] + PRIOR) if side > 0 else 0.0
        exp_ret = k * bt["avg_return"] + (1 - k) * heuristic
        return {"direction": direction, "signal": round(s, 3), "confidence": confidence, "p_up": round(p_up, 3),
                "exp_return_5d": round(exp_ret, 4), "hallucination_risk": risk, "stats": st,
                "factors": {k2: round(v, 3) for k2, v in f.items()},
                "backtest": {"n": bt["n"], "hits": bt["hits"], "hit_rate": bt["hit_rate"], "base_rate": bt["base_rate"],
                             "tested_days": int(len(fwd)), "horizon_days": H},
                "gated": gated, "history_days": n,
                "rationale": _plain_reason(st["momentum_20d"], slope, c[-1] > st["ma20"], bt, side, gated)}


def _plain_reason(momentum, slope, above_average, bt, side, gated):
    """Readable sentences explaining the view (the exact figures stay in the technical details)."""
    move = "up" if momentum > 0 else "down"
    trend = "rising" if slope > 0 else "falling" if slope < 0 else "flat"
    place = "above" if above_average else "below"
    text = f"Price is {move} {abs(momentum):.1%} over the last month, the trend is {trend}, and the price is {place} its 20-day average."
    if side and bt["n"]:
        verb = "rose" if side > 0 else "fell"
        text += f" In {bt['n']} similar past cases on this stock the price {verb} over the next {H} days {bt['hit_rate']:.0%} of the time."
    if gated:
        text += " That record is too weak to trade on, so the view is HOLD."
    return text


# ---------------------------------------------------------------- risk gate (deterministic, not an agent)
def build_proposal(b, view, requested_by, policy=None):
    """Turn the prediction into a sized proposal. The governance engine then applies every limit and ethics rule."""
    capital = policy.capital if policy else 100_000
    max_pct = policy.max_position_pct if policy else 0.05
    price = b["price"]
    bt = view["backtest"]
    return {"symbol": b["symbol"], "side": view["direction"], "price": price, "confidence": view["confidence"],
            "hallucination_risk": view["hallucination_risk"], "data_source": b["source"],
            "data_server": b.get("served_by"), "requested_by": requested_by,
            "as_of": b.get("price_date"), "target_date": b.get("target_date"), "made_at": b.get("made_at"),
            "requested_qty": math.floor(capital * max_pct / price),
            "rationale": view["rationale"],
            "evidence": {"exp_return_5d": view["exp_return_5d"], "p_up": view["p_up"], "backtest_cases": bt["n"],
                         "backtest_hit_rate": bt["hit_rate"], **{k: round(v, 4) for k, v in view["stats"].items()}}}


class TradeExecutionAgent:
    """Paper broker. Reachable only through gateway tool 'broker:paper_order' after human approval."""
    def __init__(self, store):
        self.store = store

    def paper_order(self, proposal_id, symbol, qty, price, stop, take_profit):
        pid = self.store.open_position(proposal_id, symbol, qty, price, stop, take_profit)
        return {"position_id": pid, "symbol": symbol, "qty": qty, "fill_price": price, "mode": "paper"}
