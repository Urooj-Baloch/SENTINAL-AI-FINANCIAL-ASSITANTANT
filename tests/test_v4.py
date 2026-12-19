"""Version 4: calibrated predictor, background parallel runs, independent sessions, real network MCP transport."""
import asyncio, os, socket, subprocess, sys, tempfile, time
from pathlib import Path

import httpx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mcp_servers"))
os.environ["MARKET_DRIFT"] = "0.004"
os.environ["MARKET_PROVIDER"] = "synthetic"

from sentinel.agents import StockPredictorAgent, _signal
from sentinel.config import MCP_REGISTRY
from sentinel.contracts import CONTRACTS, ContractRuntime
from sentinel.governance import RiskPolicy
from sentinel.security import RateLimiter, UserStore, issue_token

ALL = ["MSFT", "GOOGL", "NVDA", "TSLA", "AMZN", "AAPL"]


def tmp():
    return Path(tempfile.mkdtemp())


def system(mutate=None):
    import copy
    from sentinel.orchestrator import Sentinel
    reg = copy.deepcopy(MCP_REGISTRY)
    if mutate:
        mutate(reg)
    return Sentinel(data_dir=tmp(), policy=RiskPolicy(allow_synthetic=True), registry=reg)


def walk(drift, seed, n=250):
    return list(100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(drift, 0.014, n))))


def view(c):
    return StockPredictorAgent().run(ContractRuntime(CONTRACTS["stock_predictor_agent"]), {"closes": c})


# ---------------------------------------------------------------- predictor
def test_agents_are_four_and_sizing_is_not_one():
    assert sorted(CONTRACTS) == ["assistant_agent", "market_data_agent", "stock_predictor_agent", "trade_execution_agent"]


def test_predictor_confidence_is_earned_not_asserted():
    """On pure random walks there is nothing to predict: raw signals fire often, the backtest gate must remove most of them.
    On trending prices the same model must still find the edge."""
    null = [view(walk(0.0, s)) for s in range(40)]
    trend = [view(walk(0.004, s)) for s in range(10)]
    assert sum(v["direction"] == "BUY" for v in null) <= 8                      # raw signal says BUY on ~35% of days
    assert sum(v["gated"] for v in null) >= 5                                   # ...and the gate visibly downgraded some
    buys = [v for v in trend if v["direction"] == "BUY"]
    assert len(buys) >= 6 and all(v["p_up"] > 0.6 and v["backtest"]["n"] > 20 for v in buys)
    for v in null + trend:
        assert 0.5 <= v["confidence"] <= 0.92 and len(v["factors"]) >= 5
        assert all(type(x) is float for x in v["factors"].values())            # plain floats: they are checkpointed by LangGraph


def test_live_quote_becomes_the_newest_point():
    from sentinel.agents import with_live
    h = {"dates": ["2026-12-17", "2026-12-18"], "closes": [100.0, 101.0]}
    assert with_live(h, {"basis": "live", "as_of": "2026-12-19T15:00:00Z", "price": 105.0}) == [100.0, 101.0, 105.0]   # new day: appended
    assert with_live(h, {"basis": "live", "as_of": "2026-12-18T15:00:00Z", "price": 105.0}) == [100.0, 105.0]          # same day: replaced
    assert with_live(h, {"basis": "last_close", "as_of": "2026-12-18", "price": 101.0}) == [100.0, 101.0]              # no live price: unchanged


def test_signal_uses_only_past_data():
    c = walk(0.001, 3, 250)
    t = 150
    altered = c[:t + 1] + [x * 3 for x in c[t + 1:]]
    assert _signal(c[:t + 1])[0] == _signal(altered[:t + 1])[0]


# ---------------------------------------------------------------- parallel work
def test_background_run_and_live_pulse():
    async def go():
        async with system() as s:
            job = s.start_run(ALL, "trader_ops")
            assert job["status"] == "RUNNING" and job["done"] == 0            # returned at once, operator is not blocked
            for _ in range(300):
                await asyncio.sleep(0.1)
                if s.jobs[job["id"]]["status"] != "RUNNING":
                    break
            v = s.job_view(s.jobs[job["id"]])
            assert v["status"] == "DONE" and v["done"] == 6 and sorted(r["symbol"] for r in v["results"]) == sorted(ALL)
            p = s.pulse()
            assert p["pending"] and all(x["requested_by"] == "trader_ops" and x["max_loss"] > 0 for x in p["pending"])
    asyncio.run(go())


def test_parallel_runs_do_not_interfere():
    async def go():
        async with system() as s:
            a, b = await asyncio.gather(s.run(ALL[:3], "trader_ops"), s.run(ALL[3:], "trader_ops"))
            assert [r["symbol"] for r in a] == ALL[:3] and [r["symbol"] for r in b] == ALL[3:]
            ids = [r["proposal_id"] for r in a + b if r["proposal_id"]]
            assert len(ids) == len(set(ids)) and s.audit.verify()[0]
    asyncio.run(go())


def test_parallel_approvals_stay_inside_the_loss_budget():
    async def go():
        async with system() as s:
            await s.run(ALL, "trader_ops")
            pend = s.store.list_proposals("PENDING_HUMAN")
            assert len(pend) >= 2
            res = await asyncio.gather(s.approve(pend[0]["id"], "risk_officer"), s.approve(pend[1]["id"], "platform_admin"),
                                       return_exceptions=True)
            assert sum(isinstance(r, dict) for r in res) == 2
            assert s.gov.daily_budget() >= 0 and len(s.store.open_positions()) == 2 and s.audit.verify()[0]
    asyncio.run(go())


# ---------------------------------------------------------------- independent sessions over the real API
def test_two_people_signed_in_at_once_and_logout_is_per_session():
    from sentinel import api
    pw = "correct-horse-battery"

    async def go():
        users = UserStore(tmp() / "u.json")
        users.create("trader_ops", pw, "operator")
        users.create("risk_officer", pw, "approver")
        async with system() as s:
            api.S.update(secret=b"k" * 40, users=users, rl=RateLimiter(limit=1000), s=s)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://t") as c:
                async def login(u):
                    r = await c.post("/auth/login", json={"username": u, "password": pw})
                    assert r.status_code == 200
                    return {"Authorization": "Bearer " + r.json()["token"]}
                T, R = await login("trader_ops"), await login("risk_officer")           # BOTH signed in together
                job = (await c.post("/runs", json={"symbols": ALL}, headers=T)).json()
                assert job["status"] == "RUNNING"
                for _ in range(300):
                    j = (await c.get("/runs/" + job["id"], headers=T)).json()
                    if j["status"] != "RUNNING":
                        break
                    await asyncio.sleep(0.1)
                assert j["status"] == "DONE"
                pend = (await c.get("/pulse", headers=R)).json()["pending"]              # the approver sees it with no refresh/login
                assert pend
                url = f"/proposals/{pend[0]['id']}/approve"
                assert (await c.post(url, json={}, headers=T)).status_code == 403          # an operator can never approve
                ok = await c.post(url, json={"stop_loss_pct": 5, "take_profit_pct": 10}, headers=R)
                assert ok.status_code == 200 and ok.json()["mode"] == "paper"
                assert (await c.post("/auth/logout", headers=T)).status_code == 200      # trader signs out...
                assert (await c.get("/pulse", headers=T)).status_code == 401
                assert (await c.get("/pulse", headers=R)).status_code == 200             # ...the risk officer is untouched
                fresh = (await c.post("/auth/refresh", headers=R)).json()
                assert (await c.get("/pulse", headers={"Authorization": "Bearer " + fresh["token"]})).status_code == 200
                old = issue_token(b"k" * 40, "risk_officer", "approver", orig=time.time() - 9 * 3600)
                assert (await c.post("/auth/refresh", headers={"Authorization": "Bearer " + old})).status_code == 401   # 8 h cap
    asyncio.run(go())


# ---------------------------------------------------------------- a real network MCP server
def _free_port():
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def test_market_server_runs_as_a_real_network_service_with_token_auth():
    port, token = _free_port(), "t" * 24
    proc = subprocess.Popen([sys.executable, str(ROOT / "mcp_servers" / "yahoo_server.py"), "--http", "--host", "127.0.0.1", "--port", str(port)],
                            env={**os.environ, "MCP_SHARED_TOKEN": token}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(80):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.25)
        assert httpx.post(f"http://127.0.0.1:{port}/mcp", json={}, timeout=3).status_code == 401      # no token, no entry

        def remote(tok):
            def m(reg):
                reg["yahoo"].pop("command"), reg["yahoo"].pop("args")
                reg["yahoo"].update(url=f"http://127.0.0.1:{port}/mcp", headers={"Authorization": "Bearer " + tok})
            return m

        async def good():
            async with system(remote(token)) as s:
                h = await s.health()
                y = {x["server"]: x for x in h["servers"]}["yahoo"]
                assert y["transport"] == "http" and y["status"] == "OK" and h["active_market_server"] == "yahoo"
                ins = (await s.insights(["AAPL"]))[0]
                assert ins["served_by"] == "yahoo" and ins["view"]["direction"] in ("BUY", "SELL", "HOLD")

        async def bad():
            async with system(remote("w" * 24)) as s:                    # wrong token: the remote server is refused, backup serves
                h = await s.health()
                assert {x["server"]: x for x in h["servers"]}["yahoo"]["status"] == "DOWN" and h["active_market_server"] == "alphavantage"
                assert (await s.insights(["AAPL"]))[0]["served_by"] == "alphavantage"
        asyncio.run(good())
        asyncio.run(bad())
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_a_wide_watchlist_runs_without_error():
    wide = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "JPM", "KO", "JNJ", "XOM", "WMT", "NFLX", "AMD"]
    async def go():
        from sentinel.orchestrator import Sentinel
        async with Sentinel(data_dir=tmp(), policy=RiskPolicy(allow_synthetic=True, allowed_symbols=tuple(wide))) as s:
            res = await s.run(wide, "trader_ops")
            assert [r["symbol"] for r in res] == wide and not any(r["status"] == "ERROR" for r in res)
            assert len(await s.insights(wide)) == 14
    asyncio.run(go())


def test_predictions_carry_their_dates():
    from sentinel.agents import add_trading_days
    assert add_trading_days("2026-12-18", 5) == "2026-12-25"          # Friday + 5 trading days = next Friday
    assert add_trading_days("2026-12-19", 1) == "2026-12-21"          # Saturday -> Monday
    async def go():
        async with system() as s:
            ins = (await s.insights(["AAPL"]))[0]
            assert ins["price_date"] < ins["target_date"] and ins["made_at"] > 0
            await s.run(ALL, "trader_ops")
            pl = s.store.list_proposals("PENDING_HUMAN")[0]["payload"]
            assert pl["as_of"] < pl["target_date"] and pl["made_at"] > 0
    asyncio.run(go())
