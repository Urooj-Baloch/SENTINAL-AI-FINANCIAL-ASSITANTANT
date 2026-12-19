"""Two MCP market-data servers with automatic failover: the application must keep working
when one server fails, and fail cleanly (never crash) when both fail."""
import asyncio, copy, json, os, signal, subprocess, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mcp_servers"))
os.environ["MARKET_DRIFT"] = "0.004"
os.environ["MARKET_PROVIDER"] = "synthetic"

from sentinel.config import MCP_REGISTRY
from sentinel.governance import RiskPolicy


def system(mutate=None, cooldown=60):
    from sentinel.orchestrator import Sentinel
    reg = copy.deepcopy(MCP_REGISTRY)
    if mutate:
        mutate(reg)
    s = Sentinel(data_dir=Path(tempfile.mkdtemp()), policy=RiskPolicy(allow_synthetic=True), registry=reg)
    s.gw.cooldown = cooldown
    return s


def fail(name):
    return lambda reg: reg[name].update(env={"MARKET_FAIL": "1"})


def servers(h):
    return {x["server"]: x for x in h["servers"]}


def test_both_servers_connect_and_primary_serves():
    async def go():
        async with system() as s:
            h = await s.health()
            assert servers(h)["yahoo"]["role"] == "primary" and servers(h)["alphavantage"]["role"] == "backup"
            assert h["active_market_server"] == "yahoo"
            q = await s.gw.call(s.rt("market_data_agent"), "market", "get_quote", {"symbol": "AAPL"}, "t")
            assert q["served_by"] == "yahoo" and q["price"] > 0
    asyncio.run(go())


def test_primary_failing_at_call_time_switches_to_backup_and_pipeline_continues():
    async def go():
        async with system(fail("yahoo")) as s:
            ins = (await s.insights(["AAPL"]))[0]
            assert "error" not in ins and ins["served_by"] == "alphavantage"
            out = (await s.run(["NVDA"], "trader_ops"))[0]
            assert out["status"] in ("PENDING_HUMAN", "NO_TRADE", "REJECTED")          # the pipeline ran to a decision
            types = [e["type"] for e in s.audit.tail(200)]
            assert "provider_failover" in types and "provider_error" in types and s.audit.verify()[0]
            h = await s.health()
            assert servers(h)["yahoo"]["status"] == "COOLING_DOWN" and h["active_market_server"] == "alphavantage"
            assert h["recent_failovers"] >= 1 and servers(h)["yahoo"]["failures"] >= 1
            # while the primary cools down the backup is tried first, so there is no extra delay
            n = servers(h)["yahoo"]["failures"]
            await s.insights(["MSFT"])
            assert servers(await s.health())["yahoo"]["failures"] == n
    asyncio.run(go())


def test_primary_that_cannot_start_does_not_stop_the_app():
    async def go():
        async with system(lambda r: r["yahoo"].update(args=[str(Path(tempfile.mkdtemp()) / "missing.py")])) as s:
            h = await s.health()
            assert servers(h)["yahoo"]["status"] == "DOWN" and servers(h)["yahoo"]["last_error"]
            assert h["active_market_server"] == "alphavantage"
            assert (await s.insights(["AAPL"]))[0]["served_by"] == "alphavantage"
            assert any(e["type"] == "mcp_server_down" for e in s.audit.tail(50))
    asyncio.run(go())


def test_server_with_unapproved_tools_is_refused_but_backup_works():
    async def go():
        async with system(lambda r: r["yahoo"].update(pinned_tools={"get_quote"})) as s:
            h = await s.health()
            assert servers(h)["yahoo"]["status"] == "TOOL_DRIFT" and h["active_market_server"] == "alphavantage"
            assert any(e["type"] == "mcp_server_rejected" for e in s.audit.tail(50))
            assert (await s.insights(["AAPL"]))[0]["served_by"] == "alphavantage"
    asyncio.run(go())


def test_both_servers_failing_gives_clear_errors_and_an_incident_not_a_crash():
    async def go():
        async with system(lambda r: [r[k].update(env={"MARKET_FAIL": "1"}) for k in r]) as s:
            ins = (await s.insights(["AAPL"]))[0]
            assert "AllProvidersFailed" in ins["error"]
            out = (await s.run(["AAPL"], "trader_ops"))[0]
            assert out["status"] == "ERROR" and "all 'market' data servers failed" in out["reason"]
            assert any(i["category"] == "INFRASTRUCTURE" for i in s.store.list_incidents())
            assert (await s.probe("trader_ops"))["verdict"] == "FAILED"
            r = await s.chat("trader_ops", "How is AAPL doing?", [])
            assert "couldn" in r["reply"]                                              # the assistant still answers
            assert (await s.portfolio())["positions"] == []
    asyncio.run(go())


def test_admin_can_take_a_server_out_of_service_and_back():
    async def go():
        async with system() as s:
            s.set_provider_enabled("yahoo", False, "platform_admin", "maintenance")
            q = await s.gw.call(s.rt("market_data_agent"), "market", "get_quote", {"symbol": "AAPL"}, "t")
            assert q["served_by"] == "alphavantage" and servers(await s.health())["yahoo"]["status"] == "DISABLED"
            s.set_provider_enabled("alphavantage", False, "platform_admin", "maintenance")
            assert "disabled by admin" in (await s.insights(["AAPL"]))[0]["error"]
            s.set_provider_enabled("yahoo", True, "platform_admin", "done")
            s.set_provider_enabled("alphavantage", True, "platform_admin", "done")
            q = await s.gw.call(s.rt("market_data_agent"), "market", "get_quote", {"symbol": "AAPL"}, "t")
            assert q["served_by"] == "yahoo"
            types = [e["type"] for e in s.audit.tail(100)]
            assert types.count("provider_disabled") == 2 and types.count("provider_enabled") == 2
            with pytest.raises(ValueError):
                s.set_provider_enabled("nope", False, "platform_admin", "x")
    asyncio.run(go())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="finds the server process through /proc")
def test_crashed_server_is_restarted_automatically():
    def pids(script):
        out = []
        for p in Path("/proc").iterdir():
            if p.name.isdigit():
                try:
                    if script in (p / "cmdline").read_bytes().decode(errors="ignore"):
                        out.append(int(p.name))
                except OSError:
                    pass
        return out

    async def go():
        async with system(cooldown=1) as s:
            before = set(pids("yahoo_server.py"))
            for pid in before:
                os.kill(pid, signal.SIGKILL)
            await asyncio.sleep(0.5)
            q = await s.gw.call(s.rt("market_data_agent"), "market", "get_quote", {"symbol": "AAPL"}, "t")
            assert q["served_by"] == "alphavantage"                          # backup covers the crash
            for _ in range(40):                                              # supervisor reconnects after the cool-down
                await asyncio.sleep(0.25)
                if "yahoo" in s.gw.sessions:
                    break
            assert "yahoo" in s.gw.sessions and set(pids("yahoo_server.py")) - before
            await asyncio.sleep(1.1)                                          # let the cool-down from the failed call pass
            q = await s.gw.call(s.rt("market_data_agent"), "market", "get_quote", {"symbol": "AAPL"}, "t")
            assert q["served_by"] == "yahoo"
    asyncio.run(go())


def test_secrets_reach_only_the_server_that_needs_them(monkeypatch):
    from sentinel.gateway import MCPGateway
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "AVKEY")
    monkeypatch.setenv("SENTINEL_SECRET", "x" * 40)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_x")
    yahoo, av = MCPGateway.server_env(MCP_REGISTRY["yahoo"]), MCPGateway.server_env(MCP_REGISTRY["alphavantage"])
    assert "ALPHAVANTAGE_API_KEY" not in yahoo and av["ALPHAVANTAGE_API_KEY"] == "AVKEY"
    assert not any(k in env for env in (yahoo, av) for k in ("SENTINEL_SECRET", "GROQ_API_KEY"))


# ---------------------------------------------------------------- Alpha Vantage parsing (documented format)
def test_alpha_vantage_response_parsing():
    import alphavantage_server as av
    rows = {f"2026-{m:02d}-{d:02d}": {"4. close": str(100 + m + d / 100)} for m in (10, 11) for d in range(1, 29)}
    dates, closes = av.parse_daily({"Meta Data": {}, "Time Series (Daily)": rows}, "IBM")
    assert dates[0] == "2026-10-01" and dates[-1] == "2026-11-28" and closes[-1] == 111.28 and len(dates) == 56
    for bad in ({"Information": "standard API rate limit is 25 requests per day"}, {"Error Message": "Invalid API call"},
                {"Time Series (Daily)": {"2026-11-28": {"4. close": "1"}}}):
        with pytest.raises(RuntimeError):
            av.parse_daily(bad, "IBM")


def test_alpha_vantage_server_without_key_explains_itself(monkeypatch):
    import alphavantage_server as av
    monkeypatch.setattr(av, "PROVIDER", "yfinance")
    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ALPHAVANTAGE_API_KEY"):
        asyncio.run(av.get_quote("AAPL"))


# ---------------------------------------------------------------- free LLM (Groq) for the assistant
def test_assistant_uses_groq_tool_calling_and_falls_back_on_error(monkeypatch):
    replies = [
        {"choices": [{"message": {"content": "", "tool_calls": [{"id": "c1", "type": "function",
                     "function": {"name": "get_quote", "arguments": json.dumps({"symbol": "AAPL"})}}]}}]},
        {"choices": [{"message": {"content": "AAPL is trading near the quoted price. Not financial advice."}}]},
    ]
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["authorization"] == "Bearer gsk_test" and body["model"] == "llama-3.3-70b-versatile"
        if not replies:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, json=replies.pop(0))

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "auto")

    async def go():
        async with system() as s:
            r = await s.chat("trader_ops", "price of AAPL?", [])
            assert r["reply"].startswith("AAPL is trading") and r["tools"] == ["get_quote"] and r["mode"].startswith("llm:groq")
            tool_msg = seen[1]["messages"][-1]
            assert tool_msg["role"] == "tool" and "price" in tool_msg["content"] and "served_by" in tool_msg["content"]
            r2 = await s.chat("trader_ops", "How is AAPL doing?", [])          # Groq now fails -> built-in answer
            assert r2["mode"] == "built-in (AI model unavailable)" and "AAPL" in r2["reply"]
            assert s.assistant.mode_label() == "groq:llama-3.3-70b-versatile"
    asyncio.run(go())


def test_stop_loss_and_take_profit_come_from_env():
    """SENTINEL_STOP_LOSS_PERCENT / SENTINEL_TAKE_PROFIT_PERCENT change the exit levels of new trades."""
    code = ("from sentinel.config import STOP_LOSS_PCT, TAKE_PROFIT_PCT;"
            "from sentinel.governance import Governance, RiskPolicy;from sentinel.store import Store;import tempfile,pathlib;"
            "g=Governance(RiskPolicy(stop_loss_pct=STOP_LOSS_PCT,take_profit_pct=TAKE_PROFIT_PCT),Store(pathlib.Path(tempfile.mkdtemp())/'s.db'));"
            "d=g.evaluate(dict(symbol='AAPL',side='BUY',price=100.0,confidence=0.8,hallucination_risk=0.1,data_source='yfinance',"
            "rationale='r',evidence={'a':1},requested_qty=10),[]);print(d.protections['stop_price'],d.protections['take_profit_price'])")
    root = str(Path(__file__).resolve().parent.parent)
    def run(env):
        return subprocess.run([sys.executable, "-c", code], cwd=root, env={**os.environ, **env}, capture_output=True, text=True)
    assert run({"SENTINEL_STOP_LOSS_PERCENT": "5", "SENTINEL_TAKE_PROFIT_PERCENT": "10"}).stdout.split() == ["95.0", "110.0"]
    assert run({"SENTINEL_STOP_LOSS_PERCENT": "", "SENTINEL_TAKE_PROFIT_PERCENT": ""}).stdout.split() == ["97.0", "106.0"]
    bad = run({"SENTINEL_TAKE_PROFIT_PERCENT": "500"})
    assert bad.returncode != 0 and "between 1 and 50" in bad.stderr


def test_approver_chooses_own_exit_levels_and_can_edit_them_later():
    async def go():
        async with system() as s:
            await s.run(["MSFT", "GOOGL", "NVDA", "TSLA", "AMZN", "AAPL"], "trader_ops")
            pending = s.store.list_proposals("PENDING_HUMAN")
            assert len(pending) >= 2
            p1, p2 = pending[0], pending[1]
            with pytest.raises(ValueError):
                await s.approve(p1["id"], "risk_officer", "", stop_loss_pct=80, take_profit_pct=10)
            fill = await s.approve(p1["id"], "risk_officer", "my levels", stop_loss_pct=5, take_profit_pct=12)
            pos = s.store.get_position(fill["position_id"])
            assert pos["stop"] == round(fill["fill_price"] * 0.95, 2) and pos["tp"] == round(fill["fill_price"] * 1.12, 2)
            # a wider stop-loss is sized down so the worst case still fits the loss limit
            fill2 = await s.approve(p2["id"], "risk_officer", "", stop_loss_pct=20, take_profit_pct=40)
            default_qty = s.store.get_proposal(p2["id"])["payload"]["quantity"]
            assert fill2["qty"] < default_qty
            # edit an open position's levels
            new = s.set_position_exits(fill["position_id"], 2, 300, "risk_officer")
            assert new["stop"] == round(pos["entry"] * 0.98, 2) and new["tp"] == round(pos["entry"] * 4, 2)
            with pytest.raises(ValueError):
                s.set_position_exits(fill["position_id"], 0, 10, "risk_officer")
            # the monitor closes on the user's level: put take-profit just under the current price
            q = await s.gw.call(s.rt("market_data_agent"), "market", "get_quote", {"symbol": pos["symbol"]}, "t")
            s.store.set_position_levels(fill["position_id"], round(q["price"] * 0.5, 2), round(q["price"] * 0.99, 2))
            ev = await s.monitor()
            assert any(e.get("symbol") == pos["symbol"] and e.get("reason") == "take_profit" for e in ev)
            types = [e["type"] for e in s.audit.tail(200)]
            assert "position_exits_changed" in types and s.audit.verify()[0]
            approved = [e for e in s.audit.tail(200) if e["type"] == "human_approved"]
            assert approved[0]["data"]["stop_loss_pct"] == 5 and approved[0]["data"]["take_profit_pct"] == 12
    asyncio.run(go())
