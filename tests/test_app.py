import asyncio, os, sys, tempfile, types
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sentinel.governance import RiskPolicy

os.environ["MARKET_DRIFT"] = "0.004"
os.environ["MARKET_PROVIDER"] = "synthetic"
ALL = ["MSFT", "GOOGL", "NVDA", "TSLA", "AMZN", "AAPL"]


def tmp():
    return Path(tempfile.mkdtemp())


def system():
    from sentinel.orchestrator import Sentinel
    return Sentinel(data_dir=tmp(), policy=RiskPolicy(allow_synthetic=True))


def test_insights_and_portfolio_and_close():
    async def go():
        async with system() as s:
            ins = await s.insights(["AAPL", "KO"])
            assert all("error" not in i and len(i["spark"]) == 60 and i["view"]["direction"] in ("BUY", "SELL", "HOLD") for i in ins)
            assert [i["tradable"] for i in ins] == [True, False]
            await s.run(ALL, "trader_ops")
            pid = s.store.list_proposals("PENDING_HUMAN")[0]["id"]
            await s.approve(pid, "risk_officer")
            pf = await s.portfolio()
            row = pf["positions"][0]
            assert row["price"] and row["pnl"] is not None and pf["equity"] == round(pf["capital"] + pf["unrealized"], 2)
            ev = await s.close_position(row["id"], "risk_officer")
            assert ev["symbol"] == row["symbol"] and not s.store.open_positions()
            pf2 = await s.portfolio()
            assert pf2["positions"] == [] and len(pf2["closed"]) == 1 and pf2["realized_total"] == ev["pnl"]
            assert any(e["type"] == "position_closed" and e["actor"] == "risk_officer" for e in s.audit.tail(100)) and s.audit.verify()[0]
            with pytest.raises(ValueError):
                await s.close_position(row["id"], "risk_officer")
    asyncio.run(go())


def test_close_blocked_by_kill_switch_and_breaker_trips():
    from sentinel.contracts import ContractViolation
    async def go():
        async with system() as s:
            pid = s.store.open_position("p", "AAPL", 100, 200.0, 194.0, 212.0)
            s.trip_kill_switch("admin", "t")
            with pytest.raises(ContractViolation):
                await s.close_position(pid, "risk_officer")
            s.release_kill_switch("admin", "t")
            s.store.close_position(s.store.open_position("p", "MSFT", 100, 400.0, 388.0, 424.0), 150.0)
            assert s._breaker() == {"circuit_breaker": "TRIPPED"} and s.store.kill_switch()["engaged"]
    asyncio.run(go())


def test_assistant_builtin_answers_and_audits():
    os.environ.pop("ANTHROPIC_API_KEY", None)
    async def go():
        async with system() as s:
            r = await s.chat("trader_ops", "How is AAPL doing?", [])
            assert "AAPL" in r["reply"] and "analyze_symbol" in r["tools"] and r["mode"] == "built-in" and "Not financial advice" in r["reply"]
            assert "no open paper positions" in (await s.chat("trader_ops", "show my portfolio", []))["reply"]
            assert "kill switch is off" in (await s.chat("trader_ops", "is the system safe? loss budget?", []))["reply"]
            assert "Nothing is waiting" in (await s.chat("trader_ops", "anything pending?", []))["reply"]
            assert "can’t place trades" in (await s.chat("trader_ops", "hello", []))["reply"]
            q = [e for e in s.audit.tail(300) if e["type"] == "assistant_query"]
            assert len(q) == 5 and s.audit.verify()[0]
    asyncio.run(go())


def test_assistant_cannot_trade_and_obeys_contract():
    from sentinel.contracts import ContractViolation, CONTRACTS
    allowed = CONTRACTS["assistant_agent"].allowed_tools
    assert not any(t.startswith("broker:") for t in allowed)
    async def go():
        async with system() as s:
            rt = s.rt("assistant_agent")
            with pytest.raises(ContractViolation):
                await s.gw.call(rt, "broker", "paper_order", {"proposal_id": "x", "symbol": "AAPL", "qty": 1, "price": 1, "stop": 1, "take_profit": 2}, "t")
            assert not s.store.open_positions()
            s.trip_kill_switch("admin", "t")
            r = await s.chat("trader_ops", "How is AAPL doing?", [])
            assert r["mode"] == "halted" and "kill switch" in r["reply"] and any(e["type"] == "assistant_halted" for e in s.audit.tail(50)) and s.audit.verify()[0]
    asyncio.run(go())


def test_assistant_llm_tool_loop_with_stub():
    calls, seen = [], []
    class Msgs:
        def create(self, **kw):
            calls.append(kw); seen.append([m["role"] for m in kw["messages"]])
            if len(calls) == 1:
                return NS(stop_reason="tool_use", content=[NS(type="text", text="checking"), NS(type="tool_use", id="t1", name="get_quote", input={"symbol": "AAPL"})])
            last = kw["messages"][-1]["content"][0]
            assert last["type"] == "tool_result" and "price" in last["content"]
            return NS(stop_reason="end_turn", content=[NS(type="text", text="AAPL is trading near the quoted price.")])
    fake = types.ModuleType("anthropic"); fake.Anthropic = lambda: NS(messages=Msgs())
    sys.modules["anthropic"] = fake; os.environ["ANTHROPIC_API_KEY"] = "test"
    async def go():
        async with system() as s:
            r = await s.chat("trader_ops", "price of AAPL?", [{"role": "assistant", "content": "x"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
            assert r["reply"].startswith("AAPL is trading") and r["tools"] == ["get_quote"] and r["mode"].startswith("llm:")
            assert seen[0] == ["user", "assistant", "user"]
            calls.clear(); fake.Anthropic = lambda: (_ for _ in ()).throw(RuntimeError("no network"))
            r2 = await s.chat("trader_ops", "How is AAPL doing?", [])
            assert r2["mode"] == "built-in (AI model unavailable)" and "AAPL" in r2["reply"]
            assert any(e["type"] == "assistant_llm_error" for e in s.audit.tail(100))
    try:
        asyncio.run(go())
    finally:
        os.environ.pop("ANTHROPIC_API_KEY", None); sys.modules.pop("anthropic", None)


def test_demo_flag_forces_synthetic_and_allows_it():
    import subprocess
    out = subprocess.run([sys.executable, "-c", "import os;from sentinel.config import DEMO;print(DEMO, os.environ['MARKET_PROVIDER'])"],
                         env={**os.environ, "SENTINEL_DEMO": "1", "MARKET_PROVIDER": "yfinance"}, capture_output=True, text=True,
                         cwd=str(Path(__file__).resolve().parent.parent))
    assert out.stdout.strip() == "True synthetic", out.stderr


# ---------------- contracts lifecycle, incidents, health (need the MCP server; run on your machine) ----------------
def test_contract_lifecycle_suspend_recertify_expire():
    from datetime import date, timedelta
    from sentinel.contracts import ContractViolation
    async def go():
        async with system() as s:
            agents = {a["agent_id"]: a for a in s.contracts_view()["agents"]}
            assert len(agents) == 4 and all(a["lifecycle"]["status"] in ("ACTIVE", "EXPIRING_SOON") for a in agents.values())
            s.set_suspended("market_data_agent", True, "platform_admin", "test")
            with pytest.raises(ContractViolation, match="suspended"):
                s.rt("market_data_agent")
            assert "error" in (await s.insights(["AAPL"]))[0]                      # dashboard degrades, does not crash
            s.set_suspended("market_data_agent", False, "platform_admin", "done")
            s.rt("market_data_agent")
            new = (date.today() + timedelta(days=200)).isoformat()
            s.recertify("assistant_agent", new, "platform_admin", "annual review")
            assert s.rt("assistant_agent").c.certified_until == new
            with pytest.raises(ValueError):
                s.recertify("assistant_agent", "2020-01-01", "platform_admin", "too old")
            with pytest.raises(ValueError):
                s.recertify("assistant_agent", (date.today() + timedelta(days=900)).isoformat(), "platform_admin", "too long")
            s.store.set_kv("cert:assistant_agent", {"until": "2020-01-01"})          # simulate an expired certification
            with pytest.raises(ContractViolation, match="certification"):
                s.rt("assistant_agent")
            assert {a["agent_id"]: a for a in s.contracts_view()["agents"]}["assistant_agent"]["status"] == "EXPIRED"
            assert s.flags()["contracts_expired"] == 1
            types = [e["type"] for e in s.audit.tail(100)]
            assert "agent_suspended" in types and "agent_resumed" in types and "contract_recertified" in types and s.audit.verify()[0]
    asyncio.run(go())


def test_losses_are_attributed_and_breaker_opens_sev1_incident():
    async def go():
        async with system() as s:
            small = s.store.open_position("p", "AAPL", 10, 100.0, 97.0, 106.0)
            pos = s.store.get_position(small)
            s._after_close(pos, 90.0, s.store.close_position(small, 90.0), "stop")      # -100: inside the 500 limit
            big = s.store.open_position("p", "MSFT", 100, 400.0, 388.0, 424.0)
            pos2 = s.store.get_position(big)
            s._after_close(pos2, 380.0, s.store.close_position(big, 380.0), "manual close")  # -2000: beyond the limit
            inc = {i["category"]: i for i in s.store.list_incidents()}
            assert inc["HUMAN_DECISION"]["status"] == "RESOLVED" and inc["HUMAN_DECISION"]["loss_usd"] == 100.0
            assert inc["LIMIT_BREACH"]["status"] == "OPEN" and inc["LIMIT_BREACH"]["loss_usd"] == 2000.0
            assert s._breaker() == {"circuit_breaker": "TRIPPED"}
            assert any(i["category"] == "LOSS_LIMIT" and i["severity"] == "SEV1" for i in s.store.list_incidents())
            g = s.governance_view()
            assert g["totals"]["open"] == 2 and g["totals"]["recorded_loss"] >= 4100 and g["envelope"]["daily_loss_limit"] == 2000
            s.resolve_incident(inc["LIMIT_BREACH"]["id"], "risk_officer", "limits reviewed")
            with pytest.raises(ValueError):
                s.resolve_incident(inc["LIMIT_BREACH"]["id"], "risk_officer", "twice")
            assert any(e["type"] == "incident" for e in s.audit.tail(100)) and s.audit.verify()[0]
    asyncio.run(go())


def test_data_failure_opens_incident_and_health_probe_reports_measured_values():
    async def go():
        async with system() as s:
            h = await s.health()
            assert [x["server"] for x in h["servers"]] == ["yahoo", "alphavantage"]
            assert all(x["status"] == "OK" and x["ping_ms"] >= 0 for x in h["servers"]) and h["active_market_server"] == "yahoo"
            p = await s.probe("trader_ops")
            assert p["verdict"] == "SYNTHETIC" and p["source"] == "synthetic" and p["round_trip_ms"] > 0     # demo data is labelled, never passed off as real
            await s.run(["AAPL"], "trader_ops")
            h2 = await s.health()
            assert any(t["tool"] == "market:get_quote" and t["ok"] >= 1 and t["avg_ms"] is not None for t in h2["tool_reliability"])
            s.set_suspended("market_data_agent", True, "platform_admin", "test")
            out = await s.run(["AAPL"], "trader_ops")
            assert out[0]["status"] == "HALTED"
            assert any(i["category"] == "CONTRACT_VIOLATION" and i["agent"] == "market_data_agent" for i in s.store.list_incidents())
    asyncio.run(go())


def test_suspended_assistant_halts_cleanly_instead_of_crashing():
    async def go():
        async with system() as s:
            s.set_suspended("assistant_agent", True, "platform_admin", "test")
            r = await s.chat("trader_ops", "How is AAPL doing?", [])
            assert r["mode"] == "halted" and "suspended" in r["reply"]
            s.store.set_kv("cert:assistant_agent", {"until": "2020-01-01"})
            s.set_suspended("assistant_agent", False, "platform_admin", "back")
            r2 = await s.chat("trader_ops", "How is AAPL doing?", [])
            assert r2["mode"] == "halted" and "certification" in r2["reply"]          # expired certification also halts cleanly
    asyncio.run(go())
