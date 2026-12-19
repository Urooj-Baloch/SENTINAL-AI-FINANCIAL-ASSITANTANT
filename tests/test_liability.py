"""Contract lifecycle, loss envelope, responsibility matrix and incident register (pure logic, no MCP server needed)."""
import sys, tempfile
from datetime import date, timedelta
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sentinel.agents import DataIntegrityError
from sentinel.contracts import CONTRACTS, ContractViolation, lifecycle
from sentinel.governance import RiskPolicy
from sentinel.liability import FAILURES, SEVERITIES, attribution, classify_close, classify_exception, loss_envelope, matrix, rules_in_force
from sentinel.store import Store


def store():
    return Store(Path(tempfile.mkdtemp()) / "s.db")


def test_lifecycle_status_and_days_left():
    c = CONTRACTS["assistant_agent"]
    today = date(2027, 1, 1)
    assert lifecycle(c, "2027-03-31", today)["status"] == "ACTIVE"
    assert lifecycle(c, "2027-03-31", today)["days_left"] == 89
    assert lifecycle(c, "2027-01-20", today)["status"] == "EXPIRING_SOON"
    assert lifecycle(c, "2027-01-01", today)["status"] == "EXPIRING_SOON"      # last valid day, same rule as the runtime
    assert lifecycle(c, "2026-12-31", today)["status"] == "EXPIRED"


def test_every_contract_is_complete():
    for name, c in CONTRACTS.items():
        assert c.agent_id == name and c.owner and c.version and c.escalation and c.data_scope
        assert c.authority in ("none", "propose", "execute_after_approval")
        assert c.issued_on <= c.certified_until
    assert CONTRACTS["trade_execution_agent"].authority == "execute_after_approval"
    assert all(CONTRACTS[n].authority == "none" for n in ("assistant_agent", "market_data_agent", "stock_predictor_agent"))


def test_loss_envelope_matches_policy():
    e = loss_envelope(RiskPolicy())
    assert e["per_trade_stressed_max"] == 500 and e["daily_loss_limit"] == 2000
    assert e["open_risk_cap"] == 2000                      # 5 x 500 = 2500 but the daily limit caps it
    assert e["max_total_exposure"] == 25000 and e["max_total_exposure_pct"] == 0.25
    e2 = loss_envelope(RiskPolicy(capital=200_000, max_open_positions=2))
    assert e2["per_trade_stressed_max"] == 1000 and e2["max_total_exposure"] == 20000
    assert "not a guarantee" in e["plain"]


def test_classify_close_attributes_losses():
    p = RiskPolicy()
    assert classify_close(50.0, p) is None and classify_close(0.0, p) is None
    assert classify_close(-100.0, p)[:2] == ("HUMAN_DECISION", "SEV4")
    assert classify_close(-500.0, p)[0] == "HUMAN_DECISION"                    # exactly at the limit is still inside it
    assert classify_close(-600.0, p)[:2] == ("LIMIT_BREACH", "SEV2")


def test_classify_exception():
    assert classify_exception(ContractViolation("kill switch engaged: all tool calls blocked")) is None
    assert classify_exception(DataIntegrityError("AAPL: latest bar is 9 days old")) == ("DATA_QUALITY", "SEV2")
    assert classify_exception(ContractViolation("tool 'x' not permitted by contract")) == ("CONTRACT_VIOLATION", "SEV3")
    assert classify_exception(ContractViolation("MCP server 'm' exposes unpinned tools ['evil']")) == ("SECURITY", "SEV2")
    assert classify_exception(RuntimeError("provider down")) == ("INFRASTRUCTURE", "SEV3")


def test_matrix_is_complete_and_names_an_owner():
    rows = matrix()
    assert {r["code"] for r in rows} == set(FAILURES) and len(rows) >= 9
    assert all(r["responsible"] and r["accountable"] and r["loss_bearer"] and r["first_response"] for r in rows)
    assert set(SEVERITIES) == {"SEV1", "SEV2", "SEV3", "SEV4"}


def test_incident_register_and_attribution():
    st = store()
    a = st.add_incident("DATA_QUALITY", "SEV2", "market_data_agent", "stale AAPL", "9 days old", 0.0)
    b = st.add_incident("LIMIT_BREACH", "SEV2", "trade_execution_agent", "big loss", "x", 650.0)
    c = st.add_incident("LIMIT_BREACH", "SEV2", "trade_execution_agent", "another", "x", 100.0)
    assert [i["status"] for i in st.list_incidents()] == ["OPEN"] * 3 and len(st.list_incidents("OPEN")) == 3
    st.resolve_incident(b, "risk_officer", "limits re-sized")
    st.resolve_incident(b, "someone_else", "second resolve must not overwrite")
    r = st.get_incident(b)
    assert r["status"] == "RESOLVED" and r["resolved_by"] == "risk_officer" and r["resolution"] == "limits re-sized"
    att = {x["responsible"]: x for x in attribution(st.list_incidents())}
    assert att["Risk office"]["loss_usd"] == 750.0 and att["Risk office"]["incidents"] == 2 and att["Risk office"]["open"] == 1
    assert att["External data provider (vendor)"]["loss_usd"] == 0.0


def test_kv_overrides_roundtrip():
    st = store()
    assert st.get_kv("cert:x") is None
    st.set_kv("cert:x", {"until": "2027-06-30"})
    assert st.get_kv("cert:x") == {"until": "2027-06-30"}
    st.del_kv("cert:x")
    assert st.get_kv("cert:x") is None
    assert st.kill_switch() == {"engaged": False}                           # generic kv does not disturb the kill switch


def test_rules_in_force_follow_the_policy():
    text = " ".join(f"{a} {b}" for a, b in rules_in_force(RiskPolicy(max_position_pct=0.10, allowed_symbols=("KO", "JNJ"))))
    assert "10%" in text and "KO, JNJ" in text and "Prohibited" in text
