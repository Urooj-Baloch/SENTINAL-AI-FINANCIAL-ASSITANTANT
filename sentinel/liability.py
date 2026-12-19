"""Liability and incident management: if something fails, how much can be lost, who is responsible,
who bears the loss and what happens next. Everything here is computed from the live RiskPolicy and the
live incident register; nothing is hard-coded to a demo number.

Paper trading note: no real money moves. These rules define how a LIVE deployment would assign loss, and
they are enforced and recorded the same way in paper mode so the process is rehearsed."""
from dataclasses import dataclass

from .contracts import ContractViolation


# ---------------------------------------------------------------- failure taxonomy + responsibility matrix
@dataclass(frozen=True)
class FailureType:
    code: str
    label: str
    example: str
    responsible: str      # the party whose control failed (does the fixing)
    accountable: str      # the single role that answers for it
    loss_bearer: str      # who absorbs the money loss in a live deployment
    first_response: str


FAILURES = {f.code: f for f in (
    FailureType("DATA_QUALITY", "Bad or stale market data",
                "Provider returns a stale bar, a zero price or a quote that disagrees with history.",
                "External data provider (vendor)", "data-platform",
                "Vendor under SLA credit; remainder accepted by the capital owner",
                "Block the run, keep the last good data, open a vendor ticket"),
    FailureType("MODEL_ERROR", "Model or AI output wrong",
                "The prediction agent states figures that cannot be reproduced from raw data.",
                "Model owner (quant research)", "quant-research",
                "Capital owner, after the model owner's post-incident review",
                "Reject the output, re-validate the model before re-enabling"),
    FailureType("CONTRACT_VIOLATION", "Agent stepped outside its contract",
                "Agent used a tool it was not allowed, ran past its lifetime or budget, or its certification expired.",
                "Agent owner named in the contract", "the contract owner",
                "Agent owner's business unit",
                "Halt the agent, escalate to the owner, re-certify before restart"),
    FailureType("LIMIT_BREACH", "A risk limit was exceeded",
                "A single trade lost more than the per-trade limit, or a position gapped through its stop.",
                "Risk office", "risk-office",
                "Capital owner; limits are re-sized after review",
                "Stop new orders, review sizing and gap assumptions"),
    FailureType("LOSS_LIMIT", "Daily loss limit reached (circuit breaker)",
                "Realized losses for the day reached the daily loss limit and the kill switch tripped automatically.",
                "Risk office", "risk-office",
                "Capital owner (loss is inside the approved appetite)",
                "Kill switch stays on until an admin reviews and releases it"),
    FailureType("EXECUTION", "Execution problem",
                "Price moved between approval and order, or an order could not be filled as expected.",
                "Trading operations", "trading-ops",
                "Capital owner for market moves; broker for broker faults",
                "Cancel the stale proposal, re-run analysis"),
    FailureType("INFRASTRUCTURE", "Platform or MCP tool failure",
                "Both market-data MCP servers are down, time out or return errors (one failing alone is handled by automatic failover).",
                "Platform engineering", "platform",
                "Not a trading loss unless positions were unprotected; then the capital owner",
                "Fail closed, restore a server, run a live data check"),
    FailureType("SECURITY", "Security event",
                "Unpinned tool on an MCP server, forged token, repeated failed sign-ins.",
                "Platform security", "platform",
                "Platform owner",
                "Block the server or account, review the audit chain"),
    FailureType("HUMAN_DECISION", "Approved trade lost money within limits",
                "A human approved a trade that all rules passed and it still lost, inside the stated worst case.",
                "Nobody at fault: accepted market risk", "risk-office",
                "Capital owner (this is the risk the limits were designed to allow)",
                "No action unless a pattern appears; review in the periodic risk meeting"),
    FailureType("OTHER", "Other / manually reported",
                "Anything a person reports that does not fit the types above.",
                "Triage by risk office", "risk-office", "Decided at triage", "Risk office triages within the target time"),
)}

SEVERITIES = {
    "SEV1": {"label": "Critical", "meaning": "Loss limit reached, kill switch tripped, or unprotected positions.", "respond_within": "Immediately"},
    "SEV2": {"label": "High", "meaning": "A risk limit was exceeded or data integrity was lost.", "respond_within": "1 hour"},
    "SEV3": {"label": "Medium", "meaning": "An agent was halted or a tool failed; no money lost.", "respond_within": "1 business day"},
    "SEV4": {"label": "Low", "meaning": "Informational, a safeguard worked as designed.", "respond_within": "Next review"},
}

# Reference frameworks. "Inspired by" on purpose: this is a design mapping, not a compliance certification.
STANDARDS = (
    ("Maker-checker (four-eyes)", "Implemented: every order needs a second person; the requester can never approve their own request."),
    ("Pre-trade controls (SEC Rule 15c3-5(c)(1); MiFID II RTS 6 Art. 15)",
     "Partial: capital/loss thresholds, a 1% price-drift check and a duplicate-position block run before every order and again at approval. "
     "Not covered: per-order price collars against a market reference, message-rate limits, annual review and CEO certification."),
    ("Kill functionality (MiFID II RTS 6 Art. 12)",
     "Partial: one switch halts every agent and blocks every new order. Paper orders fill at once, so there are no resting orders to cancel."),
    ("Model risk management (US interagency SR 26-2, which replaced SR 11-7 in April 2026)",
     "Partial: each agent has an owner, version, purpose, expiry and known limits, and outputs are checked against raw data. "
     "Not covered: independent validation, backtesting and outcomes analysis."),
    ("Least privilege for AI agents (OWASP Top 10 for LLM 2025, LLM06 Excessive Agency)",
     "Implemented: per-agent tool allow-lists, a read-only assistant, and human approval before the one high-impact action (placing an order)."),
    ("Record keeping (SEC Rule 17a-4: WORM or audit-trail alternative)",
     "Partial: a hash chain detects edited, deleted or reordered entries, but cannot recreate an original record or detect removal of the newest entries; no WORM storage or retention policy."),
    ("Human oversight (EU AI Act Art. 14)",
     "Applied voluntarily: trading assistance is not an Annex III high-risk use, so Art. 14 does not legally apply; we follow its intent."),
    ("AI risk management (NIST AI RMF 1.0; ISO/IEC 42001)",
     "Partial: technical controls only (failure modes, incidents, owners). ISO/IEC 42001 certifies an organisation's management system, which software alone cannot meet."),
    ("Incident management", "Implemented: severity levels, response targets, a named accountable role and a resolution note for each incident. Targets are policy choices, not measured service levels."),
)


# ---------------------------------------------------------------- how much can be lost
def loss_envelope(policy):
    """The bound on loss, from the live policy. The last figure is deliberately the unflattering one."""
    cap = policy.capital
    per_trade = cap * policy.max_loss_per_trade_pct
    daily = cap * policy.daily_loss_limit_pct
    per_position = cap * policy.max_position_pct
    total_exposure = per_position * policy.max_open_positions
    return {
        "capital": round(cap, 2),
        "per_trade_stressed_max": round(per_trade, 2),
        "daily_loss_limit": round(daily, 2),
        "open_risk_cap": round(min(per_trade * policy.max_open_positions, daily), 2),
        "max_total_exposure": round(total_exposure, 2),
        "max_total_exposure_pct": round(total_exposure / cap, 4) if cap else 0.0,
        "assumptions": {
            "stop_loss_pct": policy.stop_loss_pct, "gap_multiplier": policy.gap_multiplier,
            "max_open_positions": policy.max_open_positions, "max_position_pct": policy.max_position_pct,
        },
        "plain": (f"A stop-loss is not a guarantee. Sizing assumes a price can gap to {policy.gap_multiplier:g}x the stop distance, "
                  f"which caps one trade at ${per_trade:,.0f} and a day at ${daily:,.0f}. If every stop failed completely, the most that "
                  f"could be lost is the money invested: up to ${total_exposure:,.0f} ({total_exposure / cap:.0%} of capital)."),
    }


def classify_exception(e):
    """(category, severity) for an exception that halted an agent run, or None when it should not open an incident."""
    from .agents import DataIntegrityError  # local import: agents imports contracts
    msg = str(e)
    if "kill switch engaged" in msg.lower():
        return None            # the kill switch itself is already an incident; do not duplicate it per blocked call
    if isinstance(e, DataIntegrityError):
        return "DATA_QUALITY", "SEV2"
    if isinstance(e, ContractViolation):
        return ("SECURITY", "SEV2") if "unpinned" in msg else ("CONTRACT_VIOLATION", "SEV3")
    return "INFRASTRUCTURE", "SEV3"


def classify_close(pnl, policy):
    """Attribute a realized loss. Returns (category, severity, note) or None for a profit/flat close."""
    if pnl >= 0:
        return None
    loss = -pnl
    limit = policy.capital * policy.max_loss_per_trade_pct
    if loss > limit:
        return "LIMIT_BREACH", "SEV2", f"loss ${loss:,.2f} exceeded the per-trade limit ${limit:,.2f}"
    return "HUMAN_DECISION", "SEV4", f"loss ${loss:,.2f} is inside the per-trade limit ${limit:,.2f}: accepted market risk"


def attribution(incidents):
    """Total loss by responsible party, from the incident register (what was actually recorded)."""
    out = {}
    for i in incidents:
        f = FAILURES.get(i["category"], FAILURES["OTHER"])
        row = out.setdefault(f.responsible, {"responsible": f.responsible, "incidents": 0, "open": 0, "loss_usd": 0.0})
        row["incidents"] += 1
        row["open"] += i["status"] == "OPEN"
        row["loss_usd"] = round(row["loss_usd"] + (i["loss_usd"] or 0.0), 2)
    return sorted(out.values(), key=lambda r: -r["loss_usd"])


def matrix():
    return [{"code": f.code, "label": f.label, "example": f.example, "responsible": f.responsible, "accountable": f.accountable,
             "loss_bearer": f.loss_bearer, "first_response": f.first_response} for f in FAILURES.values()]


def rules_in_force(p):
    """Plain-language list of the live rules, taken from the active policy (so it can never drift from what is enforced)."""
    return [
        ("Human approval", "No order exists until a different person approves it." if p.auto_approve_notional <= 0
         else f"Orders under ${p.auto_approve_notional:,.0f} may auto-approve; everything else needs a human."),
        ("Position size", f"At most {p.max_position_pct:.0%} of capital (${p.capital * p.max_position_pct:,.0f}) in one stock."),
        ("Loss per trade", f"Stressed worst case capped at {p.max_loss_per_trade_pct:.1%} of capital (${p.capital * p.max_loss_per_trade_pct:,.0f})."),
        ("Loss per day", f"Daily loss budget {p.daily_loss_limit_pct:.0%} of capital (${p.capital * p.daily_loss_limit_pct:,.0f}); the circuit breaker trips the kill switch at that point."),
        ("Stop-loss / take-profit", f"Every order carries a {p.stop_loss_pct:.0%} stop-loss and a {p.take_profit_pct:.0%} take-profit."),
        ("Open positions", f"At most {p.max_open_positions} at a time, one per stock."),
        ("No short selling", "Allowed" if p.allow_short else "Prohibited."),
        ("No leverage", "Allowed" if p.allow_leverage else "Prohibited."),
        ("Approved stocks", ", ".join(p.allowed_symbols)),
        ("Minimum quality", f"AI confidence at least {p.min_confidence:.0%}; unverified-claim risk at most {p.max_hallucination_risk:.0%}."),
        ("Real data only", "Simulated prices are allowed (demo mode)." if p.allow_synthetic else "Simulated prices can never drive a proposal."),
        ("Proposal lifetime", f"A proposal expires after {p.proposal_ttl_seconds // 60} minutes; if the price drifts more than {p.max_price_drift_at_approval:.0%} before approval it is cancelled."),
    ]
