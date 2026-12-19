# Sentinel v4: a governed multi-agent trading desk on real MCP servers

Paper trading only (no real money). Not financial advice.

## What changed in v4

| Your requirement | What v4 does |
|---|---|
| **Fewer agents** | **4 agents, down from 5** (7 in v2). The *Risk Assessment* "agent" had no tools and did arithmetic, so it is now a deterministic **risk gate** (`build_proposal` + the governance engine): nothing that can hallucinate with money. Removed earlier: Chart Vision, Market Insight. |
| **Ethical governance** | Audited and **kept**: contracts, loss envelope, incident register, kill switch, circuit breaker, tamper-evident audit chain. The Control tab now shows, per agent, *what a failure costs* and *which safeguard catches it*. |
| **Human in the loop** | Audited and **kept** (LangGraph interrupt, four-eyes, durable pause, re-check at approval). Improved: the approval queue is **live**, shows expiry, worst-case loss and the user's own stop/target levels, and the approve step is now atomic (see Parallel). |
| **Parallel, no sign-out** | The old UI held one global token, so a second login replaced the first. Now every person is an independent **seat**: sign in as Trader Ops *and* Risk Officer together, switch with one click or use **Split view**. Signing out ends one seat only. |
| **UI** | New light beige/brown design, bold type, **4 tabs**: Assistant, Markets, Desk (approvals + portfolio), Control. No essay blocks. |
| **Real server** | MCP servers can run as **real network services** (Streamable HTTP + bearer token) via Docker Compose, in addition to local stdio. Demo mode and `start_demo.bat` are gone. |
| **Better predicting** | Multi-factor ensemble whose probability is **earned by a walk-forward backtest** on the same stock (details below). |

## Agents

| Agent | Job | Tools | Money authority |
|---|---|---|---|
| Market Data | Fetch and validate prices (history + quote fetched in parallel) | `market:get_history`, `market:get_quote` | none |
| Analyst | Calibrated BUY / SELL / HOLD view | none | none |
| Trade Execution | Paper order after human approval | `broker:paper_order` | execute after approval |
| Assistant | Read-only Q&A, can never trade | market + portfolio reads | none |

Pipeline: `market_data → analyst → risk gate → [HUMAN APPROVAL] → trade_execution`.

## Parallel working

* **Seats.** Each sign-in is its own session (own token, own chat, own tab). Tokens refresh automatically (up to 8 h), and `/auth/logout` revokes just that session.
* **Background runs.** `POST /runs` returns at once; symbols are analysed 3 at a time. The approver's Desk updates within seconds via a light `/pulse` heartbeat, and a new proposal triggers a notification.
* **Safe under concurrency.** The governance re-check and the paper order happen under one lock, so two approvers acting at the same moment cannot spend the same daily loss budget.
* The MCP servers are async and fetch different symbols in parallel with a per-symbol lock.

## Prediction engine

Six transparent factors (trend, momentum, moving-average cross, 200-day regime, stretch vs mean, overbought/oversold) are combined and damped when volatility spikes. The system then **replays itself through the stock's last year** (only past data at each step) and counts how often a signal like today's was right over the next 5 days. That hit rate, shrunk toward the base rate, is the probability shown. If it is below 52% the BUY becomes HOLD.

Measured on simulated random walks (no real edge): out-of-sample BUY hit rate 50.7%, and the gate downgrades most raw BUYs, so the model does not invent skill. On trending data it finds the edge. This is still a statistical baseline, **not a profitable strategy**.

## Run it

**Windows, local:** double-click `start.bat` (installs, creates `.env` and the three accounts, opens http://127.0.0.1:8443).
**Windows, demo (to show approval and ethics checks):** double-click `start_demo.bat`. Prices are simulated and trend up, so BUY proposals appear for the approver. It keeps its own data and accounts, shows a red TEST PRICES banner, and leaves real-data `start.bat` untouched.

**On a server (recommended):**
```bash
cp .env.example .env     # set SENTINEL_SECRET, MCP_SHARED_TOKEN, ALPHAVANTAGE_API_KEY
docker compose run --rm sentinel python -m sentinel.cli setup
docker compose up -d --build        # then put HTTPS (Caddy/nginx) in front of :8443
```
Accounts: `trader_ops` (operator), `risk_officer` (approver), `platform_admin` (admin).

## Tests

`python -m pytest -q tests` → **59 tests**, offline, no keys. New in v4: calibration honesty, no look-ahead, background runs, parallel approvals, two simultaneous sessions with per-session logout, token cap, real HTTP MCP server with token auth and fallback.

## Known limits

* Live Yahoo Finance and Alpha Vantage were **not reachable from the build environment**; real-feed code is covered by tests with simulated responses. Run one live check (Control → Live data check) before presenting. The Docker files were not run in the build environment.
* Yahoo access through `yfinance` is unofficial; Alpha Vantage's free tier is about 25 requests/day and 100 bars (the backtest is thinner on the backup).
* The hash chain detects edits but not deletion of the newest entries. TLS and single sign-on are deployment work.
* The IEEE report still describes v3 and needs updating for v4.
