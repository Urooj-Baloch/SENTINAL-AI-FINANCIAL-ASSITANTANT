"""Human-facing control plane. Binds to localhost by default. Every route needs a signed token + role."""
import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, Request
import os, re
from pydantic import BaseModel, Field
from .config import DATA_DIR, DEMO, MONITOR_SECONDS
from .contracts import CONTRACTS, ContractViolation
from .liability import FAILURES, SEVERITIES
from .orchestrator import Sentinel
from .security import SESSION_MAX_SECONDS, AuthError, RateLimiter, UserStore, get_secret, issue_token, require, verify_token

S: dict = {}


@asynccontextmanager
async def lifespan(app):
    S["secret"], S["users"], S["rl"] = get_secret(), UserStore(DATA_DIR / "users.json"), RateLimiter(limit=300)   # several signed-in sessions, each polling a light heartbeat
    async with Sentinel() as s:
        S["s"] = s
        task = asyncio.create_task(_protection_loop(s)) if MONITOR_SECONDS > 0 else None
        try:
            yield
        finally:
            if task:
                task.cancel()


async def _protection_loop(s):
    while True:
        await asyncio.sleep(MONITOR_SECONDS)
        try:
            await s.monitor("system")
        except Exception as e:
            s.audit.append("monitor_error", "system", {"error": f"{type(e).__name__}: {e}"[:300]})


app = FastAPI(title="Sentinel control plane", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/", include_in_schema=False)
async def dashboard():
    from fastapi.responses import FileResponse
    r = FileResponse(Path(__file__).parent / "dashboard.html")
    r.headers["Content-Security-Policy"] = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline' https://fonts.googleapis.com; "
                                                     "font-src https://fonts.gstatic.com; img-src data:; connect-src 'self'")
    return r


@app.exception_handler(AuthError)
async def _auth_err(request, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse({"error": str(exc)}, status_code=exc.status)


@app.middleware("http")
async def _headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.update({"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store", "X-Frame-Options": "DENY"})
    return resp


def who(perm):
    def dep(request: Request):
        h = request.headers.get("authorization", "")
        if not h.startswith("Bearer "):
            raise AuthError("missing bearer token")
        claims = verify_token(S["secret"], h[7:])
        if claims.get("jti") and S["s"].store.get_kv("revoked:" + claims["jti"]):
            raise AuthError("this session was signed out")
        S["rl"].check(claims["sub"])
        require(claims, perm)
        return claims
    return dep


class Login(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)

class Run(BaseModel):
    symbols: list[str] = Field(min_length=1, max_length=20)

class Note(BaseModel):
    note: str = Field("", max_length=500)

class Approve(BaseModel):
    note: str = Field("", max_length=500)
    stop_loss_pct: float | None = Field(None, gt=0, le=50)       # user's own auto-close levels (percent)
    take_profit_pct: float | None = Field(None, gt=0, le=500)

class Exits(BaseModel):
    stop_loss_pct: float = Field(gt=0, le=50)
    take_profit_pct: float = Field(gt=0, le=500)

class Msg(BaseModel):
    role: str = Field(max_length=12)
    content: str = Field(max_length=2000)

class Chat(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[Msg] = Field(default_factory=list, max_length=12)

class Recert(BaseModel):
    until: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    reason: str = Field(min_length=3, max_length=500)

class Suspend(BaseModel):
    suspended: bool
    reason: str = Field(min_length=3, max_length=500)

class IncidentIn(BaseModel):
    category: str = Field(max_length=32)
    severity: str = Field(max_length=8)
    title: str = Field(min_length=3, max_length=200)
    detail: str = Field("", max_length=1000)
    loss_usd: float = Field(0.0, ge=0, le=1e9)

class Resolve(BaseModel):
    note: str = Field(min_length=3, max_length=500)

class Provider(BaseModel):
    enabled: bool
    reason: str = Field(min_length=3, max_length=500)

class Kill(BaseModel):
    engaged: bool
    reason: str = Field(max_length=500)


@app.post("/auth/login")
async def login(b: Login):
    try:
        role = S["users"].authenticate(b.username, b.password)
    except AuthError as e:
        S["s"].audit.append("login_failed", b.username, {"why": str(e)})
        raise
    S["s"].audit.append("login", b.username, {"role": role})
    return {"token": issue_token(S["secret"], b.username, role), "role": role, "expires_in": 900, "session_max": SESSION_MAX_SECONDS}


@app.post("/auth/refresh")
async def refresh(c=Depends(who("read"))):
    """Sliding session: swap a still-valid token for a fresh one. Never beyond SESSION_MAX_SECONDS since sign-in."""
    if time.time() - c.get("orig", c["iat"]) > SESSION_MAX_SECONDS:
        raise AuthError("session is too old, please sign in again")
    return {"token": issue_token(S["secret"], c["sub"], c["role"], orig=c.get("orig"), jti=c.get("jti")), "role": c["role"], "expires_in": 900}


@app.post("/auth/logout")
async def logout(c=Depends(who("read"))):
    """Ends THIS session only. Other signed-in people (and their agents) are not affected."""
    if c.get("jti"):
        S["s"].store.set_kv("revoked:" + c["jti"], {"exp": c["exp"]})
    S["s"].audit.append("logout", c["sub"], {})
    return {"ok": True}


@app.get("/pulse")
async def pulse(c=Depends(who("read"))):
    return S["s"].pulse()


@app.get("/contracts")
async def contracts(c=Depends(who("read"))):
    return S["s"].contracts_view()

@app.post("/contracts/{agent}/recertify")
async def recertify(agent: str, b: Recert, c=Depends(who("kill_switch"))):
    try:
        S["s"].recertify(agent, b.until, c["sub"], b.reason)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return next(a for a in S["s"].contracts_view()["agents"] if a["agent_id"] == agent)

@app.post("/contracts/{agent}/suspend")
async def suspend(agent: str, b: Suspend, c=Depends(who("kill_switch"))):
    try:
        S["s"].set_suspended(agent, b.suspended, c["sub"], b.reason)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return next(a for a in S["s"].contracts_view()["agents"] if a["agent_id"] == agent)

@app.get("/governance")
async def governance(c=Depends(who("read"))):
    return S["s"].governance_view()

@app.get("/incidents")
async def incidents(status: str | None = None, c=Depends(who("read"))):
    if status not in (None, "OPEN", "RESOLVED"):
        raise HTTPException(422, "status must be OPEN or RESOLVED")
    return S["s"].store.list_incidents(status, 200)

@app.post("/incidents")
async def report_incident(b: IncidentIn, c=Depends(who("read"))):
    if b.category not in FAILURES or b.severity not in SEVERITIES:
        raise HTTPException(422, "unknown category or severity")
    iid = S["s"].record_incident(b.category, b.severity, "manual-report", b.title, b.detail, b.loss_usd, by=c["sub"])
    if iid is None:
        raise HTTPException(500, "could not record the incident")
    return S["s"].store.get_incident(iid)

@app.post("/incidents/{iid}/resolve")
async def resolve_incident(iid: int, b: Resolve, c=Depends(who("approve"))):
    try:
        S["s"].resolve_incident(iid, c["sub"], b.note)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return S["s"].store.get_incident(iid)

@app.get("/health")
async def health(c=Depends(who("read"))):
    return await S["s"].health()

@app.post("/providers/{name}")
async def set_provider(name: str, b: Provider, c=Depends(who("kill_switch"))):
    """Admin: take a data server out of service or put it back (the other server takes over)."""
    try:
        S["s"].set_provider_enabled(name, b.enabled, c["sub"], b.reason)
    except ValueError as e:
        raise HTTPException(404, str(e))
    return next(x for x in (await S["s"].health())["servers"] if x["server"] == name)

@app.post("/health/test-servers")
async def test_servers(c=Depends(who("read"))):
    return await S["s"].test_servers(c["sub"])

@app.post("/health/probe")
async def probe(c=Depends(who("read"))):
    return await S["s"].probe(c["sub"])

@app.get("/policy")
async def policy(c=Depends(who("read"))):
    from dataclasses import asdict
    return asdict(S["s"].policy)

@app.post("/runs")
async def runs(b: Run, c=Depends(who("run"))):
    bad = [x for x in b.symbols if x not in S["s"].policy.allowed_symbols]
    if bad:
        raise HTTPException(422, f"symbols outside approved universe: {bad}")
    return S["s"].start_run(list(dict.fromkeys(b.symbols)), c["sub"])      # returns at once; the work continues in the background


@app.get("/runs/{job_id}")
async def run_status(job_id: str, c=Depends(who("read"))):
    job = S["s"].jobs.get(job_id)
    if not job:
        raise HTTPException(404, "unknown run")
    return S["s"].job_view(job)

@app.get("/proposals")
async def proposals(status: str | None = None, c=Depends(who("read"))):
    return S["s"].store.list_proposals(status)

@app.post("/proposals/{pid}/approve")
async def approve(pid: str, b: Approve, c=Depends(who("approve"))):
    try:
        return await S["s"].approve(pid, c["sub"], b.note, b.stop_loss_pct, b.take_profit_pct)
    except PermissionError as e:
        raise HTTPException(403, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))

@app.post("/proposals/{pid}/reject")
async def reject(pid: str, b: Note, c=Depends(who("approve"))):
    try:
        await S["s"].reject(pid, c["sub"], b.note)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return {"status": "REJECTED_BY_HUMAN"}

@app.get("/positions")
async def positions(c=Depends(who("read"))):
    return S["s"].store.open_positions()

@app.get("/insights")
async def insights(symbols: str = "", c=Depends(who("read"))):
    s = S["s"]
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or list(s.policy.allowed_symbols)[:20]
    if len(syms) > 20 or any(not re.fullmatch(r"[A-Z]{1,5}", x) for x in syms):
        raise HTTPException(422, "up to 20 valid US tickers (letters only)")
    return await s.insights(list(dict.fromkeys(syms)))

@app.get("/portfolio")
async def portfolio(c=Depends(who("read"))):
    return await S["s"].portfolio()

@app.post("/positions/{pos_id}/exits")
async def set_exits(pos_id: int, b: Exits, c=Depends(who("approve"))):
    """Change when an open position is closed automatically (stop-loss / take-profit, percent of buy price)."""
    try:
        return S["s"].set_position_exits(pos_id, b.stop_loss_pct, b.take_profit_pct, c["sub"])
    except ValueError as e:
        raise HTTPException(409, str(e))

@app.post("/positions/{pos_id}/close")
async def close_position(pos_id: int, c=Depends(who("approve"))):
    try:
        return await S["s"].close_position(pos_id, c["sub"])
    except (ValueError, ContractViolation) as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(502, f"could not close position: {e}")

@app.post("/chat")
async def chat(b: Chat, c=Depends(who("read"))):
    return await S["s"].chat(c["sub"], b.message, [m.model_dump() for m in b.history])

@app.post("/monitor")
async def monitor(c=Depends(who("run"))):
    try:
        return await S["s"].monitor(c["sub"])
    except ContractViolation as e:
        raise HTTPException(409, str(e))

@app.get("/status")
async def status(c=Depends(who("read"))):
    s = S["s"]
    return {"kill_switch": s.store.kill_switch(), "daily_budget_remaining": round(s.gov.daily_budget(), 2),
            "realized_pnl_today": s.store.realized_pnl_today(), "audit_chain_ok": s.audit.verify()[0],
            "demo": DEMO, "market_provider": os.environ.get("MARKET_PROVIDER", "yfinance"),
            "market_servers": s.gw.providers("market"), "assistant_mode": s.assistant.mode_label(), "capital": s.policy.capital,
            "flags": s.flags()}

@app.post("/kill-switch")
async def kill(b: Kill, c=Depends(who("kill_switch"))):
    (S["s"].trip_kill_switch if b.engaged else S["s"].release_kill_switch)(c["sub"], b.reason)
    return S["s"].store.kill_switch()

@app.get("/audit")
async def audit(limit: int = 50, c=Depends(who("read"))):
    return S["s"].audit.tail(min(limit, 500))

@app.get("/audit/verify")
async def verify(c=Depends(who("read"))):
    ok, bad = S["s"].audit.verify()
    return {"ok": ok, "first_bad_seq": bad}
