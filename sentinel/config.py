"""Central configuration and the MCP server registry (the allow-list of tool servers)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_env = ROOT / ".env"
if _env.exists():                                   # tiny .env loader (no extra dependency)
    for _l in _env.read_text().splitlines():
        if "=" in _l and not _l.strip().startswith("#"):
            _k, _v = _l.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.split("#")[0].strip())
DEMO = os.environ.get("SENTINEL_DEMO", "") == "1"
if DEMO:
    os.environ["MARKET_PROVIDER"] = "synthetic"
    os.environ.setdefault("MARKET_DRIFT", "0.004")
SYMBOLS = tuple(x.strip().upper() for x in os.environ.get("SENTINEL_SYMBOLS", "").split(",") if x.strip())
MONITOR_SECONDS = int(os.environ.get("SENTINEL_MONITOR_SECONDS", "60"))
HOST = os.environ.get("SENTINEL_HOST", "127.0.0.1")       # 0.0.0.0 on a server (put TLS in front of it)
PORT = int(os.environ.get("SENTINEL_PORT", "8443"))


def _percent(name, default, lo, hi):
    """Read a percentage such as 10 (meaning 10%) from .env and return it as a fraction (0.10)."""
    raw = os.environ.get(name, "").strip().rstrip("%")
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise SystemExit(f"{name} must be a number of percent, e.g. 10  (got '{raw}')")
    if not lo <= value <= hi:
        raise SystemExit(f"{name} must be between {lo} and {hi} percent (got {value})")
    return value / 100


# Exit levels attached to every new paper trade (percent of the buy price).
STOP_LOSS_PCT = _percent("SENTINEL_STOP_LOSS_PERCENT", 0.03, 0.5, 20)
TAKE_PROFIT_PCT = _percent("SENTINEL_TAKE_PROFIT_PERCENT", 0.06, 1, 50)
# After a provider fails, the gateway skips it for this many seconds and uses the backup.
PROVIDER_COOLDOWN_SECONDS = int(os.environ.get("SENTINEL_PROVIDER_COOLDOWN", "60"))
DATA_DIR = Path(os.environ.get("SENTINEL_DATA", ROOT / "data"))
if DEMO:
    DATA_DIR = DATA_DIR.parent / (DATA_DIR.name + "_demo")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# MCP server registry.
# * Only servers with trusted=True are connected. A new server must be reviewed by a person and
#   added with a PINNED tool list; if it later exposes an unpinned tool, the gateway refuses it.
# * Servers in the same "group" provide the same tools. Agents ask for the group ("market"), and
#   the gateway tries the servers in "priority" order, so if the primary fails the backup answers
#   and the application keeps working.
# * "secrets" lists the environment variables a server may receive; no other secret is passed on.
_MCP_DIR = ROOT / "mcp_servers"
MARKET_TOOLS = {"get_history", "get_quote"}
def _server(name, label, script, priority, secrets):
    """One registry entry. By default the server is a child process over stdio. Set <NAME>_MCP_URL (for example
    YAHOO_MCP_URL=http://yahoo-mcp:9001/mcp) and the gateway connects to a real network MCP service instead,
    authenticating with MCP_SHARED_TOKEN."""
    entry = {"label": label, "group": "market", "priority": priority, "trusted": True,
             "pinned_tools": MARKET_TOOLS, "secrets": secrets}
    url = os.environ.get(f"{name.upper()}_MCP_URL", "").strip()
    if url:
        token = os.environ.get("MCP_SHARED_TOKEN", "")
        entry.update(url=url, headers={"Authorization": f"Bearer {token}"} if token else {})
    else:
        entry.update(command=sys.executable, args=[str(_MCP_DIR / script)])
    return entry


MCP_REGISTRY = {
    "yahoo": _server("yahoo", "Yahoo Finance MCP (primary)", "yahoo_server.py", 1, ()),
    "alphavantage": _server("alphavantage", "Alpha Vantage MCP (backup)", "alphavantage_server.py", 2, ("ALPHAVANTAGE_API_KEY",)),
}
