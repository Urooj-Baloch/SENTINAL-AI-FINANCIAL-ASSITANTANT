"""python -m sentinel.cli setup                       # first run: create .env and the three accounts
python -m sentinel.cli serve [--open]               # start the app (--open = open the browser)
python -m sentinel.cli create-user <name> <role>
python -m sentinel.cli inspect <command> [args...]  # MCP-marketplace onboarding: list a server's tools BEFORE trusting it"""
import os, sys
import getpass, secrets
from pathlib import Path
from .config import DATA_DIR, ROOT
from .security import UserStore

ACCOUNTS = (("trader_ops", "operator"), ("risk_officer", "approver"), ("platform_admin", "admin"))


def setup():
    env = ROOT / ".env"
    if not env.exists():
        template = (ROOT / ".env.example").read_text().splitlines()
        env.write_text("\n".join(("SENTINEL_SECRET=" + secrets.token_hex(32)) if l.startswith("SENTINEL_SECRET=") else l for l in template) + "\n")
        print("created .env with a new random secret")
    users = UserStore(DATA_DIR / "users.json")
    missing = [a for a in ACCOUNTS if a[0] not in users.users]
    if not missing:
        print("accounts already exist:", ", ".join(a[0] for a in ACCOUNTS))
        return
    pw = os.environ.get("SENTINEL_SETUP_PASSWORD")
    while not pw or len(pw) < 12:
        pw = getpass.getpass("Choose a password for the demo accounts (at least 12 characters): ")
        if len(pw) < 12:
            print("too short, try again")
            pw = None
    for name, role in missing:
        users.create(name, pw, role)
    print("created accounts (same password): " + ", ".join(f"{n} ({r})" for n, r in missing))


def main():
    a = [x for x in sys.argv[1:] if x != "--open"]
    if a[:1] == ["setup"]:
        setup()
    elif len(a) >= 3 and a[0] == "create-user":
        UserStore(DATA_DIR / "users.json").create(a[1], getpass.getpass("password (>=12 chars): "), a[2])
        print("created", a[1], a[2])
    elif a[:1] == ["serve"]:
        import uvicorn
        from .config import DEMO, HOST, PORT
        if "--open" in sys.argv:
            import socket, threading, time, webbrowser

            def _open():
                for _ in range(120):
                    try:
                        socket.create_connection(("127.0.0.1", PORT), 0.5).close()
                        time.sleep(1.0)
                        webbrowser.open(f"http://127.0.0.1:{PORT}")
                        return
                    except OSError:
                        time.sleep(0.5)
            threading.Thread(target=_open, daemon=True).start()
        print(f"Sentinel running at http://{HOST}:{PORT}" + ("  [SIMULATED PRICES: test mode]" if DEMO else "  [real market data]"))
        uvicorn.run("sentinel.api:app", host=HOST, port=PORT, log_level="warning", proxy_headers=True)
    elif a[:1] == ["inspect"] and len(a) >= 2:
        import asyncio
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def look():
            params = StdioServerParameters(command=a[1], args=a[2:])
            async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
                await s.initialize()
                for t in (await s.list_tools()).tools:
                    print(f"- {t.name}: {(t.description or '').strip().splitlines()[0] if t.description else ''}")
            print("\nReview these. Then add the server to MCP_REGISTRY with trusted=True and pinned_tools={...}.")
        asyncio.run(look())
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
