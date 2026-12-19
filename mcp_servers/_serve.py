"""Shared launcher for the MCP market-data servers.

* default            : stdio transport. The Sentinel gateway starts the server as a child process.
* --http [--host H --port P] : a real network service (MCP Streamable HTTP, endpoint /mcp).
  Protected by a shared bearer token (MCP_SHARED_TOKEN). GET /healthz is open for load balancers.
"""
import hmac
import os
import sys


def _arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv and sys.argv.index(name) + 1 < len(sys.argv) else default


def security():
    """DNS-rebinding protection assumes localhost. A token-protected network service is reached by its service
    name (for example http://yahoo-mcp:9001), so the Host check is replaced by the bearer token."""
    if "--http" not in sys.argv:
        return None
    from mcp.server.transport_security import TransportSecuritySettings
    return TransportSecuritySettings(enable_dns_rebinding_protection=False)


class _Guard:
    """Pure ASGI wrapper: every request to the MCP endpoint must carry the shared bearer token."""

    def __init__(self, app, token):
        self.app, self.token = app, f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            if scope["path"] == "/healthz":
                await _reply(send, 200, b'{"ok": true}')
                return
            got = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(got, self.token):
                await _reply(send, 401, b'{"error": "missing or wrong bearer token"}')
                return
        await self.app(scope, receive, send)


async def _reply(send, status, body):
    await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": body})


def serve(mcp):
    if "--http" not in sys.argv:
        mcp.run()
        return
    token = os.environ.get("MCP_SHARED_TOKEN", "")
    if len(token) < 16:
        raise SystemExit("MCP_SHARED_TOKEN (16+ characters) must be set to serve over HTTP")
    import uvicorn
    uvicorn.run(_Guard(mcp.streamable_http_app(), token), host=_arg("--host", "0.0.0.0"),
                port=int(_arg("--port", "9001")), log_level="warning")
