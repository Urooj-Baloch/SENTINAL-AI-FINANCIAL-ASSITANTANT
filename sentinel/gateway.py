"""MCP gateway: the ONLY way agents reach tools.

Every call is contract-checked, kill-switch-checked and audited. Agents ask for a logical
server group ("market"); the gateway sends the call to the first healthy server in that group
and, if it fails, automatically retries on the next one (failover). A failed server is skipped
for a cool-down period and then tried again, so the application keeps running when one data
provider is down, rate-limited or misbehaving.
"""
import asyncio
import json
import os
import time
from contextlib import AsyncExitStack

import anyio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .contracts import ContractViolation

try:                                     # Python 3.11+ has it built in; anyio installs the backport on 3.10
    BaseExceptionGroup
except NameError:  # pragma: no cover
    from exceptiongroup import BaseExceptionGroup

# Environment passed to tool servers. Secrets are NOT included unless a server lists them in "secrets".
_SAFE_ENV = ("PATH", "PYTHONPATH", "MARKET_PROVIDER", "MARKET_DRIFT", "HOME", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
             "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA")


class AllProvidersFailed(RuntimeError):
    """Every server in a group failed. Callers show a clear error instead of crashing."""


class MCPGateway:
    def __init__(self, registry, audit, store, cooldown_seconds=60, connect_timeout=30):
        self.registry, self.audit, self.store = registry, audit, store
        self.cooldown, self.connect_timeout = cooldown_seconds, connect_timeout
        self.sessions, self.local = {}, {}
        self._tasks, self._stopping = {}, asyncio.Event()
        self._restart = {name: asyncio.Event() for name in registry}
        self.state = {name: {"status": "NOT_CONNECTED", "error": None, "calls": 0, "failures": 0,
                             "consecutive_failures": 0, "cooldown_until": 0.0, "last_ok": None}
                      for name in registry}

    # ------------------------------------------------------------------ lifecycle
    def register_local(self, server, tools: dict):
        self.local[server] = tools

    async def start(self):
        """Connect every trusted server. Each server runs in its own supervisor task, so a server that
        crashes (at start-up or later) cannot take the application or the other server down with it."""
        self._stopping = asyncio.Event()
        self._tasks = {}
        ready = {}
        for name, cfg in sorted(self.registry.items(), key=lambda kv: kv[1].get("priority", 99)):
            if not cfg.get("trusted"):
                self.state[name]["status"] = "BLOCKED_UNTRUSTED"
                self.audit.append("mcp_server_skipped", "gateway", {"server": name, "reason": "untrusted"})
                continue
            ready[name] = asyncio.Event()
            self._tasks[name] = asyncio.create_task(self._supervise(name, cfg, ready[name]), name=f"mcp-{name}")
        if ready:
            await asyncio.wait([asyncio.create_task(e.wait()) for e in ready.values()], timeout=self.connect_timeout + 5)
        for g in {cfg.get("group", n) for n, cfg in self.registry.items()}:
            if not self.providers(g):
                self.audit.append("mcp_group_unavailable", "gateway", {"group": g})

    async def _supervise(self, name, cfg, ready):
        """Keep one MCP server connected. If it dies, mark it DOWN and reconnect after the cool-down."""
        st = self.state[name]
        while not self._stopping.is_set():
            try:
                async with AsyncExitStack() as stack:
                    await self._connect(name, cfg, stack)
                    ready.set()
                    restart = self._restart[name]
                    restart.clear()
                    waiters = [asyncio.create_task(self._stopping.wait()), asyncio.create_task(restart.wait())]
                    try:                                              # stay connected until the app stops or the
                        await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)   # connection breaks
                    finally:
                        for w in waiters:
                            w.cancel()
                    if restart.is_set() and not self._stopping.is_set():
                        st.update(status="RESTARTING")
                        self.audit.append("mcp_server_restarting", "gateway", {"server": name, "reason": st["error"]})
                        continue                                      # leaving the block closes the dead process
            except asyncio.CancelledError:
                raise
            except BaseException as e:  # noqa: BLE001 - crashed, missing, hung or untrustworthy server
                root = _root_cause(e)
                if isinstance(root, ContractViolation):               # unpinned tools: refuse, never retry
                    st.update(status="REJECTED", error=str(root))
                    self.sessions.pop(name, None)
                    ready.set()
                    return
                err = f"{type(root).__name__}: {root}"[:300]
                st.update(status="DOWN", error=err)
                self.audit.append("mcp_server_down", "gateway", {"server": name, "error": err,
                                                                 "retry_in_s": self.cooldown})
            finally:
                self.sessions.pop(name, None)
                if st["status"] == "CONNECTED":
                    st["status"] = "NOT_CONNECTED"
            ready.set()
            try:                                                      # wait, then try to reconnect
                await asyncio.wait_for(self._stopping.wait(), self.cooldown)
            except asyncio.TimeoutError:
                pass

    @staticmethod
    def server_env(cfg):
        """Environment for one tool server: safe variables plus ONLY the secrets that server is allowed."""
        env = {k: os.environ[k] for k in _SAFE_ENV if k in os.environ}
        env.update({k: os.environ[k] for k in cfg.get("secrets", ()) if os.environ.get(k)})
        env.update(cfg.get("env", {}))
        return env

    async def _connect(self, name, cfg, stack):
        if cfg.get("url"):                                  # a real network MCP service (Streamable HTTP + bearer token)
            from mcp.client.streamable_http import streamablehttp_client
            r, w, _ = await stack.enter_async_context(streamablehttp_client(cfg["url"], headers=cfg.get("headers") or None))
        else:                                               # a child process over stdio
            params = StdioServerParameters(command=cfg["command"], args=cfg["args"], env=self.server_env(cfg))
            r, w = await stack.enter_async_context(stdio_client(params))
        s = await stack.enter_async_context(ClientSession(r, w))
        with anyio.fail_after(self.connect_timeout):       # a hung or crashed server must not block start-up
            await s.initialize()
            exposed = {t.name for t in (await s.list_tools()).tools}
        extra = exposed - set(cfg["pinned_tools"])
        if extra:                                                           # tool poisoning / rug-pull defence
            self.audit.append("mcp_server_rejected", "gateway", {"server": name, "unpinned_tools": sorted(extra)})
            raise ContractViolation(f"MCP server '{name}' exposes unpinned tools {sorted(extra)}")
        self.sessions[name] = s
        self.state[name].update(status="CONNECTED", error=None, cooldown_until=0.0)
        self.audit.append("mcp_server_connected", "gateway", {"server": name, "tools": sorted(exposed),
                                                              "role": cfg.get("label", name)})

    async def stop(self):
        if not getattr(self, "_tasks", None):
            return
        self._stopping.set()
        done, pending = await asyncio.wait(list(self._tasks.values()), timeout=10)
        for t in pending:
            t.cancel()
        self._tasks = {}

    # ------------------------------------------------------------------ routing
    def group_members(self, group):
        return sorted([n for n, c in self.registry.items() if c.get("group", n) == group],
                      key=lambda n: self.registry[n].get("priority", 99))

    def is_disabled(self, name):
        return bool(self.store.get_kv(f"provider_disabled:{name}"))

    def providers(self, group):
        """Connected, enabled servers for a group, best first. Servers cooling down after a failure go last."""
        now = time.time()
        ready = [n for n in self.group_members(group) if n in self.sessions and not self.is_disabled(n)]
        return sorted(ready, key=lambda n: (self.state[n]["cooldown_until"] > now, self.registry[n].get("priority", 99)))

    def _mark_ok(self, name):
        self.state[name].update(consecutive_failures=0, cooldown_until=0.0, last_ok=time.time(), status="CONNECTED")
        self.state[name]["calls"] += 1

    def _mark_failed(self, name, err):
        st = self.state[name]
        st["calls"] += 1
        st["failures"] += 1
        st["consecutive_failures"] += 1
        st["error"] = err
        st["cooldown_until"] = time.time() + self.cooldown

    # ------------------------------------------------------------------ calls
    async def call(self, rt, server, tool, args, run_id=""):
        """Call `tool` on a local server, a single MCP server, or a server group (with failover)."""
        agent = rt.c.agent_id
        key = f"{server}:{tool}"
        try:
            if self.store.kill_switch().get("engaged"):
                raise ContractViolation("kill switch engaged: all tool calls blocked")
            rt.authorize_tool(key)
        except ContractViolation as e:
            self.audit.append("tool_denied", agent, {"tool": key, "run": run_id, "why": str(e)})
            raise
        self.audit.append("tool_call", agent, {"tool": key, "args": args, "run": run_id})
        t0 = time.perf_counter()
        try:
            if server in self.local:
                res, served_by = self.local[server][tool](**args), server
            else:
                res, served_by = await self._call_group(agent, server, tool, args, run_id)
        except Exception as e:
            self.audit.append("tool_error", agent, {"tool": key, "run": run_id, "ms": round((time.perf_counter() - t0) * 1000),
                                                    "error": f"{type(e).__name__}: {e}"[:300]})
            raise
        if isinstance(res, dict) and server not in self.local:
            res = {**res, "served_by": served_by}
        self.audit.append("tool_result", agent, {"tool": key, "run": run_id, "server": served_by,
                                                 "ms": round((time.perf_counter() - t0) * 1000), "result": _trim(res)})
        return res

    async def call_one(self, rt, name, tool, args):
        """Call ONE named MCP server directly (no failover). Used by the admin 'test both servers' check.
        Same checks as every call: kill switch, contract, audit before and after."""
        agent, key = rt.c.agent_id, f"market:{tool}"
        if self.store.kill_switch().get("engaged"):
            raise ContractViolation("kill switch engaged: all tool calls blocked")
        rt.authorize_tool(key)
        if name not in self.sessions:
            raise RuntimeError(f"{name} is not connected ({self.state[name]['status']})")
        self.audit.append("tool_call", agent, {"tool": key, "args": args, "run": "server_test", "server": name})
        t0 = time.perf_counter()
        try:
            raw = await asyncio.wait_for(self.sessions[name].call_tool(tool, args), 30)
            if raw.isError:
                raise RuntimeError(raw.content[0].text if raw.content else "tool error")
            res = json.loads(raw.content[0].text)
        except Exception as e:
            self.audit.append("tool_error", agent, {"tool": key, "run": "server_test", "server": name,
                                                    "ms": round((time.perf_counter() - t0) * 1000), "error": f"{type(e).__name__}: {e}"[:300]})
            raise
        self.audit.append("tool_result", agent, {"tool": key, "run": "server_test", "server": name,
                                                 "ms": round((time.perf_counter() - t0) * 1000), "result": _trim(res)})
        return res

    async def _call_group(self, agent, group, tool, args, run_id):
        candidates = self.providers(group)
        if not candidates:
            members = self.group_members(group)
            if not members:
                raise RuntimeError(f"unknown tool server '{group}'")
            raise AllProvidersFailed(f"no '{group}' data server is available (connected and enabled): "
                                     + ", ".join(f"{m}={self.state[m]['status']}" + (" (disabled by admin)" if self.is_disabled(m) else "")
                                                 for m in members))
        errors = []
        for i, name in enumerate(candidates):
            tool_error = False
            try:
                raw = await asyncio.wait_for(self.sessions[name].call_tool(tool, args), 30)
                if raw.isError:
                    tool_error = True                                   # the server answered with an error
                    raise RuntimeError(raw.content[0].text if raw.content else "tool error")
                res = json.loads(raw.content[0].text)
                self._mark_ok(name)
                if i > 0:                                                   # a backup answered
                    self.audit.append("provider_failover", "gateway", {"group": group, "tool": tool, "run": run_id,
                                                                       "served_by": name, "failed": [e[0] for e in errors],
                                                                       "agent": agent})
                return res, name
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"[:300]
                self._mark_failed(name, msg)
                errors.append((name, msg))
                if not tool_error:                                      # broken pipe, dead process or hang:
                    self._restart[name].set()                           # ask the supervisor to restart it
                self.audit.append("provider_error", "gateway", {"server": name, "tool": tool, "run": run_id, "error": msg})
        raise AllProvidersFailed("all '" + group + "' data servers failed: " + "; ".join(f"{n}: {m}" for n, m in errors))

    # ------------------------------------------------------------------ health
    async def ping(self, name):
        sess = self.sessions.get(name)
        if not sess:
            return None
        t0 = time.perf_counter()
        exposed = {t.name for t in (await asyncio.wait_for(sess.list_tools(), 10)).tools}
        return exposed, round((time.perf_counter() - t0) * 1000)


def _root_cause(e):
    """The first real exception inside (possibly nested) exception groups raised by the MCP client."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return e


def _trim(obj, n=300):
    s = json.dumps(obj, default=str)
    return {"preview": s[:n], "truncated": len(s) > n}
