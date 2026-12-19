"""SQLite state: proposals awaiting humans, paper positions, kill switch."""
import json, sqlite3, threading, time
from datetime import datetime, timezone


def _today_start():
    return datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS proposals(id TEXT PRIMARY KEY, created REAL, expires REAL,
                requested_by TEXT, status TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS positions(id INTEGER PRIMARY KEY AUTOINCREMENT, proposal_id TEXT,
                symbol TEXT, qty INTEGER, entry REAL, stop REAL, tp REAL, opened REAL,
                closed REAL, exit_price REAL, pnl REAL);
            CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS incidents(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, category TEXT, severity TEXT,
                agent TEXT, title TEXT, detail TEXT, loss_usd REAL, ref TEXT, reported_by TEXT, status TEXT,
                resolved_by TEXT, resolved_ts REAL, resolution TEXT);""")

    def _x(self, sql, args=()):
        with self.lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur

    # kill switch
    def kill_switch(self):
        r = self._x("SELECT value FROM kv WHERE key='kill'").fetchone()
        return json.loads(r["value"]) if r else {"engaged": False}

    def set_kill_switch(self, engaged, by, reason):
        v = json.dumps({"engaged": engaged, "by": by, "reason": reason, "ts": time.time()})
        self._x("INSERT OR REPLACE INTO kv VALUES('kill', ?)", (v,))

    # generic key/value (per-agent suspension, re-certification)
    def get_kv(self, key):
        r = self._x("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(r["value"]) if r else None

    def set_kv(self, key, value):
        self._x("INSERT OR REPLACE INTO kv VALUES(?, ?)", (key, json.dumps(value)))

    def del_kv(self, key):
        self._x("DELETE FROM kv WHERE key=?", (key,))

    # incidents
    def add_incident(self, category, severity, agent, title, detail="", loss_usd=0.0, ref="", reported_by="system"):
        return self._x("INSERT INTO incidents(ts,category,severity,agent,title,detail,loss_usd,ref,reported_by,status) VALUES(?,?,?,?,?,?,?,?,?,'OPEN')",
                       (time.time(), category, severity, agent, title[:200], detail[:1000], float(loss_usd or 0.0), ref, reported_by)).lastrowid

    def list_incidents(self, status=None, limit=100):
        q, a = (("SELECT * FROM incidents WHERE status=? ORDER BY id DESC LIMIT ?", (status, limit)) if status
                else ("SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,)))
        return [dict(r) for r in self._x(q, a).fetchall()]

    def get_incident(self, iid):
        r = self._x("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
        return dict(r) if r else None

    def resolve_incident(self, iid, by, note):
        self._x("UPDATE incidents SET status='RESOLVED', resolved_by=?, resolved_ts=?, resolution=? WHERE id=? AND status='OPEN'",
                (by, time.time(), note[:500], iid))

    # proposals
    def add_proposal(self, pid, requested_by, status, payload, ttl):
        now = time.time()
        self._x("INSERT INTO proposals VALUES(?,?,?,?,?,?)",
                (pid, now, now + ttl, requested_by, status, json.dumps(payload, default=str)))

    def get_proposal(self, pid):
        r = self._x("SELECT * FROM proposals WHERE id=?", (pid,)).fetchone()
        return self._prop(r) if r else None

    def list_proposals(self, status=None):
        q, a = ("SELECT * FROM proposals WHERE status=? ORDER BY created DESC", (status,)) if status else \
               ("SELECT * FROM proposals ORDER BY created DESC", ())
        return [self._prop(r) for r in self._x(q, a).fetchall()]

    def set_status(self, pid, status, payload=None):
        if payload is None:
            self._x("UPDATE proposals SET status=? WHERE id=?", (status, pid))
        else:
            self._x("UPDATE proposals SET status=?, payload=? WHERE id=?", (status, json.dumps(payload, default=str), pid))

    @staticmethod
    def _prop(r):
        d = dict(r)
        d["payload"] = json.loads(d["payload"])
        return d

    # positions
    def open_position(self, pid, symbol, qty, entry, stop, tp):
        return self._x("INSERT INTO positions(proposal_id,symbol,qty,entry,stop,tp,opened) VALUES(?,?,?,?,?,?,?)",
                       (pid, symbol, qty, entry, stop, tp, time.time())).lastrowid

    def open_positions(self):
        return [dict(r) for r in self._x("SELECT * FROM positions WHERE closed IS NULL").fetchall()]

    def close_position(self, pos_id, price):
        r = self._x("SELECT * FROM positions WHERE id=?", (pos_id,)).fetchone()
        pnl = round((price - r["entry"]) * r["qty"], 2)
        self._x("UPDATE positions SET closed=?, exit_price=?, pnl=? WHERE id=?", (time.time(), price, pnl, pos_id))
        return pnl

    def set_position_levels(self, pos_id, stop, tp):
        self._x("UPDATE positions SET stop=?, tp=? WHERE id=? AND closed IS NULL", (stop, tp, pos_id))

    def get_position(self, pos_id):
        r = self._x("SELECT * FROM positions WHERE id=?", (pos_id,)).fetchone()
        return dict(r) if r else None

    def closed_positions(self, limit=10):
        return [dict(r) for r in self._x("SELECT * FROM positions WHERE closed IS NOT NULL ORDER BY closed DESC LIMIT ?", (limit,)).fetchall()]

    def total_realized_pnl(self):
        return float(self._x("SELECT COALESCE(SUM(pnl),0) s FROM positions WHERE closed IS NOT NULL").fetchone()["s"])

    def realized_pnl_today(self):
        r = self._x("SELECT COALESCE(SUM(pnl),0) s FROM positions WHERE closed>=?", (_today_start(),)).fetchone()
        return float(r["s"])
