"""Ticket storage: one SQLite file, standard library only.

The file is DB_PATH if set, otherwise <project>/instance/tickets.db. The path is read on every
call, so tests can point it at a temporary file with monkeypatch.setenv("DB_PATH", ...).
JSON fields (triage, ai, history) are stored as TEXT.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATUSES = ("needs_review", "routed", "resolved")

_lock = threading.Lock()
_ready: set[str] = set()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    subject     TEXT,
    body        TEXT NOT NULL,
    requester   TEXT,
    masked_text TEXT NOT NULL,
    status      TEXT NOT NULL,
    team        TEXT NOT NULL,
    team_source TEXT NOT NULL,
    confidence  REAL,
    similarity  REAL,
    type        TEXT,
    priority    TEXT,
    reply       TEXT,
    triage      TEXT,
    ai          TEXT,
    history     TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS tickets_status ON tickets(status);
"""
_JSON = ("triage", "ai", "history")
_COLUMNS = ("created_at", "updated_at", "subject", "body", "requester", "masked_text", "status", "team",
            "team_source", "confidence", "similarity", "type", "priority", "reply", "triage", "ai", "history")


def db_path() -> Path:
    return Path(os.getenv("DB_PATH") or ROOT / "instance" / "tickets.db")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _connect() -> sqlite3.Connection:
    path = db_path()
    key = str(path.resolve())
    con = None
    if key not in _ready:
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path, check_same_thread=False)
        con.executescript(_SCHEMA)
        _ready.add(key)
    con = con or sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def _row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    for k in _JSON:
        d[k] = json.loads(d[k]) if d[k] else ([] if k == "history" else None)
    return d


def _dump(k, v):
    return json.dumps(v) if k in _JSON and v is not None else v


def insert(ticket: dict) -> dict:
    cols = [c for c in _COLUMNS if c in ticket]
    with _lock:
        con = _connect()
        try:
            with con:
                cur = con.execute(f"INSERT INTO tickets ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                                  [_dump(c, ticket[c]) for c in cols])
            return _row(con.execute("SELECT * FROM tickets WHERE id = ?", (cur.lastrowid,)).fetchone())
        finally:
            con.close()


def get(ticket_id: int) -> dict | None:
    with _lock:
        con = _connect()
        try:
            return _row(con.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone())
        finally:
            con.close()


def update(ticket_id: int, changes: dict) -> dict | None:
    cols = [c for c in _COLUMNS if c in changes]
    with _lock:
        con = _connect()
        try:
            if cols:
                with con:
                    con.execute(f"UPDATE tickets SET {', '.join(f'{c} = ?' for c in cols)} WHERE id = ?",
                                [_dump(c, changes[c]) for c in cols] + [ticket_id])
            return _row(con.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone())
        finally:
            con.close()


def delete(ticket_id: int) -> bool:
    with _lock:
        con = _connect()
        try:
            with con:
                return con.execute("DELETE FROM tickets WHERE id = ?", (ticket_id,)).rowcount > 0
        finally:
            con.close()


def list_tickets(status: str | None = None, team: str | None = None, q: str | None = None,
                 limit: int = 200) -> tuple[list[dict], dict]:
    where, args = [], []
    if status and status != "all":
        where.append("status = ?")
        args.append(status)
    if team:
        where.append("team = ?")
        args.append(team)
    if q and q.strip():
        like = f"%{q.strip().lower()}%"
        where.append("(lower(coalesce(subject, '')) LIKE ? OR lower(body) LIKE ? OR lower(coalesce(requester, '')) LIKE ?)")
        args += [like, like, like]
    sql = "SELECT * FROM tickets" + (f" WHERE {' AND '.join(where)}" if where else "")
    sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
    with _lock:
        con = _connect()
        try:
            items = [_row(r) for r in con.execute(sql, args + [limit]).fetchall()]
            counts = {"all": 0, **{s: 0 for s in STATUSES}}
            for r in con.execute("SELECT status, COUNT(*) AS n FROM tickets GROUP BY status"):
                counts[r["status"]] = r["n"]
                counts["all"] += r["n"]
        finally:
            con.close()
    return items, counts
