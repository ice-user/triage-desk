"""Storage on SQLAlchemy 2 Core: tickets, users and login sessions.

The database is DATABASE_URL if set (Postgres on a hosted deployment, e.g. Neon or Render),
otherwise a SQLite file: DB_PATH if set, else <project>/instance/tickets.db. The environment is read
on every call and one engine is cached per URL, so tests can point DB_PATH at a temporary file with
monkeypatch.setenv("DB_PATH", ...) and get an isolated database.

The SQL is dialect-neutral: JSON columns use sqlalchemy.JSON and text search uses lower(...) LIKE.
"""
from __future__ import annotations

import os
import threading
from datetime import UTC, datetime
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy.engine import Engine

ROOT = Path(__file__).resolve().parent.parent
STATUSES = ("needs_review", "routed", "resolved")
ROLES = ("admin", "agent", "viewer")

metadata = sa.MetaData()

tickets = sa.Table(
    "tickets", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("created_at", sa.String(32), nullable=False),
    sa.Column("updated_at", sa.String(32), nullable=False),
    sa.Column("subject", sa.Text),
    sa.Column("body", sa.Text, nullable=False),
    sa.Column("requester", sa.Text),
    sa.Column("masked_text", sa.Text, nullable=False),
    sa.Column("status", sa.String(32), nullable=False),
    sa.Column("team", sa.String(100), nullable=False),
    sa.Column("team_source", sa.String(32), nullable=False),
    sa.Column("confidence", sa.Float),
    sa.Column("similarity", sa.Float),
    sa.Column("type", sa.String(32)),
    sa.Column("priority", sa.String(32)),
    sa.Column("reply", sa.Text),
    sa.Column("triage", sa.JSON(none_as_null=True)),
    sa.Column("ai", sa.JSON(none_as_null=True)),
    sa.Column("history", sa.JSON(none_as_null=True)),
    sa.Index("tickets_status", "status"),
)

users = sa.Table(
    "users", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("email", sa.String(320), nullable=False, unique=True),
    sa.Column("name", sa.String(200), nullable=False),
    sa.Column("role", sa.String(16), nullable=False),
    sa.Column("password_hash", sa.Text),  # NULL: password login not allowed (the shared demo user)
    sa.Column("created_at", sa.String(32), nullable=False),
)

sessions = sa.Table(
    "sessions", metadata,
    sa.Column("token_hash", sa.String(64), primary_key=True),
    sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    sa.Column("created_at", sa.String(32), nullable=False),
    sa.Column("expires_at", sa.String(32), nullable=False),
)

_TICKET_COLUMNS = tuple(c.name for c in tickets.columns if c.name != "id")

_lock = threading.Lock()
_engines: dict[str, Engine] = {}


# --- connection ---------------------------------------------------------------
def db_path() -> Path:
    """The SQLite file used when DATABASE_URL is not set."""
    return Path(os.getenv("DB_PATH") or ROOT / "instance" / "tickets.db")


def normalize_url(url: str) -> str:
    """Accept Render/Neon style URLs and point them at the psycopg 3 driver."""
    url = url.strip()
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def database_url() -> str:
    explicit = os.getenv("DATABASE_URL", "").strip()
    if explicit:
        return normalize_url(explicit)
    return "sqlite:///" + db_path().resolve().as_posix()


def engine() -> Engine:
    url = database_url()
    eng = _engines.get(url)
    if eng is None:
        with _lock:
            eng = _engines.get(url)
            if eng is None:
                if url.startswith("sqlite"):
                    db_path().parent.mkdir(parents=True, exist_ok=True)
                eng = sa.create_engine(url, pool_pre_ping=True)
                metadata.create_all(eng)
                _engines[url] = eng
    return eng


def init() -> None:
    """Create the tables (also happens on first use)."""
    engine()


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- tickets ---------------------------------------------------------------------
def _ticket_dict(row) -> dict:
    d = dict(row._mapping)
    d["history"] = d["history"] or []
    return d


def _ticket(row) -> dict | None:
    return None if row is None else _ticket_dict(row)


def _new_id(result) -> int:
    """Primary key of the row an INSERT just created (always present for a single-row insert)."""
    pk = result.inserted_primary_key
    if pk is None:
        raise RuntimeError("database did not return the new row's id")
    return int(pk[0])


def insert(ticket: dict) -> dict:
    values = {c: ticket[c] for c in _TICKET_COLUMNS if c in ticket}
    with engine().begin() as con:
        new_id = _new_id(con.execute(sa.insert(tickets).values(**values)))
        return _ticket_dict(con.execute(sa.select(tickets).where(tickets.c.id == new_id)).first())


def get(ticket_id: int) -> dict | None:
    with engine().connect() as con:
        return _ticket(con.execute(sa.select(tickets).where(tickets.c.id == ticket_id)).first())


def update(ticket_id: int, changes: dict) -> dict | None:
    values = {c: changes[c] for c in _TICKET_COLUMNS if c in changes}
    with engine().begin() as con:
        if values:
            con.execute(sa.update(tickets).where(tickets.c.id == ticket_id).values(**values))
        return _ticket(con.execute(sa.select(tickets).where(tickets.c.id == ticket_id)).first())


def delete(ticket_id: int) -> bool:
    with engine().begin() as con:
        return con.execute(sa.delete(tickets).where(tickets.c.id == ticket_id)).rowcount > 0


def list_tickets(status: str | None = None, team: str | None = None, q: str | None = None,
                 limit: int = 200) -> tuple[list[dict], dict]:
    stmt = sa.select(tickets)
    if status and status != "all":
        stmt = stmt.where(tickets.c.status == status)
    if team:
        stmt = stmt.where(tickets.c.team == team)
    if q and q.strip():
        # Escape LIKE wildcards so "%" and "_" in a search match literally.
        term = q.strip().lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like = f"%{term}%"
        stmt = stmt.where(sa.or_(sa.func.lower(sa.func.coalesce(tickets.c.subject, "")).like(like, escape="\\"),
                                 sa.func.lower(tickets.c.body).like(like, escape="\\"),
                                 sa.func.lower(sa.func.coalesce(tickets.c.requester, "")).like(like, escape="\\")))
    stmt = stmt.order_by(tickets.c.created_at.desc(), tickets.c.id.desc()).limit(limit)
    with engine().connect() as con:
        items = [_ticket_dict(r) for r in con.execute(stmt)]
        counts = {"all": 0, **{s: 0 for s in STATUSES}}
        for st, n in con.execute(sa.select(tickets.c.status, sa.func.count()).group_by(tickets.c.status)):
            counts[st] = n
            counts["all"] += n
    return items, counts


def stats_rows() -> list[tuple[str, dict | None]]:
    """(status, ai result) for every ticket: what /api/stats aggregates."""
    with engine().connect() as con:
        return [(r[0], r[1]) for r in con.execute(sa.select(tickets.c.status, tickets.c.ai))]


# --- users -------------------------------------------------------------------------
def _user(row) -> dict | None:
    return dict(row._mapping) if row is not None else None


def get_user_by_email(email: str) -> dict | None:
    with engine().connect() as con:
        return _user(con.execute(sa.select(users).where(users.c.email == email.strip().lower())).first())


def get_user(user_id: int) -> dict | None:
    with engine().connect() as con:
        return _user(con.execute(sa.select(users).where(users.c.id == user_id)).first())


def list_users() -> list[dict]:
    with engine().connect() as con:
        return [dict(r._mapping) for r in con.execute(sa.select(users).order_by(users.c.id))]


def create_user(email: str, name: str, role: str, password_hash: str | None) -> dict | None:
    """Insert a user; None if the email is taken."""
    email = email.strip().lower()
    with engine().begin() as con:
        if con.execute(sa.select(users.c.id).where(users.c.email == email)).first():
            return None
        try:
            with con.begin_nested():
                new_id = _new_id(con.execute(sa.insert(users).values(
                    email=email, name=name.strip(), role=role, password_hash=password_hash,
                    created_at=now())))
        except sa.exc.IntegrityError:  # lost a race with another request
            return None
        return _user(con.execute(sa.select(users).where(users.c.id == new_id)).first())


# --- sessions ----------------------------------------------------------------------
def create_session(token_hash: str, user_id: int, created_at: str, expires_at: str) -> None:
    with engine().begin() as con:
        con.execute(sa.delete(sessions).where(sessions.c.expires_at < created_at))  # tidy expired rows
        con.execute(sa.insert(sessions).values(token_hash=token_hash, user_id=user_id,
                                               created_at=created_at, expires_at=expires_at))


def user_for_session(token_hash: str, at: str) -> dict | None:
    """The user who owns a live (not expired) session."""
    stmt = (sa.select(users).select_from(sessions.join(users, users.c.id == sessions.c.user_id))
            .where(sessions.c.token_hash == token_hash, sessions.c.expires_at > at))
    with engine().connect() as con:
        return _user(con.execute(stmt).first())


def delete_session(token_hash: str) -> None:
    with engine().begin() as con:
        con.execute(sa.delete(sessions).where(sessions.c.token_hash == token_hash))
