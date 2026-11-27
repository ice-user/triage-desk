"""Service-desk triage web app: a ticket inbox. JSON API under /api, the website at /.

Tickets are triaged when they arrive and saved with SQLAlchemy: SQLite (DB_PATH, default
instance/tickets.db) or Postgres when DATABASE_URL is set. Everything under /api needs a signed-in
user (see api/auth.py) except health, metrics, teams, samples and /api/auth/*.

    uvicorn api.main:app --port 8000          # then open http://localhost:8000

Set GROQ_API_KEY (free at https://console.groq.com/keys) to enable the LLM escalation agent.
LLM_MODEL and LLM_BASE_URL point it at another model or any OpenAI-compatible server (e.g. Ollama).
"""
from __future__ import annotations

import json
import logging
import os
import random
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import joblib
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api import agent, auth, store
from api.replies import clean_reply
from triage.clean import ticket_text
from triage.policy import CONFIDENCE_THRESHOLD, HISTORY_THRESHOLD, route_batch, route_one
from triage.retrieve import TicketIndex

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))
AGENT_LIMIT_PER_HOUR = int(os.getenv("AGENT_LIMIT_PER_HOUR", "40"))

log = logging.getLogger("triage")
logging.basicConfig(level=logging.INFO, format="%(message)s")

_bundle = joblib.load(ARTIFACTS / "model.joblib")
MODEL = _bundle["model"]
KB = _bundle["kb"]
INDEX = TicketIndex(MODEL.vectorizer, KB)
QUEUES = MODEL.classifiers["queue"].classes_.tolist()
METRICS = json.loads((ARTIFACTS / "metrics.json").read_text())
SAMPLES = json.loads((ARTIFACTS / "samples.json").read_text())
HARD = json.loads((ARTIFACTS / "hard.json").read_text())

@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.init()
    auth.bootstrap_admin()
    yield


app = FastAPI(title="Service Desk Triage Agent", version="1.3.0", lifespan=lifespan)

# Role guards: viewer < agent < admin. Use as `dependencies=[as_agent]`, or `user: dict = as_agent`.
signed_in = Depends(auth.current_user)
as_agent = Depends(auth.require_role("agent"))
as_admin = Depends(auth.require_role("admin"))


class Ticket(BaseModel):
    subject: str | None = Field(None, max_length=300, examples=["VPN keeps disconnecting"])
    body: str = Field(..., min_length=5, max_length=6000,
                      examples=["Since this morning the VPN drops every 10 minutes on my laptop."])


class AgentRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=6000)


# --- helpers ------------------------------------------------------------------
def analyse(text: str) -> dict:
    """Classifier output for every field, ranked, plus evidence words for the queue."""
    X = MODEL.vectorizer.transform([text])
    fields = {}
    for name, clf in MODEL.classifiers.items():
        p = clf.predict_proba(X)[0]
        order = np.argsort(p)[::-1]
        fields[name] = {
            "label": str(clf.classes_[order[0]]),
            "confidence": float(p[order[0]]),
            "ranked": [{"label": str(clf.classes_[i]), "confidence": float(p[i])} for i in order],
        }
    fields["queue"]["evidence"] = MODEL.explain(X, "queue", fields["queue"]["label"], k=6)
    return fields


def similar(text: str, k: int = 3) -> list[dict]:
    return [{"s": h["subject"], "t": h["text"], "a": h["answer"], "q": h["queue"], "similarity": h["similarity"]}
            for h in INDEX.search(text, k)]


_calls: dict[str, deque] = defaultdict(deque)


def rate_limit(request: Request, user: dict | None = None):
    """Per-user (per-IP when signed out) limit on LLM calls so a public demo can't exhaust the free quota."""
    key = f"user:{user['id']}" if user else auth.client_ip(request)
    q, now = _calls[key], time.time()
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= AGENT_LIMIT_PER_HOUR:
        raise HTTPException(429, f"Agent limit reached ({AGENT_LIMIT_PER_HOUR} calls per hour). Try again later.")
    q.append(now)


# --- Auth ---------------------------------------------------------------------
class Login(BaseModel):
    email: str = Field(..., max_length=320)
    password: str = Field(..., max_length=1000)


class NewUser(BaseModel):
    email: str = Field(..., max_length=320)
    name: str = Field(..., min_length=1, max_length=200)
    password: str = Field(..., max_length=1000)
    role: Literal["admin", "agent", "viewer"] = "agent"


@app.post("/api/auth/login")
def login(body: Login, request: Request, response: Response):
    auth.check_login_allowed(request)
    user = store.get_user_by_email(body.email)
    stored = user["password_hash"] if user else None
    # Always run the (slow) hash check so an unknown email costs the same as a wrong password.
    ok = auth.verify_password(body.password, stored or auth.DUMMY_HASH)
    if not (ok and stored and user):
        auth.record_login_failure(request)
        raise HTTPException(401, "Wrong email or password")
    auth.start_session(response, request, user)
    return {"user": auth.public_user(user)}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    auth.end_session(response, request)
    return {"ok": True}


@app.post("/api/auth/demo")
def demo_login(request: Request, response: Response):
    if not auth.demo_mode():
        raise HTTPException(404, "Demo mode is off")
    user = auth.demo_user()
    auth.start_session(response, request, user)
    return {"user": auth.public_user(user)}


@app.get("/api/auth/me")
def me(user: dict = signed_in):
    return {"user": auth.public_user(user)}


@app.get("/api/auth/config")
def auth_config():
    return {"demo_mode": auth.demo_mode()}


@app.get("/api/users", dependencies=[as_admin])
def list_users():
    return [auth.public_user(u) for u in store.list_users()]


@app.post("/api/users", status_code=201, dependencies=[as_admin])
def add_user(u: NewUser):
    try:
        created = auth.create_user(u.email, u.name, u.password, u.role)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if created is None:
        raise HTTPException(409, f"{u.email} already exists")
    return auth.public_user(created)


# --- API ----------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"status": "ok", "kb_size": len(KB), "queues": len(QUEUES), "llm_enabled": agent.enabled(),
            "llm_model": agent.model_name(),
            "history_threshold": HISTORY_THRESHOLD, "confidence_threshold": CONFIDENCE_THRESHOLD}


@app.get("/api/metrics")
def metrics():
    return METRICS


@app.get("/api/samples")
def samples():
    return SAMPLES


@app.get("/api/hard", dependencies=[as_agent])
def hard():
    return HARD


def triage_ticket(subject: str | None, body: str) -> dict:
    """The full triage pipeline, shared by /api/triage and ticket creation."""
    start = time.perf_counter()
    text = ticket_text(subject, body)  # cleaned + PII-masked before anything else sees it
    if len(text) < 10:
        raise HTTPException(422, "Ticket text too short after cleaning")
    decision = route_one(MODEL, KB, text, history_matrix=INDEX.matrix)
    result: dict[str, Any] = {"masked_text": text, "decision": decision, "fields": analyse(text), "similar": similar(text)}
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    log.info(json.dumps({"event": "triage", "source": decision["source"], "queue": decision["queue"],
                         "latency_ms": result["latency_ms"]}))
    return result


@app.post("/api/triage", dependencies=[signed_in])
def triage(t: Ticket):
    return triage_ticket(t.subject, t.body)


def check_agent_allowed(request: Request, user: dict | None = None) -> None:
    """Raises 503 (agent off) or 429 (rate limit). Runs before any LLM work starts."""
    if not agent.enabled():
        raise HTTPException(503, "The LLM agent is off: set GROQ_API_KEY (or LLM_BASE_URL) on the server.")
    rate_limit(request, user)


def agent_candidates(fields: dict) -> list[dict]:
    return [{"queue": r["label"], "p": round(r["confidence"], 3)} for r in fields["queue"]["ranked"][:3]]


def _log_agent(out: dict) -> None:
    log.info(json.dumps({"event": "agent", "queue": out.get("queue"), "tool_calls": out.get("tool_calls"),
                         "latency_ms": out.get("latency_ms")}))


def ask_agent(text: str, fields: dict, request: Request, user: dict | None = None) -> dict:
    """Run the LLM agent on already-masked text. Raises 503 (off), 429 (rate limit) or 502 (failed)."""
    check_agent_allowed(request, user)
    start = time.perf_counter()
    try:
        out = agent.run_agent(text, agent_candidates(fields), QUEUES, INDEX.search)
    except Exception as exc:  # an LLM failure must never take the app down
        log.warning("llm_agent_failed %s", exc)
        raise HTTPException(502, f"Agent failed: {exc}") from exc
    out["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    _log_agent(out)
    return out


@app.post("/api/agent")
def run_agent(req: AgentRequest, request: Request, user: dict = as_agent):
    text = ticket_text(None, req.text)
    return ask_agent(text, analyse(text), request, user)


@app.post("/api/triage/batch", dependencies=[signed_in])
def triage_batch(tickets: list[Ticket]):
    if len(tickets) > 500:
        raise HTTPException(413, "max 500 tickets per batch")
    return [triage(t) for t in tickets]


# --- Ticket inbox -----------------------------------------------------------------
TYPES = ("Incident", "Request", "Problem", "Change")
PRIORITIES = ("low", "medium", "high")
SOURCE_TO_TEAM_SOURCE = {"history_match": "seen_before", "classifier": "model", "escalate": "unsure"}


class NewTicket(Ticket):
    requester: str | None = Field(None, max_length=200, examples=["Priya (Finance)"])


class TicketPatch(BaseModel):
    team: str | None = None
    priority: Literal["low", "medium", "high"] | None = None
    type: Literal["Incident", "Request", "Problem", "Change"] | None = None
    reply: str | None = Field(None, max_length=20000)
    status: Literal["needs_review", "routed", "resolved"] | None = None


def _pct(x: float | None) -> str:
    return f"{round((x or 0) * 100)}%"


def _event(action: str, detail: str, at: str | None = None, by: str | None = None) -> dict:
    """A history entry. `by` is the person's name; system entries (auto-routing) leave it out."""
    ev = {"at": at or store.now(), "action": action, "detail": detail}
    if by:
        ev["by"] = by
    return ev


def create_ticket(t: NewTicket, created_at: str | None = None, by: str | None = None) -> dict:
    """Triage a new ticket straight away and save it."""
    result = triage_ticket(t.subject, t.body)
    decision, fields, sims = result["decision"], result["fields"], result["similar"]
    team = decision["queue"]
    team_source = SOURCE_TO_TEAM_SOURCE.get(decision["source"], "unsure")
    probs = {r["label"]: r["confidence"] for r in fields["queue"]["ranked"]}
    confidence = round(float(probs.get(team, decision.get("confidence", 0.0))), 4)
    similarity = sims[0]["similarity"] if sims else decision.get("similarity")
    similarity = round(float(similarity), 4) if similarity is not None else None
    if team_source == "seen_before":
        detail = f"Auto-routed to {team} (seen before, {_pct(decision.get('similarity', similarity))} alike)"
    elif team_source == "model":
        detail = f"Auto-routed to {team} (model {_pct(confidence)} confident)"
    else:
        detail = f"Needs review: model unsure ({_pct(confidence)} confident, best guess {team})"
    at = created_at or store.now()
    subject = t.subject.strip() if t.subject and t.subject.strip() else None
    requester = t.requester.strip() if t.requester and t.requester.strip() else None
    return store.insert({
        "created_at": at, "updated_at": at, "subject": subject, "body": t.body, "requester": requester,
        "masked_text": result["masked_text"],
        "status": "needs_review" if team_source == "unsure" else "routed",
        "team": team, "team_source": team_source, "confidence": confidence, "similarity": similarity,
        "type": fields["type"]["label"], "priority": fields["priority"]["label"],
        "reply": clean_reply(sims[0]["a"]) if sims else "",
        "triage": result, "ai": None,
        "history": [_event("created", "Ticket added", at, by), _event("triaged", detail, at)],
    })


def _get_or_404(ticket_id: int) -> dict:
    t = store.get(ticket_id)
    if t is None:
        raise HTTPException(404, f"Ticket {ticket_id} not found")
    return t


@app.get("/api/teams")
def teams():
    return sorted(QUEUES)


@app.get("/api/tickets", dependencies=[signed_in])
def list_tickets(status: str | None = None, team: str | None = None, q: str | None = None, limit: int = 200):
    if status not in (None, "", "all", *store.STATUSES):
        raise HTTPException(422, f"status must be one of: all, {', '.join(store.STATUSES)}")
    items, counts = store.list_tickets(status or None, team or None, q, max(1, min(limit, 1000)))
    return {"items": items, "counts": counts}


@app.post("/api/tickets", status_code=201)
def new_ticket(t: NewTicket, user: dict = as_agent):
    return create_ticket(t, by=user["name"])


@app.post("/api/tickets/bulk", status_code=201)
def bulk_tickets(tickets: list[NewTicket], user: dict = as_admin):
    if len(tickets) > 500:
        raise HTTPException(413, "max 500 tickets per upload")
    ids = [create_ticket(t, by=user["name"])["id"] for t in tickets]
    return {"created": len(ids), "ids": ids}


_FIRST_NAMES = ["Priya", "Tom", "Aisha", "Lukas", "Mei", "Carlos", "Fatima", "Jonas", "Sara", "David", "Ana",
                "Ravi", "Emma", "Omar", "Nina", "Kenji", "Laura", "Samuel", "Chloe", "Arjun", "Elena", "Ben",
                "Zara", "Marco", "Hannah", "Yusuf"]
_DEPARTMENTS = ["Finance", "Sales", "HR", "Marketing", "Operations", "Engineering", "Legal", "Customer Success",
                "Procurement", "Facilities"]


def _split_sample(text: str) -> tuple[str | None, str]:
    """Samples are stored as 'subject . body'."""
    subject, sep, body = text.partition(" . ")
    if sep and 3 <= len(subject) <= 200 and len(body) >= 5:
        return subject.strip(), body.strip()
    return None, text.strip()


_pools: tuple[list, list] | None = None


def _demo_pools() -> tuple[list, list]:
    """Split the held-out samples into ones the cheap steps route and ones that need review."""
    global _pools
    if _pools is None:
        decisions = route_batch(MODEL, KB, [ticket_text(*_split_sample(s["t"])) for s in SAMPLES],
                                history_matrix=INDEX.matrix)
        easy = [s for s, d in zip(SAMPLES, decisions, strict=False) if d["source"] != "escalate"]
        unsure = [s for s, d in zip(SAMPLES, decisions, strict=False) if d["source"] == "escalate"] + list(HARD)
        _pools = (easy, unsure)
    return _pools


@app.post("/api/tickets/demo", status_code=201)
def demo_tickets(n: int = 25, user: dict = as_admin):
    """Seed the inbox with held-out tickets (never seen in training): easy ones and hard ones."""
    rng = random.Random()
    n = max(1, min(n, len(SAMPLES) + len(HARD)))
    easy, unsure = _demo_pools()
    n_easy = min(len(easy), round(n * 0.6))  # roughly 60% sorted automatically, 40% for review
    picks = rng.sample(easy, n_easy) + rng.sample(unsure, min(len(unsure), n - n_easy))
    rng.shuffle(picks)
    names = rng.sample(_FIRST_NAMES, len(_FIRST_NAMES))
    now = datetime.now(UTC)
    # Spread over the last few hours, oldest first, so ids and times run in the same order.
    offsets = sorted((rng.uniform(2, 6 * 60) for _ in picks), reverse=True)
    ids = []
    for i, (sample, minutes) in enumerate(zip(picks, offsets, strict=False)):
        subject, body = _split_sample(sample["t"])
        requester = f"{names[i % len(names)]} ({rng.choice(_DEPARTMENTS)})"
        at = (now - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
        ids.append(create_ticket(NewTicket(subject=subject, body=body[:6000], requester=requester), at, user["name"])["id"])
    return {"created": len(ids), "ids": ids}


@app.get("/api/tickets/{ticket_id}", dependencies=[signed_in])
def get_ticket(ticket_id: int):
    return _get_or_404(ticket_id)


@app.patch("/api/tickets/{ticket_id}")
def patch_ticket(ticket_id: int, patch: TicketPatch, user: dict = as_agent):
    t = _get_or_404(ticket_id)
    by = user["name"]
    if patch.team is not None and patch.team not in QUEUES:
        raise HTTPException(422, f"team must be one of: {', '.join(sorted(QUEUES))}")
    changes: dict[str, Any] = {}
    events = []
    if patch.team is not None and patch.team != t["team"]:
        changes.update(team=patch.team, team_source="human")
        events.append(_event("team_changed", f"Team changed from {t['team']} to {patch.team}", by=by))
    if patch.priority is not None and patch.priority != t["priority"]:
        changes["priority"] = patch.priority
        events.append(_event("priority_changed", f"Priority changed from {t['priority']} to {patch.priority}", by=by))
    if patch.type is not None and patch.type != t["type"]:
        changes["type"] = patch.type
        events.append(_event("type_changed", f"Type changed from {t['type']} to {patch.type}", by=by))
    if patch.reply is not None and patch.reply != t["reply"]:
        changes["reply"] = patch.reply
        events.append(_event("reply_edited", "Reply edited", by=by))
    if patch.status is not None and patch.status != t["status"]:
        changes["status"] = patch.status
        if patch.status == "routed":
            action, detail = ("reopened", f"Reopened, assigned to {changes.get('team', t['team'])}") \
                if t["status"] == "resolved" else ("accepted", f"Accepted: assigned to {changes.get('team', t['team'])}")
        elif patch.status == "resolved":
            action, detail = "resolved", "Resolved"
        else:
            action, detail = "sent_for_review", "Sent back for review"
        events.append(_event(action, detail, by=by))
    if not events:
        return t
    changes["history"] = t["history"] + events
    changes["updated_at"] = events[-1]["at"]
    return store.update(ticket_id, changes)


def apply_ai_result(ticket_id: int, out: dict, user: dict | None = None) -> dict:
    """Save an agent result on the ticket: team, priority, draft reply and a history entry.
    Shared by the plain and the streaming endpoint so both change the ticket identically."""
    t = _get_or_404(ticket_id)
    out["draft_reply"] = clean_reply(out.get("draft_reply"))
    changes: dict[str, Any] = {"team": out["queue"], "team_source": "ai", "ai": out}
    if out.get("priority") in PRIORITIES:
        changes["priority"] = out["priority"]
    if out["draft_reply"]:
        changes["reply"] = out["draft_reply"]
    if t["status"] != "resolved":
        changes["status"] = "needs_review"  # a person still has to accept the AI's suggestion
    reason = str(out.get("reason") or "").strip()
    detail = f"AI suggested {out['queue']}" + (f": {reason}" if reason else "")
    ev = _event("ai_suggested", detail, by=user["name"] if user else None)
    changes["history"] = t["history"] + [ev]
    changes["updated_at"] = ev["at"]
    return cast(dict, store.update(ticket_id, changes))


@app.post("/api/tickets/{ticket_id}/ai")
def ticket_ai(ticket_id: int, request: Request, user: dict = as_agent):
    t = _get_or_404(ticket_id)
    fields = (t.get("triage") or {}).get("fields") or analyse(t["masked_text"])
    out = ask_agent(t["masked_text"], fields, request, user)  # 503 / 429 / 502 leave the ticket untouched
    return apply_ai_result(ticket_id, out, user)


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.post("/api/tickets/{ticket_id}/ai/stream")
def ticket_ai_stream(ticket_id: int, request: Request, user: dict = as_agent):
    """Same as /ai, but streams the agents' work as server-sent events: thinking | step | tool | ticket | error."""
    t = _get_or_404(ticket_id)
    fields = (t.get("triage") or {}).get("fields") or analyse(t["masked_text"])
    check_agent_allowed(request, user)  # 503 / 429 come back as normal JSON, before the stream starts

    def events():
        start = time.perf_counter()
        try:
            for ev in agent.run_agent_stream(t["masked_text"], agent_candidates(fields), QUEUES, INDEX.search):
                if ev.get("type") != "result":
                    yield _sse(ev.get("type", "step"), ev)
                    continue
                out = ev["result"]
                out["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
                _log_agent(out)
                yield _sse("ticket", apply_ai_result(ticket_id, out, user))
                return
            raise RuntimeError("The agent finished without a result")
        except Exception as exc:  # the ticket stays as it was
            log.warning("llm_agent_failed %s", exc)
            detail = exc.detail if isinstance(exc, HTTPException) else f"Agent failed: {exc}"
            yield _sse("error", {"detail": detail})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.delete("/api/tickets/{ticket_id}", dependencies=[as_admin])
def delete_ticket(ticket_id: int):
    if not store.delete(ticket_id):
        raise HTTPException(404, f"Ticket {ticket_id} not found")
    return {"deleted": ticket_id}


# --- Stats --------------------------------------------------------------------
def _avg(xs: list[float], digits: int = 1) -> float | None:
    return round(sum(xs) / len(xs), digits) if xs else None


def _share(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 3) if flags else None


@app.get("/api/stats", dependencies=[signed_in])
def stats():
    """Inbox numbers and how the AI team has performed, aggregated from stored tickets."""
    rows = store.stats_rows()
    counts = {s: sum(1 for st, _ in rows if st == s) for s in store.STATUSES}
    total = len(rows)
    runs = [ai for _, ai in rows if isinstance(ai, dict)]
    lat = [float(a["latency_ms"]) for a in runs if a.get("latency_ms") is not None]
    calls = [a["llm_calls"] for a in runs if a.get("llm_calls") is not None]
    tokens = [a["usage"]["total_tokens"] for a in runs
              if isinstance(a.get("usage"), dict) and a["usage"].get("total_tokens") is not None]
    reviews = [bool(a["review"].get("approved")) for a in runs if isinstance(a.get("review"), dict)]
    revised = [(a.get("revisions") or 0) > 0 for a in runs if "revisions" in a]
    return {
        "tickets": {"all": total, **counts},
        # share of tickets that did not need a person to decide the team
        "auto_routed_share": round(1 - counts["needs_review"] / total, 3) if total else None,
        "ai": {"runs": len(runs), "avg_latency_ms": _avg(lat),
               "p50_latency_ms": round(float(np.percentile(lat, 50)), 1) if lat else None,
               "p95_latency_ms": round(float(np.percentile(lat, 95)), 1) if lat else None,
               "avg_llm_calls": _avg(calls), "avg_tokens": round(sum(tokens) / len(tokens)) if tokens else None,
               "approval_rate": _share(reviews), "revision_rate": _share(revised),
               "total_tokens": sum(tokens) if tokens else None},
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Browsers ask for this regardless of the page's inline icon; answer quietly instead of 404."""
    return Response(status_code=204)


# The website. Mounted last so /api/* routes win.
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
