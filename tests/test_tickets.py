"""Ticket inbox: storage, status rules, history, AI suggestion and reply clean-up."""
import json

import pytest

from api.replies import clean_reply

VPN = {"subject": "VPN keeps disconnecting",
       "body": "Since this morning the VPN drops every 10 minutes on my laptop. Mail me at a.b@x.com",
       "requester": "Priya (Finance)"}


@pytest.fixture
def client(make_client):
    """A signed-in admin on a fresh, empty database (see conftest.make_client)."""
    return make_client("admin")


def _create(client, **kw):
    r = client.post("/api/tickets", json={**VPN, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def test_create_fields_follow_status_rules(client):
    t = _create(client)
    assert isinstance(t["id"], int) and t["created_at"].endswith("Z") and t["updated_at"] == t["created_at"]
    assert t["subject"] == VPN["subject"] and t["body"] == VPN["body"] and t["requester"] == VPN["requester"]
    assert "<email>" in t["masked_text"]
    src = t["triage"]["decision"]["source"]
    expected = {"history_match": ("seen_before", "routed"), "classifier": ("model", "routed"),
                "escalate": ("unsure", "needs_review")}[src]
    assert (t["team_source"], t["status"]) == expected
    assert t["team"] == t["triage"]["decision"]["queue"]
    ranked = {r["label"]: r["confidence"] for r in t["triage"]["fields"]["queue"]["ranked"]}
    assert t["confidence"] == pytest.approx(ranked[t["team"]], abs=1e-3)
    assert t["similarity"] == pytest.approx(t["triage"]["similar"][0]["similarity"], abs=1e-3)
    assert t["type"] in {"Incident", "Request", "Problem", "Change"} and t["priority"] in {"low", "medium", "high"}
    assert t["reply"] and not any(c in t["reply"] for c in "<>[]{}")
    assert t["ai"] is None
    assert [h["action"] for h in t["history"]] == ["created", "triaged"]
    assert t["team"] in t["history"][1]["detail"] and "by" not in t["history"][1]  # the model decided, not a person


def test_status_mapping_for_each_source(client, monkeypatch):
    import api.main as m
    real = m.route_one
    for source, team_source, status, word in [("history_match", "seen_before", "routed", "seen before"),
                                              ("classifier", "model", "routed", "Auto-routed"),
                                              ("escalate", "unsure", "needs_review", "Needs review")]:
        monkeypatch.setattr(m, "route_one", lambda *a, _s=source, **k: {**real(*a, **k), "source": _s})
        t = _create(client)
        assert (t["team_source"], t["status"]) == (team_source, status)
        assert word in t["history"][1]["detail"]


def test_list_counts_filters_and_search(client):
    a = _create(client, subject="Printer jammed", body="The third floor printer is jammed again", requester="Tom (HR)")
    b = _create(client, subject="Invoice charged twice", body="I was billed twice for the subscription invoice",
                requester="Mei (Sales)")
    client.patch(f"/api/tickets/{b['id']}", json={"status": "resolved"})
    r = client.get("/api/tickets").json()
    assert [t["id"] for t in r["items"]] == [b["id"], a["id"]]  # newest first
    assert r["counts"]["all"] == 2 and r["counts"]["resolved"] == 1
    assert r["counts"]["needs_review"] + r["counts"]["routed"] == 1
    assert [t["id"] for t in client.get("/api/tickets?status=resolved").json()["items"]] == [b["id"]]
    assert len(client.get("/api/tickets?status=all").json()["items"]) == 2
    only = client.get("/api/tickets", params={"status": "resolved"}).json()
    assert only["counts"]["all"] == 2  # counts ignore filters
    assert [t["id"] for t in client.get("/api/tickets?q=PRINTER").json()["items"]] == [a["id"]]
    assert [t["id"] for t in client.get("/api/tickets?q=mei").json()["items"]] == [b["id"]]  # requester
    team = a["team"]
    assert all(t["team"] == team for t in client.get("/api/tickets", params={"team": team}).json()["items"])
    assert len(client.get("/api/tickets?limit=1").json()["items"]) == 1
    assert client.get("/api/tickets?status=bogus").status_code == 422


def test_patch_team_priority_reply_and_history(client):
    t = _create(client)
    new_team = next(q for q in client.get("/api/teams").json() if q != t["team"])
    new_prio = "high" if t["priority"] != "high" else "low"
    r = client.patch(f"/api/tickets/{t['id']}", json={"team": new_team, "priority": new_prio, "reply": "Hi, on it."})
    assert r.status_code == 200
    u = r.json()
    assert u["team"] == new_team and u["team_source"] == "human" and u["priority"] == new_prio
    assert u["reply"] == "Hi, on it."
    details = [h["detail"] for h in u["history"]]
    assert f"Team changed from {t['team']} to {new_team}" in details
    assert f"Priority changed from {t['priority']} to {new_prio}" in details
    assert "Reply edited" in details
    # same values again: nothing new in the history
    again = client.patch(f"/api/tickets/{t['id']}", json={"team": new_team}).json()
    assert len(again["history"]) == len(u["history"])


def test_patch_validation(client):
    t = _create(client)
    assert client.patch(f"/api/tickets/{t['id']}", json={"team": "Made Up Team"}).status_code == 422
    assert client.patch(f"/api/tickets/{t['id']}", json={"priority": "urgent"}).status_code == 422
    assert client.patch(f"/api/tickets/{t['id']}", json={"type": "Question"}).status_code == 422
    assert client.patch(f"/api/tickets/{t['id']}", json={"status": "closed"}).status_code == 422
    assert client.get(f"/api/tickets/{t['id']}").json()["history"] == t["history"]


def test_accept_and_resolve(client):
    t = _create(client)
    client.patch(f"/api/tickets/{t['id']}", json={"status": "needs_review"})
    a = client.patch(f"/api/tickets/{t['id']}", json={"status": "routed"}).json()
    assert a["status"] == "routed" and a["history"][-1]["action"] == "accepted"
    assert a["history"][-1]["detail"].startswith("Accepted")
    d = client.patch(f"/api/tickets/{t['id']}", json={"status": "resolved"}).json()
    assert d["status"] == "resolved" and d["history"][-1]["detail"] == "Resolved"


def test_create_validation(client):
    assert client.post("/api/tickets", json={"body": "hi"}).status_code == 422
    assert client.post("/api/tickets", json={"body": "x" * 6001}).status_code == 422
    t = client.post("/api/tickets", json={"body": "Outlook crashes when I open the calendar"}).json()
    assert t["subject"] is None and t["requester"] is None


def test_bulk(client):
    rows = [{"body": "VPN drops every ten minutes on my laptop"},
            {"subject": "Refund", "body": "Please refund the duplicate charge on my invoice", "requester": "Ana"}]
    r = client.post("/api/tickets/bulk", json=rows)
    assert r.status_code == 201 and r.json()["created"] == 2 and len(r.json()["ids"]) == 2
    assert client.get("/api/tickets").json()["counts"]["all"] == 2
    assert client.post("/api/tickets/bulk", json=[{"body": "hello world"}] * 501).status_code == 413
    assert client.get("/api/tickets").json()["counts"]["all"] == 2


def test_demo_seeding(client):
    r = client.post("/api/tickets/demo")
    assert r.status_code == 201
    body = r.json()
    assert 20 <= body["created"] <= 30 and len(body["ids"]) == body["created"]
    items = client.get("/api/tickets").json()["items"]
    assert len(items) == body["created"]
    statuses = {t["status"] for t in items}
    assert statuses == {"routed", "needs_review"}  # a mix
    assert all(t["requester"] and "(" in t["requester"] for t in items)
    assert len({t["created_at"] for t in items}) > 10  # spread out in time
    assert sum(1 for t in items if t["subject"]) > len(items) // 2


def test_get_delete_404(client):
    t = _create(client)
    assert client.get(f"/api/tickets/{t['id']}").json()["id"] == t["id"]
    assert client.delete(f"/api/tickets/{t['id']}").json() == {"deleted": t["id"]}
    assert client.get(f"/api/tickets/{t['id']}").status_code == 404
    assert client.delete(f"/api/tickets/{t['id']}").status_code == 404
    assert client.patch("/api/tickets/9999", json={"status": "resolved"}).status_code == 404
    assert client.post("/api/tickets/9999/ai").status_code == 404


def test_teams(client):
    teams = client.get("/api/teams").json()
    assert len(teams) == 10 and teams == sorted(teams) and "IT Support" in teams


# --- AI suggestion ------------------------------------------------------------
def test_ai_off_returns_503(client, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    t = _create(client)
    assert client.post(f"/api/tickets/{t['id']}/ai").status_code == 503
    assert client.get(f"/api/tickets/{t['id']}").json() == t


def test_ai_success_with_fake_client(client, monkeypatch):
    """Runs the real agent team and guardrails with a fake chat model."""
    from test_triage import FakeClient

    import api.main as m
    from api import agent
    monkeypatch.setenv("GROQ_API_KEY", "test")
    m._calls.clear()
    t = _create(client)
    target = next(q for q in m.QUEUES if q != t["team"])
    final = {"queue": target.lower(), "priority": "high", "reason": "Laptop VPN client issue.",
             "draft_reply": "Dear <name>, we will call you at <tel_num> shortly. Best regards, [Your Name]"}
    real = agent.run_agent
    monkeypatch.setattr(m.agent, "run_agent", lambda *a, **k: real(*a, client=FakeClient(final), **k))
    r = client.post(f"/api/tickets/{t['id']}/ai")
    assert r.status_code == 200, r.text
    u = r.json()
    assert u["team"] == target and u["team_source"] == "ai" and u["priority"] == "high"
    assert u["status"] == "needs_review"  # a person still has to accept
    assert u["ai"]["queue"] == target and u["ai"]["tool_calls"] == 2 and u["ai"]["review"]["approved"] and "latency_ms" in u["ai"]
    assert "<" not in u["reply"] and "[" not in u["reply"] and u["reply"] == u["ai"]["draft_reply"]
    assert u["history"][-1]["detail"] == f"AI suggested {target}: Laptop VPN client issue."
    accepted = client.patch(f"/api/tickets/{t['id']}", json={"status": "routed"}).json()
    assert accepted["status"] == "routed" and accepted["team"] == target


def test_ai_failure_returns_502_and_keeps_ticket(client, monkeypatch):
    from test_triage import FakeClient

    import api.main as m
    from api import agent
    monkeypatch.setenv("GROQ_API_KEY", "test")
    m._calls.clear()
    t = _create(client)
    bad = {"queue": "Made Up Team", "priority": "low", "reason": "r", "draft_reply": "d"}
    real = agent.run_agent
    monkeypatch.setattr(m.agent, "run_agent", lambda *a, **k: real(*a, client=FakeClient(bad), **k))
    assert client.post(f"/api/tickets/{t['id']}/ai").status_code == 502
    assert client.get(f"/api/tickets/{t['id']}").json() == t


def test_ai_rate_limit(client, monkeypatch):
    import api.main as m
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(m, "AGENT_LIMIT_PER_HOUR", 1)
    m._calls.clear()
    monkeypatch.setattr(m.agent, "run_agent", lambda *a, **k: {
        "queue": "IT Support", "priority": "low", "reason": "r", "draft_reply": "d", "trace": [], "tool_calls": 0})
    t = _create(client)
    assert client.post(f"/api/tickets/{t['id']}/ai").status_code == 200
    assert client.post(f"/api/tickets/{t['id']}/ai").status_code == 429


# --- history "by" ----------------------------------------------------------------
def test_history_records_who_did_it(make_client):
    agent_c = make_client("agent", name="Asha")
    t = _create(agent_c)
    assert t["history"][0]["by"] == "Asha"
    u = agent_c.patch(f"/api/tickets/{t['id']}", json={"priority": "high" if t["priority"] != "high" else "low",
                                                      "status": "resolved", "reply": "Done."}).json()
    assert len(u["history"]) == 5 and "by" not in u["history"][1]
    assert all(h["by"] == "Asha" for h in u["history"][2:])
    admin = make_client("admin", name="Boss")
    assert admin.patch(f"/api/tickets/{t['id']}", json={"status": "routed"}).json()["history"][-1]["by"] == "Boss"


def test_demo_and_bulk_creations_are_attributed(client):
    ids = client.post("/api/tickets/bulk", json=[{"body": "VPN drops every ten minutes"}]).json()["ids"]
    assert client.get(f"/api/tickets/{ids[0]}").json()["history"][0]["by"] == client.user["name"]
    client.post("/api/tickets/demo")
    assert all(t["history"][0].get("by") == client.user["name"] for t in client.get("/api/tickets").json()["items"])


def test_system_entries_have_no_by(client):
    from api import main as m
    from api import store
    t = m.create_ticket(m.NewTicket(body="Printer is jammed again on floor three"))  # no person involved
    assert all("by" not in h for h in store.get(t["id"])["history"])


# --- storage: URLs -----------------------------------------------------------------
@pytest.mark.parametrize("raw, expected", [
    ("postgres://u:p@host:5432/db", "postgresql+psycopg://u:p@host:5432/db"),
    ("postgresql://u:p@host/db?sslmode=require", "postgresql+psycopg://u:p@host/db?sslmode=require"),
    ("postgresql+psycopg://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
    ("sqlite:///x.db", "sqlite:///x.db"),
])
def test_normalize_url(raw, expected):
    from api import store
    assert store.normalize_url(raw) == expected


def test_database_url_precedence(monkeypatch, fresh_db):
    from api import store
    assert store.database_url().startswith("sqlite:///") and store.database_url().endswith("tickets.db")
    assert store.db_path() == fresh_db
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@host/db")
    assert store.database_url() == "postgresql+psycopg://u:p@host/db"


def test_databases_are_isolated_per_db_path(client, monkeypatch, fresh_db):
    from api import store
    _create(client)
    assert store.list_tickets()[1]["all"] == 1
    monkeypatch.setenv("DB_PATH", str(fresh_db.parent / "other.db"))
    assert store.list_tickets()[1]["all"] == 0


# --- stats ------------------------------------------------------------------------
def test_stats_empty(client):
    s = client.get("/api/stats").json()
    assert s["tickets"] == {"all": 0, "needs_review": 0, "routed": 0, "resolved": 0}
    assert s["auto_routed_share"] is None
    assert s["ai"]["runs"] == 0 and s["ai"]["p50_latency_ms"] is None and s["ai"]["approval_rate"] is None


def test_stats_numbers(client):
    from api import store
    for i in range(4):
        _create(client, body=f"Printer number {i} is jammed again")
    ids = [t["id"] for t in client.get("/api/tickets").json()["items"]]
    runs = [
        {"latency_ms": 1000.0, "llm_calls": 4, "usage": {"total_tokens": 1000}, "review": {"approved": True}, "revisions": 0},
        {"latency_ms": 2000.0, "llm_calls": 6, "usage": {"total_tokens": 3000}, "review": {"approved": True}, "revisions": 0},
        {"latency_ms": 3000.0, "llm_calls": 8, "usage": {"total_tokens": 5000}, "review": {"approved": False}, "revisions": 1},
    ]
    for tid, ai in zip(ids, runs, strict=False):
        store.update(tid, {"ai": ai, "status": "needs_review"})
    store.update(ids[3], {"status": "routed"})
    s = client.get("/api/stats").json()
    assert s["tickets"] == {"all": 4, "needs_review": 3, "routed": 1, "resolved": 0}
    assert s["auto_routed_share"] == 0.25
    ai = s["ai"]
    assert ai["runs"] == 3 and ai["avg_latency_ms"] == 2000.0 and ai["p50_latency_ms"] == 2000.0
    assert ai["p95_latency_ms"] == 2900.0 and ai["avg_llm_calls"] == 6.0
    assert ai["avg_tokens"] == 3000 and ai["total_tokens"] == 9000
    assert ai["approval_rate"] == pytest.approx(0.667, abs=1e-3) and ai["revision_rate"] == pytest.approx(0.333, abs=1e-3)


def test_stats_tolerates_runs_without_usage(client):
    from api import store
    t = _create(client)
    store.update(t["id"], {"ai": {"queue": "IT Support"}})
    ai = client.get("/api/stats").json()["ai"]
    assert ai["runs"] == 1 and ai["avg_tokens"] is None and ai["avg_latency_ms"] is None


# --- streaming AI suggestion ----------------------------------------------------------
RESULT = {"queue": "IT Support", "priority": "high", "reason": "Laptop VPN client issue.",
          "draft_reply": "Dear <name>, we will call you at <tel_num> shortly.", "trace": [], "tool_calls": 1,
          "llm_calls": 4, "revisions": 0, "review": {"approved": True}, "usage": {"total_tokens": 900}}


def _events(response):
    """Parse an SSE body into [(event, data)]."""
    out = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def _fake_stream(monkeypatch, events, fail=None):
    import api.main as m

    def gen(*a, **k):
        yield from events
        if fail:
            raise fail

    monkeypatch.setenv("GROQ_API_KEY", "test")
    m._calls.clear()
    monkeypatch.setattr(m.agent, "run_agent_stream", gen, raising=False)


def test_ai_stream_updates_ticket_and_sends_events(client, monkeypatch):
    t = _create(client)
    steps = [{"type": "thinking", "agent": "dispatcher"},
             {"type": "tool", "agent": "dispatcher", "tool": "search_similar_tickets", "summary": "Looked up 3"},
             {"type": "step", "agent": "dispatcher", "summary": "Chose IT Support", "llm_calls": 2},
             {"type": "result", "result": dict(RESULT)}]
    _fake_stream(monkeypatch, steps)
    r = client.post(f"/api/tickets/{t['id']}/ai/stream")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache" and r.headers["x-accel-buffering"] == "no"
    ev = _events(r)
    assert [e for e, _ in ev] == ["thinking", "tool", "step", "ticket"]
    assert ev[2][1]["summary"] == "Chose IT Support"
    u = ev[-1][1]
    assert u["id"] == t["id"] and u["team"] == "IT Support" and u["team_source"] == "ai" and u["priority"] == "high"
    assert u["status"] == "needs_review" and u["ai"]["queue"] == "IT Support" and "latency_ms" in u["ai"]
    assert "<" not in u["reply"]
    assert u["history"][-1]["detail"] == "AI suggested IT Support: Laptop VPN client issue."
    assert u["history"][-1]["by"] == client.user["name"]
    assert client.get(f"/api/tickets/{t['id']}").json() == u


def test_ai_stream_matches_plain_endpoint(client, monkeypatch):
    import api.main as m
    a, b = _create(client), _create(client)
    _fake_stream(monkeypatch, [{"type": "result", "result": dict(RESULT)}])
    streamed = _events(client.post(f"/api/tickets/{a['id']}/ai/stream"))[-1][1]
    monkeypatch.setattr(m.agent, "run_agent", lambda *a, **k: dict(RESULT))
    plain = client.post(f"/api/tickets/{b['id']}/ai").json()
    drop = {"id", "created_at", "updated_at", "history", "ai", "triage", "masked_text"}
    assert {k: v for k, v in streamed.items() if k not in drop} == {k: v for k, v in plain.items() if k not in drop}


def test_ai_stream_error_event_leaves_ticket_unchanged(client, monkeypatch):
    t = _create(client)
    _fake_stream(monkeypatch, [{"type": "thinking", "agent": "dispatcher"}], fail=RuntimeError("model fell over"))
    r = client.post(f"/api/tickets/{t['id']}/ai/stream")
    assert r.status_code == 200
    ev = _events(r)
    assert [e for e, _ in ev] == ["thinking", "error"] and "model fell over" in ev[-1][1]["detail"]
    assert client.get(f"/api/tickets/{t['id']}").json() == t


def test_ai_stream_without_result_is_an_error(client, monkeypatch):
    t = _create(client)
    _fake_stream(monkeypatch, [{"type": "step", "agent": "supervisor", "summary": "hi"}])
    assert _events(client.post(f"/api/tickets/{t['id']}/ai/stream"))[-1][0] == "error"
    assert client.get(f"/api/tickets/{t['id']}").json() == t


def test_ai_stream_off_returns_json_503_before_streaming(client, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    t = _create(client)
    r = client.post(f"/api/tickets/{t['id']}/ai/stream")
    assert r.status_code == 503 and r.headers["content-type"].startswith("application/json") and "detail" in r.json()


def test_ai_stream_rate_limit_and_404(client, monkeypatch):
    import api.main as m
    t = _create(client)
    _fake_stream(monkeypatch, [{"type": "result", "result": dict(RESULT)}])
    monkeypatch.setattr(m, "AGENT_LIMIT_PER_HOUR", 1)
    assert client.post(f"/api/tickets/{t['id']}/ai/stream").status_code == 200
    r = client.post(f"/api/tickets/{t['id']}/ai/stream")
    assert r.status_code == 429 and r.headers["content-type"].startswith("application/json")
    assert client.post("/api/tickets/9999/ai/stream").status_code == 404


# --- reply clean-up -------------------------------------------------------------
@pytest.mark.parametrize("raw, expected", [
    # real answers from the dataset
    ("Dear <name>, we have received your email regarding the system downtime. We will contact you at <tel_num> "
     "to discuss further.",
     "Hi,\n\nWe have received your email regarding the system downtime. We will contact you by phone to discuss "
     "further."),
    ("Dear [Name], Could you kindly provide me with your [account_number] and the precise steps you follow?",
     "Hi,\n\nCould you kindly provide me with your account number and the precise steps you follow?"),
    ("I look forward to speaking with you soon. Best regards, [Your Name]",
     "I look forward to speaking with you soon.\n\nBest regards,"),
    ("Dear [Your Name],\\n\\nThank you for reaching out. Please call us at <tel_num>.\\n\\nBest regards,\\n"
     "[Your Name]\\n[Support Team Name]",
     "Hi,\n\nThank you for reaching out. Please call our support line.\n\nBest regards,"),
    ("Let's schedule a call. My telephone number is <tel_num>. Please let me know a suitable time regarding <acc_num>.",
     "Let's schedule a call. You can reach us on our support line. Please let me know a suitable time regarding "
     "your account."),
    ('{\\"name\\": \\"\\", \\"message\\": \\"We take the incident very seriously.\\"}',
     "We take the incident very seriously."),
])
def test_clean_reply(raw, expected):
    assert clean_reply(raw) == expected


def test_clean_reply_handles_empty_and_plain_text():
    assert clean_reply(None) == "" and clean_reply("") == ""
    assert clean_reply("Thanks, we are looking into it.") == "Thanks, we are looking into it."


def test_search_treats_wildcards_literally(client):
    _create(client, body="Disk is 100% full on the build server")
    _create(client, body="Printer on floor three is jammed again")
    assert len(client.get("/api/tickets", params={"q": "%"}).json()["items"]) == 1
    assert len(client.get("/api/tickets", params={"q": "_"}).json()["items"]) == 0


def test_favicon_is_quiet(client):
    assert client.get("/favicon.ico").status_code == 204
