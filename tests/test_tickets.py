"""Ticket inbox: storage, status rules, history, AI suggestion and reply clean-up."""
import shutil
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.replies import clean_reply

VPN = {"subject": "VPN keeps disconnecting",
       "body": "Since this morning the VPN drops every 10 minutes on my laptop. Mail me at a.b@x.com",
       "requester": "Priya (Finance)"}


@pytest.fixture
def client(monkeypatch):
    """A fresh, empty database file per test (tempfile, not pytest's tmp_path, which can be locked down on Windows)."""
    folder = Path(tempfile.mkdtemp(prefix="triage-test-"))
    db = folder / "tickets.db"
    monkeypatch.setenv("DB_PATH", str(db))
    from api.main import app
    from api import store
    assert store.db_path() == db
    yield TestClient(app)
    shutil.rmtree(folder, ignore_errors=True)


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
    assert len(t["history"]) == 1 and t["history"][0]["action"] == "created"
    assert t["team"] in t["history"][0]["detail"]


def test_status_mapping_for_each_source(client, monkeypatch):
    import api.main as m
    real = m.route_one
    for source, team_source, status, word in [("history_match", "seen_before", "routed", "seen before"),
                                              ("classifier", "model", "routed", "Auto-routed"),
                                              ("escalate", "unsure", "needs_review", "Needs review")]:
        monkeypatch.setattr(m, "route_one", lambda *a, _s=source, **k: {**real(*a, **k), "source": _s})
        t = _create(client)
        assert (t["team_source"], t["status"]) == (team_source, status)
        assert word in t["history"][0]["detail"]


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
    import api.main as m
    from api import agent
    from test_triage import FakeClient
    monkeypatch.setenv("GROQ_API_KEY", "test")
    m._calls.clear()
    t = _create(client)
    target = next(q for q in m.QUEUES if q != t["team"])
    final = {"queue": target.lower(), "priority": "High", "reason": "Laptop VPN client issue.",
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
    import api.main as m
    from test_triage import FakeClient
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
