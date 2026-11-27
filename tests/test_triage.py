import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from triage.clean import clean_export, mask_pii, near_duplicate_groups


# --- cleaning ---------------------------------------------------------------
@pytest.mark.parametrize("raw, token", [
    ("mail me at priya.shah@corp.example.com", "<email>"),
    ("call +91 99680 33700 now", "<tel_num>"),
    ("server 10.0.12.7 is down", "<ip>"),
    ("card 4111 1111 1111 1111 was charged", "<card_num>"),
    ("see https://intranet.example.com/x", "<url>"),
])
def test_mask_pii(raw, token):
    out = mask_pii(raw)
    assert token in out


def test_mask_pii_leaves_normal_text():
    assert mask_pii("Outlook crashes on Windows 11") == "Outlook crashes on Windows 11"


def test_clean_export_drops_duplicates_and_short():
    df = pd.DataFrame({
        "subject": ["VPN down", "VPN down", None],
        "body": ["VPN drops every 10 minutes", "VPN drops every 10 minutes", "hi"],
        "answer": ["a", "b", "c"], "type": ["Incident"] * 3, "queue": ["IT Support"] * 3,
        "priority": ["high"] * 3, "language": ["en"] * 3,
    })
    clean, report = clean_export(df)
    assert len(clean) == 1 and report["duplicates_dropped"] == 1 and report["too_short_dropped"] == 1


def test_near_duplicates_grouped():
    texts = ["the vpn keeps disconnecting every ten minutes on my laptop",
             "my laptop vpn keeps disconnecting every ten minutes",
             "please send me last month's invoice for the enterprise plan"] * 1
    g = near_duplicate_groups(texts + ["unrelated printer toner request", "invoice copy needed for plan"], threshold=0.5)
    assert g[0] == g[1] and g[0] != g[2]


# --- API ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    """Signed in as an agent (every /api call except health, metrics, teams and samples needs a login)."""
    from api import auth
    from api.main import app
    c = TestClient(app)
    auth.create_user("triage-tests@example.com", "Test Agent", "test-password-1", "agent")
    r = c.post("/api/auth/login", json={"email": "triage-tests@example.com", "password": "test-password-1"})
    assert r.status_code == 200, r.text
    return c


def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["queues"] == 10
    assert isinstance(r["llm_enabled"], bool) and isinstance(r["llm_model"], str) and r["llm_model"]


def test_llm_config_from_env(monkeypatch):
    from api import agent
    for var in ("GROQ_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    assert not agent.enabled() and agent.model_name() == "openai/gpt-oss-120b"
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    assert agent.enabled()
    monkeypatch.delenv("GROQ_API_KEY")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")  # Ollama: no key needed
    monkeypatch.setenv("LLM_MODEL", "llama3.1")
    assert agent.enabled() and agent.model_name() == "llama3.1"


def test_website_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<!doctype html" in r.text.lower() and "app.js" in r.text
    assert client.get("/app.js").status_code == 200


def test_triage_shape_and_masking(client):
    r = client.post("/api/triage", json={"subject": "Invoice charged twice",
                                         "body": "I was billed twice for my subscription, contact me at a.b@x.com"}).json()
    assert "<email>" in r["masked_text"]
    assert r["decision"]["source"] in {"history_match", "classifier", "escalate"}
    assert set(r["fields"]) == {"queue", "type", "priority"}
    assert len(r["fields"]["queue"]["ranked"]) == 10 and len(r["similar"]) == 3


def test_billing_ticket_routes_to_billing(client):
    r = client.post("/api/triage", json={"subject": "Refund for double charge on invoice",
                                         "body": "My credit card was charged twice for the monthly subscription invoice. Please refund the duplicate payment."}).json()
    assert r["fields"]["queue"]["label"] == "Billing and Payments"


def test_validation(client):
    assert client.post("/api/triage", json={"body": "hi"}).status_code == 422
    assert client.post("/api/triage/batch", json=[{"body": "hello world"}] * 501).status_code == 413


def test_agent_off_without_key(client, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    assert client.post("/api/agent", json={"text": "VPN drops every ten minutes"}).status_code == 503


def test_agent_endpoint_and_rate_limit(client, monkeypatch):
    import api.main as m
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(m, "AGENT_LIMIT_PER_HOUR", 2)
    m._calls.clear()
    def fake(text, cands, queues, search):
        return {"queue": "IT Support", "priority": "high", "reason": "r",
                "draft_reply": "d", "trace": [], "tool_calls": 1}

    monkeypatch.setattr(m.agent, "run_agent", fake)
    for _ in range(2):
        r = client.post("/api/agent", json={"text": "VPN drops every ten minutes"})
        assert r.status_code == 200 and r.json()["queue"] == "IT Support"
    assert client.post("/api/agent", json={"text": "VPN drops every ten minutes"}).status_code == 429


# --- LLM agent team (mocked: no API key needed) ------------------------------
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402


def _call(name, args, id="s1"):
    return {"name": name, "args": args, "id": id, "type": "tool_call"}


def _reply(content=None, tool_calls=None):
    return AIMessage(content=content or "", tool_calls=tool_calls or [])


REPLY_TEXT = "Thanks for reaching out. Our team is looking into your VPN issue and will update you shortly."


class FakeClient:
    """Stands in for a LangChain chat model shared by the three agents.

    It tells the agents apart by the tools they are offered and counts calls per agent.
    Defaults: the dispatcher searches once, then answers with `final` as plain text (the JSON
    fallback path); the writer looks up past replies once, then submits; the reviewer approves.
    Subclasses override dispatcher(req, n) / writer(req, n) / reviewer(req, n).
    """
    ROLES = {"submit_decision": "dispatcher", "submit_reply": "writer", "submit_review": "reviewer"}

    def __init__(self, final):
        self.final, self.calls, self.requests = final, 0, []
        self.by_role = {"dispatcher": [], "writer": [], "reviewer": []}

    def bind_tools(self, tools, tool_choice=None, **kw):
        parent = self
        names = {t["function"]["name"] for t in tools}
        role = next(r for n, r in self.ROLES.items() if n in names)

        class Bound:
            def invoke(self, messages, *a, **k):
                parent.calls += 1
                req = {"role": role, "tools": tools, "tool_choice": tool_choice, "messages": list(messages)}
                parent.requests.append(req)
                parent.by_role[role].append(req)
                return getattr(parent, role)(req, len(parent.by_role[role]))
        return Bound()

    def dispatcher(self, req, n):
        if n == 1:
            return _reply(tool_calls=[_call("search_similar_tickets", {"query": "vpn"}, "t1")])
        return _reply(content=self.final if isinstance(self.final, str) else json.dumps(self.final))

    def writer(self, req, n):
        if n == 1:
            return _reply(tool_calls=[_call("find_past_replies", {"query": "vpn"}, "w1")])
        text = self.final.get("draft_reply") if isinstance(self.final, dict) else None
        return _reply(tool_calls=[_call("submit_reply", {"draft_reply": text or REPLY_TEXT}, f"w{n}")])

    def reviewer(self, req, n):
        return _reply(tool_calls=[_call("submit_review", {"approved": True, "issue": "none", "feedback": "Looks right."}, f"r{n}")])


GOOD = {"queue": "IT Support", "priority": "high", "reason": "r", "draft_reply": REPLY_TEXT}
QUEUES = ["IT Support", "Billing and Payments"]


def SEARCH(q, k):
    return [{"queue": "Billing and Payments", "similarity": 0.9, "text": "invoice", "answer": "Billing answer about invoices."},
            {"queue": "IT Support", "similarity": 0.8, "text": "vpn issue", "answer": "Dear <name>, please reinstall the VPN client."}][:k]


def test_team_graph_structure():
    from api.agent import build_team_graph
    g = build_team_graph(FakeClient(GOOD), "vpn", [], QUEUES, SEARCH).get_graph()
    assert {"supervisor", "dispatcher", "writer", "reviewer"} <= set(g.nodes)


def test_team_happy_path():
    from api.agent import run_agent
    fake = FakeClient(GOOD)
    out = run_agent("VPN drops", [], QUEUES, SEARCH, client=fake)
    assert out["queue"] == "IT Support" and out["priority"] == "high" and out["draft_reply"] == REPLY_TEXT
    assert out["review"] == {"approved": True, "issue": "none", "feedback": "Looks right."} and out["revisions"] == 0
    assert out["llm_calls"] == 5 and out["tool_calls"] == 2  # dispatcher 2 + writer 2 + reviewer 1
    assert [e["agent"] for e in out["trace"]] == ["dispatcher", "writer"]
    assert [e["agent"] for e in out["agents"]] == ["supervisor", "dispatcher", "supervisor", "writer", "supervisor", "reviewer"]
    assert {t["function"]["name"] for t in fake.by_role["dispatcher"][0]["tools"]} == {"search_similar_tickets", "submit_decision"}
    # the dispatcher's search result went back to it, tied to the right call id
    tool_msg = fake.by_role["dispatcher"][1]["messages"][-1]
    assert isinstance(tool_msg, ToolMessage) and tool_msg.tool_call_id == "t1" and "IT Support" in tool_msg.content


def test_writer_sees_only_the_teams_past_replies():
    from api.agent import run_agent
    fake = FakeClient(GOOD)
    out = run_agent("VPN drops", [], QUEUES, SEARCH, client=fake)
    lookup = fake.by_role["writer"][1]["messages"][-1]
    assert isinstance(lookup, ToolMessage) and "reinstall the VPN client" in lookup.content
    assert "invoices" not in lookup.content and "<name>" not in lookup.content  # other team filtered, placeholders cleaned
    assert out["trace"][1] == {"agent": "writer", "tool": "find_past_replies", "query": "vpn", "team": "IT Support", "found": 1}
    # the reviewer was shown the decision and the reply
    review_prompt = fake.by_role["reviewer"][0]["messages"][-1].content
    assert "IT Support" in review_prompt and REPLY_TEXT in review_prompt


@pytest.mark.parametrize("final", [
    "```json\n" + json.dumps(GOOD) + "\n```",
    "Sure! Here is my decision:\n" + json.dumps(GOOD) + "\nLet me know if you need more.",
    json.dumps({**GOOD, "queue": "it support", "priority": "High"}),
])
def test_dispatcher_parses_messy_json(final):
    from api.agent import run_agent
    out = run_agent("VPN drops", [], QUEUES, SEARCH, client=FakeClient(final))
    assert out["queue"] == "IT Support" and out["priority"] == "high"


def test_dispatcher_self_corrects_invalid_queue():
    from api.agent import run_agent

    class Corrector(FakeClient):
        def dispatcher(self, req, n):
            queue = "Network Team" if n == 1 else "IT Support"
            return _reply(tool_calls=[_call("submit_decision", {**GOOD, "queue": queue}, f"s{n}")])

    fake = Corrector(GOOD)
    out = run_agent("VPN drops", [], QUEUES, SEARCH, client=fake)
    assert out["queue"] == "IT Support" and len(fake.by_role["dispatcher"]) == 2
    feedback = fake.by_role["dispatcher"][1]["messages"][-1]
    assert isinstance(feedback, ToolMessage) and feedback.tool_call_id == "s1" and "Rejected" in feedback.content


def test_dispatcher_rejects_invented_queue_after_its_turns():
    from api.agent import run_agent
    fake = FakeClient({"queue": "Made Up Team", "priority": "low", "reason": "r"})
    with pytest.raises(ValueError):
        run_agent("x", [], QUEUES, SEARCH, client=fake)
    assert len(fake.by_role["dispatcher"]) == 4 and not fake.by_role["writer"]  # bounded, and nothing downstream ran


def test_dispatcher_rejects_reply_without_json():
    from api.agent import run_agent
    with pytest.raises(ValueError):
        run_agent("x", [], QUEUES, SEARCH, client=FakeClient("I think IT Support."))


def test_dispatcher_loop_is_bounded():
    from api.agent import run_agent

    class Looper(FakeClient):
        def dispatcher(self, req, n):  # keeps searching until it is forced to submit
            if req["tool_choice"] != "auto":
                return _reply(content=json.dumps(GOOD))
            return _reply(tool_calls=[_call("search_similar_tickets", {}, f"t{n}")])

    fake = Looper(GOOD)
    out = run_agent("vpn", [], QUEUES, SEARCH, client=fake, max_turns=3)
    assert len(fake.by_role["dispatcher"]) == 3 and out["queue"] == "IT Support"
    assert fake.by_role["dispatcher"][-1]["tool_choice"] == "submit_decision"


def test_dispatcher_recovers_from_invented_tool():
    from api.agent import run_agent

    class Inventor(FakeClient):
        def dispatcher(self, req, n):
            if n == 1:  # what Groq returns when gpt-oss calls a tool named "json"
                raise RuntimeError("Error code: 400 - Tool call validation failed: attempted to call tool 'json'")
            return _reply(tool_calls=[_call("submit_decision", GOOD)])

    fake = Inventor(GOOD)
    out = run_agent("VPN drops", [], QUEUES, SEARCH, client=fake)
    assert out["queue"] == "IT Support"
    nudge = fake.by_role["dispatcher"][1]["messages"][-1]
    assert isinstance(nudge, HumanMessage) and "submit_decision" in nudge.content


def test_reviewer_sends_routing_back_to_dispatcher():
    from api.agent import run_agent

    class Picky(FakeClient):
        def dispatcher(self, req, n):
            queue = "Billing and Payments" if n == 1 else "IT Support"
            return _reply(tool_calls=[_call("submit_decision", {**GOOD, "queue": queue}, f"s{n}")])

        def reviewer(self, req, n):
            if n == 1:
                return _reply(tool_calls=[_call("submit_review", {"approved": False, "issue": "routing",
                                                                   "feedback": "This is a VPN problem, not billing."}, "r1")])
            return super().reviewer(req, n)

    fake = Picky(GOOD)
    out = run_agent("VPN drops", [], QUEUES, SEARCH, client=fake)
    assert out["queue"] == "IT Support" and out["revisions"] == 1 and out["review"]["approved"]
    redo = fake.by_role["dispatcher"][1]["messages"][1].content
    assert "Billing and Payments" in redo and "not billing" in redo  # the dispatcher saw the feedback
    assert len(fake.by_role["writer"]) == 3  # the reply was rewritten for the new team
    assert "IT Support team" in fake.by_role["writer"][2]["messages"][0].content
    assert any(e["summary"].startswith("Revision 1: asked the dispatcher") for e in out["agents"])


def test_reviewer_sends_reply_back_to_writer():
    from api.agent import run_agent

    class Picky(FakeClient):
        def writer(self, req, n):
            if n in (1, 3):
                return _reply(tool_calls=[_call("find_past_replies", {"query": "vpn"}, f"w{n}")])
            text = "Please hold." * 3 if n == 2 else REPLY_TEXT
            return _reply(tool_calls=[_call("submit_reply", {"draft_reply": text}, f"w{n}")])

        def reviewer(self, req, n):
            if n == 1:
                return _reply(tool_calls=[_call("submit_review", {"approved": False, "issue": "reply",
                                                                   "feedback": "Address the VPN issue."}, "r1")])
            return super().reviewer(req, n)

    fake = Picky(GOOD)
    out = run_agent("VPN drops", [], QUEUES, SEARCH, client=fake)
    assert out["draft_reply"] == REPLY_TEXT and out["revisions"] == 1
    assert len(fake.by_role["dispatcher"]) == 2  # routing was not redone
    assert "Address the VPN issue." in fake.by_role["writer"][2]["messages"][1].content


def test_revision_limit_returns_flagged_result():
    from api.agent import MAX_REVISIONS, run_agent

    class Grumpy(FakeClient):
        def reviewer(self, req, n):
            return _reply(tool_calls=[_call("submit_review", {"approved": False, "issue": "reply",
                                                               "feedback": "Still not right."}, f"r{n}")])

    fake = Grumpy(GOOD)
    out = run_agent("VPN drops", [], QUEUES, SEARCH, client=fake)
    assert out["revisions"] == MAX_REVISIONS and out["review"]["approved"] is False
    assert len(fake.by_role["reviewer"]) == MAX_REVISIONS + 1
    assert out["agents"][-1]["summary"].startswith("Revision limit reached")
