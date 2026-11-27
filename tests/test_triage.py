import json
from types import SimpleNamespace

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
    from api.main import app
    return TestClient(app)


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
    fake = lambda text, cands, queues, search: {"queue": "IT Support", "priority": "high", "reason": "r",
                                                "draft_reply": "d", "trace": [], "tool_calls": 1}
    monkeypatch.setattr(m.agent, "run_agent", fake)
    for _ in range(2):
        r = client.post("/api/agent", json={"text": "VPN drops every ten minutes"})
        assert r.status_code == 200 and r.json()["queue"] == "IT Support"
    assert client.post("/api/agent", json={"text": "VPN drops every ten minutes"}).status_code == 429


# --- LLM agent (mocked: no API key needed) -----------------------------------
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def _call(name, args, id="s1"):
    return {"name": name, "args": args, "id": id, "type": "tool_call"}


def _reply(content=None, tool_calls=None):
    return AIMessage(content=content or "", tool_calls=tool_calls or [])


class FakeClient:
    """Stands in for a LangChain chat model: plays one search call, then a final answer.

    `final` as a dict or string is sent back as plain message text (the JSON fallback path).
    Subclasses override _create(**request) to script other behaviour.
    """
    def __init__(self, final):
        self.calls, self.final, self.requests = 0, final, []

    def bind_tools(self, tools, tool_choice=None, **kw):
        parent = self

        class Bound:
            def invoke(self, messages, *a, **k):
                parent.calls += 1
                req = {"tools": tools, "tool_choice": tool_choice, "messages": list(messages)}
                parent.requests.append(req)
                return parent._create(**req)
        return Bound()

    def _create(self, **kw):
        if self.calls == 1:
            return _reply(tool_calls=[_call("search_similar_tickets", {"query": "vpn"}, "t1")])
        final = self.final if isinstance(self.final, str) else json.dumps(self.final)
        return _reply(content=final)


GOOD = {"queue": "IT Support", "priority": "high", "reason": "r", "draft_reply": "d"}
SEARCH = lambda q, k: [{"queue": "IT Support", "similarity": 0.8, "text": "vpn issue"}]


def test_agent_graph_structure():
    from api.agent import build_graph
    g = build_graph(FakeClient(GOOD), ["IT Support"], SEARCH).get_graph()
    assert {"agent", "search", "decide"} <= set(g.nodes)


def test_agent_uses_tool_and_validates_queue():
    from api.agent import run_agent
    fake = FakeClient(GOOD)
    out = run_agent("VPN drops", [], ["IT Support", "Billing and Payments"], SEARCH, client=fake)
    assert out["queue"] == "IT Support" and out["tool_calls"] == 1 and out["steps"] == 2
    assert out["trace"][0]["queues"] == ["IT Support"] and out["trace"][0]["query"] == "vpn"
    # the tool result went back to the model, tied to the right call id
    tool_msg = fake.requests[1]["messages"][-1]
    assert isinstance(tool_msg, ToolMessage) and tool_msg.tool_call_id == "t1" and "IT Support" in tool_msg.content
    assert {t["function"]["name"] for t in fake.requests[0]["tools"]} == {"search_similar_tickets", "submit_decision"}


def test_agent_answers_via_submit_tool():
    from api.agent import run_agent

    class Submitter(FakeClient):
        def _create(self, **kw):
            if self.calls == 1:
                return _reply(tool_calls=[_call("search_similar_tickets", {"query": "vpn"}, "t1")])
            return _reply(tool_calls=[_call("submit_decision", {**GOOD, "queue": "it support"})])

    fake = Submitter(GOOD)
    out = run_agent("VPN drops", [], ["IT Support"], SEARCH, client=fake)
    assert out["queue"] == "IT Support" and out["tool_calls"] == 1 and fake.calls == 2


@pytest.mark.parametrize("final", [
    "```json\n" + json.dumps(GOOD) + "\n```",
    "Sure! Here is my decision:\n" + json.dumps(GOOD) + "\nLet me know if you need more.",
    json.dumps({**GOOD, "queue": "it support", "priority": "High"}),
])
def test_agent_parses_messy_json(final):
    from api.agent import run_agent
    out = run_agent("VPN drops", [], ["IT Support", "Billing and Payments"], SEARCH, client=FakeClient(final))
    assert out["queue"] == "IT Support" and out["priority"] == "high"


def test_agent_self_corrects_invalid_queue():
    """An invented team is rejected, the model is told why, and its second answer is accepted."""
    from api.agent import run_agent

    class Corrector(FakeClient):
        def _create(self, **kw):
            if self.calls == 1:
                return _reply(tool_calls=[_call("submit_decision", {**GOOD, "queue": "Network Team"}, "s1")])
            return _reply(tool_calls=[_call("submit_decision", GOOD, "s2")])

    fake = Corrector(GOOD)
    out = run_agent("VPN drops", [], ["IT Support", "Billing and Payments"], SEARCH, client=fake)
    assert out["queue"] == "IT Support" and fake.calls == 2
    feedback = fake.requests[1]["messages"][-1]
    assert isinstance(feedback, ToolMessage) and feedback.tool_call_id == "s1"
    assert "Rejected" in feedback.content and "Billing and Payments" in feedback.content


def test_agent_rejects_invented_queue():
    """If the model keeps inventing teams, the answer is rejected once its turns run out."""
    from api.agent import run_agent
    fake = FakeClient({"queue": "Made Up Team", "priority": "low", "reason": "r", "draft_reply": "d"})
    with pytest.raises(ValueError):
        run_agent("x", [], ["IT Support"], lambda q, k: [], client=fake)
    assert fake.calls == 4  # bounded: max_turns


def test_agent_rejects_reply_without_json():
    from api.agent import run_agent
    with pytest.raises(ValueError):
        run_agent("x", [], ["IT Support"], lambda q, k: [], client=FakeClient("I think IT Support."))


def test_agent_loop_is_bounded():
    from api.agent import run_agent

    class Looper(FakeClient):
        def _create(self, **kw):  # keeps asking for tools until it is forced to submit
            if kw.get("tool_choice") != "auto":
                return _reply(content=json.dumps(GOOD))
            return _reply(tool_calls=[_call("search_similar_tickets", {}, f"t{self.calls}")])

    fake = Looper(GOOD)
    out = run_agent("vpn", [], ["IT Support"], SEARCH, client=fake, max_turns=3)
    assert fake.calls == 3 and out["tool_calls"] == 2 and out["queue"] == "IT Support"
    assert fake.requests[-1]["tool_choice"] == "submit_decision"


def test_agent_recovers_from_invented_tool():
    from api.agent import run_agent

    class Inventor(FakeClient):
        def _create(self, **kw):
            if self.calls == 1:  # what Groq returns when gpt-oss calls a tool named "json"
                raise RuntimeError("Error code: 400 - Tool call validation failed: attempted to call tool 'json'")
            return _reply(tool_calls=[_call("submit_decision", GOOD)])

    fake = Inventor(GOOD)
    out = run_agent("VPN drops", [], ["IT Support"], SEARCH, client=fake)
    assert out["queue"] == "IT Support" and fake.calls == 2
    nudge = fake.requests[1]["messages"][-1]
    assert isinstance(nudge, HumanMessage) and "submit_decision" in nudge.content
