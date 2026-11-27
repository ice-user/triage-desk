"""Streaming and usage tracking of the agent team (mocked model, no API key needed)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from langchain_core.messages import AIMessage
from test_triage import GOOD, QUEUES, SEARCH, FakeClient, _call, _reply  # noqa: E402

from api.agent import run_agent, run_agent_stream  # noqa: E402


class UsageClient(FakeClient):
    """Every reply carries usage_metadata: 100 in / 10 out per call."""

    def _tag(self, msg):
        return AIMessage(content=msg.content, tool_calls=msg.tool_calls,
                         usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})

    def dispatcher(self, req, n):
        return self._tag(super().dispatcher(req, n))

    def writer(self, req, n):
        return self._tag(super().writer(req, n))

    def reviewer(self, req, n):
        return self._tag(super().reviewer(req, n))


def events(client=None, **kw):
    return list(run_agent_stream("VPN drops", [], QUEUES, SEARCH, client=client or FakeClient(GOOD), **kw))


def test_event_order():
    ev = events()
    assert ev[-1]["type"] == "result" and all(e["type"] != "result" for e in ev[:-1])
    for agent in ("dispatcher", "writer", "reviewer"):
        idx = [i for i, e in enumerate(ev) if e.get("agent") == agent]
        assert ev[idx[0]]["type"] == "thinking"
        assert ev[idx[-1]]["type"] == "step"
        kinds = [ev[i]["type"] for i in idx]
        assert kinds.count("thinking") == 1 and kinds.count("step") == 1
        assert all(k == "tool" for k in kinds[1:-1])
    # tools of an agent arrive before that agent's step
    first_step = next(i for i, e in enumerate(ev) if e["type"] == "step" and e["agent"] == "dispatcher")
    first_tool = next(i for i, e in enumerate(ev) if e["type"] == "tool")
    assert first_tool < first_step


def test_steps_and_tools_match_result():
    ev = events()
    result = ev[-1]["result"]
    steps = [{k: v for k, v in e.items() if k != "type"} for e in ev if e["type"] == "step"]
    tools = [{k: v for k, v in e.items() if k != "type"} for e in ev if e["type"] == "tool"]
    assert steps == result["agents"]
    assert tools == result["trace"] and len(tools) == 2


def test_usage_accumulates_per_agent():
    usage = events(UsageClient(GOOD))[-1]["result"]["usage"]
    assert usage["by_agent"]["dispatcher"]["llm_calls"] == 2
    assert usage["by_agent"]["dispatcher"]["input_tokens"] == 200
    assert usage["by_agent"]["writer"]["output_tokens"] == 20
    assert usage["by_agent"]["reviewer"]["llm_calls"] == 1
    assert usage["input_tokens"] == 500 and usage["output_tokens"] == 50 and usage["total_tokens"] == 550
    assert usage["llm_ms"] >= 0 and all(a["llm_ms"] >= 0 for a in usage["by_agent"].values())


def test_usage_zero_when_missing():
    usage = run_agent("VPN drops", [], QUEUES, SEARCH, client=FakeClient(GOOD))["usage"]
    assert usage["total_tokens"] == 0 and usage["input_tokens"] == 0
    assert usage["by_agent"]["dispatcher"]["llm_calls"] == 2


def test_run_agent_equals_stream_result():
    a = run_agent("VPN drops", [], QUEUES, SEARCH, client=FakeClient(GOOD))
    b = events()[-1]["result"]
    for r in (a, b):
        r["usage"]["llm_ms"] = 0
        for v in r["usage"]["by_agent"].values():
            v["llm_ms"] = 0
    assert a == b


def test_revision_streams_extra_steps():
    class Picky(FakeClient):
        def reviewer(self, req, n):
            if n == 1:
                return _reply(tool_calls=[_call("submit_review", {"approved": False, "issue": "reply", "feedback": "no"}, "r1")])
            return super().reviewer(req, n)

    ev = events(Picky(GOOD))
    result = ev[-1]["result"]
    assert result["revisions"] == 1
    assert [e["agent"] for e in ev if e["type"] == "thinking"] == ["dispatcher", "writer", "reviewer", "writer", "reviewer"]
    assert [{k: v for k, v in e.items() if k != "type"} for e in ev if e["type"] == "step"] == result["agents"]


def test_exception_propagates_from_generator():
    class Inventor(FakeClient):
        def dispatcher(self, req, n):
            return _reply(content=json.dumps({**GOOD, "queue": "Nonexistent"}))

    gen = run_agent_stream("VPN drops", [], QUEUES, SEARCH, client=Inventor(GOOD))
    seen = []
    with pytest.raises(ValueError):
        for e in gen:
            seen.append(e)
    assert seen and seen[0] == {"type": "step", "agent": "supervisor", "summary": "Sent the ticket to the dispatcher"}
    assert not any(e["type"] == "result" for e in seen)
