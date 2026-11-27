"""Multi-agent AI assistant for tickets the cheap steps could not route, built with LangGraph.

Three specialist LLM agents, coordinated by a supervisor:

    dispatcher   searches past tickets, picks the team, priority and a reason
    writer       looks up how that team answered similar tickets, writes the customer reply
    reviewer     checks the team and the reply; approves, or sends the work back with feedback

                ┌────────────► dispatcher ──┐
    START ─► supervisor ─────► writer ──────┼──► supervisor ─► ... ─► END
                └────────────► reviewer ────┘

The supervisor is a deterministic LangGraph router (no LLM call): it sends the ticket through
dispatcher → writer → reviewer, and on a rejection routes back to the agent at fault, at most
MAX_REVISIONS times. Each specialist is itself a small LangGraph tool-calling loop:

    agent ─┬─► tools ──► agent        (run its lookup tool and feed the result back)
           ├─► decide ─┬─► END        (valid structured answer)
           │           └─► agent      (invalid answer: tell the model why, let it retry)
           └─► agent                  (model called a tool that doesn't exist: nudge it)

Guardrails: answers arrive through a submit tool (structured output), the team must be one of the
real queues, each agent's turns are capped and its last turn forces a submit, and any failure
raises so the API can answer 502 without touching the ticket.

It talks to any OpenAI-compatible chat API through LangChain's ChatOpenAI. By default that is Groq's
free tier (OpenAI's open-weight GPT-OSS 120B). Configuration, read at call time:

    GROQ_API_KEY   key from https://console.groq.com/keys (enables the agents)
    LLM_MODEL      default "openai/gpt-oss-120b"
    LLM_BASE_URL   default "https://api.groq.com/openai/v1"; e.g. "http://localhost:11434/v1" for Ollama

A non-Groq LLM_BASE_URL (such as a local Ollama server) needs no key, so it enables the agents on its own.
"""
from __future__ import annotations

import json
import operator
import os
import re
import time
from collections.abc import Callable, Iterator
from typing import Annotated, Any, TypedDict, cast

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from api.replies import clean_reply

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
MAX_REVISIONS = 1


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


SEARCH_TOOL = _tool("search_similar_tickets",
                    "Search past resolved tickets. Returns the most similar ones with their queue and a text snippet.",
                    {"query": {"type": "string", "description": "What to search for"}}, ["query"])
# Final answers go through tools too: reasoning models such as gpt-oss otherwise tend to
# invent a tool called "json" when asked for JSON, which the API rejects.
DISPATCH_TOOL = _tool("submit_decision", "Submit the routing decision for the ticket.",
                      {"queue": {"type": "string", "description": "One valid queue, spelled exactly"},
                       "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                       "reason": {"type": "string", "description": "One sentence explaining the choice"}},
                      ["queue", "priority", "reason"])
PAST_REPLIES_TOOL = _tool("find_past_replies",
                          "Find how the assigned team answered past tickets similar to this one.",
                          {"query": {"type": "string", "description": "What the customer needs"}}, ["query"])
REPLY_TOOL = _tool("submit_reply", "Submit the first reply to send to the customer.",
                   {"draft_reply": {"type": "string", "description": "A 2-4 sentence reply to the customer"}},
                   ["draft_reply"])
REVIEW_TOOL = _tool("submit_review", "Submit your review of the team choice and the reply.",
                    {"approved": {"type": "boolean"},
                     "issue": {"type": "string", "enum": ["none", "routing", "reply"],
                               "description": "What is wrong: 'routing' (team), 'reply', or 'none' if approved"},
                     "feedback": {"type": "string", "description": "One or two sentences for the agent that must fix it"}},
                    ["approved", "issue", "feedback"])

DISPATCHER_PROMPT = """You are the dispatcher for an IT service desk. Route each ticket to exactly one queue.
Valid queues: {queues}.
The classifier's guesses are often wrong on these tickets. Call search_similar_tickets at least once to see how comparable past tickets were routed, then call submit_decision."""

WRITER_PROMPT = """You write the first reply to a customer on behalf of the {team} team of an IT service desk.
Call find_past_replies once to see how this team answered similar tickets, then call submit_reply.
The reply must address what the customer actually asked, in 2-4 friendly, professional sentences.
Never use placeholders such as [Name] or <tel_num>, and do not invent facts, prices or deadlines."""

REVIEWER_PROMPT = """You are the quality reviewer of an IT service desk. Valid queues: {queues}.
Check two things: (1) the chosen queue fits the ticket; (2) the reply addresses the customer's request, is polite and has no placeholders or invented facts.
Be pragmatic: approve unless there is a clear mistake. If you reject, set issue to "routing" or "reply" and give short, specific feedback. Call submit_review."""


# --- configuration -----------------------------------------------------------
def model_name() -> str:
    return os.getenv("LLM_MODEL") or DEFAULT_MODEL


def base_url() -> str:
    return (os.getenv("LLM_BASE_URL") or GROQ_BASE_URL).rstrip("/")


def enabled() -> bool:
    """On when a Groq key is set, or when LLM_BASE_URL points at another server (e.g. Ollama, no key needed)."""
    return bool(os.getenv("GROQ_API_KEY")) or base_url() != GROQ_BASE_URL


def make_llm():
    """LangChain chat model for any OpenAI-compatible server (Groq by default)."""
    from langchain_openai import ChatOpenAI
    extra: dict[str, Any] = {"extra_body": {"reasoning_effort": "low"}} if "gpt-oss" in model_name() else {}
    # Local servers such as Ollama ignore the key, but the client insists on one being present.
    # The ignores below: langchain_openai accepts max_tokens and a plain-str api_key via pydantic aliases the stubs lack.
    return ChatOpenAI(  # type: ignore[call-arg]
                      model=model_name(), base_url=base_url(),
                      api_key=os.getenv("GROQ_API_KEY") or "not-needed",  # type: ignore[arg-type]
                      temperature=0, max_tokens=2000, timeout=30, max_retries=1, **extra)


# --- parsing and guardrails --------------------------------------------------
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def parse_decision(raw: str | None) -> dict:
    """Pull the first JSON object out of a reply that may have code fences or extra prose around it."""
    raw = (raw or "").strip()
    candidates = [m.group(1) for m in _FENCE.finditer(raw)] + [raw]
    decoder = json.JSONDecoder()
    for chunk in candidates:
        for i, ch in enumerate(chunk):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(chunk, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError(f"LLM reply contained no JSON object: {raw[:200]!r}")


def _canonical_queue(value, queues: list[str]) -> str:
    """Guardrail: the answer must be one of the real queues (case and whitespace forgiven), else rejected."""
    if isinstance(value, str):
        wanted = value.strip().lower()
        for q in queues:
            if q.lower() == wanted:
                return q
    raise ValueError(f"invalid queue {value!r}")


def _content_text(content) -> str:
    """Message content may be a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content or [])


# --- usage tracking ----------------------------------------------------------
class UsageMeter:
    """Accumulates model calls, tokens and wall time per agent (from AIMessage.usage_metadata)."""

    def __init__(self):
        self.by_agent: dict[str, dict] = {}

    def record(self, agent: str, msg, ms: float) -> None:
        u = self.by_agent.setdefault(agent, {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "llm_ms": 0.0})
        meta = getattr(msg, "usage_metadata", None) or {}
        u["llm_calls"] += 1
        u["input_tokens"] += int(meta.get("input_tokens") or 0)
        u["output_tokens"] += int(meta.get("output_tokens") or 0)
        u["llm_ms"] += ms

    def summary(self) -> dict:
        agents = {k: {**v, "llm_ms": round(v["llm_ms"], 1)} for k, v in self.by_agent.items()}
        inp = sum(v["input_tokens"] for v in agents.values())
        out = sum(v["output_tokens"] for v in agents.values())
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out,
                "llm_ms": round(sum(v["llm_ms"] for v in self.by_agent.values()), 1), "by_agent": agents}


# --- one specialist: a small tool-calling graph ------------------------------
class SpecialistState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    trace: Annotated[list[dict], operator.add]
    turns: int
    result: dict | None


def build_specialist(llm, tools: list[dict], submit: str, run_tool: Callable[[str, dict], tuple[str, dict | None]],
                     validate: Callable[[dict], dict], max_turns: int, meter: UsageMeter | None = None,
                     agent_name: str = "agent"):
    """Compile a tool-calling agent that must finish by calling `submit` with arguments `validate` accepts.
    Tool runs are announced as {"type": "tool", ...} custom stream events; model calls are timed into `meter`."""
    names = [t["function"]["name"] for t in tools]
    nudge = f"Only these tools exist: {', '.join(names)}. Call {submit} with your answer."

    def agent_node(state: SpecialistState) -> dict:
        turns = state["turns"]
        last = turns >= max_turns - 1
        bound = llm.bind_tools(tools, tool_choice=submit if last else "auto")
        started = time.perf_counter()
        try:
            msg = bound.invoke(state["messages"])
            if meter is not None:
                meter.record(agent_name, msg, (time.perf_counter() - started) * 1000)
        except Exception as exc:
            if meter is not None:
                meter.record(agent_name, None, (time.perf_counter() - started) * 1000)
            # The model called a tool that doesn't exist and the API rejected it: nudge and retry.
            if "tool call validation failed" in str(exc).lower() and not last:
                return {"messages": [HumanMessage(nudge)], "turns": turns + 1}
            raise
        return {"messages": [msg], "turns": turns + 1}

    def route_after_agent(state: SpecialistState) -> str:
        msg = state["messages"][-1]
        if not isinstance(msg, AIMessage):
            return "agent"
        called = {tc["name"] for tc in msg.tool_calls} | {tc.get("name") for tc in msg.invalid_tool_calls}
        if submit in called or not msg.tool_calls or state["turns"] >= max_turns:
            return "decide"
        return "tools"

    def tools_node(state: SpecialistState) -> dict:
        msg = cast(AIMessage, state["messages"][-1])
        replies, trace = [], []
        for tc in msg.tool_calls:
            if tc["name"] in names and tc["name"] != submit:
                content, entry = run_tool(tc["name"], tc.get("args") or {})
                if entry:
                    trace.append(entry)
                    get_stream_writer()({"type": "tool", **entry})
            else:
                content = json.dumps({"error": f"unknown tool {tc['name']}; use {submit} to answer"})
            replies.append(ToolMessage(content=content, tool_call_id=tc["id"]))
        return {"messages": replies, "trace": trace}

    def decide_node(state: SpecialistState) -> dict:
        msg = cast(AIMessage, state["messages"][-1])
        call = next((tc for tc in msg.tool_calls if tc["name"] == submit), None)
        try:
            if call is not None:
                raw = dict(call.get("args") or {})
            else:
                broken = next((tc for tc in msg.invalid_tool_calls if tc.get("name") == submit), None)
                raw = parse_decision(broken["args"] if broken else _content_text(msg.content))
            result = validate(raw)
        except ValueError as exc:
            if state["turns"] >= max_turns:
                raise
            # Self-correction: tell the model what was wrong and let it try again.
            feedback = f"Rejected: {exc}. Call {submit} again with a corrected answer."
            replies: list[BaseMessage] = [ToolMessage(content=feedback if tc is call else "Not run.", tool_call_id=tc["id"])
                       for tc in msg.tool_calls] or [HumanMessage(feedback)]
            return {"messages": replies, "result": None}
        return {"result": result}

    graph = StateGraph(SpecialistState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("decide", decide_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, ["agent", "tools", "decide"])
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("decide", lambda s: END if s["result"] is not None else "agent", ["agent", END])
    return graph.compile()


def _run_specialist(graph, system: str, user: str, max_turns: int) -> tuple[dict, list[dict], int]:
    # The specialist is a nested graph; its custom events don't reach the caller's stream on their own,
    # so run it with stream_mode custom+values and re-emit the custom ones through the parent's writer.
    writer = get_stream_writer()
    state = None
    for mode, chunk in graph.stream({"messages": [SystemMessage(system), HumanMessage(user)], "trace": [], "turns": 0,
                                     "result": None}, {"recursion_limit": 4 * max_turns + 5},
                                    stream_mode=["custom", "values"]):
        if mode == "custom":
            writer(chunk)
        else:
            state = chunk
    if state is None or state.get("result") is None:
        raise RuntimeError("agent did not finish within its turn limit")
    return state["result"], state["trace"], state["turns"]


# --- the team ----------------------------------------------------------------
class TeamState(TypedDict):
    decision: dict | None        # dispatcher: queue, priority, reason
    reply: str | None            # writer: draft reply
    review: dict | None          # reviewer: approved, issue, feedback
    feedback: dict               # reviewer feedback for the agent being sent back
    revisions: int
    next: str
    trace: Annotated[list[dict], operator.add]
    agents: Annotated[list[dict], operator.add]
    llm_calls: Annotated[int, operator.add]


def build_team_graph(llm, text: str, candidates: list[dict], queues: list[str], search_fn, max_turns: int = 4,
                     meter: UsageMeter | None = None):
    """Compile the supervisor graph for one ticket."""
    queue_list = ", ".join(queues)

    # dispatcher ---------------------------------------------------------------
    def dispatcher_tool(name: str, args: dict):
        query = str(args.get("query") or text)
        hits = search_fn(query, 4)
        slim = [{"queue": h["queue"], "similarity": h["similarity"], "text": h["text"][:200]} for h in hits]
        return json.dumps(slim), {"agent": "dispatcher", "tool": "search_similar_tickets", "query": query[:120],
                                  "queues": [h["queue"] for h in slim]}

    def validate_decision(raw: dict) -> dict:
        priority = str(raw.get("priority") or "medium").strip().lower()
        return {"queue": _canonical_queue(raw.get("queue"), queues),
                "priority": priority if priority in {"low", "medium", "high"} else "medium",
                "reason": str(raw.get("reason") or "").strip()}

    dispatcher = build_specialist(llm, [SEARCH_TOOL, DISPATCH_TOOL], "submit_decision", dispatcher_tool,
                                  validate_decision, max_turns, meter, "dispatcher")

    def dispatcher_node(state: TeamState) -> dict:
        get_stream_writer()({"type": "thinking", "agent": "dispatcher"})
        user = f"Ticket:\n{text}\n\nClassifier's top guesses: {json.dumps(candidates)}"
        fb = state["feedback"].get("dispatcher")
        if fb:
            user += f"\n\nA reviewer rejected the previous choice ({state['feedback'].get('rejected')}): {fb}\nReconsider."
        decision, trace, calls = _run_specialist(dispatcher, DISPATCHER_PROMPT.format(queues=queue_list), user, max_turns)
        event = {"agent": "dispatcher", "summary": f"Chose {decision['queue']} ({decision['priority']} priority)",
                 "detail": decision["reason"], "llm_calls": calls}
        return {"decision": decision, "trace": trace, "agents": [event], "llm_calls": calls}

    # writer -------------------------------------------------------------------
    def writer_node(state: TeamState) -> dict:
        get_stream_writer()({"type": "thinking", "agent": "writer"})
        decision = cast(dict, state["decision"])
        team = decision["queue"]
        found = {"n": 0}

        def writer_tool(name: str, args: dict):
            query = str(args.get("query") or text)
            hits = search_fn(query, 12)
            same = [h for h in hits if h.get("queue") == team][:3] or hits[:2]
            found["n"] = len(same)
            examples = [{"similarity": h.get("similarity"), "reply": clean_reply(h.get("answer"))[:400]} for h in same]
            return json.dumps(examples), {"agent": "writer", "tool": "find_past_replies", "query": query[:120],
                                          "team": team, "found": len(same)}

        def validate_reply(raw: dict) -> dict:
            reply = clean_reply(str(raw.get("draft_reply") or "").strip())
            if len(reply) < 20:
                raise ValueError("the reply is empty or too short")
            return {"draft_reply": reply}

        writer = build_specialist(llm, [PAST_REPLIES_TOOL, REPLY_TOOL], "submit_reply", writer_tool, validate_reply, 3, meter, "writer")
        user = f"Ticket:\n{text}\n\nAssigned team: {team} (priority {decision['priority']})."
        fb = state["feedback"].get("writer")
        if fb:
            user += f"\n\nA reviewer rejected the previous reply: {fb}\nPrevious reply: {state['feedback'].get('previous')}"
        result, trace, calls = _run_specialist(writer, WRITER_PROMPT.format(team=team), user, 3)
        summary = (f"Drafted a reply using {found['n']} past {team} replies" if found["n"]
                   else "Drafted a reply")
        event = {"agent": "writer", "summary": summary, "llm_calls": calls}
        return {"reply": result["draft_reply"], "trace": trace, "agents": [event], "llm_calls": calls}

    # reviewer -----------------------------------------------------------------
    def validate_review(raw: dict) -> dict:
        approved = raw.get("approved")
        if isinstance(approved, str):
            approved = approved.strip().lower() in {"true", "yes", "1"}
        if not isinstance(approved, bool):
            raise ValueError("approved must be true or false")
        issue = str(raw.get("issue") or "none").strip().lower()
        if approved:
            issue = "none"
        elif issue not in {"routing", "reply"}:
            raise ValueError('when not approved, issue must be "routing" or "reply"')
        return {"approved": approved, "issue": issue, "feedback": str(raw.get("feedback") or "").strip()}

    reviewer = build_specialist(llm, [REVIEW_TOOL], "submit_review", lambda n, a: ("", None), validate_review, 2,
                                meter, "reviewer")

    def reviewer_node(state: TeamState) -> dict:
        get_stream_writer()({"type": "thinking", "agent": "reviewer"})
        d = cast(dict, state["decision"])
        seen = [q for e in state["trace"] if e.get("tool") == "search_similar_tickets" for q in e.get("queues", [])]
        user = (f"Ticket:\n{text}\n\nChosen queue: {d['queue']} (priority {d['priority']})\n"
                f"Dispatcher's reason: {d['reason']}\nQueues of similar past tickets: {', '.join(seen) or 'none'}\n\n"
                f"Draft reply:\n{state['reply']}")
        review, _, calls = _run_specialist(reviewer, REVIEWER_PROMPT.format(queues=queue_list), user, 2)
        if review["approved"]:
            summary = "Approved"
        else:
            summary = "Sent back to the " + ("dispatcher" if review["issue"] == "routing" else "reply writer")
        event = {"agent": "reviewer", "summary": summary, "detail": review["feedback"], "llm_calls": calls}
        return {"review": review, "agents": [event], "llm_calls": calls}

    # supervisor ---------------------------------------------------------------
    def supervisor_node(state: TeamState) -> dict:
        if state["decision"] is None:
            first = not state["agents"]
            return {"next": "dispatcher",
                    "agents": [{"agent": "supervisor", "summary": "Sent the ticket to the dispatcher"}] if first else []}
        if state["reply"] is None:
            return {"next": "writer", "agents": [{"agent": "supervisor", "summary": "Asked the reply writer for a draft"}]}
        review = state["review"]
        if review is None:
            return {"next": "reviewer", "agents": [{"agent": "supervisor", "summary": "Sent the work to the reviewer"}]}
        if review["approved"]:
            return {"next": END}
        if state["revisions"] >= MAX_REVISIONS:
            return {"next": END, "agents": [{"agent": "supervisor",
                                             "summary": "Revision limit reached: returned the result with the reviewer's note"}]}
        n = state["revisions"] + 1
        if review["issue"] == "routing":
            return {"next": "dispatcher", "revisions": n, "decision": None, "reply": None, "review": None,
                    "feedback": {"dispatcher": review["feedback"], "rejected": state["decision"]["queue"]},
                    "agents": [{"agent": "supervisor", "summary": f"Revision {n}: asked the dispatcher to reconsider"}]}
        return {"next": "writer", "revisions": n, "reply": None, "review": None,
                "feedback": {"writer": review["feedback"], "previous": state["reply"]},
                "agents": [{"agent": "supervisor", "summary": f"Revision {n}: asked the reply writer for a new draft"}]}

    graph = StateGraph(TeamState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("dispatcher", dispatcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", lambda s: s["next"], ["dispatcher", "writer", "reviewer", END])
    for name in ("dispatcher", "writer", "reviewer"):
        graph.add_edge(name, "supervisor")
    return graph.compile()


def run_agent_stream(text: str, candidates: list[dict], queues: list[str], search_fn, client=None,
                     max_turns: int = 4) -> Iterator[dict]:
    """Run the agent team and yield events as the work happens: thinking, tool and step dicts, then
    {"type": "result", "result": ...} last. Errors propagate as exceptions."""
    llm = client if client is not None else make_llm()
    meter = UsageMeter()
    graph = build_team_graph(llm, text, candidates, queues, search_fn, max_turns, meter)
    state: Any = None
    for mode, chunk in graph.stream({"decision": None, "reply": None, "review": None, "feedback": {}, "revisions": 0,
                                     "next": "", "trace": [], "agents": [], "llm_calls": 0}, {"recursion_limit": 40},
                                    stream_mode=["updates", "custom", "values"]):
        if mode == "custom":
            yield chunk
        elif mode == "updates":
            for update in chunk.values():
                for step in (update or {}).get("agents") or []:
                    yield {"type": "step", **step}
        else:
            state = chunk
    decision = state["decision"]
    yield {"type": "result", "result": {
        **decision, "draft_reply": state["reply"], "trace": state["trace"], "tool_calls": len(state["trace"]),
        "llm_calls": state["llm_calls"], "steps": state["llm_calls"], "revisions": state["revisions"],
        "review": state["review"], "agents": state["agents"], "usage": meter.summary()}}


def run_agent(text: str, candidates: list[dict], queues: list[str], search_fn, client=None, max_turns: int = 4) -> dict:
    """Route one ticket with the agent team. `client` is a LangChain chat model (tests pass a fake);
    default is make_llm(). `max_turns` caps the dispatcher's model calls."""
    result: Any = None
    for event in run_agent_stream(text, candidates, queues, search_fn, client, max_turns):
        if event["type"] == "result":
            result = event["result"]
    return result
