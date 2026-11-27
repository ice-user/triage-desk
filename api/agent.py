"""LLM escalation agent for tickets the cheap steps could not route, built as a LangGraph state machine.

    START ─► agent ─┬─► search ──► agent          (look up how similar past tickets were routed)
                    ├─► decide ─┬─► END           (valid decision)
                    │           └─► agent         (invalid team: tell the model why, let it retry)
                    └─► agent                     (model called a tool that doesn't exist: nudge it)

The model gets the ticket, the classifier's top guesses and two tools: `search_similar_tickets` and
`submit_decision`. Guardrails: the answer must name one of the real queues (otherwise the model is told
and gets another turn), the number of turns is capped, and on the last turn it is forced to submit.

It talks to any OpenAI-compatible chat API through LangChain's ChatOpenAI. By default that is Groq's
free tier (OpenAI's open-weight GPT-OSS 120B). Configuration, read at call time:

    GROQ_API_KEY   key from https://console.groq.com/keys (enables the agent)
    LLM_MODEL      default "openai/gpt-oss-120b"
    LLM_BASE_URL   default "https://api.groq.com/openai/v1"; e.g. "http://localhost:11434/v1" for Ollama

A non-Groq LLM_BASE_URL (such as a local Ollama server) needs no key, so it enables the agent on its own.
Without either, tickets stay escalated to a human.
"""
from __future__ import annotations

import json
import operator
import os
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"

SYSTEM = """You are the dispatcher for an IT service desk. Route each ticket to exactly one queue.
Valid queues: {queues}.
The classifier's guesses are often wrong on these tickets. Call the search_similar_tickets tool at least once to see how comparable past tickets were routed, then decide.
When you have decided, call the submit_decision tool with your answer. Use only the two tools provided."""

NUDGE = ("Only the tools search_similar_tickets and submit_decision exist. "
         "Call submit_decision with your answer.")

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_similar_tickets",
        "description": "Search past resolved tickets. Returns the most similar ones with their queue and a text snippet.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string", "description": "What to search for"}},
                       "required": ["query"]},
    },
}
# The final answer goes through a tool too: reasoning models such as gpt-oss otherwise tend to
# invent a tool called "json" when asked for JSON, which the API rejects.
SUBMIT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_decision",
        "description": "Submit the final routing decision for the ticket.",
        "parameters": {"type": "object",
                       "properties": {
                           "queue": {"type": "string", "description": "One valid queue, spelled exactly"},
                           "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                           "reason": {"type": "string", "description": "One sentence explaining the choice"},
                           "draft_reply": {"type": "string", "description": "A 2-3 sentence first reply to the user"}},
                       "required": ["queue", "priority", "reason", "draft_reply"]},
    },
}
TOOLS = [SEARCH_TOOL, SUBMIT_TOOL]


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
    extra = {"extra_body": {"reasoning_effort": "low"}} if "gpt-oss" in model_name() else {}
    # Local servers such as Ollama ignore the key, but the client insists on one being present.
    return ChatOpenAI(model=model_name(), base_url=base_url(), api_key=os.getenv("GROQ_API_KEY") or "not-needed",
                      temperature=0, max_tokens=2000, timeout=30, max_retries=1, **extra)


# --- parsing and guardrails --------------------------------------------------
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def parse_decision(raw: str) -> dict:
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
    raise ValueError(f"LLM returned invalid queue: {value!r}")


def _content_text(content) -> str:
    """Message content may be a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content or [])


# --- the graph ---------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    trace: Annotated[list[dict], operator.add]   # every search the agent ran
    turns: int                                   # model calls so far
    decision: dict | None


def build_graph(llm, queues: list[str], search_fn, max_turns: int = 4):
    """Compile the agent graph. `llm` is any LangChain chat model that supports bind_tools."""

    def agent_node(state: AgentState) -> dict:
        turns = state["turns"]
        last = turns >= max_turns - 1
        bound = llm.bind_tools(TOOLS, tool_choice="submit_decision" if last else "auto")
        try:
            msg = bound.invoke(state["messages"])
        except Exception as exc:
            # The model called a tool that doesn't exist and the API rejected it: nudge and retry.
            if "tool call validation failed" in str(exc).lower() and not last:
                return {"messages": [HumanMessage(NUDGE)], "turns": turns + 1}
            raise
        return {"messages": [msg], "turns": turns + 1}

    def route_after_agent(state: AgentState) -> str:
        msg = state["messages"][-1]
        if not isinstance(msg, AIMessage):
            return "agent"                                   # a nudge was added: ask again
        names = {tc["name"] for tc in msg.tool_calls} | {tc.get("name") for tc in msg.invalid_tool_calls}
        if "submit_decision" in names or not msg.tool_calls or state["turns"] >= max_turns:
            return "decide"
        return "search"

    def search_node(state: AgentState) -> dict:
        msg: AIMessage = state["messages"][-1]
        replies, trace = [], []
        for tc in msg.tool_calls:
            if tc["name"] == "search_similar_tickets":
                query = str((tc.get("args") or {}).get("query") or state["messages"][1].content)
                hits = search_fn(query, 4)
                slim = [{"queue": h["queue"], "similarity": h["similarity"], "text": h["text"][:200]} for h in hits]
                trace.append({"tool": "search_similar_tickets", "query": query[:120], "queues": [h["queue"] for h in slim]})
                content = json.dumps(slim)
            else:
                content = json.dumps({"error": f"unknown tool {tc['name']}; use submit_decision to answer"})
            replies.append(ToolMessage(content=content, tool_call_id=tc["id"]))
        return {"messages": replies, "trace": trace}

    def decide_node(state: AgentState) -> dict:
        msg: AIMessage = state["messages"][-1]
        submit = next((tc for tc in msg.tool_calls if tc["name"] == "submit_decision"), None)
        try:
            if submit is not None:
                decision = dict(submit.get("args") or {})
            else:
                broken = next((tc for tc in msg.invalid_tool_calls if tc.get("name") == "submit_decision"), None)
                decision = parse_decision(broken["args"] if broken else _content_text(msg.content))
            decision["queue"] = _canonical_queue(decision.get("queue"), queues)
        except ValueError as exc:
            if state["turns"] >= max_turns:
                raise
            # Self-correction: tell the model what was wrong and let it try again.
            feedback = f"Rejected: {exc}. Choose exactly one of: {', '.join(queues)}. Call submit_decision again."
            replies = [ToolMessage(content=feedback if tc is submit else "Not run.", tool_call_id=tc["id"])
                       for tc in msg.tool_calls] or [HumanMessage(feedback)]
            return {"messages": replies, "decision": None}
        if isinstance(decision.get("priority"), str):
            decision["priority"] = decision["priority"].strip().lower()
        return {"decision": decision}

    def route_after_decide(state: AgentState) -> str:
        return END if state["decision"] is not None else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("search", search_node)
    graph.add_node("decide", decide_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, ["agent", "search", "decide"])
    graph.add_edge("search", "agent")
    graph.add_conditional_edges("decide", route_after_decide, ["agent", END])
    return graph.compile()


def run_agent(text: str, candidates: list[dict], queues: list[str], search_fn, client=None, max_turns: int = 4) -> dict:
    """Route one ticket. `client` is a LangChain chat model (tests pass a fake); default is make_llm()."""
    llm = client if client is not None else make_llm()
    graph = build_graph(llm, queues, search_fn, max_turns)
    state = graph.invoke(
        {"messages": [SystemMessage(SYSTEM.format(queues=", ".join(queues))),
                      HumanMessage(f"Ticket:\n{text}\n\nClassifier's top guesses: {json.dumps(candidates)}")],
         "trace": [], "turns": 0, "decision": None},
        {"recursion_limit": 4 * max_turns + 5},
    )
    decision = state.get("decision")
    if decision is None:
        raise RuntimeError("agent did not finish within max_turns")
    decision["trace"] = state["trace"]
    decision["tool_calls"] = len(state["trace"])
    decision["steps"] = state["turns"]
    return decision
