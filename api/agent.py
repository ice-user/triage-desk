"""LLM escalation agent for tickets the cheap steps could not route.

The model gets the ticket, the classifier's top guesses and one tool,
`search_similar_tickets`, and must answer with a strict JSON decision.

It talks to any OpenAI-compatible chat API through the `openai` SDK. By default that is
Groq's free tier (OpenAI's open-weight GPT-OSS 120B). Configuration, read at call time:

    GROQ_API_KEY   key from https://console.groq.com/keys (enables the agent)
    LLM_MODEL      default "openai/gpt-oss-120b"
    LLM_BASE_URL   default "https://api.groq.com/openai/v1"; e.g. "http://localhost:11434/v1" for Ollama

A non-Groq LLM_BASE_URL (such as a local Ollama server) needs no key, so it enables the agent on its own.
Without either, tickets stay escalated to a human.
"""
from __future__ import annotations

import json
import os
import re

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"

SYSTEM = """You are the dispatcher for an IT service desk. Route each ticket to exactly one queue.
Valid queues: {queues}.
The classifier's guesses are often wrong on these tickets. Call the search_similar_tickets tool at least once to see how comparable past tickets were routed, then decide.
When you have decided, call the submit_decision tool with your answer. Use only the two tools provided."""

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
FORCE_SUBMIT = {"type": "function", "function": {"name": "submit_decision"}}


def model_name() -> str:
    return os.getenv("LLM_MODEL") or DEFAULT_MODEL


def base_url() -> str:
    return (os.getenv("LLM_BASE_URL") or GROQ_BASE_URL).rstrip("/")


def enabled() -> bool:
    """On when a Groq key is set, or when LLM_BASE_URL points at another server (e.g. Ollama, no key needed)."""
    return bool(os.getenv("GROQ_API_KEY")) or base_url() != GROQ_BASE_URL


def make_client():
    from openai import OpenAI
    # Local servers such as Ollama ignore the key, but the SDK insists on one being present.
    return OpenAI(base_url=base_url(), api_key=os.getenv("GROQ_API_KEY") or "not-needed", timeout=30, max_retries=1)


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


def _finish(decision: dict, queues: list[str], trace: list[dict]) -> dict:
    decision["queue"] = _canonical_queue(decision.get("queue"), queues)
    if isinstance(decision.get("priority"), str):
        decision["priority"] = decision["priority"].strip().lower()
    decision["trace"] = trace
    decision["tool_calls"] = len(trace)
    return decision


def run_agent(text: str, candidates: list[dict], queues: list[str], search_fn, client=None, max_turns: int = 4) -> dict:
    if client is None:
        client = make_client()
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM.format(queues=", ".join(queues))},
        {"role": "user", "content": f"Ticket:\n{text}\n\nClassifier's top guesses: {json.dumps(candidates)}"},
    ]
    trace: list[dict] = []
    for turn in range(max_turns):
        last = turn == max_turns - 1
        extra = {}
        if "gpt-oss" in model_name():
            # Reasoning model: its thinking counts against max_tokens, so keep it short.
            extra["extra_body"] = {"reasoning_effort": "low"}
        try:
            resp = client.chat.completions.create(
                model=model_name(), messages=messages, tools=TOOLS, temperature=0, max_tokens=2000,
                tool_choice=FORCE_SUBMIT if last else "auto",  # last turn: must submit an answer
                **extra,
            )
        except Exception as exc:
            # The model called a tool that doesn't exist and the API rejected it. Nudge it and retry.
            if "tool call validation failed" in str(exc).lower() and not last:
                messages.append({"role": "user", "content": "Only the tools search_similar_tickets and "
                                 "submit_decision exist. Call submit_decision with your answer."})
                continue
            raise
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        submit = next((tc for tc in tool_calls if tc.function.name == "submit_decision"), None)
        if submit is not None:
            return _finish(parse_decision(submit.function.arguments or ""), queues, trace)

        if tool_calls and not last:
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                for tc in tool_calls]})
            for tc in tool_calls:
                if tc.function.name != "search_similar_tickets":
                    content = json.dumps({"error": f"unknown tool {tc.function.name}; use submit_decision to answer"})
                else:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    query = str((args.get("query") if isinstance(args, dict) else None) or text)
                    hits = search_fn(query, 4)
                    slim = [{"queue": h["queue"], "similarity": h["similarity"], "text": h["text"][:200]} for h in hits]
                    trace.append({"tool": "search_similar_tickets", "query": query[:120], "queues": [h["queue"] for h in slim]})
                    content = json.dumps(slim)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})
            continue
        # Fallback: some models (e.g. small local ones) just write the JSON as text.
        return _finish(parse_decision(msg.content or ""), queues, trace)
    raise RuntimeError("agent did not finish within max_turns")
