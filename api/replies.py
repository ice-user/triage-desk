"""Turn a past ticket's answer (or the AI's draft) into a reply an agent can send.

The dataset's answers are full of template placeholders: "Dear [Your Name],", "<tel_num>",
"<acc_num>", "Best regards,\\n[Your Name]" and so on. clean_reply() removes or rewords them
so the draft reads naturally.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable

_I = re.I

# One placeholder token: <x>, [x], {x} or {"x} (a few answers have a stray quote).
def _ph(words: str) -> str:
    inner = rf"[^\]\[<>{{}}\n]{{0,25}}?(?:{words})[^\]\[<>{{}}\n]{{0,25}}?"
    return rf"(?:<{inner}>|\[{inner}\]|\{{\"?{inner}\}})"


NAME = _ph(r"name|customer|recipient|support team|support person|support rep|support agent|your team|"
           r"customer support")
PHONE = _ph(r"tel|phone")
ACCOUNT = _ph(r"acc")
EMAIL = _ph(r"email")
COMPANY = _ph(r"company|organi[sz]ation")
TOOL = _ph(r"tool")
TIME = _ph(r"time|date")
OTHER = [
    (_ph(r"price"), "the listed price"),
    (_ph(r"website|url"), "our website"),
    (_ph(r"ref_?num|reference"), "your reference number"),
    (_ph(r"invoice"), "your invoice number"),
]

_GREETING = re.compile(rf"^\s*(?:dear|hello|hi|hey|greetings?|respected|to)\s+{NAME}\s*[,:!]?\s*", _I)
_SIGNOFF_LINE = re.compile(rf"^\s*(?:{NAME}|{COMPANY}|{PHONE}|{EMAIL})(?:\s*,?\s*(?:{NAME}|{COMPANY}))*\s*[,.]?\s*$", _I)
_LEFTOVER = re.compile(r"<[a-z_]{2,20}>|\[[^\]\n]{1,40}\]|\{\"?[a-z_]{2,20}\}", _I)

_RULES: list[tuple[re.Pattern, str | Callable[[re.Match], str]]] = [
    # "Best regards, [Your Name]" -> the sign-off on its own line; the agent adds their name.
    (re.compile(rf"\s*\b(best regards|kind regards|warm regards|regards|sincerely|best wishes)\s*,?(?:\s*{NAME}|\s*{COMPANY})+\s*[.,]?\s*$", _I),
     lambda m: "\n\n" + m.group(1)[0].upper() + m.group(1)[1:] + ","),
    # Self-introductions that only exist to carry a name.
    (re.compile(rf"\b(?:my name is|i am|i'm|this is)\s+{NAME}(?:\s*(?:,|from|and)\s*{COMPANY})?", _I),
     "this is the support team"),
    # Phone numbers -> our support line
    (re.compile(rf"\b(?:my|our)\s+(?:tele)?phone(?:\s+number)?\s+is\s+{PHONE}", _I), "you can reach us on our support line"),
    (re.compile(rf"\b(?:call\s+(?:us|me)\s+)(?:at|on)\s+{PHONE}", _I), "call our support line"),
    (re.compile(rf"\b(call|ring)\s+you\s+(?:at|on)\s+{PHONE}", _I), r"\1 you"),
    (re.compile(rf"\byou\s+(?:at|on|via)\s+{PHONE}", _I), "you by phone"),
    (re.compile(rf"\b(?:at|on|via)\s+{PHONE}", _I), "on our support line"),
    (re.compile(rf"\byour\s+{PHONE}", _I), "your phone number"),
    (re.compile(PHONE, _I), "our support line"),
    # Account numbers
    (re.compile(rf"\b(?:regarding|for|about|on)\s+(?:account\s+)?{ACCOUNT}", _I), "regarding your account"),
    (re.compile(rf"\byour\s+(?:account\s+(?:number\s+)?)?{ACCOUNT}", _I), "your account number"),
    (re.compile(rf"\baccount\s+(?:number\s+)?{ACCOUNT}", _I), "your account number"),
    (re.compile(ACCOUNT, _I), "your account number"),
    # Email, company, tools, times
    (re.compile(rf"\b(?:at|to|via)\s+{EMAIL}", _I), "by email"),
    (re.compile(EMAIL, _I), "our support email"),
    (re.compile(rf"\b(?:at|from|with)\s+{COMPANY}", _I), "here"),
    (re.compile(COMPANY, _I), "our team"),
    (re.compile(TOOL, _I), "the tool"),
    (re.compile(rf"\b(?:at|on|for)\s+{TIME}", _I), "at a convenient time"),
    (re.compile(TIME, _I), "a convenient time"),
    *[(re.compile(p, _I), r) for p, r in OTHER],
    # Any remaining name: just drop it ("Thank you, <name>." -> "Thank you.")
    (re.compile(rf"\s*,?\s*{NAME}", _I), ""),
]

_TIDY = [
    (re.compile(r"[ \t]+"), " "),
    (re.compile(r" +([,.!?;:])"), r"\1"),
    (re.compile(r",\s*([.!?])"), r"\1"),
    (re.compile(r"([.!?]){2,}"), r"\1"),
    (re.compile(r"\(\s*\)"), ""),
    (re.compile(r" *\n *"), "\n"),
    (re.compile(r"\n{3,}"), "\n\n"),
]


def _capitalise_sentences(text: str) -> str:
    text = re.sub(r"(^|[.!?]\s+|\n)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return re.sub(r"\bi\b", "I", text)


def _unwrap_json(text: str) -> str:
    """A few answers are a JSON object like {"name": "", "message": "..."}: keep the message."""
    t = text.strip()
    if not t.startswith("{"):
        return text
    for candidate in (t, t.replace('\\"', '"')):
        try:
            obj = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(obj, dict):
            for key in ("message", "reply", "body", "text"):
                if isinstance(obj.get(key), str):
                    return obj[key]
    return text


_BARE_NAME = re.compile(r"""^\s*['"]?name['"]?\s*[,:]?\s+""", re.I)
_THIRD_PERSON = {"apologizes": "apologize", "apologises": "apologise", "appreciates": "appreciate",
                 "regrets": "regret", "acknowledges": "acknowledge", "understands": "understand",
                 "is": "are", "has": "have", "will": "will", "would": "would"}


def clean_reply(text: str | None) -> str:
    """Remove or neutralise template placeholders so the draft reads like a normal reply."""
    if not text:
        return ""
    # Some dataset answers carry escaped quotes (\"Name\") left over from JSON export.
    text = _unwrap_json(str(text)).replace("\\n", "\n").replace('\\"', '"').replace("\r\n", "\n").strip()

    greeted = bool(_GREETING.match(text))
    text = _GREETING.sub("", text, count=1)

    # A bare quoted name at the very start: "'name', thank you..." or "'name' sincerely apologizes..."
    bare = _BARE_NAME.match(text)
    if bare:
        text = text[bare.end():]
        verb = re.match(r"(\w+ly\s+)?(\w+)\s", text)  # optional adverb: "sincerely apologizes"
        if verb and verb.group(2).lower() in _THIRD_PERSON:
            text = "We " + (verb.group(1) or "") + _THIRD_PERSON[verb.group(2).lower()] + text[verb.end() - 1:]
        greeted = True

    # Sign-off lines that are nothing but placeholders ("[Your Name]", "[Support Team Name]")
    text = "\n".join(line for line in text.split("\n") if not _SIGNOFF_LINE.match(line))

    for pattern, repl in _RULES:
        text = pattern.sub(repl, text)
    text = _LEFTOVER.sub("", text)  # anything we did not recognise
    for pattern, repl in _TIDY:
        text = pattern.sub(repl, text)
    text = text.strip().lstrip(",. ").strip()
    text = _capitalise_sentences(text)
    if greeted and text:
        text = "Hi,\n\n" + text
    return text
