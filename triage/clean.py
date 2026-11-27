"""Data cleaning for raw service-desk ticket exports.

Real client exports are messy: duplicate tickets, HTML fragments, missing
subjects and personal data. Everything here runs before any model sees the text.
"""
from __future__ import annotations

import re

import pandas as pd

# --- PII masking -----------------------------------------------------------
# Order matters: emails before phones (an email can contain digit runs).
_PII_PATTERNS = [
    ("<email>", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("<url>", re.compile(r"\bhttps?://\S+|\bwww\.\S+", re.I)),
    ("<ip>", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("<card_num>", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("<tel_num>", re.compile(r"(?<!\w)\+?\d[\d\-\s().]{7,}\d\b")),
]
_HTML = re.compile(r"<br\s*/?>|</?(?:p|div|span|b|i)>", re.I)
_WS = re.compile(r"\s+")


def mask_pii(text: str) -> str:
    """Replace emails, URLs, IPs, card and phone numbers with placeholders."""
    for token, pattern in _PII_PATTERNS:
        text = pattern.sub(token, text)
    return text


def normalise(text: str) -> str:
    text = _HTML.sub(" ", text)
    return _WS.sub(" ", text).strip()


def ticket_text(subject: str | None, body: str | None) -> str:
    """The single text field every model uses: subject + body, cleaned and masked."""
    parts = [p for p in (subject, body) if isinstance(p, str) and p.strip()]
    return mask_pii(normalise(" . ".join(parts)))


def near_duplicate_groups(texts, threshold: float = 0.7, chunk: int = 2000):
    """Group paraphrased / re-submitted tickets (TF-IDF cosine >= threshold).

    Used for two things: (1) a leakage-free train/test split, so a ticket and its
    paraphrase never sit on both sides; (2) the data-quality report.
    """
    from scipy.sparse import vstack
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer

    X = TfidfVectorizer(sublinear_tf=True, min_df=2).fit_transform(texts)
    blocks = []
    for start in range(0, X.shape[0], chunk):
        s = X[start:start + chunk] @ X.T
        s.data[s.data < threshold] = 0
        s.eliminate_zeros()
        blocks.append(s)
    _, labels = connected_components(vstack(blocks), directed=False)
    return labels


def clean_export(df: pd.DataFrame, language: str = "en") -> tuple[pd.DataFrame, dict]:
    """Clean a raw ticket export. Returns the clean frame and a data-quality report."""
    report = {"rows_in": int(len(df))}
    if "language" in df.columns:
        df = df[df["language"] == language]
    report["rows_language"] = int(len(df))

    df = df.dropna(subset=["body", "queue"]).copy()
    report["missing_subject"] = int(df["subject"].isna().sum())
    df["text"] = [ticket_text(s, b) for s, b in zip(df["subject"], df["body"], strict=False)]
    df["answer"] = df["answer"].fillna("").map(lambda a: mask_pii(normalise(str(a))))

    before = len(df)
    df = df[df["text"].str.len() >= 15]
    report["too_short_dropped"] = int(before - len(df))

    before = len(df)
    df = df.drop_duplicates(subset="text")
    report["duplicates_dropped"] = int(before - len(df))

    for col in ("queue", "type", "priority"):
        df[col] = df[col].astype(str).str.strip()
    report["rows_out"] = int(len(df))
    cols = ["text", "subject", "body", "answer", "type", "queue", "priority"]
    return df[cols].reset_index(drop=True), report
