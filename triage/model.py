"""Triage models: one shared TF-IDF vectoriser, one classifier per field.

Kept deliberately simple (linear models) so the same weights can run in the
FastAPI service *and* in the browser demo, and so every prediction is explainable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

FIELDS = ("queue", "type", "priority")

# Token pattern is simple on purpose, so the JS port reproduces it exactly.
TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b"


def make_vectorizer(max_features: int = 20000) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        token_pattern=TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.5,
        sublinear_tf=True,
        max_features=max_features,
        norm="l2",
    )


@dataclass
class TriageModel:
    vectorizer: TfidfVectorizer
    classifiers: dict[str, LogisticRegression] = field(default_factory=dict)

    @classmethod
    def fit(cls, texts, labels: dict[str, list], C: float = 20.0, max_features: int = 20000):
        vec = make_vectorizer(max_features)
        X = vec.fit_transform(texts)
        clfs = {}
        for f in FIELDS:
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(X, labels[f])
            clfs[f] = clf
        return cls(vec, clfs)

    def predict_proba(self, texts) -> dict[str, np.ndarray]:
        X = self.vectorizer.transform(texts)
        return {f: c.predict_proba(X) for f, c in self.classifiers.items()}

    def predict(self, text: str) -> dict:
        X = self.vectorizer.transform([text])
        out: dict[str, Any] = {}
        for f, clf in self.classifiers.items():
            p = clf.predict_proba(X)[0]
            order = np.argsort(p)[::-1]
            out[f] = {
                "label": str(clf.classes_[order[0]]),
                "confidence": float(p[order[0]]),
                "alternatives": [
                    {"label": str(clf.classes_[i]), "confidence": float(p[i])} for i in order[1:3]
                ],
            }
        out["queue"]["evidence"] = self.explain(X, "queue", out["queue"]["label"])
        return out

    def explain(self, X, field_name: str, label: str, k: int = 5) -> list[str]:
        """Top words pushing the ticket towards the predicted label."""
        clf = self.classifiers[field_name]
        ci = list(clf.classes_).index(label)
        contrib = X.multiply(clf.coef_[ci]).tocsr()
        idx = contrib.indices[np.argsort(contrib.data)[::-1][:k]]
        vocab = self.vectorizer.get_feature_names_out()
        return [str(vocab[i]) for i in idx if contrib[0, i] > 0]


# --- Keyword rules: the "what most service desks do today" baseline ---------
KEYWORD_RULES = {
    "Billing and Payments": ["invoice", "billing", "payment", "charge", "refund", "subscription", "bill"],
    "Returns and Exchanges": ["return", "exchange", "replacement", "defective", "damaged"],
    "IT Support": ["laptop", "printer", "vpn", "password", "account access", "workstation", "email setup"],
    "Service Outages and Maintenance": ["outage", "down", "maintenance", "downtime", "unavailable"],
    "Human Resources": ["hr", "payroll", "leave", "employee", "onboarding", "benefits"],
    "Sales and Pre-Sales": ["pricing", "quote", "demo", "purchase", "plan", "trial"],
    "Product Support": ["product", "feature", "app", "device", "setup"],
    "Technical Support": ["error", "crash", "bug", "server", "software", "integration", "data"],
    "Customer Service": ["service", "inquiry", "information", "help"],
}


def keyword_route(text: str, default: str = "Technical Support") -> str:
    t = text.lower()
    best, best_hits = default, 0
    for queue, words in KEYWORD_RULES.items():
        hits = sum(1 for w in words if f" {w}" in f" {t}")
        if hits > best_hits:
            best, best_hits = queue, hits
    return best
