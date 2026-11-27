"""Routing policy: decide who handles a ticket, and how sure we are.

  1. history_match - a near-identical ticket was resolved before -> reuse its route
  2. classifier    - classifier is confident enough -> auto-route
  3. escalate      - otherwise hand to the LLM agent / a human dispatcher

Cheap steps first; the expensive LLM only sees the hard tail.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HISTORY_THRESHOLD = 0.7     # cosine similarity for "we've seen this ticket before"
CONFIDENCE_THRESHOLD = 0.6  # classifier probability for auto-routing


def route_batch(model, history: pd.DataFrame, texts: list[str],
                history_threshold: float = HISTORY_THRESHOLD,
                confidence_threshold: float = CONFIDENCE_THRESHOLD, history_matrix=None) -> list[dict]:
    vec = model.vectorizer
    H = history_matrix if history_matrix is not None else vec.transform(history["text"])
    Q = vec.transform(texts)
    sims = (H @ Q.T).toarray()  # history x queries
    best, arg = sims.max(axis=0), sims.argmax(axis=0)
    proba = model.classifiers["queue"].predict_proba(Q)
    classes = model.classifiers["queue"].classes_
    hq = history["queue"].to_numpy()

    out = []
    for j in range(len(texts)):
        conf = float(proba[j].max())
        clf_label = str(classes[proba[j].argmax()])
        if best[j] >= history_threshold:
            out.append({"source": "history_match", "queue": str(hq[arg[j]]), "similarity": float(best[j]),
                        "classifier_label": clf_label, "confidence": conf})
        elif conf >= confidence_threshold:
            out.append({"source": "classifier", "queue": clf_label, "confidence": conf, "similarity": float(best[j])})
        else:
            out.append({"source": "escalate", "queue": clf_label, "confidence": conf, "similarity": float(best[j])})
    return out


def route_one(model, history: pd.DataFrame, text: str, **kw) -> dict:
    return route_batch(model, history, [text], **kw)[0]
