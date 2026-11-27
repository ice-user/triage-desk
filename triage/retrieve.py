"""Resolution suggestions: find similar past resolved tickets and reuse their answers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


class TicketIndex:
    def __init__(self, vectorizer: TfidfVectorizer, kb: pd.DataFrame):
        self.vectorizer = vectorizer
        self.kb = kb.reset_index(drop=True)
        self.matrix = vectorizer.transform(self.kb["text"])  # rows are L2-normalised

    def search(self, text: str, k: int = 3) -> list[dict]:
        q = self.vectorizer.transform([text])
        sims = (self.matrix @ q.T).toarray().ravel()
        top = np.argsort(sims)[::-1][:k]
        return [
            {
                "similarity": round(float(sims[i]), 3),
                "subject": str(self.kb.at[i, "subject"]) if isinstance(self.kb.at[i, "subject"], str) else "",
                "text": self.kb.at[i, "text"][:300],
                "answer": self.kb.at[i, "answer"],
                "queue": self.kb.at[i, "queue"],
            }
            for i in top
        ]
