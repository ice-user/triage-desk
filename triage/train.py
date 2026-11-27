"""Train, evaluate and export the triage models.

    python -m triage.train --data data/tickets_raw.csv

Two evaluations, reported side by side:
  * group split  - near-duplicate tickets kept on the same side. The honest number
                   for "how well does the classifier generalise to new issues".
  * random split - mimics production, where many tickets are repeats of past ones.
                   Used to evaluate the full routing policy, including history match.

Writes:
  artifacts/model.joblib     - model + retrieval index served by the web app
  artifacts/metrics.json     - every number reported in the README / web app
  artifacts/samples.json, hard.json - held-out tickets for the web app
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from triage.clean import clean_export, near_duplicate_groups
from triage.model import FIELDS, TriageModel, keyword_route
from triage.policy import CONFIDENCE_THRESHOLD, HISTORY_THRESHOLD, route_batch

SEED = 42
THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def scores(y_true, y_pred) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
    }


def coverage_curve(y_true, proba, classes) -> list[dict]:
    """Auto-route only above a confidence threshold: how many tickets get routed,
    and how often are those routes right? The rest go to the LLM agent / a human."""
    conf = proba.max(axis=1)
    pred = classes[proba.argmax(axis=1)]
    y_true = np.asarray(y_true)
    rows = []
    for t in THRESHOLDS:
        m = conf >= t
        rows.append({
            "threshold": t,
            "coverage": round(float(m.mean()), 4),
            "accuracy_on_covered": round(float((pred[m] == y_true[m]).mean()), 4) if m.any() else None,
        })
    return rows


def evaluate_classifier(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, TriageModel]:
    model = TriageModel.fit(train["text"].tolist(), {f: train[f].tolist() for f in FIELDS})
    proba = model.predict_proba(test["text"].tolist())
    out = {}
    for f in FIELDS:
        classes = model.classifiers[f].classes_
        pred = classes[proba[f].argmax(axis=1)]
        majority = train[f].value_counts().idxmax()
        out[f] = {
            "classes": classes.tolist(),
            "model": scores(test[f], pred),
            "majority_baseline": scores(test[f], [majority] * len(test)),
            "coverage_curve": coverage_curve(test[f], proba[f], classes),
            "per_class": {
                k: {"precision": round(v["precision"], 3), "recall": round(v["recall"], 3), "support": int(v["support"])}
                for k, v in classification_report(test[f], pred, output_dict=True, zero_division=0).items()
                if k in classes
            },
        }
    out["queue"]["keyword_rules_baseline"] = scores(test["queue"], [keyword_route(t) for t in test["text"]])
    return out, model


def evaluate_policy(model: TriageModel, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Full routing policy: history match -> confident classifier -> escalate."""
    decisions = route_batch(model, train, test["text"].tolist())
    y = test["queue"].to_numpy()
    res: dict[str, Any] = {"history_threshold": HISTORY_THRESHOLD, "confidence_threshold": CONFIDENCE_THRESHOLD, "n": len(test)}
    for src in ("history_match", "classifier", "escalate"):
        m = np.array([d["source"] == src for d in decisions])
        pred = np.array([d["queue"] for d in decisions])
        res[src] = {
            "share": round(float(m.mean()), 4),
            "accuracy": round(float((pred[m] == y[m]).mean()), 4) if m.any() else None,
        }
    auto = np.array([d["source"] != "escalate" for d in decisions])
    pred = np.array([d["queue"] for d in decisions])
    res["auto_routed_share"] = round(float(auto.mean()), 4)
    res["auto_routed_accuracy"] = round(float((pred[auto] == y[auto]).mean()), 4)
    # escalated tickets kept for the live LLM evaluation in the demo
    res["_escalated_idx"] = [i for i, d in enumerate(decisions) if d["source"] == "escalate"]
    return res


def main(data: str, out_dir: str = "artifacts", serve_full: bool = False) -> dict:
    df, quality = clean_export(pd.read_csv(data))
    groups = near_duplicate_groups(df["text"].tolist())
    quality["near_duplicate_clusters"] = int(pd.Series(groups).value_counts().gt(1).sum())
    quality["tickets_in_near_duplicate_clusters"] = int(pd.Series(groups).map(pd.Series(groups).value_counts()).gt(1).sum())
    metrics: dict = {"data_quality": quality}

    # 1) Honest generalisation: group split
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr_idx, te_idx = next(sgkf.split(df, df["queue"], groups))
    g_train, g_test = df.iloc[tr_idx], df.iloc[te_idx]
    metrics["group_split"], _ = evaluate_classifier(g_train, g_test)
    metrics["group_split"]["n_train"], metrics["group_split"]["n_test"] = len(g_train), len(g_test)

    # 2) Production-like: random split + full policy
    r_train, r_test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["queue"])
    metrics["random_split"], r_model = evaluate_classifier(r_train, r_test)
    policy = evaluate_policy(r_model, r_train, r_test)
    escalated = r_test.iloc[policy.pop("_escalated_idx")]
    metrics["policy"] = policy

    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    if serve_full:
        # Production: retrain on every ticket (no held-out samples left for the demo)
        model = TriageModel.fit(df["text"].tolist(), {f: df[f].tolist() for f in FIELDS})
        kb = df
    else:
        # Demo: serve the evaluated model so the sample tickets below are truly unseen
        model, kb = r_model, r_train
    joblib.dump({"model": model, "kb": kb.reset_index(drop=True)}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    export_demo_tickets(r_test, escalated, out)
    return metrics


def export_demo_tickets(test: pd.DataFrame, escalated: pd.DataFrame, out: Path):
    """Held-out tickets for the web app: 'load a ticket' and the live agent test."""
    def rows(d):
        return [
            {"t": t, "q": q, "y": ty, "p": p}
            for t, q, ty, p in zip(d["text"], d["queue"], d["type"], d["priority"], strict=False)
        ]
    ex = pd.concat([g.sample(min(4, len(g)), random_state=SEED) for _, g in test.groupby("queue")])
    (out / "samples.json").write_text(json.dumps(rows(ex)))
    esc = escalated.sample(n=min(60, len(escalated)), random_state=SEED)
    (out / "hard.json").write_text(json.dumps(rows(esc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tickets_raw.csv")
    ap.add_argument("--serve-full", action="store_true", help="serve a model retrained on all tickets")
    a = ap.parse_args()
    m = main(a.data, serve_full=a.serve_full)
    print(json.dumps(m["data_quality"], indent=2))
    for split in ("group_split", "random_split"):
        for f in FIELDS:
            v = m[split][f]
            print(split, f, "model", v["model"], "majority", v["majority_baseline"]["accuracy"],
                  "keywords", v.get("keyword_rules_baseline", {}).get("accuracy", "-"))
        print("  queue coverage:", [(r["threshold"], r["coverage"], r["accuracy_on_covered"]) for r in m[split]["queue"]["coverage_curve"]])
    print(json.dumps(m["policy"], indent=2))
