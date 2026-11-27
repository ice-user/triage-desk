#!/usr/bin/env python3
"""Do the AI agents beat the classifier on the hard tickets?

What it measures
----------------
Triage Desk routes tickets with a TF-IDF classifier. When the classifier is
not confident, the ticket is "escalated" to an LLM agent team (dispatcher,
reply writer, reviewer). artifacts/hard.json holds 60 held-out tickets that
the routing policy escalated, i.e. exactly the ones the classifier was unsure
about, each with the true team ("q"), type ("y") and priority ("p").

Escalation only makes sense if the AI team is better than the classifier's
best guess on those tickets. This script checks that honestly: for each
ticket it asks the running server for

  * the classifier's best guess  (POST /api/triage, fields.queue.label)
  * the AI team's answer         (POST /api/agent,  queue / priority / ...)

and compares both against the ground truth on the SAME tickets. It also
reports agreement, who wins when they disagree, reviewer stats, latency and
LLM call counts.

It talks to a running server over HTTP only (stdlib, no API key needed here).
/api/agent is rate limited per IP and the free LLM tier has per-minute
limits, so calls are sequential, delayed, and retried on HTTP 429/502.

Usage
-----
  python scripts/eval_agents.py --url http://localhost:8010 --n 30 \
      --out artifacts/agent_eval.json
  python scripts/eval_agents.py --dry-run     # classifier only, no AI quota
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RETRY_BACKOFF = (20, 40)  # seconds before retry 1 and retry 2


class ServerDown(Exception):
    pass


def post(url, payload, timeout):
    """POST JSON, return (status, parsed_json_or_None). Raises ServerDown."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:
            body = None
        return e.code, body
    except urllib.error.URLError as e:
        raise ServerDown(str(e.reason)) from e
    except (ConnectionError, TimeoutError, OSError) as e:
        raise ServerDown(str(e)) from e


def call_agent(base, text, timeout):
    """Returns (response_or_None, error_or_None) with retries on 429/502."""
    err = None
    for attempt in range(len(RETRY_BACKOFF) + 1):
        status, body = post(base + "/api/agent", {"text": text}, timeout)
        if status == 200 and isinstance(body, dict) and body.get("queue"):
            return body, None
        err = "HTTP {} {}".format(status, (json.dumps(body)[:120] if body else ""))
        if status in (429, 502) and attempt < len(RETRY_BACKOFF):
            wait = RETRY_BACKOFF[attempt]
            print(f"    {err}, waiting {wait:d}s (retry {attempt + 1:d}/2)")
            time.sleep(wait)
            continue
        break
    return None, err


def pct(a, b):
    return "%5.1f%%" % (100.0 * a / b) if b else "  n/a "


def ratio(a, b):
    return round(a / b, 4) if b else None


def percentile(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    k = max(0, min(len(s) - 1, int(round(p * (len(s) - 1)))))
    return s[k]


def main():
    ap = argparse.ArgumentParser(description="Evaluate AI agents vs classifier on hard tickets.")
    ap.add_argument("--url", default="http://localhost:8010")
    ap.add_argument("--n", type=int, default=30, help="number of hard tickets (first n)")
    ap.add_argument("--out", default=os.path.join("artifacts", "agent_eval.json"))
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between agent calls")
    ap.add_argument("--hard", default=os.path.join(ROOT, "artifacts", "hard.json"))
    ap.add_argument("--timeout", type=float, default=120.0, help="per-request timeout (s)")
    ap.add_argument("--dry-run", action="store_true", help="skip /api/agent; classifier only")
    a = ap.parse_args()
    base = a.url.rstrip("/")

    try:
        with open(a.hard, encoding="utf-8") as f:
            hard = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit(f"Cannot load {a.hard}: {e}")
    tickets = hard[: max(0, a.n)]

    rows, failed = [], []
    print("Evaluating {:d} tickets against {}{}".format(len(tickets), base, "  [dry-run]" if a.dry_run else ""))
    try:
        for i, tk in enumerate(tickets, 1):
            text, true_q = tk["t"], tk["q"]
            status, tri = post(base + "/api/triage", {"body": text}, a.timeout)
            try:
                clf = tri["fields"]["queue"]["label"]
            except Exception:
                print(f"{i:3d}  triage failed (HTTP {status}), skipped")
                failed.append({"i": i, "true": true_q, "error": f"triage HTTP {status}"})
                continue
            row = {"i": i, "true": true_q, "true_priority": tk.get("p"), "clf": clf,
                   "clf_ok": clf == true_q}
            if a.dry_run:
                print("{:3d}  true={:<28} clf={:<28} {}".format(i, true_q, clf, "✓" if row["clf_ok"] else "✗"))
                rows.append(row)
                continue
            if i > 1:
                time.sleep(a.delay)
            ag, err = call_agent(base, text, a.timeout)
            if ag is None:
                print(f"{i:3d}  true={true_q:<28} clf={clf:<28} AI FAILED ({err})")
                failed.append({"i": i, "true": true_q, "error": err})
                continue
            rev = ag.get("review") if isinstance(ag.get("review"), dict) else None
            row.update({
                "ai": ag["queue"], "ai_ok": ag["queue"] == true_q,
                "ai_priority": ag.get("priority"),
                "llm_calls": ag.get("llm_calls"), "revisions": ag.get("revisions"),
                "approved": rev.get("approved") if rev else None,
                "issue": rev.get("issue") if rev else None,
                "latency_ms": ag.get("latency_ms"),
            })
            print("{:3d}  true={:<28} clf={:<28} ai={:<28} {}".format(
                i, true_q, clf, ag["queue"], "✓" if row["ai_ok"] else "✗"))
            rows.append(row)
    except ServerDown as e:
        sys.exit(f"\nCannot reach server at {base} ({e}). Is it running?")
    except KeyboardInterrupt:
        print("\nInterrupted, summarising what we have.")

    summary = summarise(rows, failed, len(tickets), a.dry_run)
    print_report(summary, a.dry_run)
    out_dir = os.path.dirname(a.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"url": base, "dry_run": a.dry_run, "summary": summary,
                   "tickets": rows, "failed": failed}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {a.out}")


def summarise(rows, failed, requested, dry):
    n = len(rows)
    clf_ok = sum(r["clf_ok"] for r in rows)
    s = {"requested": requested, "evaluated": n, "failed": len(failed),
         "classifier_correct": clf_ok, "classifier_accuracy": ratio(clf_ok, n)}
    by = defaultdict(lambda: {"count": 0, "clf_correct": 0, "ai_correct": 0})
    for r in rows:
        b = by[r["true"]]
        b["count"] += 1
        b["clf_correct"] += r["clf_ok"]
        b["ai_correct"] += bool(r.get("ai_ok"))
    s["per_team"] = dict(sorted(by.items()))
    if dry:
        return s
    ai_ok = sum(r["ai_ok"] for r in rows)
    s.update({"ai_correct": ai_ok, "ai_accuracy": ratio(ai_ok, n)})
    pr = [r for r in rows if r.get("ai_priority") and r.get("true_priority")]
    pr_ok = sum(str(r["ai_priority"]).lower() == str(r["true_priority"]).lower() for r in pr)
    s["priority"] = {"n": len(pr), "correct": pr_ok, "accuracy": ratio(pr_ok, len(pr))}
    agree = [r for r in rows if r["clf"] == r["ai"]]
    dis = [r for r in rows if r["clf"] != r["ai"]]
    s["agreement"] = {"agreed": len(agree), "rate": ratio(len(agree), n)}
    s["disagreement"] = {
        "n": len(dis),
        "ai_right": sum(r["ai_ok"] for r in dis),
        "classifier_right": sum(r["clf_ok"] for r in dis),
        "both_wrong": sum((not r["ai_ok"]) and (not r["clf_ok"]) for r in dis),
    }
    rv = [r for r in rows if r.get("approved") is not None]
    if rv:
        ap_ = [r for r in rv if r["approved"]]
        na = [r for r in rv if not r["approved"]]
        revs = [r for r in rows if r.get("revisions") is not None]
        s["reviewer"] = {
            "n": len(rv), "approved": len(ap_), "approval_rate": ratio(len(ap_), len(rv)),
            "revised": sum(1 for r in revs if r["revisions"]),
            "revision_rate": ratio(sum(1 for r in revs if r["revisions"]), len(revs)),
            "accuracy_when_approved": ratio(sum(r["ai_ok"] for r in ap_), len(ap_)),
            "accuracy_when_not_approved": ratio(sum(r["ai_ok"] for r in na), len(na)),
            "n_not_approved": len(na),
        }
    lat = [r["latency_ms"] for r in rows if isinstance(r.get("latency_ms"), (int, float))]
    s["latency_ms"] = {"n": len(lat), "avg": round(sum(lat) / len(lat), 1) if lat else None,
                       "p90": percentile(lat, 0.9)}
    lc = [r["llm_calls"] for r in rows if isinstance(r.get("llm_calls"), (int, float))]
    s["avg_llm_calls"] = round(sum(lc) / len(lc), 2) if lc else None
    return s


def print_report(s, dry):
    n = s["evaluated"]
    print("\n" + "=" * 60)
    print("RESULTS (hard tickets)")
    print("=" * 60)
    print("Evaluated: {:d}   Failed: {:d}   (requested {:d})".format(n, s["failed"], s["requested"]))
    print("Classifier queue accuracy: {:d}/{:d}  {}".format(s["classifier_correct"], n, pct(s["classifier_correct"], n)))
    if not dry:
        print("AI team queue accuracy:    {:d}/{:d}  {}".format(s["ai_correct"], n, pct(s["ai_correct"], n)))
        p = s["priority"]
        print("AI priority accuracy:      {:d}/{:d}  {}".format(p["correct"], p["n"], pct(p["correct"], p["n"])))
        ag, d = s["agreement"], s["disagreement"]
        print("AI agreed with classifier: {:d}/{:d}  {}".format(ag["agreed"], n, pct(ag["agreed"], n)))
        print("When they disagreed ({:d}): AI right {:d}, classifier right {:d}, both wrong {:d}".format(
            d["n"], d["ai_right"], d["classifier_right"], d["both_wrong"]))
        if "reviewer" in s:
            r = s["reviewer"]
            print("Reviewer: approval {}, revision rate {}".format(
                pct(r["approved"], r["n"]).strip(), pct(r["revised"], r["n"]).strip()))
            print("  AI accuracy when approved: {}   when not approved: {} (n={:d})".format(
                r["accuracy_when_approved"], r["accuracy_when_not_approved"], r["n_not_approved"]))
        else:
            print("Reviewer: no review data in responses")
        lat = s["latency_ms"]
        print("Latency ms: avg {}, p90 {} (n={:d})   avg llm_calls: {}".format(
            lat["avg"], lat["p90"], lat["n"], s["avg_llm_calls"]))
    print("\nPer true team:")
    print("  {:<30} {:>5} {:>11} {:>11}".format("team", "count", "classifier", "AI"))
    for t, b in s["per_team"].items():
        print("  {:<30} {:5d} {:11d} {:>11}".format(t, b["count"], b["clf_correct"], "-" if dry else b["ai_correct"]))


if __name__ == "__main__":
    main()
