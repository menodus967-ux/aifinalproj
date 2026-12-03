"""Score Ask Tidewater on data/ask_tests.csv (25 questions): routing accuracy and answer accuracy.

  python -m tests.score_ask           reads cache/ask.json (instant; made by run_all.py)
  python -m tests.score_ask --live    answers all 25 now with the local AI off (rules + Python only)
  python -m tests.score_ask --live --llm   same, with the local AI phrasing the answers (run on the Pi)

Answer accuracy: every expected fact must appear. Numbers are compared as numbers ("$17,586" = "17,586 dollars"); words
(case-insensitive) must appear as written. Expected sales numbers were computed separately with pandas when the test set was
written. Review numbers ("=reviews...") are read from cache/reviews.json at scoring time, because they depend on the
sentiment model that ran on your machine. Every answer must also pass the Compliance Agent (incidents count as correct
only when they are escalated with the fixed text).
"""
import re
import sys

import pandas as pd

from agents import ask, llm
from agents.common import load_cache
from agents.manager import numbers_in


def _expected(fact: str) -> str:
    if not fact.startswith("="):
        return fact
    rev = pd.DataFrame((load_cache("reviews") or {}).get("reviews", []))
    if fact == "=reviews.negative":
        return str(int((rev.sentiment == "negative").sum()))
    if fact == "=reviews.top_complaint":
        return rev[rev.sentiment == "negative"].explode("themes").themes.dropna().value_counts().index[0]
    if fact.startswith("=reviews.theme."):
        th = fact.split(".", 2)[2]
        return str(int(rev.explode("themes").themes.eq(th).sum()))
    raise ValueError(fact)


def fact_ok(fact: str, answer: str) -> bool:
    want_nums = numbers_in(re.sub(r"[^\d.,$% ]", " ", fact)) if re.search(r"\d", fact) else []
    have = {round(v, 2) for v in numbers_in(answer)}
    if any(round(v, 2) not in have for v in want_nums):
        return False
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z-]+", fact) if len(w) >= 3]
    return all(w.lower() in answer.lower() for w in words)


def score(live: bool = False, use_llm: bool = False, quiet: bool = False) -> dict:
    if live:
        with llm.override_disabled(not use_llm):
            data = ask.run(save=False)
    else:
        data = load_cache("ask") or ask.run(save=False)
    rows = []
    for c in data["conversations"]:
        facts = [_expected(f.strip()) for f in str(c["expected_facts"]).split("|") if f.strip()]
        route_ok = c["route"] == c["expected_route"]
        ans_ok = route_ok and all(fact_ok(f, c["answer"]) for f in facts) and (
            c["compliance"]["decision"] == "APPROVE" or (c["expected_route"] == "incident" and c["compliance"]["decision"] == "ESCALATE"))
        rows.append({"id": c["id"], "question": c["question"], "expected_route": c["expected_route"], "route": c["route"],
                     "route_ok": route_ok, "answer_ok": ans_ok, "expected": " | ".join(facts), "answer": c["answer"],
                     "source": c["source"]})
    df = pd.DataFrame(rows)
    by = df.groupby("expected_route").answer_ok.agg(["sum", "count"])
    out = {"n": len(df), "route_accuracy": round(100 * df.route_ok.mean(), 1), "answer_accuracy": round(100 * df.answer_ok.mean(), 1),
           "by_route": {k: f"{int(v['sum'])}/{int(v['count'])}" for k, v in by.iterrows()},
           "ai_answers": int((df.source == "llm").sum()), "failures": df[~df.answer_ok].to_dict("records"), "rows": rows,
           "generated_at": data.get("generated_at")}
    if not quiet:
        print(f"Questions: {out['n']} (answers phrased by the local AI: {out['ai_answers']})")
        print(f"Routing accuracy: {out['route_accuracy']}%   Answer accuracy: {out['answer_accuracy']}%")
        print("By type:", out["by_route"])
        for f in out["failures"]:
            print(f"  FAIL {f['id']} [{f['route']} vs {f['expected_route']}] expected '{f['expected']}': {f['answer'][:100]}")
    return out


if __name__ == "__main__":
    score(live="--live" in sys.argv, use_llm="--llm" in sys.argv)
