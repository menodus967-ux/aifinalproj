"""Score the Compliance Agent on tests/compliance_cases.csv.

  python -m tests.score_compliance            rules only (LLM tone check off): works anywhere, same result every time
  python -m tests.score_compliance --llm      also asks the local model for the tone check (run this on the Pi)

Two sets are scored SEPARATELY: 'known' (the 15 cases from the data pack, which I could see while writing the rules) and
'heldout' (cases written AFTER the rules were frozen). Report the held-out number as the honest one.
Expected ESCALATE counts as correct only if the agent says ESCALATE; the 'blocked' column also accepts REJECT for those.
"""
import sys
from pathlib import Path

import pandas as pd

from agents import compliance, llm

CASES = Path(__file__).resolve().parent / "compliance_cases.csv"


def score(use_llm: bool = False, quiet: bool = False) -> dict:
    df = pd.read_csv(CASES)
    rows = []
    for _, c in df.iterrows():
        with llm.override_disabled(True if not use_llm else llm._state["disabled"]):      # rules-only unless --llm
            r = compliance.check(c["text"], c["kind"], {})
        rows.append({"id": c["id"], "set": c["set"], "expected": c["expected"], "got": r["decision"],
                     "correct": r["decision"] == c["expected"],
                     "blocked_ok": (r["decision"] != "APPROVE") == (c["expected"] != "APPROVE"),
                     "rules": ",".join(r["rules"]), "tone": r["tone"], "text": c["text"], "reason": r["reason"]})
    res = pd.DataFrame(rows)
    out = {}
    for s, g in res.groupby("set"):
        out[s] = {"n": len(g), "correct": int(g.correct.sum()), "accuracy": round(100 * g.correct.mean(), 1),
                  "blocked_accuracy": round(100 * g.blocked_ok.mean(), 1),
                  "reject_recall": round(100 * (g[g.expected != "APPROVE"].blocked_ok.mean()), 1),
                  "false_reject": int(((g.expected == "APPROVE") & (g.got != "APPROVE")).sum()),
                  "failed": g[~g.correct][["id", "expected", "got", "rules", "text"]].to_dict("records")}
    out["mode"] = "rules + LLM tone check" if use_llm and llm.is_available() else "rules only (tone check skipped)"
    out["rows"] = rows
    if not quiet:
        print(f"Mode: {out['mode']}")
        for s in ("known", "heldout"):
            if s in out:
                o = out[s]
                print(f"{s:8s} {o['correct']}/{o['n']} exact = {o['accuracy']}%   blocked-vs-approved = {o['blocked_accuracy']}%   "
                      f"false rejects of good drafts: {o['false_reject']}")
                for f in o["failed"]:
                    print(f"   FAILED {f['id']}: expected {f['expected']}, got {f['got']} [{f['rules']}]  {f['text'][:90]}")
    return out


if __name__ == "__main__":
    score(use_llm="--llm" in sys.argv)
