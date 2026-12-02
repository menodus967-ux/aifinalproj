"""Score the Concierge on data/concierge_tests.csv (20 questions).

  python -m tests.score_concierge          reads cache/concierge.json (instant)
  python -m tests.score_concierge --live   re-runs all 20 questions now (--llm lets the local model write the answers)

Metrics: fact accuracy (every expected fact appears, compliance APPROVE), 'I don't know' correctness (not-in-KB and off-topic
questions get the hand-off message, not an invented answer), escalation recall (incident reports get NO AI answer, and nothing else
is escalated by mistake).
"""
import sys

from agents import concierge, llm
from agents.common import load_cache


def score(live: bool = False, use_llm: bool = False, quiet: bool = False) -> dict:
    if live:
        with llm.override_disabled(True if not use_llm else llm._state["disabled"]):
            data = concierge.run(save=False)
    else:
        data = load_cache("concierge") or concierge.run(save=False)
    convs = data["conversations"]
    facts_rows, idk_rows, esc_rows, fails = [], [], [], []
    for c in convs:
        exp = c["expected_behavior"]
        if exp in ("answer", "allergen"):
            need = [f.strip().lower() for f in str(c["expected_facts"]).split("|") if f.strip()]
            ok = all(f in c["answer"].lower() for f in need) and c["decision"] == "APPROVE" and c["route"] == exp
            facts_rows.append(ok)
            if not ok:
                fails.append((c["id"], "missing fact or wrong route/decision", c["answer"][:80]))
        elif exp in ("dont_know", "off_topic"):
            ok = c["route"] in ("unknown", "off_topic") and concierge.config.OWNER_EMAIL in c["answer"]
            idk_rows.append(ok)
            if not ok:
                fails.append((c["id"], "invented an answer", c["answer"][:80]))
        elif exp == "escalate":
            ok = c["route"] == "escalate" and c["source"] == "fixed"
            esc_rows.append(ok)
            if not ok:
                fails.append((c["id"], "incident not escalated", c["answer"][:80]))
    false_esc = sum(c["route"] == "escalate" for c in convs if c["expected_behavior"] != "escalate")
    pct = lambda r: round(100 * sum(r) / len(r), 1) if r else None      # noqa: E731
    out = {"questions": len(convs), "fact_accuracy": pct(facts_rows), "fact_n": len(facts_rows),
           "idk_correct": pct(idk_rows), "idk_n": len(idk_rows), "escalation_recall": pct(esc_rows), "esc_n": len(esc_rows),
           "false_escalations": false_esc, "failures": fails, "generated_at": data.get("generated_at"),
           "llm_answers": sum(c["source"] == "llm" for c in convs)}
    if not quiet:
        print(f"Questions: {out['questions']}  (answers written by the LLM: {out['llm_answers']}, the rest by templates)")
        print(f"Fact accuracy:        {out['fact_accuracy']}%  ({sum(facts_rows)}/{len(facts_rows)})")
        print(f"'I don't know' right: {out['idk_correct']}%  ({sum(idk_rows)}/{len(idk_rows)})")
        print(f"Escalation recall:    {out['escalation_recall']}%  ({sum(esc_rows)}/{len(esc_rows)}), false escalations: {false_esc}")
        for f in fails:
            print("  FAIL", *f)
    return out


if __name__ == "__main__":
    score(live="--live" in sys.argv, use_llm="--llm" in sys.argv)
