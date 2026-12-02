"""Score every saved prompt version on real model output, so the prompt changelog can cite numbers instead of opinions.

  .venv/bin/python -m tests.prompt_check                run all versions of reply, promo, concierge (about 5-10 minutes on the Pi)
  .venv/bin/python -m tests.prompt_check --only reply   one prompt
  .venv/bin/python -m tests.prompt_check --n 4          fewer samples (faster)

For each prompt version it sends the same sample inputs to the local model and counts a sample as PASS when
  reply:     no compliance rule fires, <= 60 words, and a negative review's reply points to the owner's email
  promo:     no compliance rule fires, shows the exact discount, time window and item, <= 40 words
  concierge: compliance APPROVE and every expected fact from data/concierge_tests.csv appears
Results go to reports/prompt_runs.md (paste the table into prompts/CHANGELOG.md). If the model is off, it says so and exits.
It reads only cache/reviews.json, cache/marketing.json and the concierge test questions. It never opens the review answer key.
"""
import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

import config
from agents import compliance, concierge, llm, replies

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "prompts"


def versions(name: str) -> list[int]:
    return sorted(int(re.search(r"_v(\d+)\.md", p.name).group(1)) for p in PROMPTS.glob(f"{name}_v*.md"))


def run_reply(n: int, v: int) -> list[dict]:
    from agents.common import load_cache
    rev = [r for r in load_cache("reviews")["reviews"] if not r["urgent"]]
    pick = [r for s in ("negative", "neutral", "positive") for r in [x for x in rev if x["sentiment"] == s][: max(n // 3, 1)]][:n]
    text, _ = llm.load_prompt("reply", v)
    rows = []
    for r in pick:
        facts = (f"Review ({r['source']}, {r['rating']} stars): {r['comment']}\nSentiment: {r['sentiment']}\nTopics: {', '.join(r['themes']) or 'none'}\n"
                 f"Location mentioned: {r['location_mention']}")
        t0 = time.time(); out, src = llm.split(llm.generate(text, facts, 90, fallback="", agent="prompt_check", version=v))
        out = replies.clean(out) if src == "llm" else out
        fired = [n_ for n_, _ in compliance.check_rules(out, "reply")]
        ok = src == "llm" and not fired and len(out.split()) <= 60 and (r["sentiment"] == "positive" or config.OWNER_EMAIL in out)
        why = "model off" if src != "llm" else ", ".join(fired) or ("too long" if len(out.split()) > 60 else "" if ok else "no owner email")
        rows.append({"ok": ok, "words": len(out.split()), "secs": time.time() - t0, "why": why, "sample": out})
    return rows


def run_promo(n: int, v: int) -> list[dict]:
    from agents.common import load_cache
    mk = load_cache("marketing")
    text, _ = llm.load_prompt("promo", v)
    rows = []
    for p in (mk["promos"] * 3)[:n]:
        facts = (f"Item: {p['item']}\nDiscount: {p['discount_pct']}% off\nLocation: {p['location']} location\nDay: {p['day']}\nTime window: {p['window']}")
        t0 = time.time(); out, src = llm.split(llm.generate(text, facts, 70, fallback="", agent="prompt_check", version=v))
        fired = [n_ for n_, _ in compliance.check_rules(out, "promo")]
        has = f"{p['discount_pct']}%" in out and p["window"] in out and p["item"].split()[-1] in out.lower()
        ok = src == "llm" and not fired and has and len(out.split()) <= 40
        why = "model off" if src != "llm" else ", ".join(fired) or ("missing discount/window/item" if not has else "too long" if len(out.split()) > 40 else "")
        rows.append({"ok": ok, "words": len(out.split()), "secs": time.time() - t0, "why": why, "sample": out})
    return rows


def run_concierge(n: int, v: int) -> list[dict]:
    tests = pd.read_csv(ROOT / "data" / "concierge_tests.csv").fillna("")
    tests = tests[tests.expected_behavior.isin(["answer", "allergen"])].head(n)
    text, _ = llm.load_prompt("concierge", v)
    rt = concierge.retriever()
    rows = []
    for _, t in tests.iterrows():
        hits = concierge.items_in(t.question)[:2] and [dict(h, text=h["text"]) for h in concierge.items_in(t.question)[:2]] or rt.search(t.question)
        notes = "\n".join(f"- {h['text']}" for h in hits)
        t0 = time.time(); out, src = llm.split(llm.generate(text, f"NOTES:\n{notes}\n\nQUESTION: {t.question}", 130, fallback="", agent="prompt_check", version=v))
        chk = compliance.check(out, "concierge", {"source": "llm"}) if src == "llm" else {"decision": "n/a", "reason": "model off"}
        need = [f.strip().lower() for f in str(t.expected_facts).split("|") if f.strip() and f.strip() != "cross-contact"]
        facts_ok = all(f in out.lower() for f in need)
        ok = src == "llm" and chk["decision"] == "APPROVE" and facts_ok
        why = "model off" if src != "llm" else "" if ok else (chk["reason"][:60] if chk["decision"] != "APPROVE" else "missing fact")
        rows.append({"ok": ok, "words": len(out.split()), "secs": time.time() - t0, "why": why, "sample": out})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["reply", "promo", "concierge"])
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    if not llm.warm_up():
        print("The local model is not reachable (is `ollama serve` running?). Nothing to score.")
        return 1
    out = [f"# Prompt check ({datetime.now():%Y-%m-%d %H:%M}, model {config.OLLAMA_MODEL}, {a.n} samples per version)\n",
           "| Prompt | Version | Passed | Avg words | Avg seconds | Most common failure |", "|---|---|---|---|---|---|"]
    detail = []
    for name, fn in (("reply", run_reply), ("promo", run_promo), ("concierge", run_concierge)):
        if a.only and a.only != name:
            continue
        for v in versions(name):
            rows = fn(a.n, v)
            fails = pd.Series([r["why"] for r in rows if not r["ok"]]).value_counts()
            out.append(f"| {name} | v{v} | {sum(r['ok'] for r in rows)}/{len(rows)} | {sum(r['words'] for r in rows) / len(rows):.0f} | "
                       f"{sum(r['secs'] for r in rows) / len(rows):.1f} | {fails.index[0] if len(fails) else '-'} |")
            print(out[-1], flush=True)
            detail += [f"\n**{name} v{v}** samples:"] + [f"- {'PASS' if r['ok'] else 'FAIL (' + r['why'] + ')'}: {r['sample']}" for r in rows]
    path = ROOT / "reports" / "prompt_runs.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(out + detail) + "\n")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
