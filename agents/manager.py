"""Manager Agent: the morning briefing.

Python builds a dict of FACTS (every number comes from the other agents' caches or the sales data). The LLM only turns those
facts into ~120 words of friendly prose. Python then CHECKS that every number in the prose appears in the facts; if one does
not (the model invented or re-rounded it), the prose is thrown away and a template is used. The check result is stored and shown.
No Streamlit in here.   Run:  .venv/bin/python -m agents.manager [--skip-llm]
"""
import re
import sys
import time
from datetime import datetime

import pandas as pd

from agents import llm
from agents.common import load_cache, log_action, save_cache

AGENT = "Manager Agent"
NUM_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                                         "sixteen seventeen eighteen nineteen twenty".split())}
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> list[float]:
    """Every number in the text as a float. '$1,234.50' -> 1234.5, 'three' -> 3."""
    vals = [float(m.replace(",", "")) for m in NUM_RE.findall(text)]
    for w in re.findall(r"\b[a-z]+\b", text.lower()):
        if w in NUM_WORDS:
            vals.append(float(NUM_WORDS[w]))
    return vals


def check_numbers(narrative: str, facts_text: str) -> dict:
    """Anti-hallucination check. Passes only if every number in the narrative also appears in the facts."""
    allowed = {round(v, 2) for v in numbers_in(facts_text)}
    found = numbers_in(narrative)
    bad = sorted({v for v in found if round(v, 2) not in allowed})
    words = len(narrative.split())
    return {"passed": not bad and words <= 190, "numbers_found": len(found), "unmatched": bad, "words": words,
            "message": ("All %d numbers in the briefing appear in the facts." % len(found)) if not bad and words <= 190 else
                       (f"Numbers not in the facts: {bad}. Template used instead." if bad else f"Too long ({words} words). Template used instead.")}


def money(x: float) -> str:
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def build_facts(sales: pd.DataFrame | None = None) -> dict:
    if sales is None:
        from tidecrew.data import load_sales
        sales = load_sales()
    inv, rev = load_cache("inventory") or {}, load_cache("reviews") or {}
    mk, comp, rep = load_cache("marketing") or {}, load_cache("compliance") or {}, load_cache("replies") or {}
    con, esc = load_cache("concierge") or {}, load_cache("escalations") or {}
    appr = load_cache("approvals") or {}
    f: dict = {}
    last = sales.date.max()
    day = sales[(sales.date == last) & sales.is_food]
    f["waste_day"] = f"{last:%A, %b %d}".replace(" 0", " ")
    f["waste_cost"] = round(float(day.waste_cost.sum()), 2)
    f["waste_units"] = int(day.units_wasted.sum())
    if inv:
        style = inv["default_style"]
        plan = inv["plans"]["sunny"]
        f["plan_day"] = inv["forecast_day_name"]
        f["plan_style"] = style
        f["plan_units"] = int(sum(r[f"rec_{style}"] for r in plan))
        ch = sorted(plan, key=lambda r: -abs(r[f"rec_{style}"] - r["owner_last_week"]))[:3]
        f["highlights"] = [{"item": r["item"], "location": r["location"], "bake": int(r[f"rec_{style}"]),
                            "last_week": int(r["owner_last_week"])} for r in ch]
        bt = inv["backtest"]["styles"][style]
        days = inv["backtest"]["days"]
        f["saving_estimated"] = round(bt["weather_known/estimated"]["overall"]["waste_cost_saved"] / days, 2)
        f["saving_worst"] = round(bt["weather_known/worst_case"]["overall"]["waste_cost_saved"] / days, 2)
    if rev:
        rows = rev["reviews"]
        f["reviews_total"] = len(rows)
        for s in ("positive", "neutral", "negative"):
            f[f"reviews_{s}"] = sum(r["sentiment"] == s for r in rows)
        f["urgent"] = [{"id": r["id"], "date": r["date"], "source": r["source"], "reasons": r["urgent_reasons"]} for r in rows if r["urgent"]]
        f["urgent_count"] = len(f["urgent"])
    results = comp.get("results", [])
    owner_kinds = [r for r in results if r["kind"] in ("promo", "email", "reply")]
    f["promos_approved"] = sum(r["kind"] == "promo" and r["decision"] == "APPROVE" and r["id"] in appr for r in results)
    f["awaiting_owner"] = sum(r["decision"] == "APPROVE" and r["id"] not in appr for r in owner_kinds)
    f["awaiting_promos"] = sum(r["kind"] == "promo" and r["decision"] == "APPROVE" and r["id"] not in appr for r in results)
    f["blocked"] = sum(r["decision"] in ("REJECT", "ESCALATE") for r in owner_kinds)
    f["concierge_escalations"] = int(con.get("escalations", 0)) + len(esc.get("items", []))
    f["promo_count"] = len(mk.get("promos", []))
    return f


def facts_text(f: dict) -> str:
    """The exact text the LLM sees. The number check uses this same text, so 'in the facts' means 'in this text'."""
    L = [f"Yesterday ({f['waste_day']}) the food waste cost ${f['waste_cost']:.2f} ({f['waste_units']} units)."]
    if "plan_day" in f:
        L.append(f"Bake plan for {f['plan_day']}: {f['plan_units']} food items in total, {f['plan_style']} style.")
        for h in f["highlights"]:
            L.append(f"Plan highlight: {h['item']} at {h['location']}: bake {h['bake']} (last week {h['last_week']}).")
        L.append(f"Estimated waste saving from the plan: ${f['saving_estimated']:.2f} per day (worst case {money(f['saving_worst'])} per day).")
    if "reviews_total" in f:
        L.append(f"Reviews: {f['reviews_total']} new, {f['reviews_positive']} positive, {f['reviews_neutral']} neutral, {f['reviews_negative']} negative.")
        if f["urgent_count"]:
            L.append(f"URGENT: {f['urgent_count']} reviews report possible food-safety or allergen incidents and need the owner first.")
        else:
            L.append("No urgent reviews.")
    L.append(f"Promos: {f['promo_count']} drafted, {f['promos_approved']} approved by the owner, {f['awaiting_promos']} waiting for owner approval.")
    L.append(f"Drafts waiting for the owner's approval: {f['awaiting_owner']}. Drafts blocked by compliance: {f['blocked']}.")
    if f["concierge_escalations"]:
        L.append(f"The chat helper passed {f['concierge_escalations']} incident reports to the owner.")
    return "\n".join(L)


def template_narrative(f: dict) -> str:
    parts = []
    if f.get("urgent_count"):
        parts.append(f"First, {f['urgent_count']} reviews describe possible food-safety or allergen incidents. Please read them yourself before anything else.")
    parts.append(f"Yesterday's food waste cost ${f['waste_cost']:.2f} ({f['waste_units']} units).")
    if "plan_day" in f:
        h = f["highlights"][0]
        parts.append(f"The {f['plan_day']} bake plan totals {f['plan_units']} items; the biggest change is {h['item']} at {h['location']}: "
                     f"bake {h['bake']} instead of last week's {h['last_week']}. The plan is estimated to save ${f['saving_estimated']:.2f} a day "
                     f"({money(f['saving_worst'])} in the worst case).")
    if "reviews_total" in f:
        parts.append(f"You have {f['reviews_total']} new reviews: {f['reviews_positive']} positive, {f['reviews_neutral']} neutral and {f['reviews_negative']} negative.")
    parts.append(f"{f['awaiting_owner']} drafts are waiting for your approval and {f['blocked']} were blocked by compliance.")
    return " ".join(parts)


def run(sales: pd.DataFrame | None = None, save: bool = True) -> dict:
    t0 = time.time()
    f = build_facts(sales)
    ftxt = facts_text(f)
    prompt, ver = llm.load_prompt("briefing")
    if llm.is_available():
        llm.warm_up()
    tmpl = template_narrative(f)
    raw = llm.generate(prompt, "FACTS:\n" + ftxt, max_tokens=230, fallback=tmpl, agent=AGENT, version=ver)
    text, source = llm.split(raw)
    check = check_numbers(text, ftxt)
    note = ""
    if source == "llm" and not check["passed"]:
        note = check["message"]
        text, source = tmpl, "template"
        check = {**check_numbers(tmpl, ftxt), "message": note}
    elif source == "template":
        check = {**check_numbers(text, ftxt), "message": "Template text: built by Python from the facts. " + check["message"]}
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "facts": f, "facts_text": ftxt, "narrative": text,
           "source": source, "number_check": check, "prompt_version": ver, "seconds": round(time.time() - t0, 1)}
    log_action(AGENT, "morning briefing", text[:200], "BRIEFING_WRITTEN",
               f"{'LLM' if source == 'llm' else 'Template'} wording (prompt v{ver}). Number check: {check['message']}", time.time() - t0)
    if save:
        save_cache("manager", out)
    return out


if __name__ == "__main__":
    if "--skip-llm" in sys.argv:
        llm.set_disabled(True)
    r = run()
    print(r["narrative"], "\n", r["source"], r["number_check"])
