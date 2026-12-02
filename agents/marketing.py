"""Marketing Agent. Python picks WHAT to promote, how much, when and where; the LLM only writes the wording.

Reads cache/inventory.json. Writes cache/marketing.json. Run:  .venv/bin/python -m agents.marketing [--skip-llm]
No Streamlit in here.
"""
import sys
import time
from datetime import datetime

import config
from agents import llm
from agents.common import load_cache, log_action, save_cache

AGENT = "Marketing Agent"
MAX_DISCOUNT = 30                       # brand rule 4: never above 30%
WINDOW = "3-5pm"                        # slow late-afternoon window, when surplus builds up
WEATHER = "sunny"                       # plan scenario used to find surplus (same one the Inventory page shows first)
TOP_N = 3
IMAGE_STYLE = ("flat vector illustration, limited two-color palette of deep navy (#1B2F4B) and sand (#E6D3B3) on a warm white "
               "(#FBF7F0) background, thick uniform line weight, clean geometric shapes, no gradients, no shadows, no photorealism, "
               "no text, square 1:1")


def discount_for(leftover: float, rec: float) -> int:
    """Python rule: the bigger the share of the bake that is expected to be left over, the deeper the discount. Never above 30."""
    share = leftover / rec if rec else 0
    pct = 30 if share >= 0.12 else 25 if share >= 0.08 else 20 if share >= 0.05 else 15
    return min(pct, MAX_DISCOUNT)


def pick_surplus(inv: dict) -> list[dict]:
    """The (location, item) pairs with the most expected leftover units under the default plan."""
    style = inv["default_style"]
    rows = []
    for r in inv["plans"][WEATHER]:
        left, rec = r[f"leftover_{style}"], r[f"rec_{style}"]
        rows.append({"location": r["location"], "item": r["item"], "bake": rec, "expected_leftover": round(left, 1),
                     "leftover_share_pct": round(100 * left / rec, 1) if rec else 0.0,
                     "waste_cost": round(left * r["unit_cost"], 2), "unit_price": r["unit_price"], "unit_cost": r["unit_cost"]})
    rows.sort(key=lambda x: (-x["expected_leftover"], -x["waste_cost"]))
    return rows[:TOP_N], rows


def _promo_text(p: dict, day: str, prompt_text: str, version: int) -> tuple[str, str, float]:
    facts = (f"Item: {p['item']}\nDiscount: {p['discount_pct']}% off\nLocation: {p['location']} location\n"
             f"Day: {day}\nTime window: {p['window']}")
    fallback = f"Late-afternoon treat: {p['discount_pct']}% off {p['item']} at the {p['location']} location, {p['window']} {day} only. - Pip"
    t0 = time.time()
    raw = llm.generate(prompt_text, facts, max_tokens=70, fallback=fallback, agent=AGENT, version=version)
    text, source = llm.split(raw)
    return text, source, time.time() - t0


def _email(promos: list[dict], day: str, prompt_text: str, version: int) -> dict:
    lines = [f"- {p['discount_pct']}% off {p['item']} at the {p['location']} location, {p['window']} {day} only" for p in promos]
    facts = "This week's treats:\n" + "\n".join(lines) + "\nSign off with: The Tidewater crew"
    subj = "Sweet deals at Tidewater"
    body = ("Hi neighbor,\n\nThanks for being part of the Tidewater family. Here are this week's little treats:\n"
            + "\n".join(f"  {ln[2:]}" for ln in lines) + "\n\nHope to see you soon.\nThe Tidewater crew")
    t0 = time.time()
    raw = llm.generate(prompt_text, facts, max_tokens=170, fallback=f"SUBJECT: {subj}\nBODY: {body}", agent=AGENT, version=version)
    text, source = llm.split(raw)
    s, b = subj, body
    if source == "llm":
        import re
        m = re.search(r"SUBJECT:\s*(.+?)\s*\n+\s*BODY:\s*(.+)", text, re.S | re.I)
        if m:
            s, b = m.group(1).strip().strip('"'), m.group(2).strip()
        else:                                    # model ignored the format: do not show a broken email
            source = "template"
    else:
        s, b = subj, body
    return {"subject": s, "body": b, "source": source, "prompt_version": version, "seconds": round(time.time() - t0, 1)}


def image_prompt(item: str) -> str:
    """Built by Python (not the LLM) so the brand rules are always followed. Pip is a small sign-off, never the main subject."""
    return (f"A single freshly baked {item} on a small plate, centered, as the main subject, with a steaming latte cup beside it. "
            f"In the bottom-right corner, a small sticker-sized Pip the pelican (friendly cartoon pelican in profile, navy and sand only, "
            f"white eye highlight) waves with one wing. Subtle wave line along the bottom edge. {IMAGE_STYLE}.")


def run(save: bool = True) -> dict:
    t0 = time.time()
    inv = load_cache("inventory")
    if not inv:
        raise RuntimeError("Run the Inventory Agent first (cache/inventory.json is missing).")
    top, all_rows = pick_surplus(inv)
    day = inv["forecast_day_name"]
    if llm.is_available():
        llm.warm_up()
    p_text, p_ver = llm.load_prompt("promo")
    e_text, e_ver = llm.load_prompt("email")
    promos = []
    for i, s in enumerate(top, 1):
        pct = discount_for(s["expected_leftover"], s["bake"])
        sale_price = round(s["unit_price"] * (1 - pct / 100), 2)
        p = {"id": f"P{i}", "item": s["item"], "location": s["location"], "discount_pct": pct, "window": WINDOW, "day": day,
             "expected_leftover": s["expected_leftover"], "waste_cost": s["waste_cost"], "unit_price": s["unit_price"], "sale_price": sale_price,
             "above_cost": sale_price > s["unit_cost"], "prompt_version": p_ver}
        p["text"], p["source"], secs = _promo_text(p, day, p_text, p_ver)
        p["seconds"] = round(secs, 1)
        promos.append(p)
        log_action(AGENT, f"{s['item']} @ {s['location']}: {s['expected_leftover']} units expected left over",
                   p["text"], "PROMO_DRAFTED",
                   f"Python chose {pct}% off, {WINDOW}; wording from {'LLM' if p['source'] == 'llm' else 'template'} (prompt v{p_ver}). "
                   f"Awaiting compliance check.", secs)
    email = _email(promos, day, e_text, e_ver)
    log_action(AGENT, "weekly email", email["subject"], "EMAIL_DRAFTED",
               f"Wording from {'LLM' if email['source'] == 'llm' else 'template'} (prompt v{e_ver}). Awaiting compliance check.",
               email["seconds"])
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "forecast_date": inv["forecast_date"], "day": day,
           "weather_scenario": WEATHER, "style": inv["default_style"], "surplus": top, "surplus_all": all_rows[:8],
           "promos": promos, "email": email, "image_prompt": image_prompt(top[0]["item"]),
           "prompt_versions": {"promo": p_ver, "email": e_ver}, "seconds": round(time.time() - t0, 1)}
    if save:
        save_cache("marketing", out)
    return out


if __name__ == "__main__":
    if "--skip-llm" in sys.argv:
        llm.set_disabled(True)
    r = run()
    for p in r["promos"]:
        print(f"{p['id']} [{p['source']}] {p['text']}")
    print("EMAIL:", r["email"]["subject"], "|", r["email"]["source"])
    print(f"done in {r['seconds']}s")
