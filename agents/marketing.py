"""Marketing Agent. The owner picks a GOAL; Python picks the items, days, locations and discount (max 30%) from the data;
the local LLM only writes the words. Every piece of text is checked by the Compliance Agent before the owner sees it.

Goals: surplus (Move surplus items), slow_days (Boost slow days), seasonal (Holiday / seasonal), catering (Grow catering).
Output per goal: offers, a 1-week plan (day, channel, item, offer, message), 3 social posts, 1 email. Posters are made separately
(agents/posters.py) only when the owner clicks "Create poster".
Reads sales_data.csv, cache/inventory.json, cache/issues.json. Writes cache/marketing.json.
Run:  .venv/bin/python -m agents.marketing [--goal surplus|slow_days|seasonal|catering|all] [--skip-llm]
No Streamlit in here.
"""
import re
import sys
import time
from datetime import datetime, timedelta

import pandas as pd

import config
from agents import compliance, llm
from agents.common import load_cache, log_action, save_cache
from agents.issues import plural

AGENT = "Marketing Agent"
MAX_DISCOUNT = 30                       # brand rule: never above 30%
GOALS = {"surplus": "Move surplus items", "slow_days": "Boost slow days", "seasonal": "Holiday / seasonal", "catering": "Grow catering"}
WEEK = [config.DEMO_DATE + timedelta(days=k) for k in range(1, 8)]          # the 7 days after "today": Mon Nov 30 - Sun Dec 6
CHANNELS = ["Instagram post", "In-store sign", "Facebook post", "Email", "Instagram story", "Google post", "In-store sign"]
DOW = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
IMAGE_STYLE = ("flat vector illustration, limited palette of deep navy (#1B2F4B), sand (#E6D3B3) and warm white (#FBF7F0), "
               "clean geometric shapes, no gradients, no photorealism")


def discount_for(leftover: float, rec: float) -> int:
    """The bigger the share of the bake expected to be left over, the deeper the discount. Never above 30."""
    share = leftover / rec if rec else 0
    pct = 30 if share >= 0.12 else 25 if share >= 0.08 else 20 if share >= 0.05 else 15
    return min(pct, MAX_DISCOUNT)


def _days_text(days: list[str]) -> str:
    short = [d[:3] for d in days]
    return short[0] if len(short) == 1 else ", ".join(short[:-1]) + " & " + short[-1]


def _recent(sales: pd.DataFrame, days: int = 56) -> pd.DataFrame:
    end = pd.Timestamp(config.YESTERDAY)
    return sales[(sales.date > end - timedelta(days=days)) & (sales.date <= end)]


# ------------------------------------------------------------------------------------------------ Python picks the offers
def offers_for(goal: str, sales: pd.DataFrame) -> list[dict]:
    w = _recent(sales).assign(dow=lambda x: x.date.dt.day_name())
    food = w[w.is_food]
    out = []
    if goal == "surplus":
        g = food.groupby(["location", "item"]).agg(left=("units_wasted", "mean"), bake=("units_produced", "mean"),
                                                   price=("unit_price", "first")).sort_values("left", ascending=False)
        g = g[~g.index.get_level_values("item").duplicated()].head(2)          # two different items
        for (loc, item), r in g.iterrows():
            by_day = food[(food.location == loc) & (food.item == item)].groupby("dow").units_wasted.mean().sort_values(ascending=False)
            days = sorted(by_day.index[:3], key=DOW.index)
            pct = discount_for(r.left, r.bake)
            out.append({"item": item, "location": loc, "discount_pct": pct, "days": days, "window": "3-5pm",
                        "offer": f"{pct}% off {plural(item)}", "price": float(r.price),
                        "why": f"{loc} throws away about {r.left:.0f} {plural(item)} a day; the most on {', '.join(days)}."})
    elif goal == "slow_days":
        iss = [i for i in (load_cache("issues") or {}).get("issues", []) if i["type"] == "slow_day" and i["data"].get("days")]
        for i in iss[:2]:
            loc, days = i["data"]["location"], i["data"]["days"][:3]
            top = food[(food.location == loc) & food.dow.isin(days)].groupby("item").units_sold.sum().idxmax()
            out.append({"item": top, "location": loc, "discount_pct": 15, "days": days, "window": "7-11am",
                        "offer": f"15% off {plural(top)} with any coffee", "price": float(food[food.item == top].unit_price.iloc[0]),
                        "why": f"{', '.join(days)} are the slowest days at {loc}; {plural(top)} are what sells best on those days."})
    elif goal == "seasonal":
        f = sales[sales.is_food]
        lift = f.groupby(["item", "is_holiday"]).units_sold.mean().unstack()
        lift = (lift[1] / lift[0] - 1).sort_values(ascending=False).head(2)
        for item, l in lift.items():
            out.append({"item": item, "location": "both locations", "discount_pct": 10, "days": ["Friday", "Saturday", "Sunday"],
                        "window": "7am-noon", "offer": f"10% off {plural(item)} for holiday gatherings",
                        "price": float(f[f.item == item].unit_price.iloc[0]),
                        "why": f"On past holidays we sold {100 * l:.0f}% more {plural(item)} than on normal days."})
    elif goal == "catering":
        rev = food[food.item.isin(["croissant", "blueberry muffin", "cinnamon roll", "cookie", "turkey sandwich"])]
        top = rev.groupby("item").revenue.sum().sort_values(ascending=False).head(2)
        for item in top.index:
            out.append({"item": item, "location": "Downtown", "discount_pct": 10, "days": ["Monday", "Tuesday", "Wednesday", "Thursday"],
                        "window": "pickup 7am-2pm", "offer": f"10% off catering trays of 24 or more {plural(item)}",
                        "price": float(food[food.item == item].unit_price.iloc[0]),
                        "why": f"{plural(item).capitalize()} are a top seller for office mornings; catering needs 48 hours notice."})
    for o in out:
        assert o["discount_pct"] <= MAX_DISCOUNT
        o["days_text"] = _days_text(o["days"])
    return out


def _week_rows(offers: list[dict]) -> list[dict]:
    rows = []
    for k, (day, ch) in enumerate(zip(WEEK, CHANNELS)):
        o = offers[k % len(offers)]
        rows.append({"date": day.isoformat(), "day": config.day_label(day), "channel": ch, "item": o["item"], "offer": o["offer"],
                     "location": o["location"], "when": f"{o['days_text']}, {o['window']}", "offer_index": k % len(offers)})
    return rows


# ------------------------------------------------------------------------------------------------ the LLM writes the words
def _fallback_message(r: dict) -> str:
    where = "both locations" if r["location"] == "both locations" else f"our {r['location']} café"
    return f"{r['offer'].capitalize()} at {where}, {r['when']}. See you soon! - Pip"


def _fallback_post(o: dict, n: int) -> str:
    where = "both our cafés" if o["location"] == "both locations" else f"our {o['location']} café"
    lines = [f"Little treat alert: {o['offer']} at {where}, {o['days_text']} {o['window']}. Come say hi! - Pip #StPete #Tidewater",
             f"Fresh from the oven at {where}: {o['offer']}, {o['days_text']} {o['window']}. Bring a friend. - Pip",
             f"This week at {where}: {o['offer']} ({o['days_text']}, {o['window']}). We'll have the coffee ready. - Pip"]
    return lines[n % 3]


def _write(kind: str, facts: str, fallback: str, max_tokens: int) -> tuple[str, str, int]:
    prompt, ver = llm.load_prompt(kind)
    text, source = llm.split(llm.generate(prompt, facts, max_tokens=max_tokens, fallback=fallback, agent=AGENT, version=ver))
    return text.strip().strip('"'), source, ver


def _checked(text: str, kind: str, source: str, fallback: str) -> tuple[str, str, dict]:
    """Compliance first. If the LLM's text fails, use the Python fallback (which is written to pass) and check that too."""
    chk = compliance.check(text, kind, {"source": source})
    if chk["decision"] != "APPROVE" and source == "llm":
        text, source = fallback, "template"
        chk = compliance.check(text, kind, {"source": "template"})
    return text, source, chk


def plan_for(goal: str, sales: pd.DataFrame | None = None) -> dict:
    if sales is None:
        from tidecrew.data import load_sales
        sales = load_sales()
    t0 = time.time()
    offers = offers_for(goal, sales)
    if not offers:
        return {"goal": goal, "goal_name": GOALS[goal], "offers": [], "rows": [], "posts": [], "email": None}
    rows = _week_rows(offers)
    for n, r in enumerate(rows, 1):
        fb = _fallback_message(r)
        facts = (f"Item: {r['item']}\nOffer: {r['offer']}\nLocation: {r['location']}\nWhen: {r['when']}\nChannel: {r['channel']}")
        text, source, ver = _write("promo", facts, fb, 70)
        r["message"], r["source"], r["check"] = _checked(text, "promo", source, fb)
        r["id"], r["prompt_version"] = f"mk:{goal}:plan:{n}", ver
    posts = []
    for n in range(3):
        o = offers[n % len(offers)]
        fb = _fallback_post(o, n)
        facts = (f"Item: {o['item']}\nOffer: {o['offer']}\nLocation: {o['location']}\nDays: {o['days_text']}\nTime window: {o['window']}\n"
                 f"Platform: {['Instagram', 'Facebook', 'Google'][n]}")
        text, source, ver = _write("social", facts, fb, 110)
        text, source, chk = _checked(text, "promo", source, fb)
        posts.append({"id": f"mk:{goal}:post:{n + 1}", "platform": ["Instagram", "Facebook", "Google"][n], "text": text, "source": source,
                      "check": chk, "prompt_version": ver, "offer_index": n % len(offers)})
    lines = [f"- {o['offer']} at {'both locations' if o['location'] == 'both locations' else 'our ' + o['location'] + ' café'}, "
             f"{o['days_text']} {o['window']}" for o in offers]
    subj = {"surplus": "Afternoon treats this week", "slow_days": "A little something for your weekday",
            "seasonal": "Holiday treats at Tidewater", "catering": "Let us cater your next meeting"}[goal]
    body = ("Hi neighbor,\n\nHere is what's happening at Tidewater this week:\n" + "\n".join(lines)
            + ("\n\nCatering orders need 48 hours notice. Just reply to this email." if goal == "catering" else "")
            + "\n\nHope to see you soon.\nThe Tidewater crew")
    fb = f"SUBJECT: {subj}\nBODY: {body}"
    raw, source, ver = _write("email", "This week's offers:\n" + "\n".join(lines) + "\nSign off with: The Tidewater crew", fb, 200)
    m = re.search(r"SUBJECT:\s*(.+?)\s*\n+\s*BODY:\s*(.+)", raw, re.S | re.I) if source == "llm" else None
    s_, b_ = (m.group(1).strip().strip('"'), m.group(2).strip()) if m else (subj, body)
    source = source if m else "template"
    full, source, chk = _checked(f"{s_}\n{b_}", "email", source, f"{subj}\n{body}")
    if source == "template":
        s_, b_ = subj, body
    email = {"id": f"mk:{goal}:email", "subject": s_, "body": b_, "source": source, "check": chk, "prompt_version": ver}
    secs = round(time.time() - t0, 1)
    log_action(AGENT, GOALS[goal], f"{len(rows)} plan rows, {len(posts)} posts, 1 email", "PLAN_DRAFTED",
               f"Offers picked by Python: {'; '.join(o['offer'] + ' @ ' + o['location'] for o in offers)}", secs)
    return {"goal": goal, "goal_name": GOALS[goal], "offers": offers, "rows": rows, "posts": posts, "email": email,
            "generated_for": config.DEMO_DATE.isoformat(), "created_at": datetime.now().isoformat(timespec="seconds"), "seconds": secs}


def run(goal: str = "surplus", save: bool = True, sales: pd.DataFrame | None = None) -> dict:
    """Make (or remake) the plan for one goal ('all' = every goal) and store it in cache/marketing.json."""
    if llm.is_available():
        llm.warm_up()
    data = load_cache("marketing") or {}
    if "goals" not in data:                                   # old Stage-4 cache format: start fresh
        data = {"goals": {}}
    for g in (GOALS if goal == "all" else [goal]):
        data["goals"][g] = plan_for(g, sales)
    data.update(today=config.DEMO_DATE.isoformat(), week=[d.isoformat() for d in WEEK], last_goal=goal if goal != "all" else "surplus")
    if save:
        save_cache("marketing", data)
    return data


def all_texts(data: dict | None = None) -> list[dict]:
    """Every owner-facing marketing text, for the Compliance Agent's log."""
    data = data or load_cache("marketing") or {}
    out = []
    for g, p in data.get("goals", {}).items():
        for r in p.get("rows", []):
            out.append({"id": r["id"], "kind": "promo", "label": f"{GOALS[g]} · {r['day']} · {r['channel']}", "text": r["message"], "source": r["source"]})
        for x in p.get("posts", []):
            out.append({"id": x["id"], "kind": "promo", "label": f"{GOALS[g]} · {x['platform']} post", "text": x["text"], "source": x["source"]})
        if p.get("email"):
            e = p["email"]
            out.append({"id": e["id"], "kind": "email", "label": f"{GOALS[g]} · email", "text": e["subject"] + "\n" + e["body"], "source": e["source"]})
    return out


if __name__ == "__main__":
    if "--skip-llm" in sys.argv:
        llm.set_disabled(True)
    goal = sys.argv[sys.argv.index("--goal") + 1] if "--goal" in sys.argv else "surplus"
    t = time.time()
    d = run(goal)
    for g, p in d["goals"].items():
        print(f"== {p['goal_name']}: " + "; ".join(f"{o['offer']} @ {o['location']} {o['days_text']} {o['window']}" for o in p["offers"]))
        bad = [x for x in p["rows"] + p["posts"] if x["check"]["decision"] != "APPROVE"]
        print(f"   {len(p['rows'])} plan rows, {len(p['posts'])} posts, email: {p['email']['subject'] if p['email'] else '-'}; needing a change: {len(bad)}")
    print(f"{time.time() - t:.1f}s")
