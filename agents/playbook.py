"""Playbook: turns each issue into a concrete action (WHAT steps, WHO, BY WHEN, EXPECTED IMPACT).

Python writes the steps and fills in every number. The local LLM may only REWRITE the steps into clearer instructions;
the rewrite is thrown away if it changes or adds a number (number check from the Manager Agent) or changes the step count.
Serious food-safety / allergen reviews always get the FIXED steps below, never LLM text.
No Streamlit in here.
"""
import re
from datetime import timedelta

import config
from agents import llm
from agents.issues import plural
from agents.manager import check_numbers

AGENT = "Playbook"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _day(offset: int) -> str:
    return config.day_label(config.DEMO_DATE + timedelta(days=offset))


def _next(weekday: int) -> str:
    """Next given weekday after today (Mon=0)."""
    d = config.DEMO_DATE
    ahead = (weekday - d.weekday()) % 7 or 7
    return config.day_label(d + timedelta(days=ahead))


def _serious(i: dict) -> dict:
    pests = any("pest" in r or "hygiene" in r for r in i["data"]["reasons"])
    steps = ["Call or message each guest today. Apologize, ask how they are, and ask what they ate, when, and at which location. "
             "Do not argue, and do not offer money or free items before you know what happened.",
             "Write it in the incident log: date, item, location, what the guest said, and who was working.",
             "Check the allergen binder and the recipe for that item with the head baker. Note any shared equipment or new supplier.",
             "If anyone needed medical care, or a second guest reports the same thing, call the health department and your insurer.",
             "Reply to the review only after you have spoken with the guest: short, caring, and with no medical or allergen claims."]
    if pests:
        steps.insert(2, "Inspect the area the guest described before the next opening and book pest control if you find anything.")
    return {"steps": steps, "who": "Owner", "by_when": f"Today, {_day(0)}", "impact": "Protects the guest first, then the café's reputation.",
            "source": "fixed"}


def _python_action(i: dict) -> dict:
    d, t = i["data"], i["type"]
    if t == "over_baking":
        return {"who": "Head baker", "by_when": f"The next {d['weather']} day",
                "impact": f"Saves about ${d['saving_week']} a week in ingredients.",
                "steps": [f"On {d['weather']} days, bake {d['target']} {plural(d['item'])} at {d['location']} instead of about {d['bake']}.",
                          f"Check the weather forecast the evening before and write the {d['weather']}-day number on the bake sheet.",
                          "Keep the last batch small, and bake more only if the case is empty before noon.",
                          f"Count leftovers at closing for 2 weeks and compare with today's {d['waste']} a day."]}
    if t == "sell_out":
        return {"who": "Head baker", "by_when": f"By {_next(5)}",
                "impact": f"Wins back about ${d['lost_week']} a week in sales.",
                "steps": [f"On Saturdays and Sundays, bake {d['target']} {plural(d['item'])} at {d['location']} instead of about {d['bake']}.",
                          f"Split it into 2 batches: one before opening and one mid-morning, so the {d['extra']} extra stay fresh.",
                          "Ask the shift lead to write down the time the last one sells.",
                          "If they still sell out before 11am after 2 weekends, add a few more."]}
    if t == "rising_theme":
        th = d["theme"]
        who = {"stale": "Head baker", "sold out": "Head baker", "slow service": "Shift lead", "pricing": "Owner",
               "cleanliness": "Shift lead"}[th]
        steps = {
            "stale": ["Move day-old items off the main shelf by 10am and label them as day-old.",
                      "Bake smaller batches more often on weekdays instead of one large early batch.",
                      "Taste one of each item at 2pm and pull anything that is dry."],
            "sold out": ["Use the weekend bake numbers on the Today tab for every item that sells out.",
                         "Put a small sign at the counter when an item is gone, with the next batch time.",
                         "Tell guests about pre-orders by email for large orders."],
            "slow service": ["Add a second person on the register from 7am to 9am on weekdays.",
                             "Pre-bag the 3 best sellers before the morning rush.",
                             "Time 5 orders each morning this week and share the result with the team."],
            "pricing": ["Check the prices of 3 nearby cafés for the same items.",
                        "Add a small bundle (coffee and pastry) instead of cutting single prices.",
                        "Make sure the menu board and receipts show the same prices."],
            "cleanliness": ["Add a table and floor check every hour to the shift checklist.",
                            "Clean the restroom and the milk station before the lunch rush.",
                            "Have the shift lead sign the checklist at close."]}[th]
        steps.append(f"Watch the reviews: this came up {d['recent']} times in the last 2 weeks; the goal is {max(int(round(d['base'])), 1)} or fewer.")
        return {"who": who, "by_when": f"By {_next(4)}", "impact": "Fewer complaints and better star ratings.", "steps": steps}
    if t == "review_backlog":
        return {"who": "Owner", "by_when": f"By {_next(1)}", "impact": "Shows new guests that we listen.",
                "steps": [f"Reply to the {d['count']} unhappy reviews, oldest first (the oldest is {d['oldest_days']} days old).",
                          "Thank them, apologize for the specific thing they mention, and invite them to email the owner.",
                          "Do not offer refunds or free items in public replies, and do not discuss allergens there.",
                          "Block 15 minutes every Monday morning for new reviews."]}
    if t == "slow_day":
        days = d.get("days") or []
        day_txt = " and ".join(days) if len(days) <= 2 else ", ".join(days[:-1]) + " and " + days[-1]
        if not days:
            return {"who": "Owner", "by_when": f"By {_next(4)}", "impact": f"Recovers up to ${d['lift_week']} a week.",
                    "steps": [f"Compare this month's {d['location']} sales item by item with last month.",
                              "Check if opening hours, staffing or the menu changed.",
                              "Run one offer from the Marketing tab and check sales again in 2 weeks."]}
        return {"who": "Owner and barista", "by_when": f"Starting {_next(WEEKDAYS.index(days[0]))}",
                "impact": f"About ${d['lift_week']} more a week if these days grow by 10%.",
                "steps": [f"Run one small offer on {day_txt} at {d['location']} (Marketing tab, goal: Boost slow days).",
                          "Post it on Instagram the evening before each slow day.",
                          f"After 2 weeks, compare those days with today's average of ${d['avg_day']} a day."]}
    return {"who": "Owner", "by_when": "This week", "impact": i.get("impact_text", ""), "steps": ["Look into this issue."]}


def _parse_steps(text: str) -> list[str]:
    lines = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", ln).strip() for ln in text.splitlines()]
    return [ln for ln in lines if ln]


def action_for(issue: dict) -> dict:
    if issue["type"] == "serious_review":
        return _serious(issue)
    a = _python_action(issue)
    a["source"], a["check"] = "template", ""
    if not llm.is_available():
        return a
    prompt, ver = llm.load_prompt("playbook")
    original = "\n".join(f"{n}. {s}" for n, s in enumerate(a["steps"], 1))
    raw = llm.generate(prompt, f"ISSUE: {issue['title']}\nWHO: {a['who']}\nSTEPS:\n{original}", max_tokens=170,
                       fallback=original, agent=AGENT, version=ver)
    text, source = llm.split(raw)
    if source != "llm":
        return a
    new = _parse_steps(text)
    chk = check_numbers(text, original)
    if len(new) != len(a["steps"]) or not chk["passed"]:
        a["check"] = "rewrite rejected: " + (chk["message"] if not chk["passed"] else f"{len(new)} steps instead of {len(a['steps'])}")
        return a
    a.update(steps=new, source="llm", check="rewrite kept: " + chk["message"], prompt_version=ver)
    return a
