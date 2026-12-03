"""Ask Tidewater: a question-answering assistant for the owner and staff.

A Python ROUTER decides the question type; the local LLM only phrases answers from what Python found:
  incident   - "a guest got sick / had a reaction": fixed safety steps, no AI text.
  allergen   - facts from data/menu.csv + the cross-contact disclaimer; nothing is ever called "safe".
  sales      - Python tool functions on sales_data.csv (top sellers, item totals, waste, locations, weekdays, trend).
               The LLM phrases the result and the number check makes sure no number was changed or invented.
  reviews    - counts of sentiment and themes from cache/reviews.json.
  knowledge  - TF-IDF retrieval over data/recipes.md, data/menu.csv and data/cafe_info.md; the LLM answers ONLY from that text.
  out_of_scope - polite "I can't help with that".
Every answer goes through the Compliance Agent before it is shown.
"Today" is config.DEMO_DATE; periods like "last week" end on config.YESTERDAY (2026-11-28).
No Streamlit in here.   Run the test set:  .venv/bin/python -m agents.ask [--skip-llm]   or ask one:  ... -m agents.ask "question"
"""
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from agents import compliance, llm
from agents.common import load_cache, log_action, save_cache
from agents.concierge import DISCLAIMER, _tok
from agents.issues import plural
from agents.manager import check_numbers, numbers_in

AGENT = "Ask Tidewater"
DATA = Path(__file__).resolve().parent.parent / "data"
MIN_SCORE = 0.2
ITEMS = ["croissant", "sourdough loaf", "turkey sandwich", "blueberry muffin", "cinnamon roll", "bagel", "cookie", "latte"]
ITEM_WORDS = {"croissant": "croissant", "sourdough": "sourdough loaf", "loaf": "sourdough loaf", "loaves": "sourdough loaf",
              "turkey": "turkey sandwich", "sandwich": "turkey sandwich", "sandwiches": "turkey sandwich", "muffin": "blueberry muffin",
              "blueberry": "blueberry muffin", "cinnamon": "cinnamon roll", "roll": "cinnamon roll", "bagel": "bagel", "cookie": "cookie",
              "latte": "latte", "lattes": "latte"}
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september",
                                      "october", "november", "december"], 1)}
INCIDENT_MSG = ("This sounds like a food-safety problem, so I won't guess. Do this now: 1. Call or message the guest, apologize, and ask what "
                "they ate, when, and where. 2. Write it in the incident log. 3. Check the allergen binder and the recipe with the head baker. "
                f"4. If anyone needed medical care, call the health department and your insurer. The owner's phone is {config.OWNER_PHONE}.")
OUT_MSG = ("I can only help with Tidewater's recipes, menu, policies, sales and reviews. "
           "Try one of the suggested questions, or ask the owner.")
NOT_FOUND = "I couldn't find that in our recipes, menu or café notes, so I don't want to guess. Please check with the owner."

R_SALES = re.compile(r"\b(sold|sell|sells|selling|sales|revenue|best[- ]?sell\w*|top[- ]?sell\w*|bestseller|waste\w*|throw\w*|threw|"
                     r"leftover\w*|units?|busiest|slowest|compare|vs|versus|weekday|day of the week|trend\w*|money|made|earn\w*|"
                     r"how many .* (sold|sell|bake|baked)|most popular|least popular)\b", re.I)
R_REVIEWS = re.compile(r"\b(reviews?|complain\w*|customers? (say|think|said)|feedback|sentiment|stars?|ratings?|yelp|google)\b", re.I)
R_ALLERGEN = re.compile(r"\b(allerg\w*|gluten\w*|celiac|nuts?|peanuts?|dairy|lactose|vegan|vegetarian|sesame|soy)\b|"
                        r"\bcontains?\b[^?.!]*\b(eggs?|milk|wheat)\b|\b(egg|milk|wheat)[- ]free\b", re.I)


# ============================================================================================ question parsing
def find_items(q: str) -> list[str]:
    low = q.lower()
    found = []
    for it in ITEMS:
        if re.search(rf"\b{re.escape(it)}s?\b|\b{re.escape(plural(it))}\b", low) and it not in found:
            found.append(it)
    for w, it in ITEM_WORDS.items():
        if re.search(rf"\b{w}s?\b", low) and it not in found:
            found.append(it)
    return found


def find_location(q: str) -> str | None:
    low = q.lower()
    if "downtown" in low and "beach" not in low:
        return "Downtown"
    if "beach" in low and "downtown" not in low:
        return "Beach"
    return None


def find_weather(q: str) -> str | None:
    low = q.lower()
    for k, v in (("rain", "rainy"), ("sunny", "sunny"), ("sun ", "sunny"), ("hot", "hot"), ("heat", "hot")):
        if k in low:
            return v
    return None


def find_period(q: str) -> tuple[date, date, str]:
    """Returns (start, end, label). Everything ends on YESTERDAY at the latest: there is no data for 'today'."""
    low, end = q.lower(), config.YESTERDAY
    first = date(2026, 6, 2)
    if "yesterday" in low:
        return end, end, f"yesterday ({config.day_label(end)})"
    m = re.search(r"\b(?:last|past) (\d+) (day|week)s?\b", low)
    if m:
        n = int(m.group(1)) * (7 if m.group(2) == "week" else 1)
        return end - timedelta(days=n - 1), end, f"the last {m.group(1)} {m.group(2)}s"
    if re.search(r"\b(last|past|this) week\b", low):
        return end - timedelta(days=6), end, "the last 7 days"
    if re.search(r"\bthis month\b", low):
        return date(end.year, end.month, 1), end, f"November so far"
    if re.search(r"\b(last|past) month\b", low):
        return date(2026, 10, 1), date(2026, 10, 31), "October"
    for name, n in MONTHS.items():
        if re.search(rf"\b{name}\b", low) and 6 <= n <= 11:
            start = date(2026, n, 2 if n == 6 else 1)
            stop = min((date(2026, n + 1, 1) - timedelta(days=1)), end)
            return start, stop, name.capitalize() + (" so far" if n == 11 else "")
    return first, end, "since June"


# ============================================================================================ sales tools (pure Python)
_SALES = None


def sales_df() -> pd.DataFrame:
    global _SALES
    if _SALES is None:
        from tidecrew.data import load_sales
        _SALES = load_sales()
    return _SALES


def _slice(start: date, end: date, loc: str | None, item: str | None = None, weather: str | None = None) -> pd.DataFrame:
    s = sales_df()
    s = s[(s.date >= pd.Timestamp(start)) & (s.date <= pd.Timestamp(end))]
    if loc:
        s = s[s.location == loc]
    if item:
        s = s[s.item == item]
    if weather:
        s = s[s.weather == weather]
    return s


def _m(x: float) -> str:
    return f"${x:,.0f}" if abs(x) >= 100 else f"${x:,.2f}"


def _where(loc: str | None) -> str:
    return f"at {loc}" if loc else "at both locations"


def tool_top_sellers(p: dict) -> dict:
    s = _slice(p["start"], p["end"], p["loc"])
    t = s.groupby("item").agg(units=("units_sold", "sum"), revenue=("revenue", "sum")).sort_values(p["metric"], ascending=False)
    top = t.head(3)
    key = "revenue" if p["metric"] == "revenue" else "units"
    facts = [f"Top sellers by {'revenue' if key == 'revenue' else 'units sold'} {_where(p['loc'])}, {p['label']}:"]
    facts += [f"{n}. {it}: {int(r.units):,} sold, {_m(r.revenue)} in sales." for n, (it, r) in enumerate(top.iterrows(), 1)]
    table = t.reset_index().rename(columns={"item": "Item", "units": "Units sold", "revenue": "Revenue ($)"})
    table["Revenue ($)"] = table["Revenue ($)"].round(0)
    return {"tool": "top_sellers", "facts": facts, "table": table, "chart": ("bar", "Item", "Revenue ($)" if key == "revenue" else "Units sold")}


def tool_item_total(p: dict) -> dict:
    item = p["items"][0]
    s = _slice(p["start"], p["end"], p["loc"], item, p["weather"])
    wx = f" on {p['weather']} days" if p["weather"] else ""
    facts = [f"{item.capitalize()} {_where(p['loc'])}{wx}, {p['label']}: {int(s.units_sold.sum()):,} sold, {_m(s.revenue.sum())} in sales, "
             f"over {s.date.nunique()} days (about {s.units_sold.sum() / max(s.date.nunique(), 1):.0f} a day)."]
    by = s.groupby("location").agg(units=("units_sold", "sum"), revenue=("revenue", "sum")).reset_index()
    by.columns = ["Location", "Units sold", "Revenue ($)"]
    by["Revenue ($)"] = by["Revenue ($)"].round(0)
    return {"tool": "item_total", "facts": facts, "table": by, "chart": None}


def tool_waste(p: dict) -> dict:
    item = p["items"][0] if p["items"] else None
    s = _slice(p["start"], p["end"], p["loc"], item, p["weather"])
    s = s[s.is_food]
    q = p["q"].lower()
    by = "weather" if ("weather" in q and not p["weather"]) else "location" if ("location" in q and not p["loc"]) else "item"
    if item and by == "item":
        by = "weather" if not p["weather"] else "location"
    t = s.groupby(by).agg(wasted=("units_wasted", "sum"), cost=("waste_cost", "sum"), made=("units_produced", "sum"), days=("date", "nunique"))
    t["pct"] = 100 * t.wasted / t.made
    t = t.sort_values("cost", ascending=False)
    scope = " ".join(x for x in [item and f"of {plural(item)}", _where(p["loc"]), p["weather"] and f"on {p['weather']} days"] if x)
    facts = [f"Waste {scope}, {p['label']}: {int(s.units_wasted.sum()):,} items thrown away, costing {_m(s.waste_cost.sum())} in ingredients "
             f"({100 * s.units_wasted.sum() / max(s.units_produced.sum(), 1):.0f}% of what was baked)."]
    if len(t) > 1:
        facts += [f"{str(k).capitalize()}: {int(r.wasted):,} thrown away, {_m(r.cost)}, {r.pct:.0f}% of what was baked." for k, r in t.head(3).iterrows()]
    table = t.reset_index()[[by, "wasted", "cost", "pct"]]
    table.columns = [by.capitalize(), "Thrown away", "Cost ($)", "% of bake"]
    table["Cost ($)"], table["% of bake"] = table["Cost ($)"].round(0), table["% of bake"].round(0)
    return {"tool": "waste", "facts": facts, "table": table, "chart": ("bar", by.capitalize(), "Cost ($)")}


def tool_compare(p: dict) -> dict:
    item = p["items"][0] if p["items"] else None
    s = _slice(p["start"], p["end"], None, item)
    t = s.groupby("location").agg(units=("units_sold", "sum"), revenue=("revenue", "sum"), waste=("waste_cost", "sum"), days=("date", "nunique"))
    what = plural(item) if item else "everything"
    facts = [f"Downtown vs Beach for {what}, {p['label']}:"]
    facts += [f"{loc}: {_m(r.revenue)} in sales ({_m(r.revenue / max(r.days, 1))} a day), {int(r.units):,} sold, {_m(r.waste)} of waste."
              for loc, r in t.iterrows()]
    table = t.reset_index()[["location", "revenue", "units", "waste"]]
    table.columns = ["Location", "Revenue ($)", "Units sold", "Waste ($)"]
    table[["Revenue ($)", "Waste ($)"]] = table[["Revenue ($)", "Waste ($)"]].round(0)
    return {"tool": "compare_locations", "facts": facts, "table": table, "chart": ("bar", "Location", "Revenue ($)")}


def tool_weekday(p: dict) -> dict:
    s = _slice(p["start"], p["end"], p["loc"], p["items"][0] if p["items"] else None)
    d = s.groupby(["date"]).agg(revenue=("revenue", "sum"), units=("units_sold", "sum")).reset_index()
    d["Day"] = d.date.dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    t = d.groupby("Day")[["revenue", "units"]].mean().reindex(order)
    best, worst = t.revenue.idxmax(), t.revenue.idxmin()
    facts = [f"Average day {_where(p['loc'])}, {p['label']}: the busiest day is {best} ({_m(t.revenue[best])} in sales) "
             f"and the slowest is {worst} ({_m(t.revenue[worst])})."]
    table = t.reset_index()
    table.columns = ["Day", "Avg revenue ($)", "Avg units sold"]
    table = table.round(0)
    return {"tool": "weekday_pattern", "facts": facts, "table": table, "chart": ("bar", "Day", "Avg revenue ($)")}


def tool_trend(p: dict) -> dict:
    item = p["items"][0] if p["items"] else None
    end = pd.Timestamp(config.YESTERDAY)
    s = _slice(date(2026, 6, 2), config.YESTERDAY, p["loc"], item)
    s = s[s.date > end - timedelta(days=56)]
    s = s.assign(week=((end - s.date).dt.days // 7))
    w = s.groupby("week").agg(units=("units_sold", "sum"), revenue=("revenue", "sum")).sort_index(ascending=False).reset_index()
    w["Week ending"] = [f"{(end - timedelta(days=int(7 * k))):%b} {(end - timedelta(days=int(7 * k))).day}" for k in w.week]
    recent, before = w[w.week < 4].units.sum(), w[w.week >= 4].units.sum()
    change = 100 * (recent / before - 1) if before else 0
    what = plural(item) if item else "all items"
    facts = [f"{what.capitalize()} {_where(p['loc'])}: {int(recent):,} sold in the last 4 weeks against {int(before):,} in the 4 weeks before, "
             + (f"{'up' if change > 0 else 'down'} {abs(change):.0f}%." if abs(change) >= 1 else "about the same.")]
    table = w[["Week ending", "units", "revenue"]].rename(columns={"units": "Units sold", "revenue": "Revenue ($)"})
    table["Revenue ($)"] = table["Revenue ($)"].round(0)
    return {"tool": "trend", "facts": facts, "table": table, "chart": ("line", "Week ending", "Units sold")}


def tool_total(p: dict) -> dict:
    s = _slice(p["start"], p["end"], p["loc"], None, p["weather"])
    wx = f" on {p['weather']} days" if p["weather"] else ""
    facts = [f"Sales {_where(p['loc'])}{wx}, {p['label']}: {_m(s.revenue.sum())} from {int(s.units_sold.sum()):,} items sold, "
             f"over {s.date.nunique()} days."]
    t = s.groupby("location").agg(revenue=("revenue", "sum"), units=("units_sold", "sum")).reset_index()
    t.columns = ["Location", "Revenue ($)", "Units sold"]
    t["Revenue ($)"] = t["Revenue ($)"].round(0)
    return {"tool": "total", "facts": facts, "table": t, "chart": None}


def pick_tool(q: str, items: list[str]):
    low = q.lower()
    if re.search(r"\b(waste\w*|throw\w*|threw|leftover\w*|thrown|throwaway)\b", low):
        return tool_waste
    if re.search(r"\b(compare|vs|versus|which location|both locations|downtown or (the )?beach|beach or downtown)\b", low):
        return tool_compare
    if re.search(r"\b(weekday|day of the week|busiest|slowest|which day)\b", low):
        return tool_weekday
    if re.search(r"\b(trend\w*|growing|going up|going down|over time|week over week|increasing|decreasing)\b", low):
        return tool_trend
    if items and re.search(r"\b(how many|sold|revenue|sales|made|earn\w*)\b", low) and not re.search(r"\b(top|best|most|popular)\b", low):
        return tool_item_total
    if not items and re.search(r"\b(how much|total|in all)\b", low) and not re.search(r"\b(top|best|most|popular)\b", low):
        return tool_total
    return tool_top_sellers


# ============================================================================================ reviews tool
def tool_reviews(q: str) -> dict:
    rev = load_cache("reviews") or {}
    rows = rev.get("reviews", [])
    df = pd.DataFrame(rows)
    if df.empty:
        return {"tool": "reviews", "facts": ["No review data yet. Run the review check first."], "table": None, "chart": None}
    loc = find_location(q)
    if loc:
        df = df[df.location_mention == loc]
    counts = df.sentiment.value_counts()
    themes = df.explode("themes").themes.dropna().value_counts()
    neg_themes = df[df.sentiment == "negative"].explode("themes").themes.dropna().value_counts()
    scope = f" that mention {loc}" if loc else ""
    facts = [f"November reviews{scope}: {len(df)} in total, {int(counts.get('positive', 0))} positive, {int(counts.get('neutral', 0))} neutral, "
             f"{int(counts.get('negative', 0))} negative."]
    if len(neg_themes):
        facts.append("Most common complaints: " + ", ".join(f"{k} ({v})" for k, v in neg_themes.head(3).items()) + ".")
    for th in ["stale", "slow service", "sold out", "pricing", "cleanliness", "friendly staff", "allergen"]:
        if th.split()[0] in q.lower():
            facts.append(f"Reviews that mention {th}: {int(themes.get(th, 0))}.")
    if int(df.urgent.sum()):
        facts.append(f"{int(df.urgent.sum())} reviews describe a possible food-safety problem (see the Today tab).")
    t = themes.reset_index()
    t.columns = ["Topic", "Reviews"]
    return {"tool": "reviews", "facts": facts, "table": t, "chart": ("bar", "Topic", "Reviews")}


# ============================================================================================ knowledge retrieval
EXTRA = {"temperature": "bake", "oven": "bake", "long": "bake", "minutes": "bake", "much": "price", "cost": "price",
         "keep": "shelf life", "last": "shelf life", "fresh": "shelf life", "make": "steps", "open": "hours", "opens": "hours",
         "close": "hours", "closes": "hours", "when": "hours", "time": "hours", "batch": "batch size", "need": "ingredients",
         "reach": "contact owner", "phone": "contact owner", "email": "contact owner", "goe": "ingredients", "recipe": "ingredients"}


def expand(q: str) -> list[str]:
    w = _tok(q)
    return w + [x for t in w if t in EXTRA for x in _tok(EXTRA[t])]


class KB:
    def __init__(self):
        self.chunks = []
        txt = (DATA / "recipes.md").read_text()
        for part in re.split(r"^## ", txt, flags=re.M)[1:]:
            title, _, body = part.partition("\n")
            self.chunks.append({"title": f"Recipe: {title.strip()}", "file": "recipes.md", "text": body.strip(), "item": title.strip().lower()})
        menu = pd.read_csv(DATA / "menu.csv").fillna("")
        for _, r in menu.iterrows():
            self.chunks.append({"title": f"Menu: {r['item']}", "file": "menu.csv", "item": r["item"], "row": r.to_dict(),
                                "text": (f"{r['item']} ({r['category']}). Price: ${r['price']:.2f}. {r['description']}. Contains: {r['contains_allergens']}. "
                                         f"May contain: {r['may_contain']}." + (f" Notes: {r['notes']}." if r["notes"] else ""))})
        info = (DATA / "cafe_info.md").read_text()
        for part in re.split(r"^## ", info, flags=re.M)[1:]:
            title, _, body = part.partition("\n")
            self.chunks.append({"title": title.strip(), "file": "cafe_info.md", "text": " ".join(body.split()), "item": ""})
        self.vec = TfidfVectorizer(analyzer=_tok, sublinear_tf=True)
        self.mat = self.vec.fit_transform([c["title"] + " " + c["text"] for c in self.chunks])

    def search(self, q: str, k: int = 3) -> list[dict]:
        words = expand(q)
        sims = cosine_similarity(self.vec.transform([" ".join(words)]), self.mat)[0]
        items = find_items(q)
        price_q = bool(re.search(r"\b(price|cost|costs|much is|charge|sell for)\b", q, re.I))
        for i, c in enumerate(self.chunks):                      # a named item boosts its recipe (or its menu row for price questions)
            if c["item"] in items:
                sims[i] += 0.4 if (c["file"] == "menu.csv") == price_q else 0.0
        order = sims.argsort()[::-1][:k]
        return [{**self.chunks[i], "score": round(float(sims[i]), 3)} for i in order if sims[i] > 0]


_KB = None


def kb() -> KB:
    global _KB
    if _KB is None:
        _KB = KB()
    return _KB


LINE_HINTS = {"bake": ["bake"], "temperature": ["bake"], "oven": ["bake"], "long": ["bake", "shelf"], "minutes": ["bake"],
              "batch": ["batch"], "many": ["batch"], "makes": ["batch"], "ingredient": ["ingredients"], "need": ["ingredients"],
              "flour": ["ingredients"], "butter": ["ingredients"], "sugar": ["ingredients"], "milk": ["ingredients"],
              "step": ["steps"], "how": ["steps"], "shelf": ["shelf"], "keep": ["shelf"], "last": ["shelf"], "day-old": ["shelf"],
              "price": ["price"], "cost": ["price"], "much": ["price"], "goe": ["ingredients"], "into": ["ingredients"],
              "made": ["ingredients"], "recipe": ["ingredients", "steps"], "allergen": ["allergens"], "steam": ["steps"], "do": ["steps"]}


def extract_answer(q: str, hit: dict) -> str:
    """No-LLM answer: the most relevant line(s) of the best chunk, word for word."""
    if hit["file"] == "menu.csv":
        r = hit["row"]
        return f"The {r['item']} is ${r['price']:.2f}. {r['description']}."
    if hit["file"] == "cafe_info.md":
        sents = re.split(r"(?<=[.!?])(?<!St\.)\s+", hit["text"])
        base, added = set(_tok(q)), set(expand(q)) - set(_tok(q))
        best = sorted(sents, key=lambda s: -(len(base & set(_tok(s))) + 2 * len(added & set(_tok(s)))))[:2]
        return " ".join(s for s in sents if s in best)
    lines = [ln for ln in hit["text"].splitlines() if ":" in ln]
    qt = set(expand(q))
    hinted = {h for w in _tok(q) for h in LINE_HINTS.get(w, [])}
    scored = [(len(qt & set(_tok(ln))) + (3 if any(ln.lower().startswith(h) for h in hinted) else 0), k) for k, ln in enumerate(lines)]
    top = sorted([x for x in scored if x[0] > 0], reverse=True)[:2]
    top = [x for x in top if x[0] >= top[0][0]] if top else top            # a second line only if it is just as relevant
    want = [lines[k] for _, k in sorted(top, key=lambda x: x[1])] or [ln for ln in lines if ln.lower().startswith(("batch", "bake"))]
    name = hit["title"].replace("Recipe: ", "")
    return f"{name}: " + " ".join(w for w in want if w)


# ============================================================================================ the main entry point
def route(q: str) -> str:
    if compliance.INCIDENT.search(q):
        return "incident"
    if R_ALLERGEN.search(q):
        return "allergen"
    if R_REVIEWS.search(q):
        return "reviews"
    if R_SALES.search(q) and not re.search(r"\b(recipe|bake time|temperature|oven|ingredients?|batch)\b", q, re.I):
        return "sales"
    hits = kb().search(q)
    return "knowledge" if hits and hits[0]["score"] >= MIN_SCORE else "out_of_scope"


def _phrase(facts: list[str], q: str, kind: str) -> tuple[str, str, dict]:
    """LLM phrases the Python facts. Number check: any changed/invented number -> the Python sentence is used instead."""
    ftxt = "\n".join(facts)
    fallback = " ".join(facts)
    prompt, ver = llm.load_prompt("ask")
    raw = llm.generate(prompt, f"FACTS:\n{ftxt}\n\nQUESTION: {q}", max_tokens=150, fallback=fallback, agent=AGENT, version=ver)
    text, source = llm.split(raw)
    chk = check_numbers(text, ftxt)
    key_nums = {round(v, 2) for v in numbers_in(facts[0] if len(facts) == 1 else facts[1])}
    if source == "llm" and chk["passed"] and key_nums and not key_nums & {round(v, 2) for v in numbers_in(text)}:
        chk = {**chk, "passed": False, "message": "the answer left out the key numbers"}
    if source == "llm" and not chk["passed"]:
        return fallback, "template", {**check_numbers(fallback, ftxt), "message": "AI wording dropped: " + chk["message"]}
    return text, source, chk


def answer(q: str) -> dict:
    t0 = time.time()
    q = q.strip()
    r = route(q)
    res = {"question": q, "route": r, "answer": "", "source": "template", "sources": [], "table": None, "chart": None, "tool": None,
           "number_check": None}
    if r == "incident":
        res.update(answer=INCIDENT_MSG, source="fixed", sources=[{"title": "Fixed safety steps (written by Python, never AI)", "file": "agents/ask.py"}])
        res["compliance"] = {"decision": "ESCALATE", "reason": "Incident: fixed steps, owner handles it.", "rules": ["incident"],
                             "rule_titles": ["Allergen or food-safety incident"], "tone": "not needed", "tone_note": ""}
    elif r == "out_of_scope":
        res.update(answer=OUT_MSG, source="fixed")
    elif r in ("sales", "reviews"):
        if r == "sales":
            start, end, label = find_period(q)
            p = {"q": q, "start": start, "end": end, "label": label, "loc": find_location(q), "items": find_items(q), "weather": find_weather(q),
                 "metric": "revenue" if re.search(r"\b(revenue|money|dollars?|\$|made|earn\w*)\b", q, re.I) else "units"}
            out = pick_tool(q, p["items"])(p)
            res["sources"] = [{"title": f"Python calculation: {out['tool']} ({label})", "file": "sales_data.csv"}]
        else:
            out = tool_reviews(q)
            res["sources"] = [{"title": "Python counts of review sentiment and topics", "file": "cache/reviews.json"}]
        res["answer"], res["source"], res["number_check"] = _phrase(out["facts"], q, r)
        res.update(table=out["table"], chart=out["chart"], tool=out["tool"], facts=out["facts"])
    else:                                                                   # knowledge + allergen
        hits = kb().search(q)
        if r == "allergen":
            items = find_items(q)
            menu = [c for c in kb().chunks if c["file"] == "menu.csv" and c["item"] in items][:2]
            policy = next(c for c in kb().chunks if c["title"] == "Allergen policy")
            hits = menu + [policy]
            fb = " ".join(f"Per the allergen binder, the {c['row']['item']} contains {c['row']['contains_allergens']}; it may contain "
                          f"{c['row']['may_contain']}." for c in menu) or "The allergen binder lists every item's allergens."
            fb = fb + " " + DISCLAIMER
        else:
            fb = extract_answer(q, hits[0]) if hits else NOT_FOUND
        notes = "\n".join(f"- {h['text']}" for h in hits[:3])
        prompt, ver = llm.load_prompt("ask_kb")
        text, source = llm.split(llm.generate(prompt, f"NOTES:\n{notes}\n\nQUESTION: {q}", max_tokens=150, fallback=fb, agent=AGENT, version=ver))
        if r == "allergen" and "cross-contact" not in text.lower():
            text = f"{text} {DISCLAIMER}"
        chk = check_numbers(text, notes + "\n" + fb)
        if source == "llm" and not chk["passed"]:
            text, source = fb, "template"
            chk = {**check_numbers(fb, notes + "\n" + fb), "message": "AI wording dropped: " + chk["message"]}
        res.update(answer=text, source=source, number_check=chk, fallback=fb,
                   sources=[{"title": h["title"], "file": h["file"], "score": h.get("score"), "text": h["text"][:300]} for h in hits[:3]])
    if "compliance" not in res:
        c = compliance.check(res["answer"], "concierge", {"source": res["source"]})
        if c["decision"] != "APPROVE" and res["source"] == "llm":
            res["answer"], res["source"] = res.get("fallback") or (res.get("facts") and " ".join(res["facts"])) or NOT_FOUND, "template"
            res["note"] = "AI answer failed the safety check and was replaced: " + c["reason"]
            c = compliance.check(res["answer"], "concierge", {"source": "template"})
        if c["decision"] != "APPROVE":
            res["answer"], res["source"] = "I can't answer that one safely. Please check with the owner.", "fixed"
            c = compliance.check(res["answer"], "concierge", {"source": "template"})
        res["compliance"] = c
    res["seconds"] = round(time.time() - t0, 2)
    log_action(AGENT, q[:80], res["answer"][:200], res["compliance"]["decision"], f"Route: {r}. Tool: {res['tool'] or '-'}.", res["seconds"])
    return res


def _jsonable(r: dict) -> dict:
    out = dict(r)
    if isinstance(out.get("table"), pd.DataFrame):
        out["table"] = out["table"].to_dict("records")
    return out


def run(save: bool = True) -> dict:
    """Answer the 25 test questions (data/ask_tests.csv) and cache them for the evidence tab and the scorer."""
    t0 = time.time()
    if llm.is_available():
        llm.warm_up()
    tests = pd.read_csv(DATA / "ask_tests.csv").fillna("")
    convs = []
    for _, t in tests.iterrows():
        r = _jsonable(answer(t["question"]))
        r.update(id=t["id"], expected_route=t["expected_route"], expected_facts=t["expected_facts"])
        convs.append(r)
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "today": config.DEMO_DATE.isoformat(), "conversations": convs,
           "seconds": round(time.time() - t0, 1)}
    if save:
        save_cache("ask", out)
    return out


if __name__ == "__main__":
    if "--skip-llm" in sys.argv:
        llm.set_disabled(True)
    qs = [a for a in sys.argv[1:] if not a.startswith("--")]
    if qs:
        r = answer(" ".join(qs))
        print(f"[{r['route']} / {r['tool']}] {r['answer']}")
    else:
        out = run()
        for c in out["conversations"]:
            print(f"{c['id']} [{c['route']:12s}] {c['answer'][:110]}")
        print(f"{out['seconds']}s")
