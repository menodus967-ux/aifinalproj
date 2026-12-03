"""Issues Agent: finds the problems the owner should act on, with the real numbers behind each one.

Every detector is plain Python on sales_data.csv, cache/inventory.json and cache/reviews.json. The LLM is not used here.
Each issue: type, title, severity (1 urgent, 2 high, 3 watch), category, evidence (numbers), $ impact per week when it can be
estimated, and the raw numbers ('data') that the playbook uses to fill in actions.
"Today" is config.DEMO_DATE (2026-11-29); recent windows end on config.YESTERDAY (2026-11-28), the last day of data.
No Streamlit in here.   Run:  .venv/bin/python -m agents.issues [--skip-llm]
"""
import sys
import time
from datetime import timedelta

import pandas as pd

import config
from agents.common import load_cache, log_action, save_cache

AGENT = "Issues Agent"
END = pd.Timestamp(config.YESTERDAY)
WINDOW_DAYS = 56                     # "recent" = the last 8 weeks of sales
REVIEW_RECENT_DAYS = 14              # rising complaints: last 2 weeks ...
REVIEW_BASE_DAYS = 56                # ... against the 8 weeks before that
THEMES_WATCHED = ["stale", "sold out", "slow service", "pricing", "cleanliness"]
THEME_WORDS = {"stale": "stale or dry food", "sold out": "items being sold out", "slow service": "slow service",
               "pricing": "prices", "cleanliness": "cleanliness"}
SLOW_DAY_RATIO = 0.82                # a weekday under 82% of the location's average day counts as slow


REASON_WORDS = {"allergic reaction": "an allergic reaction", "illness after eating": "getting sick after eating",
                "medical care": "needing medical care", "pests / hygiene": "pests in the café", "unsafe food": "unsafe food"}


def plural(item: str) -> str:
    """'turkey sandwich' -> 'turkey sandwiches', 'sourdough loaf' -> 'sourdough loaves', 'cookie' -> 'cookies'."""
    if item.endswith("loaf"):
        return item[:-1] + "ves"
    if item.endswith(("ch", "sh", "s")):
        return item + "es"
    return item + "s"


def _money(x: float) -> str:
    return f"${x:,.0f}"


def _recent(sales: pd.DataFrame) -> pd.DataFrame:
    return sales[(sales.date > END - timedelta(days=WINDOW_DAYS)) & (sales.date <= END)]


# --------------------------------------------------------------------------------------------- a) over-baking
def over_baking(sales: pd.DataFrame, top: int = 3) -> list[dict]:
    """Weather patterns need many days, so this uses all data since June (not just the last 8 weeks)."""
    w = sales[sales.is_food & (sales.date <= END)]
    weeks = w.date.nunique() / 7
    out = []
    for (loc, item, wx), g in w.groupby(["location", "item", "weather"]):
        if len(g) < 4:
            continue
        bake, sold, waste = g.units_produced.mean(), g.units_sold.mean(), g.units_wasted.mean()
        pct = waste / bake if bake else 0
        target = int(round(min(sold + 0.5 * g.units_sold.std(), bake)))     # average sales plus a half-spread safety buffer
        cut = max(bake - target, 0)
        days_per_week = len(g) / weeks
        saving = cut * g.unit_cost.iloc[0] * days_per_week
        if pct < 0.15 or saving < 20:
            continue
        out.append({
            "type": "over_baking", "category": "Waste", "severity": 2 if saving >= 75 else 3,
            "title": f"Too many {plural(item)} baked at {loc} on {wx} days",
            "evidence": (f"Since June, on {wx} days {loc} bakes about {bake:.0f} {plural(item)} and sells about {sold:.0f}. "
                         f"About {waste:.0f} ({100 * pct:.0f}%) are thrown away each {wx} day."),
            "impact_week": round(saving, 0), "impact_text": f"about {_money(saving)} a week in ingredients saved",
            "data": {"location": loc, "item": item, "weather": wx, "bake": round(bake), "sold": round(sold), "waste": round(waste),
                     "waste_pct": round(100 * pct), "target": target, "days_per_week": round(days_per_week, 1),
                     "saving_week": round(saving), "unit_cost": float(g.unit_cost.iloc[0])}})
    return sorted(out, key=lambda i: -i["impact_week"])[:top]


# --------------------------------------------------------------------------------------------- b) early sell-outs
def sell_outs(sales: pd.DataFrame, inv: dict | None, top: int = 2) -> list[dict]:
    w = _recent(sales)
    w = w[w.is_food & (w.date.dt.dayofweek >= 5)].copy()                  # weekends
    w["sold_out"] = w.units_sold >= w.units_produced
    plan = {(r["location"], r["item"]): r for r in (inv or {}).get("plans", {}).get("sunny", [])}
    style = (inv or {}).get("default_style", "Balanced")
    weekend_days_per_week = 2
    out = []
    for (loc, item), g in w.groupby(["location", "item"]):
        rate = g.sold_out.mean()
        if rate < 0.6 or (loc, item) not in plan:
            continue
        bake = g.units_produced.mean()
        need = plan[(loc, item)][f"rec_{style}"]                           # model's weekend recommendation
        extra = max(need - bake, 0)
        price, cost = float(g.unit_price.iloc[0]), float(g.unit_cost.iloc[0])
        lost = extra * price * weekend_days_per_week * rate
        if extra < 1:
            continue
        out.append({
            "type": "sell_out", "category": "Lost sales", "severity": 2 if lost >= 75 else 3,
            "title": f"{plural(item).capitalize()} sell out on weekends at {loc}",
            "evidence": (f"{loc} ran out of {plural(item)} on {g.sold_out.sum()} of the last {len(g)} weekend days "
                         f"({100 * rate:.0f}%). It bakes about {bake:.0f}; the forecast says about {need} would sell."),
            "impact_week": round(lost, 0), "impact_text": f"about {_money(lost)} a week in missed sales",
            "data": {"location": loc, "item": item, "sold_out_days": int(g.sold_out.sum()), "weekend_days": len(g),
                     "rate_pct": round(100 * rate), "bake": round(bake), "target": int(need), "extra": round(extra),
                     "lost_week": round(lost), "margin": round(price - cost, 2)}})
    return sorted(out, key=lambda i: -i["impact_week"])[:top]


# --------------------------------------------------------------------------------------------- c) serious reviews
def serious_reviews(rev: dict | None) -> list[dict]:
    """All food-safety / allergen reviews become ONE urgent issue (always first), with each review listed as evidence."""
    rows = [r for r in (rev or {}).get("reviews", []) if r.get("urgent")]
    if not rows:
        return []
    items, reasons = [], []
    for r in sorted(rows, key=lambda x: x["date"]):
        d = pd.Timestamp(r["date"])
        first = r["urgent_reasons"][0].split(":")[0] if r["urgent_reasons"] else ""
        reasons += [x.split(":")[0] for x in r["urgent_reasons"]]
        quote = r["comment"] if len(r["comment"]) <= 150 else r["comment"][:147].rsplit(" ", 1)[0] + "..."
        items.append({"what": REASON_WORDS.get(first, "a possible food-safety problem"), "source": r["source"], "date": f"{d:%b} {d.day}",
                      "days_ago": (pd.Timestamp(config.DEMO_DATE) - d).days, "quote": quote, "review_id": r["id"]})
    n = len(items)
    return [{
        "type": "serious_review", "category": "Food safety", "severity": 1,
        "title": f"{n} guest{'s' if n > 1 else ''} reported a food-safety problem" if n > 1 else f"A guest reported {items[0]['what']}",
        "evidence": " ".join(f"{it['source']}, {it['date']}: {it['what']}." for it in items),
        "impact_week": None, "impact_text": "guest safety and reputation",
        "data": {"reviews": items, "reasons": sorted(set(reasons))}}]


# --------------------------------------------------------------------------------------------- d) rising complaint theme
def rising_themes(rev: dict | None) -> list[dict]:
    if not rev:
        return []
    allr = pd.DataFrame(rev.get("train_reviews", []) + rev.get("reviews", []))
    allr["date"] = pd.to_datetime(allr.date)
    ex = allr.explode("themes")
    out = []
    for th in THEMES_WATCHED:
        e = ex[ex.themes == th]
        recent = int(((e.date > END - timedelta(days=REVIEW_RECENT_DAYS)) & (e.date <= END)).sum())
        base_n = int(((e.date <= END - timedelta(days=REVIEW_RECENT_DAYS)) & (e.date > END - timedelta(days=REVIEW_RECENT_DAYS + REVIEW_BASE_DAYS))).sum())
        base = base_n / (REVIEW_BASE_DAYS / REVIEW_RECENT_DAYS)            # per 2 weeks
        if recent < 2 or recent < 1.5 * base + 0.5:
            continue
        weekly = [int(((e.date > END - timedelta(days=7 * (k + 1))) & (e.date <= END - timedelta(days=7 * k))).sum()) for k in range(3, -1, -1)]
        out.append({
            "type": "rising_theme", "category": "Reviews", "severity": 2 if recent >= 2 * base + 1 else 3, "theme": th,
            "title": f"More complaints about {THEME_WORDS[th]}",
            "evidence": (f"{recent} reviews in the last 2 weeks mention {THEME_WORDS[th]}, against about {base:.1f} per 2 weeks before that. "
                         f"Week by week (oldest first): {', '.join(str(x) for x in weekly)}."),
            "impact_week": None, "impact_text": "repeat visits and star ratings",
            "data": {"theme": th, "recent": recent, "base": round(base, 1), "weekly": weekly}})
    return sorted(out, key=lambda i: -i["data"]["recent"])


# --------------------------------------------------------------------------------------------- e) review backlog
def review_backlog(rev: dict | None, replied: set[str]) -> list[dict]:
    rows = [r for r in (rev or {}).get("reviews", []) if r["sentiment"] == "negative" and not r["urgent"] and r["id"] not in replied]
    if not rows:
        return []
    oldest = min(pd.Timestamp(r["date"]) for r in rows)
    age = (pd.Timestamp(config.DEMO_DATE) - oldest).days
    by_site = pd.Series([r["source"] for r in rows]).value_counts()
    return [{
        "type": "review_backlog", "category": "Reviews", "severity": 2 if len(rows) >= 5 or age >= 7 else 3,
        "title": f"{len(rows)} unhappy reviews have no reply",
        "evidence": (f"{len(rows)} negative reviews from November are waiting for a reply. The oldest is {age} days old. "
                     f"By site: {', '.join(f'{k} {v}' for k, v in by_site.items())}."),
        "impact_week": None, "impact_text": "how new guests see us online",
        "data": {"count": len(rows), "oldest_days": age, "by_site": {k: int(v) for k, v in by_site.items()},
                 "ids": [r["id"] for r in rows]}}]


# --------------------------------------------------------------------------------------------- f) slow days
def slow_days(sales: pd.DataFrame) -> list[dict]:
    w = _recent(sales)
    d = w.groupby(["date", "location"]).revenue.sum().reset_index()
    d["dow"] = d.date.dt.day_name()
    out = []
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for loc, g in d.groupby("location"):
        avg = g.revenue.mean()
        by_day = g.groupby("dow").revenue.mean().reindex(order)
        slow = by_day[by_day < SLOW_DAY_RATIO * avg]
        if slow.empty:
            continue
        lift = 0.10 * slow.sum()                                           # if the slow days grew by 10%
        names = list(slow.index)
        day_txt = ", ".join(f"{dname} {_money(v)}" for dname, v in slow.items())
        out.append({
            "type": "slow_day", "category": "Sales", "severity": 3,
            "title": f"Slow {('days' if len(names) > 1 else 'day')} at {loc}: {', '.join(n[:3] for n in names)}",
            "evidence": f"An average {loc} day brings in {_money(avg)}. The slow days bring in less: {day_txt}.",
            "impact_week": round(lift, 0), "impact_text": f"about {_money(lift)} a week if these days grow by 10%",
            "data": {"location": loc, "avg_day": round(avg), "days": names, "day_revenue": {k: round(v) for k, v in slow.items()},
                     "lift_week": round(lift)}})
        # a dip over time: last 4 weeks against the 4 weeks before
    for loc, g in sales.groupby("location"):
        x = g.groupby("date").revenue.sum()
        a = x[x.index > END - timedelta(days=28)].mean()
        b = x[(x.index <= END - timedelta(days=28)) & (x.index > END - timedelta(days=56))].mean()
        if b and a / b - 1 <= -0.08:
            drop = (b - a) * 7
            out.append({
                "type": "slow_day", "category": "Sales", "severity": 2,
                "title": f"Sales at {loc} are down {100 * (1 - a / b):.0f}% this month",
                "evidence": f"{loc} averaged {_money(a)} a day over the last 4 weeks, against {_money(b)} the 4 weeks before.",
                "impact_week": round(drop, 0), "impact_text": f"about {_money(drop)} a week less revenue",
                "data": {"location": loc, "avg_day": round(a), "before": round(b), "days": [], "lift_week": round(drop)}})
    return out


# --------------------------------------------------------------------------------------------- all together
def _key(i: dict) -> str:
    d = i["data"]
    return "-".join(str(x) for x in [i["type"], d.get("location", ""), d.get("item", ""), d.get("weather", ""), d.get("theme", ""),
                                      i.get("review_id", "")]).replace(" ", "_").strip("-")


def detect(sales: pd.DataFrame | None = None) -> list[dict]:
    if sales is None:
        from tidecrew.data import load_sales
        sales = load_sales()
    inv, rev = load_cache("inventory"), load_cache("reviews")
    appr = load_cache("approvals") or {}
    done = load_cache("actions") or {}
    replied = {k[2:] for k in appr if k.startswith("R-")}
    issues = (serious_reviews(rev) + over_baking(sales) + sell_outs(sales, inv) + rising_themes(rev)
              + review_backlog(rev, replied) + slow_days(sales))
    for i in issues:
        i["id"] = _key(i)
        i["done"] = i["id"] in done
    # serious reviews first, then by severity, then by $ impact
    issues.sort(key=lambda i: (i["severity"], -(i["impact_week"] or 0)))
    return issues


def run(sales: pd.DataFrame | None = None, save: bool = True) -> dict:
    from agents import playbook
    t0 = time.time()
    issues = detect(sales)
    for i in issues:
        i["action"] = playbook.action_for(i)
    out = {"today": config.DEMO_DATE.isoformat(), "data_through": config.YESTERDAY.isoformat(), "issues": issues,
           "counts": {"total": len(issues), "urgent": sum(i["severity"] == 1 for i in issues),
                      "money_week": round(sum(i["impact_week"] or 0 for i in issues))},
           "seconds": round(time.time() - t0, 1)}
    for i in issues:
        log_action(AGENT, i["id"], i["title"], f"SEVERITY_{i['severity']}", i["evidence"][:200])
    if save:
        save_cache("issues", out)
    return out


if __name__ == "__main__":
    from agents import llm
    if "--skip-llm" in sys.argv:
        llm.set_disabled(True)
    r = run()
    for i in r["issues"]:
        print(f"[{i['severity']}] {i['title']}  |  {i['impact_text']}  |  {i['action']['source']}")
    print(r["counts"], f"{r['seconds']}s")


# --------------------------------------------------------------------------------------------- "Mark done" (cache/actions.json)
def mark_done(issue_id: str) -> None:
    from datetime import datetime
    a = load_cache("actions") or {}
    a[issue_id] = {"done_on": config.DEMO_DATE.isoformat(), "marked_at": datetime.now().isoformat(timespec="seconds")}
    save_cache("actions", a)
    log_action(AGENT, issue_id, "marked done", "ACTION_DONE", "The owner clicked Mark done.")


def undo_done(issue_id: str) -> None:
    a = load_cache("actions") or {}
    if a.pop(issue_id, None) is not None:
        save_cache("actions", a)
        log_action(AGENT, issue_id, "reopened", "ACTION_REOPENED", "The owner moved it back to open.")
