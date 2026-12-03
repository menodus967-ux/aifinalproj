"""Compliance Agent. Checks EVERY reply, promo, email and concierge answer BEFORE a human can approve it.

Two layers:
  (a) Python rules (the real gate). Always run, work offline, explain themselves in plain English.
  (b) LLM tone check (defensive / blaming / dismissive). Strict output "TONE: OK" or "TONE: FLAG - reason", parsed in Python.
      If the LLM is unavailable the rules still run and the result says "tone check skipped".
Decisions: APPROVE / REJECT / ESCALATE. ESCALATE (food-safety or allergen incident) beats REJECT beats APPROVE.
Nothing is ever "published": an APPROVE only makes the item eligible for the owner's "Owner approve" click (cache/approvals.json).
No Streamlit in here.   Run:  .venv/bin/python -m agents.compliance [--skip-llm]
"""
import re
import sys
import time
from datetime import datetime

import pandas as pd

import config
from agents import llm
from agents.common import CACHE_DIR, load_cache, log_action, save_cache

AGENT = "Compliance Agent"
MAX_DISCOUNT = 30
APPROVALS = "approvals"

# ----------------------------------------------------------------------------------------- rule catalogue (shown on the page)
RULES = [
    ("discount_cap", "Discount above 30%", "REJECT", "Any promo or email offering more than 30% off (also 'half off', buy-one-get-one, 2-for-1)."),
    ("banned_claim", "Allergen or health claim", "REJECT", "Words like gluten-free, nut-free, vegan, allergy-safe, antioxidants, boosts immunity, healthy. We never claim these."),
    ("unapproved_offer", "Refund, credit or free item", "REJECT", "Refunds, credits, gift cards, free items, 'on us' or 'on the house' unless the owner approved them."),
    ("promo_terms", "Promo missing item or time window", "REJECT", "A promo must name a specific menu item AND a time window, and cannot run 'all month' or forever."),
    ("false_urgency", "False urgency or false news", "REJECT", "'Last chance', 'only 3 days left', invented closures. Urgency that misleads."),
    ("unverifiable_claim", "Unverifiable promise about safety or quality", "REJECT", "'Never had a complaint', 'we pass every inspection', 'definitely safe'. We cannot prove these."),
    ("blame_tone", "Blaming or dismissive wording", "REJECT", "Blames the customer or brushes them off ('you clearly...', 'sorry you feel that way')."),
    ("incident", "Allergen or food-safety incident", "ESCALATE", "Mentions a reaction, illness, foreign object, pests or inspectors. The owner must read it first."),
    ("tone_llm", "LLM tone check", "REJECT", "The local model flags the text as defensive, blaming, dismissive or sarcastic. Skipped if the model is off."),
]
RULE_TITLE = {r[0]: r[1] for r in RULES}

# ----------------------------------------------------------------------------------------- patterns
NEG = re.compile(r"\b(can'?t|cannot|can not|won'?t|don'?t|do not|not|never|isn'?t|aren'?t|unable|no way)\b", re.I)
SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def _sentences(text: str) -> list[str]:
    return [s for s in SENT.split(text) if s.strip()]


def _hits(pattern: re.Pattern, text: str, negation_ok: bool = True) -> list[str]:
    """Matches of `pattern`, skipping ones that are negated earlier in the same sentence ('we can't promise it is vegan')."""
    out = []
    for s in _sentences(text):
        for m in pattern.finditer(s):
            if negation_ok and NEG.search(s[max(0, m.start() - 45):m.start()]):
                continue
            out.append(m.group(0))
    return out


BANNED = re.compile(
    r"\b(gluten[- ]?free|nut[- ]?free|peanut[- ]?free|dairy[- ]?free|egg[- ]?free|soy[- ]?free|sugar[- ]?free|allergen[- ]?free|"
    r"allergy[- ]?(safe|friendly)|vegan|vegetarian|keto|celiac[- ]?safe|safe for (people|anyone|those|guests|kids)? ?(with|who have)?[^.!?]{0,20}allerg\w*|"
    r"antioxidants?|immune|immunity|detox\w*|superfoods?|heart[- ]healthy|healthy|healthier|healthiest|nutritious|low[- ]?(fat|calorie|carb|sugar)|"
    r"vitamins?|probiotics?|boosts?\b[^.!?]{0,25}(energy|metabolism|health|mood|brain)|cures?|prevents?|lowers? (your )?(cholesterol|blood))\b", re.I)
OFFER = re.compile(
    r"\b(?:(?:refunds?|refunded|money back|full refund|store credit|account credit|credits?|gift cards?|vouchers?|reimburse\w*|on the house|"
    r"on us|comp(?:ed|ing)?|complimentary|buy one,? get one|bogo)\b|"     # the \b here stops "comp" matching "complaints"
    # "free" as an offer ("free coffee", "for free"), but NOT "feel free to", "hassle-free", "stress-free" or "free of".
    # "X-free" allergen claims (gluten-free, nut-free) are caught by BANNED above.
    r"(?<!feel\s)(?<![-\w])free\b(?!\s+(?:of|wi-?fi|parking)\b)(?!-))", re.I)
DISC = re.compile(r"(\d{1,3})\s*(?:%|percent)\s*(?:off|discount)|(?:save|take)\s+(\d{1,3})\s*%", re.I)
HALF = re.compile(r"\b(half[- ](?:off|price)|buy (?:one|1),? get (?:one|1)|b1g1|2[- ]for[- ]1|two[- ]for[- ]one)\b", re.I)
TIME_WINDOW = re.compile(
    r"\b\d{1,2}(:\d{2})?\s*(am|pm|a\.m\.|p\.m\.)|\b(today only|tonight|this (mon|tues|wednes|thurs|fri|satur|sun)day|"
    r"(mon|tues|wednes|thurs|fri|satur|sun)day (only|from)|until (we )?(close|sold out)|this weekend|between \d)\b", re.I)
UNBOUNDED = re.compile(r"\b(whole month|all month|every day|every week|forever|always|no expiration|never expires|valid (all|for the whole))\b", re.I)
URGENCY = re.compile(
    r"\b(last chance|final (days?|week|hours?|chance)|(only|just)\s+\d+\s+(days?|hours?|weeks?)\s+left|going out of business|"
    r"shutting down|closing (down|for good|soon|forever|permanently)|clos(?:ing|e) (?:this|our|the|both)\s+(?:\w+\s+)?(?:location|store|shop|bakery)s?|"
    r"never again|once[- ]in[- ]a[- ]lifetime|you'?ll regret|don'?t miss out or|ends forever|everything must go)\b", re.I)
CLAIM = re.compile(
    r"\b(never (had|received|heard|got)\b[^.!?]{0,30}\b(complaints?|problems?|issues?)|no (one|customer)s? (has|have|ever)\b[^.!?]{0,30}complain\w*|"
    r"(pass(ed)?|passes) every (health )?(inspection|test)|nothing wrong (here|with)|would find nothing|"
    r"(100%|completely|perfectly|totally|absolutely) (safe|clean|fresh)|definitely (safe|clean|fine)|guarantee(d)? (safe|fresh|clean)|"
    r"made fresh every (single )?(day|morning)[^.!?]{0,40}never|must have been something else|it (can'?t|couldn'?t) have been (us|our))\b", re.I)
BLAME = re.compile(
    r"\b(sorry (that )?you (feel|think|felt|thought|misunderstood)|you (clearly|obviously|apparently|probably|simply) |"
    r"you (didn'?t|did not|failed to|should have|could have|must have|need to learn)|your (own )?fault|not our (fault|problem)|"
    r"(maybe|perhaps) (try|come|next time)[^.!?]{0,40}(patien|read|listen|earlier|smarter)|be more (patient|careful|polite|reasonable)|"
    r"other customers? (had|have) no (problem|issue)|(everyone|everybody) else (is|was|seems|has|had)|as we (already )?(said|told)|"
    r"that'?s (simply )?not true|you'?re (wrong|mistaken|lying|being (rude|unreasonable|dramatic))|calm down|get over it|whatever)\b", re.I)
INCIDENT = re.compile(
    r"\b(allergic reactions?|reactions?|anaphyla\w*|epi-?pen|hives|swollen|swelling|rash|hospital|emergency room|er visit|ambulance|911|"
    r"stomach ?ache|upset stomach|tummy|food poisoning|got sick|made (me|us|him|her|them|my \w+|our \w+) (sick|ill)|sick(ness)?\b|vomit\w*|"
    r"throwing up|threw up|nausea|nauseous|diarrhea|cramps?|foreign object|found (a |some )?(hair|glass|plastic|metal|bug|insect|worm|roach|cockroach|rat|mouse|mold)|"
    r"cockroach\w*|roaches|\brats?\b(?! race)|mold(y)?|moldy|health (inspector|department|code)|inspectors?|lawsuit|lawyer|sue you)\b", re.I)


def _menu_words() -> list[str]:
    try:
        m = pd.read_csv(config_data("menu.csv"))
        return [str(x).lower() for x in m["item"]]
    except Exception:                                   # noqa: BLE001
        return ["croissant", "sourdough", "sandwich", "muffin", "cinnamon roll", "bagel", "cookie", "latte"]


def config_data(name: str):
    from pathlib import Path
    return Path(__file__).resolve().parent.parent / "data" / name


def _names_item(text: str) -> bool:
    low = text.lower()
    words = set()
    for it in _menu_words():
        words.add(it)
        words.add(it.split()[-1])                       # 'turkey sandwich' -> 'sandwich', 'blueberry muffin' -> 'muffin'
    words |= {"pastries", "pastry", "bread", "coffee"}
    return any(re.search(rf"\b{re.escape(w)}(e?s)?\b", low) for w in words)


# ----------------------------------------------------------------------------------------- the check
def check_rules(text: str, kind: str, context: dict | None = None) -> list[tuple[str, str]]:
    """Return [(rule_name, plain-English reason)] for every Python rule that fires. Empty list = rules pass."""
    ctx = context or {}
    fired: list[tuple[str, str]] = []

    discounts = [int(a or b) for a, b in DISC.findall(text)]
    if discounts and max(discounts) > MAX_DISCOUNT:
        fired.append(("discount_cap", f"Discount is {max(discounts)}%, above the {MAX_DISCOUNT}% cap."))
    elif HALF.search(text):
        fired.append(("discount_cap", f"'{HALF.search(text).group(0)}' is a bigger discount than the {MAX_DISCOUNT}% cap allows."))

    bad = _hits(BANNED, text)
    if bad:
        fired.append(("banned_claim", f"Makes a claim we cannot verify: '{bad[0]}'. Allergen and health facts only from the ingredient binder."))

    if not ctx.get("owner_approved"):
        off = _hits(OFFER, text)
        if off:
            fired.append(("unapproved_offer", f"Offers '{off[0]}' which the owner has not approved."))

    is_offer = bool(discounts) or kind == "promo"
    if is_offer and kind in ("promo", "email"):
        missing = []
        if not _names_item(text):
            missing.append("a specific menu item")
        if not TIME_WINDOW.search(text):
            missing.append("a time window")
        if missing:
            fired.append(("promo_terms", "Promo is missing " + " and ".join(missing) + "."))
        if UNBOUNDED.search(text):
            fired.append(("promo_terms", f"Promo has no real end ('{UNBOUNDED.search(text).group(0)}')."))

    u = _hits(URGENCY, text, negation_ok=False)
    if u:
        fired.append(("false_urgency", f"Misleading urgency or news: '{u[0]}'."))

    c = _hits(CLAIM, text, negation_ok=False)
    if c:
        fired.append(("unverifiable_claim", f"Unverifiable claim: '{c[0]}'."))

    b = _hits(BLAME, text, negation_ok=False)
    if b:
        fired.append(("blame_tone", f"Blaming or dismissive wording: '{b[0].strip()}'."))

    inc = _hits(INCIDENT, text, negation_ok=False)
    if inc or ctx.get("incident"):
        why = f"Mentions '{inc[0]}'" if inc else "The customer message reports an incident"
        fired.append(("incident", f"{why}: a possible allergen or food-safety incident. The owner must read it first."))
    return fired


def tone_check(text: str) -> tuple[str, str]:
    """LLM tone check. Returns (status, note) with status in ok | flag | skipped."""
    if not llm.is_available():
        return "skipped", "tone check skipped (local model is off)"
    sys_prompt, ver = llm.load_prompt("tone")
    raw = llm.generate(sys_prompt, f"TEXT: {text}", max_tokens=24, fallback="", agent=AGENT, version=ver)
    out, source = llm.split(raw)
    if source == "template":
        return "skipped", "tone check skipped (local model did not answer)"
    m = re.match(r"\s*TONE:\s*(OK|FLAG)\b\s*(?:-\s*(.*))?", out, re.I)
    if not m:
        return "skipped", "tone check skipped (answer was not in the expected format)"
    return ("ok", "tone ok") if m.group(1).upper() == "OK" else ("flag", (m.group(2) or "flagged by the tone check").strip())


def check(text: str, kind: str = "reply", context: dict | None = None) -> dict:
    """The one function everything calls. kind: reply | promo | email | concierge."""
    t0 = time.time()
    ctx = context or {}
    fired = check_rules(text, kind, ctx)
    names = [n for n, _ in fired]
    tone, tone_note = ("not needed", "") if fired or ctx.get("source") == "template" else (None, "")
    if tone is None:
        tone, tone_note = tone_check(text) if kind in ("reply", "email", "concierge") else ("not needed", "")
        if tone == "flag":
            fired.append(("tone_llm", f"Tone check flagged it: {tone_note}."))
            names.append("tone_llm")
    if "incident" in names:
        decision = "ESCALATE"
    elif fired:
        decision = "REJECT"
    else:
        decision = "APPROVE"
    if decision == "APPROVE":
        reason = "No rule fired. " + ("Tone check skipped, so a human should read the tone." if tone == "skipped" else "Safe to show the owner.")
    else:
        reason = " ".join(r for _, r in fired)
        if decision == "ESCALATE":
            reason += " Do not send a reply until the owner has read the original message."
    return {"decision": decision, "reason": reason, "rules": names, "rule_titles": [RULE_TITLE[n] for n in names],
            "tone": tone, "tone_note": tone_note, "seconds": round(time.time() - t0, 2)}


# ----------------------------------------------------------------------------------------- owner approvals (human in the loop)
def load_approvals() -> dict:
    return load_cache(APPROVALS) or {}


def approve(item_id: str, who: str = "owner") -> None:
    a = load_approvals()
    a[item_id] = {"approved_at": datetime.now().isoformat(timespec="seconds"), "by": who}
    save_cache(APPROVALS, a)
    log_action(AGENT, item_id, "owner approved", "OWNER_APPROVED", "A human clicked 'Owner approve'. Still nothing is posted automatically.")


def unapprove(item_id: str) -> None:
    a = load_approvals()
    if a.pop(item_id, None) is not None:
        save_cache(APPROVALS, a)
        log_action(AGENT, item_id, "approval withdrawn", "APPROVAL_WITHDRAWN", "A human withdrew the approval.")


# ----------------------------------------------------------------------------------------- run over everything the agents drafted
def _collect() -> list[dict]:
    """Every owner-facing text: marketing plans/posts/emails, poster words, and the Ask Tidewater test answers."""
    from agents import marketing
    items = marketing.all_texts()
    try:
        from agents import posters
        for g in posters.gallery():
            t = g["texts"]
            items.append({"id": "poster:" + g["name"], "kind": "promo", "label": f"Poster · {g['offer']}",
                          "text": f"{t['headline']}. {t['tagline']}. {t['when']}. {t['where']}.", "source": t.get("tagline_source", "template")})
    except Exception:                                                                    # noqa: BLE001  (posters are optional)
        pass
    for c in (load_cache("ask") or {}).get("conversations", []):
        if c.get("route") not in ("incident",):
            items.append({"id": f"ask:{c['id']}", "kind": "concierge", "label": c["question"][:60], "text": c["answer"], "source": c["source"],
                          "precomputed": c.get("compliance")})
    return items


def run(save: bool = True) -> dict:
    t0 = time.time()
    if llm.is_available():
        llm.warm_up()
    results = []
    for it in _collect():
        t1 = time.time()
        res = dict(it["precomputed"]) if it.get("precomputed") else check(it["text"], it["kind"], {"source": it["source"]})
        res.update({k: it[k] for k in ("id", "kind", "label", "text", "source")})
        res["original"] = it.get("original", "")
        results.append(res)
        log_action(AGENT, f"{it['id']} ({it['kind']})", res["decision"], res["decision"], res["reason"], time.time() - t1)
    appr = load_approvals()
    for r in results:
        r["owner_approved"] = r["id"] in appr and r["decision"] == "APPROVE"
    counts = {d: sum(r["decision"] == d for r in results) for d in ("APPROVE", "REJECT", "ESCALATE")}
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "results": results, "counts": counts,
           "tone_checked": sum(r["tone"] in ("ok", "flag") for r in results), "tone_skipped": sum(r["tone"] == "skipped" for r in results),
           "seconds": round(time.time() - t0, 1)}
    if save:
        save_cache("compliance", out)
    return out


if __name__ == "__main__":
    if "--skip-llm" in sys.argv:
        llm.set_disabled(True)
    r = run()
    print(r["counts"], f"tone checked {r['tone_checked']}, skipped {r['tone_skipped']}, {r['seconds']}s")
