"""Reply Agent. Drafts replies to NON-urgent reviews. Urgent reviews never get a draft: they go to the owner.

Python decides who gets a draft, in what order, and cleans/limits the text. The LLM only writes the wording.
Reads cache/reviews.json. Writes cache/replies.json. Run:  .venv/bin/python -m agents.replies [--skip-llm]
No Streamlit in here.
"""
import hashlib
import re
import sys
import time
from datetime import datetime

import config
from agents import llm
from agents.common import load_cache, log_action, save_cache

AGENT = "Reply Agent"
MAX_WORDS = 60
ORDER = {"negative": 0, "neutral": 1, "positive": 2}      # most important replies first, so a time-limited run covers them


def template_reply(r: dict) -> str:
    """Safe wording used when the LLM is off. Written to pass the Compliance Agent."""
    themes = r.get("themes") or []
    if r["sentiment"] == "positive":
        extra = " The team will love hearing that." if "friendly staff" in themes else ""
        return f"Thank you so much for the kind words!{extra} We'll pass your note along to the team. See you soon! 🥐"
    if "slow service" in themes:
        return (f"Thanks for the feedback about the wait. Mornings are busy, and we're working on it. "
                f"Please email {config.OWNER_EMAIL} so the owner can follow up personally.")
    what = {"stale": "the stale food", "sold out": "finding us sold out", "pricing": "the price",
            "cleanliness": "the cleanliness"}
    topic = next((what[t] for t in themes if t in what), "your visit")
    if r["sentiment"] == "neutral":
        return (f"Thank you for the honest feedback about {topic}. We want every visit to be a good one. "
                f"Please email {config.OWNER_EMAIL} so the owner can follow up personally.")
    return (f"We're sorry about {topic}. That's not what we want for you. "
            f"Please email {config.OWNER_EMAIL} so the owner can follow up personally.")


def clean(text: str) -> str:
    """Python tidy-up of LLM output: drop quotes/labels, cap length at 60 words on a sentence boundary."""
    t = text.strip().strip('"“”').strip()
    t = re.sub(r"^(reply|response|draft)\s*:\s*", "", t, flags=re.I)
    words = t.split()
    if len(words) > MAX_WORDS:
        cut = " ".join(words[:MAX_WORDS])
        end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        t = cut[: end + 1] if end > 20 else cut
    return t


def _key(r: dict, version: int) -> str:
    return hashlib.sha1(f"{r['id']}|{r['comment']}|{version}".encode()).hexdigest()[:12]


def run(save: bool = True) -> dict:
    t0 = time.time()
    rev = load_cache("reviews")
    if not rev:
        raise RuntimeError("Run the Review Agent first (cache/reviews.json is missing).")
    prompt, ver = llm.load_prompt("reply")
    old = {d["key"]: d for d in (load_cache("replies") or {}).get("replies", []) if d.get("source") == "llm"}
    use_llm = llm.is_available()
    if use_llm:
        llm.warm_up()
        use_llm = llm.is_available()
    drafts, owner, budget = [], [], config.REPLY_LLM_MAX
    for r in sorted(rev["reviews"], key=lambda x: (ORDER.get(x["sentiment"], 3), x["id"])):
        if r["urgent"]:
            owner.append({"review_id": r["id"], "date": r["date"], "source": r["source"], "comment": r["comment"],
                          "reasons": r["urgent_reasons"]})
            log_action(AGENT, f"{r['id']} ({r['date']}, {r['source']})", "no draft written", "ESCALATE_TO_OWNER",
                       "Urgent review (food safety / allergen incident): the owner reads it first. No AI draft.")
            continue
        key = _key(r, ver)
        if use_llm and key in old:                                   # unchanged review, same prompt: reuse the earlier LLM draft
            d = dict(old[key]); d["reused"] = True; drafts.append(d); continue
        facts = (f"Review ({r['source']}, {r['rating']} stars): {r['comment']}\nSentiment: {r['sentiment']}\n"
                 f"Topics: {', '.join(r['themes']) or 'none'}\nLocation mentioned: {r['location_mention']}")
        t1 = time.time()
        fb = template_reply(r)
        if use_llm and budget > 0:
            raw = llm.generate(prompt, facts, max_tokens=90, fallback=fb, agent=AGENT, version=ver)
            budget -= 1
        else:
            raw = f"{llm.MARK} {fb}"
        text, source = llm.split(raw)
        text = clean(text) if source == "llm" else text
        d = {"key": key, "review_id": r["id"], "date": r["date"], "source_site": r["source"], "rating": r["rating"],
             "comment": r["comment"], "sentiment": r["sentiment"], "themes": r["themes"], "draft": text, "source": source,
             "prompt_version": ver, "seconds": round(time.time() - t1, 1)}
        drafts.append(d)
        log_action(AGENT, f"{r['id']} ({r['sentiment']}, {r['source']})", text, "REPLY_DRAFTED",
                   f"{'LLM' if source == 'llm' else 'Template'} wording, prompt v{ver}. Awaiting compliance check.", time.time() - t1)
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "prompt_version": ver, "replies": drafts,
           "owner_only": owner, "llm_drafts": sum(d["source"] == "llm" for d in drafts), "seconds": round(time.time() - t0, 1)}
    if save:
        save_cache("replies", out)
    return out


if __name__ == "__main__":
    if "--skip-llm" in sys.argv:
        llm.set_disabled(True)
    r = run()
    print(f"{len(r['replies'])} drafts ({r['llm_drafts']} by LLM), {len(r['owner_only'])} urgent routed to owner, {r['seconds']}s")
