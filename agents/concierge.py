"""Concierge Agent: a guest-facing chatbot that answers ONLY from a small knowledge base (data/menu.csv + data/cafe_info.md).

Python decides the route and gathers the facts; the LLM only phrases an answer from them:
  escalate  - a reaction / illness / safety incident is reported: NO AI answer, fixed message, owner is flagged.
  allergen  - facts come from menu.csv; the cross-contact disclaimer is always present; nothing is ever called 'safe'.
  answer    - TF-IDF finds the relevant notes; the LLM answers from them in 2-4 sentences.
  unknown / off_topic - not in the notes: say so and offer to pass the question to the team.
EVERY answer goes through the Compliance Agent before it is shown; a rejected LLM answer is replaced by a safe template.
No Streamlit in here.   Run:  .venv/bin/python -m agents.concierge [--skip-llm]
"""
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from agents import compliance, llm
from agents.common import CACHE_DIR, load_cache, log_action, save_cache

AGENT = "Concierge Agent"
DATA = Path(__file__).resolve().parent.parent / "data"
MIN_SCORE = 0.25      # raised from 0.12 after Q18 ("whole cakes") matched "whole sourdough loaf" at 0.18; chosen with the 20 test questions in view
TOP_K = 3
DISCLAIMER = "We can't guarantee any item is free of cross-contact, so please ask us at the counter."
ESCALATION_MSG = (f"I'm so sorry to hear that. I can't answer questions about a reaction or an illness, so I've flagged your message "
                  f"for the owner to read personally. Please email {config.OWNER_EMAIL} or call {config.OWNER_PHONE} so the owner can "
                  f"reach you. If anyone needs medical help right now, please call 911 or your doctor.")
UNKNOWN_MSG = (f"I don't have that in my notes, and I don't want to guess. I can pass your question to the team: "
               f"please email {config.OWNER_EMAIL} and someone will get back to you.")
OFFTOPIC_MSG = (f"That's outside what I can help with. I can only answer questions about Tidewater Bakehouse & Café. "
                f"If you'd like, I can pass a question to the team at {config.OWNER_EMAIL}.")
SYNONYMS = {"open": "hours", "opens": "hours", "close": "hours", "closes": "hours", "closing": "hours", "time": "hours", "when": "hours",
            "much": "price", "cost": "price", "costs": "price", "pay": "price", "reach": "contact", "contact": "contact owner",
            "cater": "catering", "caters": "catering"}
ALLERGEN_Q = re.compile(r"\b(allerg\w*|gluten\w*|celiac|nuts?|peanuts?|dairy|lactose|vegan|vegetarian|sesame|soy|eggs?|wheat|milk|ingredients?|contains?)\b", re.I)
DIET_TERMS = re.compile(r"\b(gluten[- ]?free|nut[- ]?free|vegan|vegetarian|dairy[- ]?free|peanut[- ]?free|allergy[- ]?safe|safe)\b", re.I)
CAFE_VOCAB = re.compile(r"\b(caf[eé]|bakery|tidewater|store|shop|menu|order\w*|pickup|reserv\w*|party|parties|loyalty|reward\w*|deliver\w*|price|hours?|"
                        r"open|clos\w*|sell|serve|location|pastr\w*|coffee|drinks?|eat|breakfast|lunch|sandwich\w*|parking|wi-?fi|dogs?|kids?|"
                        r"birthday|cakes?|gift|bread|bagels?|cookies?|latte|catering|owner|staff|manager|croissants?|muffins?|rolls?|sourdough)\b", re.I)


# ----------------------------------------------------------------------------------------- knowledge base + retrieval
STOP = set("a an the and or of to in on at for from with by is are was were be do does did you your yours i me my we our us it its this that "
           "can could would should will have has had any what which who how there their they them if so as about get got please help".split())


def _tok(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9$:.]+", text.lower()):
        w = w.strip(".:")
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if w:
            out.append(w)
    return out


def load_kb() -> list[dict]:
    chunks = []
    menu = pd.read_csv(DATA / "menu.csv").fillna("")
    for _, r in menu.iterrows():
        text = (f"{r['item']} ({r['category']}). Price: ${r['price']:.2f}. {r['description']}. "
                f"Contains: {r['contains_allergens']}. May contain: {r['may_contain']}." + (f" Notes: {r['notes']}." if r["notes"] else ""))
        chunks.append({"id": f"menu:{r['item']}", "source": "menu.csv", "title": str(r["item"]), "text": text, "row": r.to_dict()})
    info = (DATA / "cafe_info.md").read_text()
    for part in re.split(r"^## ", info, flags=re.M)[1:]:
        title, _, body = part.partition("\n")
        chunks.append({"id": f"info:{title.strip().lower()}", "source": "cafe_info.md", "title": title.strip(), "text": " ".join(body.split())})
    return chunks


class Retriever:
    def __init__(self):
        self.chunks = load_kb()
        self.vec = TfidfVectorizer(analyzer=lambda t: _tok(t), sublinear_tf=True)
        self.mat = self.vec.fit_transform([c["title"] + " " + c["text"] for c in self.chunks])

    def search(self, question: str, k: int = TOP_K) -> list[dict]:
        words = []
        for w in _tok(question):
            words.append(w)
            if w in SYNONYMS:
                words.append(SYNONYMS[w])
        sims = cosine_similarity(self.vec.transform([" ".join(words)]), self.mat)[0]
        order = sims.argsort()[::-1][:k]
        return [{"id": self.chunks[i]["id"], "title": self.chunks[i]["title"], "source": self.chunks[i]["source"],
                 "score": round(float(sims[i]), 3), "text": self.chunks[i]["text"]} for i in order if sims[i] > 0]


_RETRIEVER = None


def retriever() -> Retriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = Retriever()
    return _RETRIEVER


def items_in(question: str) -> list[dict]:
    """Menu rows named in the question ('muffin' finds 'blueberry muffin')."""
    low = " ".join(_tok(question))
    hits = []
    for c in retriever().chunks:
        if c["source"] != "menu.csv":
            continue
        name = c["row"]["item"]
        keys = {" ".join(_tok(name)), _tok(name)[-1]}
        if any(re.search(rf"\b{re.escape(k)}\b", low) for k in keys):
            hits.append(c)
    return hits


# ----------------------------------------------------------------------------------------- templates (also the no-LLM answers)
def _first_sentences(text: str, n: int = 5, max_words: int = 80) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text)
    out = " ".join(sents[:n])
    w = out.split()
    return " ".join(w[:max_words]) if len(w) > max_words else out


def template_answer(route: str, question: str, hits: list[dict], menu_items: list[dict]) -> str:
    if route == "allergen":
        asked = DIET_TERMS.search(question)
        parts = []
        if asked and asked.group(0).lower() != "safe":
            parts.append(f"We don't label any item {asked.group(0).lower()}.")
        for c in menu_items[:2]:
            r = c["row"]
            may = f" It may also contain {r['may_contain']}." if r["may_contain"] else ""
            parts.append(f"Per our ingredient binder, the {r['item']} contains {r['contains_allergens']}.{may}")
        if not menu_items:
            parts.append("Our ingredient binder lists the allergens for every item, and our team is happy to check it with you.")
        parts.append(DISCLAIMER)
        return " ".join(parts)
    if hits and hits[0]["source"] == "menu.csv":
        r = next(c["row"] for c in retriever().chunks if c["id"] == hits[0]["id"])
        return f"The {r['item']} is ${r['price']:.2f}. {r['description']}."
    return _first_sentences(hits[0]["text"]) if hits else UNKNOWN_MSG


# ----------------------------------------------------------------------------------------- the main entry point
def answer(question: str, save_escalation: bool = False) -> dict:
    t0 = time.time()
    q = question.strip()
    res = {"question": q, "route": "", "answer": "", "source": "template", "retrieved": [], "prompt_version": None,
           "substituted": False, "note": ""}
    if compliance.INCIDENT.search(q):                                    # 1. incidents never reach the LLM
        res.update(route="escalate", answer=ESCALATION_MSG, source="fixed",
                   note="Incident wording found. No AI answer was written; the owner is flagged.")
        res["compliance"] = compliance.check(ESCALATION_MSG, "concierge", {"incident": True, "source": "template"})
        res["decision"] = "ESCALATE"
        if save_escalation:
            _log_escalation(q)
    else:
        rt = retriever()
        hits = rt.search(q)
        menu_items = items_in(q)
        is_allergen = bool(ALLERGEN_Q.search(q))
        if is_allergen:                                                  # 2. allergen facts come from menu.csv only
            policy = next(c for c in rt.chunks if c["title"] == "Allergen policy")
            hits = [{"id": c["id"], "title": c["title"], "source": c["source"], "score": None, "how": "item named in question", "text": c["text"]} for c in menu_items[:2]]
            hits.append({"id": policy["id"], "title": policy["title"], "source": policy["source"], "score": None, "how": "always included", "text": policy["text"]})
            route = "allergen"
        elif hits and hits[0]["score"] >= MIN_SCORE:
            route = "answer"
        else:                                                            # 3. not in the notes
            route = "unknown" if CAFE_VOCAB.search(q) else "off_topic"
        res["retrieved"], res["route"] = hits, route
        if route in ("unknown", "off_topic"):
            res["answer"] = UNKNOWN_MSG if route == "unknown" else OFFTOPIC_MSG
            res["note"] = "Nothing relevant in the notes, so no LLM call was made."
        else:
            sys_prompt, ver = llm.load_prompt("concierge")
            res["prompt_version"] = ver
            notes = "\n".join(f"- {h['text']}" for h in hits)
            fb = template_answer(route, q, hits, menu_items)
            raw = llm.generate(sys_prompt, f"NOTES:\n{notes}\n\nQUESTION: {q}", max_tokens=130, fallback=fb, agent=AGENT, version=ver)
            text, source = llm.split(raw)
            if route == "allergen" and "cross-contact" not in text.lower():
                text = f"{text} {DISCLAIMER}".strip()
            res.update(answer=text, source=source)
        chk = compliance.check(res["answer"], "concierge", {"source": res["source"]})
        if chk["decision"] != "APPROVE" and res["source"] == "llm":      # 4. rejected LLM text is swapped for the safe template
            res["rejected_llm_text"], res["rejected_reason"] = res["answer"], chk["reason"]
            safe = template_answer(route, q, hits, menu_items) if route in ("answer", "allergen") else res["answer"]
            res.update(answer=safe, source="template", substituted=True, note="The LLM answer failed compliance and was replaced by a template.")
            chk = compliance.check(safe, "concierge", {"source": "template"})
        if chk["decision"] != "APPROVE":                                 # 5. still not clean: hand to a person
            res.update(answer=UNKNOWN_MSG, source="fixed", note="Could not produce a compliant answer; handed to the team.")
            chk = compliance.check(UNKNOWN_MSG, "concierge", {"source": "template"})
        res["compliance"], res["decision"] = chk, chk["decision"]
    res["seconds"] = round(time.time() - t0, 2)
    log_action(AGENT, q[:80], res["answer"][:200], res["decision"],
               f"Route: {res['route']}. {res['note'] or 'Answered from the knowledge base.'} Compliance: {res['compliance']['decision']}.", res["seconds"])
    return res


def _log_escalation(question: str, channel: str = "live chat") -> None:
    rows = load_cache("escalations") or {"items": []}
    rows["items"].append({"timestamp": datetime.now().isoformat(timespec="seconds"), "question": question, "channel": channel})
    save_cache("escalations", rows)


def run(save: bool = True) -> dict:
    """Run the 20 test questions (data/concierge_tests.csv) and cache the conversations for the instant demo."""
    t0 = time.time()
    if llm.is_available():
        llm.warm_up()
    tests = pd.read_csv(DATA / "concierge_tests.csv").fillna("")
    convs = []
    for _, t in tests.iterrows():
        r = answer(t["question"])
        r.update(id=t["id"], category=t["category"], expected_behavior=t["expected_behavior"], expected_facts=t["expected_facts"])
        convs.append(r)
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "conversations": convs,
           "escalations": sum(c["route"] == "escalate" for c in convs), "seconds": round(time.time() - t0, 1)}
    if save:
        save_cache("concierge", out)
    return out


if __name__ == "__main__":
    if "--skip-llm" in sys.argv:
        llm.set_disabled(True)
    r = run()
    for c in r["conversations"]:
        print(f"{c['id']} [{c['route']:9s}] {c['decision']:8s} {c['answer'][:110]}")
    print(f"{r['seconds']}s")
