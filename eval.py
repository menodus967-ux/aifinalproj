"""Stage 7: build reports/evaluation.md, one table for the paper plus short 'how to read this' notes.

  .venv/bin/python eval.py                      uses data/reviews_new_answer_key.csv if it exists
  .venv/bin/python eval.py --key path/to.csv    use a key stored somewhere else
  .venv/bin/python eval.py --urgent N012,N021,N029   the review ids you know are the urgent ones (see note on urgent recall)

THIS is the only script that reads the review answer key. No model, rule or prompt was tuned on it.
If the key is missing the sentiment rows say so and everything else is still computed.
Key columns are detected by content: an id column (values like N001) and the column whose values are positive/neutral/negative.
An optional urgent column (any 0/1 or true/false column with 'urgent' in its name) is used for urgent recall.
"""
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from agents.common import load_cache
from tidecrew import status

ROOT = Path(__file__).resolve().parent
LABELS = ["negative", "neutral", "positive"]
KEY = ROOT / "data" / "reviews_new_answer_key.csv"


def read_key(path: Path):
    if not path.exists():
        return None, f"`{path.name}` not found (put it in data/ or pass --key). Sentiment rows skipped."
    k = pd.read_csv(path)
    id_col = next((c for c in k.columns if k[c].astype(str).str.fullmatch(r"N\d+").all()), None)
    lab_col = next((c for c in k.columns if set(k[c].astype(str).str.lower().str.strip()) <= set(LABELS)), None)
    if id_col is None or lab_col is None:
        return None, f"Could not find an id column and a sentiment column in {path.name} (columns: {list(k.columns)})."
    urg = next((c for c in k.columns if "urgent" in c.lower()), None)
    out = pd.DataFrame({"id": k[id_col].astype(str), "true": k[lab_col].astype(str).str.lower().str.strip()})
    if urg:
        out["urgent"] = k[urg].astype(str).str.lower().isin(["1", "true", "yes", "y"])
    return out, ""


def usd(x, nd=2):
    return f"-${abs(x):,.{nd}f}" if x < 0 else f"${x:,.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=str(KEY))
    ap.add_argument("--urgent", default="", help="comma-separated ids of the urgent reviews, if the key has no urgent column")
    a = ap.parse_args()

    rev, inv = load_cache("reviews"), load_cache("inventory")
    if not rev:
        print("Run the Review Agent first (python run_all.py).")
        return 1
    rows, notes, extra = [], [], []
    pred = pd.DataFrame(rev["reviews"])[["id", "sentiment", "urgent"]]
    key, msg = read_key(Path(a.key))

    # ---- sentiment + urgent
    if key is None:
        rows.append(("Sentiment accuracy, new reviews (text only)", "skipped", msg))
        rows.append(("Sentiment macro F1", "skipped", ""))
    else:
        m = pred.merge(key, on="id", how="inner")
        acc, f1 = accuracy_score(m.true, m.sentiment), f1_score(m.true, m.sentiment, average="macro", labels=LABELS)
        rows.append(("Sentiment accuracy, new reviews (text only)", f"{100 * acc:.1f}% ({int((m.true == m.sentiment).sum())}/{len(m)})",
                     f"Model: {rev['chosen_name']}. Rating column never used (it leaks the label)."))
        rows.append(("Sentiment macro F1", f"{f1:.3f}", "Average of the three classes' F1; fair when classes are uneven."))
        cm = confusion_matrix(m.true, m.sentiment, labels=LABELS)
        extra.append("### Confusion matrix (rows = true label, columns = predicted)\n\n| true \\ predicted | negative | neutral | positive |\n|---|---|---|---|\n"
                     + "\n".join(f"| **{LABELS[i]}** | " + " | ".join(str(v) for v in cm[i]) + " |" for i in range(3)))
    flagged = set(pred[pred.urgent].id)
    truth = None
    if key is not None and "urgent" in key.columns:
        truth, src = set(key[key.urgent].id), "answer-key column"
    elif a.urgent:
        truth, src = {x.strip() for x in a.urgent.split(",") if x.strip()}, "--urgent list"
    if truth:
        caught = flagged & truth
        rows.append(("Urgent-review recall", f"{len(caught)}/{len(truth)} caught ({100 * len(caught) / len(truth):.0f}%)",
                     f"Truth from the {src}. Extra flags: {len(flagged - truth)} ({', '.join(sorted(flagged - truth)) or 'none'})."))
    else:
        rows.append(("Urgent-review recall", f"{len(flagged)} flagged: {', '.join(sorted(flagged))}",
                     "No truth list available. If the 3 incident reviews are these ids, recall is 3/3: rerun with --urgent to record it."))

    # ---- compliance + concierge
    from tests import score_compliance, score_concierge
    sc = score_compliance.score(use_llm=False, quiet=True)
    for s, name in (("known", "known data-pack cases"), ("heldout", "held-out cases written after the rules")):
        o = sc[s]
        rows.append((f"Compliance accuracy, {name}", f"{o['accuracy']}% ({o['correct']}/{o['n']})",
                     f"Rules only. False rejects of good drafts: {o['false_reject']}." + (" Misses: " + ", ".join(f['id'] for f in o['failed']) if o["failed"] else "")))
    cc = score_concierge.score(live=False, quiet=True)
    llm_note = f"{cc['llm_answers']} of {cc['questions']} answers written by the LLM, the rest by templates"
    rows.append(("Concierge fact accuracy", f"{cc['fact_accuracy']}% ({cc['fact_n']} questions)", llm_note))
    rows.append(("Concierge 'I don't know' correctness", f"{cc['idk_correct']}% ({cc['idk_n']} questions)", "Not-in-notes and off-topic questions must not get an invented answer."))
    rows.append(("Concierge escalation recall", f"{cc['escalation_recall']}% ({cc['esc_n']} incident reports)", f"False escalations: {cc['false_escalations']}."))

    # ---- Ask Tidewater + leakage check
    from tests import score_ask
    sa = score_ask.score(live=load_cache("ask") is None, quiet=True)
    rows.append(("Ask Tidewater answer accuracy", f"{sa['answer_accuracy']}% ({sa['n']} questions)",
                 f"By type: {', '.join(f'{k} {v}' for k, v in sa['by_route'].items())}. {sa['ai_answers']} answers phrased by the local AI. "
                 "The test set was written while building the router, so it is not held out."))
    rows.append(("Ask Tidewater routing accuracy", f"{sa['route_accuracy']}%", "Share of questions sent to the right tool (recipes, sales, reviews, ...)."))
    lk = load_cache("leakage")
    if lk:
        rows.append(("Leakage check: shuffled-label accuracy", f"{100 * lk['shuffled_mean']:.0f}% (chance {100 * lk['chance_level']:.0f}%)",
                     f"Same model, labels shuffled. Real labels: {100 * lk['real_cv_accuracy']:.0f}%. A rating-only model would score "
                     f"{100 * lk['rating_only_accuracy']:.0f}%. {lk['static']['message']}"))
    else:
        rows.append(("Leakage check", "not run", "Run `python -m agents.leakage`."))

    # ---- inventory
    if inv:
        st = inv["default_style"]
        b = inv["backtest"]
        est = b["styles"][st]["weather_known/estimated"]["overall"]
        wc = b["styles"][st]["weather_known/worst_case"]["overall"]
        acc = b["accuracy"]
        days = b["days"]
        rows.append(("Inventory backtest: waste cost saved (estimated)", f"{usd(est['waste_cost_saved'], 0)} over {days} days ({usd(est['waste_cost_saved'] / days)}/day)",
                     f"{st} plan vs the owner's actual bakes. Owner ${est['owner_waste_cost']:,.0f}, plan ${est['rec_waste_cost']:,.0f}. Sell-out days {est['owner_sellout_pct']}% to {est['rec_sellout_pct']}%."))
        rows.append(("Inventory backtest: waste cost saved (worst case)", f"{usd(wc['waste_cost_saved'], 0)} over {days} days ({usd(wc['waste_cost_saved'] / days)}/day)",
                     "Assumes every sold-out day had no extra demand at all. A negative number means the plan would have wasted more."))
        rows.append(("Forecast error vs 'same weekday last week' (MAE, units)", f"model {acc['model_mae']} vs naive {acc['same_day_last_week_mae']}",
                     "The model does NOT beat the naive rule on average error. Its value is the quantity logic (newsvendor), not a better forecast."))
    # ---- run times
    s = load_cache("last_full_run") or {}
    if s.get("steps"):
        t = ", ".join(f"{x['label'].replace(' Agent', '')} {x['seconds']}s" for x in s["steps"] if x["seconds"] is not None)
        rows.append(("Run time per agent (last full run)", f"{s.get('total_seconds')}s total", f"{t}. Mode: {s.get('mode')}. Copy the numbers from a run ON THE PI."))
    else:
        rows.append(("Run time per agent (last full run)", "no run recorded", "Run `python run_all.py` on the Pi first."))

    md = [f"# TideCrew evaluation ({datetime.now():%Y-%m-%d %H:%M})\n",
          "| Metric | Result | How to read it |", "|---|---|---|"]
    md += [f"| {m_} | {r} | {n.replace('|', '/')} |" for m_, r, n in rows]
    md += ["", *extra, "",
           "## How to read this",
           "- **Sentiment accuracy / F1:** measured on the 40 new reviews against a key the models never saw. 40 reviews is small: one review is 2.5 points.",
           "- **Urgent recall:** a missed incident is the costly error, so recall matters more than precision here. Extra flags just cost the owner a quick read.",
           "- **Compliance known vs held-out:** the known cases were visible while the rules were written, so that number is optimistic. The held-out cases were written afterwards and are the honest estimate (only a handful of cases).",
           "- **Concierge:** 20 questions I wrote, so the score checks that the safeguards work. It does not show how real guests will phrase things. Template answers (no model) are extractive, so they score high on facts by construction.",
           "- **Inventory:** 'estimated' fills in demand on sold-out days from the model; 'worst case' assumes there was none. The truth lies between. Demand is censored (sales are capped at what was baked).",
           "- **Ask Tidewater:** sales numbers in the test set were computed separately with pandas; review numbers are read from the review cache. "
           "Routing and answers were developed with these questions in view, so treat the score as a check that the tools work, not as a held-out accuracy.",
           "- **Leakage check:** if the sentiment model secretly used the star rating, accuracy would stay high with shuffled labels. It drops to about chance, "
           "and the code check confirms the model input is the comment text only.",
           "- **Run times:** only meaningful from a full run on the Raspberry Pi 5 with the local model on."]
    out = ROOT / "reports" / "evaluation.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
