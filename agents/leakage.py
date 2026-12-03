"""Leakage check for the sentiment model (evidence for the class paper).

1. STATIC: reads agents/review.py and confirms the model inputs (X_text, X_new) are built from the "comment" column only, and
   lists every line that touches "rating" (they must only be the leakage report, never a model input).
2. RATING-ONLY MODEL: how accurate a model would be if it DID use the rating. If this is ~100%, using rating would be leakage.
3. SHUFFLED LABELS: the same model, the same folds, but the labels randomly shuffled. A model that learns real language falls to
   about 33% (3 balanced classes). If it stayed high, something other than the text would be leaking the answer.
4. RATING WORDS IN THE TEXT: comments that spell out a star rating ("five stars"), which would be a weaker, indirect leak.
Writes cache/leakage.json.   Run:  .venv/bin/python -m agents.leakage
No Streamlit in here.
"""
import ast
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder

from agents import review
from agents.common import load_cache, log_action, save_cache

AGENT = "Leakage check"
ROOT = Path(__file__).resolve().parent.parent
SHUFFLES = [1, 2, 3]
STAR_WORDS = re.compile(r"\b(\d|one|two|three|four|five) ?(?:stars?|/ ?5)\b", re.I)


def static_check() -> dict:
    src = (ROOT / "agents" / "review.py").read_text()
    tree = ast.parse(src)
    inputs = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("X_text", "X_new") for t in node.targets):
            name = next(t.id for t in node.targets if isinstance(t, ast.Name))
            cols = sorted({n.attr for n in ast.walk(node.value) if isinstance(n, ast.Attribute) and n.attr in ("comment", "rating", "sentiment", "source", "date")})
            inputs[name] = cols
    rating_lines = [{"line": i, "code": ln.strip()} for i, ln in enumerate(src.splitlines(), 1)
                    if re.search(r"\.rating\b|\[\"rating\"\]", ln) and not ln.strip().startswith("#")]
    ok = bool(inputs) and all(cols == ["comment"] for cols in inputs.values())
    return {"model_inputs": inputs, "rating_lines": rating_lines, "passed": ok,
            "message": ("The model inputs X_text and X_new are built from the comment column only." if ok
                        else f"WARNING: model inputs use {inputs}")}


def run(save: bool = True) -> dict:
    t0 = time.time()
    train = pd.read_csv(ROOT / "data" / "reviews_train.csv")
    X, y = train.comment.astype(str).to_numpy(dtype=object), train.sentiment.to_numpy(dtype=object)
    cache = load_cache("reviews") or {}
    chosen = cache.get("chosen", "improved_lr")
    make, feats, model_name = (lambda: review.improved_pipeline("lr")), X, "word + char TF-IDF + logistic regression"
    if chosen == "embeddings":
        try:
            feats, make, model_name = review.embed_texts(list(X)), review.embedding_pipeline, "Ollama embeddings + logistic regression"
        except review.EmbeddingsUnavailable:
            model_name += " (the embeddings model was chosen on the Pi, but Ollama was not reachable here)"
    real = review.cross_validate(make, feats, y, review.SEED)
    shuffled = []
    for s in SHUFFLES:
        y_shuf = np.random.default_rng(s).permutation(y)
        shuffled.append(review.cross_validate(make, feats, y_shuf, review.SEED)["cv_accuracy"])
    rating_only = cross_val_score(LogisticRegression(max_iter=1000), OneHotEncoder().fit_transform(train[["rating"]]), y,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=review.SEED)).mean()
    stars = train[train.comment.str.contains(STAR_WORDS)]
    majority = train.sentiment.value_counts(normalize=True).max()
    reps = [m for m in cache.get("models", []) if m.get("key") == chosen]
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "static": static_check(), "model_tested": model_name,
           "chosen_key": chosen, "real_cv_accuracy": round(real["cv_accuracy"], 3), "real_fold_accuracies": [round(a, 3) for a in real["fold_accuracies"]],
           "repeat_mean_reported": round(reps[0]["repeat_mean"], 3) if reps and "repeat_mean" in reps[0] else None,
           "shuffled_accuracies": [round(a, 3) for a in shuffled], "shuffled_mean": round(float(np.mean(shuffled)), 3),
           "chance_level": round(float(majority), 3), "rating_only_accuracy": round(float(rating_only), 3),
           "star_words_in_text": {"count": int(len(stars)), "of": int(len(train)), "examples": stars.comment.head(3).tolist()},
           "seconds": round(time.time() - t0, 1)}
    out["verdict"] = ("No leakage found: the model never reads the rating, and with shuffled labels its accuracy falls to "
                      f"{100 * out['shuffled_mean']:.0f}% (chance is {100 * majority:.0f}%). The reported accuracy comes from the text."
                      if out["static"]["passed"] and out["shuffled_mean"] < majority + 0.12 else
                      "CHECK NEEDED: the shuffled-label accuracy is well above chance or the inputs include more than the comment.")
    log_action(AGENT, model_name, out["verdict"], "LEAKAGE_CHECK", f"real {out['real_cv_accuracy']}, shuffled {out['shuffled_mean']}, "
               f"rating-only {out['rating_only_accuracy']}", out["seconds"])
    if save:
        save_cache("leakage", out)
    return out


if __name__ == "__main__":
    r = run()
    print(r["static"]["message"])
    print("rating lines:", [x["line"] for x in r["static"]["rating_lines"]])
    print(f"model: {r['model_tested']}\nreal 5-fold accuracy: {r['real_cv_accuracy']}  shuffled labels: {r['shuffled_accuracies']} "
          f"(mean {r['shuffled_mean']}, chance {r['chance_level']})  rating-only model: {r['rating_only_accuracy']}")
    print("star words in text:", r["star_words_in_text"]["count"])
    print(r["verdict"], f"({r['seconds']}s)")
