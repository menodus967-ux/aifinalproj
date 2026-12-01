"""Review Agent: classify reviews, tag themes, flag urgent ones, and link complaints to the bake data.

No Streamlit in this file. Run it with:   python -m agents.review

WHAT IT DOES
 1. SENTIMENT (positive / neutral / negative) from the comment TEXT ONLY.
      !!! The rating column is NEVER used. In the training file the rating decides the label perfectly
      (1-2 = negative, 3 = neutral, 4-5 = positive), so a model that saw it would score 100% and learn
      nothing about language. That is data leakage. The code below only reads the "comment" column. !!!
    Several models are compared with the SAME 5-fold stratified cross-validation:
      baseline    TF-IDF word 1-2 grams + logistic regression
      improved    word 1-2 grams + character 2-5 grams (char_wb), logistic regression or LinearSVC,
                  with the regularisation strength C tuned by an INNER cross-validation (nested CV),
                  so the test folds never influence the tuning
      embeddings  (optional) Ollama's local nomic-embed-text vectors + logistic regression;
                  skipped with a clear message if Ollama or the model is not available
    The best model (CV accuracy, macro F1 breaks ties) is retrained on all labeled reviews and used on
    data/reviews_new.csv. The answer key for the new reviews is never opened here.
 2. THEMES by keyword rules with word boundaries (so "donut" never matches "nut").
 3. URGENT = a food-safety or allergen INCIDENT (reaction, hives, EpiPen, vomiting, food poisoning,
    pests, mold, ...). Urgent reviews go to the owner and never get an auto-drafted reply (Stage 4).
    A softer tier, WATCH, marks allergen talk in a non-positive review ("no allergen info", "nobody could
    tell me if it has nuts"). It is not an incident, but the owner should see it. Praise such as
    "great gluten-free options" is neither.
 4. LINK TO THE BAKE DATA: stale complaints point to over-baking, sold-out complaints to under-baking.
    The reviews file has no location column, so complaints are tied to the bakery's numbers through
    the review DATE (weather that day, weekday vs weekend), which every review has. Location is read
    from the text only where a review names a shop (few do).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import warnings

os.environ.setdefault("PYTHONWARNINGS", "ignore")           # keeps scipy/sklearn warnings out of the worker processes

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from agents.common import CACHE_DIR, log_action, save_cache
from config import OLLAMA_URL
from tidecrew.data import DATA_DIR

CACHE_NAME = "reviews"                  # -> cache/reviews.json (the Reviews page reads this file)
SEED = 42
LABELS = ["negative", "neutral", "positive"]
EMBED_MODEL = os.getenv("TIDECREW_EMBED_MODEL", "nomic-embed-text")
C_GRID = [0.03, 0.1, 0.3, 1, 3, 10, 30]
REPEAT_SEEDS = [42, 43, 44]       # seed 42 = the main 5-fold run; the other two check that the ranking is not luck
warnings.filterwarnings("ignore")                           # sklearn convergence chatter


# =============================================================================== THEMES
def _rx(*patterns: str) -> re.Pattern:
    return re.compile("|".join(patterns), re.IGNORECASE)


THEMES = {
    "slow service": _rx(r"\bslow(ly)?\b", r"\bwait(ed|ing)?\b", r"\bqueue\b", r"\bforever\b", r"\bline out the door\b",
                        r"\blong (line|wait)s?\b", r"\b\d+\s*(minutes?|mins?)\b", r"\bonly one (register|barista|cashier)\b",
                        r"\bstretched thin\b", r"\bone barista\b"),
    "stale": _rx(r"\bstale\b", r"\bsoggy\b", r"\bmushy\b", r"\bday[- ]?old\b", r"\bdays old\b", r"\byesterday\b",
                 r"\bhard as a rock\b", r"\brock hard\b", r"\bdry\b", r"\bcardboard\b", r"\bleft ?overs?\b",
                 r"\bnot fresh\b", r"\bsitting since\b", r"\bsad\b.{0,30}\bcase\b"),
    "sold out": _rx(r"\bsold[- ]?out\b", r"\bout of (?!soap|paper|napkins|the door|town)", r"\bran out\b", r"\brun out\b",
                    r"\bsells? out\b", r"\bnothing left\b", r"\bnone left\b", r"\ball gone\b", r"\b(was|were) gone\b",
                    r"\bpicked over\b", r"\bempty\b.{0,15}\bcase\b", r"\bcase (was|were) empty\b"),
    "pricing": _rx(r"\bpric(e|es|ed|ey|ing)\b", r"\boverpriced\b", r"\bexpensive\b", r"\bcosts?\b", r"\$\s?\d", r"\brip[- ]?off\b",
                   r"\bsteep\b", r"\bcheap(er)?\b", r"\badds? up\b"),
    "cleanliness": _rx(r"\bdirty\b", r"\bfilthy\b", r"\bclean(ed|ing|liness)?\b", r"\bspotless\b", r"\bsticky\b", r"\btrash\b",
                       r"\bgarbage\b", r"\bbathroom\b", r"\brestroom\b", r"\bflies\b", r"\bsmells?\b", r"\bsour milk\b",
                       r"\bwiped\b", r"\bmessy\b", r"\bsoap\b", r"\bgrimy\b"),
    "allergen": _rx(r"\ballerg\w*", r"\bnuts?\b", r"\bpeanuts?\b", r"\btree nuts?\b", r"\bgluten\b", r"\bdairy\b", r"\bceliac\b",
                    r"\bvegan\b", r"\bingredients?\b", r"\bcross[- ]contact\b", r"\beggs?\b"),
    "friendly staff": _rx(r"\bfriendl(y|iness)\b", r"\bremember(s|ed)? (my|our) order\b", r"\bsmil(e|ed|es|ing)\b",
                          r"\b(staff|crew|team|cashier|barista|baristas|owner|server|people)\b[^.!?]{0,40}\b(nice|kind|sweet|lovely|helpful|attentive|welcoming|warm|cheery|wonderful|amazing)\b",
                          r"\b(nice|kind|sweet|lovely|helpful|attentive|welcoming|warm|cheery)\b[^.!?]{0,15}\b(staff|crew|team|cashier|barista|baristas|owner|people)\b"),
}


def tag_themes(text: str) -> list[str]:
    return [name for name, rx in THEMES.items() if rx.search(text)]


# =============================================================================== URGENT / WATCH
# Incident language only. Plain allergen words (nut, gluten, allergy) are NOT enough: they appear in praise
# like "great gluten-free options" and in neutral questions. Those reviews get the softer WATCH tier instead.
URGENT_RULES = {
    "allergic reaction": _rx(r"\ballergic reactions?\b", r"\banaphyla\w*", r"\bepi[- ]?pen\b", r"\bhives\b", r"\bswollen\b",
                             r"\bswelling\b", r"\bhad a reaction\b", r"\breacted\b",
                             r"\b(allerg\w*)\b[^.!?]{0,60}\b(reaction|rash|hospital)\b"),
    "illness after eating": _rx(r"\bfood[- ]?poisoning\b", r"\bfoodborne\b", r"\b(threw|throwing|throw) up\b", r"\bvomit\w*",
                                r"\bdiarrh?ea\b", r"\bnause(a|ous|ated)\b", r"\bcramps?\b",
                                r"\bstomach ?(ache|pain|cramps|bug|upset)\b", r"\bupset stomach\b",
                                r"\b(got|get|gotten|made|makes|make|felt|feel|feeling|am|was|were|been) (me |us |him |her |them |so |really |very |violently |terribly )*sick\b(?! of\b)(?! and tired\b)"),
    "medical care": _rx(r"\bhospital\b", r"\bemergency room\b", r"\burgent care\b", r"\bambulance\b", r"\b911\b", r"\bparamedics?\b"),
    "pests / hygiene": _rx(r"\bcockroach\w*", r"\broach(es)?\b", r"\brodents?\b", r"\bmice\b", r"\bmouse\b", r"\brats?\b(?! race)",
                           r"\bmaggots?\b", r"\bbugs? (in|on)\b", r"\bpests?\b", r"\binfest\w*",
                           r"\bhealth (department|inspector|inspection|code)\b"),
    "unsafe food": _rx(r"\bmold(y)?\b", r"\bmouldy\b", r"\bspoiled\b", r"\brotten\b", r"\bcontaminat\w*", r"\bundercooked\b",
                       r"\braw (turkey|chicken|meat|eggs?|dough|center|inside|in the middle)\b", r"\bslimy\b",
                       r"\bhair in (my|the)\b", r"\bfound (a )?hair\b", r"\bpiece of (plastic|metal|glass)\b", r"\bglass in\b"),
}
ER_CASE_SENSITIVE = re.compile(r"\b(the )?ER\b")
NEGATION = re.compile(r"\b(no|not|never|nobody|didn'?t|did not|don'?t|do not|without|zero)\b[^.!?]{0,25}$", re.IGNORECASE)
ALLERGEN_WORDS = THEMES["allergen"]


def urgent_reasons(text: str) -> list[str]:
    """Which incident rules fire? A negation just before the match ('no cockroaches') cancels it."""
    found = []
    for name, rx in URGENT_RULES.items():
        for m in rx.finditer(text):
            if not NEGATION.search(text[max(0, m.start() - 30):m.start()]):
                found.append(f"{name}: '{m.group(0).strip()}'")
                break
    if ER_CASE_SENSITIVE.search(text):
        found.append("medical care: 'ER'")
    return found


def is_watch(text: str, sentiment: str) -> bool:
    """Allergen talk in a review that is not positive (and not already urgent)."""
    return sentiment != "positive" and bool(ALLERGEN_WORDS.search(text))


# location: only counted when the text names a shop ("Beach location", "the Downtown counter").
LOC_RX = {"Beach": re.compile(r"\bbeach (location|shop|store|caf[eé]|branch|counter|crew|team|staff|spot)\b|\bat the beach\b(?! (after|before|all|today))", re.I),
          "Downtown": re.compile(r"\bdowntown (location|shop|store|caf[eé]|branch|counter|crew|team|staff|spot)\b|\bat downtown\b", re.I)}


def mentioned_location(text: str) -> str:
    hit = [k for k, rx in LOC_RX.items() if rx.search(text)]
    return hit[0] if len(hit) == 1 else "Not stated"


# =============================================================================== MODELS
def _clf(kind: str, c: float = 1.0):
    return LinearSVC(C=c) if kind == "svc" else LogisticRegression(C=c, max_iter=2000)


def baseline_pipeline() -> Pipeline:
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=2000))])


def improved_pipeline(kind: str) -> GridSearchCV:
    """word + char features, C chosen by an inner 3-fold CV on whatever training data it is given."""
    feats = FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                          ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2))])
    pipe = Pipeline([("feats", feats), ("clf", _clf(kind))])
    return GridSearchCV(pipe, {"clf__C": C_GRID}, cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                        scoring="accuracy", n_jobs=-1)


def embedding_pipeline() -> GridSearchCV:
    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=3000))])
    return GridSearchCV(pipe, {"clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 1]},
                        cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="accuracy", n_jobs=-1)


def _confidence(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X).max(axis=1)
    d = model.decision_function(X)
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).max(axis=1)


def cross_validate(make_model, X, y: np.ndarray, seed: int = SEED) -> dict:
    """5 stratified folds (the SAME folds for every model at a given seed). Returns accuracy per fold and out-of-fold predictions."""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = np.empty(len(y), dtype=object)
    accs, chosen_c = [], []
    for tr, te in skf.split(np.zeros(len(y)), y):
        m = make_model().fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
        accs.append(float((oof[te] == y[te]).mean()))
        if hasattr(m, "best_params_"):
            chosen_c.append(m.best_params_["clf__C"])
    cm = confusion_matrix(y, oof, labels=LABELS)
    p, r, f, _ = precision_recall_fscore_support(y, oof, labels=LABELS, zero_division=0)
    return {"cv_accuracy": float(np.mean(accs)), "cv_std": float(np.std(accs)), "fold_accuracies": accs,
            "macro_f1": float(f1_score(y, oof, average="macro")), "confusion": cm.tolist(), "labels": LABELS,
            "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])} for i, l in enumerate(LABELS)},
            "chosen_C_per_fold": chosen_c, "oof": oof}


# --------------------------------------------------------------------------- optional: Ollama embeddings
class EmbeddingsUnavailable(Exception):
    pass


def embed_texts(texts: list[str]) -> np.ndarray:
    """Vectors from Ollama's local nomic-embed-text (POST /api/embed). Cached on disk by text hash.
    Raises EmbeddingsUnavailable with a plain-English reason if Ollama or the model is missing."""
    cache_path = CACHE_DIR / "embeddings_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    key = lambda t: hashlib.sha1(f"{EMBED_MODEL}|{t}".encode()).hexdigest()
    todo = [t for t in dict.fromkeys(texts) if key(t) not in cache]
    if todo:
        try:
            tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3).json()
        except Exception:
            raise EmbeddingsUnavailable(f"Ollama is not reachable at {OLLAMA_URL}")
        names = [m.get("name", "") for m in tags.get("models", [])]
        if not any(n == EMBED_MODEL or n.startswith(EMBED_MODEL + ":") for n in names):
            raise EmbeddingsUnavailable(f"model '{EMBED_MODEL}' is not installed (run: ollama pull {EMBED_MODEL})")
        for i in range(0, len(todo), 16):
            batch = todo[i:i + 16]
            try:      # nomic-embed-text expects a task prefix; "classification:" is the one meant for this use
                resp = requests.post(f"{OLLAMA_URL}/api/embed", timeout=180,
                                     json={"model": EMBED_MODEL, "input": ["classification: " + t for t in batch]})
                resp.raise_for_status()
                vecs = resp.json()["embeddings"]
            except Exception as e:
                raise EmbeddingsUnavailable(f"embedding request failed ({type(e).__name__})")
            for t, v in zip(batch, vecs):
                cache[key(t)] = v
        CACHE_DIR.mkdir(exist_ok=True)
        cache_path.write_text(json.dumps(cache))
    return np.array([cache[key(t)] for t in texts], dtype=float)


# =============================================================================== LINK TO THE BAKE DATA
def link_to_operations(rev: pd.DataFrame, sales: pd.DataFrame) -> dict:
    """Stale complaints should follow waste (over-baking); sold-out complaints should follow sell-outs
    (under-baking). Complaint = the theme appears in a review that is NOT positive.
    Reviews carry a date, so they are matched to that day's weather and to weekday vs weekend."""
    food = sales[sales["item"] != "latte"].copy()
    food["date"] = pd.to_datetime(food["date"])
    food["daytype"] = np.where(food.date.dt.dayofweek >= 5, "weekend", "weekday")
    food["sold_out"] = food.units_sold >= food.units_produced
    days = food.drop_duplicates("date")
    n_days_weather = days.weather.value_counts().to_dict()
    n_days_type = days.daytype.value_counts().to_dict()

    def pct_waste(g):
        return 100 * g.units_wasted.sum() / g.units_produced.sum()
    rev = rev.copy()
    rev["date"] = pd.to_datetime(rev["date"])
    rev["weather"] = rev.date.map(days.set_index("date").weather)
    rev["daytype"] = np.where(rev.date.dt.dayofweek >= 5, "weekend", "weekday")
    comp = rev[rev.sentiment != "positive"]
    stale = comp[comp.themes.apply(lambda t: "stale" in t)]
    sold = comp[comp.themes.apply(lambda t: "sold out" in t)]

    def rate(df, col, n_days):   # complaints per 10 days of that kind
        return {k: round(10 * int((df[col] == k).sum()) / max(n_days.get(k, 1), 1), 2) for k in n_days}

    out = {
        "period": [days.date.min().strftime("%Y-%m-%d"), days.date.max().strftime("%Y-%m-%d")],
        "complaints": {"stale": int(len(stale)), "sold_out": int(len(sold))},
        "days": {"weather": n_days_weather, "daytype": n_days_type},
        "stale_by_weather": {"count": stale.weather.value_counts().to_dict(), "per_10_days": rate(stale, "weather", n_days_weather)},
        "sold_out_by_daytype": {"count": sold.daytype.value_counts().to_dict(), "per_10_days": rate(sold, "daytype", n_days_type)},
        "stale_by_daytype": {"count": stale.daytype.value_counts().to_dict(), "per_10_days": rate(stale, "daytype", n_days_type)},
        "waste_pct_by_weather": {k: round(pct_waste(g), 1) for k, g in food.groupby("weather")},
        "waste_pct_by_daytype": {k: round(pct_waste(g), 1) for k, g in food.groupby("daytype")},
        "waste_pct_by_location": {k: round(pct_waste(g), 1) for k, g in food.groupby("location")},
        "sellout_pct_by_daytype": {k: round(100 * g.sold_out.mean(), 1) for k, g in food.groupby("daytype")},
        "sellout_pct_by_location": {k: round(100 * g.sold_out.mean(), 1) for k, g in food.groupby("location")},
        "by_location_stated": {loc: {"stale": int((stale.location_mention == loc).sum()), "sold_out": int((sold.location_mention == loc).sum())}
                               for loc in ["Beach", "Downtown", "Not stated"]},
    }
    return out


# =============================================================================== RUN
def _clean_row(r: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}


def run(sales: pd.DataFrame | None = None, save: bool = True) -> dict:
    t0 = time.time()
    if sales is None:
        from tidecrew.data import load_sales
        sales = load_sales()
    train = pd.read_csv(DATA_DIR / "reviews_train.csv")
    new = pd.read_csv(DATA_DIR / "reviews_new.csv")            # NOTE: reviews_new_answer_key.csv is never read here
    X_text = train.comment.astype(str).to_numpy(dtype=object)    # <- TEXT ONLY. "rating" is not used anywhere below.
    y = train.sentiment.to_numpy(dtype=object)
    X_new = new.comment.astype(str).to_numpy(dtype=object)

    # ---- the leakage check, shown so the numbers back up the rule (this is NOT a model feature)
    bucket = train.rating.map(lambda r: "negative" if r <= 2 else ("neutral" if r == 3 else "positive"))
    leakage = {"rating_matches_label": int((bucket == train.sentiment).sum()), "of": int(len(train))}

    # ---- candidate models, all on the same folds
    specs = [("baseline", "Baseline: word TF-IDF (1-2) + logistic regression", baseline_pipeline, X_text, X_new),
             ("improved_lr", "Improved: word + char TF-IDF + logistic regression (C tuned)", lambda: improved_pipeline("lr"), X_text, X_new),
             ("improved_svc", "Improved: word + char TF-IDF + LinearSVC (C tuned)", lambda: improved_pipeline("svc"), X_text, X_new)]
    emb_status = {"key": "embeddings", "name": f"Ollama embeddings ({EMBED_MODEL}) + logistic regression", "status": "skipped", "reason": ""}
    try:
        E = embed_texts(list(X_text) + list(X_new))
        specs.append(("embeddings", emb_status["name"], embedding_pipeline, E[:len(X_text)], E[len(X_text):]))
    except EmbeddingsUnavailable as e:
        emb_status["reason"] = str(e)

    models, results = [], {}
    for key, name, make, Xtr, Xte in specs:
        cv = cross_validate(make, Xtr, y, REPEAT_SEEDS[0])                 # the main run: 5-fold, seed 42
        reps = [cv["cv_accuracy"]] + [cross_validate(make, Xtr, y, sd)["cv_accuracy"] for sd in REPEAT_SEEDS[1:]]
        cv["repeat_accuracies"], cv["repeat_mean"] = reps, float(np.mean(reps))
        results[key] = (cv, make, Xtr, Xte)
        models.append({"key": key, "name": name, "status": "ok", **{k: v for k, v in cv.items() if k != "oof"}})
    if emb_status["reason"]:
        models.append(emb_status)

    # With only 150 reviews one 5-fold split is noisy (a few points either way). The model is therefore chosen on the
    # mean over three different 5-fold splits; macro F1 of the main run breaks ties. Every model sees the same splits.
    best_key = max(results, key=lambda k: (round(results[k][0]["repeat_mean"], 4), results[k][0]["macro_f1"]))
    cv, make, Xtr, Xte = results[best_key]
    final = make().fit(Xtr, y)                                     # retrain on all 150 labeled reviews
    pred, conf = final.predict(Xte), _confidence(final, Xte)

    # ---- tag the new reviews
    rows = []
    for (_, r), s, c in zip(new.iterrows(), pred, conf):
        reasons = urgent_reasons(r.comment)
        rows.append(_clean_row({"id": r["id"], "date": r["date"], "source": r.source, "rating": int(r.rating), "comment": r.comment,
                                "sentiment": s, "confidence": round(float(c), 3), "themes": tag_themes(r.comment),
                                "urgent": bool(reasons), "urgent_reasons": reasons,
                                "watch": (not reasons) and is_watch(r.comment, s), "location_mention": mentioned_location(r.comment)}))
    train_rows = []
    for _, r in train.iterrows():
        reasons = urgent_reasons(r.comment)
        train_rows.append(_clean_row({"id": r["id"], "date": r["date"], "comment": r.comment, "sentiment": r.sentiment,
                                      "themes": tag_themes(r.comment), "urgent": bool(reasons), "urgent_reasons": reasons,
                                      "watch": (not reasons) and is_watch(r.comment, r.sentiment), "location_mention": mentioned_location(r.comment)}))

    oof = cv["oof"]
    words = train.comment.str.split().str.len().to_numpy()
    by_len = {}
    for label, mask in (("1-3 words", words <= 3), ("4-10 words", (words > 3) & (words <= 10)), ("11+ words", words > 10)):
        by_len[label] = {"n": int(mask.sum()), "accuracy": round(float((oof[mask] == y[mask]).mean()), 3) if mask.any() else None}
    errors = [{"id": train.id[i], "comment": train.comment[i], "true": y[i], "predicted": oof[i]} for i in np.where(oof != y)[0]]
    all_rev = pd.DataFrame(train_rows + rows)[["date", "sentiment", "themes", "location_mention"]]
    result = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "train": {"n": int(len(train)), "class_counts": {k: int(v) for k, v in train.sentiment.value_counts().items()}, "rating_leakage": leakage},
        "new": {"n": int(len(new)), "date_range": [new.date.min(), new.date.max()]},
        "models": models, "chosen": best_key, "chosen_name": next(m["name"] for m in models if m["key"] == best_key),
        "chosen_c": float(final.best_params_["clf__C"]) if hasattr(final, "best_params_") else None,
        "errors": errors, "accuracy_by_length": by_len, "reviews": rows, "train_reviews": train_rows,
        "urgent_in_train": [{"id": r["id"], "comment": r["comment"], "why": r["urgent_reasons"]} for r in train_rows if r["urgent"]],
        "location_coverage": {"train_named": int(sum(r["location_mention"] != "Not stated" for r in train_rows)), "train_n": len(train_rows),
                              "new_named": int(sum(r["location_mention"] != "Not stated" for r in rows)), "new_n": len(rows)},
        "link": link_to_operations(all_rev, sales),
    }
    secs = time.time() - t0
    result["seconds"] = round(secs, 1)
    if save:
        save_cache(CACHE_NAME, result)
        mix = pd.Series(pred).value_counts().to_dict()
        n_urg = sum(r["urgent"] for r in rows)
        log_action("Review Agent", f"{len(new)} new reviews; model trained on {len(train)} labeled reviews (text only)",
                   f"{mix.get('positive', 0)} positive / {mix.get('neutral', 0)} neutral / {mix.get('negative', 0)} negative; "
                   f"{n_urg} URGENT; model {result['chosen_name']}, CV accuracy {cv['cv_accuracy']:.1%}",
                   "CLASSIFIED", "Python classifier and keyword rules; LLM not used", secs)
        for r in rows:
            if r["urgent"]:
                log_action("Review Agent", f"{r['id']} ({r['date']}, {r['source']})", f"URGENT: {'; '.join(r['urgent_reasons'])}",
                           "ESCALATE_TO_OWNER", "Food-safety or allergen incident language. No auto-drafted reply.", 0.0)
    return result


def _print_report(r: dict) -> None:
    print(f"\nReview Agent finished in {r['seconds']}s -> cache/reviews.json\n")
    print(f"Rating leakage check (not used as a feature): rating matches the label in {r['train']['rating_leakage']['rating_matches_label']} of {r['train']['rating_leakage']['of']} training reviews.\n")
    print(f"{'Model':<66}{'5-fold':>8}{'+/-':>7}{'macro F1':>10}{'3 splits':>10}")
    for m in r["models"]:
        if m["status"] == "ok":
            mark = "  <- chosen" if m["key"] == r["chosen"] else ""
            print(f"{m['name']:<66}{m['cv_accuracy']:>8.1%}{m['cv_std']:>7.3f}{m['macro_f1']:>10.3f}{m['repeat_mean']:>10.1%}{mark}")
        else:
            print(f"{m['name']:<66}  skipped: {m['reason']}")
    for m in r["models"]:
        if m["status"] != "ok":
            continue
        print(f"\nConfusion matrix, {m['name']}  (rows = true, columns = predicted: {', '.join(m['labels'])})")
        for lab, row in zip(m["labels"], m["confusion"]):
            print(f"  {lab:<9}" + "".join(f"{v:>6}" for v in row))
    rows = r["reviews"]
    print("\nAccuracy by comment length (chosen model, out-of-fold):", r["accuracy_by_length"])
    print("\nNew reviews classified:", pd.Series([x["sentiment"] for x in rows]).value_counts().to_dict())
    print("URGENT:", [(x["id"], x["urgent_reasons"]) for x in rows if x["urgent"]])
    print("WATCH (allergen talk, not an incident):", [x["id"] for x in rows if x["watch"]])
    print("URGENT rule hits inside the labeled training set:", [(x["id"], x["why"]) for x in r["urgent_in_train"]] or "none")
    print("Location named in text:", r["location_coverage"])


if __name__ == "__main__":                        # python -m agents.review
    _print_report(run())
