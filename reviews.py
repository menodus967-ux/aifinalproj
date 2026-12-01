"""Reviews page (Stage 3): the Review Agent's inbox, insights, and model report.

The page only READS cache/reviews.json (written by agents/review.py), so it loads instantly.
The "Run Review Agent now" button regenerates that file.
"""
import html

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents.common import load_cache
from tidecrew.branding import (BORDER, CORAL, MUTED, NAVY, SAND, SEAFOAM, bar_row, card_title, panel,
                               path_bar, record_header, style_fig)
from tidecrew.pipeline import pipeline_steps

# (background, text) for the sentiment chips
TINT = {"negative": ("#F8D7CE", "#8F3B27"), "neutral": ("#F1E6D0", NAVY), "positive": ("#D5E9E6", "#2F6F68")}
SENT_COLOR = {"negative": CORAL, "neutral": SAND, "positive": SEAFOAM}
COMPLAINT_THEMES = {"stale", "sold out", "slow service", "pricing", "cleanliness"}
THEME_ORDER = ["stale", "sold out", "slow service", "pricing", "cleanliness", "allergen", "friendly staff"]
SHORT_NAME = {"baseline": "Word TF-IDF + logistic regression", "improved_lr": "Word + char TF-IDF + logistic regression",
              "improved_svc": "Word + char TF-IDF + LinearSVC", "embeddings": "Ollama embeddings + logistic regression"}


def _chip(text: str, bg: str, fg: str, bold: bool = False, border: str = "") -> str:
    b = f"border:1px solid {border};" if border else ""
    return (f"<span style='display:inline-block;background:{bg};color:{fg};{b}border-radius:999px;padding:2px 10px;"
            f"margin:0 6px 4px 0;font-size:.76rem;font-weight:{700 if bold else 600}'>{html.escape(text)}</span>")


def _run_agent(sales: pd.DataFrame) -> None:
    from agents import review                               # imported here so the page loads without scikit-learn work
    with st.spinner("Comparing the models and classifying the new reviews (under a minute on the Pi)..."):
        review.run(sales)
    st.rerun()


def _all_reviews(cache: dict) -> pd.DataFrame:
    """Labeled training reviews (true labels) + new reviews (model predictions), one table."""
    a = pd.DataFrame(cache["train_reviews"])[["date", "sentiment", "themes", "location_mention"]].assign(origin="labeled")
    b = pd.DataFrame(cache["reviews"])[["date", "sentiment", "themes", "location_mention"]].assign(origin="predicted")
    out = pd.concat([a, b], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out


def _rail_owner_and_themes(cache: dict) -> None:
    """Right rail: urgent reviews first, then top themes. Same on Inbox and Insights."""
    rows = cache["reviews"]
    urgent = [r for r in rows if r["urgent"]]
    watch = [r for r in rows if r["watch"]]
    body = ""
    for r in urgent:
        body += (f"<div style='margin-bottom:12px'><div class='tc-row'><span><b>{pd.Timestamp(r['date']):%b %d}</b> · {html.escape(r['source'])}</span>"
                 f"<b style='color:{CORAL}'>URGENT</b></div>"
                 f"<div class='tc-cap'>{html.escape('; '.join(r['urgent_reasons']))}</div>"
                 f"<div style='font-size:.88rem;margin-top:3px'>{html.escape(r['comment'][:120])}{'...' if len(r['comment']) > 120 else ''}</div></div>")
    for r in watch:
        body += (f"<div style='margin-bottom:12px'><div class='tc-row'><span><b>{pd.Timestamp(r['date']):%b %d}</b> · {html.escape(r['source'])}</span>"
                 f"<b>WATCH</b></div><div class='tc-cap'>allergen talk in a {r['sentiment']} review</div>"
                 f"<div style='font-size:.88rem;margin-top:3px'>{html.escape(r['comment'][:120])}</div></div>")
    if not body:
        body = "<div class='tc-note' style='margin-top:0'>Nothing urgent in the new reviews.</div>"
    else:
        body += ("<div class='tc-note'>Urgent reviews never get an automatic reply. Read them and answer them yourself. "
                 "Allergen &quot;watch&quot; items are not incidents, but the Compliance Agent will also hold any reply that mentions allergens.</div>")
    panel("Needs the Owner", body, icon="shield", color=CORAL, alert=bool(urgent))

    counts = pd.Series([t for r in rows for t in r["themes"]]).value_counts()
    body = "".join(bar_row(t.title(), f"{int(counts.get(t, 0))}", 100 * counts.get(t, 0) / max(counts.max(), 1),
                           CORAL if t in COMPLAINT_THEMES else SEAFOAM) for t in THEME_ORDER if counts.get(t, 0))
    body += "<div class='tc-note'>Reviews that mention each theme, new reviews only. A review can carry several.</div>"
    panel("Top Themes", body or "<div class='tc-note'>No themes found.</div>", icon="tag", color=SEAFOAM)


def _inventory_panel() -> None:
    inv = load_cache("inventory")
    if not inv or "styles" not in inv:
        panel("Inventory Agent", "<div class='tc-note' style='margin-top:0'>The Inventory Agent has not run yet. Run "
              "<code>python -m agents.inventory</code> to see its plan next to these complaints.</div>", icon="bars", color=SEAFOAM)
        return
    style = inv["default_style"]
    o = inv["backtest"]["styles"][style]["weather_known/estimated"]["overall"]
    beach = {w: sum(r[f"rec_{style}"] for r in inv["plans"][w] if r["location"] == "Beach") for w in ("sunny", "rainy")}
    body = (bar_row("Waste cost, owner (last 30 days)", f"${o['owner_waste_cost']:,.0f}", 100, NAVY)
            + bar_row(f"Waste cost, {style} plan (estimated)", f"${o['rec_waste_cost']:,.0f}", 100 * o["rec_waste_cost"] / max(o["owner_waste_cost"], 1), SEAFOAM)
            + bar_row("Sell-out days, owner", f"{o['owner_sellout_pct']:.0f}%", o["owner_sellout_pct"], NAVY)
            + bar_row(f"Sell-out days, {style} plan (estimated)", f"{o['rec_sellout_pct']:.0f}%", o["rec_sellout_pct"], SEAFOAM)
            + f"<div class='tc-note'>Stale complaints mean over-baking: the plan bakes {beach['sunny'] - beach['rainy']} fewer units at the Beach on a "
              f"rainy day ({beach['rainy']} vs {beach['sunny']}). Sold-out complaints mean under-baking: the plan raises the bake on busy days. "
              f"Sell-out figure is the least reliable estimate (see the Inventory page).</div>")
    panel("Inventory Agent", body, icon="bars", color=SEAFOAM)


def render(sales: pd.DataFrame) -> None:
    cache = load_cache("reviews")

    # ---------- filters ----------
    c1, c2, c3, _, c5 = st.columns([1, 1, 1, 0.4, 1.5])
    sent_f = c1.selectbox("Sentiment", ["All", "negative", "neutral", "positive"])
    theme_f = c2.selectbox("Theme", ["All"] + THEME_ORDER)
    c3.write("")
    urgent_only = c3.checkbox("Urgent only")
    if c5.button("Run Review Agent now", use_container_width=True):
        _run_agent(sales)

    if cache is None:
        record_header("Review Agent", "No reviews classified yet", [("Status", "Agent has not run", "alert")], icon="tag")
        path_bar(pipeline_steps())
        with st.container(border=True):
            card_title("Run the agent once", "bolt", CORAL, "Results are saved to disk so this page loads instantly")
            st.write("Click **Run Review Agent now**, or in a terminal run `python -m agents.review`.")
        return

    rows = cache["reviews"]
    models_ok = [m for m in cache["models"] if m["status"] == "ok"]
    best = next(m for m in models_ok if m["key"] == cache["chosen"])
    mix = pd.Series([r["sentiment"] for r in rows]).value_counts()
    n_urgent = sum(r["urgent"] for r in rows)
    d0, d1 = pd.Timestamp(cache["new"]["date_range"][0]), pd.Timestamp(cache["new"]["date_range"][1])

    # ---------- record header + agent pipeline ----------
    record_header("Review Agent", f"Customer reviews, {d0:%b %d} to {d1:%b %d, %Y}", [
        ("New reviews", f"{len(rows)}"),
        ("Sentiment mix", f"{mix.get('positive', 0)} positive · {mix.get('neutral', 0)} neutral · {mix.get('negative', 0)} negative"),
        ("Urgent", f"{n_urgent} need the owner", "alert" if n_urgent else ""),
        ("Model", SHORT_NAME[best["key"]]),
        ("Text-only accuracy", f"{best['cv_accuracy']:.0%} (5-fold) · {best['repeat_mean']:.0%} over 3 splits"),
    ], icon="tag")
    path_bar(pipeline_steps())

    tab_inbox, tab_ins, tab_model = st.tabs(["Inbox", "Insights", "Model"])

    # =============================================================== INBOX
    with tab_inbox:
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            view = [r for r in rows
                    if (sent_f == "All" or r["sentiment"] == sent_f)
                    and (theme_f == "All" or theme_f in r["themes"])
                    and (not urgent_only or r["urgent"])]
            view.sort(key=lambda r: (not r["urgent"], not r["watch"], -pd.Timestamp(r["date"]).value))
            with st.container(border=True):
                card_title("Review inbox", "list", SEAFOAM, f"{len(view)} of {len(rows)} new reviews. Urgent first, then newest.")
                limit = len(view) if st.checkbox(f"Show all {len(view)}", value=len(view) <= 15) else 15
                if not view:
                    st.write("No reviews match these filters.")
                out = ""
                for r in view[:limit]:
                    bg, fg = TINT[r["sentiment"]]
                    chips = ""
                    if r["urgent"]:
                        chips += _chip("URGENT", CORAL, "#fff", bold=True)
                    elif r["watch"]:
                        chips += _chip("WATCH", SAND, NAVY, bold=True)
                    chips += _chip(r["sentiment"], bg, fg)
                    chips += "".join(_chip(t, "#fff", NAVY, border=BORDER) for t in r["themes"])
                    why = (f"<div style='font-size:.78rem;color:{CORAL};margin-top:4px'>Flagged: {html.escape('; '.join(r['urgent_reasons']))}</div>"
                           if r["urgent"] else "")
                    row_bg = "background:#FDEEE9;border-left:5px solid " + CORAL + ";" if r["urgent"] else "border-left:5px solid transparent;"
                    stars = f"{r['rating']} star{'s' if r['rating'] != 1 else ''}"
                    out += (f"<div style='display:flex;flex-direction:row;align-items:flex-start;gap:14px;width:100%;box-sizing:border-box;"
                            f"padding:11px 10px;border-bottom:1px solid {BORDER};{row_bg}'>"
                            f"<div style='flex:0 0 92px;width:92px'><div style='font-weight:700;color:{NAVY}'>{pd.Timestamp(r['date']):%b %d}</div>"
                            f"<div style='font-size:.78rem;color:{MUTED}'>{html.escape(r['source'])}</div>"
                            f"<div style='font-size:.78rem;color:{MUTED}' title='Shown for reference. The model never sees the rating.'>{stars}</div></div>"
                            f"<div style='flex:1 1 0;min-width:0;overflow-wrap:anywhere;color:{NAVY}'><div>{chips}</div>"
                            f"<div style='font-size:.94rem'>{html.escape(r['comment'])}</div>{why}</div>"
                            "</div>")                       # <- closes the review row
                # one block-level wrapper: the rows stack top to bottom and can never spill past the card
                st.markdown(f"<div style='display:block;width:100%;box-sizing:border-box;overflow:hidden'>{out}</div>", unsafe_allow_html=True)
        with rail:
            _rail_owner_and_themes(cache)

    # =============================================================== INSIGHTS
    with tab_ins:
        allr = _all_reviews(cache)
        link = cache["link"]
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            with st.container(border=True):
                card_title("Sentiment over time", "line", SEAFOAM, "June to October: the 150 labeled reviews. November: the model's calls on the 40 new ones.")
                m = allr.assign(month=allr.date.dt.to_period("M").dt.to_timestamp()).groupby(["month", "sentiment"]).size().reset_index(name="reviews")
                fig = px.bar(m, x="month", y="reviews", color="sentiment", barmode="stack", color_discrete_map=SENT_COLOR,
                             category_orders={"sentiment": ["negative", "neutral", "positive"]})
                fig.update_xaxes(tickformat="%b", dtick="M1", title_text=None)
                fig.update_yaxes(title_text=None)
                st.plotly_chart(style_fig(fig, 280), use_container_width=True)

            a, b = st.columns(2, gap="medium")
            with a:
                with st.container(border=True):
                    card_title("Theme counts", "bars", CORAL, "All 190 reviews, by sentiment")
                    t = allr.explode("themes").dropna(subset=["themes"]).groupby(["themes", "sentiment"]).size().reset_index(name="reviews")
                    fig = px.bar(t, y="themes", x="reviews", color="sentiment", orientation="h", barmode="stack", color_discrete_map=SENT_COLOR,
                                 category_orders={"themes": THEME_ORDER[::-1], "sentiment": ["negative", "neutral", "positive"]})
                    fig.update_yaxes(title_text=None)
                    fig.update_xaxes(title_text=None)
                    st.plotly_chart(style_fig(fig, 300), use_container_width=True)
            with b:
                with st.container(border=True):
                    cov = cache["location_coverage"]
                    named = cov["train_named"] + cov["new_named"]
                    card_title("Complaints by location", "tag", SAND, f"Only {named} of {cov['train_n'] + cov['new_n']} reviews name a shop")
                    loc = pd.DataFrame([{"Location": k, "Theme": th, "Complaints": v[key]} for k, v in link["by_location_stated"].items()
                                        for th, key in (("stale", "stale"), ("sold out", "sold_out"))])
                    fig = px.bar(loc, x="Location", y="Complaints", color="Theme", barmode="group",
                                 color_discrete_map={"stale": CORAL, "sold out": NAVY},
                                 category_orders={"Location": ["Beach", "Downtown", "Not stated"]})
                    fig.update_xaxes(title_text=None)
                    st.plotly_chart(style_fig(fig, 300), use_container_width=True)
                    st.caption("The review file has no location column, so this is read from the text. Real Google and Yelp reviews come attached "
                               "to one listing, so a location field is the first thing to add.")

            # ----- the link to the bake data -----
            order_w = ["sunny", "hot", "rainy"]
            sw, ww = link["stale_by_weather"]["per_10_days"], link["waste_pct_by_weather"]
            with st.container(border=True):
                card_title("Stale complaints follow the waste", "cloud", CORAL,
                           "Stale means over-baking. Complaints in non-positive reviews, matched to the weather on the review date.")
                l, r = st.columns(2)
                d = pd.DataFrame({"Weather": order_w, "v": [sw.get(w, 0) for w in order_w]})
                fig = px.bar(d, x="Weather", y="v", text="v", color_discrete_sequence=[CORAL])
                fig.update_traces(textposition="outside", cliponaxis=False)
                fig.update_xaxes(title_text=None); fig.update_yaxes(title_text="Stale complaints per 10 days")
                l.plotly_chart(style_fig(fig, 260), use_container_width=True)
                d = pd.DataFrame({"Weather": order_w, "v": [ww[w] for w in order_w]})
                fig = px.bar(d, x="Weather", y="v", text="v", color_discrete_sequence=[NAVY])
                fig.update_traces(textposition="outside", cliponaxis=False, texttemplate="%{text}%")
                fig.update_xaxes(title_text=None); fig.update_yaxes(title_text="Food waste, % of units baked")
                r.plotly_chart(style_fig(fig, 260), use_container_width=True)
                sd, wd = link["stale_by_daytype"]["per_10_days"], link["waste_pct_by_daytype"]
                st.caption(f"Weekdays: {sd.get('weekday', 0):.1f} stale complaints per 10 days and {wd['weekday']}% waste. "
                           f"Weekends: {sd.get('weekend', 0):.1f} and {wd['weekend']}%. "
                           f"{link['complaints']['stale']} stale complaints in all.")

            ss, so = link["sold_out_by_daytype"]["per_10_days"], link["sellout_pct_by_daytype"]
            with st.container(border=True):
                card_title("Sold-out complaints follow the sell-outs", "bars", NAVY,
                           "Sold out means under-baking. Complaints in non-positive reviews, weekday vs weekend.")
                l, r = st.columns(2)
                d = pd.DataFrame({"Day": ["weekday", "weekend"], "v": [ss.get("weekday", 0), ss.get("weekend", 0)]})
                fig = px.bar(d, x="Day", y="v", text="v", color_discrete_sequence=[NAVY])
                fig.update_traces(textposition="outside", cliponaxis=False)
                fig.update_xaxes(title_text=None); fig.update_yaxes(title_text="Sold-out complaints per 10 days")
                l.plotly_chart(style_fig(fig, 260), use_container_width=True)
                d = pd.DataFrame({"Day": ["weekday", "weekend"], "v": [so["weekday"], so["weekend"]]})
                fig = px.bar(d, x="Day", y="v", text="v", color_discrete_sequence=[SEAFOAM])
                fig.update_traces(textposition="outside", cliponaxis=False, texttemplate="%{text}%")
                fig.update_xaxes(title_text=None); fig.update_yaxes(title_text="Food item-days sold out, %")
                r.plotly_chart(style_fig(fig, 260), use_container_width=True)
                st.caption(f"{link['complaints']['sold_out']} sold-out complaints in all. The sell-out rate is share of food item-days where "
                           "units sold reached units baked, from the sales data.")
        with rail:
            _rail_owner_and_themes(cache)
            _inventory_panel()

    # =============================================================== MODEL
    with tab_model:
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            with st.container(border=True):
                card_title("Model comparison", "bars", SEAFOAM, "Same 5 stratified folds for every model. Text only: the rating is never a feature.")
                tbl = []
                for m in cache["models"]:
                    if m["status"] == "ok":
                        tbl.append({"Model": m["name"], "5-fold accuracy": f"{m['cv_accuracy']:.1%} ± {m['cv_std']:.1%}",
                                    "Macro F1": f"{m['macro_f1']:.3f}", "Mean of 3 splits": f"{m['repeat_mean']:.1%}",
                                    "Chosen / note": "yes" if m["key"] == cache["chosen"] else ""})
                    else:
                        tbl.append({"Model": m["name"], "5-fold accuracy": "skipped", "Macro F1": "", "Mean of 3 splits": "", "Chosen / note": m["reason"]})
                st.dataframe(pd.DataFrame(tbl), hide_index=True, use_container_width=True)
                st.caption("The ± is the spread between the five folds. With 150 reviews, differences of a point or two between models are noise. "
                           "The model is chosen on the mean of three different 5-fold splits, with macro F1 breaking ties.")

            with st.container(border=True):
                card_title(f"Confusion matrix: {SHORT_NAME[best['key']]}", "tag", SEAFOAM, "Out-of-fold predictions on the 150 labeled reviews. Rows are the true label.")
                z, labs = best["confusion"], best["labels"]
                fig = go.Figure(go.Heatmap(z=z, x=labs, y=labs, colorscale=[[0, "#FBF7F0"], [1, SEAFOAM]], showscale=False,
                                           text=z, texttemplate="%{text}", textfont=dict(size=20, color=NAVY)))
                fig.update_yaxes(autorange="reversed", title_text="True label")
                fig.update_xaxes(title_text="Predicted label", side="bottom")
                st.plotly_chart(style_fig(fig, 320), use_container_width=True)
                pc = best["per_class"]
                st.dataframe(pd.DataFrame([{"Class": k, "Precision": f"{v['precision']:.0%}", "Recall": f"{v['recall']:.0%}", "F1": f"{v['f1']:.2f}"}
                                           for k, v in pc.items()]), hide_index=True, use_container_width=True)

            leak, byl = cache["train"]["rating_leakage"], cache["accuracy_by_length"]
            with st.container(border=True):
                card_title("Plain-English notes", "list", SAND, "What to know before trusting the numbers")
                short, long_ = byl["1-3 words"], byl["11+ words"]
                st.markdown(
                    f"**Why the star rating is not used.** In the training file the rating matches the label for {leak['rating_matches_label']} of {leak['of']} reviews "
                    "(1-2 stars negative, 3 neutral, 4-5 positive). A model allowed to see it would score 100% without learning anything about language, "
                    "and the score would mean nothing. So the model reads the comment text and nothing else. The stars are shown in the inbox for reference only.\n\n"
                    "**Why sarcasm is hard.** A sarcastic review such as \"Oh good, another place that charges $5 for coffee\" uses positive words for a negative point. "
                    "A word-count model sees \"good\" and has no way to notice the tone. Sarcasm is rare, so the model rarely gets a chance to learn it.\n\n"
                    f"**Why very short comments are hard, and what this data shows.** \"Fine.\" or \"Okay.\" carry almost no information, and the line between neutral and mildly positive is "
                    f"blurry. In this dataset, though, comments of 1-3 words scored {short['accuracy']:.0%} (n={short['n']}) and comments of 11+ words only {long_['accuracy']:.0%} (n={long_['n']}). "
                    "Many short comments are one clear word (\"Terrible.\", \"Love this place!\"), while the long ones are mixed (\"great croissant, but a 20 minute wait\"). "
                    "Mixed reviews are the real weak spot.\n\n"
                    "**Why the gain over the baseline is small.** There are only 150 training reviews, and one 5-fold split can swing by several points. "
                    "That is why the table also shows the mean over three splits. A larger gain would need more labeled reviews or the embedding model.")
                with st.expander(f"The {len(cache['errors'])} training reviews the chosen model got wrong (out-of-fold)"):
                    st.dataframe(pd.DataFrame(cache["errors"])[["comment", "true", "predicted"]].rename(columns={"comment": "Review", "true": "True", "predicted": "Predicted"}),
                                 hide_index=True, use_container_width=True, height=320)
        with rail:
            body = (f"<div class='tc-two'><div><div class='tc-big'>{best['cv_accuracy']:.0%}</div><div class='tc-cap'>5-fold accuracy</div></div>"
                    f"<div><div class='tc-big'>{best['repeat_mean']:.0%}</div><div class='tc-cap'>Mean of 3 splits</div></div></div><div style='height:10px'></div>"
                    + "".join(bar_row(l.title(), f"{v['recall']:.0%} found", 100 * v["recall"], SENT_COLOR[l]) for l, v in best["per_class"].items())
                    + f"<div class='tc-note'>{html.escape(cache['chosen_name'])}. Regularisation C = {cache['chosen_c']} (tuned inside the training folds). "
                      f"Retrained on all {cache['train']['n']} labeled reviews. Last run {cache['generated_at'].replace('T', ' ')}, {cache['seconds']}s.</div>")
            panel("Chosen Model", body, icon="bolt", color=SEAFOAM)

            emb = next(m for m in cache["models"] if m["key"] == "embeddings")
            if emb["status"] == "ok":
                body = f"<div class='tc-note' style='margin-top:0'>Embedding model scored {emb['cv_accuracy']:.0%} (5-fold) and was included in the comparison.</div>"
            else:
                body = (f"<div class='tc-note' style='margin-top:0'><b>Skipped:</b> {html.escape(emb['reason'])}.<br>To include it, run "
                        "<code>ollama pull nomic-embed-text</code> on the Pi, then click Run Review Agent now.</div>")
            panel("Embedding Model", body, icon="cloud", color=SAND)

            nu = len(cache["urgent_in_train"])
            body = (f"<div class='tc-big'>{nu}</div><div class='tc-cap'>urgent flags among the {cache['train']['n']} labeled reviews</div>"
                    "<div class='tc-note'>None of the labeled reviews describes a safety incident, so this checks the rules for false alarms. "
                    "It cannot measure how many real incidents they would miss. The new reviews hold the real test, scored in Stage 7.</div>")
            panel("Urgent Rule Check", body, icon="shield", color=CORAL)
