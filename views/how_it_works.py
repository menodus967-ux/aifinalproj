"""How It Works: the evidence for the class paper. Technical language is allowed here (and only here).

Sub-tabs: The problem, Forecast & backtest, Review analysis (incl. the leakage check), Safety checks (compliance + Ask Tidewater
test), Prompts, Activity (agent log, run times, image backends, run-all button).
"""
import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from agents import compliance, llm, posters
from agents.common import AUDIT_FILE, load_cache
from tidecrew import status
from tidecrew.branding import (CORAL, NAVY, SAND, SEAFOAM, field_grid, kpi, list_view, page_title, simple_css, status_dot, style_fig,
                               timeline)
from tidecrew.data import waste_summary
from tidecrew.ui import run_all_controls

ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "prompts" / "CHANGELOG.md"


@st.cache_data(show_spinner=False)
def _compliance_score() -> dict:
    from tests import score_compliance
    return score_compliance.score(use_llm=False, quiet=True)


def _ask_score(stamp: str | None) -> dict | None:
    if not stamp:
        return None
    from tests import score_ask
    return score_ask.score(live=False, quiet=True)


def _problem(sales: pd.DataFrame) -> None:
    w = waste_summary(sales)
    st.markdown("**Problem statement.** Tidewater's owner runs everything herself: she spots problems late, markets inconsistently, "
                "and is the only person who knows the recipes and the numbers, because the café can't afford back-office or marketing staff.")
    c = st.columns(4)
    with c[0]:
        kpi("Revenue per day", f"${w['revenue_per_day']:,.0f}", "both locations, Jun 2 - Nov 28")
    with c[1]:
        kpi("Food thrown away", f"{w['waste_pct_units']:.1f}%", "of units baked")
    with c[2]:
        kpi("Waste cost per day", f"${w['waste_cost_per_day']:,.0f}", "ingredients")
    with c[3]:
        kpi("Waste cost per year", f"${w['waste_cost_annual']:,.0f}", "if nothing changes", alert=True)
    f = sales[sales.is_food]
    left, right = st.columns(2)
    with left:
        g = f.groupby(["weather", "location"]).agg(cost=("waste_cost", "sum"), days=("date", "nunique")).reset_index()
        g["per_day"] = g.cost / g.days
        fig = go.Figure([go.Bar(name=loc, x=d.weather, y=d.per_day, marker_color=NAVY if loc == "Downtown" else SEAFOAM)
                         for loc, d in g.groupby("location")])
        fig.update_layout(barmode="group")
        st.markdown("**Waste cost per day by weather ($)**")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)
    with right:
        wk = sales.assign(week=sales.date.dt.to_period("W").dt.start_time).groupby(["week", "location"]).revenue.sum().reset_index()
        full = sales.assign(week=sales.date.dt.to_period("W").dt.start_time).groupby("week").date.nunique()
        wk = wk[wk.week.isin(full[full == 7].index)]                       # complete weeks only (no partial first/last week)
        fig = go.Figure([go.Scatter(name=loc, x=d.week, y=d.revenue, mode="lines", line=dict(color=NAVY if loc == "Downtown" else SEAFOAM, width=3))
                         for loc, d in wk.groupby("location")])
        st.markdown("**Weekly revenue, complete weeks ($)**")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)
    st.caption("Simulated data (fictional business). Units sold are capped at units baked, so demand on sold-out days is unknown (censored).")


def _forecast() -> None:
    inv = load_cache("inventory")
    if not inv:
        st.info("Run the Inventory Agent first.")
        return
    b = inv["backtest"]
    rows = []
    for style, views in b["styles"].items():
        for view in ("weather_known/estimated", "weather_known/worst_case"):
            o = views[view]["overall"]
            rows.append([html.escape(style), "estimated" if view.endswith("estimated") else "worst case", f"${o['owner_waste_cost']:,.0f}",
                         f"${o['rec_waste_cost']:,.0f}", f"${o['waste_cost_saved']:,.0f}", f"{o['owner_sellout_pct']}% → {o['rec_sellout_pct']}%",
                         f"${o['profit_change']:,.0f}"])
    st.markdown(f"Backtest over the last **{b['days']} days** ({b['window'] if isinstance(b['window'], str) else ''}), newsvendor bake quantities vs the "
                f"owner's actual bakes. Default plan style: **{inv['default_style']}**.")
    st.markdown(list_view([("Plan style", "nw"), ("View", "nw"), ("Owner waste", "num"), ("Plan waste", "num"), ("Saved", "num"),
                           ("Sell-out days", "nw"), ("Profit change", "num")], rows), unsafe_allow_html=True)
    a = b["accuracy"]
    st.markdown(field_grid([("Model MAE (units/day)", str(a["model_mae"])), ("'Same weekday last week' MAE", str(a["same_day_last_week_mae"])),
                            ("Item-days sold out", f"{100 * a['share_sold_out_days']:.0f}%"), ("Forecast for", f"{inv['forecast_day_name']} {inv['forecast_date']}")]),
                unsafe_allow_html=True)
    st.warning("Honest caveats: (1) the forecast does NOT beat 'same weekday last week' on average error; the gain comes from the "
               "newsvendor quantity logic (bake to the right service level), not from a better forecast. (2) 'Estimated' fills in demand on "
               "sold-out days from the model; 'worst case' assumes none. The truth is between. (3) The data is simulated.")


def _reviews() -> None:
    rev, lk = load_cache("reviews"), load_cache("leakage")
    if not rev:
        st.info("Run the Review Agent first.")
        return
    rows = [[html.escape(m["name"]), f"{100 * m['cv_accuracy']:.1f}%" if m.get("cv_accuracy") is not None else "-",
             f"{100 * m['repeat_mean']:.1f}%" if m.get("repeat_mean") is not None else "-", f"{m['macro_f1']:.3f}" if m.get("macro_f1") else "-",
             status_dot("chosen", "good") if m["key"] == rev["chosen"] else (html.escape(m.get("reason", "")) or "")] for m in rev["models"]]
    st.markdown("**Model comparison** (150 labelled reviews, same 5 stratified folds for every model; text only)")
    st.markdown(list_view([("Model", ""), ("5-fold accuracy", "num"), ("Mean of 3 splits", "num"), ("Macro F1", "num"), ("", "")], rows),
                unsafe_allow_html=True)
    chosen = next(m for m in rev["models"] if m["key"] == rev["chosen"])
    left, right = st.columns(2)
    with left:
        cm = pd.DataFrame(chosen["confusion"], index=[f"true {l}" for l in chosen["labels"]], columns=[f"pred {l}" for l in chosen["labels"]])
        fig = go.Figure(go.Heatmap(z=cm.values, x=cm.columns, y=cm.index, colorscale=[[0, "#FBF7F0"], [1, NAVY]], text=cm.values,
                                   texttemplate="%{text}", showscale=False))
        st.markdown("**Confusion matrix of the chosen model (out-of-fold)**")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)
    with right:
        if lk:
            vals = [("Real labels", lk["real_cv_accuracy"], SEAFOAM), ("Shuffled labels", lk["shuffled_mean"], CORAL),
                    ("Chance (largest class)", lk["chance_level"], SAND), ("Rating-only model", lk["rating_only_accuracy"], NAVY)]
            fig = go.Figure(go.Bar(x=[v[0] for v in vals], y=[100 * v[1] for v in vals], marker_color=[v[2] for v in vals],
                                   text=[f"{100 * v[1]:.0f}%" for v in vals], textposition="outside"))
            st.markdown("**Leakage check: 5-fold accuracy**")
            fig.update_yaxes(range=[0, 110], title_text="%")
            st.plotly_chart(style_fig(fig, 320), use_container_width=True)
    if lk:
        (st.success if lk["static"]["passed"] else st.error)(lk["verdict"])
        st.markdown(field_grid([
            ("Code check", html.escape(lk["static"]["message"])),
            ("Lines that read 'rating'", html.escape(", ".join(f"line {x['line']}: {x['code'][:60]}" for x in lk["static"]["rating_lines"]))),
            ("Model tested", html.escape(lk["model_tested"])),
            ("Shuffled-label runs", ", ".join(f"{100 * a:.0f}%" for a in lk["shuffled_accuracies"])),
            ("Rating-only model", f"{100 * lk['rating_only_accuracy']:.0f}%: this is what leakage would look like"),
            ("Star ratings written in the text", f"{lk['star_words_in_text']['count']} of {lk['star_words_in_text']['of']} comments (e.g. \"five stars\"), "
                                                "a small indirect hint; left in because it is real language")]), unsafe_allow_html=True)
    else:
        st.info("Run `python -m agents.leakage` to add the leakage check.")
    st.caption("Accuracy to report: the mean over 3 different 5-fold splits (one 5-fold split of 150 reviews moves by a few points). "
               "On the Pi the embeddings model can be chosen; the leakage check then tests that model.")


def _safety(stamp: str | None) -> None:
    sc, cache = _compliance_score(), load_cache("compliance")
    k, h = sc["known"], sc["heldout"]
    c = st.columns(4)
    with c[0]:
        kpi("Compliance: known cases", f"{k['correct']}/{k['n']}", "data-pack cases (seen while writing rules)")
    with c[1]:
        kpi("Compliance: held-out", f"{h['correct']}/{h['n']}", "written after the rules were frozen", alert=h["accuracy"] < 100)
    a = _ask_score(stamp)
    with c[2]:
        kpi("Ask Tidewater: answers", f"{a['answer_accuracy']:.0f}%" if a else "-", f"{a['n']} test questions" if a else "run the test set")
    with c[3]:
        kpi("Ask Tidewater: routing", f"{a['route_accuracy']:.0f}%" if a else "-", f"{a['ai_answers']} phrased by the local AI" if a else "")
    st.markdown("**Rules** (Python, applied to every marketing text, poster and assistant answer)")
    st.markdown(list_view([("Rule", "nw"), ("Outcome", "nw"), ("Checks for", "")],
                          [[f"<b>{html.escape(t)}</b>", status_dot(e.title(), "warn" if e == "ESCALATE" else "bad"), html.escape(d)]
                           for _, t, e, d in compliance.RULES]), unsafe_allow_html=True)
    st.markdown("**Compliance test cases**")
    df = pd.DataFrame(sc["rows"])[["id", "set", "expected", "got", "correct", "rules", "text"]]
    st.dataframe(df, hide_index=True, use_container_width=True, height=300, column_config={"text": st.column_config.TextColumn(width="large")})
    if h["failed"]:
        st.caption("Held-out misses are reported, not fixed: " + "; ".join(f"{f['id']} (expected {f['expected']}, got {f['got']})" for f in h["failed"])
                   + ". Rules cannot see sarcasm; the LLM tone check is meant to catch it (`python -m tests.score_compliance --llm`).")
    if a:
        st.markdown("**Ask Tidewater test set** (data/ask_tests.csv)")
        st.dataframe(pd.DataFrame(a["rows"])[["id", "question", "expected_route", "route", "answer_ok", "expected", "answer"]], hide_index=True,
                     use_container_width=True, height=300, column_config={"answer": st.column_config.TextColumn(width="large")})
    if cache:
        st.caption(f"Last compliance run: {cache['counts']} over {len(cache['results'])} texts; tone checks {cache['tone_checked']} run, "
                   f"{cache['tone_skipped']} skipped.")


def _prompts() -> None:
    names = sorted({p.stem.rsplit("_v", 1)[0] for p in (ROOT / "prompts").glob("*_v*.md")})
    rows = []
    for n in names:
        files = sorted(p.name for p in (ROOT / "prompts").glob(f"{n}_v*.md"))
        _, latest = llm.load_prompt(n)
        rows.append([f"<b>{n}</b>", f"v{latest}", html.escape(", ".join(files))])
    st.markdown(list_view([("Prompt", "nw"), ("In use", "nw"), ("Versions kept", "")], rows), unsafe_allow_html=True)
    st.caption("Agents always load the highest version. `python -m tests.prompt_check` scores every version on the real model.")
    with st.expander("Prompt changelog", expanded=True):
        st.markdown(CHANGELOG.read_text() if CHANGELOG.exists() else "No changelog yet.")


def _activity() -> None:
    run_all_controls("hiw")
    s = status.read()
    steps = [x for x in s.get("steps", []) if x["seconds"] is not None]
    left, right = st.columns(2)
    with left:
        st.markdown("**Run time per agent (last run)**")
        if steps:
            st.markdown(list_view([("Agent", "nw"), ("Status", "nw"), ("Seconds", "num")],
                                  [[x["label"], status_dot(x["status"], "bad" if x["status"] == "failed" else "good"), str(x["seconds"])] for x in steps]),
                        unsafe_allow_html=True)
            st.caption(f"Mode: {s.get('mode')}. Local AI calls: {s.get('llm_calls', '-')}, template fallbacks: {s.get('template_calls', '-')}. "
                       f"Model: {config.OLLAMA_MODEL}.")
        else:
            st.caption("No run recorded yet.")
    with right:
        st.markdown("**Posters: which image backend made each picture**")
        g = posters.gallery()
        st.markdown(list_view([("Poster", ""), ("Backend", "nw"), ("Seconds", "num")],
                              [[html.escape(e["offer"]), status_dot(e["backend"], {"cloudflare": "good", "pollinations": "info"}.get(e["backend"], "neutral")),
                                str(e["seconds"])] for e in g[:10]], "No posters yet."), unsafe_allow_html=True)
        if g:
            st.caption("Notes for the newest poster: " + g[0]["backend_note"])
    st.markdown("**Agent log** (cache/audit_log.jsonl, newest first)")
    rows = []
    if AUDIT_FILE.exists():
        import json
        for line in AUDIT_FILE.read_text().splitlines()[-60:]:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    groups, cur = [], None
    for r in reversed(rows):
        day = r["timestamp"][:10]
        if day != cur:
            groups.append((day, []))
            cur = day
        groups[-1][1].append({"icon": "".join(w[0] for w in r["agent"].split()[:2]).upper(), "color": NAVY, "title": r["agent"],
                              "tag": status_dot(str(r["decision"]).replace("_", " ").lower(), "neutral"),
                              "right": f"{r['timestamp'][11:19]} · {r['seconds']}s", "body": str(r["input"])[:140], "sub": str(r["reason"])[:180]})
    st.markdown(timeline(groups) if groups else "<div class='tc-meta'>No activity yet.</div>", unsafe_allow_html=True)


def render(sales: pd.DataFrame) -> None:
    simple_css()
    page_title("How It Works", "Evidence for the class paper: data, models, safety checks, prompts and logs")
    ask_cache = load_cache("ask")
    tabs = st.tabs(["The problem", "Forecast & backtest", "Review analysis", "Safety checks", "Prompts", "Activity"])
    with tabs[0]:
        _problem(sales)
    with tabs[1]:
        _forecast()
    with tabs[2]:
        _reviews()
    with tabs[3]:
        _safety(ask_cache["generated_at"] if ask_cache else None)
    with tabs[4]:
        _prompts()
    with tabs[5]:
        _activity()
