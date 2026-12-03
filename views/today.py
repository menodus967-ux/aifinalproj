"""Today: Issues & Actions. What went wrong, what it costs, and exactly what to do about it.

Reads cache/issues.json (Issues Agent + Playbook) and cache/manager.json (morning summary). 'Mark done' writes cache/actions.json.
Owner language only: no IDs, model names, run times or technical words on this page.
"""
import html

import pandas as pd
import streamlit as st

import config
from agents import issues as issues_agent
from agents import manager
from agents.common import load_cache
from tidecrew.branding import card_title, do_this, list_view, page_title, severity_tag, simple_css, status_dot

TONE = {1: "bad", 2: "warn", 3: "neutral"}


def _summary(m: dict | None, open_count: int) -> str:
    """The cached summary, or a fresh Python one if the owner has marked things done since it was written."""
    if m and m["facts"].get("issues_open") == open_count:
        return m["narrative"]
    return manager.template_narrative(manager.build_facts())


def _issue_body(i: dict) -> None:
    a = i["action"]
    if i["type"] != "serious_review":
        st.markdown(f"<div class='tc-issue'><div class='ev'>{html.escape(i['evidence'])}</div></div>", unsafe_allow_html=True)
    else:
        for r in i["data"]["reviews"]:
            st.markdown(f"<div class='tc-quote' style='font-size:.9rem'><b>{html.escape(r['source'])}, {html.escape(r['date'])}</b> "
                        f"({r['days_ago']} days ago): “{html.escape(r['quote'])}”</div>", unsafe_allow_html=True)
    steps = "".join(f"<li>{html.escape(s)}</li>" for s in a["steps"])
    impact = i["impact_text"][0].upper() + i["impact_text"][1:] if i["impact_week"] else a["impact"]
    st.markdown(f"<ol class='tc-steps'>{steps}</ol><div class='tc-who'><span>Who: <b>{html.escape(a['who'])}</b></span>"
                f"<span>By: <b>{html.escape(a['by_when'])}</b></span><span>Expected impact: <b>{html.escape(impact)}</b></span></div>",
                unsafe_allow_html=True)


def _done_button(i: dict, key: str) -> None:
    if st.button("Mark done", key=key, type="primary" if i["severity"] == 1 else "secondary"):
        issues_agent.mark_done(i["id"])
        st.rerun()


def render(sales: pd.DataFrame) -> None:
    simple_css()
    data = load_cache("issues")
    page_title("Today", f"{config.day_label(config.DEMO_DATE)} · what needs your attention")
    if not data:
        do_this("Nothing has been checked yet. Run <code>python run_all.py --skip-llm</code> once, then reload this page.", "Getting started", alert=True)
        return
    done = load_cache("actions") or {}
    open_issues = [i for i in data["issues"] if i["id"] not in done]
    closed = [i for i in data["issues"] if i["id"] in done]
    urgent = any(i["severity"] == 1 for i in open_issues)
    do_this(html.escape(_summary(load_cache("manager"), len(open_issues))), "Your morning summary", alert=urgent)

    if not open_issues:
        st.success("Everything on today's list is done.")
    top, rest = open_issues[:3], open_issues[3:]
    if top:
        st.markdown("#### Do these first")
    for n, i in enumerate(top):
        with st.container(border=True):
            money = f" · {i['impact_text']}" if i["impact_week"] else ""
            st.markdown(f"<div class='tc-issue'>{severity_tag(i['severity'])}<span class='tc-meta' style='margin-left:8px'>"
                        f"{html.escape(i['category'])}{html.escape(money)}</span><h3>{html.escape(i['title'])}</h3></div>", unsafe_allow_html=True)
            _issue_body(i)
            _done_button(i, f"done_top_{n}")

    if rest:
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        st.markdown("#### All other issues")
        rows = [[status_dot({1: "Urgent", 2: "High", 3: "Watch"}[i["severity"]], TONE[i["severity"]]), html.escape(i["title"]),
                 html.escape(i["category"]), f"${i['impact_week']:,.0f}" if i["impact_week"] else "-", html.escape(i["action"]["who"]),
                 html.escape(i["action"]["by_when"])] for i in rest]
        st.markdown(list_view([("Level", "nw"), ("Issue", ""), ("Area", "nw"), ("$ / week", "num"), ("Who", "nw"), ("By", "nw")], rows),
                    unsafe_allow_html=True)
        for n, i in enumerate(rest):
            with st.expander(i["title"]):
                _issue_body(i)
                _done_button(i, f"done_rest_{n}")

    if closed:
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        with st.expander(f"Done ({len(closed)})"):
            for n, i in enumerate(closed):
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"~~{html.escape(i['title'])}~~")
                if c2.button("Reopen", key=f"reopen_{n}"):
                    issues_agent.undo_done(i["id"])
                    st.rerun()
    st.caption("Dollar amounts are estimates from the last 6 months of sales.")
