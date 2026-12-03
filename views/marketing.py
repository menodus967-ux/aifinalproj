"""Marketing: plans and posters. The owner picks a goal; Python picks what to promote; the local AI writes the words;
every piece of text is checked before it is shown ("Ready to use" or "Needs a change"). Posters are made only on request.

Reads cache/marketing.json and cache/posters/. Approvals go to cache/approvals.json. Owner language only on this page.
"""
import html

import pandas as pd
import streamlit as st

from agents import compliance, marketing, posters
from agents.common import load_cache
from tidecrew.branding import NAVY, do_this, list_view, page_title, quote, simple_css, status_dot

GOAL_KEYS = list(marketing.GOALS)
WEEK = f"{marketing.WEEK[0]:%b} {marketing.WEEK[0].day} - {marketing.WEEK[-1]:%b} {marketing.WEEK[-1].day}"


def _status(item: dict, appr: dict) -> tuple[str, str]:
    """(label, tone) in owner language."""
    if item["id"] in appr:
        return "Approved", "good"
    c = item["check"]
    if c["decision"] == "APPROVE":
        return "Ready to use", "info"
    return "Needs a change: " + c["reason"].split(" Do not send")[0], "bad"


def _approve_line(item: dict, appr: dict, key: str, stacked: bool = False) -> None:
    label, tone = _status(item, appr)
    c1, c2 = (st.container(), st.container()) if stacked else st.columns([4, 1])
    c1.markdown(status_dot(label, tone), unsafe_allow_html=True)
    if item["check"]["decision"] == "APPROVE":
        if item["id"] in appr:
            if c2.button("Undo", key=f"un_{key}", use_container_width=True):
                compliance.unapprove(item["id"])
                st.rerun()
        elif c2.button("Approve", key=f"ap_{key}", type="primary", use_container_width=True):
            compliance.approve(item["id"])
            st.rerun()


def _make_plan(goal: str) -> None:
    with st.spinner("Writing this week's plan. With the local AI on this takes a few minutes."):
        marketing.run(goal)
    st.rerun()


def render(sales: pd.DataFrame) -> None:
    simple_css()
    data = load_cache("marketing") or {}
    appr = compliance.load_approvals()
    page_title("Marketing", f"Plans and posters for the week of {WEEK}")

    default = data.get("last_goal", "surplus")
    goal = st.radio("What do you want to do this week?", GOAL_KEYS, index=GOAL_KEYS.index(default) if default in GOAL_KEYS else 0,
                    format_func=lambda g: marketing.GOALS[g], horizontal=True, key="mk_goal")
    plan = data.get("goals", {}).get(goal)
    if not plan or not plan.get("offers"):
        do_this(f"No plan for <b>{marketing.GOALS[goal]}</b> yet. Click <b>Make the plan</b>.", "What to do")
        if st.button("Make the plan", type="primary"):
            _make_plan(goal)
        return

    o = plan["offers"]
    lead = "; ".join(f"<b>{html.escape(x['offer'])}</b> at {html.escape(x['location'])}, {html.escape(x['days_text'])} {html.escape(x['window'])}" for x in o)
    ready = sum(_status(x, appr)[0] == "Ready to use" for x in plan["rows"] + plan["posts"] + [plan["email"]])
    do_this(f"Run {lead}. Then approve the messages below ({ready} are ready to use) and make a poster.", "What to do this week")
    c1, c2 = st.columns([4, 1])
    c1.markdown("<div class='tc-meta'>" + "<br>".join("Why: " + html.escape(x["why"]) for x in o) + "</div>", unsafe_allow_html=True)
    if c2.button("Make a new plan", use_container_width=True):
        _make_plan(goal)

    t_plan, t_posts, t_post = st.tabs(["Week plan", "Social posts & email", "Posters"])

    with t_plan:
        rows = plan["rows"]
        st.markdown(list_view([("Day", "nw"), ("Where", "nw"), ("Item", "nw"), ("Offer", ""), ("Message", ""), ("Status", "")],
                              [[html.escape(r["day"]), html.escape(r["channel"]), html.escape(r["item"].capitalize()), html.escape(r["offer"]),
                                html.escape(r["message"]), status_dot(*_status(r, appr))] for r in rows]), unsafe_allow_html=True)
        ok = [r for r in rows if r["check"]["decision"] == "APPROVE" and r["id"] not in appr]
        c1, c2 = st.columns([1, 3])
        if c1.button(f"Approve all ready ({len(ok)})", disabled=not ok, type="primary", use_container_width=True):
            for r in ok:
                compliance.approve(r["id"])
            st.rerun()
        c2.markdown("<div class='tc-meta' style='padding-top:9px'>Approving only marks a message as OK to use. Nothing is posted for you.</div>",
                    unsafe_allow_html=True)
        with st.expander("Approve one at a time"):
            for n, r in enumerate(rows):
                st.markdown(f"**{html.escape(r['day'])} · {html.escape(r['channel'])}**")
                _approve_line(r, appr, f"row{goal}{n}")

    with t_posts:
        left, right = st.columns(2, gap="large")
        with left:
            for n, p in enumerate(plan["posts"]):
                with st.container(border=True):
                    st.markdown(f"**{p['platform']} post**")
                    st.markdown(quote(p["text"]), unsafe_allow_html=True)
                    _approve_line(p, appr, f"post{goal}{n}")
        with right:
            e = plan["email"]
            with st.container(border=True):
                st.markdown("**Email to your list**")
                st.markdown(f"<div style='color:{NAVY}'><b>Subject:</b> {html.escape(e['subject'])}</div>" + quote(e["body"]), unsafe_allow_html=True)
                _approve_line(e, appr, f"email{goal}")
                with st.expander("Copy the email"):
                    st.code(f"Subject: {e['subject']}\n\n{e['body']}", language=None, wrap_lines=True)

    with t_post:
        pick = st.selectbox("Poster for", range(len(o)), format_func=lambda k: f"{o[k]['offer'].capitalize()} · {o[k]['location']}",
                            key=f"poster_pick_{goal}")
        c1, c2 = st.columns([1, 3])
        make = c1.button("Create poster", type="primary", use_container_width=True)
        c2.markdown("<div class='tc-meta' style='padding-top:9px'>Makes one picture and adds your text, logo and dates. "
                    "It can take up to a minute.</div>", unsafe_allow_html=True)
        if make:
            with st.spinner("Making your poster..."):
                posters.create_poster(o[pick], goal)
            st.rerun()
        mine = [g for g in posters.gallery() if g["goal"] == goal]
        if not mine:
            st.caption("No posters yet for this goal.")
        cols = st.columns(3, gap="medium")
        for n, g in enumerate(mine[:6]):
            with cols[n % 3]:
                with st.container(border=True):
                    st.image(str(posters.OUT / g["files"]["social"]), use_container_width=True)
                    item = {"id": "poster:" + g["name"], "check": g["check"]}
                    st.markdown(f"<div class='tc-meta'>{html.escape(g['offer'].capitalize())} · {html.escape(g['location'])}</div>",
                                unsafe_allow_html=True)
                    _approve_line(item, appr, f"pst{n}", stacked=True)
                    d1, d2 = st.columns(2)
                    for col, kind, label in ((d1, "social", "Social size"), (d2, "print", "Print size")):
                        path = posters.OUT / g["files"][kind]
                        col.download_button(label, data=path.read_bytes(), file_name=path.name, mime="image/png",
                                            key=f"dl_{kind}_{g['name']}", use_container_width=True)
