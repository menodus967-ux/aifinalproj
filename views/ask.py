"""Ask Tidewater: a question-answering assistant for the owner and staff (recipes, menu, policies, sales, reviews).

Calls agents/ask.py live. Sales answers come with a small table or chart; every answer has a "Sources used" expander.
Owner language only: no routes, tools, scores or model names on this page (those are on How It Works).
"""
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents import ask
from tidecrew.branding import SEAFOAM, do_this, page_title, simple_css, style_fig

SUGGESTED = ["What were our top sellers last week?", "How much food did we waste on rainy days?", "Which day is slowest at the Beach?",
             "What temperature do we bake croissants at?", "Does the cookie contain soy?", "What do customers complain about most?"]
FRIENDLY = {"recipes.md": "House recipes", "menu.csv": "Menu", "cafe_info.md": "Café info", "sales_data.csv": "Sales records",
            "cache/reviews.json": "Guest reviews", "agents/ask.py": "Tidewater safety steps"}
AVATAR = {"user": ":material/person:", "assistant": ":material/storefront:"}


def _ask(q: str) -> None:
    with st.spinner("Looking that up..."):
        r = ask.answer(q)
    st.session_state.setdefault("ask_chat", []).extend([{"role": "user", "content": q}, {"role": "assistant", "content": r["answer"], "result": r}])


def _extras(r: dict, key: str) -> None:
    t = r.get("table")
    if isinstance(t, pd.DataFrame) and not t.empty:
        if r.get("chart"):
            kind, x, y = r["chart"]
            d = t.head(12)
            fig = go.Figure(go.Bar(x=d[x], y=d[y], marker_color=SEAFOAM) if kind == "bar" else go.Scatter(x=d[x], y=d[y], mode="lines+markers",
                                                                                                            line=dict(color=SEAFOAM, width=3)))
            fig.update_yaxes(title_text=y)
            st.plotly_chart(style_fig(fig, 260), use_container_width=True, key=f"chart_{key}")
        st.dataframe(t.head(12), hide_index=True, use_container_width=True)
    with st.expander("Sources used"):
        for s in r.get("sources") or [{"title": "No sources needed for this answer", "file": ""}]:
            where = FRIENDLY.get(s["file"], s["file"])
            title = s["title"].replace("Recipe: ", "").replace("Menu: ", "").replace("Python calculation: ", "calculated: ")
            st.markdown(f"- **{html.escape(where)}**: {html.escape(title)}")
            if s.get("text"):
                st.caption(s["text"])


def render(sales: pd.DataFrame) -> None:
    simple_css()
    page_title("Ask Tidewater", "Recipes, menu, policies, sales and reviews, for you and your team")
    do_this("Type a question at the bottom of the page, or tap one below. Answers come only from our own recipes, menu, "
            "café notes, sales records and reviews.", "How to use it")
    cols = st.columns(3)
    for i, q in enumerate(SUGGESTED):
        if cols[i % 3].button(q, key=f"sugg_{i}", use_container_width=True):
            _ask(q)
            st.rerun()
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    for n, m in enumerate(st.session_state.get("ask_chat", [])):
        with st.chat_message(m["role"], avatar=AVATAR[m["role"]]):
            st.markdown(m["content"].replace("$", "\\$"))            # a bare $ would start LaTeX math in markdown
            if m.get("result"):
                _extras(m["result"], str(n))
    if st.session_state.get("ask_chat") and st.button("Clear the conversation"):
        st.session_state["ask_chat"] = []
        st.rerun()
    if q := st.chat_input("Ask about a recipe, a price, a policy, sales or reviews"):
        _ask(q)
        st.rerun()
