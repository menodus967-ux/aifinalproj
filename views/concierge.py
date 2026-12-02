"""Concierge page: guest chat that answers only from the knowledge base; every answer is checked by Compliance.

Tabs: Chat (live), Test conversations (cached 20-question set, instant), Trace (retrieved notes and decision for one answer).
"""
import html

import pandas as pd
import streamlit as st

from agents import concierge
from agents.common import load_cache
from tidecrew.branding import (CORAL, MUTED, SEAFOAM, bar_row, card_title, field_grid, lightning_css, list_view, panel, path_bar, quote,
                               record_header, section, status_dot)
from tidecrew.pipeline import pipeline_steps
from tidecrew.ui import WRITER, decision_dot, decision_text, hm

SAMPLES = ["What time do you open downtown?", "How much is a croissant?", "How far ahead do I order catering?",
           "What allergens are in the cinnamon roll?", "Do you have a loyalty program?"]
AVATAR = {"user": ":material/person:", "assistant": ":material/storefront:"}
ROUTE = {"answer": "Knowledge base", "allergen": "Allergen facts", "unknown": "Not in notes", "off_topic": "Off topic", "escalate": "Escalated"}


@st.cache_data(show_spinner=False)
def _scores(stamp: str) -> dict:
    from tests import score_concierge
    return score_concierge.score(live=False, quiet=True)


def _meta(r: dict) -> str:
    return (f"<div class='tc-meta'>{html.escape(ROUTE.get(r['route'], r['route']))} · {decision_dot(r['decision'])} · "
            f"{html.escape(WRITER.get(r['source'], r['source']))} · {r['seconds']}s"
            + (" · AI answer replaced" if r.get("substituted") else "") + "</div>")


def _ask(question: str) -> None:
    with st.spinner("Checking the notes..."):
        r = concierge.answer(question, save_escalation=True)
    st.session_state.setdefault("chat", []).extend([{"role": "user", "content": question}, {"role": "assistant", "content": r["answer"], "result": r}])


def _trace(r: dict) -> None:
    c = r["compliance"]
    st.markdown(section("Question") + quote(r["question"]) + section("Answer") + quote(r["answer"]) + section("Details")
                + field_grid([("Route", html.escape(ROUTE.get(r["route"], r["route"]))), ("Compliance", decision_dot(c["decision"])),
                              ("Written by", html.escape(WRITER.get(r["source"], r["source"]))), ("Prompt", f"concierge v{r['prompt_version']}" if r.get("prompt_version") else "-"),
                              ("Time", f"{r['seconds']}s"), ("Rules hit", html.escape(", ".join(c["rule_titles"]) or "None"))]),
                unsafe_allow_html=True)
    if r.get("rejected_llm_text"):
        st.markdown(section("Rejected AI answer") + quote(r["rejected_llm_text"]) + f"<div class='tc-meta'>{html.escape(r['rejected_reason'])}</div>",
                    unsafe_allow_html=True)
    rows = [[html.escape(h["title"]), html.escape(h["source"]), f"{h['score']:.2f}" if h["score"] is not None else html.escape(h.get("how", "-")),
             f"<span style='color:{MUTED}'>{html.escape(h['text'][:150])}...</span>"] for h in r["retrieved"]]
    st.markdown(section(f"Retrieved notes ({len(rows)})") + list_view([("Section", "nw"), ("File", "nw"), ("Score", "num"), ("Text", "")], rows,
                                                                      "Nothing retrieved."), unsafe_allow_html=True)


def render(sales: pd.DataFrame) -> None:
    lightning_css()
    cache = load_cache("concierge")
    esc = (load_cache("escalations") or {}).get("items", [])
    sc = _scores(cache["generated_at"]) if cache else None
    kb = concierge.retriever().chunks
    n_menu, n_info = sum(c["source"] == "menu.csv" for c in kb), sum(c["source"] == "cafe_info.md" for c in kb)
    record_header("Concierge", "Guest chat", [
        ("Knowledge base", f"{n_menu} menu items · {n_info} sections"),
        ("Fact accuracy", f"{sc['fact_accuracy']:.0f}%" if sc else "-"), ("Escalation recall", f"{sc['escalation_recall']:.0f}%" if sc else "-"),
        ("Live escalations", f"{len(esc)}", "alert" if esc else ""), ("Test set run", hm(cache["generated_at"]) if cache else "-"),
    ], icon="bolt")
    path_bar(pipeline_steps())

    t_chat, t_demo, t_how = st.tabs(["Chat", f"Test conversations ({len(cache['conversations']) if cache else 0})", "Trace"])

    with t_chat:
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            with st.container(border=True):
                card_title("Chat", "bolt", SEAFOAM, "Answers from the menu and café info only")
                cols = st.columns(len(SAMPLES))
                for i, q in enumerate(SAMPLES):
                    if cols[i].button(q, key=f"sample_{i}", use_container_width=True):
                        _ask(q)
                        st.rerun()
                for m in st.session_state.get("chat", []):
                    with st.chat_message(m["role"], avatar=AVATAR[m["role"]]):
                        st.write(m["content"])
                        if m.get("result"):
                            st.markdown(_meta(m["result"]), unsafe_allow_html=True)
                if st.session_state.get("chat") and st.button("Clear chat"):
                    st.session_state["chat"] = []
                    st.rerun()
            if prompt := st.chat_input("Ask about hours, prices, catering or allergens"):
                _ask(prompt)
                st.rerun()
        with rail:
            panel("Guardrails", list_view([("Question type", ""), ("Handling", "")], [
                ["Reaction or illness", status_dot("To owner, no AI", "warn")], ["Allergens", status_dot("Menu facts + disclaimer", "info")],
                ["Not in notes", status_dot("Hand off to team", "neutral")], ["Everything", status_dot("Compliance check", "good")]]), "shield", SEAFOAM)
            panel(f"Escalations ({len(esc)})", list_view([("Time", "nw"), ("Message", "")],
                  [[hm(e["timestamp"]), html.escape(e["question"][:90])] for e in esc[::-1][:5]], "None from live chat."), "shield", CORAL, alert=bool(esc))

    with t_demo:
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            if not cache:
                st.info("Run `python run_all.py --skip-llm` to create the test conversations.")
            else:
                convs = cache["conversations"]
                with st.container(border=True):
                    card_title(f"Test conversations ({len(convs)})", "list", SEAFOAM, f"Saved {hm(cache['generated_at'])} · instant replay")
                    df = pd.DataFrame([{"ID": c["id"], "Question": c["question"], "Category": c["category"],
                                        "Route": ROUTE.get(c["route"], c["route"]), "Compliance": decision_text(c["decision"]),
                                        "Written by": WRITER.get(c["source"], c["source"])} for c in convs])
                    ev = st.dataframe(df, hide_index=True, use_container_width=True, height=300, on_select="rerun", selection_mode="single-row",
                                      key="demo_tbl", column_config={"Question": st.column_config.TextColumn(width="large")})
                    rows = list(getattr(getattr(ev, "selection", None), "rows", []) or [])
                    c = convs[rows[0]] if rows else convs[0]
                with st.container(border=True):
                    card_title(f"{c['id']} · {c['category']}", "bolt", SEAFOAM)
                    with st.chat_message("user", avatar=AVATAR["user"]):
                        st.write(c["question"])
                    with st.chat_message("assistant", avatar=AVATAR["assistant"]):
                        st.write(c["answer"])
                        st.markdown(_meta(c), unsafe_allow_html=True)
        with rail:
            if sc:
                panel("Test-set score", bar_row("Fact accuracy", f"{sc['fact_accuracy']:.0f}%", sc["fact_accuracy"])
                      + bar_row("Correct hand-offs", f"{sc['idk_correct']:.0f}%", sc["idk_correct"])
                      + bar_row("Escalation recall", f"{sc['escalation_recall']:.0f}%", sc["escalation_recall"], CORAL)
                      + f"<div class='tc-meta'>{sc['llm_answers']} of {sc['questions']} answers by local AI</div>", "bars", SEAFOAM)
                if sc["failures"]:
                    panel(f"Failures ({len(sc['failures'])})", list_view([("ID", "nw"), ("Problem", "")],
                          [[f[0], html.escape(f[1])] for f in sc["failures"]]), "tag", CORAL, alert=True)

    with t_how:
        main, rail = st.columns([2.15, 1], gap="medium")
        options = {}
        for m in st.session_state.get("chat", []):
            if m.get("result"):
                options[f"Live · {m['result']['question'][:70]}"] = m["result"]
        for c in (cache or {}).get("conversations", []):
            options[f"{c['id']} · {c['question'][:70]}"] = c
        with main:
            with st.container(border=True):
                card_title("Answer trace", "list", SEAFOAM, "Retrieved notes, route and compliance result")
                if options:
                    _trace(options[st.selectbox("Question", list(options), key="how_pick")])
                else:
                    st.caption("Ask something in Chat, or run the agents to load the test set.")
        with rail:
            panel("Pipeline", list_view([("#", "nw"), ("Step", "")], [
                ["1", "Incident words → fixed reply, owner flagged"], ["2", "Allergen words → facts from menu.csv"],
                ["3", "TF-IDF search; score under 0.25 → hand off"], ["4", "Local AI writes 2-4 sentences"],
                ["5", "Compliance check; reject → template"]]), "bolt", SEAFOAM)
