"""Compliance page (Stage 5): decision log, scorecard (known vs held-out test cases), and the rule list.

Reads cache/compliance.json. The scorecard re-runs the Python rules on tests/compliance_cases.csv (milliseconds, no AI).
"""
import html

import pandas as pd
import streamlit as st

from agents import compliance
from agents.common import load_cache
from tidecrew.branding import (CORAL, SEAFOAM, bar_row, card_title, field_grid, kpi, lightning_css, list_view, panel, path_bar,
                               record_header, status_dot)
from tidecrew.pipeline import pipeline_steps
from tidecrew.ui import WRITER, action_bar, decision_dot, decision_text, detail, hm, owner_state, pick_rows

KIND = {"promo": "Promo", "email": "Email", "reply": "Review reply", "concierge": "Concierge answer"}
EFFECT = {"REJECT": ("Reject", "bad"), "ESCALATE": ("Escalate", "warn")}


@st.cache_data(show_spinner=False)
def _scorecard() -> dict:
    from tests import score_compliance
    return score_compliance.score(use_llm=False, quiet=True)


def render(sales: pd.DataFrame) -> None:
    lightning_css()
    cache = load_cache("compliance")
    c1, c2, c3, _, c5 = st.columns([1, 1, 1.3, 0.3, 1])
    kind_f = c1.selectbox("Type", ["All"] + list(KIND.values()))
    dec_f = c2.selectbox("Decision", ["All", "Passed", "Rejected", "Escalated"])
    rule_f = c3.selectbox("Rule", ["All"] + [r[1] for r in compliance.RULES])
    if c5.button("Re-check all", use_container_width=True):
        with st.spinner("Checking drafts..."):
            compliance.run()
        st.rerun()

    if cache is None:
        record_header("Compliance", "Nothing checked yet", [("Status", "Not run", "alert")], icon="shield")
        path_bar(pipeline_steps())
        with st.container(border=True):
            card_title("Getting started", "bolt", CORAL)
            st.write("Run `python run_all.py --skip-llm`, then come back.")
        return

    res, cnt = cache["results"], cache["counts"]
    appr = compliance.load_approvals()
    sc = _scorecard()
    record_header("Compliance", "Draft review", [
        ("Checked", f"{len(res)}"), ("Passed", f"{cnt['APPROVE']}"), ("Rejected", f"{cnt['REJECT']}", "alert" if cnt["REJECT"] else ""),
        ("Escalated", f"{cnt['ESCALATE']}", "alert" if cnt["ESCALATE"] else ""),
        ("Held-out accuracy", f"{sc['heldout']['correct']}/{sc['heldout']['n']}"), ("Checked at", hm(cache["generated_at"])),
    ], icon="shield", color=CORAL if cnt["ESCALATE"] else SEAFOAM)
    path_bar(pipeline_steps())

    t_log, t_score, t_rules = st.tabs([f"Decision log ({len(res)})", "Scorecard", "Rules"])

    with t_log:
        main, rail = st.columns([2.15, 1], gap="medium")
        order = {"ESCALATE": 0, "REJECT": 1, "APPROVE": 2}
        view = sorted([r for r in res if kind_f in ("All", KIND[r["kind"]]) and dec_f in ("All", decision_text(r["decision"]))
                       and (rule_f == "All" or rule_f in r["rule_titles"])], key=lambda r: (order[r["decision"]], ["promo", "email", "reply", "concierge"].index(r["kind"]), r["id"]))
        with main:
            with st.container(border=True):
                card_title(f"Decision log ({len(view)})", "list", SEAFOAM, "Escalated and rejected first")
                if not view:
                    st.caption("No drafts match these filters.")
                else:
                    df = pd.DataFrame([{"ID": r["id"], "Type": KIND[r["kind"]], "Subject": r["label"], "Decision": decision_text(r["decision"]),
                                        "Rule hit": ", ".join(r["rule_titles"]) or "-", "Owner": owner_state(r["id"], r, appr),
                                        "Written by": WRITER.get(r["source"], r["source"])} for r in view])
                    sel = pick_rows(df, "cp_log", height=360, column_config={"Subject": st.column_config.TextColumn(width="medium")})
                    chosen = [view[i]["id"] for i in sel] or [view[0]["id"]]
                    action_bar(chosen, {r["id"]: r for r in res}, "cp", picked=bool(sel))
            if view:
                r = next(x for x in view if x["id"] == chosen[0])
                with st.container(border=True):
                    detail(r, f"<div class='tc-ct'>{html.escape(r['id'])} · {KIND[r['kind']]}</div>", original=r.get("original", ""))
        with rail:
            by_rule: dict[str, int] = {}
            for r in res:
                for t in r["rule_titles"]:
                    by_rule[t] = by_rule.get(t, 0) + 1
            body = "".join(bar_row(t, str(n), 100 * n / max(by_rule.values()), CORAL) for t, n in sorted(by_rule.items(), key=lambda x: -x[1]))
            panel("Rules hit", body or "<div class='tc-meta'>No rule hit on the current drafts.</div>", "shield", CORAL if by_rule else SEAFOAM)
            panel("Settings", field_grid([("Auto-publish", "Off"), ("Owner approvals", str(sum(r["id"] in appr for r in res))),
                                          ("Tone checks", f"{cache['tone_checked']} run · {cache['tone_skipped']} skipped"),
                                          ("Approvals file", "cache/approvals.json")], cols=1), "list", SEAFOAM)

    with t_score:
        main, rail = st.columns([2.15, 1], gap="medium")
        k, h = sc["known"], sc["heldout"]
        with main:
            a, b = st.columns(2)
            with a:
                kpi("Known cases", f"{k['correct']}/{k['n']}", f"{k['accuracy']}% · from the data pack")
            with b:
                kpi("Held-out cases", f"{h['correct']}/{h['n']}", f"{h['accuracy']}% · written after rules froze", alert=h["accuracy"] < 100)
            with st.container(border=True):
                card_title(f"Test cases ({k['n'] + h['n']})", "list", SEAFOAM, sc["mode"])
                df = pd.DataFrame(sc["rows"])[["id", "set", "expected", "got", "correct", "rules", "text"]]
                df.columns = ["ID", "Set", "Expected", "Got", "Correct", "Rules hit", "Draft"]
                st.dataframe(df, hide_index=True, use_container_width=True, height=420,
                             column_config={"Draft": st.column_config.TextColumn(width="large"), "Correct": st.column_config.CheckboxColumn()})
        with rail:
            miss = h["failed"] + k["failed"]
            panel(f"Misses ({len(miss)})", list_view([("ID", "nw"), ("Expected", "nw"), ("Got", "nw")],
                  [[html.escape(f["id"]), f["expected"], f["got"]] for f in miss], "None")
                  + ("<div class='tc-meta'>Left unfixed. Sarcasm needs the AI tone check: <code>python -m tests.score_compliance --llm</code></div>" if miss else ""),
                  "tag", CORAL if miss else SEAFOAM, alert=bool(miss))
            panel("Test sets", field_grid([("Known", f"{k['n']} cases, data pack section 7"), ("Held-out", f"{h['n']} cases, written after the rules"),
                                           ("False rejects", str(k["false_reject"] + h["false_reject"]))], cols=1), "list", SEAFOAM)

    with t_rules:
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            with st.container(border=True):
                card_title(f"Rules ({len(compliance.RULES)})", "shield", SEAFOAM, "Checked in Python on every draft")
                st.markdown(list_view([("Rule", "nw"), ("Outcome", "nw"), ("Checks for", "")],
                            [[f"<b>{html.escape(t)}</b>", status_dot(*EFFECT[e]), html.escape(d)] for _, t, e, d in compliance.RULES]), unsafe_allow_html=True)
        with rail:
            panel("Precedence", list_view([("#", "nw"), ("Outcome", "")], [["1", status_dot("Escalate", "warn")], ["2", status_dot("Reject", "bad")],
                                                                          ["3", status_dot("Pass", "good")]]), "list", SEAFOAM)
            panel("Notes", field_grid([("Negation", "\"can't promise it's vegan\" is allowed"), ("AI off", "Tone check skipped, rules still run"),
                                       ("After pass", "Owner approves; nothing is posted")], cols=1), "tag", SEAFOAM)
