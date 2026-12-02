"""Briefing page (Stage 6): the morning briefing, the owner's approval queue, and the bake-plan summary.

Reads cache/manager.json, plus compliance and approvals live, so an approval shows immediately.
'Run all agents' starts run_all.py as a separate process; the page keeps working and shows progress.
"""
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents import compliance
from agents.common import load_cache
from tidecrew import status
from tidecrew.branding import (CORAL, NAVY, SEAFOAM, bar_row, card_title, field_grid, kpi, lightning_css, list_view, panel, path_bar,
                               record_header, status_dot, style_fig)
from tidecrew.pipeline import pipeline_steps
from tidecrew.ui import WRITER, action_bar, comp_lookup, decision_text, detail, hm, run_all_controls

KIND = {"promo": "Promo", "email": "Email", "reply": "Review reply"}


def _usd(x: float) -> str:
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def render(sales: pd.DataFrame) -> None:
    lightning_css()
    run_all_controls("brief")
    m = load_cache("manager")
    if m is None:
        record_header("Morning briefing", "No briefing yet", [("Status", "Not run", "alert")], icon="bolt")
        path_bar(pipeline_steps())
        with st.container(border=True):
            card_title("Getting started", "bolt", CORAL)
            st.write("Tick **Templates only** and click **Run all agents** for a 15-second first run.")
        return

    f, comp = m["facts"], comp_lookup()
    appr = compliance.load_approvals()
    queue = sorted([r for r in comp.values() if r["kind"] in KIND and r["decision"] == "APPROVE" and r["id"] not in appr],
                   key=lambda r: ({"promo": 0, "email": 1, "reply": 2}[r["kind"]], r["id"]))
    blocked = [r for r in comp.values() if r["kind"] in KIND and r["decision"] != "APPROVE"]
    urgent, esc = f.get("urgent", []), (load_cache("escalations") or {}).get("items", [])
    chk = m["number_check"]
    gen = pd.Timestamp(m["generated_at"])
    record_header("Morning briefing", f"{gen:%A, %B} {gen.day}", [
        ("Waste yesterday", f"${f['waste_cost']:.2f}"), ("Needs owner", f"{len(urgent) + len(esc)}", "alert" if urgent or esc else ""),
        ("Awaiting approval", f"{len(queue)}"), ("Blocked", f"{len(blocked)}", "alert" if blocked else ""),
        ("Number check", "Passed" if chk["passed"] else "Failed", "" if chk["passed"] else "alert"), ("Written", hm(m["generated_at"])),
    ], icon="bolt")
    path_bar(pipeline_steps())

    t_brief, t_queue, t_plan = st.tabs(["Briefing", f"Approval queue ({len(queue)})", "Bake plan"])

    with t_brief:
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            if urgent or esc:
                with st.container(border=True):
                    card_title(f"Needs the owner ({len(urgent) + len(esc)})", "shield", CORAL, "No reply is drafted for these")
                    rows = [[status_dot(u["id"], "bad"), pd.Timestamp(u["date"]).strftime("%b %d"), html.escape(u["source"]), html.escape("; ".join(u["reasons"]))]
                            for u in urgent]
                    rows += [[status_dot("Chat", "bad"), hm(e["timestamp"]), "Concierge", html.escape(e["question"][:100])] for e in esc]
                    st.markdown(list_view([("Item", "nw"), ("Date", "nw"), ("Source", "nw"), ("Flag", "")], rows), unsafe_allow_html=True)
            with st.container(border=True):
                card_title("Summary", "bolt", SEAFOAM, f"{WRITER.get(m['source'], m['source'])} · prompt v{m['prompt_version']} · "
                           f"number check {'passed' if chk['passed'] else 'failed'} ({chk['numbers_found']} numbers)")
                st.markdown(f"<div style='font-size:1rem;line-height:1.6;color:{NAVY}'>{html.escape(m['narrative'])}</div>", unsafe_allow_html=True)
                if not chk["passed"] or chk.get("unmatched"):
                    st.caption(chk["message"])
            a, b, c, d = st.columns(4)
            with a:
                kpi("Waste yesterday", f"${f['waste_cost']:.2f}", f"{f['waste_units']} units")
            with b:
                kpi("Plan saving / day", _usd(f.get("saving_estimated", 0)), f"worst case {_usd(f.get('saving_worst', 0))}")
            with c:
                kpi("New reviews", f"{f.get('reviews_total', 0)}", f"{f.get('reviews_negative', 0)} negative", alert=bool(f.get("reviews_negative")))
            with d:
                kpi("To approve", f"{len(queue)}", f"{len(blocked)} blocked")
        with rail:
            facts = [("Waste day", f["waste_day"]), ("Waste", f"${f['waste_cost']:.2f} · {f['waste_units']} units")]
            if "plan_day" in f:
                facts += [("Plan", f"{f['plan_day']} · {f['plan_units']} items · {f['plan_style']}"),
                          ("Saving / day", f"{_usd(f['saving_estimated'])} est. · {_usd(f['saving_worst'])} worst")]
            if "reviews_total" in f:
                facts += [("Reviews", f"{f['reviews_positive']} pos · {f['reviews_neutral']} neu · {f['reviews_negative']} neg"),
                          ("Urgent", str(f["urgent_count"]))]
            facts += [("Promos", f"{f['promo_count']} drafted · {f['promos_approved']} approved"), ("Chat escalations", str(f["concierge_escalations"]))]
            panel("Source facts", field_grid([(k, html.escape(str(v))) for k, v in facts], cols=1)
                  + "<div class='tc-meta' style='margin-top:8px'>The summary may only use numbers from this list.</div>", "list", SEAFOAM)
            s = status.read()
            if s.get("steps"):
                mx = max([x["seconds"] or 0 for x in s["steps"]] + [0.1])
                panel("Last run (seconds)", "".join(bar_row(x["label"].replace(" Agent", ""), f"{x['seconds']}", 100 * (x["seconds"] or 0) / mx,
                                                            CORAL if x["status"] == "failed" else SEAFOAM) for x in s["steps"] if x["seconds"] is not None),
                      "bars", SEAFOAM)

    with t_queue:
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            with st.container(border=True):
                card_title(f"Approval queue ({len(queue)})", "list", SEAFOAM, "Passed compliance · promos first")
                if not queue:
                    st.caption("Nothing is waiting.")
                else:
                    df = pd.DataFrame([{"ID": r["id"], "Type": KIND[r["kind"]], "Subject": r["label"], "Draft": r["text"],
                                        "Written by": WRITER.get(r["source"], r["source"])} for r in queue])
                    pick = st.dataframe(df, hide_index=True, use_container_width=True, height=330, on_select="rerun",
                                              selection_mode="multi-row", key="bq_tbl", column_config={"Draft": st.column_config.TextColumn(width="large")})
                    rows = list(getattr(getattr(pick, "selection", None), "rows", []) or [])
                    chosen = [queue[i]["id"] for i in rows] or [queue[0]["id"]]
                    action_bar(chosen, comp, "bq", picked=bool(rows))
            if queue:
                r = comp[chosen[0]]
                with st.container(border=True):
                    detail(r, f"<div class='tc-ct'>{html.escape(r['id'])} · {KIND[r['kind']]}</div>", original=r.get("original", ""))
        with rail:
            panel(f"Blocked ({len(blocked)})", list_view([("ID", "nw"), ("Decision", "nw"), ("Rule", "")],
                  [[html.escape(r["id"]), decision_text(r["decision"]), html.escape(", ".join(r["rule_titles"]))] for r in blocked[:8]], "None"),
                  "shield", CORAL if blocked else SEAFOAM, alert=bool(blocked))
            panel("Approved", field_grid([("By owner", str(len([i for i in appr if i in comp]))), ("Posting", "Manual, outside TideCrew")], cols=1),
                  "tag", SEAFOAM)

    with t_plan:
        inv = load_cache("inventory")
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            with st.container(border=True):
                card_title("Bake plan vs last week", "bars", SEAFOAM, f"{f.get('plan_day', '')} · {f.get('plan_style', '')} · largest changes")
                if inv:
                    style = inv["default_style"]
                    plan = pd.DataFrame(inv["plans"]["sunny"])
                    plan["Plan"], plan["Change"] = plan[f"rec_{style}"], plan[f"rec_{style}"] - plan["owner_last_week"]
                    plan["label"] = plan["item"].str.title() + " · " + plan["location"]
                    top = plan.reindex(plan["Change"].abs().sort_values(ascending=False).index).head(8).sort_values("Change")
                    fig = go.Figure(go.Bar(x=top["Change"], y=top["label"], orientation="h", marker_color=[SEAFOAM if c >= 0 else CORAL for c in top["Change"]]))
                    fig.update_xaxes(title_text="Units vs last week")
                    st.plotly_chart(style_fig(fig, 300), use_container_width=True)
                    t = plan[["location", "item", "owner_last_week", "Plan", "Change", f"leftover_{style}"]].copy()
                    t.columns = ["Location", "Item", "Last week", "Plan", "Change", "Exp. leftover"]
                    t["Item"] = t["Item"].str.title()
                    st.dataframe(t, hide_index=True, use_container_width=True, height=300)
                else:
                    st.caption("Run the Inventory Agent first.")
        with rail:
            if inv:
                panel("Plan details", field_grid([("Day", f.get("plan_day", "-")), ("Style", f.get("plan_style", "-")), ("Weather case", "Sunny"),
                                                  ("Total units", str(f.get("plan_units", "-"))), ("Saving / day", f"{_usd(f['saving_estimated'])} est."),
                                                  ("Worst case", _usd(f["saving_worst"])), ("Source", "Inventory page")], cols=1), "list", SEAFOAM)
