"""Agent Activity page (Stage 6): timeline from the audit log, run times, LLM vs template use, and prompt versions.

Reads cache/audit_log.jsonl, cache/run_status.json and the agents' caches. Nothing here changes any data.
"""
import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents import llm
from agents.common import AUDIT_FILE, load_cache
from tidecrew import status
from tidecrew.branding import (CORAL, MUTED, NAVY, SAND, SEAFOAM, bar_row, card_title, field_grid, lightning_css, list_view, panel, path_bar,
                               record_header, status_dot, style_fig, timeline)
from tidecrew.pipeline import pipeline_steps
from tidecrew.ui import hm

CHANGELOG = Path(__file__).resolve().parent.parent / "prompts" / "CHANGELOG.md"
AGENT_ICON = {"Inventory Agent": ("IN", "#5B8DB8"), "Review Agent": ("RV", "#7FB5B0"), "Marketing Agent": ("MK", "#E07A5F"),
              "Reply Agent": ("RP", "#B5838D"), "Compliance Agent": ("CP", "#1B2F4B"), "Concierge Agent": ("CN", "#D9A441"),
              "Manager Agent": ("MG", "#3E8F87"), "LLM": ("AI", "#A99B80")}
TONE = {"ESCALATE": "warn", "ESCALATE_TO_OWNER": "warn", "REJECT": "bad", "AGENT_FAILED": "bad", "TEMPLATE_FALLBACK": "neutral",
        "APPROVE": "good", "OWNER_APPROVED": "good"}


def _audit() -> pd.DataFrame:
    if not AUDIT_FILE.exists():
        return pd.DataFrame(columns=["timestamp", "agent", "input", "output", "decision", "reason", "seconds"])
    rows = []
    for line in AUDIT_FILE.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp", ascending=False).reset_index(drop=True)


def _usage() -> pd.DataFrame:
    """LLM vs template wording per agent, from the saved caches (what the owner is looking at right now)."""
    rows = []
    mk, rp, cn, mg = load_cache("marketing") or {}, load_cache("replies") or {}, load_cache("concierge") or {}, load_cache("manager") or {}
    rows.append(("Marketing: promos", sum(p["source"] == "llm" for p in mk.get("promos", [])), sum(p["source"] != "llm" for p in mk.get("promos", []))))
    if mk.get("email"):
        rows.append(("Marketing: email", int(mk["email"]["source"] == "llm"), int(mk["email"]["source"] != "llm")))
    rows.append(("Replies: review drafts", sum(d["source"] == "llm" for d in rp.get("replies", [])), sum(d["source"] != "llm" for d in rp.get("replies", []))))
    cv = cn.get("conversations", [])
    rows.append(("Concierge: answers", sum(c["source"] == "llm" for c in cv), sum(c["source"] != "llm" for c in cv)))
    if mg:
        rows.append(("Manager: briefing", int(mg["source"] == "llm"), int(mg["source"] != "llm")))
    return pd.DataFrame(rows, columns=["what", "llm", "template"])


def render(sales: pd.DataFrame) -> None:
    lightning_css()
    df = _audit()
    s = status.read()
    c1, c2, c3 = st.columns([1.2, 1.4, 1.2])
    agent_f = c1.selectbox("Agent", ["All"] + sorted(df.agent.unique().tolist()) if len(df) else ["All"])
    dec_f = c2.selectbox("Decision", ["All"] + sorted(df.decision.unique().tolist()) if len(df) else ["All"])
    n_show = c3.selectbox("Show", [50, 100, 250], index=0)
    failures = sum(x["status"] == "failed" for x in s.get("steps", []))

    record_header("Agent activity", "Audit log", [
        ("Entries", f"{len(df)}"), ("Agents", f"{df.agent.nunique() if len(df) else 0}"), ("Last run", hm(s.get("finished_at"))),
        ("Run time", f"{s['total_seconds']}s" if s.get("total_seconds") else "-"), ("Mode", s.get("mode", "-")),
        ("Failures", f"{failures}", "alert" if failures else ""),
    ], icon="list")
    path_bar(pipeline_steps())

    t_time, t_run, t_llm, t_prompt = st.tabs(["Timeline", "Run times", "AI vs template", "Prompts"])

    with t_time:
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            v = df if agent_f == "All" else df[df.agent == agent_f]
            v = v if dec_f == "All" else v[v.decision == dec_f]
            with st.container(border=True):
                card_title(f"Activity ({len(v)})", "list", SEAFOAM, "Newest first")
                groups, cur = [], None
                for _, r in v.head(n_show).iterrows():
                    day = f"{r['timestamp']:%A, %B} {r['timestamp'].day}"
                    if day != cur:
                        groups.append((day, [])); cur = day
                    icon, color = AGENT_ICON.get(r["agent"], ("·", MUTED))
                    groups[-1][1].append({"icon": icon, "color": color, "title": "Local AI" if r["agent"] == "LLM" else r["agent"], "tag": status_dot(r["decision"].replace("_", " ").title(), TONE.get(r["decision"], "neutral")),
                                          "right": f"{r['timestamp']:%I:%M:%S %p}".lstrip("0") + (f" · {r['seconds']}s" if r["seconds"] else ""),
                                          "body": str(r["input"])[:140], "sub": str(r["reason"])[:200]})
                st.markdown(timeline(groups) if groups else "<div class='tc-meta'>No activity yet.</div>", unsafe_allow_html=True)
        with rail:
            if len(df):
                cnt = df.agent.value_counts()
                panel("Entries by agent", "".join(bar_row(a, str(n), 100 * n / cnt.max()) for a, n in cnt.items()), "bars", SEAFOAM)
            panel("Log file", field_grid([("Path", "cache/audit_log.jsonl"), ("Fields", "time, agent, input, output, decision, reason, seconds")], cols=1),
                  "tag", SEAFOAM)

    with t_run:
        main, rail = st.columns([2.15, 1], gap="medium")
        steps = [x for x in s.get("steps", []) if x["seconds"] is not None]
        with main:
            with st.container(border=True):
                card_title("Run time by agent", "bars", SEAFOAM, f"Run finished {hm(s.get('finished_at'))} · {s.get('mode', '-')}")
                if steps:
                    fig = go.Figure(go.Bar(x=[x["seconds"] for x in steps], y=[x["label"] for x in steps], orientation="h",
                                           marker_color=[CORAL if x["status"] == "failed" else SEAFOAM for x in steps]))
                    fig.update_xaxes(title_text="Seconds").update_yaxes(autorange="reversed")
                    st.plotly_chart(style_fig(fig, 280), use_container_width=True)
                    st.markdown(list_view([("Agent", "nw"), ("Status", "nw"), ("Seconds", "num"), ("Error", "")],
                                          [[x["label"], status_dot(x["status"].title(), "bad" if x["status"] == "failed" else "good"), f"{x['seconds']}",
                                            x["error"][:100] or "-"] for x in steps]), unsafe_allow_html=True)
                else:
                    st.caption("No run recorded yet. Use Run all agents on the Briefing page.")
        with rail:
            panel("Model calls", field_grid([("Local AI", str(s.get("llm_calls", "-"))), ("Template fallbacks", str(s.get("template_calls", "-"))),
                                             ("Started", hm(s.get("started_at"))), ("Finished", hm(s.get("finished_at")))], cols=1), "bolt", SEAFOAM)

    with t_llm:
        main, rail = st.columns([2.15, 1], gap="medium")
        u = _usage()
        with main:
            with st.container(border=True):
                card_title("Who wrote the text", "bolt", SEAFOAM, "From the saved results")
                if u[["llm", "template"]].to_numpy().sum():
                    fig = go.Figure([go.Bar(name="Local AI", y=u["what"], x=u["llm"], orientation="h", marker_color=SEAFOAM),
                                     go.Bar(name="Template", y=u["what"], x=u["template"], orientation="h", marker_color=SAND)])
                    fig.update_layout(barmode="stack").update_yaxes(autorange="reversed")
                    st.plotly_chart(style_fig(fig, 280), use_container_width=True)
                st.markdown(list_view([("Output", ""), ("Local AI", "num"), ("Template", "num")],
                                      [[r.what, str(r.llm), str(r.template)] for r in u.itertuples()]), unsafe_allow_html=True)
        with rail:
            fb = int((df.decision == "TEMPLATE_FALLBACK").sum()) if len(df) else 0
            panel("Fallbacks logged", field_grid([("All runs", str(fb)), ("Target on the Pi", "0 with the model running")], cols=1),
                  "shield", CORAL if fb else SEAFOAM, alert=bool(fb))

    with t_prompt:
        main, rail = st.columns([2.15, 1], gap="medium")
        mk, rp, cn, mg = load_cache("marketing") or {}, load_cache("replies") or {}, load_cache("concierge") or {}, load_cache("manager") or {}
        used = {"promo": (mk.get("prompt_versions") or {}).get("promo"), "email": (mk.get("prompt_versions") or {}).get("email"),
                "reply": rp.get("prompt_version"), "concierge": next((c["prompt_version"] for c in cn.get("conversations", []) if c.get("prompt_version")), None),
                "briefing": mg.get("prompt_version"), "tone": None}
        rows = []
        for name, v in used.items():
            try:
                _, latest = llm.load_prompt(name)
            except FileNotFoundError:
                latest = None
            files = sorted(p.name for p in (CHANGELOG.parent).glob(f"{name}_v*.md"))
            rows.append([f"<b>{name}</b>", f"v{v}" if v else "-", f"v{latest}" if latest else "missing", html.escape(", ".join(files))])
        with main:
            with st.container(border=True):
                card_title(f"Prompts ({len(rows)})", "list", SEAFOAM, "prompts/ · the highest version is used")
                st.markdown(list_view([("Prompt", "nw"), ("Last run", "nw"), ("Latest", "nw"), ("Files", "")], rows), unsafe_allow_html=True)
            with st.container(border=True):
                card_title("Changelog", "tag", SEAFOAM, "prompts/CHANGELOG.md")
                with st.expander("Show changelog", expanded=False):
                    st.markdown(CHANGELOG.read_text() if CHANGELOG.exists() else "No changelog yet.")
        with rail:
            panel("Scoring", field_grid([("Command", "<code>python -m tests.prompt_check</code>"), ("Output", "reports/prompt_runs.md")], cols=1),
                  "bolt", SEAFOAM)
