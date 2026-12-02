"""Shared pieces for the Stage 4-7 pages, built on tidecrew/branding.py (Lightning-style list views, record detail, actions)."""
import html
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from agents import compliance
from agents.common import CACHE_DIR, load_cache
from tidecrew import status
from tidecrew.branding import field_grid, quote, section, status_dot

ROOT = Path(__file__).resolve().parent.parent
DECISION = {"APPROVE": ("Passed", "good"), "REJECT": ("Rejected", "bad"), "ESCALATE": ("Escalated", "warn")}
WRITER = {"llm": "Local AI", "template": "Template", "fixed": "Fixed text"}


def hm(iso: str | None) -> str:
    """'2026-11-30T20:46:10' -> 'Nov 30, 8:46 PM'."""
    if not iso:
        return "-"
    d = datetime.fromisoformat(iso)
    return f"{d:%b} {d.day}, {d:%I:%M %p}".replace(" 0", " ")


def decision_text(dec: str) -> str:
    return DECISION.get(dec, (dec, "neutral"))[0]


def decision_dot(dec: str) -> str:
    label, tone = DECISION.get(dec, (dec, "neutral"))
    return status_dot(label, tone)


def owner_state(item_id: str, res: dict | None, appr: dict) -> str:
    if res is None:
        return "Not checked"
    if res.get("kind") == "concierge":
        return "Shown in chat" if res["decision"] == "APPROVE" else "Replaced"
    if res["decision"] == "ESCALATE":
        return "Owner must read"
    if res["decision"] == "REJECT":
        return "Blocked"
    return "Approved" if item_id in appr else "Awaiting owner"


def owner_dot(state: str) -> str:
    tone = {"Approved": "good", "Awaiting owner": "info", "Blocked": "bad", "Owner must read": "warn", "Shown in chat": "neutral"}.get(state, "neutral")
    return status_dot(state, tone)


def comp_lookup() -> dict:
    return {r["id"]: r for r in (load_cache("compliance") or {}).get("results", [])}


def pick_rows(df: pd.DataFrame, key: str, height: int | None = None, multi: bool = True, column_config: dict | None = None) -> list[int]:
    """A list view with row checkboxes. Returns the selected row positions."""
    kw = {"height": height} if height else {}
    ev = st.dataframe(df, hide_index=True, use_container_width=True, on_select="rerun", key=key,
                      selection_mode="multi-row" if multi else "single-row", column_config=column_config or {}, **kw)
    try:
        return list(ev.selection.rows)
    except AttributeError:                       # AppTest and older versions return no selection object
        return []


def action_bar(ids: list[str], comp: dict, key: str, picked: bool = True, single: bool = False) -> None:
    """Approve / Withdraw buttons for the selected records. Only drafts that passed compliance can be approved."""
    appr = compliance.load_approvals()
    can = [i for i in ids if comp.get(i, {}).get("decision") == "APPROVE" and i not in appr]
    done = [i for i in ids if i in appr]
    c1, c2, c3 = st.columns([1, 1, 3])
    if c1.button(f"Approve ({len(can)})", key=f"{key}_ap", type="primary", disabled=not can, use_container_width=True):
        for i in can:
            compliance.approve(i)
        st.rerun()
    if c2.button(f"Withdraw ({len(done)})", key=f"{key}_wd", disabled=not done, use_container_width=True):
        for i in done:
            compliance.unapprove(i)
        st.rerun()
    blocked = [i for i in ids if comp.get(i, {}).get("decision") in ("REJECT", "ESCALATE")]
    lead = "" if single else (f"{len(ids)} selected · " if picked else f"Showing {ids[0]} · tick rows to select · ")
    c3.markdown(f"<div class='tc-meta' style='padding-top:9px'>{lead}"
                + (f"{len(blocked)} blocked by compliance · " if blocked else "") + "nothing is posted automatically</div>", unsafe_allow_html=True)


def detail(res: dict | None, title_html: str, extra: list[tuple] | None = None, original: str = "", original_label: str = "Original review") -> None:
    """Record detail for one draft: text, details grid, compliance result."""
    st.markdown(title_html, unsafe_allow_html=True)
    if original:
        st.markdown(section(original_label) + quote(original), unsafe_allow_html=True)
    if res is None:
        st.caption("Not checked by compliance yet.")
        return
    appr = compliance.load_approvals()
    tone = {"ok": "Passed", "flag": "Flagged", "skipped": "Skipped (AI off)"}.get(res["tone"], "Not needed")
    pairs = [("Compliance", decision_dot(res["decision"])), ("Owner", owner_dot(owner_state(res["id"], res, appr))),
             ("Written by", html.escape(WRITER.get(res["source"], res["source"]))), ("Tone check", html.escape(tone)),
             ("Rules hit", html.escape(", ".join(res["rule_titles"]) or "None")),
             ("Approved", html.escape(hm(appr[res["id"]]["approved_at"]) if res["id"] in appr else "-"))] + (extra or [])
    st.markdown(section("Draft") + quote(res["text"]) + section("Details") + field_grid(pairs)
                + section("Compliance note") + f"<div style='font-size:.88rem'>{html.escape(res['reason'])}</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------ "Run all agents now"
def _launch(skip_llm: bool) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    log = open(CACHE_DIR / "run_all.log", "a")
    cmd = [sys.executable, str(ROOT / "run_all.py")] + (["--skip-llm"] if skip_llm else [])
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    # mark it as running right away, so the page shows progress before the new process has finished importing pandas
    status.write({"state": "running", "pid": proc.pid, "started_at": datetime.now().isoformat(timespec="seconds"), "finished_at": None,
                  "mode": "template only (--skip-llm)" if skip_llm else "local model when available", "current": "starting", "steps": []})


def _progress_body() -> None:
    s = status.read()
    steps = s.get("steps", [])
    done = sum(x["status"] in ("done", "failed") for x in steps)
    st.progress(done / max(len(steps), 1), text=f"Running {s.get('current') or 'agents'} · {done} of {len(steps) or 7} done")


@st.fragment(run_every=2)
def _poll() -> None:
    _progress_body()
    if not status.is_running():
        st.rerun()                                         # run finished: reload the page with the new cache


def run_all_controls(key: str = "runall") -> None:
    """Checkbox + button + live progress. The run is a separate process, so the page never freezes."""
    running = status.is_running()
    s = status.read()
    c1, c2, c3 = st.columns([2.4, 1.1, 1])
    if s.get("state") == "running" and not running:
        c1.markdown("<div class='tc-meta' style='padding-top:9px'>The last run stopped before it finished. Run it again.</div>", unsafe_allow_html=True)
    else:
        failed = [x["label"] for x in s.get("steps", []) if x["status"] == "failed"]
        txt = (f"Last run {hm(s.get('finished_at'))} · {s.get('total_seconds')}s · {s.get('mode')}" if s.get("finished_at") else "Agents have not run yet")
        c1.markdown(f"<div class='tc-meta' style='padding-top:9px'>{html.escape(txt)}" + (f" · <b style='color:#E07A5F'>failed: {html.escape(', '.join(failed))}</b>" if failed else "")
                    + "</div>", unsafe_allow_html=True)
    skip = c2.checkbox("Templates only", value=False, key=f"{key}_skip", disabled=running,
                       help="Skip the local AI: about 15 seconds. Unticked, the local AI writes the text (tens of minutes on the Pi).")
    if c3.button("Run all agents", use_container_width=True, disabled=running, key=f"{key}_btn", type="primary"):
        _launch(skip)
        st.rerun()
    if running:
        _poll()
