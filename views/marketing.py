"""Marketing page (Stage 4): surplus promos, weekly email, image prompt, review-reply drafts.

Reads cache/marketing.json, cache/replies.json and cache/compliance.json. Nothing is posted: the owner approves drafts here.
"""
import html

import pandas as pd
import streamlit as st

from agents import compliance
from agents.common import load_cache
from tidecrew.branding import (CORAL, SEAFOAM, bar_row, card_title, field_grid, lightning_css, list_view, panel, path_bar, quote,
                               record_header, section, status_dot)
from tidecrew.pipeline import pipeline_steps
from tidecrew.ui import WRITER, action_bar, comp_lookup, decision_text, detail, hm, owner_state, pick_rows

RULE = [("12% or more", "30%"), ("8 to 12%", "25%"), ("5 to 8%", "20%"), ("Under 5%", "15%")]


def _run_agents() -> None:
    from agents import marketing, replies
    with st.spinner("Drafting promos, email and replies..."):
        marketing.run()
        replies.run()
        compliance.run()
    st.rerun()


def _surplus_rail(mk: dict) -> None:
    top = max((s["expected_leftover"] for s in mk["surplus_all"]), default=1) or 1
    promoted = {(s["item"], s["location"]) for s in mk["surplus"]}
    body = "".join(bar_row(f"{s['item'].title()} · {s['location']}", f"{s['expected_leftover']}",
                           100 * s["expected_leftover"] / top, CORAL if (s["item"], s["location"]) in promoted else SEAFOAM)
                   for s in mk["surplus_all"][:6])
    panel("Expected leftover (units)", body + f"<div class='tc-meta'>{mk['style']} plan · {mk['weather_scenario']} day · coral = promoted</div>", "bars", CORAL)
    panel("Discount rule", list_view([("Leftover share of bake", ""), ("Discount", "num")], [[a, b] for a, b in RULE])
          + "<div class='tc-meta'>Window 3-5pm · cap 30%</div>", "tag", SEAFOAM)


def render(sales: pd.DataFrame) -> None:
    lightning_css()
    mk, rp, comp = load_cache("marketing"), load_cache("replies") or {}, comp_lookup()
    appr = compliance.load_approvals()
    c1, c2, _, c4 = st.columns([1, 1, 0.9, 1])
    loc_f = c1.selectbox("Location", ["All", "Downtown", "Beach"])
    sent_f = c2.selectbox("Review sentiment", ["All", "negative", "neutral", "positive"])
    if c4.button("Refresh drafts", use_container_width=True):
        _run_agents()

    if mk is None:
        record_header("Marketing", "No drafts yet", [("Status", "Not run", "alert")], icon="tag")
        path_bar(pipeline_steps())
        with st.container(border=True):
            card_title("Getting started", "bolt", CORAL)
            st.write("Run the Inventory Agent, then click **Refresh drafts** (or `python run_all.py --skip-llm`).")
        return

    ids = [p["id"] for p in mk["promos"]] + ["EMAIL1"] + [f"R-{d['review_id']}" for d in rp.get("replies", [])]
    waiting = sum(owner_state(i, comp.get(i), appr) == "Awaiting owner" for i in ids)
    blocked = sum(owner_state(i, comp.get(i), appr) == "Blocked" for i in ids)
    record_header("Marketing", f"Surplus promos · {mk['day']}, {pd.Timestamp(mk['forecast_date']):%b} {pd.Timestamp(mk['forecast_date']).day}", [
        ("Promos", f"{len(mk['promos'])}"), ("Review replies", f"{len(rp.get('replies', []))}"),
        ("Awaiting owner", f"{waiting}"), ("Blocked", f"{blocked}", "alert" if blocked else ""),
        ("Owner only", f"{len(rp.get('owner_only', []))}", "alert" if rp.get("owner_only") else ""),
        ("Updated", hm(mk["generated_at"])),
    ], icon="tag")
    path_bar(pipeline_steps())

    t_promo, t_mail, t_img, t_rep = st.tabs(["Promos", "Email", "Image prompt", f"Review replies ({len(rp.get('replies', []))})"])

    # ---------------------------------------------------------------- promos
    with t_promo:
        main, rail = st.columns([2.15, 1], gap="medium")
        promos = [p for p in mk["promos"] if loc_f in ("All", p["location"])]
        with main:
            with st.container(border=True):
                card_title(f"Promo drafts ({len(promos)})", "tag", CORAL, f"Sorted by expected leftover · {mk['day']} 3-5pm")
                df = pd.DataFrame([{"ID": p["id"], "Item": p["item"].title(), "Location": p["location"], "Discount": f"{p['discount_pct']}%",
                                    "Window": p["window"], "Leftover": p["expected_leftover"], "Waste $": p["waste_cost"],
                                    "Sale price": p["sale_price"], "Compliance": decision_text(comp.get(p["id"], {}).get("decision", "-")),
                                    "Owner": owner_state(p["id"], comp.get(p["id"]), appr)} for p in promos])
                if df.empty:
                    st.caption("No promo for this location.")
                    sel = []
                else:
                    sel = pick_rows(df, "mk_promos", column_config={"Waste $": st.column_config.NumberColumn(format="$%.2f"),
                                                                    "Sale price": st.column_config.NumberColumn(format="$%.2f")})
                    chosen = [promos[i]["id"] for i in sel] or [promos[0]["id"]]
                    action_bar(chosen, comp, "mk_p", picked=bool(sel))
            if promos:
                p = next(x for x in promos if x["id"] == chosen[0])
                with st.container(border=True):
                    detail(comp.get(p["id"]), f"<div class='tc-ct'>{p['id']} · {html.escape(p['item'].title())} · {p['location']}</div>",
                           [("Discount", f"{p['discount_pct']}% · {p['window']} {p['day']}"),
                            ("Price", (f"${p['unit_price']:.2f} → " if "unit_price" in p else "") + f"${p['sale_price']:.2f}"),
                            ("Expected leftover", f"{p['expected_leftover']} units · ${p['waste_cost']:.2f}"),
                            ("Prompt", f"promo v{p['prompt_version']}")])
        with rail:
            _surplus_rail(mk)

    # ---------------------------------------------------------------- email
    with t_mail:
        main, rail = st.columns([2.15, 1], gap="medium")
        e = mk["email"]
        with main:
            with st.container(border=True):
                card_title("Weekly email", "list", SEAFOAM, f"Draft · {hm(mk['generated_at'])}")
                st.markdown(field_grid([("From", "The Tidewater crew"), ("To", "Newsletter list"), ("Subject", html.escape(e["subject"])),
                                        ("Written by", WRITER.get(e["source"], e["source"]))]) + section("Body") + quote(e["body"]), unsafe_allow_html=True)
                action_bar(["EMAIL1"], comp, "mk_e", single=True)
                with st.expander("Copy text"):
                    st.code(f"Subject: {e['subject']}\n\n{e['body']}", language=None)
        with rail:
            r = comp.get("EMAIL1")
            panel("Status", field_grid([("Compliance", status_dot(decision_text(r["decision"]), "good" if r and r["decision"] == "APPROVE" else "bad") if r else "-"),
                                        ("Owner", html.escape(owner_state("EMAIL1", r, appr))), ("Prompt", f"email v{e['prompt_version']}"),
                                        ("Promos included", str(len(mk["promos"])))], cols=1), "shield", SEAFOAM)

    # ---------------------------------------------------------------- image prompt
    with t_img:
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            with st.container(border=True):
                card_title("Image prompt", "bolt", SEAFOAM, f"For ChatGPT or DALL-E · subject: {mk['surplus'][0]['item']}")
                st.code(mk["image_prompt"], language=None, wrap_lines=True)
        with rail:
            checks = [("Palette", "Navy, sand, warm white"), ("Pip", "Small sticker, bottom right"), ("Holds", "Nothing off-menu"),
                      ("Text in image", "None"), ("Style", "Flat vector, no gradients")]
            panel("Brand checks", list_view([("Check", ""), ("Setting", "")], [[a, status_dot(b, "good")] for a, b in checks]), "shield", SEAFOAM)

    # ---------------------------------------------------------------- review replies
    with t_rep:
        main, rail = st.columns([2.15, 1], gap="medium")
        drafts = [d for d in rp.get("replies", []) if sent_f in ("All", d["sentiment"])]
        with main:
            with st.container(border=True):
                card_title(f"Review replies ({len(drafts)})", "list", SEAFOAM, "Non-urgent reviews only · negative first")
                if not drafts:
                    st.caption("No drafts. Click Refresh drafts.")
                else:
                    df = pd.DataFrame([{"Review": d["review_id"], "Date": pd.Timestamp(d["date"]).strftime("%b %d"), "Site": d["source_site"],
                                        "Sentiment": d["sentiment"], "Topics": ", ".join(d["themes"]) or "-",
                                        "Compliance": decision_text(comp.get(f"R-{d['review_id']}", {}).get("decision", "-")),
                                        "Owner": owner_state(f"R-{d['review_id']}", comp.get(f"R-{d['review_id']}"), appr),
                                        "Written by": WRITER.get(d["source"], d["source"])} for d in drafts])
                    sel = pick_rows(df, "mk_replies", height=320)
                    chosen = [f"R-{drafts[i]['review_id']}" for i in sel] or [f"R-{drafts[0]['review_id']}"]
                    action_bar(chosen, comp, "mk_r", picked=bool(sel))
            if drafts:
                d = next(x for x in drafts if f"R-{x['review_id']}" == chosen[0])
                with st.container(border=True):
                    detail(comp.get(chosen[0]), f"<div class='tc-ct'>Reply to {d['review_id']} · {html.escape(d['source_site'])} · {d['rating']}★</div>",
                           [("Sentiment", html.escape(d["sentiment"])), ("Prompt", f"reply v{d['prompt_version']}")], original=d["comment"])
        with rail:
            oo = rp.get("owner_only", [])
            panel(f"Owner only ({len(oo)})", list_view([("Review", "nw"), ("Date", "nw"), ("Flag", "")],
                  [[o["review_id"], pd.Timestamp(o["date"]).strftime("%b %d"), html.escape("; ".join(o["reasons"]))] for o in oo], "None")
                  + "<div class='tc-meta'>No draft is written for these.</div>", "shield", CORAL, alert=bool(oo))
