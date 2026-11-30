"""Inventory page (Stage 2): tomorrow's bake plan, the 30-day backtest, and the model's limits.

The page only READS cache/inventory.json (written by agents/inventory.py), so it loads instantly.
The "Run Inventory Agent now" button regenerates that file.
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from agents.common import load_cache
from tidecrew.branding import (CORAL, NAVY, SAND, SEAFOAM, bar_row, card_title, kpi, panel,
                               path_bar, record_header, style_fig)
from tidecrew.pipeline import pipeline_steps

OWNER_COLOR, PLAN_COLOR = NAVY, SEAFOAM


def _money(x: float, sign: bool = False) -> str:
    return f"{'+' if sign and x >= 0 else ('-' if x < 0 else '')}${abs(x):,.0f}"


def _run_agent(sales: pd.DataFrame) -> None:
    from agents import inventory                      # imported here so the page loads without scikit-learn work
    with st.spinner("Training the forecast model and replaying the last 30 days (about a minute on the Pi)..."):
        inventory.run(sales)
    st.rerun()


def _plan_table(plans: list, style: str, weekday: str) -> pd.DataFrame:
    p = pd.DataFrame(plans)
    out = pd.DataFrame({
        "Location": p.location, "Item": p["item"].str.title(), "Forecast": p.forecast.round(1),
        "Recommended bake": p[f"rec_{style}"], f"Owner baked last {weekday}": p.owner_last_week,
        "Change": p[f"rec_{style}"] - p.owner_last_week,
        "Chance of selling out": (100 * p[f"stockout_{style}"]).round(0),
        "Expected leftover": p[f"leftover_{style}"].round(1)})
    return out.sort_values(["Location", "Item"]).reset_index(drop=True)


def render(sales: pd.DataFrame) -> None:
    cache = load_cache("inventory")
    stale = cache is not None and "styles" not in cache

    # ---------- filters ----------
    c1, c2, c3, _, c5 = st.columns([1, 1, 1, 0.5, 1.5])
    styles = cache["styles"] if cache and not stale else ["Balanced"]
    weather = c1.selectbox("Tomorrow's weather", ["sunny", "hot", "rainy"],
                           help="The weather forecast is an input: the agent cannot know it. Switch to see how the plan changes.")
    style = c2.selectbox("Plan style", styles, index=styles.index(cache["default_style"]) if cache and not stale else 0,
                         help="Cut waste: bake to the forecast. Balanced: half a safety buffer. Never run out: full buffer.")
    c3.write("")
    if c5.button("Run Inventory Agent now", use_container_width=True):
        _run_agent(sales)

    if cache is None or stale:
        record_header("Inventory Agent", "No bake plan yet", [("Status", "Agent has not run", "alert")], icon="bars")
        path_bar(pipeline_steps())
        with st.container(border=True):
            card_title("Run the agent once", "bolt", CORAL, "Results are saved to disk so this page loads instantly")
            st.write("Click **Run Inventory Agent now**, or in a terminal run `python -m agents.inventory`.")
        return

    plans = cache["plans"][weather] if "plans" in cache and weather in cache["plans"] else None
    bt_all = cache["backtest"]["styles"][style]
    bt = bt_all["weather_known/estimated"]
    worst = bt_all["weather_known/worst_case"]["overall"]
    blind = bt_all["no_weather/estimated"]["overall"]
    o = bt["overall"]
    weekday = cache["forecast_day_name"]
    table = _plan_table(plans, style, weekday)
    total_rec, total_owner = int(table["Recommended bake"].sum()), int(table[f"Owner baked last {weekday}"].sum())
    days = cache["backtest"]["days"]

    # ---------- record header + agent pipeline ----------
    record_header("Inventory Agent", f"Bake plan for {weekday}, {pd.Timestamp(cache['forecast_date']):%b %d, %Y}", [
        ("Data through", f"{pd.Timestamp(cache['data_through']):%b %d}"),
        ("Weather case", weather.title()),
        ("Plan style", style),
        ("Planned bake", f"{total_rec:,} units"),
        (f"Owner baked last {weekday}", f"{total_owner:,} units"),
        (f"Backtest waste cost ({days} days)", f"{_money(o['owner_waste_cost'])} to {_money(o['rec_waste_cost'])}", "alert"),
    ], icon="bars")
    path_bar(pipeline_steps())

    tab_plan, tab_bt, tab_model = st.tabs(["Bake Plan", "Backtest", "Model & Limits"])

    # =============================================================== BAKE PLAN
    with tab_plan:
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            with st.container(border=True):
                card_title("Recommended bake vs owner", "bars", SEAFOAM,
                           f"Units per item. The owner column is what was actually baked last {weekday}.")
                long = table.melt(id_vars=["Location", "Item"],
                                  value_vars=["Recommended bake", f"Owner baked last {weekday}"],
                                  var_name="Plan", value_name="Units")
                long["Plan"] = long.Plan.where(long.Plan == "Recommended bake", f"Owner last {weekday}")
                fig = px.bar(long, x="Item", y="Units", color="Plan", barmode="group", facet_col="Location", text="Units",
                             color_discrete_map={"Recommended bake": PLAN_COLOR, f"Owner last {weekday}": OWNER_COLOR})
                fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
                fig.update_traces(textposition="outside", cliponaxis=False)
                fig.update_xaxes(title_text=None, tickangle=-25)
                fig.update_yaxes(title_text=None)
                fig = style_fig(fig, 350).update_layout(margin=dict(l=6, r=6, t=70, b=6), legend=dict(orientation="h", y=1.22, x=0, title_text=""))
                st.plotly_chart(fig, use_container_width=True)

            with st.container(border=True):
                card_title("Plan table", "list", SAND, "Forecast = expected units customers will buy. Chance and leftover are the model's own odds.")
                st.dataframe(table, use_container_width=True, hide_index=True, height=360, column_config={
                    "Forecast": st.column_config.NumberColumn(format="%.1f"),
                    "Change": st.column_config.NumberColumn(format="%+d"),
                    "Chance of selling out": st.column_config.NumberColumn(format="%d%%"),
                    "Expected leftover": st.column_config.NumberColumn(format="%.1f")})

        with rail:
            body = (f"<div class='tc-two'><div><div class='tc-big'>{total_rec:,}</div><div class='tc-cap'>Recommended units</div></div>"
                    f"<div><div class='tc-big'>{total_owner:,}</div><div class='tc-cap'>Owner, last {weekday}</div></div></div>"
                    "<div style='height:10px'></div>")
            for loc, g in table.groupby("Location"):
                body += bar_row(f"{loc}: plan vs last {weekday}",
                                f"{int(g['Recommended bake'].sum())} vs {int(g[f'Owner baked last {weekday}'].sum())}",
                                100 * g["Recommended bake"].sum() / max(g[f"Owner baked last {weekday}"].sum(), 1) / 1.5, PLAN_COLOR)
            body += "<div class='tc-note'>Bake quantities come from the forecast model in Python. The LLM does not set them.</div>"
            panel("Plan Summary", body, icon="bolt", color=SEAFOAM)

            body = ""
            for loc in ["Beach", "Downtown"]:
                for w in ["sunny", "hot", "rainy"]:
                    t = sum(r[f"rec_{style}"] for r in cache["plans"][w] if r["location"] == loc)
                    body += bar_row(f"{loc}, {w}", f"{t} units", 100 * t / 450, CORAL if w == "rainy" else SEAFOAM)
            body += "<div class='tc-note'>Same day, same style, three weather cases. Rain mostly cuts the Beach.</div>"
            panel("What Weather Changes", body, icon="cloud", color=SEAFOAM)

            share = 100 * cache["censoring"]["share_item_days_sold_out"]
            body = (f"<div class='tc-big neg'>{share:.0f}%</div><div class='tc-cap'>of food item-days sold out</div>"
                    "<div class='tc-note'>When an item sells out, the sales number is only a floor. Customers who arrived "
                    "after it was gone are invisible, so real demand is higher than the data shows. See the Model &amp; Limits tab.</div>")
            panel("Hidden Demand", body, icon="shield", color=CORAL, alert=True)

    # =============================================================== BACKTEST
    with tab_bt:
        win = cache["backtest"]["window"]
        k1, k2, k3, k4 = st.columns(4)
        with k1: kpi("Waste cost, owner", _money(o["owner_waste_cost"]), f"actual, {pd.Timestamp(win[0]):%b %d} to {pd.Timestamp(win[1]):%b %d}")
        with k2: kpi("Waste cost, plan", _money(o["rec_waste_cost"]), f"{style}, estimated")
        with k3: kpi("Net profit change", _money(o["profit_change"], True), "sales minus bake cost, estimated", alert=o["profit_change"] < 0)
        with k4: kpi("Sell-out days", f"{o['owner_sellout_pct']:.0f}% to {o['rec_sellout_pct']:.0f}%", "owner to plan (plan figure runs optimistic)")
        st.write("")
        main, rail = st.columns([2.15, 1], gap="medium")
        with main:
            with st.container(border=True):
                card_title("Waste cost per day", "line", SEAFOAM, f"Last {days} days: what the owner wasted vs what the plan would have")
                daily = pd.DataFrame(bt["daily"]).rename(columns={"owner": "Owner (actual)", "rec": f"Plan: {style} (estimated)"})
                daily["date"] = pd.to_datetime(daily.date)
                long = daily.melt("date", var_name="Series", value_name="Waste cost ($)")
                fig = px.line(long, x="date", y="Waste cost ($)", color="Series",
                              color_discrete_map={"Owner (actual)": OWNER_COLOR, f"Plan: {style} (estimated)": SEAFOAM})
                fig.update_traces(line=dict(width=3), hovertemplate="%{x|%b %d}: $%{y:,.0f}")
                fig.update_xaxes(title_text=None)
                st.plotly_chart(style_fig(fig, 300), use_container_width=True)
            a, b = st.columns(2, gap="medium")
            with a:
                with st.container(border=True):
                    card_title("Waste cost by item", "bars", CORAL, f"Dollars over {days} days")
                    it = pd.DataFrame(bt["by_item"])
                    it = it.assign(Item=it["item"].str.title())[["Item", "owner_waste_cost", "rec_waste_cost"]]
                    it.columns = ["Item", "Owner", "Plan"]
                    fig = px.bar(it.melt("Item", var_name="Who", value_name="Waste $"), y="Item", x="Waste $", color="Who",
                                 orientation="h", barmode="group", color_discrete_map={"Owner": OWNER_COLOR, "Plan": SEAFOAM})
                    fig.update_yaxes(title_text=None)
                    st.plotly_chart(style_fig(fig, 320), use_container_width=True)
            with b:
                with st.container(border=True):
                    card_title("Waste cost by weather", "cloud", SEAFOAM, f"Dollars over {days} days")
                    wx = pd.DataFrame(bt["by_weather"])[["weather", "owner_waste_cost", "rec_waste_cost"]]
                    wx.columns = ["Weather", "Owner", "Plan"]
                    fig = px.bar(wx.melt("Weather", var_name="Who", value_name="Waste $"), x="Weather", y="Waste $", color="Who",
                                 barmode="group", color_discrete_map={"Owner": OWNER_COLOR, "Plan": SEAFOAM},
                                 category_orders={"Weather": ["sunny", "hot", "rainy"]})
                    st.plotly_chart(style_fig(fig, 320), use_container_width=True)

        with rail:
            ann = 365 / days
            body = (f"<div class='tc-two'><div><div class='tc-big pos'>{_money(o['waste_cost_saved'])}</div><div class='tc-cap'>Waste cost saved, {days} days</div></div>"
                    f"<div><div class='tc-big pos'>{_money(o['waste_cost_saved'] * ann)}</div><div class='tc-cap'>If every month looked like this</div></div></div>"
                    "<div style='height:10px'></div>")
            body += bar_row("Owner waste cost", _money(o["owner_waste_cost"]), 100, OWNER_COLOR)
            body += bar_row("Plan waste cost", _money(o["rec_waste_cost"]), 100 * o["rec_waste_cost"] / max(o["owner_waste_cost"], 1), SEAFOAM)
            body += bar_row("Owner waste rate", f"{o['owner_waste_pct']:.1f}%", 100 * o["owner_waste_pct"] / 15, OWNER_COLOR)
            body += bar_row("Plan waste rate", f"{o['rec_waste_pct']:.1f}%", 100 * o["rec_waste_pct"] / 15, SEAFOAM)
            body += "<div class='tc-note'>Estimate. The annual figure only extends this one 30-day window.</div>"
            panel("Estimated Savings", body, icon="tag", color=SEAFOAM)

            body = (f"<div class='tc-big neg'>{_money(worst['profit_change'], True)}</div><div class='tc-cap'>Profit change if there is NO hidden demand</div>"
                    "<div style='height:8px'></div>")
            body += bar_row("Plan waste cost, worst case", _money(worst["rec_waste_cost"]), 100 * worst["rec_waste_cost"] / max(worst["owner_waste_cost"], 1) / 1.5, CORAL)
            body += ("<div class='tc-note'>This treats every sold-out day as if demand ended exactly at the sales number. "
                     "It is the pessimistic bound. The headline numbers assume some demand was missed.</div>")
            panel("Worst Case", body, icon="shield", color=CORAL, alert=True)

            body = bar_row("Waste cost with weather forecast", _money(o["rec_waste_cost"]), 100 * o["rec_waste_cost"] / max(o["owner_waste_cost"], 1), SEAFOAM)
            body += bar_row("Waste cost, no forecast (assume sunny)", _money(blind["rec_waste_cost"]), 100 * blind["rec_waste_cost"] / max(o["owner_waste_cost"], 1), SAND)
            body += (f"<div class='tc-note'>The backtest uses the real weather as a perfect forecast. Without one, profit change is "
                     f"{_money(blind['profit_change'], True)} instead of {_money(o['profit_change'], True)}.</div>")
            panel("If the Forecast Is Wrong", body, icon="cloud", color=SEAFOAM)

        with st.expander("All plan styles, side by side"):
            rows = []
            for s_name in cache["styles"]:
                e = cache["backtest"]["styles"][s_name]["weather_known/estimated"]["overall"]
                w = cache["backtest"]["styles"][s_name]["weather_known/worst_case"]["overall"]
                rows.append({"Style": s_name, "Units baked": e["rec_made"], "Waste units": round(e["rec_waste_units"]),
                             "Waste cost": round(e["rec_waste_cost"]), "Waste %": e["rec_waste_pct"],
                             "Sell-out days %": e["rec_sellout_pct"], "Profit change": round(e["profit_change"]),
                             "Profit change, worst case": round(w["profit_change"])})
            rows.insert(0, {"Style": "Owner (actual)", "Units baked": o["owner_made"], "Waste units": round(o["owner_waste_units"]),
                            "Waste cost": round(o["owner_waste_cost"]), "Waste %": o["owner_waste_pct"],
                            "Sell-out days %": o["owner_sellout_pct"], "Profit change": 0, "Profit change, worst case": 0})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # =============================================================== MODEL & LIMITS
    with tab_model:
        main, rail = st.columns([2.15, 1], gap="medium")
        acc, m = cache["backtest"]["accuracy"], cache["model"]
        with main:
            with st.container(border=True):
                card_title("How good is the forecast?", "line", SEAFOAM, f"Average miss in units per item-day over the last {days} days (lower is better)")
                df = pd.DataFrame({
                    "Method": ["Gradient boosting model", "Same weekday last week"],
                    "Miss, all days": [acc["model_mae"], acc["same_day_last_week_mae"]],
                    "Miss, days that did not sell out": [acc["model_mae_unsold_days"], acc["same_day_last_week_mae_unsold_days"]]})
                st.dataframe(df, hide_index=True, use_container_width=True)
                st.caption("Measured against units sold, the only demand the shop can see. Read with care: on sold-out days, units sold "
                           "equals what the owner baked, and the owner's bake already follows last week's number. That makes 'same weekday "
                           "last week' look better than it is. On days that did not sell out the two are about equal. "
                           "What the model adds is the weather effect and a correction for sold-out days. The Backtest tab shows what that is worth in dollars.")
            with st.container(border=True):
                card_title("How the plan is built", "list", SAND, "Python does the numbers; no LLM")
                st.markdown(
                    f"1. **Forecast.** A gradient-boosting model ({m['n_estimators']} trees, depth {m['max_depth']}) predicts units sold for every "
                    "location and food item from weekday, weather, holiday, and recent sales (yesterday, same weekday last week, 7-day average and peak).\n"
                    "2. **Safety buffer.** Baking one too few loses the margin (price minus cost); baking one too many loses the cost. "
                    "The buffer is the standard newsvendor rule: bake to the (price - cost) / price level of the forecast error. "
                    "Plan styles use none, half, or all of it.\n"
                    "3. **Backtest.** The model is trained only on days before the last 30, then those 30 days are replayed and compared with what the owner really baked.\n"
                    "4. **Lattes** are made to order, so they are not planned.")
        with rail:
            share, last30 = 100 * cache["censoring"]["share_item_days_sold_out"], 100 * cache["censoring"]["share_last_30_days"]
            body = (f"<div class='tc-two'><div><div class='tc-big neg'>{share:.0f}%</div><div class='tc-cap'>Item-days sold out, all data</div></div>"
                    f"<div><div class='tc-big neg'>{last30:.0f}%</div><div class='tc-cap'>Last 30 days</div></div></div>"
                    "<div style='height:10px'></div>"
                    "<div class='tc-note'><b>Censored demand.</b> Units sold can never exceed units baked. When an item sells out, "
                    "the sales number is a floor on real demand and later customers are invisible. A model trained on it learns demand that is too low.</div>"
                    "<div class='tc-note'><b>What the agent does about it.</b> It uses sold-out flags as inputs, and on sold-out days it swaps the capped number "
                    "for an estimate of real demand before refitting. This reduces the bias and does not remove it.</div>"
                    "<div class='tc-note'><b>What to trust.</b> Waste dollars and profit are the headline numbers. "
                    "The sell-out rate for the plan is the least reliable one and tends to look better than it would be. "
                    "The Worst Case panel shows the result with no hidden demand at all.</div>")
            panel("Known Limitation", body, icon="shield", color=CORAL, alert=True)
            body = (f"<div class='tc-note' style='margin-top:0'>Trained on {m['trained_on_rows']:,} item-days. Last run: {cache['generated_at'].replace('T', ' ')}, "
                    f"{cache['seconds']}s on this machine. Holidays after the data ends use a short calendar (Dec 25, Jan 1).</div>")
            panel("Run Details", body, icon="list", color=SEAFOAM)
