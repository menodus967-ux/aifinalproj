"""Sales Overview page (Stage 1): the data behind the waste problem."""
import pandas as pd
import plotly.express as px
import streamlit as st

from tidecrew.branding import (CORAL, NAVY, SAND, SEAFOAM, bar_row, card_title, panel,
                               path_bar, record_header, style_fig)
from tidecrew.data import waste_summary
from tidecrew.pipeline import pipeline_steps


def _waste_rate(df: pd.DataFrame, weather: str):
    """Waste % of units produced for one weather type (food items only); None if no data."""
    sub = df[df.is_food & (df.weather == weather)]
    made = sub.units_produced.sum()
    return 100 * sub.units_wasted.sum() / made if made else None


def render(sales: pd.DataFrame) -> None:
    # ---------- filters ----------
    c1, c2, _ = st.columns([1, 2, 3])
    loc = c1.selectbox("Location", ["Both", "Downtown", "Beach"])
    d0, d1 = sales.date.min().date(), sales.date.max().date()
    rng = c2.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
    if isinstance(rng, tuple) and len(rng) == 2:
        d0, d1 = rng
    view = sales[(sales.date.dt.date >= d0) & (sales.date.dt.date <= d1)]
    if loc != "Both":
        view = view[view.location == loc]
    if view.empty:
        st.warning("No rows for that selection.")
        return

    s = waste_summary(view)
    days = view.date.nunique()

    # ---------- record header + agent pipeline ----------
    record_header("Sales Overview", "Tidewater Bakehouse & Café", [
        ("Period", f"{d0:%b %d} to {d1:%b %d, %Y} ({days} days)"),
        ("Location", loc if loc != "Both" else "Downtown + Beach"),
        ("Revenue / day", f"${s['revenue_per_day']:,.0f}"),
        ("Food waste", f"{s['waste_pct_units']:.1f}% of units"),
        ("Waste cost / day", f"${s['waste_cost_per_day']:,.2f}", "alert"),
        ("Waste cost / year", f"${s['waste_cost_annual']:,.0f}", "alert"),
    ], icon="bars")
    path_bar(pipeline_steps())

    overview, details = st.tabs(["Overview", "Details"])

    with overview:
        main, rail = st.columns([2.15, 1], gap="medium")
        food = view[view.is_food]

        # ----- left: charts -----
        with main:
            with st.container(border=True):
                card_title("Revenue by location", "line", SEAFOAM, "7-day average, dollars per day")
                daily = (view.groupby(["date", "location"], as_index=False).revenue.sum()
                         .sort_values("date"))
                daily["avg"] = daily.groupby("location").revenue.transform(lambda x: x.rolling(7, min_periods=1).mean())
                fig = px.line(daily, x="date", y="avg", color="location",
                              color_discrete_map={"Downtown": NAVY, "Beach": SEAFOAM},
                              labels={"avg": "Revenue ($)", "date": ""})
                fig.update_traces(line=dict(width=3), hovertemplate="%{x|%b %d}: $%{y:,.0f}")
                st.plotly_chart(style_fig(fig, 300), use_container_width=True)

            a, b = st.columns(2, gap="medium")
            with a:
                with st.container(border=True):
                    card_title("Waste by item", "bars", CORAL, "% of units baked that went unsold")
                    by_item = food.groupby("item").agg(p=("units_produced", "sum"), w=("units_wasted", "sum")).reset_index()
                    by_item["waste %"] = (100 * by_item.w / by_item.p).round(1)
                    f2 = px.bar(by_item.sort_values("waste %"), x="waste %", y="item", orientation="h",
                                color_discrete_sequence=[CORAL], text="waste %")
                    f2.update_traces(textposition="outside", cliponaxis=False)
                    f2.update_yaxes(title_text=None)
                    st.plotly_chart(style_fig(f2, 300), use_container_width=True)
            with b:
                with st.container(border=True):
                    card_title("Waste by weather", "cloud", SEAFOAM, "% of units baked that went unsold")
                    by_wx = food.groupby("weather").agg(p=("units_produced", "sum"), w=("units_wasted", "sum")).reset_index()
                    by_wx["waste %"] = (100 * by_wx.w / by_wx.p).round(1)
                    order = [w for w in ["sunny", "hot", "rainy"] if w in set(by_wx.weather)]
                    f3 = px.bar(by_wx, x="weather", y="waste %", color_discrete_sequence=[SEAFOAM],
                                text="waste %", category_orders={"weather": order})
                    f3.update_traces(textposition="outside", cliponaxis=False)
                    st.plotly_chart(style_fig(f3, 300), use_container_width=True)

        # ----- right rail: outlook + top waste items (all computed from the selected data) -----
        with rail:
            sunny, rainy = _waste_rate(view, "sunny"), _waste_rate(view, "rainy")
            scale = 20.0   # bars run 0-20% so they are comparable
            body = (f"<div class='tc-two'><div><div class='tc-big neg'>{s['waste_pct_units']:.1f}%</div>"
                    f"<div class='tc-cap'>Waste rate, selected view</div></div>")
            if sunny is not None:
                body += (f"<div><div class='tc-big pos'>{sunny:.1f}%</div>"
                         f"<div class='tc-cap'>Waste rate on sunny days</div></div>")
            body += "</div><div style='height:10px'></div>"
            body += bar_row("Selected view", f"{s['waste_pct_units']:.1f}%", 100 * s['waste_pct_units'] / scale, CORAL)
            if sunny is not None:
                body += bar_row("Sunny days", f"{sunny:.1f}%", 100 * sunny / scale, SEAFOAM)
            if rainy is not None:
                body += bar_row("Rainy days", f"{rainy:.1f}%", 100 * rainy / scale, CORAL)
            body += "<div class='tc-note'>The owner's bake plan does not look at the weather. That gap is what the Inventory Agent targets.</div>"
            panel("Waste Outlook", body, icon="bolt", color=CORAL, alert=True)

            top = (food.groupby("item").waste_cost.sum() / days).sort_values(ascending=False).head(4)
            body = "".join(bar_row(name.title(), f"${v:,.2f}/day", 100 * v / top.max(), SAND if i else NAVY)
                           for i, (name, v) in enumerate(top.items()))
            body += "<div class='tc-note'>Waste cost per day at unit cost.</div>"
            panel("Top Waste Items", body, icon="tag", color=SEAFOAM)

    with details:
        with st.container(border=True):
            card_title("Raw rows", "list", SAND, "The CSV behind every number on this page")
            st.dataframe(view.drop(columns=["prod_cost", "is_food"]).sort_values("date", ascending=False),
                         use_container_width=True, height=380)
