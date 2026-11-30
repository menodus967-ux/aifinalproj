"""TideCrew dashboard: Stage 1 shell. Run with:  streamlit run app.py"""
import pandas as pd
import plotly.express as px
import streamlit as st

from tidecrew.branding import (CORAL, NAVY, SAND, SEAFOAM, apply_branding, header, kpi, sidebar_logo)
from tidecrew.data import load_sales, waste_summary

st.set_page_config(page_title="TideCrew · Tidewater Bakehouse", page_icon="🥐", layout="wide")
apply_branding()


@st.cache_data                      # loads the CSV once, so page changes feel instant
def get_data() -> pd.DataFrame:
    return load_sales()


sales = get_data()

# ---------- sidebar: page menu (later stages switch more pages on) ----------
sidebar_logo()
st.sidebar.markdown("## TideCrew")
page = st.sidebar.radio("Page", [
    "Sales Data",
    "Today's Briefing  (Stage 6)", "Inventory  (Stage 2)", "Reviews  (Stage 3)",
    "Marketing  (Stage 4)", "Compliance Log  (Stage 5)", "Agent Activity  (Stage 6)"])

header()

if page != "Sales Data":
    st.info("This page is built in a later stage. For now, use **Sales Data**.")
    st.stop()

st.title("Sales Data")
st.caption("Fictional data for a class case study. All figures are assumptions.")

# ---------- filters ----------
c1, c2 = st.columns([1, 2])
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
    st.stop()

# ---------- KPI cards ----------
s = waste_summary(view)
k1, k2, k3, k4 = st.columns(4)
with k1: kpi("Revenue / day", f"${s['revenue_per_day']:,.0f}", f"{view.date.nunique()} days shown")
with k2: kpi("Food waste (units)", f"{s['waste_pct_units']:.1f}%", "baked goods + sandwiches")
with k3: kpi("Waste cost / day", f"${s['waste_cost_per_day']:,.2f}", "at unit cost", alert=True)
with k4: kpi("Waste cost / year", f"${s['waste_cost_annual']:,.0f}", "annualized estimate", alert=True)

st.write("")
# ---------- charts ----------
daily = view.groupby(["date", "location"], as_index=False).revenue.sum()
fig = px.line(daily, x="date", y="revenue", color="location",
              color_discrete_map={"Downtown": NAVY, "Beach": SEAFOAM},
              title="Daily revenue by location", labels={"revenue": "Revenue ($)", "date": ""})
fig.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
food = view[view.is_food]
by_item = food.groupby("item").agg(p=("units_produced", "sum"), w=("units_wasted", "sum")).reset_index()
by_item["waste %"] = (100 * by_item.w / by_item.p).round(1)
by_item = by_item.sort_values("waste %")
f2 = px.bar(by_item, x="waste %", y="item", orientation="h", title="Waste % by item",
            color_discrete_sequence=[CORAL])
f2.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", yaxis_title="")
left.plotly_chart(f2, use_container_width=True)

by_wx = food.groupby("weather").agg(p=("units_produced", "sum"), w=("units_wasted", "sum")).reset_index()
by_wx["waste %"] = (100 * by_wx.w / by_wx.p).round(1)
f3 = px.bar(by_wx, x="weather", y="waste %", title="Waste % by weather",
            color_discrete_sequence=[SEAFOAM])
f3.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", xaxis_title="")
right.plotly_chart(f3, use_container_width=True)

with st.expander("Show raw rows"):
    st.dataframe(view.drop(columns=["prod_cost", "is_food"]).sort_values("date", ascending=False),
                 use_container_width=True, height=300)
