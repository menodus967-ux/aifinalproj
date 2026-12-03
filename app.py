"""TideCrew dashboard. Run with:  streamlit run app.py

The app does three jobs (Today, Marketing, Ask Tidewater) plus one evidence page (How It Works).
Each page is views/<name>.py with a render(sales) function. Older pages (sales, inventory, reviews, briefing, compliance,
concierge, activity) stay in views/ and their agents still run behind the scenes, but they are not in the navigation.
"""
import importlib
from pathlib import Path

import pandas as pd
import streamlit as st

from config import DEMO_DATE, day_label
from tidecrew.branding import apply_branding, coming_soon, favicon, nav, owner_header
from tidecrew.data import load_sales

st.set_page_config(page_title="Tidewater Bakehouse · TideCrew", page_icon=favicon(), layout="wide",
                   initial_sidebar_state="collapsed")
apply_branding()

# page name -> (module name in views/, build stage)
PAGES = {"Today": ("today", 8), "Marketing": ("marketing", 8), "Ask Tidewater": ("ask", 8), "How It Works": ("how_it_works", 8)}


@st.cache_data                      # loads the CSV once, so page changes feel instant
def get_data() -> pd.DataFrame:
    return load_sales()


sales = get_data()
owner_header(day_label(DEMO_DATE))
page = nav(list(PAGES))

slug, stage = PAGES[page]
if (Path(__file__).parent / "views" / f"{slug}.py").exists():
    importlib.import_module(f"views.{slug}").render(sales)
else:
    coming_soon(page, stage)
