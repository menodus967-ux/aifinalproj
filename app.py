"""TideCrew dashboard. Run with:  streamlit run app.py

Pages live in views/ (one file each, with a render(sales) function). To add a page, add its
file; this app finds it automatically. Pages not built yet show a 'coming soon' card.
"""
import importlib
from pathlib import Path

import pandas as pd
import streamlit as st

from config import OLLAMA_MODEL
from tidecrew.branding import apply_branding, coming_soon, favicon, global_header, nav
from tidecrew.data import load_sales
from tidecrew.status import last_run_label

st.set_page_config(page_title="TideCrew · Tidewater Bakehouse", page_icon=favicon(), layout="wide",
                   initial_sidebar_state="collapsed")
apply_branding()

# page name -> (module name in views/, stage that builds it)
PAGES = {
    "Sales Overview": ("sales", 1), "Briefing": ("briefing", 6), "Inventory": ("inventory", 2),
    "Reviews": ("reviews", 3), "Concierge": ("concierge", 5), "Marketing": ("marketing", 4), "Compliance": ("compliance", 5),
    "Agent Activity": ("activity", 6),
}


@st.cache_data                      # loads the CSV once, so page changes feel instant
def get_data() -> pd.DataFrame:
    return load_sales()


sales = get_data()
global_header(model=OLLAMA_MODEL, mode=last_run_label())
page = nav(list(PAGES))

slug, stage = PAGES[page]
if (Path(__file__).parent / "views" / f"{slug}.py").exists():
    importlib.import_module(f"views.{slug}").render(sales)
else:
    coming_soon(page, stage)
