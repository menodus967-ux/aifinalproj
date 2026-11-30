"""Brand colors, fonts and small UI helpers shared by every dashboard page."""
import base64
from pathlib import Path
import streamlit as st

NAVY, SAND, WARM_WHITE, SEAFOAM, CORAL = "#1B2F4B", "#E6D3B3", "#FBF7F0", "#7FB5B0", "#E07A5F"
ASSETS = Path(__file__).resolve().parent.parent / "assets"

# The @import only works when the Pi is online. If it is offline, the browser
# silently falls back to the next font in each list (Georgia / system sans).
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600;700&family=Nunito+Sans:wght@400;600;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Nunito Sans', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Fraunces', Georgia, 'Times New Roman', serif !important; color: {NAVY}; }}
[data-testid="stSidebar"] {{ background: {NAVY}; }}
[data-testid="stSidebar"] * {{ color: {WARM_WHITE} !important; }}
.tc-card {{ background: #fff; border: 1px solid {SAND}; border-left: 6px solid {SEAFOAM};
            border-radius: 10px; padding: 14px 16px; }}
.tc-card .label {{ font-size: 0.8rem; text-transform: uppercase; letter-spacing: .05em; opacity: .75; }}
.tc-card .value {{ font-family: 'Fraunces', Georgia, serif; font-size: 1.9rem; font-weight: 700; line-height: 1.2; }}
.tc-card .note  {{ font-size: 0.8rem; opacity: .7; }}
.tc-card.alert  {{ border-left-color: {CORAL}; }}
.tc-hero {{ background-size: cover; background-position: center; border-radius: 14px;
            height: 170px; padding: 18px 26px; margin-bottom: 14px; }}
.tc-hero .t {{ font-family: 'Fraunces', Georgia, serif; font-size: 2.4rem; font-weight: 700; color: {NAVY}; line-height: 1.1; }}
.tc-hero .s {{ color: {NAVY}; opacity: .8; font-size: .95rem; }}
[data-testid="stSidebar"] img {{ border-radius: 14px; }}
.tc-banner-fallback {{ background: linear-gradient(90deg, {SAND}, {WARM_WHITE}); border-radius: 12px;
            padding: 18px 24px; display:flex; align-items:center; gap:16px; margin-bottom: 12px; }}
.tc-banner-fallback .t {{ font-family: 'Fraunces', Georgia, serif; font-size: 2rem; font-weight: 700; color:{NAVY}; }}
.tc-banner-fallback .s {{ opacity:.75; }}
</style>
"""


def apply_branding() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def _b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def sidebar_logo() -> None:
    """Small logo at the top of the sidebar (skipped if assets/logo.png is missing)."""
    logo = ASSETS / "logo.png"
    if logo.exists():
        st.sidebar.image(str(logo), width=150)


def header() -> None:
    """Banner (assets/banner.png) with the TideCrew title on its empty left side.
    Falls back to a simple placeholder if the image is missing."""
    banner, logo = ASSETS / "banner.png", ASSETS / "logo.png"
    if banner.exists():
        st.markdown(
            f"<div class='tc-hero' style=\"background-image:url('data:image/png;base64,{_b64(str(banner))}')\">"
            "<div class='t'>TideCrew</div>"
            "<div class='s'>Tidewater Bakehouse &amp; Caf&eacute; &middot; back-office agents for the owner</div></div>",
            unsafe_allow_html=True)
        return
    c1, c2 = st.columns([1, 6])
    with c1:
        if logo.exists():
            st.image(str(logo), width=90)
        else:
            st.markdown("<div style='font-size:3.2rem;text-align:center'>🐦</div>", unsafe_allow_html=True)
    with c2:
        st.markdown(
            "<div class='tc-banner-fallback' style='margin:0'><div><div class='t'>TideCrew</div>"
            "<div class='s'>Tidewater Bakehouse &amp; Café · back-office agents for the owner</div></div></div>",
            unsafe_allow_html=True)


def kpi(label: str, value: str, note: str = "", alert: bool = False) -> None:
    cls = "tc-card alert" if alert else "tc-card"
    st.markdown(f"<div class='{cls}'><div class='label'>{label}</div><div class='value'>{value}</div>"
                f"<div class='note'>{note}</div></div>", unsafe_allow_html=True)
