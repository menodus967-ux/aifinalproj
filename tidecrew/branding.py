"""Brand colors and Lightning-style UI components shared by every dashboard page.

Layout vocabulary (inspired by Salesforce Lightning, in the Tidewater palette):
  global_header()  navy bar with logo, app name and live status chips
  nav()            horizontal tab bar that replaces the sidebar menu
  record_header()  title card with a row of key fields
  path_bar()       chevron progress bar (here: the agent pipeline)
  card_title()     small icon tile + heading, used inside st.container(border=True)
  panel()          right-rail panel with a coloured top edge
  bar_row()        label + value + horizontal bar
  style_fig()      one look for every Plotly chart
"""
import base64
import html
import io
import re
from pathlib import Path
from string import Template

import streamlit as st

NAVY, SAND, WARM_WHITE, SEAFOAM, CORAL = "#1B2F4B", "#E6D3B3", "#FBF7F0", "#7FB5B0", "#E07A5F"
BORDER, MUTED, TRACK = "#E3D8C2", "#5F6F85", "#EEE7D8"     # derived neutrals (darker sand, slate, pale sand)
ASSETS = Path(__file__).resolve().parent.parent / "assets"

# Tiny white glyphs drawn on a 24x24 grid; shown on coloured tiles (no emoji fonts needed on the Pi).
ICONS = {
    "bars":   '<rect x="4" y="12" width="4" height="8"/><rect x="10" y="7" width="4" height="13"/><rect x="16" y="3" width="4" height="17"/>',
    "line":   '<polyline points="3,18 9,11 13,15 21,5" fill="none" stroke="#fff" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>',
    "cloud":  '<circle cx="8.5" cy="10" r="4.2"/><circle cx="14" cy="8.5" r="4.6"/><rect x="4" y="11" width="16" height="7.5" rx="3.7"/>',
    "list":   '<rect x="4" y="5" width="16" height="3" rx="1.5"/><rect x="4" y="10.5" width="16" height="3" rx="1.5"/><rect x="4" y="16" width="10" height="3" rx="1.5"/>',
    "shield": '<path d="M12 2 L20 5 V11 C20 16 16 20 12 22 C8 20 4 16 4 11 V5 Z"/>',
    "bolt":   '<path d="M13 2 L5 13 H11 L10 22 L19 10 H13 Z"/>',
    "tag":    '<path d="M3 4 H12 L21 13 L13 21 L4 12 Z"/><circle cx="8" cy="8.5" r="1.6" fill="#1B2F4B"/>',
}


def _svg(name: str, size: int = 18) -> str:
    return f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="#fff">{ICONS[name]}</svg>'


def _tile(icon: str, color: str, size: int = 34) -> str:
    return (f"<span class='tc-ico' style='background:{color};width:{size}px;height:{size}px'>"
            f"{_svg(icon, int(size * .55))}</span>")


# ----------------------------------------------------------------------------- images (kept small)
@st.cache_resource
def _img_b64(name: str, width: int) -> str:
    """Resize an asset once and return it as a base64 PNG data string ('' if the file is missing)."""
    path = ASSETS / name
    if not path.exists():
        return ""
    from PIL import Image                      # Pillow is installed together with Streamlit
    img = Image.open(path)
    img.thumbnail((width, width * 4))
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def favicon():
    """PIL image for the browser tab icon, or an emoji if the logo is missing."""
    path = ASSETS / "logo.png"
    if not path.exists():
        return "🥐"
    from PIL import Image
    return Image.open(path)


def host_label() -> str:
    """'Raspberry Pi 5' when running on the Pi, otherwise 'Dev machine'. Read from the OS, not guessed."""
    try:
        model = Path("/proc/device-tree/model").read_text().strip("\x00 \n")
        m = re.search(r"Raspberry Pi \d+", model)
        return m.group(0) if m else model
    except Exception:
        return "Dev machine"


# ----------------------------------------------------------------------------- CSS
CSS = Template("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600;700&family=Nunito+Sans:wght@400;600;700&display=swap');
/* If the Pi is offline the @import fails and the browser uses the fallback fonts below. */
html, body, [class*="css"], .stApp { font-family: 'Nunito Sans', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }
.stApp { background: ${WARM}; }
[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"],
#MainMenu, footer { display: none !important; }
.block-container { padding: .9rem 1.6rem 2.5rem; max-width: 1560px; }
h1, h2, h3, h4 { font-family: 'Fraunces', Georgia, 'Times New Roman', serif !important; color: ${NAVY}; }

/* ---- global header ---- */
.tc-gh { background: ${NAVY}; color: #fff; border-radius: 12px 12px 0 0; padding: 10px 18px;
         display: flex; align-items: center; gap: 14px; }
.tc-gh img { width: 42px; height: 42px; border-radius: 50%; background: ${WARM}; padding: 2px; }
.tc-gh .app { font-family: 'Fraunces', Georgia, serif; font-size: 1.4rem; font-weight: 700; line-height: 1.1; }
.tc-gh .biz { opacity: .75; font-size: .82rem; }
.tc-gh .spacer { flex: 1; }
.tc-chip { background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.28); border-radius: 999px;
           padding: 4px 12px; font-size: .78rem; white-space: nowrap; }
.tc-chip .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: ${SEAFOAM}; margin-right: 6px; }

/* ---- nav tabs (a horizontal st.radio dressed as Lightning tabs) ---- */
div[data-testid="stRadio"] > div[role="radiogroup"] { gap: 0; background: #fff; border: 1px solid ${BORDER};
        border-top: none; border-radius: 0 0 12px 12px; padding: 0 8px; flex-wrap: wrap; }
div[data-testid="stRadio"] label[data-baseweb="radio"] { margin: 0; padding: 11px 16px 9px; cursor: pointer;
        border-bottom: 3px solid transparent; }
div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child { display: none; }
div[data-testid="stRadio"] label[data-baseweb="radio"] p { font-size: .95rem; color: ${NAVY}; margin: 0; }
div[data-testid="stRadio"] label[data-baseweb="radio"]:hover { background: ${WARM}; }
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) { border-bottom-color: ${CORAL}; }
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p { font-weight: 700; }

/* ---- icon tile ---- */
.tc-ico { display: inline-flex; align-items: center; justify-content: center; border-radius: 8px; flex: none; }

/* ---- record header ---- */
.tc-rec { background: #fff; border: 1px solid ${BORDER}; border-radius: 12px; padding: 16px 20px 14px; margin: 14px 0 12px;
          background-repeat: no-repeat; background-position: 0 0, right bottom; background-size: 100% 100%, auto 100%; }
.tc-rec .top { display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }
.tc-rec .kind { font-size: .78rem; color: ${MUTED}; }
.tc-rec .title { font-family: 'Fraunces', Georgia, serif; font-size: 1.45rem; font-weight: 700; color: ${NAVY}; line-height: 1.15; }
.tc-fields { display: flex; flex-wrap: wrap; gap: 8px 38px; }
.tc-fields .l { font-size: .74rem; color: ${MUTED}; }
.tc-fields .v { font-size: 1rem; font-weight: 700; color: ${NAVY}; }
.tc-fields .v.alert { color: ${CORAL}; }

/* ---- chevron path ---- */
.tc-path { display: flex; background: #fff; border: 1px solid ${BORDER}; border-radius: 12px; padding: 10px 12px; margin-bottom: 14px; }
.tc-path .s { flex: 1; text-align: center; padding: 9px 4px 9px 20px; font-size: .86rem; background: ${TRACK}; color: ${MUTED};
        margin-left: -6px; white-space: nowrap;
        clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 50%, calc(100% - 14px) 100%, 0 100%, 14px 50%); }
.tc-path .s:first-child { margin-left: 0; padding-left: 8px; border-radius: 999px 0 0 999px;
        clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 50%, calc(100% - 14px) 100%, 0 100%); }
.tc-path .s.done { background: ${SEAFOAM}; color: #fff; font-weight: 700; }
.tc-path .s.current { background: ${NAVY}; color: #fff; font-weight: 700; }

/* ---- cards (st.container(border=True)) ---- */
[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-color: ${BORDER} !important; border-radius: 12px !important; }
.tc-ct { display: flex; align-items: center; gap: 10px; font-family: 'Fraunces', Georgia, serif; font-weight: 700;
         font-size: 1.1rem; color: ${NAVY}; margin-bottom: 4px; }
.tc-cap { font-size: .8rem; color: ${MUTED}; }

/* ---- right-rail panel ---- */
.tc-panel { background: #fff; border: 1px solid ${BORDER}; border-top: 4px solid ${SEAFOAM}; border-radius: 12px;
            padding: 14px 18px 16px; margin-bottom: 14px; }
.tc-panel.alert { border-top-color: ${CORAL}; }
.tc-panel .ph { display: flex; align-items: center; gap: 10px; font-family: 'Fraunces', Georgia, serif;
                font-weight: 700; font-size: 1.1rem; color: ${NAVY}; margin-bottom: 12px; }
.tc-two { display: flex; gap: 18px; }
.tc-two > div { flex: 1; }
.tc-big { font-family: 'Fraunces', Georgia, serif; font-size: 2rem; font-weight: 700; line-height: 1.1; color: ${NAVY}; }
.tc-big.pos { color: #3E8F87; }
.tc-big.neg { color: ${CORAL}; }
.tc-bar { background: ${TRACK}; border-radius: 999px; height: 12px; overflow: hidden; margin: 6px 0 4px; }
.tc-bar i { display: block; height: 100%; border-radius: 999px; }
.tc-row { display: flex; justify-content: space-between; font-size: .9rem; color: ${NAVY}; }
.tc-row b { font-weight: 700; }
.tc-note { font-size: .82rem; color: ${MUTED}; margin-top: 10px; }

/* ---- legacy KPI card (kept so later stages can still use kpi()) ---- */
.tc-card { background: #fff; border: 1px solid ${BORDER}; border-left: 6px solid ${SEAFOAM}; border-radius: 10px; padding: 14px 16px; }
.tc-card .label { font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; opacity: .75; }
.tc-card .value { font-family: 'Fraunces', Georgia, serif; font-size: 1.9rem; font-weight: 700; line-height: 1.2; }
.tc-card .note  { font-size: .8rem; opacity: .7; }
.tc-card.alert  { border-left-color: ${CORAL}; }

/* tabs inside a page (Overview / Details) */
button[data-baseweb="tab"] p { font-size: .95rem; }
</style>
""").substitute(NAVY=NAVY, SAND=SAND, WARM=WARM_WHITE, SEAFOAM=SEAFOAM, CORAL=CORAL,
                BORDER=BORDER, MUTED=MUTED, TRACK=TRACK)


def apply_branding() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------- components
def global_header(model: str, mode: str = "Live data") -> None:
    logo = _img_b64("logo.png", 96)
    img = f"<img src='data:image/png;base64,{logo}' alt='logo'/>" if logo else "<span style='font-size:1.8rem'>🥐</span>"
    st.markdown(
        f"<div class='tc-gh'>{img}<div><div class='app'>TideCrew</div>"
        f"<div class='biz'>Tidewater Bakehouse &amp; Caf&eacute; &middot; St. Petersburg, FL</div></div>"
        f"<div class='spacer'></div>"
        f"<span class='tc-chip'><span class='dot'></span>{html.escape(host_label())}</span>"
        f"<span class='tc-chip'>Local AI: {html.escape(model)}</span>"
        f"<span class='tc-chip'>{html.escape(mode)}</span></div>", unsafe_allow_html=True)


def nav(pages: list[str], key: str = "nav") -> str:
    return st.radio("Navigation", pages, horizontal=True, label_visibility="collapsed", key=key)


def record_header(kind: str, title: str, fields: list[tuple], icon: str = "tag", color: str = SEAFOAM) -> None:
    """fields = [(label, value) or (label, value, 'alert')]"""
    cells = ""
    for f in fields:
        cls = "v alert" if len(f) > 2 and f[2] == "alert" else "v"
        cells += f"<div><div class='l'>{html.escape(f[0])}</div><div class='{cls}'>{html.escape(str(f[1]))}</div></div>"
    banner = _img_b64("banner.png", 900)
    bg = ("background-image: linear-gradient(90deg,#fff 0%,#fff 66%,rgba(255,255,255,.6) 80%,rgba(255,255,255,0) 94%),"
          f"url('data:image/png;base64,{banner}');") if banner else ""
    st.markdown(
        f"<div class='tc-rec' style=\"{bg}\"><div class='top'>{_tile(icon, color, 42)}"
        f"<div><div class='kind'>{html.escape(kind)}</div><div class='title'>{html.escape(title)}</div></div></div>"
        f"<div class='tc-fields'>{cells}</div></div>", unsafe_allow_html=True)


def path_bar(steps: list[tuple[str, str]]) -> None:
    """steps = [(label, 'done' | 'current' | 'todo')]"""
    out = ""
    for label, state in steps:
        mark = "&#10003; " if state == "done" else ""
        out += f"<div class='s {state}'>{mark}{html.escape(label)}</div>"
    st.markdown(f"<div class='tc-path'>{out}</div>", unsafe_allow_html=True)


def card_title(title: str, icon: str = "bars", color: str = SEAFOAM, caption: str = "") -> None:
    cap = f"<div class='tc-cap'>{html.escape(caption)}</div>" if caption else ""
    st.markdown(f"<div class='tc-ct'>{_tile(icon, color, 30)}{html.escape(title)}</div>{cap}", unsafe_allow_html=True)


def panel(title: str, body_html: str, icon: str = "bolt", color: str = SEAFOAM, alert: bool = False) -> None:
    cls = "tc-panel alert" if alert else "tc-panel"
    st.markdown(f"<div class='{cls}'><div class='ph'>{_tile(icon, color, 30)}{html.escape(title)}</div>{body_html}</div>",
                unsafe_allow_html=True)


def bar_row(label: str, value_text: str, pct: float, color: str = SEAFOAM) -> str:
    """Returns HTML (pass it inside panel())."""
    pct = max(0.0, min(100.0, pct))
    return (f"<div style='margin-bottom:10px'><div class='tc-row'><span>{html.escape(label)}</span>"
            f"<b>{html.escape(value_text)}</b></div><div class='tc-bar'><i style='width:{pct:.0f}%;background:{color}'></i></div></div>")


def coming_soon(page: str, stage: int) -> None:
    with st.container(border=True):
        card_title(page, "list", SAND, caption=f"Built in Stage {stage}")
        st.write(f"This page is not built yet. It arrives in **Stage {stage}**.")


def kpi(label: str, value: str, note: str = "", alert: bool = False) -> None:
    cls = "tc-card alert" if alert else "tc-card"
    st.markdown(f"<div class='{cls}'><div class='label'>{label}</div><div class='value'>{value}</div>"
                f"<div class='note'>{note}</div></div>", unsafe_allow_html=True)


def style_fig(fig, height: int = 320):
    """One consistent look for every Plotly chart."""
    fig.update_layout(height=height, margin=dict(l=6, r=6, t=26, b=6), title_text="",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Nunito Sans, Segoe UI, Arial, sans-serif", color=NAVY, size=13),
                      legend=dict(orientation="h", y=1.14, x=0, title_text=""), hoverlabel=dict(font_size=13))
    fig.update_xaxes(showgrid=False, linecolor=BORDER, title_text=None)
    fig.update_yaxes(gridcolor="#EFE7D6", zeroline=False)
    return fig


# ============================================================================= appended: Lightning list views
# Added after Stage 7 for the redesign. Nothing above this line was changed. Every helper returns HTML (like bar_row);
# call lightning_css() once per page before using them.
_LV_CSS = Template("""
<style>
table.tc-lv { width: 100%; border-collapse: collapse; font-size: .86rem; color: ${NAVY}; margin: 2px 0 4px; }
table.tc-lv th { background: #F7F2E8; color: ${MUTED}; font-weight: 700; font-size: .74rem; text-align: left; padding: 7px 10px;
                 border-top: 1px solid ${BORDER}; border-bottom: 1px solid ${BORDER}; white-space: nowrap; }
table.tc-lv td { padding: 8px 10px; border-bottom: 1px solid #EFE7D6; vertical-align: top; }
table.tc-lv tr:hover td { background: #FCFAF5; }
table.tc-lv td.num, table.tc-lv th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
table.tc-lv td.nw { white-space: nowrap; }
.tc-st { white-space: nowrap; font-weight: 600; }
.tc-st i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin: 0 6px 1px 0; vertical-align: middle; }
.tc-badge { display: inline-block; padding: 1px 7px; border-radius: 4px; background: #F1EBDD; color: ${NAVY};
            font-size: .72rem; font-weight: 700; margin-right: 4px; white-space: nowrap; }
.tc-fg { display: grid; grid-template-columns: repeat(var(--cols, 2), minmax(0, 1fr)); column-gap: 28px; }
.tc-fg > div { padding: 6px 0 7px; border-bottom: 1px solid #EFE7D6; min-width: 0; }
.tc-fg .l { font-size: .74rem; color: ${MUTED}; }
.tc-fg .v { font-size: .9rem; color: ${NAVY}; overflow-wrap: anywhere; }
.tc-sec { font-size: .76rem; font-weight: 700; color: ${MUTED}; letter-spacing: .04em; text-transform: uppercase;
          margin: 14px 0 4px; padding-bottom: 5px; border-bottom: 1px solid ${BORDER}; }
.tc-quote { border: 1px solid ${BORDER}; border-radius: 8px; padding: 10px 14px; background: #FDFBF7; color: ${NAVY};
            font-size: .95rem; white-space: pre-wrap; overflow-wrap: anywhere; margin: 6px 0 10px; }
.tc-meta { font-size: .78rem; color: ${MUTED}; }
.tc-tl { position: relative; margin: 4px 0 0 4px; }
.tc-tl .day { font-size: .76rem; font-weight: 700; color: ${MUTED}; margin: 12px 0 6px; }
.tc-tl .it { position: relative; display: flex; gap: 12px; padding: 0 0 12px; }
.tc-tl .it:before { content: ""; position: absolute; left: 13px; top: 28px; bottom: 0; width: 2px; background: #EEE7D8; }
.tc-tl .ic { flex: none; width: 28px; height: 28px; border-radius: 50%; color: #fff; font-size: .72rem; font-weight: 700;
             display: flex; align-items: center; justify-content: center; }
.tc-tl .bd { flex: 1; min-width: 0; font-size: .86rem; color: ${NAVY}; overflow-wrap: anywhere; }
.tc-tl .hd { display: flex; justify-content: space-between; gap: 10px; }
.tc-tl .hd b { font-weight: 700; }
.tc-tl .sub { color: ${MUTED}; font-size: .8rem; }
</style>
""").substitute(NAVY=NAVY, MUTED=MUTED, BORDER=BORDER)
TONES = {"good": "#3E8F87", "bad": CORAL, "warn": "#D9A441", "neutral": "#A99B80", "info": NAVY}


def lightning_css() -> None:
    st.markdown(_LV_CSS, unsafe_allow_html=True)


def status_dot(text: str, tone: str = "neutral") -> str:
    return f"<span class='tc-st'><i style='background:{TONES.get(tone, tone)}'></i>{html.escape(text)}</span>"


def badge(text: str) -> str:
    return f"<span class='tc-badge'>{html.escape(text)}</span>"


def list_view(columns: list[tuple], rows: list[list], empty: str = "No items to show.") -> str:
    """columns = [(label, css_class)] with class '', 'num' or 'nw'; rows = lists of HTML cell strings (escape text yourself)."""
    if not rows:
        return f"<div class='tc-meta' style='padding:10px 2px'>{html.escape(empty)}</div>"
    head = "".join(f"<th class='{c[1] if len(c) > 1 else ''}'>{html.escape(c[0])}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td class='{columns[i][1] if len(columns[i]) > 1 else ''}'>{cell}</td>" for i, cell in enumerate(r)) + "</tr>"
                   for r in rows)
    return f"<div style='overflow-x:auto'><table class='tc-lv'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def field_grid(pairs: list[tuple], cols: int = 2) -> str:
    """pairs = [(label, value_html)]: the 'Details' layout of a Lightning record page."""
    cells = "".join(f"<div><div class='l'>{html.escape(l)}</div><div class='v'>{v}</div></div>" for l, v in pairs)
    return f"<div class='tc-fg' style='--cols:{cols}'>{cells}</div>"


def section(title: str) -> str:
    return f"<div class='tc-sec'>{html.escape(title)}</div>"


def quote(text: str) -> str:
    return f"<div class='tc-quote'>{html.escape(text)}</div>"


def timeline(groups: list[tuple[str, list[dict]]]) -> str:
    """groups = [(day label, [{'icon': 'R', 'color': hex, 'title': str, 'right': str, 'sub': str, 'body': str}])]. Text is escaped here."""
    out = ""
    for day, items in groups:
        out += f"<div class='day'>{html.escape(day)}</div>"
        for it in items:
            out += (f"<div class='it'><div class='ic' style='background:{it.get('color', SEAFOAM)}'>{html.escape(it.get('icon', ''))}</div>"
                    f"<div class='bd'><div class='hd'><span><b>{html.escape(it['title'])}</b> {it.get('tag', '')}</span>"
                    f"<span class='sub'>{html.escape(it.get('right', ''))}</span></div>"
                    + (f"<div>{html.escape(it['body'])}</div>" if it.get("body") else "")
                    + (f"<div class='sub'>{html.escape(it['sub'])}</div>" if it.get("sub") else "") + "</div></div>")
    return f"<div class='tc-tl'>{out}</div>"


# ============================================================================= appended: simplified 3-job app
_SIMPLE_CSS = Template("""
<style>
.tc-pt { margin: 10px 0 4px; }
.tc-pt h1 { font-family: 'Fraunces', Georgia, serif; font-size: 1.9rem; color: ${NAVY}; margin: 0; padding: 0; font-weight: 700; }
.tc-pt .sub { color: ${MUTED}; font-size: .95rem; margin-top: 2px; }
.tc-do { display: block; background: #fff; border: 1px solid ${BORDER}; border-left: 6px solid ${SEAFOAM}; border-radius: 10px;
         padding: 14px 18px; margin: 12px 0 22px; color: ${NAVY}; }
.tc-do.alert { border-left-color: ${CORAL}; }
.tc-do .k { font-size: .74rem; font-weight: 800; letter-spacing: .06em; text-transform: uppercase; color: ${MUTED}; margin-bottom: 4px; }
.tc-do .t { font-size: 1.05rem; line-height: 1.55; }
.tc-issue .sev { display: inline-block; font-size: .72rem; font-weight: 800; letter-spacing: .05em; text-transform: uppercase;
                 padding: 2px 9px; border-radius: 4px; margin-bottom: 6px; }
.tc-issue h3 { font-family: 'Fraunces', Georgia, serif; font-size: 1.25rem; color: ${NAVY}; margin: 2px 0 6px; padding: 0; }
.tc-issue .ev { color: ${NAVY}; font-size: .95rem; margin-bottom: 8px; }
.tc-issue .imp { color: ${MUTED}; font-size: .86rem; }
.tc-steps { margin: 6px 0 4px 0; padding-left: 20px; color: ${NAVY}; font-size: .95rem; line-height: 1.55; }
.tc-steps li { margin-bottom: 4px; }
.tc-who { display: flex; flex-wrap: wrap; gap: 18px; font-size: .86rem; color: ${MUTED}; margin: 8px 0 2px; }
.tc-who b { color: ${NAVY}; font-weight: 700; }
.tc-ready { font-weight: 700; color: #2F6F68; } .tc-change { font-weight: 700; color: #8F3B27; }
.tc-today { display: inline-block; background: rgba(255,255,255,.12); color: #fff; border: 1px solid rgba(255,255,255,.25);
            border-radius: 999px; padding: 5px 14px; font-size: .85rem; font-weight: 600; }
</style>
""").substitute(NAVY=NAVY, MUTED=MUTED, BORDER=BORDER, SEAFOAM=SEAFOAM, CORAL=CORAL)
SEVERITY = {1: ("Urgent", CORAL, "#fff"), 2: ("High", "#F3D9A4", NAVY), 3: ("Watch", "#E4ECEA", NAVY)}


def simple_css() -> None:
    st.markdown(_LV_CSS + _SIMPLE_CSS, unsafe_allow_html=True)


def owner_header(today: str) -> None:
    """Brand bar for the simplified app: logo, name, and the simulated date. No model names, hosts or run times."""
    logo = _img_b64("logo.png", 96)
    img = f"<img src='data:image/png;base64,{logo}' alt='logo'/>" if logo else "<span style='font-size:1.8rem'>🥐</span>"
    st.markdown(_SIMPLE_CSS + f"<div class='tc-gh'>{img}<div><div class='app'>Tidewater Bakehouse &amp; Caf&eacute;</div>"
                f"<div class='biz'>Downtown &middot; Beach &middot; St. Petersburg, FL</div></div><div class='spacer'></div>"
                f"<span class='tc-today'>Today: {html.escape(today)}</span></div>", unsafe_allow_html=True)


def page_title(title: str, subtitle: str = "") -> None:
    st.markdown(f"<div class='tc-pt'><h1>{html.escape(title)}</h1>" + (f"<div class='sub'>{html.escape(subtitle)}</div>" if subtitle else "")
                + "</div>", unsafe_allow_html=True)


def do_this(text_html: str, label: str = "What to do", alert: bool = False) -> None:
    """The 'what should I do?' box at the top of every page."""
    st.markdown(f"<div class='tc-do{' alert' if alert else ''}'><div class='k'>{html.escape(label)}</div><div class='t'>{text_html}</div></div>",
                unsafe_allow_html=True)


def severity_tag(sev: int) -> str:
    label, bg, fg = SEVERITY.get(sev, SEVERITY[3])
    return f"<span class='sev' style='background:{bg};color:{fg}'>{label}</span>"
