"""Main Streamlit entrypoint with clean top navigation and white editorial styling."""

from __future__ import annotations

import importlib
from pathlib import Path

import streamlit as st

from sme_scanner import (
    bhavcopy,
    canslim_intraday,
    doc_reader,
    fundamental,
    models,
    research_pipeline,
    research_suite,
    scorer,
    screener_client,
    storyline,
    technical,
)
from views import (
    company_dossier,
    discovery_scanner,
    doc_reader_ui,
    fixed_table,
    intraday_pulse,
    research_desk,
    six_stage_process,
)

_WATCHED_MODULES = [
    models,
    technical,
    fundamental,
    screener_client,
    bhavcopy,
    scorer,
    storyline,
    canslim_intraday,
    research_pipeline,
    research_suite,
    doc_reader,
    fixed_table,
    doc_reader_ui,
    company_dossier,
    discovery_scanner,
    intraday_pulse,
    six_stage_process,
    research_desk,
]


@st.cache_resource
def _module_mtime_cache() -> dict[str, float]:
    """Track loaded module timestamps so git-pull updates reload without requiring manual Reboot."""
    mtimes: dict[str, float] = {}
    for mod in _WATCHED_MODULES:
        fpath = getattr(mod, "__file__", None)
        if fpath and Path(fpath).exists():
            mtimes[mod.__name__] = Path(fpath).stat().st_mtime
    return mtimes


def _reload_updated_submodules() -> None:
    """Reload any submodule whose .py file changed on disk since this worker started."""
    recorded = _module_mtime_cache()
    changed = False
    for mod in _WATCHED_MODULES:
        fpath = getattr(mod, "__file__", None)
        if not fpath or not Path(fpath).exists():
            continue
        cur_mtime = Path(fpath).stat().st_mtime
        if cur_mtime > recorded.get(mod.__name__, 0.0) or changed:
            importlib.reload(mod)
            recorded[mod.__name__] = cur_mtime
            changed = True


_reload_updated_submodules()

st.set_page_config(
    page_title="SME Equity Research & Scanner",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Global White + Navy (#14213D) + Muted Gold (#B89348) Editorial CSS
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,600;0,700;1,600&family=Inter:wght@400;500;600&display=swap');
    .stApp {
        background-color: #FFFFFF;
        color: #14213D;
    }
    section[data-testid="stSidebar"] {
        background-color: #F8F7F4;
        border-right: 1px solid #E5E2DA;
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2rem;
    }
    /* Hide Streamlit's floating dataframe / element hover toolbar & Plotly modebar everywhere */
    [data-testid="stElementToolbar"],
    [data-testid="stElementToolbarButtonContainer"],
    .stElementToolbar,
    .modebar,
    .modebar-container {
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }
    /* Crisp institutional border around tables, no resize handles */
    [data-testid="stDataFrame"] {
        border: 1px solid #E2DFD7;
        border-radius: 6px;
        overflow: hidden;
    }
    [data-testid="stDataFrameResizable"] {
        resize: none !important;
    }
    /* Refined aesthetic KPI & metric cards (prevents oversized text & ellipsis clipping) */
    [data-testid="stMetric"] {
        background: #FAF9F6;
        border: 1px solid #EAE7DF;
        border-radius: 8px;
        padding: 0.52rem 0.68rem;
    }
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] {
        font-size: 0.72rem !important;
        font-weight: 500 !important;
        color: #64748B !important;
        margin-bottom: 0.12rem !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {
        font-size: 1.15rem !important;
        font-weight: 600 !important;
        color: #14213D !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.70rem !important;
        margin-top: 0.12rem !important;
    }
    /* Fixed editorial table styling */
    .ft-hdr {
        background: #F8F7F4;
        color: #475569;
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        padding: 0.42rem 0.35rem;
        border-top: 1px solid #E2DFD7;
        border-bottom: 1.5px solid #D6D3CD;
        white-space: nowrap;
    }
    .ft-cell {
        font-size: 0.85rem;
        padding: 0.28rem 0.35rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .ft-divider {
        border-bottom: 1px solid #F1EFEA;
        margin: 0.08rem 0 0.14rem 0;
    }
    /* Clickable sort headers on fixed editorial tables */
    [class*="st-key-"][class*="_hdr_"] button {
        background: #F8F7F4 !important;
        color: #475569 !important;
        border: none !important;
        border-top: 1px solid #E2DFD7 !important;
        border-bottom: 1.5px solid #D6D3CD !important;
        border-radius: 0 !important;
        font-size: 0.72rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.03em !important;
        padding: 0.36rem 0.25rem !important;
        min-height: 0 !important;
        box-shadow: none !important;
        white-space: nowrap !important;
    }
    [class*="st-key-"][class*="_hdr_"] button:hover {
        background: #EFECE5 !important;
        color: #14213D !important;
    }
    button[data-testid="stBaseButton-tertiary"] {
        padding: 0.12rem 0.25rem !important;
        min-height: 0 !important;
        color: #1D4ED8 !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
        justify-content: flex-start !important;
    }
    button[data-testid="stBaseButton-tertiary"]:hover {
        text-decoration: underline !important;
        color: #14213D !important;
    }
    .ed-eyebrow {
        font-family: 'Inter', sans-serif;
        font-size: 0.74rem;
        letter-spacing: 0.14em;
        color: #9E7B38;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
    }
    .ed-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 2.35rem;
        line-height: 1.1;
        color: #14213D;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
    }
    .ed-title em {
        color: #B89348;
        font-style: italic;
        font-weight: 600;
    }
    .ed-subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 0.94rem;
        color: #475569;
        max-width: 780px;
        line-height: 1.5;
        margin-bottom: 1.1rem;
    }
    .flag-green {
        background: #ECFDF5;
        border-left: 3px solid #0F766E;
        color: #14213D;
        padding: 0.45rem 0.75rem;
        margin-bottom: 0.35rem;
        border-radius: 0.3rem;
        font-size: 0.88rem;
    }
    .flag-red {
        background: #FEF2F2;
        border-left: 3px solid #DC2626;
        color: #14213D;
        padding: 0.45rem 0.75rem;
        margin-bottom: 0.35rem;
        border-radius: 0.3rem;
        font-size: 0.88rem;
    }
    .stage-pill {
        border: 1px solid #D4AF61;
        border-radius: 8px;
        padding: 0.6rem 0.7rem;
        background: #FAF8F3;
        min-height: 86px;
    }
    .stage-pill-active {
        border: 2px solid #B89348;
        border-radius: 8px;
        padding: 0.6rem 0.7rem;
        background: #F6EFE0;
        min-height: 86px;
    }
    .stage-num {
        display: inline-block;
        width: 24px;
        height: 24px;
        line-height: 22px;
        text-align: center;
        border-radius: 50%;
        border: 1.5px solid #B89348;
        color: #14213D;
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-weight: 700;
        font-size: 0.9rem;
        margin-right: 6px;
        background: #FFFFFF;
    }
    .stage-num-active {
        background: #B89348;
        color: #FFFFFF;
    }
    .stage-label {
        font-size: 0.66rem;
        letter-spacing: 0.1em;
        color: #9E7B38;
        font-weight: 600;
        text-transform: uppercase;
    }
    .stage-name {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 1.1rem;
        font-weight: 700;
        color: #14213D;
        margin-top: 2px;
    }
    .stage-card {
        border-left: 4px solid #B89348;
        background: #FAF8F3;
        padding: 0.85rem 1.05rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 1rem;
    }
    .suite-card {
        border: 1px solid #E2DFD7;
        border-radius: 6px;
        padding: 1.1rem 1.15rem;
        background: #FFFFFF;
        min-height: 265px;
    }
    .suite-card-active {
        border: 2px solid #B89348;
        border-radius: 6px;
        padding: 1.1rem 1.15rem;
        background: #FFFDF8;
        min-height: 265px;
    }
    .suite-eyebrow {
        font-family: 'Inter', sans-serif;
        font-size: 0.68rem;
        letter-spacing: 0.11em;
        color: #9E7B38;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }
    .suite-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 1.55rem;
        line-height: 1.15;
        color: #14213D;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .suite-desc {
        font-size: 0.86rem;
        color: #475569;
        line-height: 1.45;
        border-bottom: 1px solid #E5E7EB;
        padding-bottom: 0.65rem;
        margin-bottom: 0.6rem;
    }
    .suite-bullets {
        font-size: 0.82rem;
        color: #334155;
        line-height: 1.48;
        padding-left: 0;
        list-style: none;
        margin: 0;
    }
    .suite-bullets li::before {
        content: "◆ ";
        color: #B89348;
        font-size: 0.7rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

import inspect as _inspect

pages = [
    st.Page(discovery_scanner.render, title="SME Discovery", icon=":material/travel_explore:", url_path="", default=True),
    st.Page(intraday_pulse.render, title="Intraday Pulse", icon=":material/bolt:", url_path="intraday"),
    st.Page(six_stage_process.render, title="Research Process", icon=":material/account_tree:", url_path="process"),
    st.Page(research_desk.render, title="Ideas, Concalls & Ledger", icon=":material/library_books:", url_path="desk"),
]

# Keep legacy & root-alias routes working silently so old bookmarks or /discovery never trigger "Page not found"
if "visibility" in _inspect.signature(st.Page).parameters:
    _alias_routes = [
        (discovery_scanner.render, "SME Discovery", "discovery"),
        (discovery_scanner.render, "SME Discovery", "app"),
        (discovery_scanner.render, "SME Discovery", "SME_Discovery"),
        (discovery_scanner.render, "SME Discovery", "scanner"),
        (discovery_scanner.render, "SME Discovery", "watchlist"),
        (intraday_pulse.render, "Intraday Pulse", "Intraday_SME_Dashboard"),
        (intraday_pulse.render, "Intraday Pulse", "1_Intraday_SME_Dashboard"),
        (six_stage_process.render, "Research Process", "Research_Pipeline"),
        (six_stage_process.render, "Research Process", "2_Research_Pipeline"),
        (research_desk.render, "Ideas, Concalls & Ledger", "Research_Suite_Tracker"),
        (research_desk.render, "Ideas, Concalls & Ledger", "3_Research_Suite_Tracker"),
    ]
    for _fn, _title, _upath in _alias_routes:
        pages.append(st.Page(_fn, title=_title, url_path=_upath, visibility="hidden"))

# Show live background audit status on every page so user knows it did not stop
_audit_mgr = discovery_scanner._get_audit_manager()
_bg_state, _bg_bundles = _audit_mgr.snapshot()
if _bg_bundles and "scanned_bundles" in st.session_state:
    st.session_state["scanned_bundles"].update(_bg_bundles)
if _bg_state.running:
    st.sidebar.info(
        f"Background Audit running: **{_bg_state.completed}/{_bg_state.total}** "
        f"({_bg_state.current_symbol})"
    )

nav = st.navigation(pages, position="top")
nav.run()
