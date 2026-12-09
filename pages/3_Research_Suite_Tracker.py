"""Three-Pillar Research Suite: High-Conviction Ideas, Concall Notes, and Living SME Tracker."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from sme_scanner.models import UniverseStock
from sme_scanner.research_suite import (
    WATCH_STATUSES,
    ConcallNotesStore,
    ConvictionIdeasStore,
    TrackerStatusStore,
    build_living_tracker_df,
    fetch_concall_feed_for_symbols,
    inspect_company_with_stress,
)
from sme_scanner.scorer import scan_single_company
from sme_scanner.screener_client import ScreenerClient

st.set_page_config(
    page_title="Research Suite & Living SME Tracker",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=Inter:wght@400;500;600&display=swap');
    .suite-card {
        border: 1px solid #e2dfd7;
        border-radius: 6px;
        padding: 1.15rem 1.2rem;
        background: #ffffff;
        min-height: 270px;
    }
    .suite-card-active {
        border: 2px solid #c29a48;
        border-radius: 6px;
        padding: 1.15rem 1.2rem;
        background: #fffdf8;
        box-shadow: 0 4px 14px rgba(194, 154, 72, 0.14);
        min-height: 270px;
    }
    .suite-eyebrow {
        font-family: 'Inter', sans-serif;
        font-size: 0.7rem;
        letter-spacing: 0.11em;
        color: #9e7b38;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .suite-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 1.65rem;
        line-height: 1.15;
        color: #14213d;
        font-weight: 700;
        margin-bottom: 0.55rem;
    }
    .suite-desc {
        font-size: 0.88rem;
        color: #475569;
        line-height: 1.45;
        border-bottom: 1px solid #e5e7eb;
        padding-bottom: 0.7rem;
        margin-bottom: 0.65rem;
    }
    .suite-bullets {
        font-size: 0.83rem;
        color: #334155;
        line-height: 1.5;
        padding-left: 0;
        list-style: none;
        margin: 0;
    }
    .suite-bullets li::before {
        content: "◆ ";
        color: #c29a48;
        font-size: 0.72rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _client() -> ScreenerClient:
    return ScreenerClient(cache_path="data/sme_cache.db", min_request_interval_sec=0.35)


@st.cache_resource
def _ideas_store() -> ConvictionIdeasStore:
    return ConvictionIdeasStore()


@st.cache_resource
def _concall_store() -> ConcallNotesStore:
    return ConcallNotesStore()


@st.cache_resource
def _tracker_store() -> TrackerStatusStore:
    return TrackerStatusStore()


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "rs_pillar": "High-conviction research ideas",
        "rs_universe": [],
        "rs_universe_board": "",
        "rs_bundles": {},
        "rs_concall_feed": pd.DataFrame(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="SME_Tracker")
    return buf.getvalue()


def main() -> None:
    _init_state()
    client = _client()
    ideas_store = _ideas_store()
    concall_store = _concall_store()
    tracker_store = _tracker_store()

    # 3-Pillar Hero Cards matching the reference template
    p_cols = st.columns(3)
    cards = [
        (
            "High-conviction research ideas",
            "QUARTERLY · 5–10 IDEAS",
            "💡",
            "Full-length initiation notes on the names that survive the six-stage process, written in the same fixed structure so two notes can be read against each other.",
            [
                "Business model, moat and industry tailwind, stated plainly",
                "Financial deep dive with accounting distortions normalised",
                "Management commentary checked against prior delivery",
                "Valuation range, base target and the level where the thesis breaks",
                "Key risks written as specific falsifiable events, not disclaimers",
            ],
        ),
        (
            "Concall notes",
            "QUARTERLY · ACROSS THE UNIVERSE",
            "🎙️",
            "Distilled management commentary and forward guidance from across the tracked universe — the reading that nobody has bandwidth to do at this scale.",
            [
                "Guidance extracted and dated, so it can be tested later",
                "Delivery against the previous quarter's promises",
                "Changes in tone, capacity plans and customer concentration",
                "Flagged contradictions between the call and the filings",
            ],
        ),
        (
            "SME tracker",
            "LIVING DOCUMENT · 300+ NAMES",
            "🗄️",
            "The working file behind the research: every tracked company with its financial history, filter status and watch flag, updated as results land.",
            [
                "Revenue, margin, cash-flow and balance-sheet history per name",
                "Which quality and growth filters each name currently passes",
                "Watch status — tracked, shortlisted, under review or rated",
                "Sector grouping, so exposure can be seen at a glance",
            ],
        ),
    ]

    for idx, (name, eyebrow, icon, desc, bullets) in enumerate(cards):
        is_act = st.session_state["rs_pillar"] == name
        cls = "suite-card-active" if is_act else "suite-card"
        bullet_html = "".join(f"<li>{b}</li>" for b in bullets)
        with p_cols[idx]:
            st.markdown(
                f"""
                <div class="{cls}">
                    <div class="suite-eyebrow">{icon} &nbsp; {eyebrow}</div>
                    <div class="suite-title">{name}</div>
                    <div class="suite-desc">{desc}</div>
                    <ul class="suite-bullets">{bullet_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Open {name}", key=f"open_pillar_{idx}", width="stretch"):
                st.session_state["rs_pillar"] = name
                st.rerun()

    st.markdown("---")
    active_pillar = st.session_state["rs_pillar"]

    # Sidebar quick selector
    st.sidebar.header("📚 Research Suite")
    sel_pillar = st.sidebar.radio(
        "Workspace",
        [c[0] for c in cards],
        index=[c[0] for c in cards].index(active_pillar),
    )
    st.session_state["rs_pillar"] = sel_pillar
    active_pillar = sel_pillar

    # =========================================================================
    # PILLAR 1: HIGH-CONVICTION RESEARCH IDEAS (5-10 Ideas, Fixed Structure)
    # =========================================================================
    if active_pillar == "High-conviction research ideas":
        st.header("💡 High-Conviction Research Ideas (Fixed Initiation Structure)")
        ideas = ideas_store.load_all()

        c_left, c_right = st.columns([1.3, 1.7])
        with c_left:
            st.subheader("Draft / Update Initiation Note")
            sym_in = st.text_input("SME Symbol on Screener.in", placeholder="e.g. AIMTRON, MONOLITH, E2ERAIL").strip().upper()
            load_btn = st.button("Pull Screener Financials & Normalised Stress Metrics", width="stretch")

            if load_btn and sym_in:
                try:
                    hits = client.search_companies(sym_in)
                    if hits:
                        best = hits[0]
                        u = UniverseStock(
                            screener_id=str(best["id"]),
                            symbol=sym_in,
                            name=best["name"],
                            url_path=best["url"],
                            exchange_board="SME",
                        )
                        with st.spinner(f"Fetching {best['name']}..."):
                            b, stress, _ = inspect_company_with_stress(client, u)
                            st.session_state["rs_bundles"][sym_in] = (b, stress)
                    else:
                        st.warning(f"No company found for {sym_in}")
                except Exception as exc:
                    st.error(f"Fetch failed: {exc}")

            existing = ideas.get(sym_in, {}) if sym_in else {}
            live_tuple = st.session_state["rs_bundles"].get(sym_in)
            default_fin_summary = existing.get("financial_deep_dive", "")
            if live_tuple and not default_fin_summary:
                b, stress = live_tuple
                f = b.fundamental
                t = b.technical
                default_fin_summary = (
                    f"MCap: ₹{f.market_cap_cr} Cr | ROCE: {f.roce_pct}% | ROE: {f.roe_pct}% | "
                    f"D/E: {f.debt_to_equity}x | 3Y CFO/PAT: {stress['cfo_3y_ratio']}x | "
                    f"Other Income % PBT: {stress['latest_oi_share']}% | Stress: {stress['verdict']} | "
                    f"vs 20DEMA: {t.pct_above_dema20}% | RSI: {t.rsi_14}"
                )

            with st.form("idea_form", clear_on_submit=False):
                f_sym = st.text_input("Ticker Symbol", value=sym_in or existing.get("symbol", "")).strip().upper()
                f_name = st.text_input(
                    "Company Name",
                    value=(live_tuple[0].name if live_tuple else existing.get("company", "")),
                )
                f_rating = st.selectbox(
                    "Conviction Status",
                    ["High Conviction", "Under Review", "Watch Flag"],
                    index=["High Conviction", "Under Review", "Watch Flag"].index(existing.get("status", "High Conviction")),
                )
                f_biz = st.text_area(
                    "1. Business Model, Moat & Industry Tailwind",
                    value=existing.get("business_moat", ""),
                    height=95,
                )
                f_fin = st.text_area(
                    "2. Normalised Financial Deep Dive",
                    value=default_fin_summary,
                    height=85,
                )
                f_mgmt = st.text_area(
                    "3. Management Commentary vs Prior Delivery",
                    value=existing.get("mgmt_vs_delivery", ""),
                    height=85,
                )
                v1, v2, v3 = st.columns(3)
                f_val_range = v1.text_input("Valuation Range", value=existing.get("valuation_range", "₹... – ₹..."))
                f_target = v2.number_input("Base Target (₹)", min_value=0.0, value=float(existing.get("base_target", 0.0)), step=10.0)
                f_break = v3.number_input("Thesis Breaks Above/Below (₹)", min_value=0.0, value=float(existing.get("thesis_break_level", 0.0)), step=10.0)
                f_risks = st.text_area(
                    "5. Key Risks (Specific Falsifiable Events)",
                    value=existing.get("falsifiable_risks", ""),
                    height=85,
                    placeholder="e.g. Debtor days exceed 130 for 2 half-years; OPM drops below 12%.",
                )
                submitted = st.form_submit_button("💾 Save Initiation Note", type="primary", width="stretch")
                if submitted and f_sym:
                    ideas_store.upsert(
                        f_sym,
                        {
                            "symbol": f_sym,
                            "company": f_name or f_sym,
                            "status": f_rating,
                            "business_moat": f_biz,
                            "financial_deep_dive": f_fin,
                            "mgmt_vs_delivery": f_mgmt,
                            "valuation_range": f_val_range,
                            "base_target": f_target,
                            "thesis_break_level": f_break,
                            "falsifiable_risks": f_risks,
                        },
                    )
                    st.success(f"Saved initiation note for {f_sym}.")
                    st.rerun()

        with c_right:
            st.subheader(f"Side-by-Side Note Comparator ({len(ideas)} Saved)")
            if not ideas:
                st.info("Save at least one initiation note on the left to read and compare notes side by side.")
            else:
                keys = list(ideas.keys())
                cmp1, cmp2 = st.columns(2)
                sym_a = cmp1.selectbox("Note A", keys, index=0)
                sym_b = cmp2.selectbox("Note B", keys, index=min(1, len(keys) - 1))

                def _render_note(sym_key: str) -> None:
                    n = ideas[sym_key]
                    with st.container(border=True):
                        st.markdown(f"#### {n.get('company', sym_key)} (`{sym_key}`)")
                        st.caption(f"Status: **{n.get('status', '—')}** | Updated: {n.get('updated_at', '')}")
                        st.markdown(f"**1. Business & Moat:** {n.get('business_moat') or '—'}")
                        st.markdown(f"**2. Normalised Financials:** {n.get('financial_deep_dive') or '—'}")
                        st.markdown(f"**3. Mgmt vs Delivery:** {n.get('mgmt_vs_delivery') or '—'}")
                        st.markdown(
                            f"**4. Valuation:** Range `{n.get('valuation_range', '—')}` | "
                            f"Base Target `₹{n.get('base_target', 0)}` | Thesis Break `₹{n.get('thesis_break_level', 0)}`"
                        )
                        st.markdown(f"**5. Falsifiable Risks:** {n.get('falsifiable_risks') or '—'}")

                col_a, col_b = st.columns(2)
                with col_a:
                    _render_note(sym_a)
                with col_b:
                    _render_note(sym_b)

    # =========================================================================
    # PILLAR 2: CONCALL NOTES (Quarterly Across the Universe)
    # =========================================================================
    elif active_pillar == "Concall notes":
        st.header("🎙️ Concall Notes — Distilled Commentary Across the SME Universe")

        tab_log, tab_feed = st.tabs(["📝 Guidance & Contradiction Log", "📡 Live Screener Concall Feed"])

        with tab_log:
            c1, c2 = st.columns([1.2, 1.8])
            with c1:
                st.subheader("Log Concall Note")
                with st.form("concall_form"):
                    cc_sym = st.text_input("Symbol", placeholder="e.g. E2ERAIL").strip().upper()
                    cc_period = st.text_input("Quarter / Call Date", value="H1 FY27")
                    cc_guidance = st.text_area(
                        "Guidance Extracted (Dated & Testable)",
                        height=85,
                        placeholder="e.g. Guided 30% revenue growth & ₹450 Cr order book by Mar 2027.",
                    )
                    cc_delivery = st.selectbox(
                        "Delivery vs Previous Quarter's Promises",
                        ["On-Track", "Beat Promises", "Missed / Delayed", "First Call / Baseline"],
                    )
                    cc_tone = st.text_area(
                        "Tone Shift, Capacity Plans & Customer Concentration",
                        height=80,
                    )
                    cc_contra = st.text_area(
                        "Flagged Contradictions (Call vs Filings / Cash Flows)",
                        height=80,
                        placeholder="e.g. Mgmt claims strong collections, yet debtor days rose from 140 to 220.",
                    )
                    if st.form_submit_button("💾 Save Concall Note", type="primary", width="stretch") and cc_sym:
                        concall_store.add_or_update(
                            {
                                "id": f"{cc_sym}_{cc_period}_{datetime.now().strftime('%H%M%S')}",
                                "symbol": cc_sym,
                                "period": cc_period,
                                "date_logged": datetime.now().strftime("%Y-%m-%d"),
                                "guidance": cc_guidance,
                                "delivery_status": cc_delivery,
                                "tone_capacity": cc_tone,
                                "contradictions": cc_contra,
                            }
                        )
                        st.success(f"Logged concall note for {cc_sym}.")
                        st.rerun()

            with c2:
                notes = concall_store.load_all()
                st.subheader(f"Universe Concall Archive ({len(notes)})")
                filter_sym = st.text_input("Filter Archive by Symbol or Keyword", placeholder="e.g. AIMTRON or debtor...")
                if filter_sym.strip():
                    q = filter_sym.strip().lower()
                    notes = [
                        n for n in notes
                        if q in n.get("symbol", "").lower()
                        or q in n.get("guidance", "").lower()
                        or q in n.get("contradictions", "").lower()
                    ]
                if not notes:
                    st.info("No concall notes logged yet. Add one on the left or inspect the Live Screener Concall Feed tab.")
                for item in notes:
                    with st.container(border=True):
                        h1, h2 = st.columns([4, 1])
                        h1.markdown(
                            f"**{item['symbol']}** — `{item['period']}` · Delivery: **{item['delivery_status']}** · Logged {item['date_logged']}"
                        )
                        if h2.button("Delete", key=f"del_{item['id']}"):
                            concall_store.remove(item["id"])
                            st.rerun()
                        st.write(f"**Guidance:** {item.get('guidance') or '—'}")
                        st.write(f"**Tone & Capex:** {item.get('tone_capacity') or '—'}")
                        if item.get("contradictions"):
                            st.warning(f"🚩 Contradiction Flag: {item['contradictions']}")

        with tab_feed:
            st.caption("Pull latest Transcripts, Investor PPTs, and Recordings directly from Screener.in across top SMEs.")
            f1, f2 = st.columns([2, 1])
            feed_board = f1.selectbox("Source Board", ["NSE SME Emerge", "BSE SME"])
            feed_n = f2.slider("Top N by ROCE to Check", 5, 30, 10, 5)
            if st.button("📡 Fetch Concall Links Across Universe", type="primary"):
                uni = client.fetch_universe(feed_board)
                uni_sorted = sorted(uni, key=lambda x: x.roce_pct or -999, reverse=True)[:feed_n]
                pbar = st.progress(0.0, text="Scanning Screener concalls...")
                feed_df = fetch_concall_feed_for_symbols(
                    client,
                    uni_sorted,
                    progress_cb=lambda frac, msg: pbar.progress(min(1.0, frac), text=msg),
                )
                pbar.empty()
                st.session_state["rs_concall_feed"] = feed_df

            if not st.session_state["rs_concall_feed"].empty:
                st.dataframe(
                    st.session_state["rs_concall_feed"],
                    width="stretch",
                    hide_index=True,
                    column_config={"Link": st.column_config.LinkColumn("Open Doc", display_text="Open ↗")},
                )

    # =========================================================================
    # PILLAR 3: SME TRACKER (LIVING DOCUMENT · 300+ NAMES)
    # =========================================================================
    else:
        st.header("🗄️ Living SME Tracker (300+ Names)")
        t1, t2, t3 = st.columns([1.8, 1.2, 1.2])
        board_choice = t1.selectbox(
            "SME Universe",
            ["Both (NSE Emerge + BSE SME)", "NSE SME Emerge", "BSE SME"],
        )
        if t2.button("🔄 Load / Refresh 300+ Universe", type="primary", width="stretch"):
            prog = st.progress(0.0, text="Loading Screener SME universe...")
            uni = client.fetch_universe(
                board_choice,
                progress_cb=lambda f, m: prog.progress(min(1.0, f), text=m),
            )
            prog.empty()
            st.session_state["rs_universe"] = uni
            st.session_state["rs_universe_board"] = board_choice

        enrich_n = t3.number_input("Deep-Enrich Top N Names", min_value=5, max_value=100, value=15, step=5)

        if not st.session_state["rs_universe"]:
            with st.spinner("Loading Screener NSE SME Emerge universe..."):
                st.session_state["rs_universe"] = client.fetch_universe("NSE SME Emerge")
                st.session_state["rs_universe_board"] = "NSE SME Emerge"

        universe: list[UniverseStock] = st.session_state["rs_universe"]
        if st.button(f"⚡ Update Financial History & Sectors for Top {enrich_n} Names"):
            # Prioritize high-ROCE names not yet deep-scanned in session
            candidates = sorted(universe, key=lambda x: x.roce_pct or -999, reverse=True)[: int(enrich_n)]
            pbar = st.progress(0.0, text="Enriching tracker...")
            for idx, item in enumerate(candidates, start=1):
                pbar.progress(idx / len(candidates), text=f"Updating {idx}/{len(candidates)}: {item.symbol}")
                try:
                    b = scan_single_company(client, item)
                    st.session_state["rs_bundles"][b.symbol] = (b, None)
                except Exception:
                    pass
            pbar.empty()
            st.success(f"Updated {len(candidates)} SMEs in the living tracker.")

        deep_map = {
            sym: val[0] for sym, val in st.session_state["rs_bundles"].items()
        }
        status_map = tracker_store.load_all()
        tracker_df = build_living_tracker_df(universe, deep_map, status_map)

        # KPI Summary
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Tracked Names", len(tracker_df))
        k2.metric("Pass Quality + Growth", int((tracker_df["Filter Status"] == "Pass Quality + Growth").sum()) if not tracker_df.empty else 0)
        k3.metric("Deep History Loaded", int((tracker_df["Deep-Scanned"] == "Yes").sum()) if not tracker_df.empty else 0)
        k4.metric("Shortlisted / Under Review / Rated", int(tracker_df["Watch Status"].isin(["Shortlisted", "Under Review", "Rated"]).sum()) if not tracker_df.empty else 0)
        k5.metric("Watch Flags", int((tracker_df["Watch Status"] == "Watch Flag").sum() + tracker_df["Filter Status"].str.contains("Watch Flag", na=False).sum()) if not tracker_df.empty else 0)

        # Filters & Watch Status Updater
        f1, f2, f3 = st.columns([2, 1.2, 1.2])
        q_trk = f1.text_input("Search Tracker", placeholder="Symbol, company, or sector...")
        ws_filt = f2.multiselect("Watch Status", WATCH_STATUSES)
        fs_filt = f3.multiselect(
            "Filter Status",
            sorted(tracker_df["Filter Status"].unique().tolist()) if not tracker_df.empty else [],
        )

        view_trk = tracker_df.copy()
        if q_trk.strip() and not view_trk.empty:
            ql = q_trk.strip().lower()
            view_trk = view_trk[
                view_trk["Symbol"].str.lower().str.contains(ql, na=False)
                | view_trk["Company"].str.lower().str.contains(ql, na=False)
                | view_trk["Sector"].str.lower().str.contains(ql, na=False)
            ]
        if ws_filt and not view_trk.empty:
            view_trk = view_trk[view_trk["Watch Status"].isin(ws_filt)]
        if fs_filt and not view_trk.empty:
            view_trk = view_trk[view_trk["Filter Status"].isin(fs_filt)]

        st.dataframe(
            view_trk,
            width="stretch",
            height=430,
            hide_index=True,
            column_config={"Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗")},
        )

        # Update Watch Status + Downloads
        u1, u2, u3, u4 = st.columns([1.4, 1.2, 2, 1])
        if not view_trk.empty:
            upd_sym = u1.selectbox("Update Company Status", view_trk["Symbol"].tolist())
            upd_status = u2.selectbox("Watch Status", WATCH_STATUSES)
            upd_note = u3.text_input("Quick Note", placeholder="e.g. Awaiting H2 margin recovery...")
            if u4.button("Save Status", type="primary", width="stretch"):
                tracker_store.set_status(upd_sym, upd_status, quick_note=upd_note)
                st.toast(f"Updated {upd_sym} → {upd_status}")
                st.rerun()

        dl1, dl2 = st.columns([1, 1])
        dl1.download_button(
            "⬇️ Export Living Tracker CSV",
            data=view_trk.to_csv(index=False).encode("utf-8"),
            file_name=f"sme_living_tracker_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            width="stretch",
        )
        dl2.download_button(
            "⬇️ Export Living Tracker Excel",
            data=_to_excel_bytes(view_trk),
            file_name=f"sme_living_tracker_{datetime.now().strftime('%Y%m%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )

        # Sector Grouping & Exposure Visualization
        if not tracker_df.empty:
            st.subheader("Sector Grouping & Exposure")
            sec_grp = (
                tracker_df.groupby("Sector", as_index=False)
                .agg(
                    Companies=("Symbol", "count"),
                    Avg_ROCE=("ROCE %", "mean"),
                    Avg_Qtr_PAT_Var=("Qtr PAT YoY %", "mean"),
                    Total_MCap=("MCap (₹ Cr)", "sum"),
                )
                .sort_values("Companies", ascending=False)
            )
            sc_a, sc_b = st.columns(2)
            with sc_a:
                st.dataframe(sec_grp.round(1), width="stretch", hide_index=True)
            with sc_b:
                fig_sec = px.bar(
                    sec_grp.head(15),
                    x="Sector",
                    y="Companies",
                    color="Avg_ROCE",
                    color_continuous_scale="Viridis",
                    title="Tracked SME Exposure by Sector (Color = Avg ROCE %)",
                    height=340,
                )
                st.plotly_chart(fig_sec, width="stretch")


if __name__ == "__main__":
    main()
