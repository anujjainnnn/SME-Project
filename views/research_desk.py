"""Research Desk: Conviction Notes, Autonomous Concall/Report Reader, and Living SME Ledger."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from sme_scanner.models import UniverseStock
from sme_scanner.research_pipeline import fetch_research_context
from sme_scanner.research_suite import (
    WATCH_STATUSES,
    ConcallNotesStore,
    ConvictionIdeasStore,
    TrackerStatusStore,
    build_living_tracker_df,
    inspect_company_with_stress,
)
from sme_scanner.scorer import WatchlistStore, resolve_display_symbol, scan_single_company
from sme_scanner.screener_client import ScreenerClient
from sme_scanner.storyline import build_financial_storyline
from views.company_dossier import render_screener_dossier, show_clean_chart
from views.doc_reader_ui import render_autonomous_doc_reader
from views.fixed_table import render_fixed_clickable_table


@st.cache_resource
def _client(_ver: int = 4) -> ScreenerClient:
    return ScreenerClient(cache_path="data/sme_cache.db", min_request_interval_sec=0.35)


def _ideas_store() -> ConvictionIdeasStore:
    return ConvictionIdeasStore()


def _concall_store() -> ConcallNotesStore:
    return ConcallNotesStore()


def _tracker_store() -> TrackerStatusStore:
    return TrackerStatusStore()


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "rs_universe": [],
        "rs_bundles": {},
        "rs_doc_ctx": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Reuse universe & audited bundles from Discovery if already loaded
    if not st.session_state["rs_universe"] and st.session_state.get("universe"):
        st.session_state["rs_universe"] = st.session_state["universe"]
    if st.session_state.get("scanned_bundles"):
        for sym, b in st.session_state["scanned_bundles"].items():
            if sym not in st.session_state["rs_bundles"]:
                st.session_state["rs_bundles"][sym] = (b, None)


def _to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="SME_Ledger")
    return buf.getvalue()


def render() -> None:
    _init_state()
    client = _client()
    ideas_store = _ideas_store()
    concall_store = _concall_store()
    tracker_store = _tracker_store()

    st.markdown(
        """
        <div class="ed-eyebrow">04 &nbsp; RESEARCH DESK &nbsp; ————————</div>
        <h1 class="ed-title">Conviction Notes, <em>Concall Reader</em> &amp; Living Ledger</h1>
        <p class="ed-subtitle">
            Standardized initiation memos, automated PDF highlight extraction across concalls &amp; annual reports,
            and your living SME tracking ledger.
        </p>
        """,
        unsafe_allow_html=True,
    )

    tab_ideas, tab_concalls, tab_ledger = st.tabs(
        [
            "Conviction Notes (5–10 Ideas)",
            "Concall & Report Reader",
            "Living SME Ledger",
        ]
    )

    # =========================================================================
    # TAB 1: CONVICTION NOTES (5-10 IDEAS)
    # =========================================================================
    with tab_ideas:
        ideas = ideas_store.load_all()
        c_left, c_right = st.columns([1.25, 1.75])

        with c_left:
            with st.container(border=True):
                st.subheader("Draft / Update Note")
                sym_in = st.text_input("SME Symbol on Screener.in", placeholder="e.g. AIMTRON, MONOLITH, E2ERAIL").strip().upper()
                if st.button("Pull Screener Financials & Stress Verdict", width="stretch") and sym_in:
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

                existing = ideas.get(sym_in, {}) if sym_in else {}
                live_tuple = st.session_state["rs_bundles"].get(sym_in)
                default_fin = existing.get("financial_deep_dive", "")
                if live_tuple and not default_fin:
                    b, stress = live_tuple
                    fin_story = build_financial_storyline(b, stress=stress)
                    default_fin = (
                        f"{fin_story['growth_story']} {fin_story['margin_story']} {fin_story['cash_story']}"
                    ).replace("**", "")

                with st.form("idea_form"):
                    f_sym = st.text_input("Ticker Symbol", value=sym_in or existing.get("symbol", "")).strip().upper()
                    f_name = st.text_input("Company Name", value=(live_tuple[0].name if live_tuple else existing.get("company", "")))
                    f_rating = st.selectbox(
                        "Status",
                        ["High Conviction", "Under Review", "Watch Flag"],
                        index=["High Conviction", "Under Review", "Watch Flag"].index(existing.get("status", "High Conviction")),
                    )
                    f_biz = st.text_area("1. Business Model, Moat & Tailwind", value=existing.get("business_moat", ""), height=80)
                    f_fin = st.text_area("2. Normalised Financial Deep Dive", value=default_fin, height=75)
                    f_mgmt = st.text_area("3. Management Commentary vs Delivery", value=existing.get("mgmt_vs_delivery", ""), height=75)
                    v1, v2, v3 = st.columns(3)
                    f_val_range = v1.text_input("Fair Range", value=existing.get("valuation_range", "₹... – ₹..."))
                    f_target = v2.number_input("Base Target (₹)", min_value=0.0, value=float(existing.get("base_target", 0.0)), step=10.0)
                    f_break = v3.number_input("Thesis Breaks (₹)", min_value=0.0, value=float(existing.get("thesis_break_level", 0.0)), step=10.0)
                    f_risks = st.text_area("5. Falsifiable Key Risks", value=existing.get("falsifiable_risks", ""), height=75)
                    if st.form_submit_button("Save Initiation Note", type="primary", width="stretch") and f_sym:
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
                        st.success(f"Saved note for {f_sym}.")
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
                col_a, col_b = st.columns(2)
                for col_w, sk in [(col_a, sym_a), (col_b, sym_b)]:
                    n = ideas[sk]
                    with col_w, st.container(border=True):
                        st.markdown(f"#### {n.get('company', sk)} (`{sk}`)")
                        st.caption(f"**{n.get('status', '—')}** · Updated {n.get('updated_at', '')}")
                        st.markdown(f"**1. Business & Moat:** {n.get('business_moat') or '—'}")
                        st.markdown(f"**2. Normalised Financials:** {n.get('financial_deep_dive') or '—'}")
                        st.markdown(f"**3. Mgmt vs Delivery:** {n.get('mgmt_vs_delivery') or '—'}")
                        st.markdown(f"**4. Valuation:** `{n.get('valuation_range', '—')}` | Target `₹{n.get('base_target', 0)}` | Break `₹{n.get('thesis_break_level', 0)}`")
                        st.markdown(f"**5. Falsifiable Risks:** {n.get('falsifiable_risks') or '—'}")

    # =========================================================================
    # TAB 2: AUTONOMOUS CONCALL & REPORT READER + LOG
    # =========================================================================
    with tab_concalls:
        st.subheader("Read Concalls, PPTs & Annual Reports Automatically")
        rc1, rc2 = st.columns([2.2, 1])
        doc_sym = rc1.text_input("Enter SME Symbol to Fetch Concalls & Reports", placeholder="e.g. AIMTRON, E2ERAIL, OPTIVALUE", key="desk_doc_sym").strip().upper()
        if rc2.button("Load Screener Documents", type="primary", width="stretch") and doc_sym:
            hits = client.search_companies(doc_sym)
            if hits:
                with st.spinner(f"Fetching documents for {hits[0]['name']}..."):
                    st.session_state["rs_doc_ctx"][doc_sym] = fetch_research_context(client, hits[0]["url"])
            else:
                st.warning(f"No company found for {doc_sym}")

        active_doc_sym = doc_sym or "UPLOAD"
        docs_for_sym = st.session_state["rs_doc_ctx"].get(doc_sym, {}).get("docs", {}) if doc_sym else {}
        extracted = render_autonomous_doc_reader(client, docs=docs_for_sym, symbol=active_doc_sym, key_prefix="desk_doc")

        st.markdown("---")
        c1, c2 = st.columns([1.2, 1.8])
        with c1:
            st.subheader("Save to Concall Log")
            prefill_guid = (
                extracted.get("executive_story", "").replace("**", "")
                if (extracted and not extracted.get("error") and extracted.get("executive_story"))
                else ("\n".join(f"- {x}" for x in extracted.get("guidance", [])[:3]) if (extracted and not extracted.get("error")) else "")
            )
            prefill_risk = "\n".join(f"- {x}" for x in extracted.get("risks", [])[:2]) if (extracted and not extracted.get("error")) else ""
            with st.form("concall_form"):
                cc_sym = st.text_input("Symbol", value=doc_sym).strip().upper()
                cc_period = st.text_input("Quarter / Call Date", value="H1 FY27")
                cc_guidance = st.text_area("Guidance Extracted (Dated & Testable)", value=prefill_guid, height=85)
                cc_delivery = st.selectbox("Delivery vs Prior Promises", ["On-Track", "Beat Promises", "Missed / Delayed", "First Call / Baseline"])
                cc_tone = st.text_area("Tone Shift, Capacity Plans & Clients", value=extracted.get("tone", "") if extracted else "", height=70)
                cc_contra = st.text_area("Flagged Contradictions / Risks", value=prefill_risk, height=75)
                if st.form_submit_button("Save Concall Note", type="primary", width="stretch") and cc_sym:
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
                    st.success(f"Saved concall note for {cc_sym}.")
                    st.rerun()

        with c2:
            notes = concall_store.load_all()
            st.subheader(f"Saved Concall Archive ({len(notes)})")
            q = st.text_input("Filter Archive", placeholder="Symbol or keyword...").strip().lower()
            if q:
                notes = [
                    n for n in notes
                    if q in n.get("symbol", "").lower()
                    or q in n.get("guidance", "").lower()
                    or q in n.get("contradictions", "").lower()
                ]
            if not notes:
                st.info("No concall notes saved yet — auto-read a concall above and save its highlights on the left.")
            for item in notes:
                with st.container(border=True):
                    h1, h2 = st.columns([4, 1])
                    h1.markdown(f"**{item['symbol']}** — `{item['period']}` · {item['delivery_status']} · {item['date_logged']}")
                    if h2.button("Delete", key=f"del_{item['id']}"):
                        concall_store.remove(item["id"])
                        st.rerun()
                    st.write(f"**Guidance:** {item.get('guidance') or '—'}")
                    if item.get("contradictions"):
                        st.markdown(f'<div class="flag-red">{item["contradictions"]}</div>', unsafe_allow_html=True)

    # =========================================================================
    # TAB 3: LIVING SME LEDGER (300+ NAMES, FIXED 10-ROW TABLE)
    # =========================================================================
    with tab_ledger:
        if not st.session_state["rs_universe"]:
            with st.spinner("Loading Screener SME universe..."):
                st.session_state["rs_universe"] = client.fetch_universe("Both (NSE Emerge + BSE SME)")

        universe: list[UniverseStock] = st.session_state["rs_universe"]
        deep_map = {sym: val[0] for sym, val in st.session_state["rs_bundles"].items()}
        tracker_df = build_living_tracker_df(universe, deep_map, tracker_store.load_all())
        bse_id_map = client.get_bse_scrip_id_map() if hasattr(client, "get_bse_scrip_id_map") else {}
        if not tracker_df.empty:
            tracker_df["Ticker"] = tracker_df["Symbol"].map(lambda s: resolve_display_symbol(s, bse_id_map=bse_id_map))

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tracked Names", len(tracker_df))
        k2.metric("Pass Quality + Growth", int((tracker_df["Filter Status"] == "Pass Quality + Growth").sum()) if not tracker_df.empty else 0)
        k3.metric("Shortlisted / Under Review / Rated", int(tracker_df["Watch Status"].isin(["Shortlisted", "Under Review", "Rated"]).sum()) if not tracker_df.empty else 0)
        k4.metric("Watch Flags", int((tracker_df["Watch Status"] == "Watch Flag").sum()) if not tracker_df.empty else 0)

        f1, f2, f3 = st.columns([2, 1.2, 1.2])
        q_trk = f1.text_input("Search Ledger", placeholder="Symbol, company, or sector...")
        ws_filt = f2.multiselect("Watch Status", WATCH_STATUSES)
        fs_filt = f3.multiselect("Filter Status", sorted(tracker_df["Filter Status"].unique().tolist()) if not tracker_df.empty else [])

        view_trk = tracker_df.copy()
        if q_trk.strip() and not view_trk.empty:
            ql = q_trk.strip().lower()
            view_trk = view_trk[
                view_trk["Symbol"].str.lower().str.contains(ql, na=False)
                | view_trk["Ticker"].str.lower().str.contains(ql, na=False)
                | view_trk["Company"].str.lower().str.contains(ql, na=False)
                | view_trk["Sector"].str.lower().str.contains(ql, na=False)
            ]
        if ws_filt and not view_trk.empty:
            view_trk = view_trk[view_trk["Watch Status"].isin(ws_filt)]
        if fs_filt and not view_trk.empty:
            view_trk = view_trk[view_trk["Filter Status"].isin(fs_filt)]

        st.caption("Click any company name below to inspect its full Screener dossier.")
        ledger_cols = [
            {"key": "Ticker", "label": "Symbol", "weight": 0.9, "fmt": "str", "align": "left"},
            {"key": "Company", "label": "Company", "weight": 2.0, "fmt": "str", "align": "left"},
            {"key": "Board", "label": "Board", "weight": 0.8, "fmt": "str", "align": "left"},
            {"key": "Watch Status", "label": "Status", "weight": 0.95, "fmt": "str", "align": "left"},
            {"key": "Filter Status", "label": "Filter", "weight": 1.35, "fmt": "str", "align": "left"},
            {"key": "CMP (₹)", "label": "CMP", "weight": 0.75, "fmt": "rs", "align": "right"},
            {"key": "MCap (₹ Cr)", "label": "MCap", "weight": 0.8, "fmt": "cr", "align": "right"},
            {"key": "ROCE %", "label": "ROCE", "weight": 0.65, "fmt": "pct", "align": "right"},
            {"key": "Qtr Sales YoY %", "label": "Sales YoY", "weight": 0.8, "fmt": "signed_pct", "align": "right"},
            {"key": "Qtr PAT YoY %", "label": "PAT YoY", "weight": 0.8, "fmt": "signed_pct", "align": "right"},
        ]
        picked_sym = render_fixed_clickable_table(
            df=view_trk,
            columns=ledger_cols,
            click_col="Company",
            id_col="Symbol",
            table_key="ledger_fixed_tbl",
            page_size=10,
        )

        if not view_trk.empty:
            with st.container(border=True):
                u1, u2, u3, u4 = st.columns([1.2, 1.1, 2.0, 1.0])
                upd_sym = u1.selectbox(
                    "Company",
                    view_trk["Symbol"].tolist(),
                    index=view_trk["Symbol"].tolist().index(picked_sym) if picked_sym in set(view_trk["Symbol"]) else 0,
                    format_func=lambda s: resolve_display_symbol(s, bse_id_map=bse_id_map),
                )
                upd_status = u2.selectbox("Watch Status", WATCH_STATUSES)
                upd_note = u3.text_input("Quick Note", placeholder="e.g. Awaiting H2 margin recovery...")
                with u4:
                    st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
                    if st.button("Save Status", type="primary", width="stretch"):
                        tracker_store.set_status(upd_sym, upd_status, quick_note=upd_note)
                        st.toast(f"Updated {upd_sym} → {upd_status}")
                        st.rerun()

            dl1, dl2 = st.columns(2)
            dl1.download_button("Download Ledger CSV", data=view_trk.to_csv(index=False).encode("utf-8"), file_name=f"sme_ledger_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv", width="stretch")
            dl2.download_button("Download Ledger Excel", data=_to_excel_bytes(view_trk), file_name=f"sme_ledger_{datetime.now().strftime('%Y%m%d')}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")

        if picked_sym:
            match_u = next((x for x in universe if x.symbol == picked_sym), None)
            if match_u:
                if picked_sym not in deep_map:
                    with st.spinner(f"Loading Screener dossier for {match_u.name}..."):
                        b = scan_single_company(client, match_u)
                        st.session_state["rs_bundles"][picked_sym] = (b, None)
                        st.session_state["scanned_bundles"][picked_sym] = b
                render_screener_dossier(
                    client=client,
                    bundle=st.session_state["rs_bundles"][picked_sym][0],
                    watchlist_store=WatchlistStore(),
                    key_prefix="ledger_dos",
                )

        if not tracker_df.empty:
            sec_grp = tracker_df[tracker_df["Sector"] != "Unclassified"].groupby("Sector", as_index=False).agg(Companies=("Symbol", "count"), Avg_ROCE=("ROCE %", "mean")).sort_values("Companies", ascending=False)
            if not sec_grp.empty:
                fig_sec = px.bar(sec_grp.head(15), x="Sector", y="Companies", color="Avg_ROCE", color_continuous_scale="Teal", title="Audited Exposure by Sector", height=320)
                show_clean_chart(fig_sec, key="desk_sector_chart")
