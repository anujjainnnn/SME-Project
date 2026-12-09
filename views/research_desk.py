"""Three-Pillar Research Suite: Ideas, Concall Notes, and Living SME Ledger (white editorial UI)."""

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
from sme_scanner.scorer import build_tradingview_watchlist_text, scan_single_company
from sme_scanner.screener_client import ScreenerClient
from views.company_dossier import show_clean_chart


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
        "rs_bundles": {},
        "rs_concall_feed": pd.DataFrame(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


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
        <h1 class="ed-title">Ideas, Concalls &amp; <em>Living Ledger</em></h1>
        """,
        unsafe_allow_html=True,
    )

    cards = [
        (
            "High-conviction research ideas",
            "QUARTERLY · 5–10 IDEAS",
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
            "The working file behind the research: every tracked company with its financial history, filter status and watch flag, updated as results land.",
            [
                "Revenue, margin, cash-flow and balance-sheet history per name",
                "Which quality and growth filters each name currently passes",
                "Watch status — tracked, shortlisted, under review or rated",
                "Sector grouping, so exposure can be seen at a glance",
            ],
        ),
    ]

    p_cols = st.columns(3)
    for idx, (name, eyebrow, desc, bullets) in enumerate(cards):
        is_act = st.session_state["rs_pillar"] == name
        cls = "suite-card-active" if is_act else "suite-card"
        bullet_html = "".join(f"<li>{b}</li>" for b in bullets)
        with p_cols[idx]:
            st.markdown(
                f"""
                <div class="{cls}">
                    <div class="suite-eyebrow">{eyebrow}</div>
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

    if active_pillar == "High-conviction research ideas":
        ideas = ideas_store.load_all()
        c_left, c_right = st.columns([1.3, 1.7])
        with c_left:
            st.subheader("Draft / Update Initiation Note")
            sym_in = st.text_input("SME Symbol on Screener.in", placeholder="e.g. AIMTRON, MONOLITH, E2ERAIL").strip().upper()
            if st.button("Pull Screener Financials & Stress Metrics", width="stretch") and sym_in:
                hits = client.search_companies(sym_in)
                if hits:
                    best = hits[0]
                    u = UniverseStock(screener_id=str(best["id"]), symbol=sym_in, name=best["name"], url_path=best["url"], exchange_board="SME")
                    with st.spinner(f"Fetching {best['name']}..."):
                        b, stress, _ = inspect_company_with_stress(client, u)
                        st.session_state["rs_bundles"][sym_in] = (b, stress)

            existing = ideas.get(sym_in, {}) if sym_in else {}
            live_tuple = st.session_state["rs_bundles"].get(sym_in)
            default_fin = existing.get("financial_deep_dive", "")
            if live_tuple and not default_fin:
                b, stress = live_tuple
                f = b.fundamental
                t = b.technical
                default_fin = f"MCap: ₹{f.market_cap_cr} Cr | ROCE: {f.roce_pct}% | D/E: {f.debt_to_equity}x | 3Y CFO/PAT: {stress['cfo_3y_ratio']}x | Stress: {stress['verdict']} | vs 20DEMA: {t.pct_above_dema20}%"

            with st.form("idea_form"):
                f_sym = st.text_input("Ticker Symbol", value=sym_in or existing.get("symbol", "")).strip().upper()
                f_name = st.text_input("Company Name", value=(live_tuple[0].name if live_tuple else existing.get("company", "")))
                f_rating = st.selectbox("Status", ["High Conviction", "Under Review", "Watch Flag"], index=["High Conviction", "Under Review", "Watch Flag"].index(existing.get("status", "High Conviction")))
                f_biz = st.text_area("1. Business Model, Moat & Industry Tailwind", value=existing.get("business_moat", ""), height=85)
                f_fin = st.text_area("2. Normalised Financial Deep Dive", value=default_fin, height=80)
                f_mgmt = st.text_area("3. Management Commentary vs Prior Delivery", value=existing.get("mgmt_vs_delivery", ""), height=80)
                v1, v2, v3 = st.columns(3)
                f_val_range = v1.text_input("Valuation Range", value=existing.get("valuation_range", "₹... – ₹..."))
                f_target = v2.number_input("Base Target (₹)", min_value=0.0, value=float(existing.get("base_target", 0.0)), step=10.0)
                f_break = v3.number_input("Thesis Breaks (₹)", min_value=0.0, value=float(existing.get("thesis_break_level", 0.0)), step=10.0)
                f_risks = st.text_area("5. Key Risks (Specific Falsifiable Events)", value=existing.get("falsifiable_risks", ""), height=80)
                if st.form_submit_button("Save Initiation Note", type="primary", width="stretch") and f_sym:
                    ideas_store.upsert(f_sym, {"symbol": f_sym, "company": f_name or f_sym, "status": f_rating, "business_moat": f_biz, "financial_deep_dive": f_fin, "mgmt_vs_delivery": f_mgmt, "valuation_range": f_val_range, "base_target": f_target, "thesis_break_level": f_break, "falsifiable_risks": f_risks})
                    st.success(f"Saved {f_sym}.")
                    st.rerun()

        with c_right:
            st.subheader(f"Side-by-Side Note Comparator ({len(ideas)} Saved)")
            if not ideas:
                st.info("Save at least one initiation note on the left to compare notes side by side.")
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
                        st.caption(f"Status: **{n.get('status', '—')}** · Updated {n.get('updated_at', '')}")
                        st.markdown(f"**1. Business & Moat:** {n.get('business_moat') or '—'}")
                        st.markdown(f"**2. Normalised Financials:** {n.get('financial_deep_dive') or '—'}")
                        st.markdown(f"**3. Mgmt vs Delivery:** {n.get('mgmt_vs_delivery') or '—'}")
                        st.markdown(f"**4. Valuation:** `{n.get('valuation_range', '—')}` | Target `₹{n.get('base_target', 0)}` | Break `₹{n.get('thesis_break_level', 0)}`")
                        st.markdown(f"**5. Falsifiable Risks:** {n.get('falsifiable_risks') or '—'}")

    elif active_pillar == "Concall notes":
        tab_log, tab_feed = st.tabs(["Guidance & Contradiction Log", "Screener Concall Feed"])
        with tab_log:
            c1, c2 = st.columns([1.2, 1.8])
            with c1:
                with st.form("concall_form"):
                    cc_sym = st.text_input("Symbol", placeholder="e.g. E2ERAIL").strip().upper()
                    cc_period = st.text_input("Quarter / Call Date", value="H1 FY27")
                    cc_guidance = st.text_area("Guidance Extracted (Dated & Testable)", height=80)
                    cc_delivery = st.selectbox("Delivery vs Prior Promises", ["On-Track", "Beat Promises", "Missed / Delayed", "First Call / Baseline"])
                    cc_tone = st.text_area("Tone Shift, Capacity Plans & Concentration", height=75)
                    cc_contra = st.text_area("Flagged Contradictions (Call vs Filings)", height=75)
                    if st.form_submit_button("Save Concall Note", type="primary", width="stretch") and cc_sym:
                        concall_store.add_or_update({"id": f"{cc_sym}_{cc_period}_{datetime.now().strftime('%H%M%S')}", "symbol": cc_sym, "period": cc_period, "date_logged": datetime.now().strftime("%Y-%m-%d"), "guidance": cc_guidance, "delivery_status": cc_delivery, "tone_capacity": cc_tone, "contradictions": cc_contra})
                        st.rerun()
            with c2:
                notes = concall_store.load_all()
                q = st.text_input("Filter Concall Archive", placeholder="Symbol or keyword...").strip().lower()
                if q:
                    notes = [n for n in notes if q in n.get("symbol", "").lower() or q in n.get("guidance", "").lower() or q in n.get("contradictions", "").lower()]
                for item in notes:
                    with st.container(border=True):
                        h1, h2 = st.columns([4, 1])
                        h1.markdown(f"**{item['symbol']}** — `{item['period']}` · {item['delivery_status']} · {item['date_logged']}")
                        if h2.button("Delete", key=f"del_{item['id']}"):
                            concall_store.remove(item["id"])
                            st.rerun()
                        st.write(f"**Guidance:** {item.get('guidance') or '—'}")
                        if item.get("contradictions"):
                            st.warning(f"Contradiction: {item['contradictions']}")

        with tab_feed:
            f1, f2 = st.columns([2, 1])
            feed_board = f1.selectbox("Board", ["NSE SME Emerge", "BSE SME"])
            feed_n = f2.slider("Top N by ROCE", 5, 30, 10, 5)
            if st.button("Fetch Concall Links Across Universe", type="primary"):
                uni = sorted(client.fetch_universe(feed_board), key=lambda x: x.roce_pct or -999, reverse=True)[:feed_n]
                pbar = st.progress(0.0, text="Scanning concalls...")
                st.session_state["rs_concall_feed"] = fetch_concall_feed_for_symbols(client, uni, progress_cb=lambda f, m: pbar.progress(min(1.0, f), text=m))
                pbar.empty()
            if not st.session_state["rs_concall_feed"].empty:
                st.dataframe(st.session_state["rs_concall_feed"], width="stretch", hide_index=True, column_config={"Link": st.column_config.LinkColumn("Open Doc", display_text="Open ↗")})

    else:
        t1, t2, t3 = st.columns([1.8, 1.2, 1.2])
        board_choice = t1.selectbox("SME Universe", ["Both (NSE Emerge + BSE SME)", "NSE SME Emerge", "BSE SME"])
        if t2.button("Reload Universe", type="primary", width="stretch"):
            st.session_state["rs_universe"] = client.fetch_universe(board_choice)
        enrich_n = t3.number_input("Deep-Enrich Top N", 5, 100, 15, 5)

        if not st.session_state["rs_universe"]:
            with st.spinner("Loading Screener SME universe..."):
                st.session_state["rs_universe"] = client.fetch_universe("Both (NSE Emerge + BSE SME)")

        universe: list[UniverseStock] = st.session_state["rs_universe"]
        if st.button(f"Update Financial History for Top {int(enrich_n)}"):
            candidates = sorted(universe, key=lambda x: x.roce_pct or -999, reverse=True)[: int(enrich_n)]
            pbar = st.progress(0.0, text="Updating tracker...")
            for idx, item in enumerate(candidates, start=1):
                pbar.progress(idx / len(candidates), text=f"Updating {idx}/{len(candidates)}: {item.symbol}")
                try:
                    b = scan_single_company(client, item)
                    st.session_state["rs_bundles"][b.symbol] = (b, None)
                except Exception:
                    pass
            pbar.empty()

        deep_map = {sym: val[0] for sym, val in st.session_state["rs_bundles"].items()}
        tracker_df = build_living_tracker_df(universe, deep_map, tracker_store.load_all())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tracked Names", len(tracker_df))
        k2.metric("Pass Quality + Growth", int((tracker_df["Filter Status"] == "Pass Quality + Growth").sum()) if not tracker_df.empty else 0)
        k3.metric("Shortlisted / Under Review / Rated", int(tracker_df["Watch Status"].isin(["Shortlisted", "Under Review", "Rated"]).sum()) if not tracker_df.empty else 0)
        k4.metric("Watch Flags", int((tracker_df["Watch Status"] == "Watch Flag").sum()) if not tracker_df.empty else 0)

        st.dataframe(
            tracker_df,
            width="stretch",
            height=min(460, 42 + max(len(tracker_df), 1) * 35),
            hide_index=True,
            column_config={
                "Symbol": st.column_config.TextColumn("Symbol", pinned=True, width="small"),
                "Company": st.column_config.TextColumn("Company", pinned=True, width="medium"),
                "Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗"),
            },
        )

        if not tracker_df.empty:
            u1, u2, u3, u4 = st.columns([1.4, 1.2, 2, 1])
            upd_sym = u1.selectbox("Company", tracker_df["Symbol"].tolist())
            upd_status = u2.selectbox("Watch Status", WATCH_STATUSES)
            upd_note = u3.text_input("Quick Note", placeholder="Awaiting H2 margin recovery...")
            if u4.button("Save Status", type="primary", width="stretch"):
                tracker_store.set_status(upd_sym, upd_status, quick_note=upd_note)
                st.rerun()

            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button("Download Tracker CSV", data=tracker_df.to_csv(index=False).encode("utf-8"), file_name=f"sme_ledger_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv", width="stretch")
            dl2.download_button("Download Tracker Excel", data=_to_excel_bytes(tracker_df), file_name=f"sme_ledger_{datetime.now().strftime('%Y%m%d')}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
            tv_tracker_txt = build_tradingview_watchlist_text(tracker_df, bundles=deep_map)
            dl3.download_button(
                "Download TradingView (.txt)",
                data=tv_tracker_txt.encode("utf-8"),
                file_name=f"sme_ledger_tradingview_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
                disabled=not tv_tracker_txt,
                key="dl_tv_tracker",
                width="stretch",
            )

            sec_grp = tracker_df.groupby("Sector", as_index=False).agg(Companies=("Symbol", "count"), Avg_ROCE=("ROCE %", "mean")).sort_values("Companies", ascending=False)
            fig_sec = px.bar(sec_grp.head(15), x="Sector", y="Companies", color="Avg_ROCE", color_continuous_scale="Teal", title="Tracked Exposure by Sector", height=320, template="plotly_white")
            show_clean_chart(fig_sec, key="desk_sector_chart")
