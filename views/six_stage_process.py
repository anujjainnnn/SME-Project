"""Six-Stage Institutional SME Research Process (clean white editorial UI)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sme_scanner.models import UniverseStock
from sme_scanner.research_pipeline import (
    ResearchMemoStore,
    compute_stress_test,
    fetch_research_context,
)
from sme_scanner.scorer import (
    build_scan_dataframe,
    ensure_full_bundle,
    resolve_display_symbol,
    scan_single_company,
)
from sme_scanner.screener_client import BASE_URL, ScreenerClient
from sme_scanner.storyline import (
    build_financial_storyline,
    build_peer_storyline,
    build_stage6_memo_story,
)
from views.company_dossier import show_clean_chart
from views.doc_reader_ui import render_autonomous_doc_reader
from views.fixed_table import render_fixed_clickable_table

STAGES = [
    (1, "1. Growth Scanner", "Filter out erratic revenue, unexplained losses, and weak execution."),
    (2, "2. Stress-Testing", "Pressure-test cash conversion, working capital cycles, debt maturity, and normalised earnings."),
    (3, "3. Concalls & Reports", "Auto-read transcripts, PPTs, and annual reports; turn promises into testable checkpoints."),
    (4, "4. Industry Mapping", "Size the opportunity, identify the demand driver, and verify core vs adjacent exposure."),
    (5, "5. Competitor Study", "Benchmark moat, scale, margins, and returns like-for-like against listed peers."),
    (6, "6. Valuation (Last)", "Price enters LAST: triangulate fair value, build a downside case, and flag margin of safety."),
]


@st.cache_resource
def _client(_ver: int = 4) -> ScreenerClient:
    return ScreenerClient(cache_path="data/sme_cache.db", min_request_interval_sec=0.35)


def _memo_store() -> ResearchMemoStore:
    return ResearchMemoStore(path="data/research_memos.json")


def _resolve_cash_eq_cr(client: ScreenerClient, bundle: Any) -> float | None:
    """Resolve Cash Equivalents (₹ Cr) from Screener's Other Assets schedule."""
    if not getattr(bundle, "screener_id", ""):
        return None
    try:
        oa_sched = client.fetch_schedule_breakdown(bundle.screener_id, "balance-sheet", "Other Assets")
        for sub_name, sub_map in oa_sched.items():
            if "cash" in sub_name.lower():
                vals = [v for v in sub_map.values() if v is not None]
                if vals:
                    return float(vals[-1])
                break
    except Exception:
        return None
    return None


def _sync_audited_to_discovery(client: ScreenerClient, bundles_list: list[Any]) -> None:
    """Share Research Process audited SMEs with Discovery's session & persistent SQLite cache."""
    if not bundles_list:
        return
    if "scanned_bundles" not in st.session_state:
        st.session_state["scanned_bundles"] = {}
    new_syms: list[str] = []
    for b in bundles_list:
        st.session_state["scanned_bundles"][b.symbol] = b
        new_syms.append(b.symbol)
    saved = client.cache.get("audited_symbols_set", max_age_hours=None)
    cur = {str(s) for s in saved} if isinstance(saved, list) else set()
    cur.update(s for s in new_syms if s)
    client.cache.set("audited_symbols_set", "state", sorted(cur))


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "rp_universe": [],
        "rp_shortlist_df": pd.DataFrame(),
        "rp_bundles": {},
        "rp_active_symbol": None,
        "rp_stage": 1,
        "rp_search_hits": [],
        "rp_ctx_cache": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Sync any already-audited stocks from SME Discovery so you don't have to re-fetch
    if st.session_state.get("scanned_bundles"):
        st.session_state["rp_bundles"].update(st.session_state["scanned_bundles"])
        if not st.session_state["rp_active_symbol"] and st.session_state["rp_bundles"]:
            st.session_state["rp_active_symbol"] = sorted(st.session_state["rp_bundles"].keys())[0]


def render() -> None:
    _init_state()
    client = _client()
    memo_store = _memo_store()

    st.markdown(
        """
        <div class="ed-eyebrow">03 &nbsp; OUR PROCESS &nbsp; ————————</div>
        <h1 class="ed-title">How research is <em>conducted</em></h1>
        <p class="ed-subtitle">
            A repeatable six-stage pipeline from raw screen to conviction — <strong>valuation comes last</strong>,
            so a cheap price never hides a weak business.
        </p>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Find Any SME")
        q_sym = st.text_input("Search Screener.in", placeholder="e.g. AIMTRON, E2ERAIL, OPTIVALUE")
        if st.button("Search", width="stretch") and q_sym.strip():
            st.session_state["rp_search_hits"] = client.search_companies(q_sym)

        if st.session_state["rp_search_hits"]:
            hit = st.selectbox(
                "Select Match",
                st.session_state["rp_search_hits"],
                format_func=lambda x: f"{x['name']} ({x['url']})",
            )
            if st.button("Load into Process", type="primary", width="stretch"):
                sym = hit["url"].strip("/").split("/")[1]
                u = UniverseStock(
                    screener_id=str(hit["id"]),
                    symbol=sym,
                    name=hit["name"],
                    url_path=hit["url"],
                    exchange_board="SME",
                )
                with st.spinner(f"Loading {hit['name']}..."):
                    b = scan_single_company(client, u)
                    st.session_state["rp_bundles"][b.symbol] = b
                    st.session_state["rp_active_symbol"] = b.symbol
                    st.session_state["rp_ctx_cache"][b.symbol] = fetch_research_context(
                        client, b.url_path
                    )

        if st.session_state["rp_bundles"]:
            st.markdown("---")
            loaded_syms = sorted(st.session_state["rp_bundles"].keys())
            cur_idx = (
                loaded_syms.index(st.session_state["rp_active_symbol"])
                if st.session_state["rp_active_symbol"] in loaded_syms
                else 0
            )
            st.session_state["rp_active_symbol"] = st.selectbox(
                "Active Company (Stages 2–6)",
                loaded_syms,
                index=cur_idx,
                format_func=lambda s: f"{st.session_state['rp_bundles'][s].name} ({resolve_display_symbol(s, bse_id_map=client.get_bse_scrip_id_map())})",
            )

    # Clean Horizontal Stage Selector (replaces cluttered 6-box card wall)
    stage_labels = {s[0]: s[1] for s in STAGES}
    cur_stage = st.segmented_control(
        "Pipeline Stage",
        options=[s[0] for s in STAGES],
        format_func=lambda num: stage_labels[num],
        default=st.session_state["rp_stage"],
        key="rp_stage_seg",
    )
    if cur_stage is not None:
        st.session_state["rp_stage"] = cur_stage
    active_stage = st.session_state["rp_stage"]

    _, s_title, s_desc = STAGES[active_stage - 1]
    st.markdown(
        f"""
        <div class="stage-card">
            <div class="stage-name" style="font-size:1.3rem;">{s_title}</div>
            <div style="color:#475569; font-size:0.9rem; margin-top:2px;">{s_desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_sym = st.session_state.get("rp_active_symbol")
    bundle = st.session_state["rp_bundles"].get(active_sym) if active_sym else None

    if active_stage >= 2 and bundle is None:
        st.info(
            "Select or search an SME in **1. Growth Scanner** (or use **Search Screener.in** in the sidebar) to begin Stages 2–6."
        )
        return

    if bundle is not None and active_stage >= 2:
        if not bundle.raw_tables or not bundle.chart_df_records:
            with st.spinner(f"Hydrating Screener tables for {bundle.symbol}..."):
                try:
                    bundle = ensure_full_bundle(client, bundle)
                    st.session_state["rp_bundles"][bundle.symbol] = bundle
                    if "scanned_bundles" in st.session_state:
                        st.session_state["scanned_bundles"][bundle.symbol] = bundle
                except Exception:
                    pass
        f = bundle.fundamental
        t = bundle.technical
        with st.container(border=True):
            c_info = st.columns([2.4, 1, 1, 1, 1, 1])
            c_info[0].markdown(f"**{bundle.name}** (`{resolve_display_symbol(bundle.symbol, bse_id_map=client.get_bse_scrip_id_map())}`) · {f.sector or '—'} / {f.industry or '—'}")
            c_info[1].metric("CMP", f"₹{t.cmp or f.cmp or '—'}")
            c_info[2].metric("MCap", f"₹{f.market_cap_cr or '—'} Cr")
            c_info[3].metric("ROCE", f"{f.roce_pct or '—'}%")
            c_info[4].metric("20 DEMA", f"{t.pct_above_dema20 or '—'}%")
            c_info[5].metric("RSI (14)", f"{t.rsi_14 or '—'}")

        if bundle.symbol not in st.session_state["rp_ctx_cache"]:
            with st.spinner(f"Loading concalls, filings & industry peers for {bundle.symbol}..."):
                st.session_state["rp_ctx_cache"][bundle.symbol] = fetch_research_context(
                    client, bundle.url_path
                )

    ctx = st.session_state["rp_ctx_cache"].get(bundle.symbol, {}) if bundle else {}
    memo = memo_store.get(bundle.symbol) if bundle else {}

    # ---------------- STAGE 1 ----------------
    if active_stage == 1:
        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns([1.3, 0.9, 1.15, 1.15, 0.95])
            board = c1.selectbox("SME Board", ["NSE SME Emerge", "BSE SME", "Both (NSE Emerge + BSE SME)"])
            min_roce = c2.number_input("Min ROCE %", -50.0, 60.0, 14.0, 2.0, help="Latest Screener ROCE %.")
            min_sales_gr = c3.number_input(
                "Min Sales Gr % (1Y / 3Y)",
                -50.0,
                100.0,
                12.0,
                2.0,
                help="1-Year TTM Sales Growth % (falls back to 3-Year Sales CAGR % when TTM is blank).",
            )
            min_pat_gr = c4.number_input(
                "Min PAT Gr % (1Y / 3Y)",
                -50.0,
                100.0,
                15.0,
                2.0,
                help="1-Year TTM Profit Growth % (falls back to 3-Year Profit CAGR % when TTM is blank).",
            )
            max_scan = c5.number_input("Audit Top N", 5, 60, 20, 5, help="Number of top pre-filtered SMEs (ranked by Qtr Profit Growth + ROCE) to fetch in this batch.")
            st.caption("Growth thresholds above check **1-Year TTM growth %** (and fall back to **3-Year CAGR %** for newer/half-yearly SMEs).")

            t1, t2, t3, t4 = st.columns([1, 1.2, 1.2, 1.2])
            req_20dema = t1.checkbox("Above 20 DEMA", value=True)
            req_200dema = t2.checkbox("Above 200 DEMA (if data)", value=True)
            req_rsi_high = t3.checkbox("RSI > 40 & <=25% off High", value=True)
            run_s1 = t4.button("Run Stage 1 Funnel", type="primary", width="stretch")

        if run_s1:
            prog = st.progress(0.0, text="Filtering SME universe...")
            uni = client.fetch_universe(
                board, progress_cb=lambda f, m: prog.progress(min(0.4, f * 0.4), text=m)
            )
            st.session_state["rp_universe"] = uni
            survivors = [
                u for u in uni
                if (u.roce_pct is not None and u.roce_pct >= min_roce)
                and (u.qtr_sales_var_pct is None or u.qtr_sales_var_pct >= min_sales_gr - 10)
                and (u.np_qtr_cr is None or u.np_qtr_cr > 0)
            ]
            survivors.sort(
                key=lambda x: ((x.qtr_profit_var_pct or 0.0) + (x.roce_pct or 0.0)),
                reverse=True,
            )
            batch = survivors[: int(max_scan)]
            newly_audited: list[Any] = []
            for idx, item in enumerate(batch, start=1):
                prog.progress(0.4 + 0.6 * (idx / max(len(batch), 1)), text=f"Auditing {idx}/{len(batch)}: {item.symbol}")
                try:
                    b = scan_single_company(client, item)
                    st.session_state["rp_bundles"][b.symbol] = b
                    newly_audited.append(b)
                except Exception:
                    pass
            _sync_audited_to_discovery(client, newly_audited)
            prog.empty()

            active_fw = float(st.session_state.get("strat_funda_weight", 0.55))
            df_all = build_scan_dataframe(
                [st.session_state["rp_bundles"][u.symbol] for u in batch if u.symbol in st.session_state["rp_bundles"]],
                funda_weight=active_fw,
            )
            if not df_all.empty:
                m = (
                    (df_all["ROCE %"].fillna(-999) >= min_roce)
                    & (df_all["Sales Gr %"].fillna(-999) >= min_sales_gr)
                    & (df_all["PAT Gr %"].fillna(-999) >= min_pat_gr)
                )
                if req_20dema:
                    m &= df_all["vs 20DEMA %"].notna() & (df_all["vs 20DEMA %"] > 0)
                if req_200dema:
                    m &= df_all["vs 200DEMA %"].isna() | (df_all["vs 200DEMA %"] > 0)
                if req_rsi_high:
                    m &= df_all["RSI (14)"].notna() & (df_all["RSI (14)"] >= 40.0)
                    m &= (df_all["From 52W High %"].fillna(-999) >= -25.0) | (
                        df_all["From ATH %"].fillna(-999) >= -25.0
                    )
                st.session_state["rp_shortlist_df"] = df_all[m].reset_index(drop=True)

        # Show either Stage 1 shortlist or any audited companies already in session
        short_df = st.session_state["rp_shortlist_df"]
        if short_df.empty and st.session_state["rp_bundles"]:
            active_fw = float(st.session_state.get("strat_funda_weight", 0.55))
            short_df = build_scan_dataframe(list(st.session_state["rp_bundles"].values()), funda_weight=active_fw)

        if not short_df.empty:
            med_roce = short_df["ROCE %"].dropna().median() if short_df["ROCE %"].notna().any() else None
            med_pat = short_df["PAT Gr %"].dropna().median() if short_df["PAT Gr %"].notna().any() else None
            st.info(
                f"**Stage 1 Shortlist Storyline:** **{len(short_df)} SMEs** cleared your growth & trend screen"
                + (f" with **{med_roce:.1f}% median ROCE**" if med_roce is not None else "")
                + (f" and **{med_pat:+.1f}% median PAT growth**." if med_pat is not None else ".")
                + " Click any company name below to promote it into Stage 2 Stress-Testing."
            )
            st.caption("Click any company name to promote it into **Stage 2 (Stress-Testing)**.")
            s1_cols = [
                {"key": "Ticker", "label": "Symbol", "weight": 0.9, "fmt": "str", "align": "left"},
                {"key": "Company", "label": "Company", "weight": 2.1, "fmt": "str", "align": "left"},
                {"key": "ROCE %", "label": "ROCE", "weight": 0.65, "fmt": "pct", "align": "right"},
                {"key": "Sales Gr %", "label": "Sales (1Y/3Y)", "weight": 0.85, "fmt": "signed_pct", "align": "right"},
                {"key": "PAT Gr %", "label": "PAT (1Y/3Y)", "weight": 0.85, "fmt": "signed_pct", "align": "right"},
                {"key": "vs 20DEMA %", "label": "20 DEMA", "weight": 0.75, "fmt": "signed_pct", "align": "right"},
                {"key": "RSI (14)", "label": "RSI", "weight": 0.55, "fmt": "1f", "align": "right"},
                {"key": "From 52W High %", "label": "52W High", "weight": 0.75, "fmt": "signed_pct", "align": "right"},
                {"key": "Red Flags", "label": "Flags", "weight": 0.5, "fmt": "int", "align": "right"},
            ]
            picked = render_fixed_clickable_table(
                df=short_df,
                columns=s1_cols,
                click_col="Company",
                id_col="Symbol",
                table_key="rp_s1_tbl",
                page_size=10,
                selected_id=st.session_state.get("rp_active_symbol"),
            )
            if picked and picked in st.session_state["rp_bundles"]:
                st.session_state["rp_active_symbol"] = picked
                if st.button(f"Proceed to Stage 2 with {resolve_display_symbol(picked)} →", type="primary"):
                    st.session_state["rp_stage"] = 2
                    st.rerun()

    # ---------------- STAGE 2 ----------------
    elif active_stage == 2:
        f = bundle.fundamental
        t = bundle.technical
        stress = compute_stress_test(bundle.raw_tables)
        st.markdown(f"**Stress-Test Verdict:** `{stress['verdict']}`")

        # Resolve cash for EV = MCap + Borrowings - Cash Equivalents
        cash_eq_cr = _resolve_cash_eq_cr(client, bundle)

        cmp_val = t.cmp if t.cmp is not None else f.cmp
        mcap_val = f.market_cap_cr
        ebitda_val = stress.get("latest_ebitda_cr")
        debt_val = stress.get("latest_borrowings_cr")
        ev_val = (mcap_val + (debt_val or 0.0) - (cash_eq_cr or 0.0)) if mcap_val is not None else None
        ev_ebitda = round(ev_val / ebitda_val, 1) if (ev_val is not None and ebitda_val and ebitda_val > 0) else None

        rev_val = stress.get("latest_sales_cr")
        rev_3y = f.sales_cagr_3y_pct if f.sales_cagr_3y_pct is not None else stress.get("sales_cagr_calc")
        rev_3y_lbl = "3Y Gr" if f.sales_cagr_3y_pct is not None else stress.get("sales_cagr_lbl", "3Y Gr")

        ebitda_pct = stress.get("ebitda_margin_pct") if stress.get("ebitda_margin_pct") is not None else f.opm_latest_pct
        ebitda_3y = stress.get("ebitda_cagr_calc")
        ebitda_3y_lbl = stress.get("ebitda_cagr_lbl", "3Y Gr")

        pat_pct = stress.get("pat_margin_pct")
        pat_3y = f.profit_cagr_3y_pct if f.profit_cagr_3y_pct is not None else stress.get("pat_cagr_calc")
        pat_3y_lbl = "3Y Gr" if f.profit_cagr_3y_pct is not None else stress.get("pat_cagr_lbl", "3Y Gr")

        h52 = t.high_52w if t.high_52w is not None else f.high_52w
        ath = t.ath_high

        # Row 1: Price & Valuation
        r1 = st.columns(5)
        r1[0].metric("CMP", f"₹{cmp_val:,.1f}" if cmp_val is not None else "—")
        r1[1].metric("MCap", f"₹{mcap_val:,.0f} Cr" if mcap_val is not None else "—")
        r1[2].metric("P/E", f"{f.pe:.1f}x" if f.pe is not None else "—")
        r1[3].metric("EV / EBITDA", f"{ev_ebitda:.1f}x" if ev_ebitda is not None else "—", help="EV = MCap + Borrowings - Cash Equivalents; EBITDA = TTM Operating Profit.")
        r1[4].metric("P/B", f"{f.pb:.2f}x" if f.pb is not None else "—")

        # Row 2: Scale, Margins, 3Y Growth & Returns
        r2 = st.columns(5)
        r2[0].metric(
            "Revenue (TTM)",
            f"₹{rev_val:,.1f} Cr" if rev_val is not None else "—",
            f"{rev_3y_lbl}: {rev_3y:+.1f}%" if rev_3y is not None else None,
        )
        r2[1].metric(
            "EBITDA % (OPM)",
            f"{ebitda_pct:.1f}%" if ebitda_pct is not None else "—",
            f"{ebitda_3y_lbl}: {ebitda_3y:+.1f}%" if ebitda_3y is not None else None,
        )
        r2[2].metric(
            "PAT % (Net Margin)",
            f"{pat_pct:.1f}%" if pat_pct is not None else "—",
            f"{pat_3y_lbl}: {pat_3y:+.1f}%" if pat_3y is not None else None,
        )
        r2[3].metric("ROCE", f"{f.roce_pct:.1f}%" if f.roce_pct is not None else "—")
        r2[4].metric("ROE", f"{f.roe_pct:.1f}%" if f.roe_pct is not None else "—")

        # Row 3: Price Highs & Cash/Debt Stress Metrics
        r3 = st.columns(5)
        r3[0].metric(
            "52W High",
            f"₹{h52:,.1f}" if h52 is not None else "—",
            f"{t.pct_from_52w_high:+.1f}% from high" if t.pct_from_52w_high is not None else None,
        )
        r3[1].metric(
            "ATH High",
            f"₹{ath:,.1f}" if ath is not None else "—",
            f"{t.pct_from_ath:+.1f}% from ATH" if t.pct_from_ath is not None else None,
        )
        r3[2].metric("3Y CFO / PAT", f"{stress['cfo_3y_ratio']}x" if stress["cfo_3y_ratio"] is not None else "—")
        r3[3].metric(
            "D/E · Debt/CFO",
            f"{f.debt_to_equity if f.debt_to_equity is not None else '—'}x · {stress['latest_debt_payback'] if stress['latest_debt_payback'] is not None else '—'}y",
        )
        r3[4].metric(
            "Other Inc % · WC",
            f"{stress['latest_oi_share'] if stress['latest_oi_share'] is not None else '—'}% · {f.working_capital_days or '-'}d",
        )

        if stress["stress_notes"]:
            for note in stress["stress_notes"]:
                st.markdown(f'<div class="flag-red">{note}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="flag-green">Balance sheet, working capital, and cash conversion passed stress testing.</div>', unsafe_allow_html=True)

        fin_story = build_financial_storyline(bundle, stress=stress)
        with st.container(border=True):
            st.markdown('<div class="suite-eyebrow" style="margin-bottom:0.2rem;">STRESS-TEST &amp; FINANCIAL STORYLINE</div>', unsafe_allow_html=True)
            s_c1, s_c2, s_c3 = st.columns(3)
            with s_c1:
                st.markdown(f"**Growth Arc**\n\n{fin_story['growth_story']}")
            with s_c2:
                st.markdown(f"**Margin & Leverage**\n\n{fin_story['margin_story']}")
            with s_c3:
                st.markdown(f"**Cash & Working Capital**\n\n{fin_story['cash_story']}")

        cyc_df: pd.DataFrame = stress["cycle_df"]
        if not cyc_df.empty:
            ch1, ch2 = st.columns(2)
            with ch1:
                fig_norm = go.Figure()
                fig_norm.add_trace(go.Bar(x=cyc_df["Year"], y=cyc_df["Reported PBT"], name="Reported PBT", marker_color="#14213D"))
                fig_norm.add_trace(go.Bar(x=cyc_df["Year"], y=cyc_df["Normalised PBT (ex-OI)"], name="Normalised PBT", marker_color="#B89348"))
                fig_norm.add_trace(go.Scatter(x=cyc_df["Year"], y=cyc_df["CFO"], name="CFO", mode="lines+markers", line=dict(color="#0F766E", width=2.3)))
                fig_norm.update_layout(title="Normalised Core PBT vs CFO", barmode="group", height=320, margin=dict(l=16, r=16, t=44, b=20))
                show_clean_chart(fig_norm, key=f"rp_norm_{bundle.symbol}")
            with ch2:
                fig_wc = go.Figure()
                for col, clr in [("Debtor Days", "#14213D"), ("Inventory Days", "#B89348"), ("WC Days", "#0F766E")]:
                    if cyc_df[col].notna().any():
                        fig_wc.add_trace(go.Scatter(x=cyc_df["Year"], y=cyc_df[col], mode="lines+markers", name=col, line=dict(color=clr)))
                fig_wc.update_layout(title="Working Capital Cycle (Days)", height=320, margin=dict(l=16, r=16, t=44, b=20))
                show_clean_chart(fig_wc, key=f"rp_wc_{bundle.symbol}")

            with st.expander("Full Multi-Year Stress Cycle Table"):
                st.dataframe(cyc_df, width="stretch", hide_index=True, key=f"rp_cyc_tbl_{bundle.symbol}")

        if st.button("Proceed to Stage 3 (Concalls & Reports) →", type="primary"):
            st.session_state["rp_stage"] = 3
            st.rerun()

    # ---------------- STAGE 3 ----------------
    elif active_stage == 3:
        docs = ctx.get("docs", {})
        res = render_autonomous_doc_reader(client, docs=docs, symbol=bundle.symbol, key_prefix="rp_s3")

        with st.expander("All Raw Document Links (Concalls, Annual Reports & Announcements)"):
            d1, d2, d3 = st.columns(3)
            with d1:
                st.markdown("**Concalls & PPTs**")
                for item in docs.get("concalls", [])[:10]:
                    st.markdown(f"- [{item['label']}]({item['url']}) — *{item['context'][:60]}*")
            with d2:
                st.markdown("**Annual Reports & DRHP**")
                for item in docs.get("annual_reports", [])[:6]:
                    st.markdown(f"- [{item['label']}]({item['url']})")
            with d3:
                st.markdown("**Announcements**")
                for item in docs.get("announcements", [])[:8]:
                    st.markdown(f"- [{item['label'][:80]}]({item['url']})")

        st.markdown("---")
        g1, g2 = st.columns(2)
        default_chk = memo.get("next_2q_checkpoints", "")
        if res and not res.get("error") and not default_chk and res.get("guidance"):
            default_chk = "\n".join(f"- {g}" for g in res["guidance"][:3])
        prior_guidance = g1.text_area("Guided Last Year vs Delivered", value=memo.get("prior_guidance_vs_delivery", ""), height=110)
        next_checkpoints = g2.text_area("Testable Checkpoints (Next 2 Quarters)", value=default_chk, height=110)
        if st.button("Save Stage 3 Notes"):
            memo["prior_guidance_vs_delivery"] = prior_guidance
            memo["next_2q_checkpoints"] = next_checkpoints
            memo_store.save(bundle.symbol, memo)
            st.success("Saved Stage 3 notes.")
        if st.button("Proceed to Stage 4 →", type="primary"):
            st.session_state["rp_stage"] = 4
            st.rerun()

    # ---------------- STAGE 4 ----------------
    elif active_stage == 4:
        peers_df = pd.DataFrame(ctx.get("peers", []))
        if not peers_df.empty:
            i1, i2, i3, i4 = st.columns(4)
            i1.metric("Listed Peers", len(peers_df))
            i2.metric("Industry MCap", f"₹{peers_df['MCap (₹ Cr)'].dropna().sum():,.0f} Cr")
            i3.metric("Median ROCE", f"{peers_df['ROCE %'].dropna().median():.1f}%" if peers_df["ROCE %"].notna().any() else "—")
            i4.metric("Median Qtr Sales Gr", f"{peers_df['Qtr Sales YoY %'].dropna().median():.1f}%" if peers_df["Qtr Sales YoY %"].notna().any() else "—")
            st.info(build_peer_storyline(bundle, peers_df))

        drivers = ["Capex / Infrastructure Cycle", "Policy / PLI / Defence / Railway", "Import Substitution", "Export / China+1", "Domestic Consumption", "Tech / Niche B2B"]
        exposures = ["Core Revenue Exposed (>60%)", "Partial Exposure (25-60%)", "Thematic / Adjacent Only (<25%)"]
        m1, m2, m3 = st.columns(3)
        driver = m1.selectbox("Demand Driver", drivers, index=drivers.index(memo["demand_driver"]) if memo.get("demand_driver") in drivers else 0)
        exposure = m2.selectbox("Thematic Exposure", exposures, index=exposures.index(memo["exposure_test"]) if memo.get("exposure_test") in exposures else 0)
        tailwind = m3.slider("Tailwind Strength (1–5)", 1, 5, int(memo.get("tailwind_rating", 4)))
        ind_notes = st.text_area("Industry Sizing & Demand Notes", value=memo.get("industry_notes", ""), height=110)
        if st.button("Save Stage 4 Notes"):
            memo.update({"demand_driver": driver, "exposure_test": exposure, "tailwind_rating": tailwind, "industry_notes": ind_notes})
            memo_store.save(bundle.symbol, memo)
            st.success("Saved.")
        if st.button("Proceed to Stage 5 →", type="primary"):
            st.session_state["rp_stage"] = 5
            st.rerun()

    # ---------------- STAGE 5 ----------------
    elif active_stage == 5:
        peers_df = pd.DataFrame(ctx.get("peers", []))
        if not peers_df.empty:
            st.info(build_peer_storyline(bundle, peers_df))
            peers_df["Is Target"] = peers_df["Symbol"].eq(bundle.symbol)
            peers_df["Ticker"] = peers_df["Symbol"].map(lambda s: resolve_display_symbol(s, bse_id_map=client.get_bse_scrip_id_map()))
            peer_cols = [
                {"key": "Ticker", "label": "Symbol", "weight": 0.9, "fmt": "str", "align": "left"},
                {"key": "Company", "label": "Peer Company", "weight": 2.2, "fmt": "str", "align": "left"},
                {"key": "MCap (₹ Cr)", "label": "MCap Cr", "weight": 0.9, "fmt": "cr", "align": "right"},
                {"key": "ROCE %", "label": "ROCE", "weight": 0.7, "fmt": "pct", "align": "right"},
                {"key": "Qtr Sales YoY %", "label": "Sales YoY", "weight": 0.85, "fmt": "signed_pct", "align": "right"},
                {"key": "Qtr PAT YoY %", "label": "PAT YoY", "weight": 0.85, "fmt": "signed_pct", "align": "right"},
                {"key": "Qtr NPM %", "label": "NPM", "weight": 0.65, "fmt": "pct", "align": "right"},
                {"key": "P/E", "label": "P/E", "weight": 0.6, "fmt": "1f", "align": "right"},
            ]
            render_fixed_clickable_table(
                df=peers_df,
                columns=peer_cols,
                click_col="Company",
                id_col="Symbol",
                table_key=f"rp_peers_tbl_{bundle.symbol}",
                page_size=10,
                selected_id=bundle.symbol,
            )
            plot_p = peers_df.dropna(subset=["ROCE %", "Qtr Sales YoY %"]).copy()
            if not plot_p.empty:
                fig_p = px.scatter(
                    plot_p,
                    x="Qtr Sales YoY %",
                    y="ROCE %",
                    color="Is Target",
                    color_discrete_map={True: "#B89348", False: "#14213D"},
                    hover_name="Company",
                    text="Ticker",
                    title="Peer Positioning (Gold = Target SME)",
                    height=370,
                )
                fig_p.update_traces(textposition="top center", textfont_size=10)
                show_clean_chart(fig_p, key=f"rp_peers_{bundle.symbol}")

        moat_ans = st.text_area("What stops a well-funded competitor from doing this next year?", value=memo.get("moat_answer", ""), height=100)
        if st.button("Save Stage 5 Notes"):
            memo["moat_answer"] = moat_ans
            memo_store.save(bundle.symbol, memo)
            st.success("Saved.")
        if st.button("Proceed to Stage 6 (Valuation) →", type="primary"):
            st.session_state["rp_stage"] = 6
            st.rerun()

    # ---------------- STAGE 6 ----------------
    elif active_stage == 6:
        f = bundle.fundamental
        t = bundle.technical
        stress = compute_stress_test(bundle.raw_tables)
        cash_eq_cr = _resolve_cash_eq_cr(client, bundle)
        cmp_val = t.cmp or f.cmp or 0.0
        mcap = f.market_cap_cr or 0.0
        pe_cur = f.pe
        implied_eps = (cmp_val / pe_cur) if (cmp_val > 0 and pe_cur and pe_cur > 0) else None
        latest_ebitda = stress.get("latest_ebitda_cr")
        latest_debt = stress.get("latest_borrowings_cr") or 0.0
        net_debt = latest_debt - (cash_eq_cr or 0.0)
        ev_cr = (mcap + net_debt) if mcap > 0 else None
        cur_ev_ebitda = round(ev_cr / latest_ebitda, 1) if (ev_cr is not None and latest_ebitda and latest_ebitda > 0) else None

        v1, v2, v3, v4 = st.columns(4)
        v1.metric("CMP", f"₹{cmp_val:,.2f}")
        v2.metric("P/E / PEG", f"{pe_cur or '—'} / {f.peg or '—'}")
        v3.metric("EV / EBITDA", f"{cur_ev_ebitda}x" if cur_ev_ebitda else "—", help="EV = MCap + Borrowings - Cash Equivalents; EBITDA = TTM Operating Profit (matches Stage 2).")
        v4.metric("20 DEMA / 52W High", f"₹{t.dema20 or '—'} / ₹{t.high_52w or '—'}")

        a1, a2, a3, a4 = st.columns(4)
        exp_pat_gr = a1.slider("Expected 1Y Earnings / EBITDA Gr %", -20.0, 80.0, float(min(max(f.profit_cagr_3y_pct or f.profit_growth_ttm_pct or 20.0, 0.0), 60.0)), 2.5)
        target_pe = a2.slider("Base Fair Exit P/E", 8.0, 60.0, float(min(max((pe_cur or 25.0) * 0.9, 15.0), 35.0)), 1.0)
        target_ev_ebitda = a3.slider("Base Fair EV/EBITDA", 5.0, 40.0, 15.0, 1.0)
        bear_pe = a4.slider("Downside Stress P/E", 5.0, 35.0, 12.0, 1.0)

        fair_prices: list[float] = []
        pe_fair_price = downside_price = ev_fair_price = None
        if implied_eps is not None:
            pe_fair_price = round((implied_eps * (1.0 + exp_pat_gr / 100.0)) * target_pe, 2)
            downside_price = round((implied_eps * 0.85) * bear_pe, 2)
            fair_prices.append(pe_fair_price)
        if latest_ebitda and latest_ebitda > 0 and mcap > 0 and cmp_val > 0:
            fair_mcap = max(0.0, latest_ebitda * (1.0 + exp_pat_gr / 100.0) * target_ev_ebitda - net_debt)
            ev_fair_price = round(cmp_val * (fair_mcap / mcap), 2)
            fair_prices.append(ev_fair_price)

        triangulated_fair = round(sum(fair_prices) / len(fair_prices), 2) if fair_prices else None
        mos_pct = round(((triangulated_fair - cmp_val) / triangulated_fair) * 100.0, 1) if (triangulated_fair and triangulated_fair > 0 and cmp_val > 0) else None
        max_attractive_price = round(triangulated_fair * 0.80, 2) if triangulated_fair else None

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("P/E Fair Value", f"₹{pe_fair_price:,.2f}" if pe_fair_price else "—")
        r2.metric("EV/EBITDA Fair Value", f"₹{ev_fair_price:,.2f}" if ev_fair_price else "—")
        r3.metric("Triangulated Fair Value", f"₹{triangulated_fair:,.2f}" if triangulated_fair else "—")
        r4.metric("Downside Case", f"₹{downside_price:,.2f}" if downside_price else "—")

        if mos_pct is not None and mos_pct >= 15.0 and stress["verdict"] != "FAIL / CAUTION":
            st.success(f"**CONVICTION ZONE** — Margin of Safety: **+{mos_pct}%** (Attractive below ₹{max_attractive_price:,.2f}).")
            verdict_str = "CONVICTION ZONE"
        else:
            st.warning(
                f"**WATCH FLAG** — Margin of Safety is **{mos_pct if mos_pct is not None else 'N/A'}%** (Stress: `{stress['verdict']}`). "
                + (f"Attractive watch level: **<= ₹{max_attractive_price:,.2f}**." if max_attractive_price else "")
            )
            verdict_str = "WATCH FLAG"

        memo_story = build_stage6_memo_story(
            bundle=bundle,
            stress=stress,
            memo=memo,
            verdict_str=verdict_str,
            cmp_val=cmp_val,
            triangulated_fair=triangulated_fair,
            downside_price=downside_price,
            mos_pct=mos_pct,
        )
        with st.container(border=True):
            st.markdown(memo_story)

        memo_md = (
            f"# {bundle.name} ({resolve_display_symbol(bundle.symbol, bse_id_map=client.get_bse_scrip_id_map())}) — Six-Stage Note ({verdict_str})\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | {BASE_URL}{bundle.url_path}\n\n"
            f"{memo_story}\n\n"
            f"---\n"
            f"- Industry Notes: {memo.get('industry_notes', '—')}\n"
            f"- CMP: ₹{cmp_val} | Triangulated Fair Value: ₹{triangulated_fair} | Downside: ₹{downside_price} | MoS: {mos_pct}%\n"
        )
        st.download_button(
            "Download 6-Stage Memo (.md)",
            data=memo_md.encode("utf-8"),
            file_name=f"{bundle.symbol}_6stage_memo.md",
            mime="text/markdown",
        )
