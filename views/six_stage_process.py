"""Six-Stage Institutional SME Research Pipeline view (white editorial UI)."""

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
from sme_scanner.scorer import build_scan_dataframe, scan_single_company
from sme_scanner.screener_client import BASE_URL, ScreenerClient
from views.company_dossier import show_clean_chart

STAGES = [
    (1, "STAGE ONE", "Growth scanner", "Subtraction first: filter out erratic revenue, unexplained losses, and weak execution."),
    (2, "STAGE TWO", "Financial stress-testing", "Pressure-test cash conversion, working capital cycles, debt maturity, and accounting normalisation."),
    (3, "STAGE THREE", "Concall & guidance analysis", "Inspect transcripts, PPTs, and announcements; turn management promises into testable checkpoints."),
    (4, "STAGE FOUR", "Industry mapping", "Size the opportunity, identify the demand driver, and verify core vs adjacent thematic exposure."),
    (5, "STAGE FIVE", "Competitor study", "Benchmark moat, scale, margins, and returns like-for-like against listed industry peers."),
    (6, "STAGE SIX", "Valuation analysis", "Price enters LAST: triangulate fair value, build a downside case, and issue a Watch Flag if margin of safety is absent."),
]


@st.cache_resource
def _client() -> ScreenerClient:
    return ScreenerClient(cache_path="data/sme_cache.db", min_request_interval_sec=0.35)


@st.cache_resource
def _memo_store() -> ResearchMemoStore:
    return ResearchMemoStore(path="data/research_memos.json")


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


def render() -> None:
    _init_state()
    client = _client()
    memo_store = _memo_store()

    st.markdown(
        """
        <div class="ed-eyebrow">03 &nbsp; OUR PROCESS &nbsp; ————————</div>
        <h1 class="ed-title">How research is <em>conducted</em></h1>
        <p class="ed-subtitle">
            A repeatable six-stage pipeline from raw screen to conviction.
            The order is fixed on purpose — <strong>valuation comes last</strong>,
            so that a cheap price never becomes the reason we tolerate a weak business.
        </p>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Pipeline Navigation")
        active_stage = st.radio(
            "Stage",
            options=[s[0] for s in STAGES],
            format_func=lambda num: f"{num}. {STAGES[num - 1][2]}",
            index=st.session_state["rp_stage"] - 1,
        )
        st.session_state["rp_stage"] = active_stage

        st.markdown("---")
        q_sym = st.text_input("Find SME on Screener.in", placeholder="e.g. AIMTRON, E2ERAIL")
        if st.button("Search", width="stretch") and q_sym.strip():
            st.session_state["rp_search_hits"] = client.search_companies(q_sym)

        if st.session_state["rp_search_hits"]:
            hit = st.selectbox("Select Result", st.session_state["rp_search_hits"], format_func=lambda x: f"{x['name']} ({x['url']})")
            if st.button("Load into Pipeline", type="primary", width="stretch"):
                sym = hit["url"].strip("/").split("/")[1]
                u = UniverseStock(screener_id=str(hit["id"]), symbol=sym, name=hit["name"], url_path=hit["url"], exchange_board="SME")
                with st.spinner(f"Loading {hit['name']}..."):
                    b = scan_single_company(client, u)
                    st.session_state["rp_bundles"][b.symbol] = b
                    st.session_state["rp_active_symbol"] = b.symbol
                    st.session_state["rp_ctx_cache"][b.symbol] = fetch_research_context(client, b.url_path)

        if st.session_state["rp_bundles"]:
            loaded_syms = sorted(st.session_state["rp_bundles"].keys())
            cur_idx = loaded_syms.index(st.session_state["rp_active_symbol"]) if st.session_state["rp_active_symbol"] in loaded_syms else 0
            st.session_state["rp_active_symbol"] = st.selectbox("Active Company", loaded_syms, index=cur_idx)

    # 6-Stage Stepper Row
    step_cols = st.columns(6)
    for idx, (num, stg_lbl, title, _desc) in enumerate(STAGES):
        is_act = num == active_stage
        cls = "stage-pill-active" if is_act else "stage-pill"
        num_cls = "stage-num stage-num-active" if is_act else "stage-num"
        with step_cols[idx]:
            st.markdown(
                f"""
                <div class="{cls}">
                    <div><span class="{num_cls}">{num}</span><span class="stage-label">{stg_lbl}</span></div>
                    <div class="stage-name">{title}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Stage {num}", key=f"btn_stg_{num}", width="stretch"):
                st.session_state["rp_stage"] = num
                st.rerun()

    st.markdown("")
    _, s_tag, s_title, s_desc = STAGES[active_stage - 1]
    st.markdown(
        f"""
        <div class="stage-card">
            <div class="stage-label">{s_tag}</div>
            <div class="stage-name" style="font-size:1.45rem;">{s_title}</div>
            <div style="color:#475569; font-size:0.92rem; margin-top:4px;">{s_desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_sym = st.session_state.get("rp_active_symbol")
    bundle = st.session_state["rp_bundles"].get(active_sym) if active_sym else None

    if active_stage >= 2 and bundle is None:
        st.info("Load or select an SME company in **Stage 1** or via **Find SME on Screener.in** in the sidebar.")
        return

    if bundle is not None and bundle.symbol not in st.session_state["rp_ctx_cache"]:
        with st.spinner(f"Loading concalls, documents & industry peers for {bundle.symbol}..."):
            st.session_state["rp_ctx_cache"][bundle.symbol] = fetch_research_context(client, bundle.url_path)

    ctx = st.session_state["rp_ctx_cache"].get(bundle.symbol, {}) if bundle else {}
    memo = memo_store.get(bundle.symbol) if bundle else {}

    if active_stage == 1:
        c1, c2, c3, c4, c5 = st.columns([1.4, 1, 1, 1, 1.2])
        board = c1.selectbox("SME Board", ["NSE SME Emerge", "BSE SME", "Both (NSE Emerge + BSE SME)"])
        min_roce = c2.number_input("Min ROCE %", -50.0, 60.0, 14.0, 2.0)
        min_sales_gr = c3.number_input("Min Sales Gr %", -50.0, 100.0, 12.0, 2.0)
        min_pat_gr = c4.number_input("Min PAT Gr %", -50.0, 100.0, 15.0, 2.0)
        max_scan = c5.slider("Scan Top N", 5, 80, 20, 5)

        t1, t2, t3 = st.columns(3)
        req_20dema = t1.checkbox("Require Above 20 DEMA", value=True)
        req_200dema = t2.checkbox("Require Above 200 DEMA (if data exists)", value=True)
        req_rsi_high = t3.checkbox("RSI > 40 & <=25% down from 52W/ATH", value=True)

        if st.button("Run Stage 1 Subtraction Funnel", type="primary"):
            prog = st.progress(0.0, text="Loading universe...")
            uni = client.fetch_universe(board, progress_cb=lambda f, m: prog.progress(min(0.4, f * 0.4), text=m))
            st.session_state["rp_universe"] = uni
            survivors = [u for u in uni if (u.roce_pct is not None and u.roce_pct >= min_roce) and (u.qtr_sales_var_pct is None or u.qtr_sales_var_pct >= min_sales_gr - 10) and (u.np_qtr_cr is None or u.np_qtr_cr > 0)]
            survivors.sort(key=lambda x: ((x.qtr_profit_var_pct or 0.0) + (x.roce_pct or 0.0)), reverse=True)
            batch = survivors[:max_scan]
            bundles = dict(st.session_state["rp_bundles"])
            for idx, item in enumerate(batch, start=1):
                prog.progress(0.4 + 0.6 * (idx / max(len(batch), 1)), text=f"Auditing {idx}/{len(batch)}: {item.symbol}")
                try:
                    b = scan_single_company(client, item)
                    bundles[b.symbol] = b
                except Exception:
                    pass
            prog.empty()
            st.session_state["rp_bundles"] = bundles
            df_all = build_scan_dataframe([bundles[u.symbol] for u in batch if u.symbol in bundles])
            if not df_all.empty:
                m = (df_all["ROCE %"].fillna(-999) >= min_roce) & (df_all["Sales Gr %"].fillna(-999) >= min_sales_gr) & (df_all["PAT Gr %"].fillna(-999) >= min_pat_gr)
                if req_20dema:
                    m &= df_all["vs 20DEMA %"].notna() & (df_all["vs 20DEMA %"] > 0)
                if req_200dema:
                    m &= df_all["vs 200DEMA %"].isna() | (df_all["vs 200DEMA %"] > 0)
                if req_rsi_high:
                    m &= df_all["RSI (14)"].notna() & (df_all["RSI (14)"] >= 40.0)
                    m &= (df_all["From 52W High %"].fillna(-999) >= -25.0) | (df_all["From ATH %"].fillna(-999) >= -25.0)
                st.session_state["rp_shortlist_df"] = df_all[m].reset_index(drop=True)
                if not st.session_state["rp_shortlist_df"].empty:
                    st.session_state["rp_active_symbol"] = st.session_state["rp_shortlist_df"].iloc[0]["Symbol"]
                elif not df_all.empty:
                    st.session_state["rp_active_symbol"] = df_all.iloc[0]["Symbol"]

        short_df = st.session_state["rp_shortlist_df"]
        if not short_df.empty:
            cols = ["Symbol", "Company", "Sector", "ROCE %", "Sales Gr %", "PAT Gr %", "Qtr Sales YoY %", "Qtr PAT YoY %", "vs 20DEMA %", "vs 200DEMA %", "RSI (14)", "From 52W High %", "From ATH %", "Red Flags"]
            st.dataframe(short_df[cols], width="stretch", hide_index=True)
            sel = st.selectbox("Promote Candidate to Stage 2", short_df["Symbol"].tolist())
            if st.button("Proceed to Stage 2 →", type="primary"):
                st.session_state["rp_active_symbol"] = sel
                st.session_state["rp_stage"] = 2
                st.rerun()

    elif active_stage == 2:
        f = bundle.fundamental
        stress = compute_stress_test(bundle.raw_tables)
        st.subheader(f"{bundle.name} ({bundle.symbol}) — Verdict: {stress['verdict']}")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("3Y CFO / PAT", f"{stress['cfo_3y_ratio']}x" if stress["cfo_3y_ratio"] is not None else "—")
        m2.metric("Debt / Equity", f"{f.debt_to_equity}x" if f.debt_to_equity is not None else "—")
        m3.metric("Debt / CFO (yrs)", f"{stress['latest_debt_payback']} yrs" if stress["latest_debt_payback"] is not None else "—")
        m4.metric("Other Income % PBT", f"{stress['latest_oi_share']}%" if stress["latest_oi_share"] is not None else "—")
        m5.metric("Debtor / WC Days", f"{f.debtor_days or '-'} / {f.working_capital_days or '-'}")

        if stress["stress_notes"]:
            for note in stress["stress_notes"]:
                st.warning(f"Stress Flag: {note}")
        else:
            st.success("Balance sheet, working capital, and cash conversion passed stress testing.")

        cyc_df: pd.DataFrame = stress["cycle_df"]
        if not cyc_df.empty:
            st.dataframe(cyc_df, width="stretch", hide_index=True)
            ch1, ch2 = st.columns(2)
            with ch1:
                fig_norm = go.Figure()
                fig_norm.add_trace(go.Bar(x=cyc_df["Year"], y=cyc_df["Reported PBT"], name="Reported PBT", marker_color="#14213D"))
                fig_norm.add_trace(go.Bar(x=cyc_df["Year"], y=cyc_df["Normalised PBT (ex-OI)"], name="Normalised PBT (ex-OI)", marker_color="#B89348"))
                fig_norm.add_trace(go.Scatter(x=cyc_df["Year"], y=cyc_df["CFO"], name="CFO", mode="lines+markers", line=dict(color="#0F766E", width=2.4)))
                fig_norm.update_layout(template="plotly_white", title="Normalised Core PBT vs CFO", barmode="group", height=330)
                show_clean_chart(fig_norm, key=f"rp_norm_{bundle.symbol}")
            with ch2:
                fig_wc = go.Figure()
                for col, clr in [("Debtor Days", "#14213D"), ("Inventory Days", "#B89348"), ("WC Days", "#0F766E")]:
                    if cyc_df[col].notna().any():
                        fig_wc.add_trace(go.Scatter(x=cyc_df["Year"], y=cyc_df[col], mode="lines+markers", name=col, line=dict(color=clr)))
                fig_wc.update_layout(template="plotly_white", title="Working Capital Cycle (Days)", height=330)
                show_clean_chart(fig_wc, key=f"rp_wc_{bundle.symbol}")

        if st.button("Proceed to Stage 3 →", type="primary"):
            st.session_state["rp_stage"] = 3
            st.rerun()

    elif active_stage == 3:
        st.subheader(f"{bundle.name} ({bundle.symbol}) — Concalls, Filings & Guidance")
        docs = ctx.get("docs", {})
        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("**Concall Transcripts, PPTs & Audio**")
            for item in docs.get("concalls", [])[:10]:
                st.markdown(f"- [{item['label']}]({item['url']}) — *{item['context'][:70]}*")
        with d2:
            st.markdown("**Annual Reports & DRHP**")
            for item in docs.get("annual_reports", [])[:6]:
                st.markdown(f"- [{item['label']}]({item['url']})")
        with d3:
            st.markdown("**Recent Announcements**")
            for item in docs.get("announcements", [])[:8]:
                st.markdown(f"- [{item['label'][:85]}]({item['url']})")

        st.markdown("---")
        g1, g2 = st.columns(2)
        prior_guidance = g1.text_area("Guided Last Year vs Delivered", value=memo.get("prior_guidance_vs_delivery", ""), height=120)
        next_checkpoints = g2.text_area("Testable Checkpoints (Next 2 Quarters)", value=memo.get("next_2q_checkpoints", ""), height=120)
        if st.button("Save Stage 3 Notes"):
            memo["prior_guidance_vs_delivery"] = prior_guidance
            memo["next_2q_checkpoints"] = next_checkpoints
            memo_store.save(bundle.symbol, memo)
            st.success("Saved.")
        if st.button("Proceed to Stage 4 →", type="primary"):
            st.session_state["rp_stage"] = 4
            st.rerun()

    elif active_stage == 4:
        f = bundle.fundamental
        peers_df = pd.DataFrame(ctx.get("peers", []))
        st.subheader(f"{bundle.name} ({bundle.symbol}) — {f.sector or '-'} / {f.industry or '-'}")
        if not peers_df.empty:
            i1, i2, i3, i4 = st.columns(4)
            i1.metric("Listed Peers", len(peers_df))
            i2.metric("Industry MCap", f"₹{peers_df['MCap (₹ Cr)'].dropna().sum():,.0f} Cr")
            i3.metric("Median ROCE", f"{peers_df['ROCE %'].dropna().median():.1f}%" if peers_df["ROCE %"].notna().any() else "—")
            i4.metric("Median Qtr Sales Gr", f"{peers_df['Qtr Sales YoY %'].dropna().median():.1f}%" if peers_df["Qtr Sales YoY %"].notna().any() else "—")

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

    elif active_stage == 5:
        peers_df = pd.DataFrame(ctx.get("peers", []))
        st.subheader(f"{bundle.name} ({bundle.symbol}) — Peer Benchmarking")
        if not peers_df.empty:
            peers_df["Is Target"] = peers_df["Symbol"].eq(bundle.symbol)
            st.dataframe(peers_df[["Symbol", "Company", "MCap (₹ Cr)", "ROCE %", "Qtr Sales YoY %", "Qtr PAT YoY %", "Qtr NPM %", "P/E", "Screener URL"]], width="stretch", hide_index=True, column_config={"Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗")})
            plot_p = peers_df.dropna(subset=["ROCE %", "Qtr Sales YoY %"]).copy()
            if not plot_p.empty:
                fig_p = px.scatter(plot_p, x="Qtr Sales YoY %", y="ROCE %", color="Is Target", color_discrete_map={True: "#B89348", False: "#14213D"}, hover_name="Company", text="Symbol", title="Peer Positioning (Gold = Target SME)", height=380, template="plotly_white")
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

    elif active_stage == 6:
        f = bundle.fundamental
        t = bundle.technical
        cmp_val = t.cmp or f.cmp or 0.0
        mcap = f.market_cap_cr or 0.0
        pe_cur = f.pe
        implied_eps = (cmp_val / pe_cur) if (cmp_val > 0 and pe_cur and pe_cur > 0) else None
        pl_rows = bundle.raw_tables.get("profit-loss", {}).get("rows", [])
        op_row = next((r for r in pl_rows if r["label"].lower().startswith("operating profit")), None)
        bs_rows = bundle.raw_tables.get("balance-sheet", {}).get("rows", [])
        borr_row = next((r for r in bs_rows if r["label"].lower().startswith("borrowings")), None)
        latest_ebitda = next((v for v in reversed(op_row["values"]) if v is not None), None) if op_row else None
        latest_debt = next((v for v in reversed(borr_row["values"]) if v is not None), 0.0) if borr_row else 0.0
        ev_cr = (mcap + (latest_debt or 0.0)) if mcap > 0 else None
        cur_ev_ebitda = round(ev_cr / latest_ebitda, 1) if (ev_cr and latest_ebitda and latest_ebitda > 0) else None

        st.subheader(f"{bundle.name} ({bundle.symbol}) — Fair Value & Margin of Safety")
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("CMP", f"₹{cmp_val:,.2f}")
        v2.metric("P/E / PEG", f"{pe_cur or '—'} / {f.peg or '—'}")
        v3.metric("EV / EBITDA", f"{cur_ev_ebitda}x" if cur_ev_ebitda else "—")
        v4.metric("20 DEMA / 52W High", f"₹{t.dema20 or '—'} / ₹{t.high_52w or '—'}")

        a1, a2, a3, a4 = st.columns(4)
        exp_pat_gr = a1.slider("Expected 1Y PAT Growth %", -20.0, 80.0, float(min(max(f.profit_cagr_3y_pct or f.profit_growth_ttm_pct or 20.0, 0.0), 60.0)), 2.5)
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
            fair_mcap = max(0.0, latest_ebitda * (1.0 + exp_pat_gr / 100.0) * target_ev_ebitda - (latest_debt or 0.0))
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

        stress = compute_stress_test(bundle.raw_tables)
        if mos_pct is not None and mos_pct >= 15.0 and stress["verdict"] != "FAIL / CAUTION":
            st.success(f"CONVICTION ZONE — Margin of Safety: +{mos_pct}% (Attractive below ₹{max_attractive_price:,.2f}).")
        else:
            st.warning(f"WATCH FLAG — Margin of Safety is {mos_pct if mos_pct is not None else 'N/A'}% (Stress: {stress['verdict']}). Target entry watch level: <= ₹{max_attractive_price:,.2f}." if max_attractive_price else "WATCH FLAG")
