"""SME Discovery Scanner view — crisp editorial white UI with instant 690+ universe view."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from sme_scanner.models import (
    STRATEGY_PRESETS,
    CompanyFullData,
    StrategyPreset,
    UniverseStock,
)
from sme_scanner.scorer import (
    WatchlistStore,
    apply_scanner_filters,
    build_scan_dataframe,
    scan_single_company,
)
from sme_scanner.screener_client import BASE_URL, ScreenerClient
from views.company_dossier import render_screener_dossier


@st.cache_resource
def _get_client() -> ScreenerClient:
    return ScreenerClient(cache_path="data/sme_cache.db", min_request_interval_sec=0.35)


@st.cache_resource
def _get_watchlist() -> WatchlistStore:
    return WatchlistStore(path="data/watchlist.json")


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "universe": [],
        "universe_label": "",
        "scanned_bundles": {},
        "selected_symbol": None,
        "custom_search_results": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _hydrate_cached_bundles(client: ScreenerClient, universe: list[UniverseStock]) -> None:
    """Load any companies already cached in SQLite into session_state so results show instantly."""
    bundles = st.session_state["scanned_bundles"]
    for item in universe:
        if item.symbol in bundles:
            continue
        clean_path = item.url_path if item.url_path.startswith("/") else f"/{item.url_path}"
        if not clean_path.endswith("/"):
            clean_path += "/"
        if client.cache.get(f"company::{clean_path}", max_age_hours=24.0) is not None:
            try:
                bundles[item.symbol] = scan_single_company(client, item, force_refresh=False)
            except Exception:
                pass


def _universe_to_df(universe: list[UniverseStock]) -> pd.DataFrame:
    rows = []
    for u in universe:
        rows.append(
            {
                "Symbol": u.symbol,
                "Company": u.name,
                "Board": u.exchange_board,
                "CMP (₹)": u.cmp,
                "MCap (₹ Cr)": u.market_cap_cr,
                "P/E": u.pe,
                "ROCE %": u.roce_pct,
                "Sales Qtr (₹ Cr)": u.sales_qtr_cr,
                "Qtr Sales Var %": u.qtr_sales_var_pct,
                "NP Qtr (₹ Cr)": u.np_qtr_cr,
                "Qtr Profit Var %": u.qtr_profit_var_pct,
                "Div Yld %": u.div_yield_pct,
                "Screener": f"{BASE_URL}{u.url_path}",
            }
        )
    return pd.DataFrame(rows)


def _to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="SME_Scan")
    return buf.getvalue()


def _template_excel_bytes() -> bytes:
    """Create a ready-to-fill Excel (.xlsx) stock upload template."""
    sample_df = pd.DataFrame(
        [
            {"Name": "Aimtron Electronics Ltd", "NSE Code": "AIMTRON", "BSE Code": "", "Notes": "Example NSE SME"},
            {"Name": "E to E Transportation", "NSE Code": "E2ERAIL", "BSE Code": "", "Notes": "Example NSE SME"},
            {"Name": "Adon Agro Commodities", "NSE Code": "", "BSE Code": "544469", "Notes": "Example BSE SME"},
        ]
    )
    guide_df = pd.DataFrame(
        [
            {"Field": "Name", "Description": "Company display name (optional; Screener name is fetched on audit)."},
            {"Field": "NSE Code", "Description": "NSE SME ticker symbol (e.g. AIMTRON). Leave blank if BSE-only."},
            {"Field": "BSE Code", "Description": "6-digit BSE scrip code (e.g. 544469) for BSE SME stocks."},
            {"Field": "Notes", "Description": "Optional personal notes (ignored during Screener lookup)."},
        ]
    )
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        sample_df.to_excel(writer, index=False, sheet_name="Stocks")
        guide_df.to_excel(writer, index=False, sheet_name="Instructions")
    return buf.getvalue()


def _prefilter_universe(
    universe: list[UniverseStock],
    min_mcap: float,
    max_mcap: float,
    min_roce: float,
    max_pe: float,
    sort_by: str,
) -> list[UniverseStock]:
    filtered: list[UniverseStock] = []
    for u in universe:
        if u.market_cap_cr is not None and (u.market_cap_cr < min_mcap or u.market_cap_cr > max_mcap):
            continue
        if min_roce > -100 and (u.roce_pct is None or u.roce_pct < min_roce):
            continue
        if max_pe < 500 and u.pe is not None and (u.pe <= 0 or u.pe > max_pe):
            continue
        filtered.append(u)

    def _sort_key(item: UniverseStock) -> float:
        if sort_by == "ROCE %":
            return item.roce_pct if item.roce_pct is not None else -9999.0
        if sort_by == "Qtr Profit Growth %":
            return item.qtr_profit_var_pct if item.qtr_profit_var_pct is not None else -9999.0
        if sort_by == "Qtr Sales Growth %":
            return item.qtr_sales_var_pct if item.qtr_sales_var_pct is not None else -9999.0
        if sort_by == "Market Cap":
            return item.market_cap_cr if item.market_cap_cr is not None else -9999.0
        return 0.0

    if sort_by != "Default":
        filtered.sort(key=_sort_key, reverse=True)
    return filtered


def render() -> None:
    _init_state()
    client = _get_client()
    watchlist_store = _get_watchlist()

    st.markdown(
        """
        <div class="ed-eyebrow">01 &nbsp; DISCOVERY &amp; SCREENING &nbsp; ————————</div>
        <h1 class="ed-title">SME <em>Discovery</em> &amp; Techno-Funda Scanner</h1>
        <p class="ed-subtitle">
            Browse the full NSE Emerge &amp; BSE SME universe immediately, then run deep Screener.in audits
            combining balance-sheet quality with 20/200 DEMA, RSI, and 52W/ATH momentum rules.
        </p>
        """,
        unsafe_allow_html=True,
    )

    # Auto-load cached/live universe on first visit so the screen is never empty
    if not st.session_state["universe"]:
        with st.spinner("Loading NSE Emerge & BSE SME universe from Screener.in..."):
            try:
                uni = client.fetch_universe("Both (NSE Emerge + BSE SME)")
                st.session_state["universe"] = uni
                st.session_state["universe_label"] = f"NSE Emerge + BSE SME ({len(uni)})"
                _hydrate_cached_bundles(client, uni)
            except Exception as exc:
                st.warning(f"Could not auto-load SME universe: {exc}")

    # Clean Sidebar
    with st.sidebar:
        st.markdown("### Universe & Scan")
        source = st.selectbox(
            "Data Source",
            ["Both (NSE Emerge + BSE SME)", "NSE SME Emerge", "BSE SME", "Custom Screener.in URL", "Upload Excel / CSV"],
        )
        custom_url = ""
        uploaded_file = None
        if source == "Custom Screener.in URL":
            custom_url = st.text_input("Screener.in URL", placeholder="https://www.screener.in/screens/...")
        elif source == "Upload Excel / CSV":
            st.download_button(
                "Download Excel Template (.xlsx)",
                data=_template_excel_bytes(),
                file_name="sme_stock_upload_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
            uploaded_file = st.file_uploader("Upload Excel or CSV", type=["xlsx", "xls", "csv"])

        if st.button("Reload Universe", width="stretch"):
            if source == "Upload Excel / CSV":
                if not uploaded_file:
                    st.warning("Please upload an Excel (.xlsx) or CSV file first.")
                else:
                    uni = client.parse_uploaded_file(uploaded_file)
                    st.session_state["universe"] = uni
                    st.session_state["universe_label"] = f"Upload ({len(uni)})"
                    _hydrate_cached_bundles(client, uni)
                    st.success(f"Loaded {len(uni)} stocks from file.")
            else:
                prog = st.progress(0.0, text="Loading universe...")
                uni = client.fetch_universe(
                    source=source,
                    custom_screen_url=custom_url,
                    force_refresh=True,
                    progress_cb=lambda frac, msg: prog.progress(min(1.0, frac), text=msg),
                )
                prog.empty()
                st.session_state["universe"] = uni
                st.session_state["universe_label"] = f"{source} ({len(uni)})"
                _hydrate_cached_bundles(client, uni)

        st.markdown("---")
        st.markdown("### Strategy & Technical Rules")
        preset_name = st.selectbox("Strategy Preset", list(STRATEGY_PRESETS.keys()))
        base = STRATEGY_PRESETS[preset_name]
        funda_weight = st.slider("Fundamental Weight", 0.0, 1.0, float(base.funda_weight), 0.05)

        req_dema20 = st.checkbox("Price > 20 DEMA", value=base.require_above_dema20)
        req_dema200_avail = st.checkbox("Price > 200 DEMA (if data exists)", value=base.require_above_dema200_if_avail)
        rsi_range = st.slider("RSI (14) Range", 0.0, 100.0, (float(base.rsi_min), float(base.rsi_max)), 1.0)
        max_high_dist = st.slider("Max % Down from High", 5.0, 100.0, float(base.max_dist_from_high_pct), 5.0)
        high_ref_mode = st.selectbox("High Reference", ["52W or ATH", "52W High Only", "ATH Only"], index=0)

        with st.expander("More Fundamental & Liquidity Filters"):
            min_mcap = st.number_input("Min Market Cap (₹ Cr)", 0.0, 50000.0, float(base.min_market_cap_cr), 25.0)
            max_mcap = st.number_input("Max Market Cap (₹ Cr)", 50.0, 50000.0, float(base.max_market_cap_cr), 100.0)
            min_roce = st.slider("Min ROCE %", -20.0, 50.0, float(base.min_roce_pct), 1.0)
            min_roe = st.slider("Min ROE %", -20.0, 50.0, float(base.min_roe_pct), 1.0)
            max_pe = st.slider("Max P/E (500 = off)", 5.0, 500.0, float(base.max_pe), 5.0)
            max_de = st.slider("Max Debt/Equity (20 = off)", 0.0, 20.0, float(base.max_debt_to_equity), 0.1)
            min_sales_gr = st.slider("Min Sales Growth %", -50.0, 100.0, float(base.min_sales_growth_pct), 2.0)
            min_pat_gr = st.slider("Min PAT Growth %", -50.0, 100.0, float(base.min_profit_growth_pct), 2.0)
            min_prom = st.slider("Min Promoter Holding %", 0.0, 80.0, float(base.min_promoter_pct), 5.0)
            min_cfo_pat = st.slider("Min CFO / PAT", -2.0, 2.0, float(base.min_cfo_to_pat), 0.1)
            max_red = st.slider("Max SME Red Flags", 0, 10, int(base.max_red_flags), 1)
            min_turnover = st.slider("Min 20D Turnover (₹L)", 0.0, 200.0, float(base.min_avg_turnover_lakhs), 5.0)
            min_deliv = st.slider("Min 20D Delivery %", 0.0, 90.0, float(base.min_delivery_20d_pct), 5.0)
            min_tf_score = st.slider("Min Techno-Funda Score", 0.0, 95.0, float(base.min_techno_funda_score), 5.0)

        custom_preset = StrategyPreset(
            name=preset_name,
            description=base.description,
            funda_weight=funda_weight,
            min_market_cap_cr=min_mcap,
            max_market_cap_cr=max_mcap,
            min_roce_pct=min_roce,
            min_roe_pct=min_roe,
            max_pe=max_pe,
            max_debt_to_equity=max_de,
            min_sales_growth_pct=min_sales_gr,
            min_profit_growth_pct=min_pat_gr,
            min_promoter_pct=min_prom,
            min_cfo_to_pat=min_cfo_pat,
            max_red_flags=max_red,
            require_above_dema20=req_dema20,
            require_above_dema200_if_avail=req_dema200_avail,
            require_above_dma50=base.require_above_dma50,
            require_above_dma200=base.require_above_dma200,
            require_50_gt_200=base.require_50_gt_200,
            rsi_min=rsi_range[0],
            rsi_max=rsi_range[1],
            max_dist_from_high_pct=max_high_dist,
            high_reference_mode=high_ref_mode,
            min_avg_turnover_lakhs=min_turnover,
            min_delivery_20d_pct=min_deliv,
            min_techno_funda_score=min_tf_score,
        )

    universe: list[UniverseStock] = st.session_state["universe"]
    bundles: dict[str, CompanyFullData] = st.session_state["scanned_bundles"]
    all_df = build_scan_dataframe(list(bundles.values()), funda_weight=funda_weight)
    filtered_df = apply_scanner_filters(all_df, custom_preset)

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("SME Universe", len(universe))
    k2.metric("Deep-Audited", len(all_df))
    k3.metric("Passed Rules", len(filtered_df))
    k4.metric("Zero Red-Flag Picks", int((filtered_df["Red Flags"] == 0).sum()) if not filtered_df.empty else 0)
    k5.metric("Top Ranked", f"{filtered_df.iloc[0]['Symbol']} ({filtered_df.iloc[0]['Techno-Funda']})" if not filtered_df.empty else "—")

    # Prominent Quick Audit Bar right on the main canvas
    with st.container(border=True):
        a1, a2, a3, a4, a5 = st.columns([1.3, 1.1, 1.1, 1.1, 1.4])
        pre_sort = a1.selectbox("Audit Priority", ["ROCE %", "Qtr Profit Growth %", "Qtr Sales Growth %", "Market Cap", "Default"])
        pre_roce = a2.number_input("Pre Min ROCE %", -100.0, 60.0, 12.0, 2.0)
        pre_mcap = a3.number_input("Pre Min MCap (Cr)", 0.0, 10000.0, 25.0, 25.0)
        scan_n = a4.number_input("Batch Size", 5, 200, 25, 5)
        pre_matches = _prefilter_universe(universe, pre_mcap, 50000.0, pre_roce, 500.0, pre_sort)
        with a5:
            st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
            run_deep = st.button(
                f"Run Deep Audit ({min(len(pre_matches), int(scan_n))} SMEs)",
                type="primary",
                width="stretch",
            )

    if run_deep and pre_matches:
        batch = pre_matches[: int(scan_n)]
        pbar = st.progress(0.0, text="Auditing SMEs on Screener.in...")
        new_bundles = dict(st.session_state["scanned_bundles"])
        for idx, item in enumerate(batch, start=1):
            pbar.progress(idx / len(batch), text=f"Auditing {idx}/{len(batch)}: {item.name} ({item.symbol})")
            try:
                b = scan_single_company(client, item, chart_days=365)
                new_bundles[b.symbol] = b
            except Exception:
                pass
        pbar.empty()
        st.session_state["scanned_bundles"] = new_bundles
        st.rerun()

    tab_uni, tab_lead, tab_ind, tab_matrix, tab_deep, tab_wl = st.tabs(
        [
            f"All SMEs ({len(universe)})",
            f"Techno-Funda Passing ({len(filtered_df)})",
            "Industry",
            "Techno-Funda Matrix",
            "Company Deep-Dive",
            "Watchlist",
        ]
    )

    # ---------------- TAB 1: FULL UNIVERSE (ALWAYS POPULATED!) ----------------
    with tab_uni:
        uni_df = _universe_to_df(universe)
        if uni_df.empty:
            st.info("No SME universe loaded yet. Click **Reload Universe** in the sidebar.")
        else:
            u_c1, u_c2, u_c3 = st.columns([2.2, 1.2, 1.2])
            u_q = u_c1.text_input("Search across all SMEs", placeholder="Company name or symbol...")
            u_board = u_c2.multiselect("Board", sorted(uni_df["Board"].unique().tolist()))
            u_min_roce = u_c3.number_input("Filter Min ROCE %", -100.0, 80.0, 0.0, 2.0)

            u_view = uni_df.copy()
            if u_q.strip():
                ql = u_q.strip().lower()
                u_view = u_view[
                    u_view["Symbol"].str.lower().str.contains(ql, na=False)
                    | u_view["Company"].str.lower().str.contains(ql, na=False)
                ]
            if u_board:
                u_view = u_view[u_view["Board"].isin(u_board)]
            if u_min_roce > 0:
                u_view = u_view[u_view["ROCE %"].fillna(-999) >= u_min_roce]

            u_view = u_view.sort_values("ROCE %", ascending=False, na_position="last").reset_index(drop=True)
            uni_cols = [
                "Symbol", "Company", "Board", "CMP (₹)", "MCap (₹ Cr)", "P/E",
                "ROCE %", "Sales Qtr (₹ Cr)", "Qtr Sales Var %",
                "NP Qtr (₹ Cr)", "Qtr Profit Var %", "Screener",
            ]
            st.caption("Click any row below to open everything about that stock (Screener ratios, chart, financials, peers & concalls).")
            u_height = min(460, 42 + max(len(u_view), 1) * 35)
            u_event = st.dataframe(
                u_view[uni_cols],
                width="stretch",
                height=u_height,
                hide_index=True,
                key="uni_table_select",
                on_select="rerun",
                selection_mode="single-row",
                column_config={
                    "Symbol": st.column_config.TextColumn("Symbol", width=92),
                    "Company": st.column_config.TextColumn("Company", width=185),
                    "Board": st.column_config.TextColumn("Board", width=80),
                    "CMP (₹)": st.column_config.NumberColumn("CMP (₹)", width=78, format="₹%.1f"),
                    "MCap (₹ Cr)": st.column_config.NumberColumn("MCap Cr", width=82, format="₹%,.0f"),
                    "P/E": st.column_config.NumberColumn("P/E", width=56, format="%.1f"),
                    "ROCE %": st.column_config.NumberColumn("ROCE %", width=68, format="%.1f%%"),
                    "Sales Qtr (₹ Cr)": st.column_config.NumberColumn("Sales Qtr", width=78, format="%.1f"),
                    "Qtr Sales Var %": st.column_config.NumberColumn("Sales YoY", width=78, format="%.1f%%"),
                    "NP Qtr (₹ Cr)": st.column_config.NumberColumn("PAT Qtr", width=72, format="%.1f"),
                    "Qtr Profit Var %": st.column_config.NumberColumn("PAT YoY", width=76, format="%.1f%%"),
                    "Screener": st.column_config.LinkColumn("Screener", width=68, display_text="Open ↗"),
                },
            )

            sel_rows = u_event.selection.rows if u_event and hasattr(u_event, "selection") else []
            if sel_rows:
                clicked_sym = u_view.iloc[sel_rows[0]]["Symbol"]
                match_u = next((x for x in universe if x.symbol == clicked_sym), None)
                if match_u:
                    if clicked_sym not in st.session_state["scanned_bundles"]:
                        with st.spinner(f"Loading full Screener data for {match_u.name}..."):
                            st.session_state["scanned_bundles"][clicked_sym] = scan_single_company(client, match_u)
                    st.session_state["selected_symbol"] = clicked_sym
                    render_screener_dossier(
                        client=client,
                        bundle=st.session_state["scanned_bundles"][clicked_sym],
                        funda_weight=funda_weight,
                        watchlist_store=watchlist_store,
                        key_prefix="uni_dos",
                    )

    # ---------------- TAB 2: TECHNO-FUNDA PASSING ----------------
    with tab_lead:
        if all_df.empty:
            st.info("Click **Run Deep Audit** above to score SMEs on 20/200 DEMA, RSI, 52W/ATH, Cash Flow & Red Flags.")
        else:
            show_scope = st.radio(
                "View",
                [f"Passed Active Rules ({len(filtered_df)})", f"All Audited ({len(all_df)})"],
                horizontal=True,
            )
            view_df = filtered_df if show_scope.startswith("Passed") else all_df
            if view_df.empty:
                st.warning("No audited SMEs matched the active rules. Switch to **All Audited** above or relax a rule in the sidebar.")
            else:
                display_cols = [
                    "Symbol", "Company", "Board", "Sector", "Techno-Funda", "Grade",
                    "Funda Score", "Tech Score", "Setup", "CMP (₹)", "MCap (₹ Cr)",
                    "P/E", "ROCE %", "Sales Gr %", "PAT Gr %", "D/E", "CFO/PAT",
                    "Promoter %", "RSI (14)", "vs 20DEMA %", "vs 200DEMA %",
                    "From 52W High %", "From ATH %", "Deliv 20D %", "Turnover 20D (₹L)",
                    "Red Flags", "Screener URL",
                ]
                st.caption("Click any row to open its full Screener dossier below.")
                l_height = min(460, 42 + max(len(view_df), 1) * 35)
                l_event = st.dataframe(
                    view_df[display_cols],
                    width="stretch",
                    height=l_height,
                    hide_index=True,
                    key="lead_table_select",
                    on_select="rerun",
                    selection_mode="single-row",
                    column_config={
                        "Symbol": st.column_config.TextColumn("Symbol", pinned=True, width="small"),
                        "Company": st.column_config.TextColumn("Company", pinned=True, width="medium"),
                        "Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗"),
                        "Techno-Funda": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
                    },
                )
                ex1, ex2 = st.columns([1, 1])
                ex1.download_button("Download CSV", data=view_df.to_csv(index=False).encode("utf-8"), file_name=f"sme_scan_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv", width="stretch")
                ex2.download_button("Download Excel", data=_to_excel_bytes(view_df), file_name=f"sme_scan_{datetime.now().strftime('%Y%m%d')}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")

                l_rows = l_event.selection.rows if l_event and hasattr(l_event, "selection") else []
                if l_rows:
                    clicked_sym = view_df.iloc[l_rows[0]]["Symbol"]
                    if clicked_sym in bundles:
                        st.session_state["selected_symbol"] = clicked_sym
                        render_screener_dossier(
                            client=client,
                            bundle=bundles[clicked_sym],
                            funda_weight=funda_weight,
                            watchlist_store=watchlist_store,
                            key_prefix="lead_dos",
                        )

    # ---------------- TAB 3: INDUSTRY ----------------
    with tab_ind:
        st.subheader("Indian Industry Scanner & SME Mapping")
        with st.spinner("Loading Screener.in industry directory..."):
            try:
                ind_list = client.fetch_market_industries()
            except Exception as exc:
                ind_list = []
                st.warning(f"Could not fetch Screener industry list: {exc}")

        if ind_list:
            ind_df = pd.DataFrame(ind_list)
            ic1, ic2 = st.columns([2.2, 1.3])
            ind_q = ic1.text_input("Search Industry", placeholder="e.g. Electronics, Defence, Construction, Chemicals...")
            ind_sort = ic2.selectbox(
                "Sort Industries By",
                ["Sales Growth %", "Wtd Avg ROCE %", "Median 1Y Ret %", "OPM %", "Companies"],
            )
            ind_view = ind_df.copy()
            if ind_q.strip():
                ind_view = ind_view[ind_view["Industry"].str.lower().str.contains(ind_q.strip().lower(), na=False)]
            ind_view = ind_view.sort_values(ind_sort, ascending=False, na_position="last").reset_index(drop=True)

            disp_ind_cols = [
                "Industry", "Companies", "Sales Growth %", "OPM %",
                "Wtd Avg ROCE %", "Median 1Y Ret %", "Median P/E",
                "Median MCap (₹ Cr)", "Total MCap (₹ Cr)", "Screener URL",
            ]
            st.caption("Click any industry row below to inspect all listed companies & SMEs inside that industry.")
            ind_event = st.dataframe(
                ind_view[disp_ind_cols],
                width="stretch",
                height=min(420, 42 + max(len(ind_view), 1) * 35),
                hide_index=True,
                key="industry_table_select",
                on_select="rerun",
                selection_mode="single-row",
                column_config={
                    "Industry": st.column_config.TextColumn("Industry", width=210),
                    "Companies": st.column_config.NumberColumn("Firms", width=64),
                    "Sales Growth %": st.column_config.NumberColumn("Sales Gr %", width=88, format="%.1f%%"),
                    "OPM %": st.column_config.NumberColumn("OPM %", width=68, format="%.1f%%"),
                    "Wtd Avg ROCE %": st.column_config.NumberColumn("ROCE %", width=76, format="%.1f%%"),
                    "Median 1Y Ret %": st.column_config.NumberColumn("1Y Ret %", width=80, format="%.1f%%"),
                    "Median P/E": st.column_config.NumberColumn("Med P/E", width=72, format="%.1f"),
                    "Median MCap (₹ Cr)": st.column_config.NumberColumn("Med MCap", width=88, format="₹%,.0f"),
                    "Total MCap (₹ Cr)": st.column_config.NumberColumn("Tot MCap", width=96, format="₹%,.0f"),
                    "Screener URL": st.column_config.LinkColumn("Screener", width=68, display_text="Open ↗"),
                },
            )

            # Industry Tailwind Chart
            plot_ind = ind_view.dropna(subset=["Sales Growth %", "Wtd Avg ROCE %"]).head(50)
            if not plot_ind.empty:
                fig_ind = px.scatter(
                    plot_ind,
                    x="Sales Growth %",
                    y="Wtd Avg ROCE %",
                    size="Companies",
                    color="Median 1Y Ret %",
                    color_continuous_scale="Teal",
                    hover_name="Industry",
                    text="Industry",
                    title="Industry Tailwind Map (Top-Right = High Sales Growth + High ROCE)",
                    height=400,
                    template="plotly_white",
                )
                fig_ind.update_traces(textposition="top center", textfont_size=9)
                st.plotly_chart(fig_ind, width="stretch", key="ind_tailwind_chart")

            # Drill into clicked Industry
            ind_sel = ind_event.selection.rows if ind_event and hasattr(ind_event, "selection") else []
            if ind_sel:
                picked_ind = ind_view.iloc[ind_sel[0]]
                st.markdown(f"#### Companies in **{picked_ind['Industry']}**")
                sme_map = {u.symbol: u.exchange_board for u in universe}
                with st.spinner(f"Fetching companies in {picked_ind['Industry']}..."):
                    ind_cos = client.fetch_industry_companies(picked_ind["path"])

                only_sme = st.checkbox("Show SME Board Stocks Only (NSE-SME / BSE-SME)", value=False, key="ind_only_sme")
                co_rows = []
                for c in ind_cos:
                    board_tag = sme_map.get(c.symbol, "Mainboard")
                    if only_sme and board_tag == "Mainboard":
                        continue
                    co_rows.append(
                        {
                            "Symbol": c.symbol,
                            "Company": c.name,
                            "Board": board_tag,
                            "CMP (₹)": c.cmp,
                            "MCap (₹ Cr)": c.market_cap_cr,
                            "P/E": c.pe,
                            "ROCE %": c.roce_pct,
                            "Qtr Sales Var %": c.qtr_sales_var_pct,
                            "Qtr Profit Var %": c.qtr_profit_var_pct,
                            "Screener": f"{BASE_URL}{c.url_path}",
                            "_url_path": c.url_path,
                        }
                    )
                co_df = pd.DataFrame(co_rows)
                if co_df.empty:
                    st.info("No SME stocks found in this industry (uncheck 'SME Board Stocks Only' to see all mainboard & small-cap peers).")
                else:
                    co_df = co_df.sort_values("ROCE %", ascending=False, na_position="last").reset_index(drop=True)
                    st.caption("Click any company row below to open its full Screener dossier.")
                    co_event = st.dataframe(
                        co_df.drop(columns=["_url_path"]),
                        width="stretch",
                        height=min(400, 42 + max(len(co_df), 1) * 35),
                        hide_index=True,
                        key="ind_company_select",
                        on_select="rerun",
                        selection_mode="single-row",
                        column_config={
                            "Symbol": st.column_config.TextColumn("Symbol", pinned=True, width="small"),
                            "Company": st.column_config.TextColumn("Company", pinned=True, width="medium"),
                            "Screener": st.column_config.LinkColumn("Screener", display_text="Open ↗"),
                        },
                    )
                    co_sel = co_event.selection.rows if co_event and hasattr(co_event, "selection") else []
                    if co_sel:
                        c_row = co_df.iloc[co_sel[0]]
                        c_sym = c_row["Symbol"]
                        if c_sym not in st.session_state["scanned_bundles"]:
                            u_obj = UniverseStock(
                                screener_id="",
                                symbol=c_sym,
                                name=c_row["Company"],
                                url_path=c_row["_url_path"],
                                exchange_board=c_row["Board"],
                            )
                            with st.spinner(f"Loading Screener dossier for {c_row['Company']}..."):
                                st.session_state["scanned_bundles"][c_sym] = scan_single_company(client, u_obj)
                        render_screener_dossier(
                            client=client,
                            bundle=st.session_state["scanned_bundles"][c_sym],
                            funda_weight=funda_weight,
                            watchlist_store=watchlist_store,
                            key_prefix="ind_dos",
                        )

        if not all_df.empty:
            st.markdown("---")
            st.markdown("#### Your Deep-Audited SMEs Grouped by Sector & Industry")
            sec_agg = (
                all_df.groupby(["Sector", "Industry"], as_index=False)
                .agg(
                    SMEs=("Symbol", "count"),
                    Avg_Score=("Techno-Funda", "mean"),
                    Avg_ROCE=("ROCE %", "mean"),
                    Avg_PAT_Gr=("PAT Gr %", "mean"),
                    Total_MCap=("MCap (₹ Cr)", "sum"),
                )
                .sort_values("Avg_Score", ascending=False)
                .round(1)
            )
            st.dataframe(
                sec_agg,
                width="stretch",
                height=min(360, 42 + max(len(sec_agg), 1) * 35),
                hide_index=True,
                key="audited_sector_agg",
            )

    # ---------------- TAB 3: MATRIX ----------------
    with tab_matrix:
        if all_df.empty:
            st.info("Run a deep audit first to visualize the Fundamental vs Technical quadrant.")
        else:
            plot_df = all_df.copy()
            plot_df["PlotSize"] = plot_df["MCap (₹ Cr)"].fillna(50.0).clip(lower=20.0)
            fig_mat = px.scatter(
                plot_df,
                x="Funda Score",
                y="Tech Score",
                size="PlotSize",
                color="Setup",
                hover_name="Company",
                text="Symbol",
                title="Fundamental vs Technical Matrix (Top-Right = Strong Business + Strong Chart)",
                height=520,
                template="plotly_white",
            )
            fig_mat.update_traces(textposition="top center", textfont_size=10)
            fig_mat.add_vline(x=60, line_dash="dash", line_color="#94A3B8")
            fig_mat.add_hline(y=60, line_dash="dash", line_color="#94A3B8")
            fig_mat.update_xaxes(range=[0, 102])
            fig_mat.update_yaxes(range=[0, 102])
            st.plotly_chart(fig_mat, width="stretch")

    # ---------------- TAB 4: DEEP-DIVE ANALYZER ----------------
    with tab_deep:
        s1, s2 = st.columns([2.5, 1])
        search_q = s1.text_input("Search any company directly on Screener.in", placeholder="Type name or symbol e.g. AIMTRON, MONOLITH...")
        if s2.button("Search Screener", width="stretch") and search_q.strip():
            st.session_state["custom_search_results"] = client.search_companies(search_q)

        if st.session_state["custom_search_results"]:
            opts = st.session_state["custom_search_results"]
            chosen = st.selectbox("Results", opts, format_func=lambda x: f"{x['name']} ({x['url']})")
            if st.button("Analyze Selected", type="primary"):
                sym = chosen["url"].strip("/").split("/")[1]
                u_item = UniverseStock(screener_id=str(chosen["id"]), symbol=sym, name=chosen["name"], url_path=chosen["url"], exchange_board="Screener")
                with st.spinner(f"Fetching {chosen['name']}..."):
                    b = scan_single_company(client, u_item)
                    st.session_state["scanned_bundles"][b.symbol] = b
                    st.session_state["selected_symbol"] = b.symbol
                    bundles = st.session_state["scanned_bundles"]

        if not bundles:
            st.info("Click any row in **All SMEs** or search above to open a full Screener-style dossier.")
        else:
            sym_list = sorted(bundles.keys())
            default_idx = sym_list.index(st.session_state["selected_symbol"]) if st.session_state.get("selected_symbol") in sym_list else 0
            active_sym = st.selectbox("Company", sym_list, index=default_idx)
            st.session_state["selected_symbol"] = active_sym
            render_screener_dossier(
                client=client,
                bundle=bundles[active_sym],
                funda_weight=funda_weight,
                watchlist_store=watchlist_store,
                key_prefix="deep_dos",
            )

    # ---------------- TAB 5: WATCHLIST ----------------
    with tab_wl:
        wl_items = watchlist_store.load()
        if not wl_items:
            st.info("No bookmarked SMEs yet. Save companies from the Leaderboard tab.")
        else:
            for idx, entry in enumerate(wl_items):
                sym = entry["symbol"]
                with st.container(border=True):
                    c1, c2, c3 = st.columns([3, 2, 1])
                    c1.markdown(f"**{entry.get('name', sym)}** (`{sym}`) · Added {entry.get('added_at', '')}")
                    new_note = c2.text_input("Note", value=entry.get("note", ""), key=f"wl_note_{sym}_{idx}", label_visibility="collapsed")
                    if new_note != entry.get("note", ""):
                        entry["note"] = new_note
                        watchlist_store.upsert(entry)
                    if c3.button("Remove", key=f"wl_rem_{sym}_{idx}", width="stretch"):
                        watchlist_store.remove(sym)
                        st.rerun()
