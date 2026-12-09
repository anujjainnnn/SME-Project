"""SME Discovery Scanner view — crisp editorial white UI with instant 690+ universe view."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
from sme_scanner.technical import compute_technical_dataframe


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


def _table_dict_to_df(tbl: dict[str, Any]) -> pd.DataFrame:
    cols = tbl.get("columns", [])
    rows = tbl.get("rows", [])
    if not rows:
        return pd.DataFrame()
    records = []
    for r in rows:
        vals = r.get("raw_values") or r.get("values") or []
        row_dict = {"Metric": r.get("label", "")}
        for i, col_name in enumerate(cols):
            row_dict[col_name] = vals[i] if i < len(vals) else ""
        records.append(row_dict)
    return pd.DataFrame(records)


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


def _render_price_chart(bundle: CompanyFullData) -> None:
    df = compute_technical_dataframe(bundle.chart_df_records)
    if df.empty:
        st.info("No daily price chart data returned by Screener.in for this company.")
        return

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.54, 0.24, 0.22],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}]],
        subplot_titles=(
            f"{bundle.name} ({bundle.symbol}) — Price & DEMA/DMA",
            "Volume & Delivery %",
            "RSI (14)",
        ),
    )

    fig.add_trace(go.Scatter(x=df["date"], y=df["price"], name="Price", line=dict(color="#14213D", width=2)), row=1, col=1)
    if df["dema20"].notna().any():
        fig.add_trace(go.Scatter(x=df["date"], y=df["dema20"], name="20 DEMA", line=dict(color="#0F766E", width=1.6)), row=1, col=1)
    if df["dema200"].notna().any():
        fig.add_trace(go.Scatter(x=df["date"], y=df["dema200"], name="200 DEMA", line=dict(color="#B89348", width=1.6, dash="dash")), row=1, col=1)
    if df["dma50"].notna().any():
        fig.add_trace(go.Scatter(x=df["date"], y=df["dma50"], name="50 DMA", line=dict(color="#D97706", width=1.1, dash="dot")), row=1, col=1)
    if bundle.technical.ath_high:
        fig.add_hline(y=bundle.technical.ath_high, line_dash="dot", line_color="#94A3B8", annotation_text=f"ATH ₹{bundle.technical.ath_high}", row=1, col=1)

    fig.add_trace(go.Bar(x=df["date"], y=df["volume"], name="Volume", marker_color="rgba(20, 33, 61, 0.35)"), row=2, col=1, secondary_y=False)
    if df["delivery_pct"].notna().any():
        fig.add_trace(go.Scatter(x=df["date"], y=df["delivery_pct"], name="Delivery %", line=dict(color="#0F766E", width=1.5)), row=2, col=1, secondary_y=True)
        fig.update_yaxes(title_text="Deliv %", range=[0, 105], row=2, col=1, secondary_y=True)

    if df["rsi_14"].notna().any():
        fig.add_trace(go.Scatter(x=df["date"], y=df["rsi_14"], name="RSI (14)", line=dict(color="#6D28D9", width=1.7)), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(220,38,38,0.45)", row=3, col=1)
        fig.add_hline(y=40, line_dash="dash", line_color="rgba(15,118,110,0.45)", row=3, col=1)

    fig.update_layout(
        template="plotly_white",
        height=600,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch")


def _render_financial_charts(bundle: CompanyFullData) -> None:
    pl = bundle.raw_tables.get("profit-loss", {})
    cf = bundle.raw_tables.get("cash-flow", {})
    rat = bundle.raw_tables.get("ratios", {})
    col1, col2 = st.columns(2)

    with col1:
        pl_cols = pl.get("columns", [])
        sales_row = next((r for r in pl.get("rows", []) if r["label"].lower().startswith("sales") and "growth" not in r["label"].lower()), None)
        pat_row = next((r for r in pl.get("rows", []) if r["label"].lower().startswith("net profit")), None)
        opm_row = next((r for r in pl.get("rows", []) if r["label"].lower().startswith("opm")), None)
        if pl_cols and sales_row and pat_row:
            fig_pl = make_subplots(specs=[[{"secondary_y": True}]])
            fig_pl.add_trace(go.Bar(x=pl_cols, y=sales_row["values"], name="Sales (₹ Cr)", marker_color="#14213D"), secondary_y=False)
            fig_pl.add_trace(go.Bar(x=pl_cols, y=pat_row["values"], name="Net Profit (₹ Cr)", marker_color="#0F766E"), secondary_y=False)
            if opm_row:
                fig_pl.add_trace(go.Scatter(x=pl_cols, y=opm_row["values"], name="OPM %", line=dict(color="#B89348", width=2.4)), secondary_y=True)
            fig_pl.update_layout(template="plotly_white", title="Revenue, Net Profit & OPM %", barmode="group", height=330, margin=dict(l=20, r=20, t=40, b=20), legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_pl, width="stretch")

    with col2:
        cf_cols = cf.get("columns", [])
        cfo_row = next((r for r in cf.get("rows", []) if r["label"].lower().startswith("cash from operating")), None)
        fcf_row = next((r for r in cf.get("rows", []) if r["label"].lower().startswith("free cash flow")), None)
        if cf_cols and cfo_row:
            fig_cf = go.Figure()
            fig_cf.add_trace(go.Bar(x=cf_cols, y=cfo_row["values"], name="Operating Cash Flow (₹ Cr)", marker_color="#14213D"))
            if fcf_row:
                fig_cf.add_trace(go.Bar(x=cf_cols, y=fcf_row["values"], name="Free Cash Flow (₹ Cr)", marker_color="#B89348"))
            fig_cf.update_layout(template="plotly_white", title="Operating vs Free Cash Flow", barmode="group", height=330, margin=dict(l=20, r=20, t=40, b=20), legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_cf, width="stretch")

    rat_cols = rat.get("columns", [])
    deb_row = next((r for r in rat.get("rows", []) if r["label"].lower().startswith("debtor days")), None)
    wc_row = next((r for r in rat.get("rows", []) if r["label"].lower().startswith("working capital")), None)
    if rat_cols and (deb_row or wc_row):
        fig_wc = go.Figure()
        if deb_row:
            fig_wc.add_trace(go.Scatter(x=rat_cols, y=deb_row["values"], mode="lines+markers", name="Debtor Days", line=dict(color="#14213D")))
        if wc_row:
            fig_wc.add_trace(go.Scatter(x=rat_cols, y=wc_row["values"], mode="lines+markers", name="Working Capital Days", line=dict(color="#B89348")))
        fig_wc.update_layout(template="plotly_white", title="Working Capital Efficiency (Days)", height=280, margin=dict(l=20, r=20, t=40, b=20), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig_wc, width="stretch")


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
            ["Both (NSE Emerge + BSE SME)", "NSE SME Emerge", "BSE SME", "Custom Screener.in URL", "Upload Screener CSV"],
        )
        custom_url = ""
        uploaded_csv = None
        if source == "Custom Screener.in URL":
            custom_url = st.text_input("Screener.in URL", placeholder="https://www.screener.in/screens/...")
        elif source == "Upload Screener CSV":
            uploaded_csv = st.file_uploader("Upload CSV", type=["csv"])

        if st.button("Reload Universe", width="stretch"):
            if source == "Upload Screener CSV" and uploaded_csv:
                uni = client.parse_uploaded_csv(uploaded_csv)
                st.session_state["universe"] = uni
                st.session_state["universe_label"] = f"CSV ({len(uni)})"
                _hydrate_cached_bundles(client, uni)
            elif source != "Upload Screener CSV":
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

    tab_uni, tab_lead, tab_matrix, tab_deep, tab_wl = st.tabs(
        [
            f"All SMEs ({len(universe)})",
            f"Techno-Funda Passing ({len(filtered_df)})",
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
            st.dataframe(
                u_view,
                width="stretch",
                height=460,
                hide_index=True,
                column_config={"Screener": st.column_config.LinkColumn("Screener", display_text="Open ↗")},
            )

            ua1, ua2 = st.columns([1.4, 2.6])
            if not u_view.empty:
                quick_sym = ua1.selectbox("Inspect any SME from Universe", u_view["Symbol"].tolist())
                if ua2.button("Fetch & Open in Deep-Dive", type="primary"):
                    match_u = next(x for x in universe if x.symbol == quick_sym)
                    with st.spinner(f"Fetching {match_u.name} from Screener.in..."):
                        b = scan_single_company(client, match_u)
                        st.session_state["scanned_bundles"][b.symbol] = b
                        st.session_state["selected_symbol"] = b.symbol
                        st.toast(f"Loaded {b.symbol} — switch to the Company Deep-Dive tab.")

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
                st.dataframe(
                    view_df[display_cols],
                    width="stretch",
                    height=460,
                    hide_index=True,
                    column_config={
                        "Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗"),
                        "Techno-Funda": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
                    },
                )
                ex1, ex2, ex3 = st.columns([1, 1, 2])
                ex1.download_button("Download CSV", data=view_df.to_csv(index=False).encode("utf-8"), file_name=f"sme_scan_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv", width="stretch")
                ex2.download_button("Download Excel", data=_to_excel_bytes(view_df), file_name=f"sme_scan_{datetime.now().strftime('%Y%m%d')}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
                with ex3:
                    pick_sym = st.selectbox("Select Stock", view_df["Symbol"].tolist(), label_visibility="collapsed")
                    b1, b2 = st.columns(2)
                    if b1.button("Open Deep-Dive", width="stretch"):
                        st.session_state["selected_symbol"] = pick_sym
                        st.toast(f"Selected {pick_sym} in Company Deep-Dive.")
                    if b2.button("Save Watchlist", width="stretch"):
                        row_d = view_df[view_df["Symbol"] == pick_sym].iloc[0].to_dict()
                        watchlist_store.upsert({"symbol": pick_sym, "name": row_d["Company"], "url_path": bundles[pick_sym].url_path, "board": row_d["Board"], "added_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "note": ""})
                        st.toast(f"Saved {pick_sym} to Watchlist.")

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
            st.info("Select any SME from the **All SMEs** tab or search above to open its full analysis.")
        else:
            sym_list = sorted(bundles.keys())
            default_idx = sym_list.index(st.session_state["selected_symbol"]) if st.session_state.get("selected_symbol") in sym_list else 0
            active_sym = st.selectbox("Company", sym_list, index=default_idx)
            st.session_state["selected_symbol"] = active_sym
            b = bundles[active_sym]
            f = b.fundamental
            t = b.technical
            tf = round(f.fundamental_score * funda_weight + t.technical_score * (1 - funda_weight), 1)

            st.markdown(f"### {b.name} (`{b.symbol}`)")
            st.caption(f"{b.exchange_board} · {f.sector or '-'} / {f.industry or '-'} · [Open on Screener.in ↗]({BASE_URL}{b.url_path})")

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Techno-Funda", f"{tf}/100")
            m2.metric("Fundamental", f"{f.fundamental_score}/100")
            m3.metric("Technical", f"{t.technical_score}/100")
            m4.metric("CMP / MCap", f"₹{t.cmp or f.cmp or '-'} / ₹{f.market_cap_cr or '-'} Cr")
            m5.metric("ROCE / ROE", f"{f.roce_pct or '-'}% / {f.roe_pct or '-'}%")
            m6.metric("Setup", t.setup_label)

            fl1, fl2 = st.columns(2)
            with fl1:
                st.markdown("**Strengths & Technical Signals**")
                for gf in f.green_flags:
                    st.markdown(f'<div class="flag-green">{gf}</div>', unsafe_allow_html=True)
                for sig in t.signals:
                    st.markdown(f'<div class="flag-green">{sig}</div>', unsafe_allow_html=True)
            with fl2:
                st.markdown("**SME Red Flags & Screener Cons**")
                for rf in f.red_flags:
                    st.markdown(f'<div class="flag-red">{rf}</div>', unsafe_allow_html=True)
                for con in f.cons[:4]:
                    st.markdown(f'<div class="flag-red">{con}</div>', unsafe_allow_html=True)

            _render_price_chart(b)
            _render_financial_charts(b)

            with st.expander("Raw Screener Financial Tables"):
                t_tabs = st.tabs(["Quarters", "Profit & Loss", "Balance Sheet", "Cash Flow", "Ratios", "Shareholding"])
                for sub_tab, key in zip(t_tabs, ["quarters", "profit-loss", "balance-sheet", "cash-flow", "ratios", "shareholding"]):
                    with sub_tab:
                        tdf = _table_dict_to_df(b.raw_tables.get(key, {}))
                        if tdf.empty:
                            st.caption("No data available.")
                        else:
                            st.dataframe(tdf, width="stretch", hide_index=True)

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
