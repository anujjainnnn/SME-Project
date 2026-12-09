"""Streamlit UI for the SME Techno-Funda Stock Scanner (powered by Screener.in)."""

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

st.set_page_config(
    page_title="SME Techno-Funda Scanner | Screener.in",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling for metrics and flag pills
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    .flag-green {
        background: rgba(16, 185, 129, 0.12);
        border-left: 3px solid #10b981;
        padding: 0.45rem 0.7rem;
        margin-bottom: 0.35rem;
        border-radius: 0.35rem;
        font-size: 0.9rem;
    }
    .flag-red {
        background: rgba(239, 68, 68, 0.12);
        border-left: 3px solid #ef4444;
        padding: 0.45rem 0.7rem;
        margin-bottom: 0.35rem;
        border-radius: 0.35rem;
        font-size: 0.9rem;
    }
    .score-card {
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 0.6rem;
        padding: 0.85rem 1rem;
        background: rgba(15, 23, 42, 0.03);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_client() -> ScreenerClient:
    return ScreenerClient(cache_path="data/sme_cache.db", min_request_interval_sec=0.35)


@st.cache_resource
def get_watchlist() -> WatchlistStore:
    return WatchlistStore(path="data/watchlist.json")


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "universe": [],
        "universe_label": "",
        "scanned_bundles": {},  # symbol -> CompanyFullData
        "selected_symbol": None,
        "custom_search_results": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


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
        if u.market_cap_cr is not None:
            if u.market_cap_cr < min_mcap or u.market_cap_cr > max_mcap:
                continue
        if min_roce > -100 and (u.roce_pct is None or u.roce_pct < min_roce):
            continue
        if max_pe < 500 and u.pe is not None and (u.pe <= 0 or u.pe > max_pe):
            continue
        filtered.append(u)

    def _sort_key(item: UniverseStock) -> float:
        if sort_by == "ROCE % (High → Low)":
            return item.roce_pct if item.roce_pct is not None else -9999.0
        if sort_by == "Qtr Profit Var % (High → Low)":
            return item.qtr_profit_var_pct if item.qtr_profit_var_pct is not None else -9999.0
        if sort_by == "Qtr Sales Var % (High → Low)":
            return item.qtr_sales_var_pct if item.qtr_sales_var_pct is not None else -9999.0
        if sort_by == "Market Cap (High → Low)":
            return item.market_cap_cr if item.market_cap_cr is not None else -9999.0
        return 0.0

    if sort_by != "Screener Default Order":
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
        specs=[
            [{"secondary_y": False}],
            [{"secondary_y": True}],
            [{"secondary_y": False}],
        ],
        subplot_titles=(
            f"{bundle.name} ({bundle.symbol}) — Price & DMAs",
            "Volume & Delivery %",
            "RSI (14)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["price"],
            name="Price",
            line=dict(color="#2563eb", width=2),
        ),
        row=1,
        col=1,
    )
    if df["dema20"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["dema20"],
                name="20 DEMA",
                line=dict(color="#10b981", width=1.6),
            ),
            row=1,
            col=1,
        )
    if df["dema200"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["dema200"],
                name="200 DEMA",
                line=dict(color="#8b5cf6", width=1.6, dash="dash"),
            ),
            row=1,
            col=1,
        )
    if df["dma50"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["dma50"],
                name="50 DMA",
                line=dict(color="#f59e0b", width=1.2, dash="dot"),
            ),
            row=1,
            col=1,
        )
    if df["dma200"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["dma200"],
                name="200 DMA",
                line=dict(color="#ef4444", width=1.2, dash="dot"),
            ),
            row=1,
            col=1,
        )
    if bundle.technical.ath_high:
        fig.add_hline(
            y=bundle.technical.ath_high,
            line_dash="dot",
            line_color="rgba(100,116,139,0.5)",
            annotation_text=f"ATH ₹{bundle.technical.ath_high}",
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["volume"],
            name="Volume",
            marker_color="rgba(59, 130, 246, 0.55)",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    if df["delivery_pct"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["delivery_pct"],
                name="Delivery %",
                line=dict(color="#10b981", width=1.6),
            ),
            row=2,
            col=1,
            secondary_y=True,
        )
        fig.update_yaxes(title_text="Deliv %", range=[0, 105], row=2, col=1, secondary_y=True)

    if df["rsi_14"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["rsi_14"],
                name="RSI (14)",
                line=dict(color="#8b5cf6", width=1.8),
            ),
            row=3,
            col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(239,68,68,0.5)", row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="rgba(16,185,129,0.5)", row=3, col=1)

    fig.update_layout(
        height=620,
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

    # Chart 1: Annual Sales, Net Profit, OPM %
    with col1:
        pl_cols = pl.get("columns", [])
        sales_row = next((r for r in pl.get("rows", []) if r["label"].lower().startswith("sales") and "growth" not in r["label"].lower()), None)
        pat_row = next((r for r in pl.get("rows", []) if r["label"].lower().startswith("net profit")), None)
        opm_row = next((r for r in pl.get("rows", []) if r["label"].lower().startswith("opm")), None)
        if pl_cols and sales_row and pat_row:
            fig_pl = make_subplots(specs=[[{"secondary_y": True}]])
            fig_pl.add_trace(
                go.Bar(x=pl_cols, y=sales_row["values"], name="Sales (₹ Cr)", marker_color="#3b82f6"),
                secondary_y=False,
            )
            fig_pl.add_trace(
                go.Bar(x=pl_cols, y=pat_row["values"], name="Net Profit (₹ Cr)", marker_color="#10b981"),
                secondary_y=False,
            )
            if opm_row:
                fig_pl.add_trace(
                    go.Scatter(x=pl_cols, y=opm_row["values"], name="OPM %", line=dict(color="#f59e0b", width=2.5)),
                    secondary_y=True,
                )
            fig_pl.update_layout(
                title="Revenue, Net Profit & OPM % Trend",
                barmode="group",
                height=340,
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig_pl, width="stretch")

    # Chart 2: Operating Cash Flow vs Free Cash Flow & Working Capital Days
    with col2:
        cf_cols = cf.get("columns", [])
        cfo_row = next((r for r in cf.get("rows", []) if r["label"].lower().startswith("cash from operating")), None)
        fcf_row = next((r for r in cf.get("rows", []) if r["label"].lower().startswith("free cash flow")), None)
        if cf_cols and cfo_row:
            fig_cf = go.Figure()
            fig_cf.add_trace(
                go.Bar(x=cf_cols, y=cfo_row["values"], name="Operating Cash Flow (₹ Cr)", marker_color="#0ea5e9")
            )
            if fcf_row:
                fig_cf.add_trace(
                    go.Bar(x=cf_cols, y=fcf_row["values"], name="Free Cash Flow (₹ Cr)", marker_color="#8b5cf6")
                )
            fig_cf.update_layout(
                title="Cash Flow Health (CFO vs FCF)",
                barmode="group",
                height=340,
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig_cf, width="stretch")

    # Chart 3: Debtor Days & Working Capital Days
    rat_cols = rat.get("columns", [])
    deb_row = next((r for r in rat.get("rows", []) if r["label"].lower().startswith("debtor days")), None)
    wc_row = next((r for r in rat.get("rows", []) if r["label"].lower().startswith("working capital")), None)
    if rat_cols and (deb_row or wc_row):
        fig_wc = go.Figure()
        if deb_row:
            fig_wc.add_trace(go.Scatter(x=rat_cols, y=deb_row["values"], mode="lines+markers", name="Debtor Days"))
        if wc_row:
            fig_wc.add_trace(go.Scatter(x=rat_cols, y=wc_row["values"], mode="lines+markers", name="Working Capital Days"))
        fig_wc.update_layout(
            title="Working Capital Efficiency (Lower & Stable is Better)",
            height=290,
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="h", y=-0.25),
        )
        st.plotly_chart(fig_wc, width="stretch")


def render_sidebar(client: ScreenerClient) -> tuple[StrategyPreset, float, bool]:
    st.sidebar.title("🔍 SME Scanner Controls")

    # 1. Universe Loader
    with st.sidebar.expander("1. Universe & Screener.in Source", expanded=True):
        source = st.selectbox(
            "SME Universe Source",
            [
                "NSE SME Emerge",
                "BSE SME",
                "Both (NSE Emerge + BSE SME)",
                "Custom Screener.in URL",
                "Upload Screener CSV",
            ],
        )
        custom_url = ""
        uploaded_csv = None
        if source == "Custom Screener.in URL":
            custom_url = st.text_input(
                "Screener.in Screen URL",
                placeholder="https://www.screener.in/screens/178/growth-stocks/",
            )
        elif source == "Upload Screener CSV":
            uploaded_csv = st.file_uploader("Upload Screener Export CSV", type=["csv"])

        force_refresh_uni = st.checkbox("Bypass universe cache", value=False)
        if st.button("Load SME Universe", width="stretch"):
            if source == "Upload Screener CSV":
                if not uploaded_csv:
                    st.warning("Please upload a Screener.in CSV file first.")
                else:
                    uni = client.parse_uploaded_csv(uploaded_csv)
                    st.session_state["universe"] = uni
                    st.session_state["universe_label"] = f"CSV Upload ({len(uni)})"
                    st.success(f"Loaded {len(uni)} companies from CSV.")
            elif source == "Custom Screener.in URL" and not custom_url.strip():
                st.warning("Enter a valid Screener.in screen URL.")
            else:
                prog = st.progress(0.0, text="Fetching Screener universe...")
                try:
                    uni = client.fetch_universe(
                        source=source,
                        custom_screen_url=custom_url,
                        force_refresh=force_refresh_uni,
                        progress_cb=lambda frac, msg: prog.progress(min(1.0, frac), text=msg),
                    )
                    prog.empty()
                    st.session_state["universe"] = uni
                    st.session_state["universe_label"] = f"{source} ({len(uni)})"
                    st.success(f"Loaded {len(uni)} SME companies.")
                except Exception as exc:
                    prog.empty()
                    st.error(f"Failed to load universe: {exc}")

    # 2. Stage-1 Pre-filter & Deep Scan
    universe: list[UniverseStock] = st.session_state["universe"]
    with st.sidebar.expander("2. Stage-1 Pre-Filter & Deep Scan", expanded=True):
        st.caption(
            f"Loaded: **{st.session_state['universe_label'] or 'None yet'}**"
        )
        col_m1, col_m2 = st.columns(2)
        pre_min_mcap = col_m1.number_input("Pre Min MCap (Cr)", min_value=0.0, value=25.0, step=25.0)
        pre_max_mcap = col_m2.number_input("Pre Max MCap (Cr)", min_value=50.0, value=5000.0, step=100.0)
        col_r1, col_r2 = st.columns(2)
        pre_min_roce = col_r1.number_input("Pre Min ROCE %", min_value=-100.0, value=10.0, step=2.0)
        pre_max_pe = col_r2.number_input("Pre Max P/E", min_value=5.0, value=80.0, step=5.0)

        pre_sort = st.selectbox(
            "Pre-Scan Priority Order",
            [
                "ROCE % (High → Low)",
                "Qtr Profit Var % (High → Low)",
                "Qtr Sales Var % (High → Low)",
                "Market Cap (High → Low)",
                "Screener Default Order",
            ],
        )
        max_scan = st.slider(
            "Max Companies to Deep-Scan",
            min_value=5,
            max_value=250,
            value=30,
            step=5,
            help="Deep-scan fetches full P&L, Balance Sheet, Cash Flow, Shareholding & 365D Price/Volume/Delivery%.",
        )
        force_refresh_deep = st.checkbox("Force fresh Screener fetch (ignore cache)", value=False)

        prefiltered = _prefilter_universe(
            universe, pre_min_mcap, pre_max_mcap, pre_min_roce, pre_max_pe, pre_sort
        )
        st.caption(f"Stage-1 matches: **{len(prefiltered)}** (will scan top **{min(len(prefiltered), max_scan)}**)")

        if st.button("🚀 Run Techno-Funda Deep Scan", type="primary", width="stretch"):
            if not prefiltered:
                st.warning("Load an SME universe first or relax Stage-1 pre-filters.")
            else:
                batch = prefiltered[:max_scan]
                pbar = st.progress(0.0, text="Starting deep scan...")
                bundles = dict(st.session_state["scanned_bundles"])
                errors = 0
                for idx, item in enumerate(batch, start=1):
                    pbar.progress(
                        idx / len(batch),
                        text=f"Scanning {idx}/{len(batch)}: {item.name} ({item.symbol})",
                    )
                    try:
                        b = scan_single_company(
                            client,
                            item,
                            chart_days=365,
                            force_refresh=force_refresh_deep,
                        )
                        bundles[b.symbol] = b
                    except Exception:
                        errors += 1
                pbar.empty()
                st.session_state["scanned_bundles"] = bundles
                msg = f"Deep-scanned {len(batch) - errors} companies (total in session: {len(bundles)})."
                if errors:
                    msg += f" ({errors} skipped due to fetch errors)"
                st.success(msg)

    # 3. Stage-2 Techno-Funda Filters
    st.sidebar.markdown("---")
    st.sidebar.subheader("3. Techno-Funda Strategy")
    preset_name = st.sidebar.selectbox("Strategy Preset", list(STRATEGY_PRESETS.keys()))
    base = STRATEGY_PRESETS[preset_name]
    st.sidebar.caption(base.description)

    funda_weight = st.sidebar.slider(
        "Fundamental vs Technical Weight",
        min_value=0.0,
        max_value=1.0,
        value=float(base.funda_weight),
        step=0.05,
        help="0.0 = 100% Technical, 1.0 = 100% Fundamental",
    )

    with st.sidebar.expander("Fundamental Filters", expanded=False):
        min_mcap = st.number_input("Min Market Cap (₹ Cr)", 0.0, 50000.0, float(base.min_market_cap_cr), 25.0)
        max_mcap = st.number_input("Max Market Cap (₹ Cr)", 50.0, 50000.0, float(base.max_market_cap_cr), 100.0)
        min_roce = st.slider("Min ROCE %", -20.0, 50.0, float(base.min_roce_pct), 1.0)
        min_roe = st.slider("Min ROE %", -20.0, 50.0, float(base.min_roe_pct), 1.0)
        max_pe = st.slider("Max P/E (500 = off)", 5.0, 500.0, float(base.max_pe), 5.0)
        max_de = st.slider("Max Debt/Equity (20 = off)", 0.0, 20.0, float(base.max_debt_to_equity), 0.1)
        min_sales_gr = st.slider("Min Sales Growth %", -50.0, 100.0, float(base.min_sales_growth_pct), 2.0)
        min_pat_gr = st.slider("Min PAT Growth %", -50.0, 100.0, float(base.min_profit_growth_pct), 2.0)
        min_prom = st.slider("Min Promoter Holding %", 0.0, 80.0, float(base.min_promoter_pct), 5.0)
        min_cfo_pat = st.slider("Min CFO / PAT (-10 = off)", -2.0, 2.0, float(base.min_cfo_to_pat), 0.1)
        max_red = st.slider("Max SME Red Flags", 0, 10, int(base.max_red_flags), 1)

    with st.sidebar.expander("Technical & Liquidity Filters", expanded=True):
        req_dema20 = st.checkbox("Price > 20 DEMA", value=base.require_above_dema20)
        req_dema200_avail = st.checkbox(
            "Price > 200 DEMA (if >=200D data exists)",
            value=base.require_above_dema200_if_avail,
        )
        req_50 = st.checkbox("Price > 50 DMA", value=base.require_above_dma50)
        req_200 = st.checkbox("Price > 200 DMA", value=base.require_above_dma200)
        req_50_200 = st.checkbox("50 DMA > 200 DMA (Golden Stack)", value=base.require_50_gt_200)
        rsi_range = st.slider("RSI (14) Range", 0.0, 100.0, (float(base.rsi_min), float(base.rsi_max)), 1.0)
        max_high_dist = st.slider(
            "Max % Down from High (100 = off)",
            5.0,
            100.0,
            float(base.max_dist_from_high_pct),
            5.0,
        )
        high_ref_opts = ["52W or ATH", "52W High Only", "ATH Only"]
        high_ref_mode = st.selectbox(
            "High Reference",
            high_ref_opts,
            index=high_ref_opts.index(base.high_reference_mode)
            if base.high_reference_mode in high_ref_opts
            else 0,
        )
        min_turnover = st.slider(
            "Min Avg 20D Turnover (₹ Lakhs)",
            0.0,
            200.0,
            float(base.min_avg_turnover_lakhs),
            5.0,
        )
        min_deliv = st.slider("Min Avg 20D Delivery %", 0.0, 90.0, float(base.min_delivery_20d_pct), 5.0)

    min_tf_score = st.sidebar.slider(
        "Min Techno-Funda Score",
        0.0,
        95.0,
        float(base.min_techno_funda_score),
        5.0,
    )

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
        require_above_dma50=req_50,
        require_above_dma200=req_200,
        require_50_gt_200=req_50_200,
        rsi_min=rsi_range[0],
        rsi_max=rsi_range[1],
        max_dist_from_high_pct=max_high_dist,
        high_reference_mode=high_ref_mode,
        min_avg_turnover_lakhs=min_turnover,
        min_delivery_20d_pct=min_deliv,
        min_techno_funda_score=min_tf_score,
    )

    with st.sidebar.expander("Cache Status", expanded=False):
        stats = client.cache.stats()
        st.caption(
            f"Universes: {stats.get('universe', 0)} | "
            f"Companies: {stats.get('company', 0)} | "
            f"Charts: {stats.get('chart', 0)}"
        )
        if st.button("Clear Local Cache", width="stretch"):
            client.cache.clear_all()
            st.success("Cache cleared.")

    return custom_preset, funda_weight, force_refresh_deep


def main() -> None:
    init_session_state()
    client = get_client()
    watchlist_store = get_watchlist()

    st.title("📊 Indian SME Techno-Funda Stock Scanner")
    st.caption(
        "Powered by **Screener.in** — combining SME Fundamental Quality, Cash-Flow & Red-Flag Audits with DMA, RSI, Volume & Delivery Accumulation."
    )

    preset, funda_weight, force_refresh_deep = render_sidebar(client)

    bundles: dict[str, CompanyFullData] = st.session_state["scanned_bundles"]
    all_df = build_scan_dataframe(list(bundles.values()), funda_weight=funda_weight)
    filtered_df = apply_scanner_filters(all_df, preset)

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Universe Loaded", len(st.session_state["universe"]))
    k2.metric("Deep-Scanned", len(all_df))
    k3.metric("Passed Filters", len(filtered_df))
    zero_rf = int((filtered_df["Red Flags"] == 0).sum()) if not filtered_df.empty else 0
    k4.metric("Zero Red-Flag Picks", zero_rf)
    if not filtered_df.empty:
        top_row = filtered_df.iloc[0]
        k5.metric("Top Ranked SME", f"{top_row['Symbol']} ({top_row['Techno-Funda']})")
    else:
        k5.metric("Top Ranked SME", "—")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🏆 Scanner Leaderboard",
            "🎯 Techno-Funda Matrix",
            "🔬 Deep-Dive Analyzer",
            "⭐ Watchlist & Notes",
        ]
    )

    # ---------------- TAB 1: LEADERBOARD ----------------
    with tab1:
        if all_df.empty:
            st.info(
                "👈 Start in the sidebar: click **Load SME Universe** (e.g., NSE SME Emerge or BSE SME), then click **Run Techno-Funda Deep Scan**. Or jump straight to the **Deep-Dive Analyzer** tab to inspect any single SME company!"
            )
        else:
            f_col1, f_col2, f_col3 = st.columns([2, 1.5, 1.5])
            q_text = f_col1.text_input("Filter by Name / Symbol / Sector", placeholder="e.g. Electronics, AIMTRON...")
            sectors = sorted([s for s in filtered_df["Sector"].unique() if s and s != "-"]) if not filtered_df.empty else []
            sel_sectors = f_col2.multiselect("Sector", sectors)
            setups = sorted(filtered_df["Setup"].unique().tolist()) if not filtered_df.empty else []
            sel_setups = f_col3.multiselect("Technical Setup", setups)

            view_df = filtered_df.copy()
            if q_text.strip() and not view_df.empty:
                ql = q_text.strip().lower()
                view_df = view_df[
                    view_df["Symbol"].str.lower().str.contains(ql, na=False)
                    | view_df["Company"].str.lower().str.contains(ql, na=False)
                    | view_df["Sector"].str.lower().str.contains(ql, na=False)
                ]
            if sel_sectors and not view_df.empty:
                view_df = view_df[view_df["Sector"].isin(sel_sectors)]
            if sel_setups and not view_df.empty:
                view_df = view_df[view_df["Setup"].isin(sel_setups)]

            if view_df.empty:
                st.warning(
                    "No scanned SMEs matched your active Stage-2 filters. Try selecting **Explore All (No Hard Filters)** in the sidebar or relaxing a slider."
                )
            else:
                display_cols = [
                    "Symbol",
                    "Company",
                    "Board",
                    "Sector",
                    "Techno-Funda",
                    "Grade",
                    "Funda Score",
                    "Tech Score",
                    "Setup",
                    "CMP (₹)",
                    "MCap (₹ Cr)",
                    "P/E",
                    "PEG",
                    "ROCE %",
                    "Sales Gr %",
                    "PAT Gr %",
                    "D/E",
                    "CFO/PAT",
                    "Promoter %",
                    "RSI (14)",
                    "vs 20DEMA %",
                    "vs 200DEMA %",
                    "From 52W High %",
                    "From ATH %",
                    "ATH (₹)",
                    "Deliv 20D %",
                    "Turnover 20D (₹L)",
                    "Red Flags",
                    "Screener URL",
                ]
                st.dataframe(
                    view_df[display_cols],
                    width="stretch",
                    height=480,
                    hide_index=True,
                    column_config={
                        "Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗"),
                        "Techno-Funda": st.column_config.ProgressColumn(
                            "Techno-Funda", min_value=0, max_value=100, format="%.1f"
                        ),
                        "Funda Score": st.column_config.NumberColumn(format="%.1f"),
                        "Tech Score": st.column_config.NumberColumn(format="%.1f"),
                    },
                )

                ex1, ex2, ex3 = st.columns([1, 1, 2])
                ex1.download_button(
                    "⬇️ Download CSV",
                    data=view_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"sme_scan_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    width="stretch",
                )
                ex2.download_button(
                    "⬇️ Download Excel",
                    data=_to_excel_bytes(view_df),
                    file_name=f"sme_scan_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                )
                with ex3:
                    pick_sym = st.selectbox(
                        "Inspect or Bookmark Stock",
                        view_df["Symbol"].tolist(),
                        label_visibility="collapsed",
                    )
                    b1, b2 = st.columns(2)
                    if b1.button("🔬 Open in Deep-Dive", width="stretch"):
                        st.session_state["selected_symbol"] = pick_sym
                        st.toast(f"Selected {pick_sym} in the Deep-Dive Analyzer tab.")
                    if b2.button("⭐ Add to Watchlist", width="stretch"):
                        row_d = view_df[view_df["Symbol"] == pick_sym].iloc[0].to_dict()
                        watchlist_store.upsert(
                            {
                                "symbol": pick_sym,
                                "name": row_d["Company"],
                                "url_path": bundles[pick_sym].url_path,
                                "board": row_d["Board"],
                                "added_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                                "note": "",
                            }
                        )
                        st.toast(f"Added {pick_sym} to Watchlist.")

    # ---------------- TAB 2: TECHNO-FUNDA MATRIX ----------------
    with tab2:
        if all_df.empty:
            st.info("Run a deep scan first to visualize the Techno-Funda Quadrant Matrix.")
        else:
            scope = st.radio(
                "Plot Scope",
                ["Filtered Matches", "All Deep-Scanned SMEs"],
                horizontal=True,
            )
            plot_df = filtered_df if scope == "Filtered Matches" else all_df
            if plot_df.empty:
                st.warning("No stocks in the current plot scope.")
            else:
                plot_df = plot_df.copy()
                plot_df["PlotSize"] = plot_df["MCap (₹ Cr)"].fillna(50.0).clip(lower=20.0)
                fig_mat = px.scatter(
                    plot_df,
                    x="Funda Score",
                    y="Tech Score",
                    size="PlotSize",
                    color="Setup",
                    hover_name="Company",
                    text="Symbol",
                    hover_data={
                        "Techno-Funda": ":.1f",
                        "CMP (₹)": True,
                        "MCap (₹ Cr)": ":.0f",
                        "ROCE %": ":.1f",
                        "RSI (14)": ":.1f",
                        "Red Flags": True,
                        "PlotSize": False,
                    },
                    title="Techno-Funda Sweet Spot Matrix (Top-Right = Strong Fundamentals + Strong Chart)",
                    height=560,
                )
                fig_mat.update_traces(textposition="top center", textfont_size=10)
                fig_mat.add_vline(x=60, line_dash="dash", line_color="rgba(148,163,184,0.6)")
                fig_mat.add_hline(y=60, line_dash="dash", line_color="rgba(148,163,184,0.6)")
                fig_mat.update_xaxes(range=[0, 102])
                fig_mat.update_yaxes(range=[0, 102])
                st.plotly_chart(fig_mat, width="stretch")

                sec_df = (
                    plot_df[plot_df["Sector"] != "-"]
                    .groupby("Sector", as_index=False)
                    .agg(
                        Count=("Symbol", "count"),
                        Avg_Score=("Techno-Funda", "mean"),
                    )
                    .sort_values("Avg_Score", ascending=False)
                    .head(15)
                )
                if not sec_df.empty:
                    fig_sec = px.bar(
                        sec_df,
                        x="Sector",
                        y="Avg_Score",
                        text="Count",
                        color="Avg_Score",
                        color_continuous_scale="Viridis",
                        title="Top Sectors by Average Techno-Funda Score (Label = Stock Count)",
                        height=360,
                    )
                    st.plotly_chart(fig_sec, width="stretch")

    # ---------------- TAB 3: DEEP-DIVE ANALYZER ----------------
    with tab3:
        st.subheader("Single-Company Techno-Funda Deep Dive")
        s_col1, s_col2 = st.columns([2, 1])
        with s_col1:
            search_q = st.text_input(
                "Search any company directly on Screener.in",
                placeholder="Type company name or symbol (e.g. AIMTRON, MONOLITH, E2ERAIL)...",
            )
        with s_col2:
            if st.button("🔎 Search Screener.in", width="stretch") and search_q.strip():
                try:
                    st.session_state["custom_search_results"] = client.search_companies(search_q)
                except Exception as exc:
                    st.error(f"Search failed: {exc}")

        if st.session_state["custom_search_results"]:
            opts = st.session_state["custom_search_results"]
            chosen = st.selectbox(
                "Search Results",
                opts,
                format_func=lambda x: f"{x['name']} ({x['url']})",
            )
            if st.button("Analyze Selected Search Result", type="primary"):
                sym = chosen["url"].strip("/").split("/")[1]
                u_item = UniverseStock(
                    screener_id=str(chosen["id"]),
                    symbol=sym,
                    name=chosen["name"],
                    url_path=chosen["url"],
                    exchange_board="Screener-Search",
                )
                with st.spinner(f"Fetching {chosen['name']} from Screener.in..."):
                    b = scan_single_company(client, u_item, force_refresh=force_refresh_deep)
                    st.session_state["scanned_bundles"][b.symbol] = b
                    st.session_state["selected_symbol"] = b.symbol
                    bundles = st.session_state["scanned_bundles"]

        if not bundles:
            st.info("Search for any SME above or run a Deep Scan from the sidebar.")
        else:
            sym_list = sorted(bundles.keys())
            default_idx = (
                sym_list.index(st.session_state["selected_symbol"])
                if st.session_state.get("selected_symbol") in sym_list
                else 0
            )
            active_sym = st.selectbox("Select Analyzed Company", sym_list, index=default_idx)
            st.session_state["selected_symbol"] = active_sym
            b = bundles[active_sym]
            f = b.fundamental
            t = b.technical
            tf = round(f.fundamental_score * funda_weight + t.technical_score * (1 - funda_weight), 1)

            hdr1, hdr2 = st.columns([3, 1])
            with hdr1:
                st.markdown(f"### {b.name} (`{b.symbol}`)")
                st.caption(
                    f"**Board:** {b.exchange_board} ({f.exchange_tag or 'SME'}) | "
                    f"**Sector:** {f.sector or '-'} / {f.industry or '-'} | "
                    f"[Open on Screener.in ↗]({BASE_URL}{b.url_path})"
                )
            with hdr2:
                if st.button("⭐ Save to Watchlist", key=f"wl_{b.symbol}", width="stretch"):
                    watchlist_store.upsert(
                        {
                            "symbol": b.symbol,
                            "name": b.name,
                            "url_path": b.url_path,
                            "board": b.exchange_board,
                            "added_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                            "note": "",
                        }
                    )
                    st.success("Saved to Watchlist!")

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Techno-Funda", f"{tf}/100")
            m2.metric("Fundamental", f"{f.fundamental_score}/100")
            m3.metric("Technical", f"{t.technical_score}/100")
            m4.metric("CMP / MCap", f"₹{t.cmp or f.cmp or '-'} / ₹{f.market_cap_cr or '-'} Cr")
            m5.metric("ROCE / ROE", f"{f.roce_pct or '-'}% / {f.roe_pct or '-'}%")
            m6.metric("Setup", t.setup_label)

            # Sub-score Breakdown
            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown("**Fundamental Score Breakdown**")
                st.write(
                    f"- Growth: **{f.score_growth}/25** | Profitability: **{f.score_profitability}/25** | "
                    f"Cash & Balance Sheet: **{f.score_cash_balance}/30** | Governance & Val: **{f.score_governance_val}/20** | "
                    f"Red-Flag Penalty: **-{f.red_flag_penalty}**"
                )
                st.write(
                    f"- P/E: **{f.pe or '-'}** | PEG: **{f.peg or '-'}** | D/E: **{f.debt_to_equity if f.debt_to_equity is not None else '-'}** | "
                    f"CFO/PAT (3Y): **{f.cfo_to_pat_3y if f.cfo_to_pat_3y is not None else f.cfo_to_pat_latest or '-'}** | "
                    f"Promoter: **{f.promoter_holding_pct or '-'}%**"
                )
            with sc2:
                st.markdown("**Technical & Liquidity Breakdown**")
                st.write(
                    f"- Trend: **{t.score_trend}/35** | Momentum: **{t.score_momentum}/25** | "
                    f"Volume & Delivery: **{t.score_volume_delivery}/25** | Setup: **{t.score_setup}/15**"
                )
                st.write(
                    f"- RSI(14): **{t.rsi_14 or '-'}** | vs 20 DEMA: **{t.pct_above_dema20 or '-'}%** | "
                    f"vs 200 DEMA: **{t.pct_above_dema200 if t.pct_above_dema200 is not None else 'N/A (<200D)'}%** | "
                    f"From 52W High: **{t.pct_from_52w_high or '-'}%** | From ATH: **{t.pct_from_ath or '-'}%**"
                )
                st.write(
                    f"- 20 DEMA: **₹{t.dema20 or '-'}** | 200 DEMA: **{f'₹{t.dema200}' if t.dema200 is not None else 'N/A (<200D)'}** | "
                    f"52W High: **₹{t.high_52w or '-'}** | ATH: **₹{t.ath_high or '-'}** | "
                    f"20D Deliv: **{t.avg_delivery_20d_pct or '-'}%** | 20D Turnover: **₹{t.avg_turnover_20d_lakhs or '-'}L**"
                )

            # Flags & Screener Pros/Cons
            fl1, fl2 = st.columns(2)
            with fl1:
                st.markdown("**Green Flags & Technical Signals**")
                for gf in f.green_flags:
                    st.markdown(f'<div class="flag-green">✅ {gf}</div>', unsafe_allow_html=True)
                for sig in t.signals:
                    st.markdown(f'<div class="flag-green">📈 {sig}</div>', unsafe_allow_html=True)
                if not f.green_flags and not t.signals:
                    st.caption("No notable green flags triggered.")
            with fl2:
                st.markdown("**SME Red Flags & Screener Cons**")
                for rf in f.red_flags:
                    st.markdown(f'<div class="flag-red">🚩 {rf}</div>', unsafe_allow_html=True)
                for con in f.cons[:4]:
                    st.markdown(f'<div class="flag-red">⚠️ Screener: {con}</div>', unsafe_allow_html=True)
                if not f.red_flags and not f.cons:
                    st.markdown('<div class="flag-green">✅ Zero SME Red Flags detected!</div>', unsafe_allow_html=True)

            _render_price_chart(b)
            _render_financial_charts(b)

            with st.expander("📋 Raw Screener Financial Tables"):
                t_tab1, t_tab2, t_tab3, t_tab4, t_tab5, t_tab6 = st.tabs(
                    ["Quarters / Half-Yearly", "Profit & Loss", "Balance Sheet", "Cash Flow", "Ratios", "Shareholding"]
                )
                for sub_tab, key in [
                    (t_tab1, "quarters"),
                    (t_tab2, "profit-loss"),
                    (t_tab3, "balance-sheet"),
                    (t_tab4, "cash-flow"),
                    (t_tab5, "ratios"),
                    (t_tab6, "shareholding"),
                ]:
                    with sub_tab:
                        tdf = _table_dict_to_df(b.raw_tables.get(key, {}))
                        if tdf.empty:
                            st.caption("No table data available.")
                        else:
                            st.dataframe(tdf, width="stretch", hide_index=True)

    # ---------------- TAB 4: WATCHLIST ----------------
    with tab4:
        st.subheader("Saved SME Watchlist & Investment Notes")
        wl_items = watchlist_store.load()
        if not wl_items:
            st.info("Your watchlist is empty. Save companies from the Leaderboard or Deep-Dive Analyzer.")
        else:
            if st.button("🔄 Refresh All Watchlist Scores", type="primary"):
                pbar = st.progress(0.0, text="Refreshing watchlist...")
                new_bundles = dict(st.session_state["scanned_bundles"])
                for idx, entry in enumerate(wl_items, start=1):
                    pbar.progress(idx / len(wl_items), text=f"Refreshing {entry['symbol']}...")
                    u_item = UniverseStock(
                        screener_id="",
                        symbol=entry["symbol"],
                        name=entry.get("name", entry["symbol"]),
                        url_path=entry["url_path"],
                        exchange_board=entry.get("board", "SME"),
                    )
                    try:
                        b = scan_single_company(client, u_item, force_refresh=True)
                        new_bundles[b.symbol] = b
                    except Exception:
                        pass
                pbar.empty()
                st.session_state["scanned_bundles"] = new_bundles
                bundles = new_bundles
                st.success("Watchlist refreshed!")

            for idx, entry in enumerate(wl_items):
                sym = entry["symbol"]
                b = bundles.get(sym)
                with st.container(border=True):
                    c1, c2, c3 = st.columns([3, 1.5, 1])
                    with c1:
                        st.markdown(f"**{entry.get('name', sym)}** (`{sym}`) — Added {entry.get('added_at', '')}")
                        if b:
                            tf_s = round(
                                b.fundamental.fundamental_score * funda_weight
                                + b.technical.technical_score * (1 - funda_weight),
                                1,
                            )
                            st.caption(
                                f"Techno-Funda: **{tf_s}** | Funda: **{b.fundamental.fundamental_score}** | "
                                f"Tech: **{b.technical.technical_score}** | Setup: **{b.technical.setup_label}** | "
                                f"Red Flags: **{len(b.fundamental.red_flags)}**"
                            )
                    with c2:
                        new_note = st.text_input(
                            "Thesis / Entry Note",
                            value=entry.get("note", ""),
                            key=f"note_{sym}_{idx}",
                        )
                        if new_note != entry.get("note", ""):
                            entry["note"] = new_note
                            watchlist_store.upsert(entry)
                    with c3:
                        if st.button("Inspect", key=f"insp_{sym}_{idx}", width="stretch"):
                            if not b:
                                u_item = UniverseStock(
                                    screener_id="",
                                    symbol=sym,
                                    name=entry.get("name", sym),
                                    url_path=entry["url_path"],
                                    exchange_board=entry.get("board", "SME"),
                                )
                                b = scan_single_company(client, u_item)
                                st.session_state["scanned_bundles"][sym] = b
                            st.session_state["selected_symbol"] = sym
                            st.toast(f"Opened {sym} in Deep-Dive Analyzer tab.")
                        if st.button("Remove", key=f"rem_{sym}_{idx}", width="stretch"):
                            watchlist_store.remove(sym)
                            st.rerun()


if __name__ == "__main__":
    main()
