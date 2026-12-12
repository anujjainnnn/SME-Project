"""Live Intraday SME Pulse & Market Breadth view (crisp editorial white UI)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sme_scanner.canslim_intraday import (
    MarketDirectionSnapshot,
    evaluate_canslim_audit,
    fetch_live_intraday_sme,
)
from sme_scanner.models import UniverseStock
from sme_scanner.scorer import (
    WatchlistStore,
    build_tradingview_watchlist_text,
    scan_single_company,
)
from sme_scanner.screener_client import ScreenerClient
from views.company_dossier import render_screener_dossier, show_clean_chart
from views.fixed_table import render_fixed_clickable_table


@st.cache_resource
def _get_screener_client(_ver: int = 3) -> ScreenerClient:
    return ScreenerClient(cache_path="data/sme_cache.db", min_request_interval_sec=0.35)


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "intraday_snapshot": None,
        "intraday_df": pd.DataFrame(),
        "pulse_audit_df": pd.DataFrame(),
        "intraday_error": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _refresh_intraday() -> None:
    try:
        snap, df = fetch_live_intraday_sme()
        st.session_state["intraday_snapshot"] = snap
        st.session_state["intraday_df"] = df
        st.session_state["intraday_error"] = ""
    except Exception as exc:
        st.session_state["intraday_error"] = str(exc)


def render() -> None:
    _init_state()
    client = _get_screener_client()

    st.markdown(
        """
        <div class="ed-eyebrow">02 &nbsp; LIVE MARKET PULSE &nbsp; ————————</div>
        <h1 class="ed-title">Intraday <em>Momentum</em> &amp; Breadth Radar</h1>
        <p class="ed-subtitle">
            Real-time NSE Emerge market breadth, intraday gainers near 52-week highs, and 7-point Screener.in checks.
        </p>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Intraday Controls")
        if st.button("Refresh Live Feed", type="primary", width="stretch"):
            with st.spinner("Fetching live NSE Emerge data..."):
                _refresh_intraday()

        min_chg = st.slider("Min Intraday Change %", -20.0, 20.0, 0.0, 0.5)
        max_from_52w = st.slider("Max % Down from 52W High", 5.0, 100.0, 25.0, 5.0)
        min_turnover = st.slider("Min Turnover (₹ Lakhs)", 0.0, 500.0, 10.0, 5.0)
        min_day_pos = st.slider("Min Day Range % (100 = Day High)", 0.0, 100.0, 50.0, 5.0)
        min_30d_ret = st.slider("Min 30D Return %", -50.0, 50.0, 0.0, 2.0)
        setup_filter = st.selectbox(
            "Intraday Setup",
            ["All Passing Filters", "52W High Zone", "Day High Breakout", "Gap-Up Hold", "Open=Low Drive", "Top Gainers (>= 3%)"],
        )
        audit_top_n = st.slider("Top Stocks for Screener Check", 5, 50, 15, 5)

    if st.session_state["intraday_snapshot"] is None and not st.session_state["intraday_error"]:
        with st.spinner("Loading live NSE Emerge intraday feed..."):
            _refresh_intraday()

    if st.session_state["intraday_error"]:
        st.error(f"Could not fetch live NSE Emerge feed: {st.session_state['intraday_error']}")
        if st.button("Retry Live Feed"):
            _refresh_intraday()
            st.rerun()
        return

    snap: MarketDirectionSnapshot = st.session_state["intraday_snapshot"]
    raw_df: pd.DataFrame = st.session_state["intraday_df"]

    filt_df = raw_df.copy()
    if not filt_df.empty:
        filt_df = filt_df[
            (filt_df["Chg %"].fillna(-999) >= min_chg)
            & (filt_df["From 52W High %"].fillna(-999) >= -abs(max_from_52w))
            & (filt_df["Turnover (₹L)"].fillna(0) >= min_turnover)
            & (filt_df["Day Range %"].fillna(0) >= min_day_pos)
            & (filt_df["30D Ret %"].fillna(-999) >= min_30d_ret)
        ]
        if setup_filter == "Top Gainers (>= 3%)":
            filt_df = filt_df[filt_df["Chg %"].fillna(-999) >= 3.0]
        elif setup_filter != "All Passing Filters":
            filt_df = filt_df[filt_df["Intraday Tag"].str.contains(setup_filter, na=False)]
        filt_df = filt_df.reset_index(drop=True)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("NIFTY SME EMERGE", f"{snap.sme_index_value:,.2f}" if snap.sme_index_value else "—", f"{snap.sme_index_pchange:+.2f}%" if snap.sme_index_pchange is not None else None)
    m2.metric("NIFTY 50", f"{snap.nifty50_value:,.2f}" if snap.nifty50_value else "—", f"{snap.nifty50_pchange:+.2f}%" if snap.nifty50_pchange is not None else None)
    m3.metric("Breadth (Adv / Dec)", f"{snap.advances} / {snap.declines}", f"Unchg: {snap.unchanged}")
    m4.metric("Market Regime", snap.regime_label)
    m5.metric("SME Turnover", f"₹{snap.total_turnover_cr:,.1f} Cr")
    m6.metric("Matches", f"{len(filt_df)} / {len(raw_df)}")

    tab1, tab2, tab3 = st.tabs(["Live Intraday Leaders", "7-Point Screener Check", "Breadth & Momentum"])

    with tab1:
        c_search, c_btn = st.columns([2.5, 1.5])
        sym_search = c_search.text_input("Filter Symbol", placeholder="e.g. TECHD, AIMTRON...")
        run_audit_clicked = c_btn.button(f"Check Top {min(len(filt_df), audit_top_n)} on Screener", type="primary", width="stretch")

        show_df = filt_df.copy()
        if sym_search.strip() and not show_df.empty:
            show_df = show_df[show_df["Symbol"].str.contains(sym_search.strip().upper(), na=False)]

        if show_df.empty:
            st.warning("No intraday SME stocks match your active filters.")
        else:
            cols_order = [
                "Symbol", "Intraday Score", "Intraday Tag", "LTP (₹)", "Chg %",
                "Gap %", "Day Range %", "Turnover (₹L)", "Volume", "52W High",
                "From 52W High %", "30D Ret %", "365D Ret %", "Screener URL",
            ]
            st.caption("Click any symbol below to open its full Screener-style dossier.")
            intra_cols_spec = [
                {"key": "Symbol", "label": "Symbol", "weight": 1.1, "fmt": "str", "align": "left"},
                {"key": "Intraday Score", "label": "Score", "weight": 0.7, "fmt": "1f", "align": "right"},
                {"key": "Intraday Tag", "label": "Setup", "weight": 1.6, "fmt": "str", "align": "left"},
                {"key": "LTP (₹)", "label": "LTP", "weight": 0.85, "fmt": "rs", "align": "right"},
                {"key": "Chg %", "label": "Today", "weight": 0.8, "fmt": "signed_pct", "align": "right"},
                {"key": "Gap %", "label": "Gap", "weight": 0.75, "fmt": "signed_pct", "align": "right"},
                {"key": "Day Range %", "label": "Day Pos", "weight": 0.75, "fmt": "pct", "align": "right"},
                {"key": "Turnover (₹L)", "label": "Turnover (₹L)", "weight": 0.95, "fmt": "1f", "align": "right"},
                {"key": "From 52W High %", "label": "52W High", "weight": 0.85, "fmt": "signed_pct", "align": "right"},
                {"key": "30D Ret %", "label": "30D Ret", "weight": 0.8, "fmt": "signed_pct", "align": "right"},
            ]
            c_sym = render_fixed_clickable_table(
                df=show_df,
                columns=intra_cols_spec,
                click_col="Symbol",
                id_col="Symbol",
                table_key="intra_fixed_tbl",
                page_size=10,
            )
            if c_sym:
                uni_ref = next((u for u in client.fetch_universe("Both (NSE Emerge + BSE SME)") if u.symbol.upper() == c_sym.upper()), None)
                u_item = uni_ref or UniverseStock(screener_id="", symbol=c_sym, name=c_sym, url_path=f"/company/{c_sym}/consolidated/", exchange_board="NSE-SME")
                with st.spinner(f"Loading Screener dossier for {c_sym}..."):
                    b = scan_single_company(client, u_item)
                render_screener_dossier(client=client, bundle=b, watchlist_store=WatchlistStore(), key_prefix="intra_dos")
            dl1, dl2 = st.columns([1, 1])
            dl1.download_button("Download Intraday CSV", data=show_df.to_csv(index=False).encode("utf-8"), file_name=f"sme_intraday_{datetime.now().strftime('%Y%m%d_%H%M')}.csv", mime="text/csv", width="stretch")
            bse_id_map = client.get_bse_scrip_id_map() if hasattr(client, "get_bse_scrip_id_map") else {}
            tv_intra_txt = build_tradingview_watchlist_text(show_df, default_board="NSE-SME", bse_id_map=bse_id_map)
            dl2.download_button(
                "Download TradingView (.txt)",
                data=tv_intra_txt.encode("utf-8"),
                file_name=f"sme_intraday_tradingview_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                disabled=not tv_intra_txt,
                key="dl_tv_intra",
                width="stretch",
            )
            if tv_intra_txt:
                with st.expander(f"Copy TradingView Watchlist ({len(show_df)} stocks)"):
                    st.code(tv_intra_txt, language=None, wrap_lines=True)

            plot_intra = show_df.head(60).copy()
            plot_intra["PlotSize"] = plot_intra["Turnover (₹L)"].fillna(10.0).clip(lower=10.0)
            fig_intra = px.scatter(
                plot_intra,
                x="From 52W High %",
                y="Chg %",
                size="PlotSize",
                color="Day Range %",
                color_continuous_scale="Teal",
                hover_name="Symbol",
                text="Symbol",
                title="Intraday Breakout Radar (Top-Right = Strong Today + Near 52W High)",
                height=420,
                template="plotly_white",
            )
            fig_intra.update_traces(textposition="top center", textfont_size=10)
            fig_intra.add_vline(x=-25, line_dash="dash", line_color="#94A3B8")
            fig_intra.add_hline(y=0, line_dash="dash", line_color="#94A3B8")
            show_clean_chart(fig_intra, key="intra_radar_chart")

        if run_audit_clicked and not filt_df.empty:
            pbar = st.progress(0.0, text="Running Screener check...")
            audit_df = evaluate_canslim_audit(
                client=client,
                intraday_rows=filt_df,
                market_snapshot=snap,
                max_stocks=audit_top_n,
                progress_cb=lambda frac, msg: pbar.progress(min(1.0, frac), text=msg),
            )
            if not audit_df.empty:
                audit_df = audit_df.rename(columns={"CANSLIM Score": "Pulse Score"})
            pbar.empty()
            st.session_state["pulse_audit_df"] = audit_df
            st.success(f"Checked {len(audit_df)} SMEs — open the **7-Point Screener Check** tab.")

    with tab2:
        audit_df: pd.DataFrame = st.session_state["pulse_audit_df"]
        if audit_df.empty:
            st.info("Click **Check Top N on Screener** in the first tab to score intraday movers on fundamentals & DEMA rules.")
        else:
            score_col = "Pulse Score" if "Pulse Score" in audit_df.columns else "CANSLIM Score"
            c_cols = [
                "Symbol", "Company", "Sector", score_col, "Checklist", "Passed (/7)",
                "LTP (₹)", "Today %", "Turnover (₹L)", "From 52W High %", "From ATH %",
                "vs 20DEMA %", "vs 200DEMA %", "RSI (14)", "Qtr PAT YoY %", "Qtr Sales YoY %",
                "ROE %", "ROCE %", "Inst %", "Promoter %", "Red Flags", "Screener URL",
            ]
            st.dataframe(
                audit_df[c_cols],
                width="stretch",
                height=min(460, 42 + max(len(audit_df), 1) * 35),
                hide_index=True,
                column_config={
                    "Symbol": st.column_config.TextColumn("Symbol", pinned=True, width="small"),
                    "Company": st.column_config.TextColumn("Company", pinned=True, width="medium"),
                    "Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗"),
                    score_col: st.column_config.ProgressColumn("Pulse Score", min_value=0, max_value=100, format="%.1f"),
                },
            )

    with tab3:
        if not raw_df.empty:
            b1, b2 = st.columns(2)
            with b1:
                chgs = raw_df["Chg %"].dropna()
                buckets = [
                    ("< -5%", int((chgs < -5).sum()), "#B91C1C"),
                    ("-5% to -2%", int(((chgs >= -5) & (chgs < -2)).sum()), "#DC2626"),
                    ("-2% to 0%", int(((chgs >= -2) & (chgs < 0)).sum()), "#F87171"),
                    ("Flat (0%)", int((chgs == 0).sum()), "#94A3B8"),
                    ("0% to +2%", int(((chgs > 0) & (chgs <= 2)).sum()), "#34D399"),
                    ("+2% to +5%", int(((chgs > 2) & (chgs <= 5)).sum()), "#0F766E"),
                    ("> +5%", int((chgs > 5).sum()), "#065F46"),
                ]
                fig_dist = go.Figure(
                    go.Bar(
                        x=[b[0] for b in buckets],
                        y=[b[1] for b in buckets],
                        text=[str(b[1]) for b in buckets],
                        textposition="outside",
                        marker_color=[b[2] for b in buckets],
                    )
                )
                fig_dist.update_layout(
                    title=dict(text="Intraday Return Distribution (Stock Count)", x=0, font=dict(size=14, color="#14213D")),
                    yaxis_title="Companies",
                    height=350,
                    margin=dict(l=16, r=16, t=48, b=24),
                )
                show_clean_chart(fig_dist, key="intra_dist_chart")

            with b2:
                top_turn = raw_df.sort_values("Turnover (₹L)", ascending=False).head(15).copy()
                bar_colors = [
                    "#0F766E" if (v or 0) > 0 else ("#DC2626" if (v or 0) < 0 else "#64748B")
                    for v in top_turn["Chg %"]
                ]
                fig_turn = go.Figure(
                    go.Bar(
                        x=top_turn["Symbol"],
                        y=top_turn["Turnover (₹L)"],
                        text=[f"₹{v:,.0f}L" for v in top_turn["Turnover (₹L)"]],
                        textposition="outside",
                        marker_color=bar_colors,
                        customdata=top_turn["Chg %"],
                        hovertemplate="%{x}<br>Turnover: ₹%{y:,.1f}L<br>Chg: %{customdata:+.2f}%<extra></extra>",
                    )
                )
                fig_turn.update_layout(
                    title=dict(text="Top 15 SMEs by Turnover (Teal = Up, Red = Down)", x=0, font=dict(size=14, color="#14213D")),
                    yaxis_title="Turnover (₹ Lakhs)",
                    height=350,
                    margin=dict(l=16, r=16, t=48, b=32),
                    xaxis=dict(tickangle=-35),
                )
                show_clean_chart(fig_turn, key="intra_turn_chart")
