"""Live Intraday SME Scanner & Market Pulse Dashboard (CANSLIM-inspired layout)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from sme_scanner.canslim_intraday import (
    MarketDirectionSnapshot,
    evaluate_canslim_audit,
    fetch_live_intraday_sme,
)
from sme_scanner.screener_client import ScreenerClient

st.set_page_config(
    page_title="Intraday SME Scanner & Market Pulse",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _get_screener_client() -> ScreenerClient:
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


def main() -> None:
    _init_state()
    client = _get_screener_client()

    st.title("⚡ Intraday SME Scanner & Market Pulse")
    st.caption(
        "Live NSE Emerge intraday scanner paired with Screener.in fundamentals, 20/200 DEMA, RSI, and 52W/ATH proximity."
    )

    # Sidebar Controls
    st.sidebar.header("⚡ Intraday Scanner Controls")
    if st.sidebar.button("🔄 Refresh Live Intraday Feed", type="primary", width="stretch"):
        with st.spinner("Fetching live NSE Emerge intraday data..."):
            _refresh_intraday()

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

    # Sidebar Intraday Filters
    st.sidebar.subheader("Intraday Filters")
    min_chg = st.sidebar.slider("Min Intraday Change %", -20.0, 20.0, 0.0, 0.5)
    max_from_52w = st.sidebar.slider(
        "Max % Down from 52W High",
        5.0,
        100.0,
        25.0,
        5.0,
    )
    min_turnover = st.sidebar.slider("Min Intraday Turnover (₹ Lakhs)", 0.0, 500.0, 10.0, 5.0)
    min_day_pos = st.sidebar.slider(
        "Min Day Range Position % (100 = at Day High)",
        0.0,
        100.0,
        50.0,
        5.0,
    )
    min_30d_ret = st.sidebar.slider("Min 30D Return %", -50.0, 50.0, 0.0, 2.0)

    setup_filter = st.sidebar.selectbox(
        "Quick Intraday Setup",
        [
            "All Passing Filters",
            "52W High Zone",
            "Day High Breakout",
            "Gap-Up Hold",
            "Open=Low Drive",
            "Top Gainers (>= 3%)",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Deep Techno-Funda Check")
    audit_top_n = st.sidebar.slider("Top Stocks to Check on Screener", 5, 50, 15, 5)
    force_screener_refresh = st.sidebar.checkbox("Force fresh Screener fetch", value=False)

    # Apply Intraday Filters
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

    # Top Market Direction & Breadth Strip
    st.markdown(f"#### Market Pulse & Breadth (`{snap.timestamp or 'Live'}`)")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(
        "NIFTY SME EMERGE",
        f"{snap.sme_index_value:,.2f}" if snap.sme_index_value else "—",
        f"{snap.sme_index_pchange:+.2f}%" if snap.sme_index_pchange is not None else None,
    )
    m2.metric(
        "NIFTY 50",
        f"{snap.nifty50_value:,.2f}" if snap.nifty50_value else "—",
        f"{snap.nifty50_pchange:+.2f}%" if snap.nifty50_pchange is not None else None,
    )
    m3.metric("SME Breadth (Adv / Dec)", f"{snap.advances} / {snap.declines}", f"Unchg: {snap.unchanged}")
    m4.metric("Market Regime", snap.regime_label)
    m5.metric("Total SME Turnover", f"₹{snap.total_turnover_cr:,.1f} Cr")
    m6.metric("Intraday Matches", f"{len(filt_df)} / {len(raw_df)}")

    tab1, tab2, tab3 = st.tabs(
        [
            "⚡ Live Intraday Scanner",
            "🏆 7-Point Techno-Funda Scorecard",
            "📊 Breadth & Momentum Heat",
        ]
    )

    # ---------------- TAB 1: LIVE INTRADAY SCANNER ----------------
    with tab1:
        c_search, c_btn = st.columns([2.5, 1.5])
        sym_search = c_search.text_input("Search Symbol", placeholder="Filter symbol e.g. TECHD, AIMTRON...")
        run_audit_clicked = c_btn.button(
            f"🚀 Run Screener Check on Top {min(len(filt_df), audit_top_n)}",
            type="primary",
            width="stretch",
        )

        show_df = filt_df.copy()
        if sym_search.strip() and not show_df.empty:
            show_df = show_df[show_df["Symbol"].str.contains(sym_search.strip().upper(), na=False)]

        if show_df.empty:
            st.warning("No intraday SME stocks match your active filters. Try relaxing Min % Change or Turnover.")
        else:
            cols_order = [
                "Symbol",
                "Intraday Score",
                "Intraday Tag",
                "LTP (₹)",
                "Chg %",
                "Gap %",
                "Day Range %",
                "Turnover (₹L)",
                "Volume",
                "52W High",
                "From 52W High %",
                "30D Ret %",
                "365D Ret %",
                "Screener URL",
            ]
            st.dataframe(
                show_df[cols_order],
                width="stretch",
                height=430,
                hide_index=True,
                column_config={
                    "Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗"),
                    "Intraday Score": st.column_config.ProgressColumn(
                        "Intraday Score", min_value=0, max_value=100, format="%.1f"
                    ),
                    "Day Range %": st.column_config.ProgressColumn(
                        "Day Range %", min_value=0, max_value=100, format="%.0f%%"
                    ),
                },
            )

            dl1, _ = st.columns([1, 4])
            dl1.download_button(
                "⬇️ Download Intraday CSV",
                data=show_df.to_csv(index=False).encode("utf-8"),
                file_name=f"sme_intraday_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                width="stretch",
            )

            plot_intra = show_df.head(60).copy()
            plot_intra["PlotSize"] = plot_intra["Turnover (₹L)"].fillna(10.0).clip(lower=10.0)
            fig_intra = px.scatter(
                plot_intra,
                x="From 52W High %",
                y="Chg %",
                size="PlotSize",
                color="Day Range %",
                color_continuous_scale="Tealgrn",
                hover_name="Symbol",
                text="Symbol",
                hover_data={
                    "LTP (₹)": True,
                    "Turnover (₹L)": ":.1f",
                    "30D Ret %": ":.1f",
                    "Intraday Tag": True,
                    "PlotSize": False,
                },
                title="Intraday Breakout Radar (Top-Right = Strong Today + Near 52W High)",
                height=440,
            )
            fig_intra.update_traces(textposition="top center", textfont_size=10)
            fig_intra.add_vline(x=-25, line_dash="dash", line_color="rgba(148,163,184,0.6)")
            fig_intra.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.6)")
            st.plotly_chart(fig_intra, width="stretch")

        if run_audit_clicked and not filt_df.empty:
            pbar = st.progress(0.0, text="Checking Screener fundamentals & technicals...")
            audit_df = evaluate_canslim_audit(
                client=client,
                intraday_rows=filt_df,
                market_snapshot=snap,
                max_stocks=audit_top_n,
                force_refresh=force_screener_refresh,
                progress_cb=lambda frac, msg: pbar.progress(min(1.0, frac), text=msg),
            )
            if not audit_df.empty:
                audit_df = audit_df.rename(columns={"CANSLIM Score": "Pulse Score"})
            pbar.empty()
            st.session_state["pulse_audit_df"] = audit_df
            st.success(f"Completed Screener check for {len(audit_df)} SMEs! Switch to the **7-Point Techno-Funda Scorecard** tab.")

    # ---------------- TAB 2: 7-POINT TECHNO-FUNDA SCORECARD ----------------
    with tab2:
        audit_df: pd.DataFrame = st.session_state["pulse_audit_df"]
        if audit_df.empty:
            st.info(
                "Click **Run Screener Check** in the **Live Intraday Scanner** tab (or click below) to score top intraday SMEs across all 7 Techno-Funda pillars."
            )
            if not filt_df.empty and st.button(f"Run Screener Check on Top {min(len(filt_df), audit_top_n)} Now", type="primary"):
                pbar = st.progress(0.0, text="Checking Screener fundamentals & technicals...")
                audit_df = evaluate_canslim_audit(
                    client=client,
                    intraday_rows=filt_df,
                    market_snapshot=snap,
                    max_stocks=audit_top_n,
                    force_refresh=force_screener_refresh,
                    progress_cb=lambda frac, msg: pbar.progress(min(1.0, frac), text=msg),
                )
                if not audit_df.empty:
                    audit_df = audit_df.rename(columns={"CANSLIM Score": "Pulse Score"})
                pbar.empty()
                st.session_state["pulse_audit_df"] = audit_df
                st.rerun()
        else:
            score_col = "Pulse Score" if "Pulse Score" in audit_df.columns else "CANSLIM Score"
            st.markdown(
                "**7-Point Checklist:** Quarterly Growth | Annual Growth & ROE | Near High (<=25%) + >20 DEMA | Volume, Delivery & Promoter | Momentum & RSI>40 | Institutional FII/DII | Market Uptrend"
            )
            c_cols = [
                "Symbol",
                "Company",
                "Sector",
                score_col,
                "Checklist",
                "Passed (/7)",
                "LTP (₹)",
                "Today %",
                "Turnover (₹L)",
                "From 52W High %",
                "From ATH %",
                "vs 20DEMA %",
                "vs 200DEMA %",
                "RSI (14)",
                "Qtr PAT YoY %",
                "Qtr Sales YoY %",
                "ROE %",
                "ROCE %",
                "Inst %",
                "Promoter %",
                "Red Flags",
                "Screener URL",
            ]
            st.dataframe(
                audit_df[c_cols],
                width="stretch",
                height=420,
                hide_index=True,
                column_config={
                    "Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗"),
                    score_col: st.column_config.ProgressColumn(
                        "Pulse Score", min_value=0, max_value=100, format="%.1f"
                    ),
                },
            )

            pick = st.selectbox("Inspect 7-Pillar Score Breakdown", audit_df["Symbol"].tolist())
            prow = audit_df[audit_df["Symbol"] == pick].iloc[0]
            pillar_df = pd.DataFrame(
                {
                    "Pillar": [
                        "Quarterly Growth (/15)",
                        "Annual Growth & ROE (/20)",
                        "Near High & DEMA (/20)",
                        "Volume & Delivery (/15)",
                        "Momentum & RSI (/15)",
                        "Institutional (/10)",
                        "Market Breadth (/5)",
                    ],
                    "Score": [
                        prow["C_Score"],
                        prow["A_Score"],
                        prow["N_Score"],
                        prow["S_Score"],
                        prow["L_Score"],
                        prow["I_Score"],
                        prow["M_Score"],
                    ],
                    "Max": [15, 20, 20, 15, 15, 10, 5],
                }
            )
            pillar_df["Pct"] = (pillar_df["Score"] / pillar_df["Max"] * 100.0).round(1)
            fig_pil = px.bar(
                pillar_df,
                x="Pillar",
                y="Pct",
                text="Score",
                color="Pct",
                color_continuous_scale="Viridis",
                range_y=[0, 105],
                title=f"{prow['Company']} ({pick}) — 7-Pillar Strength (% of Max)",
                height=340,
            )
            st.plotly_chart(fig_pil, width="stretch")

    # ---------------- TAB 3: BREADTH & MOMENTUM HEAT ----------------
    with tab3:
        if raw_df.empty:
            st.info("No intraday data loaded.")
        else:
            b1, b2 = st.columns(2)
            with b1:
                fig_hist = px.histogram(
                    raw_df.dropna(subset=["Chg %"]),
                    x="Chg %",
                    nbins=40,
                    title="Intraday % Change Distribution Across All NSE Emerge SMEs",
                    color_discrete_sequence=["#3b82f6"],
                    height=340,
                )
                fig_hist.add_vline(x=0, line_dash="dash", line_color="#ef4444")
                st.plotly_chart(fig_hist, width="stretch")

            with b2:
                top_turn = raw_df.sort_values("Turnover (₹L)", ascending=False).head(15)
                fig_turn = px.bar(
                    top_turn,
                    x="Symbol",
                    y="Turnover (₹L)",
                    color="Chg %",
                    color_continuous_scale="RdYlGn",
                    color_continuous_midpoint=0,
                    title="Top 15 SMEs by Intraday Turnover (₹ Lakhs)",
                    height=340,
                )
                st.plotly_chart(fig_turn, width="stretch")

            rs_df = raw_df.dropna(subset=["30D Ret %", "365D Ret %"]).copy()
            rs_df = rs_df[rs_df["Turnover (₹L)"].fillna(0) >= 5.0].head(120)
            if not rs_df.empty:
                fig_rs = px.scatter(
                    rs_df,
                    x="365D Ret %",
                    y="30D Ret %",
                    size="Turnover (₹L)",
                    color="Chg %",
                    color_continuous_scale="RdYlGn",
                    color_continuous_midpoint=0,
                    hover_name="Symbol",
                    text="Symbol",
                    title="Relative Strength Map: 30D Return % vs 365D Return %",
                    height=460,
                )
                fig_rs.update_traces(textposition="top center", textfont_size=9)
                fig_rs.add_vline(x=0, line_dash="dash", line_color="rgba(148,163,184,0.5)")
                fig_rs.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.5)")
                st.plotly_chart(fig_rs, width="stretch")


if __name__ == "__main__":
    main()
