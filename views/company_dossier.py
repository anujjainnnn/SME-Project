"""Reusable Screener-style full company dossier component for row-click inspection."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from sme_scanner.models import CompanyFullData
from sme_scanner.research_pipeline import fetch_research_context
from sme_scanner.scorer import (
    WatchlistStore,
    ensure_full_bundle,
    resolve_display_symbol,
    scan_single_company,
)
from sme_scanner.screener_client import BASE_URL, ScreenerClient
from sme_scanner.storyline import build_financial_storyline
from sme_scanner.technical import compute_technical_dataframe
from views.doc_reader_ui import render_autonomous_doc_reader


PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


def show_clean_chart(fig: go.Figure, key: str) -> None:
    """Render a Plotly chart with crisp white styling, no modebar menu, and no zoom."""
    fig.update_layout(
        template="plotly_white",
        dragmode=False,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#14213D", size=12)),
    )
    fig.update_xaxes(fixedrange=True, showgrid=False)
    fig.update_yaxes(fixedrange=True, gridcolor="#F1F5F9", zeroline=False)
    st.plotly_chart(fig, width="stretch", key=key, config=PLOT_CONFIG)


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


def _breakdown_json_to_df(data: dict[str, Any], columns: list[str]) -> pd.DataFrame:
    """Convert Screener schedule / investor breakdown JSON into a clean DataFrame aligned to table columns."""
    if not data:
        return pd.DataFrame()
    clean_cols = [" ".join(c.split()) for c in columns if c and c.strip()]
    rows: list[dict[str, Any]] = []
    for item_name, vals_dict in data.items():
        if not isinstance(vals_dict, dict):
            continue
        row: dict[str, Any] = {"Name / Item": item_name}
        if clean_cols:
            for col in clean_cols:
                col_base = col.split("(")[0].strip()
                v = vals_dict.get(col)
                if v is None:
                    v = vals_dict.get(col_base)
                row[col] = v if v is not None else "—"
        else:
            for k, v in vals_dict.items():
                if k not in {"setAttributes", "tooltips"}:
                    row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def _render_expandable_table(
    client: ScreenerClient,
    bundle: CompanyFullData,
    section_key: str,
    tbl: dict[str, Any],
    key_prefix: str,
    is_shareholding: bool = False,
) -> None:
    """Render a Screener table plus working '+' breakdown buttons underneath for every expandable row."""
    df = _table_dict_to_df(tbl)
    if df.empty:
        st.caption("No data available.")
        return

    st.dataframe(
        df,
        width="stretch",
        height=min(420, 42 + max(len(df), 1) * 35),
        hide_index=True,
        key=f"{key_prefix}_{section_key}_{bundle.symbol}",
        column_config={"Metric": st.column_config.TextColumn("Metric", pinned=True)},
    )

    plus_rows = [
        r["label"]
        for r in tbl.get("rows", [])
        if str(r.get("label", "")).strip().endswith("+")
        and not str(r.get("label", "")).lower().startswith("sales")
    ]
    # Note: In quarters/profit-loss, 'Net Profit +' and 'Sales +' aren't schedules unless showSchedule supports them;
    # keep all '+' rows except 'Sales +' (which toggles YoY growth row already shown)
    if not plus_rows or not bundle.screener_id:
        return

    st.caption("Click any **+** button below to expand its Screener breakdown:")
    btn_cols = st.columns(min(len(plus_rows), 5))
    for idx, lbl in enumerate(plus_rows):
        clean_lbl = lbl.replace("+", "").strip()
        state_key = f"{key_prefix}_exp_{section_key}_{bundle.symbol}_{clean_lbl}"
        is_open = bool(st.session_state.get(state_key, False))
        btn_txt = f"{clean_lbl} −" if is_open else f"{clean_lbl} +"
        if btn_cols[idx % len(btn_cols)].button(
            btn_txt,
            key=f"{state_key}_btn",
            width="stretch",
        ):
            st.session_state[state_key] = not is_open
            st.rerun()

    # Render any currently expanded breakdowns
    cols_order = tbl.get("columns", [])
    for lbl in plus_rows:
        clean_lbl = lbl.replace("+", "").strip()
        state_key = f"{key_prefix}_exp_{section_key}_{bundle.symbol}_{clean_lbl}"
        if st.session_state.get(state_key, False):
            with st.container(border=True):
                st.markdown(f"**{clean_lbl} Breakdown**")
                try:
                    if is_shareholding:
                        raw_bd = client.fetch_shareholder_breakdown(
                            bundle.screener_id, clean_lbl, period="quarterly"
                        )
                    else:
                        raw_bd = client.fetch_schedule_breakdown(
                            bundle.screener_id, section_key, clean_lbl
                        )
                    bd_df = _breakdown_json_to_df(raw_bd, cols_order)
                    if bd_df.empty:
                        st.caption(f"No sub-items returned by Screener.in for {clean_lbl}.")
                    else:
                        st.dataframe(
                            bd_df,
                            width="stretch",
                            height=min(320, 42 + len(bd_df) * 35),
                            hide_index=True,
                            key=f"{state_key}_df",
                            column_config={
                                "Name / Item": st.column_config.TextColumn("Name / Item", pinned=True)
                            },
                        )
                except Exception as exc:
                    st.caption(f"Could not load {clean_lbl} breakdown: {exc}")


def render_price_chart(bundle: CompanyFullData, key_prefix: str = "dos") -> None:
    df = compute_technical_dataframe(bundle.chart_df_records)
    if df.empty:
        st.info("No daily price chart data returned by Screener.in for this company.")
        return

    # 1. Clean Price & DEMA Chart (spacious, zero overlapping titles/legends)
    fig_p = go.Figure()
    fig_p.add_trace(
        go.Scatter(x=df["date"], y=df["price"], name="Price", line=dict(color="#14213D", width=2.2))
    )
    if df["dema20"].notna().any():
        fig_p.add_trace(
            go.Scatter(x=df["date"], y=df["dema20"], name="20 DEMA", line=dict(color="#0F766E", width=1.6))
        )
    if df["dema200"].notna().any():
        fig_p.add_trace(
            go.Scatter(x=df["date"], y=df["dema200"], name="200 DEMA", line=dict(color="#B89348", width=1.6, dash="dash"))
        )
    if df["dma50"].notna().any():
        fig_p.add_trace(
            go.Scatter(x=df["date"], y=df["dma50"], name="50 DMA", line=dict(color="#D97706", width=1.2, dash="dot"))
        )
    if bundle.technical.ath_high:
        fig_p.add_hline(
            y=bundle.technical.ath_high,
            line_dash="dot",
            line_color="#94A3B8",
            annotation_text=f"ATH ₹{bundle.technical.ath_high}",
            annotation_position="top left",
        )
    fig_p.update_layout(
        title=dict(text=f"{bundle.name} ({bundle.symbol}) — Price & Moving Averages", x=0, font=dict(size=15, color="#14213D")),
        height=360,
        margin=dict(l=16, r=16, t=62, b=18),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
        hovermode="x unified",
        yaxis_title="Price (₹)",
    )
    show_clean_chart(fig_p, key=f"{key_prefix}_price_chart_{bundle.symbol}")

    # 2. Separate Volume & Delivery % + RSI row (cleanly spaced side by side)
    c_vol, c_rsi = st.columns(2)
    with c_vol:
        fig_v = make_subplots(specs=[[{"secondary_y": True}]])
        fig_v.add_trace(
            go.Bar(x=df["date"], y=df["volume"], name="Volume", marker_color="rgba(20, 33, 61, 0.30)"),
            secondary_y=False,
        )
        if df["delivery_pct"].notna().any():
            fig_v.add_trace(
                go.Scatter(x=df["date"], y=df["delivery_pct"], name="Delivery %", line=dict(color="#0F766E", width=1.8)),
                secondary_y=True,
            )
            fig_v.update_yaxes(title_text="Delivery %", range=[0, 105], secondary_y=True)
        fig_v.update_layout(
            title=dict(text="Volume & Delivery %", x=0, font=dict(size=14, color="#14213D")),
            height=240,
            margin=dict(l=12, r=12, t=44, b=16),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=10)),
            hovermode="x unified",
        )
        show_clean_chart(fig_v, key=f"{key_prefix}_vol_chart_{bundle.symbol}")

    with c_rsi:
        fig_r = go.Figure()
        if df["rsi_14"].notna().any():
            fig_r.add_trace(
                go.Scatter(x=df["date"], y=df["rsi_14"], name="RSI (14)", line=dict(color="#6D28D9", width=2.0))
            )
            fig_r.add_hline(y=70, line_dash="dash", line_color="rgba(220,38,38,0.45)")
            fig_r.add_hline(y=40, line_dash="dash", line_color="rgba(15,118,110,0.45)")
        fig_r.update_layout(
            title=dict(text="RSI (14)", x=0, font=dict(size=14, color="#14213D")),
            height=240,
            margin=dict(l=12, r=12, t=44, b=16),
            yaxis=dict(range=[10, 95]),
            hovermode="x unified",
        )
        show_clean_chart(fig_r, key=f"{key_prefix}_rsi_chart_{bundle.symbol}")


def render_financial_charts(bundle: CompanyFullData, key_prefix: str = "dos") -> None:
    pl = bundle.raw_tables.get("profit-loss", {})
    cf = bundle.raw_tables.get("cash-flow", {})
    rat = bundle.raw_tables.get("ratios", {})
    col1, col2 = st.columns(2)

    with col1:
        pl_cols = pl.get("columns", [])
        sales_row = next(
            (r for r in pl.get("rows", []) if r["label"].lower().startswith("sales") and "growth" not in r["label"].lower()),
            None,
        )
        pat_row = next((r for r in pl.get("rows", []) if r["label"].lower().startswith("net profit")), None)
        opm_row = next((r for r in pl.get("rows", []) if r["label"].lower().startswith("opm")), None)
        if pl_cols and sales_row and pat_row:
            fig_pl = make_subplots(specs=[[{"secondary_y": True}]])
            fig_pl.add_trace(go.Bar(x=pl_cols, y=sales_row["values"], name="Sales (₹ Cr)", marker_color="#14213D"), secondary_y=False)
            fig_pl.add_trace(go.Bar(x=pl_cols, y=pat_row["values"], name="Net Profit (₹ Cr)", marker_color="#0F766E"), secondary_y=False)
            if opm_row:
                fig_pl.add_trace(go.Scatter(x=pl_cols, y=opm_row["values"], name="OPM %", line=dict(color="#B89348", width=2.4)), secondary_y=True)
            fig_pl.update_layout(
                title=dict(text="Revenue, Net Profit & OPM %", x=0, font=dict(size=14, color="#14213D")),
                barmode="group",
                height=320,
                margin=dict(l=16, r=16, t=48, b=20),
                legend=dict(orientation="h", y=-0.22),
            )
            show_clean_chart(fig_pl, key=f"{key_prefix}_pl_chart_{bundle.symbol}")

    with col2:
        cf_cols = cf.get("columns", [])
        cfo_row = next((r for r in cf.get("rows", []) if r["label"].lower().startswith("cash from operating")), None)
        fcf_row = next((r for r in cf.get("rows", []) if r["label"].lower().startswith("free cash flow")), None)
        if cf_cols and cfo_row:
            fig_cf = go.Figure()
            fig_cf.add_trace(go.Bar(x=cf_cols, y=cfo_row["values"], name="Operating Cash Flow (₹ Cr)", marker_color="#14213D"))
            if fcf_row:
                fig_cf.add_trace(go.Bar(x=cf_cols, y=fcf_row["values"], name="Free Cash Flow (₹ Cr)", marker_color="#B89348"))
            fig_cf.update_layout(
                title=dict(text="Operating vs Free Cash Flow", x=0, font=dict(size=14, color="#14213D")),
                barmode="group",
                height=320,
                margin=dict(l=16, r=16, t=48, b=20),
                legend=dict(orientation="h", y=-0.22),
            )
            show_clean_chart(fig_cf, key=f"{key_prefix}_cf_chart_{bundle.symbol}")

    rat_cols = rat.get("columns", [])
    deb_row = next((r for r in rat.get("rows", []) if r["label"].lower().startswith("debtor days")), None)
    wc_row = next((r for r in rat.get("rows", []) if r["label"].lower().startswith("working capital")), None)
    if rat_cols and (deb_row or wc_row):
        fig_wc = go.Figure()
        if deb_row:
            fig_wc.add_trace(go.Scatter(x=rat_cols, y=deb_row["values"], mode="lines+markers", name="Debtor Days", line=dict(color="#14213D")))
        if wc_row:
            fig_wc.add_trace(go.Scatter(x=rat_cols, y=wc_row["values"], mode="lines+markers", name="Working Capital Days", line=dict(color="#B89348")))
        fig_wc.update_layout(
            title=dict(text="Working Capital Efficiency (Days)", x=0, font=dict(size=14, color="#14213D")),
            height=270,
            margin=dict(l=16, r=16, t=48, b=20),
            legend=dict(orientation="h", y=-0.25),
        )
        show_clean_chart(fig_wc, key=f"{key_prefix}_wc_chart_{bundle.symbol}")


def render_screener_dossier(
    client: ScreenerClient,
    bundle: CompanyFullData,
    funda_weight: float = 0.55,
    watchlist_store: WatchlistStore | None = None,
    key_prefix: str = "dos",
) -> None:
    """Render a complete Screener.in-style company dossier (ratios, chart, pros/cons, financials, peers, concalls)."""
    # Hydrate full raw tables & daily chart if bundle came from lightweight bundled snapshot
    if not bundle.raw_tables or not bundle.chart_df_records:
        try:
            with st.spinner(f"Loading Screener tables & daily chart for {bundle.name}..."):
                hydrated = ensure_full_bundle(client, bundle)
            if hydrated.raw_tables or hydrated.chart_df_records:
                bundle = hydrated
                if "scanned_bundles" in st.session_state:
                    st.session_state["scanned_bundles"][bundle.symbol] = hydrated
                if "rp_bundles" in st.session_state and bundle.symbol in st.session_state["rp_bundles"]:
                    st.session_state["rp_bundles"][bundle.symbol] = hydrated
        except Exception:
            pass

    # Auto-heal stale session bundles cached from an empty /consolidated/ page (e.g. TEAMTECH)
    if (
        bundle.fundamental.market_cap_cr is None
        and "/consolidated/" in (bundle.url_path or "")
    ):
        try:
            from sme_scanner.models import UniverseStock

            healed = scan_single_company(
                client,
                UniverseStock(
                    screener_id=bundle.screener_id,
                    symbol=bundle.symbol,
                    name=bundle.name,
                    url_path=bundle.url_path.replace("/consolidated/", "/"),
                    exchange_board=bundle.exchange_board,
                ),
            )
            if healed.fundamental.market_cap_cr is not None or healed.fundamental.pe is not None:
                bundle = healed
                if "scanned_bundles" in st.session_state:
                    st.session_state["scanned_bundles"][bundle.symbol] = healed
        except Exception:
            pass

    f = bundle.fundamental
    t = bundle.technical
    tf = round(f.fundamental_score * funda_weight + t.technical_score * (1.0 - funda_weight), 1)
    disp_sym = resolve_display_symbol(bundle.symbol)

    with st.container(border=True):
        # Header Bar
        h1, h2, h3 = st.columns([3.2, 1, 1])
        with h1:
            st.markdown(
                f"""
                <div style="display:flex; align-items:baseline; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.2rem;">
                    <span style="font-size:1.42rem; font-weight:700; color:#14213D; line-height:1.2;">{bundle.name}</span>
                    <span style="background:#F1F5F9; color:#334155; border:1px solid #E2E8F0; border-radius:4px; padding:0.1rem 0.45rem; font-size:0.78rem; font-weight:600; letter-spacing:0.03em;">{disp_sym}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                f"{bundle.exchange_board} ({f.exchange_tag or 'SME'}) · "
                f"Sector: **{f.sector or '—'}** / {f.industry or '—'} · "
                f"[Open on Screener.in ↗]({BASE_URL}{bundle.url_path})"
            )
        with h2:
            if watchlist_store and st.button("Save to Watchlist", key=f"{key_prefix}_wl_{bundle.symbol}", width="stretch"):
                watchlist_store.upsert(
                    {
                        "symbol": bundle.symbol,
                        "name": bundle.name,
                        "url_path": bundle.url_path,
                        "board": bundle.exchange_board,
                        "added_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "note": "",
                    }
                )
                st.toast(f"Saved {bundle.symbol} to Watchlist.")
        with h3:
            st.link_button("Screener Page ↗", f"{BASE_URL}{bundle.url_path}", width="stretch")

        # Screener-style Top Ratios Grid (2 rows x 6 metrics)
        r1 = st.columns(6)
        r1[0].metric("Market Cap", f"₹{f.market_cap_cr:,.0f} Cr" if f.market_cap_cr else "—")
        r1[1].metric("Current Price", f"₹{t.cmp or f.cmp or '—'}")
        r1[2].metric("52W High / Low", f"₹{t.high_52w or f.high_52w or '—'} / ₹{t.low_52w or f.low_52w or '—'}")
        r1[3].metric("Stock P/E · PEG", f"{f.pe or '—'} · {f.peg or '—'}")
        r1[4].metric("Book Value · P/B", f"₹{f.book_value or '—'} · {f.pb or '—'}")
        r1[5].metric("ROCE / ROE", f"{f.roce_pct or '—'}% / {f.roe_pct or '—'}%")

        r2 = st.columns(6)
        cfo_pat = f.cfo_to_pat_3y if f.cfo_to_pat_3y is not None else f.cfo_to_pat_latest
        r2[0].metric("Techno-Funda Score", f"{tf}/100", f"F:{f.fundamental_score} | T:{t.technical_score}")
        r2[1].metric("Debt / Equity", f"{f.debt_to_equity}x" if f.debt_to_equity is not None else "—")
        r2[2].metric("CFO / PAT (3Y)", f"{cfo_pat}x" if cfo_pat is not None else "—")
        r2[3].metric("Promoter Holding", f"{f.promoter_holding_pct or '—'}%", f"{f.promoter_change_pct:+.2f}%" if f.promoter_change_pct is not None else None)
        r2[4].metric("vs 20 / 200 DEMA", f"{t.pct_above_dema20 or '—'}% / {t.pct_above_dema200 if t.pct_above_dema200 is not None else 'N/A'}%")
        r2[5].metric("RSI (14) · From ATH", f"{t.rsi_14 or '—'} · {t.pct_from_ath or '—'}%")

        # Screener Growth Ranges (cached page read)
        try:
            cached_page = client.fetch_company_page(bundle.url_path, force_refresh=False)
            ranges = cached_page.get("ranges", {})
        except Exception:
            ranges = {}

        if ranges:
            g_cols = st.columns(4)
            for idx, title in enumerate(["Compounded Sales Growth", "Compounded Profit Growth", "Stock Price CAGR", "Return on Equity"]):
                vals = ranges.get(title, {})
                with g_cols[idx], st.container(border=True):
                    st.caption(f"**{title}**")
                    for k, v in vals.items():
                        st.write(f"{k}: **{f'{v}%' if v is not None else '—'}**")

        # Cohesive Financial Storyline Summary (turns Screener figures into an instant narrative)
        fin_story = build_financial_storyline(bundle)
        with st.container(border=True):
            st.markdown('<div class="suite-eyebrow" style="margin-bottom:0.25rem;">FINANCIAL STORYLINE</div>', unsafe_allow_html=True)
            st.markdown(fin_story["headline"])
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                st.markdown(f"**Growth Story**\n\n{fin_story['growth_story']}")
            with sc2:
                st.markdown(f"**Margins & Returns**\n\n{fin_story['margin_story']}")
            with sc3:
                st.markdown(f"**Cash & Balance Sheet**\n\n{fin_story['cash_story']}")

        # Chart + Pros/Cons + Financials + Peers + Concalls Tabs
        d_tabs = st.tabs(
            [
                "Price & Technical Chart",
                "Pros, Cons & Red Flags",
                "Quarters / Half-Yearly",
                "Profit & Loss",
                "Balance Sheet",
                "Cash Flow",
                "Ratios & Working Capital",
                "Shareholding",
                "Peers",
                "Concalls & Documents",
            ]
        )

        with d_tabs[0]:
            render_price_chart(bundle, key_prefix=key_prefix)

        with d_tabs[1]:
            fl1, fl2 = st.columns(2)
            with fl1:
                st.markdown("**Strengths & Screener Pros**")
                for gf in f.green_flags:
                    st.markdown(f'<div class="flag-green">{gf}</div>', unsafe_allow_html=True)
                for p in f.pros:
                    st.markdown(f'<div class="flag-green">Screener: {p}</div>', unsafe_allow_html=True)
                for sig in t.signals:
                    st.markdown(f'<div class="flag-green">Technical: {sig}</div>', unsafe_allow_html=True)
                if not f.green_flags and not f.pros and not t.signals:
                    st.caption("No notable pros triggered.")
            with fl2:
                st.markdown("**SME Red Flags & Screener Cons**")
                for rf in f.red_flags:
                    st.markdown(f'<div class="flag-red">{rf}</div>', unsafe_allow_html=True)
                for c in f.cons:
                    st.markdown(f'<div class="flag-red">Screener: {c}</div>', unsafe_allow_html=True)
                if not f.red_flags and not f.cons:
                    st.markdown('<div class="flag-green">Zero SME Red Flags detected.</div>', unsafe_allow_html=True)

        with d_tabs[2]:
            st.info(fin_story["quarters_story"])
            _render_expandable_table(client, bundle, "quarters", bundle.raw_tables.get("quarters", {}), key_prefix)

        with d_tabs[3]:
            st.info(fin_story["pl_story"])
            render_financial_charts(bundle, key_prefix=key_prefix)
            _render_expandable_table(client, bundle, "profit-loss", bundle.raw_tables.get("profit-loss", {}), key_prefix)

        with d_tabs[4]:
            st.info(fin_story["bs_story"])
            _render_expandable_table(client, bundle, "balance-sheet", bundle.raw_tables.get("balance-sheet", {}), key_prefix)

        with d_tabs[5]:
            st.info(fin_story["cf_story"])
            _render_expandable_table(client, bundle, "cash-flow", bundle.raw_tables.get("cash-flow", {}), key_prefix)

        with d_tabs[6]:
            st.info(fin_story["ratios_story"])
            _render_expandable_table(client, bundle, "ratios", bundle.raw_tables.get("ratios", {}), key_prefix)

        with d_tabs[7]:
            st.info(fin_story["shareholding_story"])
            _render_expandable_table(client, bundle, "shareholding", bundle.raw_tables.get("shareholding", {}), key_prefix, is_shareholding=True)

        with d_tabs[8]:
            ctx = fetch_research_context(client, bundle.url_path)
            peers_df = pd.DataFrame(ctx.get("peers", []))
            if peers_df.empty:
                st.caption("No listed industry peer table available.")
            else:
                st.dataframe(
                    peers_df,
                    width="stretch",
                    hide_index=True,
                    key=f"{key_prefix}_peers_{bundle.symbol}",
                    column_config={"Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗")},
                )

        with d_tabs[9]:
            ctx = fetch_research_context(client, bundle.url_path)
            docs = ctx.get("docs", {})
            render_autonomous_doc_reader(client, docs=docs, symbol=bundle.symbol, key_prefix=f"{key_prefix}_doc")
            with st.expander("All Document Links (Concalls, Annual Reports & Announcements)"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**Concalls & PPTs**")
                    for item in docs.get("concalls", [])[:10]:
                        st.markdown(f"- [{item['label']}]({item['url']}) — *{item['context'][:60]}*")
                with c2:
                    st.markdown("**Annual Reports & DRHP**")
                    for item in docs.get("annual_reports", [])[:6]:
                        st.markdown(f"- [{item['label']}]({item['url']})")
                with c3:
                    st.markdown("**Announcements**")
                    for item in docs.get("announcements", [])[:8]:
                        st.markdown(f"- [{item['label'][:80]}]({item['url']})")
