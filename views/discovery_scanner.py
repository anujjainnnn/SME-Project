"""SME Discovery Scanner view — crisp editorial white UI with instant 690+ universe view."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from sme_scanner.background_audit import BackgroundAuditManager
from sme_scanner.bhavcopy import AutoBhavcopyManager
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
    build_tradingview_watchlist_text,
    load_bundled_audited_snapshot,
    resolve_display_symbol,
    scan_single_company,
)
from sme_scanner.screener_client import BASE_URL, ScreenerClient
from views.company_dossier import render_screener_dossier, show_clean_chart
from views.fixed_table import apply_fixed_table_sort, render_fixed_clickable_table


@st.cache_resource
def _get_client(_ver: int = 6) -> ScreenerClient:
    return ScreenerClient(cache_path="data/sme_cache.db", min_request_interval_sec=0.35)


@st.cache_resource
def _get_audit_manager() -> BackgroundAuditManager:
    return BackgroundAuditManager(cache_path="data/sme_cache.db")


@st.cache_resource
def _get_auto_bhavcopy_manager() -> AutoBhavcopyManager:
    return AutoBhavcopyManager()


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "universe": [],
        "universe_label": "",
        "universe_source": "Both (NSE Emerge + BSE SME)",
        "scanned_bundles": {},
        "selected_symbol": None,
        "custom_search_results": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _save_active_universe(
    client: ScreenerClient, source: str, label: str, universe: list[UniverseStock]
) -> None:
    """Persist the user's active universe selection so browser refreshes keep it."""
    st.session_state["universe"] = universe
    st.session_state["universe_label"] = label
    st.session_state["universe_source"] = source
    meta = client.get_snapshot_metadata() if hasattr(client, "get_snapshot_metadata") else {}
    client.cache.set(
        "active_universe_state_v2",
        "state",
        {
            "source": source,
            "label": label,
            "bhavcopy_nse_date": meta.get("nse_date", ""),
            "generated_at": meta.get("generated_at", ""),
            "items": [vars(u) for u in universe],
        },
    )


def _load_active_universe(client: ScreenerClient) -> tuple[str, str, list[UniverseStock]] | None:
    saved = client.cache.get("active_universe_state_v2", max_age_hours=24.0 * 365.0)
    if not saved or not saved.get("items"):
        return None
    # Invalidate older cached list automatically whenever a newer Bhavcopy snapshot arrives
    meta = client.get_snapshot_metadata() if hasattr(client, "get_snapshot_metadata") else {}
    snap_gen = str(meta.get("generated_at") or "")
    meta_nse = str(meta.get("nse_date") or "")
    saved_gen = str(saved.get("generated_at") or "")
    saved_nse = str(saved.get("bhavcopy_nse_date") or "")
    if meta_nse and saved_nse and saved_nse < meta_nse:
        return None
    if meta_nse and not saved_nse:
        return None
    if snap_gen and saved_gen and saved_gen != snap_gen and (not saved_nse or saved_nse <= meta_nse):
        return None
    items = [UniverseStock(**row) for row in saved["items"]]
    return saved.get("source", "Both (NSE Emerge + BSE SME)"), saved.get("label", ""), items


def _load_audited_symbols(client: ScreenerClient) -> set[str]:
    saved = client.cache.get("audited_symbols_set", max_age_hours=None)
    return {str(s) for s in saved} if isinstance(saved, list) else set()


def _mark_audited_symbols(client: ScreenerClient, symbols: list[str] | set[str]) -> None:
    if not symbols:
        return
    cur = _load_audited_symbols(client)
    cur.update(str(s) for s in symbols if s)
    client.cache.set("audited_symbols_set", "state", sorted(cur))


def _hydrate_cached_bundles(client: ScreenerClient, universe: list[UniverseStock]) -> None:
    """Load pre-audited bundled snapshot + local SQLite cached companies instantaneously on boot."""
    bundles = st.session_state["scanned_bundles"]

    # 1. Hydrate from bundled GitHub-synced pre-audit snapshot (survives Streamlit Cloud sleep!)
    try:
        _, snap_bundles = load_bundled_audited_snapshot()
        for sym, b in snap_bundles.items():
            if sym not in bundles:
                bundles[sym] = b
    except Exception:
        pass

    # 2. Layer any fresh/local SQLite-cached audits on top (preserving full raw_tables & charts)
    audited_set = _load_audited_symbols(client)
    if not audited_set:
        return
    for item in universe:
        if item.symbol not in audited_set:
            continue
        existing = bundles.get(item.symbol)
        if existing is not None and existing.raw_tables and existing.chart_df_records:
            continue
        try:
            pg_cached = client.fetch_company_page(item.url_path, cache_only=True)
            if pg_cached:
                bundles[item.symbol] = scan_single_company(
                    client, item, force_refresh=False, cache_only=True
                )
        except Exception:
            pass


def _last_table_val(tbl: dict[str, Any], prefix: str) -> float | None:
    target = prefix.lower()
    for r in tbl.get("rows", []):
        lbl = r.get("label", "").lower().replace("+", "").strip()
        if lbl == target or lbl.startswith(target):
            for v in reversed(r.get("values", [])):
                if v is not None:
                    return v
    return None


def _universe_to_df(
    universe: list[UniverseStock],
    bundles: dict[str, CompanyFullData] | None = None,
    industry_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    bundles = bundles or {}
    industry_map = industry_map or {}
    rows = []
    for u in universe:
        b = bundles.get(u.symbol)
        cmp_val = u.cmp
        mcap_val = u.market_cap_cr
        pe_val = u.pe
        roce_val = u.roce_pct
        sales_qtr = u.sales_qtr_cr
        q_sales_var = u.qtr_sales_var_pct
        np_qtr = u.np_qtr_cr
        q_pat_var = u.qtr_profit_var_pct
        name_val = u.name
        industry_val = industry_map.get(u.symbol, "")

        if b:
            f = b.fundamental
            t = b.technical
            name_val = b.name or name_val
            industry_val = f.industry or f.sector or industry_val
            cmp_val = t.cmp if t.cmp is not None else (f.cmp if f.cmp is not None else cmp_val)
            mcap_val = f.market_cap_cr if f.market_cap_cr is not None else mcap_val
            pe_val = f.pe if f.pe is not None else pe_val
            roce_val = f.roce_pct if f.roce_pct is not None else roce_val
            q_sales_var = f.latest_period_sales_yoy_pct if f.latest_period_sales_yoy_pct is not None else q_sales_var
            q_pat_var = f.latest_period_pat_yoy_pct if f.latest_period_pat_yoy_pct is not None else q_pat_var
            q_tbl = b.raw_tables.get("quarters", {})
            if sales_qtr is None and q_tbl:
                sales_qtr = _last_table_val(q_tbl, "Sales")
            if np_qtr is None and q_tbl:
                np_qtr = _last_table_val(q_tbl, "Net Profit")

        rows.append(
            {
                "Symbol": u.symbol,
                "Ticker": resolve_display_symbol(u.symbol),
                "Company": name_val,
                "Industry": industry_val,
                "Board": u.exchange_board,
                "CMP (₹)": cmp_val,
                "MCap (₹ Cr)": mcap_val,
                "P/E": pe_val,
                "ROCE %": roce_val,
                "Sales Qtr (₹ Cr)": sales_qtr,
                "Qtr Sales Var %": q_sales_var,
                "NP Qtr (₹ Cr)": np_qtr,
                "Qtr Profit Var %": q_pat_var,
                "Div Yld %": u.div_yield_pct,
                "Screener": f"{BASE_URL}{u.url_path}",
            }
        )
    return pd.DataFrame(rows)


def _apply_table_filter_bar(
    df: pd.DataFrame,
    key_prefix: str,
    sort_options: list[str],
    search_placeholder: str = "Company, symbol, or industry...",
    extra_action: tuple[str, str, str] | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Render Search + Sort + live Popover Filters (Apply/Reset), returning (filtered_df, action_clicked)."""
    f_state_key = f"{key_prefix}_filters_state"
    max_mcap_cap = 10000.0
    default_filters: dict[str, Any] = {
        "industry": [],
        "board": [],
        "min_mcap": 0.0,
        "max_mcap": max_mcap_cap,
        "min_pe": 0.0,
        "max_pe": 500.0,
        "min_roce": -100.0,
        "min_sales_yoy": -100.0,
        "min_pat_yoy": -100.0,
    }
    w_keys = {
        "industry": f"{key_prefix}_w_ind",
        "board": f"{key_prefix}_w_brd",
        "min_mcap": f"{key_prefix}_w_min_mcap",
        "max_mcap": f"{key_prefix}_w_max_mcap",
        "min_roce": f"{key_prefix}_w_min_roce",
        "min_pe": f"{key_prefix}_w_min_pe",
        "max_pe": f"{key_prefix}_w_max_pe",
        "min_sales_yoy": f"{key_prefix}_w_min_sales",
        "min_pat_yoy": f"{key_prefix}_w_min_pat",
    }
    if f_state_key not in st.session_state:
        st.session_state[f_state_key] = dict(default_filters)

    avail_industries = sorted(x for x in df["Industry"].dropna().unique().tolist() if str(x).strip() and str(x).strip() != "-") if "Industry" in df.columns else []
    avail_boards = sorted(x for x in df["Board"].dropna().unique().tolist() if str(x).strip()) if "Board" in df.columns else []

    # Seed widget keys cleanly from saved defaults (and prune stale multiselect options)
    cur_saved = st.session_state[f_state_key]
    for field, wk in w_keys.items():
        if wk not in st.session_state:
            st.session_state[wk] = cur_saved.get(field, default_filters[field])
    if isinstance(st.session_state[w_keys["industry"]], list):
        st.session_state[w_keys["industry"]] = [x for x in st.session_state[w_keys["industry"]] if x in avail_industries]
    if isinstance(st.session_state[w_keys["board"]], list):
        st.session_state[w_keys["board"]] = [x for x in st.session_state[w_keys["board"]] if x in avail_boards]
    # Clamp max_mcap if previously initialized at legacy 50000 ceiling
    if float(st.session_state[w_keys["max_mcap"]]) > max_mcap_cap:
        st.session_state[w_keys["max_mcap"]] = max_mcap_cap

    def _sync_live_filters() -> None:
        st.session_state[f_state_key] = {
            field: st.session_state.get(wk, default_filters[field]) for field, wk in w_keys.items()
        }
        st.session_state[f"{key_prefix}_fixed_tbl_page"] = 1

    def _reset_all_filters() -> None:
        st.session_state[f_state_key] = dict(default_filters)
        for field, wk in w_keys.items():
            st.session_state[wk] = list(default_filters[field]) if isinstance(default_filters[field], list) else default_filters[field]
        st.session_state[f"{key_prefix}_fixed_tbl_page"] = 1

    cur_f = {field: st.session_state.get(wk, default_filters[field]) for field, wk in w_keys.items()}
    st.session_state[f_state_key] = cur_f

    active_cnt = 0
    if cur_f["industry"]:
        active_cnt += 1
    if cur_f["board"]:
        active_cnt += 1
    if float(cur_f["min_mcap"]) > 0.0 or float(cur_f["max_mcap"]) < max_mcap_cap:
        active_cnt += 1
    if float(cur_f["min_pe"]) > 0.0 or float(cur_f["max_pe"]) < 500.0:
        active_cnt += 1
    if float(cur_f["min_roce"]) > -100.0:
        active_cnt += 1
    if float(cur_f["min_sales_yoy"]) > -100.0 or float(cur_f["min_pat_yoy"]) > -100.0:
        active_cnt += 1

    avail_sorts = [c for c in sort_options if c in df.columns] or [sort_options[0]]
    col_weights = [2.2, 1.15, 0.95, 1.15] if extra_action else [2.5, 1.25, 1.05]
    cols = st.columns(col_weights)
    search_q = cols[0].text_input(
        "Search",
        placeholder=search_placeholder,
        key=f"{key_prefix}_search_q",
        label_visibility="collapsed",
    )
    sort_col = cols[1].selectbox(
        "Sort By",
        avail_sorts,
        index=0,
        key=f"{key_prefix}_sort_by",
        label_visibility="collapsed",
    )
    prev_sort_key = f"{key_prefix}_prev_sort_by"
    if prev_sort_key in st.session_state and st.session_state[prev_sort_key] != sort_col:
        st.session_state.pop(f"{key_prefix}_fixed_tbl_sort_col", None)
    st.session_state[prev_sort_key] = sort_col

    filter_lbl = f"Filters ({active_cnt})" if active_cnt else "Filters"
    with cols[2].popover(filter_lbl, width="stretch"):
        p1, p2 = st.columns(2)
        if avail_industries:
            p1.multiselect("Industry", avail_industries, key=w_keys["industry"], on_change=_sync_live_filters)
        if avail_boards:
            p2.multiselect("Board", avail_boards, key=w_keys["board"], on_change=_sync_live_filters)
        n1, n2, n3 = st.columns(3)
        n1.number_input("Min MCap (Cr)", min_value=0.0, max_value=max_mcap_cap, step=25.0, key=w_keys["min_mcap"], on_change=_sync_live_filters)
        n2.number_input("Max MCap (Cr)", min_value=0.0, max_value=max_mcap_cap, step=50.0, key=w_keys["max_mcap"], on_change=_sync_live_filters)
        n3.number_input("Min ROCE %", min_value=-100.0, max_value=100.0, step=5.0, key=w_keys["min_roce"], on_change=_sync_live_filters)
        n4, n5, n6, n7 = st.columns(4)
        n4.number_input("Min P/E", min_value=0.0, max_value=500.0, step=5.0, key=w_keys["min_pe"], on_change=_sync_live_filters)
        n5.number_input("Max P/E", min_value=0.0, max_value=500.0, step=10.0, key=w_keys["max_pe"], on_change=_sync_live_filters)
        n6.number_input("Min Sales YoY %", min_value=-100.0, max_value=500.0, step=5.0, key=w_keys["min_sales_yoy"], on_change=_sync_live_filters)
        n7.number_input("Min PAT YoY %", min_value=-100.0, max_value=500.0, step=5.0, key=w_keys["min_pat_yoy"], on_change=_sync_live_filters)

        b1, b2 = st.columns(2)
        b1.button("Apply Filters", type="primary", width="stretch", key=f"{key_prefix}_btn_apply", on_click=_sync_live_filters)
        b2.button("Reset", width="stretch", key=f"{key_prefix}_btn_reset", on_click=_reset_all_filters)

    # Re-read live values after widget rendering so filter takes effect in the exact same run
    cur_f = {field: st.session_state.get(wk, default_filters[field]) for field, wk in w_keys.items()}
    st.session_state[f_state_key] = cur_f

    action_clicked = False
    if extra_action:
        lbl, btn_key, help_txt = extra_action
        action_clicked = cols[3].button(lbl, key=btn_key, width="stretch", help=help_txt)

    view = df.copy()
    if search_q.strip():
        ql = search_q.strip().lower()
        mask_q = view["Company"].str.lower().str.contains(ql, na=False) | view["Symbol"].str.lower().str.contains(ql, na=False)
        if "Ticker" in view.columns:
            mask_q |= view["Ticker"].str.lower().str.contains(ql, na=False)
        if "Industry" in view.columns:
            mask_q |= view["Industry"].str.lower().str.contains(ql, na=False)
        view = view[mask_q]

    if cur_f["industry"] and "Industry" in view.columns:
        view = view[view["Industry"].isin(cur_f["industry"])]
    if cur_f["board"] and "Board" in view.columns:
        view = view[view["Board"].isin(cur_f["board"])]
    if "MCap (₹ Cr)" in view.columns:
        mcap_num = pd.to_numeric(view["MCap (₹ Cr)"], errors="coerce")
        min_mc = float(cur_f["min_mcap"])
        max_mc = float(cur_f["max_mcap"])
        if min_mc > 0.0:
            view = view[mcap_num.fillna(-1.0) >= min_mc]
            mcap_num = pd.to_numeric(view["MCap (₹ Cr)"], errors="coerce")
        if max_mc < max_mcap_cap:
            view = view[mcap_num.fillna(999999.0) <= max_mc]
    if "P/E" in view.columns:
        pe_num = pd.to_numeric(view["P/E"], errors="coerce")
        if float(cur_f["min_pe"]) > 0.0:
            view = view[pe_num.fillna(-1.0) >= float(cur_f["min_pe"])]
            pe_num = pd.to_numeric(view["P/E"], errors="coerce")
        if float(cur_f["max_pe"]) < 500.0:
            view = view[pe_num.fillna(999999.0) <= float(cur_f["max_pe"])]
    if "ROCE %" in view.columns and float(cur_f["min_roce"]) > -100.0:
        view = view[pd.to_numeric(view["ROCE %"], errors="coerce").fillna(-999.0) >= float(cur_f["min_roce"])]

    sales_col = next((c for c in ("Qtr Sales Var %", "Qtr Sales YoY %", "Sales Gr %") if c in view.columns), None)
    if sales_col and float(cur_f["min_sales_yoy"]) > -100.0:
        view = view[pd.to_numeric(view[sales_col], errors="coerce").fillna(-999.0) >= float(cur_f["min_sales_yoy"])]
    pat_col = next((c for c in ("Qtr Profit Var %", "Qtr PAT YoY %", "PAT Gr %") if c in view.columns), None)
    if pat_col and float(cur_f["min_pat_yoy"]) > -100.0:
        view = view[pd.to_numeric(view[pat_col], errors="coerce").fillna(-999.0) >= float(cur_f["min_pat_yoy"])]

    if sort_col in view.columns:
        asc = sort_col == "P/E"
        view = view.sort_values(sort_col, ascending=asc, na_position="last").reset_index(drop=True)
    else:
        view = view.reset_index(drop=True)

    active_cnt = 0
    if cur_f["industry"]:
        active_cnt += 1
    if cur_f["board"]:
        active_cnt += 1
    if float(cur_f["min_mcap"]) > 0.0 or float(cur_f["max_mcap"]) < max_mcap_cap:
        active_cnt += 1
    if float(cur_f["min_pe"]) > 0.0 or float(cur_f["max_pe"]) < 500.0:
        active_cnt += 1
    if float(cur_f["min_roce"]) > -100.0:
        active_cnt += 1
    if float(cur_f["min_sales_yoy"]) > -100.0 or float(cur_f["min_pat_yoy"]) > -100.0:
        active_cnt += 1

    if active_cnt or search_q.strip():
        st.caption(f"Showing **{len(view)}** of **{len(df)}** companies matching filters.")

    return view, action_clicked


def _enrich_visible_industries(
    client: ScreenerClient,
    u_view: pd.DataFrame,
    universe: list[UniverseStock],
    page_size: int = 10,
) -> pd.DataFrame:
    """Fill missing Industry names for visible rows strictly from SQLite cache (never blocks UI sorting)."""
    if u_view.empty:
        return u_view
    total_pages = max(1, (len(u_view) + page_size - 1) // page_size)
    cur_page = max(1, min(int(st.session_state.get("uni_fixed_tbl_page", 1)), total_pages))
    start_idx = (cur_page - 1) * page_size
    end_idx = min(start_idx + page_size, len(u_view))

    missing_indices = [
        idx for idx in range(start_idx, end_idx)
        if not str(u_view.at[idx, "Industry"] or "").strip()
    ]
    if not missing_indices:
        return u_view

    uni_by_sym = {u.symbol: u for u in universe}
    updates: dict[str, str] = {}
    for idx in missing_indices:
        sym = str(u_view.at[idx, "Symbol"])
        u_obj = uni_by_sym.get(sym)
        if not u_obj:
            continue
        try:
            page = client.fetch_company_page(u_obj.url_path, cache_only=True)
            if not page:
                continue
            ind_val = str(page.get("industry") or page.get("sector") or "").strip()
            if ind_val:
                u_view.at[idx, "Industry"] = ind_val
                updates[sym] = ind_val
        except Exception:
            pass
    if updates:
        client.save_symbol_industry_map(updates)
    return u_view


def _to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="SME_Scan")
    return buf.getvalue()


def _template_excel_bytes() -> bytes:
    """Create a simple Watchlist Excel template supporting TradingView tickers (Name is optional/auto-resolved)."""
    sample_df = pd.DataFrame(
        [
            {"Ticker": "NSE:AIMTRON", "Name (Optional)": ""},
            {"Ticker": "BSE:VANS", "Name (Optional)": ""},
            {"Ticker": "OPTIVALUE", "Name (Optional)": ""},
            {"Ticker": "544919", "Name (Optional)": ""},
        ]
    )
    guide_df = pd.DataFrame(
        [
            {"Field": "Ticker", "Description": "Paste TradingView tickers (e.g. NSE:AIMTRON, BSE:VANS), plain symbols (OPTIVALUE), or BSE codes (544919)."},
            {"Field": "Name (Optional)", "Description": "Leave blank! Company name, board, and Screener financials are resolved automatically from Ticker."},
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
        if min_roce > -100 and u.roce_pct is not None and u.roce_pct < min_roce:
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


def _save_df_rows_to_watchlist(
    watchlist_store: WatchlistStore,
    df_rows: pd.DataFrame,
    target_list: str,
    bundles: dict[str, CompanyFullData] | None = None,
) -> int:
    """Save every row in `df_rows` into `target_list` without triggering any deep audit."""
    if df_rows.empty or "Symbol" not in df_rows.columns:
        return 0
    bundles = bundles or {}
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    entries: list[dict[str, Any]] = []
    for _, row in df_rows.iterrows():
        sym = str(row.get("Symbol") or "").strip()
        if not sym:
            continue
        b = bundles.get(sym)
        raw_url = str(row.get("Screener URL") or row.get("Screener") or "").strip()
        if b and b.url_path:
            url_path = b.url_path
        elif raw_url.startswith(BASE_URL):
            url_path = raw_url[len(BASE_URL):] or f"/company/{sym}/"
        elif raw_url.startswith("/"):
            url_path = raw_url
        else:
            url_path = f"/company/{sym}/"
        entries.append(
            {
                "symbol": sym,
                "name": str(row.get("Company") or (b.name if b else sym)).strip(),
                "url_path": url_path,
                "board": str(row.get("Board") or (b.exchange_board if b else "SME")).strip(),
                "added_at": now_str,
                "note": "",
            }
        )
    if not entries:
        return 0
    return watchlist_store.upsert_many(entries, list_name=target_list)


def _normalize_and_dedupe_watchlist(
    watchlist_store: WatchlistStore,
    sme_ref: list[UniverseStock],
    bse_id_map: dict[str, str],
    list_name: str | None = None,
) -> list[dict[str, Any]]:
    """Migrate legacy prefixed symbols (e.g. NSE:ABSMARINE, BSE:BAIKAKAJI), deduplicate, and sync SME boards."""
    items = watchlist_store.load(list_name=list_name)
    if not items:
        return []

    uni_by_sym = {u.symbol.upper(): u for u in sme_ref if u.symbol}
    bse_rev: dict[str, str] = {}
    for code, tckr in bse_id_map.items():
        code_s = str(code).strip()
        tckr_u = str(tckr).strip().upper()
        if tckr_u and (tckr_u not in bse_rev or code_s in uni_by_sym):
            bse_rev[tckr_u] = code_s

    cleaned_by_sym: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    changed = False

    for entry in items:
        raw_sym = str(entry.get("symbol", "")).strip().upper()
        if not raw_sym:
            changed = True
            continue
        exch_hint = ""
        tok = raw_sym
        if ":" in raw_sym:
            exch_part, code_part = raw_sym.split(":", 1)
            exch_hint = exch_part.strip().upper()
            tok = code_part.strip().upper()
        if tok.endswith(".0") and tok[:-2].isdigit():
            tok = tok[:-2]

        canon_sym = tok
        if tok in uni_by_sym:
            canon_sym = uni_by_sym[tok].symbol
        elif tok in bse_rev and (exch_hint == "BSE" or bse_rev[tok] in uni_by_sym):
            canon_sym = bse_rev[tok]

        ref = uni_by_sym.get(canon_sym)
        raw_name = str(entry.get("name") or "").strip()
        raw_board = str(entry.get("board") or "").strip()
        raw_url = str(entry.get("url_path") or "").strip()
        note = str(entry.get("note") or "")

        if ref is not None:
            is_placeholder_name = (not raw_name) or raw_name.upper() in {raw_sym, tok, canon_sym} or ":" in raw_name
            new_name = ref.name if is_placeholder_name else raw_name
            new_board = ref.exchange_board
            new_url = ref.url_path
        else:
            new_name = canon_sym if (not raw_name or raw_name.upper() == raw_sym or ":" in raw_name) else raw_name
            new_board = raw_board or "Mainboard"
            new_url = raw_url if (raw_url and ":" not in raw_url) else f"/company/{canon_sym}/"

        if (
            canon_sym != str(entry.get("symbol") or "").strip().upper()
            or new_name != raw_name
            or new_board != raw_board
            or new_url != raw_url
        ):
            changed = True

        norm_entry = {
            **entry,
            "symbol": canon_sym,
            "name": new_name,
            "url_path": new_url,
            "board": new_board,
            "note": note,
        }

        if canon_sym in cleaned_by_sym:
            changed = True
            prev = cleaned_by_sym[canon_sym]
            # Merge note & prefer cleaner company name / SME board
            if note and not prev.get("note"):
                prev["note"] = note
            elif note and prev.get("note") and note != prev["note"] and note not in prev["note"]:
                prev["note"] = f"{prev['note']} | {note}"
            if ref is not None:
                prev["name"] = ref.name
                prev["board"] = ref.exchange_board
                prev["url_path"] = ref.url_path
        else:
            cleaned_by_sym[canon_sym] = norm_entry
            order.append(canon_sym)

    result = [cleaned_by_sym[s] for s in order]
    if changed:
        watchlist_store.save(result, list_name=list_name)
    return result


def render() -> None:
    _init_state()
    client = _get_client()
    if (
        type(client) is not ScreenerClient
        or not hasattr(client, "get_cached_symbol_industry_map")
        or not hasattr(client, "get_bse_scrip_id_map")
        or not hasattr(client, "fetch_shareholder_breakdown")
    ):
        _get_client.clear()
        client = _get_client()
    watchlist_store = WatchlistStore(path="data/watchlist.json")
    audit_mgr = _get_audit_manager()
    if type(audit_mgr) is not BackgroundAuditManager or not hasattr(audit_mgr, "start_batch"):
        _get_audit_manager.clear()
        audit_mgr = _get_audit_manager()
    auto_bhav = _get_auto_bhavcopy_manager()
    if type(auto_bhav) is not AutoBhavcopyManager:
        _get_auto_bhavcopy_manager.clear()
        auto_bhav = _get_auto_bhavcopy_manager()
    bg_state, bg_bundles = audit_mgr.snapshot()
    if bg_bundles:
        new_syms = [s for s in bg_bundles if s not in st.session_state["scanned_bundles"]]
        st.session_state["scanned_bundles"].update(bg_bundles)
        if new_syms:
            _mark_audited_symbols(client, new_syms)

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

    # Auto-restore persisted universe across browser refreshes (skip legacy Upload source)
    if not st.session_state["universe"]:
        restored = _load_active_universe(client)
        if restored and restored[0] != "Upload Excel / CSV":
            r_source, r_label, r_uni = restored
            st.session_state["universe"] = r_uni
            st.session_state["universe_label"] = r_label
            st.session_state["universe_source"] = r_source
            _hydrate_cached_bundles(client, r_uni)
        else:
            try:
                uni = client.fetch_universe("Both (NSE Emerge + BSE SME)")
                _save_active_universe(
                    client,
                    "Both (NSE Emerge + BSE SME)",
                    f"NSE Emerge + BSE SME ({len(uni)})",
                    uni,
                )
                _hydrate_cached_bundles(client, uni)
            except Exception as exc:
                st.warning(f"Could not auto-load SME universe: {exc}")

    # Background auto-sync: check once per day/session for today's Bhavcopy & newly listed IPOs
    if st.session_state["universe"]:
        bhav_upd = auto_bhav.consume_update()
        if bhav_upd:
            b_meta, b_uni, b_new_ipos, b_new_bundles = bhav_upd
            if b_new_bundles:
                st.session_state["scanned_bundles"].update(b_new_bundles)
                _mark_audited_symbols(client, list(b_new_bundles.keys()))
            cur_src = st.session_state.get("universe_source", "Both (NSE Emerge + BSE SME)")
            _save_active_universe(client, cur_src, f"{cur_src} ({len(b_uni)})", b_uni)
            extra = f" · +{len(b_new_ipos)} new SMEs" if b_new_ipos else ""
            st.toast(f"Auto-synced Bhavcopy: NSE {b_meta.get('nse_date') or '—'} · BSE {b_meta.get('bse_date') or '—'}{extra}")
        auto_bhav.maybe_start(
            client,
            st.session_state["universe"],
            source=st.session_state.get("universe_source", "Both (NSE Emerge + BSE SME)"),
        )

    # Clean Sidebar (Excel/CSV upload lives in Watchlist tab; sidebar Data Source is only for market universe)
    with st.sidebar:
        st.markdown("### Universe & Scan")
        source_opts = ["Both (NSE Emerge + BSE SME)", "NSE SME Emerge", "BSE SME", "Custom Screener.in URL"]
        cur_src = st.session_state.get("universe_source", source_opts[0])
        src_idx = source_opts.index(cur_src) if cur_src in source_opts else 0
        source = st.selectbox("Data Source", source_opts, index=src_idx)
        if st.session_state.get("universe_label"):
            st.caption(f"Active list: **{st.session_state['universe_label']}**")
        meta = client.get_snapshot_metadata() if hasattr(client, "get_snapshot_metadata") else {}
        if meta.get("nse_date") or meta.get("bse_date"):
            st.caption(
                f"Auto Bhavcopy: **NSE {meta.get('nse_date') or '—'}** · **BSE {meta.get('bse_date') or '—'}**"
            )
        audit_meta, _ = load_bundled_audited_snapshot()
        if audit_meta.get("count"):
            st.caption(
                f"Pre-Audited Seed: **{audit_meta['count']} SMEs** ({audit_meta.get('generated_at') or 'cached'})"
            )
        if auto_bhav.running and auto_bhav.status_msg:
            st.caption(f"⏳ {auto_bhav.status_msg}")
        elif auto_bhav.status_msg:
            st.caption(f"✅ {auto_bhav.status_msg}")
        else:
            st.caption("Daily auto-sync: checks NSE/BSE after 4:40 PM IST")
        custom_url = ""
        if source == "Custom Screener.in URL":
            custom_url = st.text_input("Screener.in URL", placeholder="https://www.screener.in/screens/...")

        sb_b1, sb_b2 = st.columns(2)
        if sb_b1.button("Sync Bhavcopy", width="stretch", help="Download latest NSE & BSE Bhavcopy prices/listings (~3s)."):
            with st.spinner("Syncing latest NSE & BSE Bhavcopy..."):
                b_meta, updated_uni = client.sync_bhavcopy_fast(st.session_state["universe"], source=source)
                if b_meta.get("nse_date") or b_meta.get("bse_date"):
                    _save_active_universe(client, source, f"{source} ({len(updated_uni)})", updated_uni)
                    st.toast(f"Synced Bhavcopy: NSE {b_meta.get('nse_date') or '—'} · BSE {b_meta.get('bse_date') or '—'}")
                    st.rerun()
                else:
                    st.warning("NSE/BSE Bhavcopy servers did not respond from this host right now.")
        if sb_b2.button("Reload Universe", width="stretch"):
            prog = st.progress(0.0, text="Loading universe...")
            uni = client.fetch_universe(
                source=source,
                custom_screen_url=custom_url,
                force_refresh=True,
                progress_cb=lambda frac, msg: prog.progress(min(1.0, frac), text=msg),
            )
            prog.empty()
            _save_active_universe(client, source, f"{source} ({len(uni)})", uni)
            _hydrate_cached_bundles(client, uni)
            st.rerun()

        st.markdown("---")
        st.markdown("### Strategy & Technical Rules")
        preset_keys = list(STRATEGY_PRESETS.keys())
        preset_name = st.selectbox("Strategy Preset", preset_keys, key="strat_preset_name")
        base = STRATEGY_PRESETS[preset_name]

        def _sync_preset_to_state(p: StrategyPreset) -> None:
            st.session_state["strat_funda_weight"] = float(p.funda_weight)
            st.session_state["strat_req_dema20"] = bool(p.require_above_dema20)
            st.session_state["strat_req_dema200_avail"] = bool(p.require_above_dema200_if_avail)
            st.session_state["strat_req_dma50"] = bool(p.require_above_dma50)
            st.session_state["strat_req_dma200"] = bool(p.require_above_dma200)
            st.session_state["strat_req_50_gt_200"] = bool(p.require_50_gt_200)
            st.session_state["strat_rsi_range"] = (float(p.rsi_min), float(p.rsi_max))
            st.session_state["strat_max_high_dist"] = float(p.max_dist_from_high_pct)
            st.session_state["strat_high_ref_mode"] = str(p.high_reference_mode)
            st.session_state["strat_min_mcap"] = float(p.min_market_cap_cr)
            st.session_state["strat_max_mcap"] = float(p.max_market_cap_cr)
            st.session_state["strat_min_roce"] = float(p.min_roce_pct)
            st.session_state["strat_min_roe"] = float(p.min_roe_pct)
            st.session_state["strat_max_pe"] = float(p.max_pe)
            st.session_state["strat_max_de"] = float(p.max_debt_to_equity)
            st.session_state["strat_min_sales_gr"] = float(p.min_sales_growth_pct)
            st.session_state["strat_min_pat_gr"] = float(p.min_profit_growth_pct)
            st.session_state["strat_min_prom"] = float(p.min_promoter_pct)
            st.session_state["strat_min_cfo_pat"] = float(p.min_cfo_to_pat)
            st.session_state["strat_max_red"] = int(p.max_red_flags)
            st.session_state["strat_min_turnover"] = float(p.min_avg_turnover_lakhs)
            st.session_state["strat_min_deliv"] = float(p.min_delivery_20d_pct)
            st.session_state["strat_min_tf_score"] = float(p.min_techno_funda_score)

        if st.session_state.get("strat_active_preset") != preset_name:
            _sync_preset_to_state(base)
            st.session_state["strat_active_preset"] = preset_name
        st.caption(base.description)

        funda_weight = st.slider("Fundamental Weight", 0.0, 1.0, step=0.05, key="strat_funda_weight")

        req_dema20 = st.checkbox("Price > 20 DEMA", key="strat_req_dema20")
        req_dema200_avail = st.checkbox("Price > 200 DEMA (if data exists)", key="strat_req_dema200_avail")
        rsi_range = st.slider("RSI (14) Range", 0.0, 100.0, step=1.0, key="strat_rsi_range")
        max_high_dist = st.slider("Max % Down from High", 5.0, 100.0, step=5.0, key="strat_max_high_dist")
        high_ref_mode = st.selectbox("High Reference", ["52W or ATH", "52W High Only", "ATH Only"], key="strat_high_ref_mode")

        with st.expander("More Fundamental & Liquidity Filters"):
            st.caption("DMA Trend Filters (used by CANSLIM preset; optional otherwise)")
            req_dma50 = st.checkbox("Price > 50 DMA", key="strat_req_dma50")
            req_dma200 = st.checkbox("Price > 200 DMA (strict)", key="strat_req_dma200")
            req_50_200 = st.checkbox("50 DMA > 200 DMA (Golden Stack)", key="strat_req_50_200")
            st.markdown("---")
            min_mcap = st.number_input("Min Market Cap (₹ Cr)", 0.0, 50000.0, step=25.0, key="strat_min_mcap")
            max_mcap = st.number_input("Max Market Cap (₹ Cr)", 50.0, 50000.0, step=100.0, key="strat_max_mcap")
            min_roce = st.slider("Min ROCE % (-100 = off)", -100.0, 50.0, step=1.0, key="strat_min_roce")
            min_roe = st.slider("Min ROE % (-100 = off)", -100.0, 50.0, step=1.0, key="strat_min_roe")
            max_pe = st.slider("Max P/E (500 = off)", 5.0, 500.0, step=5.0, key="strat_max_pe")
            max_de = st.slider("Max Debt/Equity (20 = off)", 0.0, 20.0, step=0.1, key="strat_max_de")
            min_sales_gr = st.slider("Min Sales Growth % (-100 = off)", -100.0, 100.0, step=2.0, key="strat_min_sales_gr", help="Uses Screener 1-Year TTM Sales Growth % (falls back to 3-Year CAGR % if TTM is blank). Set -100 to turn off.")
            min_pat_gr = st.slider("Min PAT Growth % (-100 = off)", -100.0, 100.0, step=2.0, key="strat_min_pat_gr", help="Uses Screener 1-Year TTM Profit Growth % (falls back to 3-Year CAGR % if TTM is blank). Set -100 to turn off.")
            min_prom = st.slider("Min Promoter Holding %", 0.0, 80.0, step=5.0, key="strat_min_prom")
            min_cfo_pat = st.slider("Min CFO / PAT (-10 = off)", -10.0, 2.0, step=0.1, key="strat_min_cfo_pat")
            max_red = st.slider("Max SME Red Flags", 0, 10, step=1, key="strat_max_red")
            min_turnover = st.slider("Min 20D Turnover (₹L)", 0.0, 200.0, step=5.0, key="strat_min_turnover")
            min_deliv = st.slider("Min 20D Delivery %", 0.0, 90.0, step=5.0, key="strat_min_deliv")
            min_tf_score = st.slider("Min Techno-Funda Score", 0.0, 95.0, step=5.0, key="strat_min_tf_score")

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
            require_above_dma50=req_dma50,
            require_above_dma200=req_dma200,
            require_50_gt_200=req_50_200,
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
    active_bundles = [bundles[u.symbol] for u in universe if u.symbol in bundles] if universe else list(bundles.values())
    all_df = build_scan_dataframe(active_bundles, funda_weight=funda_weight)
    filtered_df = apply_scanner_filters(all_df, custom_preset)

    bse_id_map = client.get_bse_scrip_id_map() if hasattr(client, "get_bse_scrip_id_map") else {}

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("SME Universe", len(universe))
    k2.metric("Deep-Audited", len(all_df))
    k3.metric("Passed Rules", len(filtered_df))
    k4.metric("Zero Red-Flag Picks", int((filtered_df["Red Flags"] == 0).sum()) if not filtered_df.empty else 0)
    top_sym_disp = (
        resolve_display_symbol(filtered_df.iloc[0]["Symbol"], bse_id_map=bse_id_map)
        if not filtered_df.empty
        else ""
    )
    k5.metric("Top Ranked", f"{top_sym_disp} ({filtered_df.iloc[0]['Techno-Funda']})" if not filtered_df.empty else "—")

    # Prominent Quick Audit Bar right on the main canvas
    with st.container(border=True):
        a1, a2, a3, a4, a5, a6 = st.columns([1.1, 0.85, 0.85, 0.8, 0.75, 2.05])
        with a5:
            st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
            audit_all_flag = st.checkbox(
                "Audit All",
                value=False,
                help="Queue EVERY remaining un-audited SME across the full universe (ignores Batch Size & Pre-Filters).",
            )
        pre_sort = a1.selectbox(
            "Audit Priority",
            ["ROCE %", "Qtr Profit Growth %", "Qtr Sales Growth %", "Market Cap", "Default"],
            help="Controls ONLY the queue order for fetching un-audited SMEs in the next batch (does not change already-audited data or sidebar pass/fail rules).",
        )
        pre_roce = a2.number_input(
            "Pre Min ROCE %",
            -100.0,
            60.0,
            12.0,
            2.0,
            disabled=audit_all_flag,
            help="Skip fetching SMEs whose Screener ROCE % is below this floor (new IPOs without ROCE yet are still included).",
        )
        pre_mcap = a3.number_input(
            "Pre Min MCap (Cr)",
            0.0,
            10000.0,
            25.0,
            25.0,
            disabled=audit_all_flag,
            help="Skip fetching tiny companies below this Market Cap in ₹ Cr.",
        )
        scan_n = a4.number_input(
            "Batch Size",
            5,
            max(1000, len(universe)),
            50,
            25,
            disabled=audit_all_flag,
            help="How many remaining un-audited SMEs (including new daily IPOs) to fetch in one click.",
        )

        if audit_all_flag:
            pre_matches = _prefilter_universe(universe, 0.0, 50000.0, -100.0, 500.0, pre_sort)
        else:
            pre_matches = _prefilter_universe(universe, pre_mcap, 50000.0, pre_roce, 500.0, pre_sort)
        pending_matches = [u for u in pre_matches if u.symbol not in bundles]
        target_batch = pending_matches if audit_all_flag else pending_matches[: int(scan_n)]

        with a6:
            st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
            btn_lbl = (
                "Background Audit Running…"
                if bg_state.running
                else (
                    (f"Run Deep Audit (All {len(target_batch)} Remaining)" if audit_all_flag else f"Run Deep Audit ({len(target_batch)} Remaining)")
                    if pending_matches
                    else "All Matching SMEs Audited ✓"
                )
            )
            b_col1, b_col2 = st.columns([1.4, 1.0])
            run_deep = b_col1.button(
                btn_lbl,
                type="primary",
                disabled=bg_state.running or len(target_batch) == 0,
                width="stretch",
            )
            refresh_audited = b_col2.button(
                f"Refresh Audited ({len(active_bundles)})",
                disabled=bg_state.running or len(active_bundles) == 0,
                width="stretch",
                help="Re-fetch live prices and Screener data for already-audited stocks in background.",
            )
        scope_lbl = f"All **{len(pre_matches)}** universe SMEs" if audit_all_flag else f"**{len(pre_matches)}** match pre-filters (incl. new IPOs)"
        st.caption(
            f"**Audit Queue:** {scope_lbl} · **{len(pre_matches) - len(pending_matches)}** already audited · **{len(pending_matches)}** remaining. "
            f"`Audit Priority` picks which **{len(target_batch)}** un-audited SMEs run next (runs in background — safe to switch pages!)."
        )

    if bg_state.running:
        bg1, bg2, bg3 = st.columns([3.2, 0.9, 0.9])
        with bg1:
            st.progress(
                min(1.0, bg_state.completed / max(bg_state.total, 1)),
                text=f"Background Audit: {bg_state.completed}/{bg_state.total} ({bg_state.succeeded} ok) · {bg_state.current_symbol}",
            )
        if bg2.button("Refresh Progress", key="bg_refresh_btn", width="stretch"):
            st.rerun()
        if bg3.button("Stop Audit", key="bg_stop_btn", width="stretch"):
            audit_mgr.request_stop()
            st.rerun()
    elif bg_state.finished_at and bg_state.failed_syms:
        st.warning(
            f"Last audit finished at {bg_state.finished_at}: {bg_state.succeeded} audited, "
            f"{len(bg_state.failed_syms)} skipped ({', '.join(bg_state.failed_syms[:8])}{'...' if len(bg_state.failed_syms) > 8 else ''})."
        )

    if st.session_state.get("audit_warning"):
        st.warning(st.session_state.pop("audit_warning"))

    if run_deep and target_batch:
        audit_mgr.start_batch(target_batch, chart_days=365, force_refresh=False)
        st.rerun()

    if refresh_audited and active_bundles:
        uni_by_sym = {u.symbol: u for u in universe}
        refresh_items = [uni_by_sym[b.symbol] for b in active_bundles if b.symbol in uni_by_sym]
        if refresh_items:
            audit_mgr.start_batch(refresh_items, chart_days=365, force_refresh=True)
            st.rerun()

    wl_names_top = watchlist_store.list_names()
    active_wl_top = watchlist_store.get_active_name()
    active_wl_cnt = len(watchlist_store.load(active_wl_top))
    tab_uni, tab_lead, tab_ind, tab_matrix, tab_deep, tab_wl = st.tabs(
        [
            f"All SMEs ({len(universe)})",
            f"Techno-Funda Passing ({len(filtered_df)})",
            "Industry",
            "Techno-Funda Matrix",
            "Company Deep-Dive",
            f"Watchlist ({active_wl_cnt})",
        ]
    )

    # ---------------- TAB 1: FULL UNIVERSE (ALWAYS POPULATED!) ----------------
    with tab_uni:
        industry_map = client.get_cached_symbol_industry_map()
        uni_df = _universe_to_df(universe, bundles, industry_map=industry_map)
        if uni_df.empty:
            st.info("No SME universe loaded yet. Click **Reload Universe** in the sidebar.")
        else:
            u_view, load_ind_clicked = _apply_table_filter_bar(
                df=uni_df,
                key_prefix="uni",
                sort_options=["ROCE %", "MCap (₹ Cr)", "Qtr Sales Var %", "Qtr Profit Var %", "P/E", "CMP (₹)"],
                search_placeholder="Search across all SMEs (company, symbol, industry)...",
                extra_action=(
                    "Load All Industries",
                    "btn_load_all_ind",
                    "Map Screener industry names across all 690+ SMEs (cached in SQLite).",
                ),
            )
            if load_ind_clicked:
                pbar_ind = st.progress(0.0, text="Mapping Screener industries...")
                industry_map = client.fetch_all_symbol_industries(
                    progress_cb=lambda frac, msg: pbar_ind.progress(min(1.0, frac), text=msg)
                )
                pbar_ind.empty()
                st.rerun()

            uni_cols_spec = [
                {"key": "Ticker", "label": "Symbol", "weight": 0.85, "fmt": "str", "align": "left"},
                {"key": "Company", "label": "Company", "weight": 2.0, "fmt": "str", "align": "left"},
                {"key": "Industry", "label": "Industry", "weight": 1.45, "fmt": "str", "align": "left"},
                {"key": "Board", "label": "Board", "weight": 0.8, "fmt": "str", "align": "left"},
                {"key": "CMP (₹)", "label": "CMP", "weight": 0.75, "fmt": "rs", "align": "right"},
                {"key": "MCap (₹ Cr)", "label": "MCap Cr", "weight": 0.8, "fmt": "cr", "align": "right"},
                {"key": "P/E", "label": "P/E", "weight": 0.55, "fmt": "1f", "align": "right"},
                {"key": "ROCE %", "label": "ROCE", "weight": 0.65, "fmt": "pct", "align": "right"},
                {"key": "Sales Qtr (₹ Cr)", "label": "Sales Qtr", "weight": 0.75, "fmt": "1f", "align": "right"},
                {"key": "Qtr Sales Var %", "label": "Sales YoY", "weight": 0.8, "fmt": "signed_pct", "align": "right"},
                {"key": "NP Qtr (₹ Cr)", "label": "PAT Qtr", "weight": 0.7, "fmt": "1f", "align": "right"},
                {"key": "Qtr Profit Var %", "label": "PAT YoY", "weight": 0.8, "fmt": "signed_pct", "align": "right"},
            ]
            u_view = apply_fixed_table_sort(u_view, "uni_fixed_tbl", uni_cols_spec)
            u_view = _enrich_visible_industries(client, u_view, universe, page_size=10)
            st.caption("Click any column header to sort (A–Z / High–Low), or click any company name to inspect its full Screener dossier.")
            clicked_sym = render_fixed_clickable_table(
                df=u_view,
                columns=uni_cols_spec,
                click_col="Company",
                id_col="Symbol",
                table_key="uni_fixed_tbl",
                page_size=10,
            )
            tv_uni_txt = build_tradingview_watchlist_text(u_view, bundles=bundles, bse_id_map=bse_id_map)
            if tv_uni_txt:
                tv_c1, tv_c2 = st.columns([1.2, 2.8])
                tv_c1.download_button(
                    f"Download TradingView (.txt · {len(u_view)})",
                    data=tv_uni_txt.encode("utf-8"),
                    file_name=f"sme_universe_tradingview_{datetime.now().strftime('%Y%m%d')}.txt",
                    mime="text/plain",
                    key="dl_tv_uni",
                    width="stretch",
                )
                with tv_c2.expander(f"Copy TradingView Watchlist ({len(u_view)} stocks)"):
                    st.code(tv_uni_txt, language=None, wrap_lines=True)

            if clicked_sym:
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
            top_l1, top_l2 = st.columns([2.4, 1.15])
            show_scope = top_l1.radio(
                "View",
                [f"Passed Active Rules ({len(filtered_df)})", f"All Audited ({len(all_df)})"],
                horizontal=True,
            )
            wl_targets = watchlist_store.list_names()
            active_wl = watchlist_store.get_active_name()
            target_idx = wl_targets.index(active_wl) if active_wl in wl_targets else 0
            target_wl_lead = top_l2.selectbox(
                "Target Watchlist",
                wl_targets,
                index=target_idx,
                key="lead_target_wl_select",
                help="Choose which Watchlist (up to 5 lists supported) receives this list when clicking '+ Add List to Watchlist'.",
            )
            view_df = filtered_df if show_scope.startswith("Passed") else all_df
            add_list_clicked = False
            if not view_df.empty:
                view_df, add_list_clicked = _apply_table_filter_bar(
                    df=view_df,
                    key_prefix="lead",
                    sort_options=["Techno-Funda", "ROCE %", "MCap (₹ Cr)", "Sales Gr %", "PAT Gr %", "RSI (14)", "From 52W High %", "P/E"],
                    search_placeholder="Search audited SMEs (company, symbol, industry)...",
                    extra_action=(
                        "+ Add List to Watchlist",
                        "btn_save_lead_wl",
                        "Upload all companies shown below into the selected Watchlist (no extra audit).",
                    ),
                )
            if add_list_clicked and not view_df.empty:
                saved_cnt = _save_df_rows_to_watchlist(watchlist_store, view_df, target_wl_lead, bundles=bundles)
                watchlist_store.set_active_name(target_wl_lead)
                st.session_state["lead_wl_saved_msg"] = f"Added **{saved_cnt}** stocks to **{target_wl_lead}**."
                st.rerun()
            if st.session_state.get("lead_wl_saved_msg"):
                st.success(st.session_state.pop("lead_wl_saved_msg"))
            if view_df.empty:
                st.warning("No audited SMEs matched the active rules. Switch to **All Audited** above or relax a rule in the sidebar.")
            else:
                st.caption("Click any company name below to open its full Screener dossier.")
                lead_cols_spec = [
                    {"key": "Ticker", "label": "Symbol", "weight": 0.85, "fmt": "str", "align": "left"},
                    {"key": "Company", "label": "Company", "weight": 1.95, "fmt": "str", "align": "left"},
                    {"key": "Techno-Funda", "label": "Score", "weight": 0.68, "fmt": "1f", "align": "right"},
                    {"key": "Funda Score", "label": "Funda", "weight": 0.68, "fmt": "1f", "align": "right"},
                    {"key": "Tech Score", "label": "Tech", "weight": 0.65, "fmt": "1f", "align": "right"},
                    {"key": "Setup", "label": "Setup", "weight": 1.32, "fmt": "str", "align": "left"},
                    {"key": "CMP (₹)", "label": "CMP", "weight": 0.8, "fmt": "rs", "align": "right"},
                    {"key": "ROCE %", "label": "ROCE", "weight": 0.72, "fmt": "pct", "align": "right"},
                    {"key": "CFO/PAT", "label": "CFO", "weight": 0.64, "fmt": "1f", "align": "right"},
                    {"key": "vs 20DEMA %", "label": "20D", "weight": 0.74, "fmt": "signed_pct", "align": "right"},
                    {"key": "RSI (14)", "label": "RSI", "weight": 0.58, "fmt": "1f", "align": "right"},
                    {"key": "From 52W High %", "label": "52W", "weight": 0.74, "fmt": "signed_pct", "align": "right"},
                    {"key": "Red Flags", "label": "Flags", "weight": 0.56, "fmt": "int", "align": "right"},
                ]
                clicked_lead = render_fixed_clickable_table(
                    df=view_df,
                    columns=lead_cols_spec,
                    click_col="Company",
                    id_col="Symbol",
                    table_key="lead_fixed_tbl",
                    page_size=10,
                )
                ex1, ex2, ex3 = st.columns([1, 1, 1])
                ex1.download_button("Download CSV", data=view_df.to_csv(index=False).encode("utf-8"), file_name=f"sme_scan_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv", width="stretch")
                ex2.download_button("Download Excel", data=_to_excel_bytes(view_df), file_name=f"sme_scan_{datetime.now().strftime('%Y%m%d')}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
                tv_lead_txt = build_tradingview_watchlist_text(view_df, bundles=bundles, bse_id_map=bse_id_map)
                ex3.download_button(
                    "Download TradingView (.txt)",
                    data=tv_lead_txt.encode("utf-8"),
                    file_name=f"sme_scan_tradingview_{datetime.now().strftime('%Y%m%d')}.txt",
                    mime="text/plain",
                    disabled=not tv_lead_txt,
                    key="dl_tv_lead",
                    width="stretch",
                )
                if tv_lead_txt:
                    with st.expander(f"Copy TradingView Watchlist ({len(view_df)} passing stocks)"):
                        st.code(tv_lead_txt, language=None, wrap_lines=True)

                if clicked_lead and clicked_lead in bundles:
                    st.session_state["selected_symbol"] = clicked_lead
                    render_screener_dossier(
                        client=client,
                        bundle=bundles[clicked_lead],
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
            ic1, ic2, ic3 = st.columns([2.0, 1.2, 0.8])
            ind_q = ic1.text_input("Search Industry", placeholder="e.g. Electronics, Defence, Construction, Chemicals...")
            ind_sort = ic2.selectbox(
                "Sort Industries By",
                ["Sales Growth %", "Wtd Avg ROCE %", "Median 1Y Ret %", "OPM %", "Companies"],
            )
            with ic3:
                st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
                if st.button("Refresh Live", key="btn_refresh_mkt_ind", width="stretch"):
                    with st.spinner("Refreshing Screener industries..."):
                        ind_list = client.fetch_market_industries(force_refresh=True)
                    st.rerun()
            ind_view = ind_df.copy()
            if ind_q.strip():
                ind_view = ind_view[ind_view["Industry"].str.lower().str.contains(ind_q.strip().lower(), na=False)]
            ind_view = ind_view.sort_values(ind_sort, ascending=False, na_position="last").reset_index(drop=True)

            st.caption("Click any industry name below to inspect all listed companies & SMEs inside that industry.")
            ind_cols_spec = [
                {"key": "Industry", "label": "Industry", "weight": 2.4, "fmt": "str", "align": "left"},
                {"key": "Companies", "label": "Firms", "weight": 0.6, "fmt": "int", "align": "right"},
                {"key": "Sales Growth %", "label": "Sales Gr", "weight": 0.85, "fmt": "signed_pct", "align": "right"},
                {"key": "OPM %", "label": "OPM", "weight": 0.7, "fmt": "pct", "align": "right"},
                {"key": "Wtd Avg ROCE %", "label": "ROCE", "weight": 0.75, "fmt": "pct", "align": "right"},
                {"key": "Median 1Y Ret %", "label": "1Y Ret", "weight": 0.8, "fmt": "signed_pct", "align": "right"},
                {"key": "Median P/E", "label": "Med P/E", "weight": 0.75, "fmt": "1f", "align": "right"},
                {"key": "Median MCap (₹ Cr)", "label": "Med MCap", "weight": 0.9, "fmt": "cr", "align": "right"},
                {"key": "Total MCap (₹ Cr)", "label": "Tot MCap", "weight": 1.0, "fmt": "cr", "align": "right"},
            ]
            picked_ind_name = render_fixed_clickable_table(
                df=ind_view,
                columns=ind_cols_spec,
                click_col="Industry",
                id_col="Industry",
                table_key="ind_fixed_tbl",
                page_size=10,
            )

            # Industry Tailwind Chart
            plot_ind = ind_view.dropna(subset=["Sales Growth %", "Wtd Avg ROCE %"]).head(40)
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
                    height=390,
                    template="plotly_white",
                )
                fig_ind.update_traces(textposition="top center", textfont_size=9)
                show_clean_chart(fig_ind, key="ind_tailwind_chart")

            # Drill into clicked Industry
            if picked_ind_name and picked_ind_name in set(ind_view["Industry"]):
                picked_ind = ind_view[ind_view["Industry"] == picked_ind_name].iloc[0]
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
                            "Ticker": resolve_display_symbol(c.symbol, bse_id_map=bse_id_map),
                            "Company": c.name,
                            "Board": board_tag,
                            "CMP (₹)": c.cmp,
                            "MCap (₹ Cr)": c.market_cap_cr,
                            "P/E": c.pe,
                            "ROCE %": c.roce_pct,
                            "Qtr Sales Var %": c.qtr_sales_var_pct,
                            "Qtr Profit Var %": c.qtr_profit_var_pct,
                            "_url_path": c.url_path,
                        }
                    )
                co_df = pd.DataFrame(co_rows)
                if co_df.empty:
                    st.info("No SME stocks found in this industry (uncheck 'SME Board Stocks Only' to see all mainboard & small-cap peers).")
                else:
                    co_df = co_df.sort_values("ROCE %", ascending=False, na_position="last").reset_index(drop=True)
                    st.caption("Click any company name below to open its full Screener dossier.")
                    ind_co_cols_spec = [
                        {"key": "Ticker", "label": "Symbol", "weight": 0.95, "fmt": "str", "align": "left"},
                        {"key": "Company", "label": "Company", "weight": 2.25, "fmt": "str", "align": "left"},
                        {"key": "Board", "label": "Board", "weight": 0.85, "fmt": "str", "align": "left"},
                        {"key": "CMP (₹)", "label": "CMP", "weight": 0.8, "fmt": "rs", "align": "right"},
                        {"key": "MCap (₹ Cr)", "label": "MCap Cr", "weight": 0.9, "fmt": "cr", "align": "right"},
                        {"key": "P/E", "label": "P/E", "weight": 0.6, "fmt": "1f", "align": "right"},
                        {"key": "ROCE %", "label": "ROCE", "weight": 0.75, "fmt": "pct", "align": "right"},
                        {"key": "Qtr Sales Var %", "label": "Sales YoY", "weight": 0.85, "fmt": "signed_pct", "align": "right"},
                        {"key": "Qtr Profit Var %", "label": "PAT YoY", "weight": 0.85, "fmt": "signed_pct", "align": "right"},
                    ]
                    c_sym = render_fixed_clickable_table(
                        df=co_df,
                        columns=ind_co_cols_spec,
                        click_col="Company",
                        id_col="Symbol",
                        table_key="ind_co_fixed_tbl",
                        page_size=10,
                    )
                    if c_sym and c_sym in set(co_df["Symbol"]):
                        c_row = co_df[co_df["Symbol"] == c_sym].iloc[0]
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
                text="Ticker" if "Ticker" in plot_df.columns else "Symbol",
                title="Fundamental vs Technical Matrix (Top-Right = Strong Business + Strong Chart)",
                height=520,
                template="plotly_white",
            )
            fig_mat.update_traces(textposition="top center", textfont_size=10)
            fig_mat.add_vline(x=60, line_dash="dash", line_color="#94A3B8")
            fig_mat.add_hline(y=60, line_dash="dash", line_color="#94A3B8")
            fig_mat.update_xaxes(range=[0, 102])
            fig_mat.update_yaxes(range=[0, 102])
            show_clean_chart(fig_mat, key="tf_matrix_chart")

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
            active_sym = st.selectbox(
                "Company",
                sym_list,
                index=default_idx,
                format_func=lambda s: f"{bundles[s].name} ({resolve_display_symbol(s, bse_id_map=bse_id_map)})",
            )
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
        wl_names = watchlist_store.list_names()
        active_wl_name = watchlist_store.get_active_name()
        wl_hdr_c1, wl_hdr_c2, wl_hdr_c3 = st.columns([1.8, 1.5, 1.3])
        wl_hdr_c1.subheader(f"My Watchlists ({len(wl_names)}/5)")
        chosen_wl = wl_hdr_c2.selectbox(
            "Active Watchlist",
            wl_names,
            index=wl_names.index(active_wl_name) if active_wl_name in wl_names else 0,
            format_func=lambda nm: f"{nm} ({len(watchlist_store.load(nm))})",
            key="wl_active_selector",
            label_visibility="collapsed",
        )
        if chosen_wl != active_wl_name:
            watchlist_store.set_active_name(chosen_wl)
            st.rerun()

        with wl_hdr_c3.popover("Manage Watchlists & Backup", width="stretch"):
            st.caption(f"Create up to **5 watchlists** (`{len(wl_names)}/5` used).")
            new_wl_name = st.text_input("New Watchlist Name", placeholder=f"e.g. Watchlist {len(wl_names) + 1}", key="wl_new_name_in")
            if st.button("Create Watchlist", key="wl_create_btn", disabled=len(wl_names) >= 5 or not new_wl_name.strip(), width="stretch"):
                ok_c, msg_c = watchlist_store.create_list(new_wl_name)
                if ok_c:
                    st.toast(msg_c)
                    st.rerun()
                else:
                    st.warning(msg_c)
            st.markdown("---")
            ren_name = st.text_input("Rename Current", value=active_wl_name, key="wl_ren_in")
            r_b1, r_b2 = st.columns(2)
            if r_b1.button("Rename", key="wl_ren_btn", width="stretch"):
                ok_r, msg_r = watchlist_store.rename_list(active_wl_name, ren_name)
                if ok_r:
                    st.rerun()
                else:
                    st.warning(msg_r)
            if r_b2.button("Delete List", key="wl_del_list_btn", disabled=len(wl_names) <= 1, width="stretch"):
                ok_d, msg_d = watchlist_store.delete_list(active_wl_name)
                if ok_d:
                    st.rerun()
                else:
                    st.warning(msg_d)
            st.markdown("---")
            st.download_button(
                "Download Watchlists Backup (.json)",
                data=watchlist_store.export_backup_json().encode("utf-8"),
                file_name=f"sme_watchlists_backup_{datetime.now().strftime('%Y%m%d')}.json",
                mime="application/json",
                key="wl_backup_dl",
                width="stretch",
                help="Save all watchlists locally; Streamlit Cloud resets temporary disk after sleep unless backed up or connected via WATCHLIST_GIST_TOKEN.",
            )
            rest_up = st.file_uploader("Restore Watchlists Backup (.json)", type=["json"], key="wl_backup_up")
            if rest_up is not None and st.button("Restore from Backup", key="wl_backup_restore_btn", width="stretch"):
                ok_res, msg_res = watchlist_store.import_backup_json(rest_up.read().decode("utf-8", errors="ignore"))
                if ok_res:
                    st.success(msg_res)
                    st.rerun()
                else:
                    st.warning(msg_res)

        with st.container(border=True):
            wu1, wu2, wu3 = st.columns([1.2, 2.0, 1.1])
            wu1.download_button(
                "Download Excel Template (.xlsx)",
                data=_template_excel_bytes(),
                file_name="sme_stock_upload_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="wl_dl_template",
                width="stretch",
            )
            wl_upload = wu2.file_uploader(
                "Upload Excel / CSV / TradingView (.txt) — Ticker only works!",
                type=["xlsx", "xls", "csv", "txt"],
                key="wl_file_uploader",
                label_visibility="collapsed",
                help="Just put TradingView tickers like NSE:AIMTRON or BSE:VANS (no Company Name column needed).",
            )
            with wu3:
                add_wl_btn = st.button(
                    f"Add to {active_wl_name}",
                    type="primary",
                    disabled=wl_upload is None,
                    key="wl_add_upload_btn",
                    width="stretch",
                )

            if add_wl_btn and wl_upload is not None:
                parsed_wl = client.parse_uploaded_file(wl_upload)
                if not parsed_wl:
                    st.warning("No valid stock symbols (NSE Code / BSE Code / Symbol) found in the file.")
                else:
                    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
                    entries = [
                        {
                            "symbol": item.symbol,
                            "name": item.name,
                            "url_path": item.url_path,
                            "board": item.exchange_board,
                            "added_at": now_str,
                            "note": "",
                        }
                        for item in parsed_wl
                    ]
                    added_cnt = watchlist_store.upsert_many(entries, list_name=active_wl_name)
                    st.success(f"Added {added_cnt} stocks to **{active_wl_name}** (no deep audit triggered).")
                    st.rerun()

        try:
            full_sme_ref = client.fetch_universe("Both (NSE Emerge + BSE SME)")
        except Exception:
            full_sme_ref = universe
        wl_items = _normalize_and_dedupe_watchlist(watchlist_store, full_sme_ref, bse_id_map, list_name=active_wl_name)
        if not wl_items:
            st.info("Your watchlist is empty. Upload an Excel/CSV above or save stocks from any table/dossier.")
        else:
            # Build UniverseStock list merged with full NSE-SME + BSE-SME index + cached data
            uni_by_sym = {u.symbol.upper(): u for u in full_sme_ref}
            wl_universe: list[UniverseStock] = []
            for entry in wl_items:
                sym = str(entry.get("symbol", "")).strip().upper()
                if not sym:
                    continue
                if sym in uni_by_sym:
                    wl_universe.append(uni_by_sym[sym])
                else:
                    wl_universe.append(
                        UniverseStock(
                            screener_id="",
                            symbol=sym,
                            name=entry.get("name", sym),
                            url_path=entry.get("url_path", f"/company/{sym}/"),
                            exchange_board=entry.get("board", "Mainboard"),
                        )
                    )

            # Hydrate any cached company details without running any new deep audit
            _hydrate_cached_bundles(client, wl_universe)

            wl_df = _universe_to_df(wl_universe, bundles, industry_map=industry_map)
            # Fill missing CMP/MCap/P/E/ROCE/Industry across all Watchlist rows strictly from SQLite cache
            if not wl_df.empty:
                from sme_scanner.screener_client import parse_number

                wl_by_sym = {u.symbol: u for u in wl_universe}
                wl_ind_updates: dict[str, str] = {}
                for r_idx in range(len(wl_df)):
                    r_sym = str(wl_df.at[r_idx, "Symbol"])
                    needs_info = pd.isna(wl_df.at[r_idx, "CMP (₹)"]) or not str(wl_df.at[r_idx, "Industry"] or "").strip()
                    if needs_info and r_sym in wl_by_sym:
                        try:
                            pg = client.fetch_company_page(wl_by_sym[r_sym].url_path, cache_only=True)
                            if not pg:
                                continue
                            top = pg.get("top_ratios", {})
                            if pg.get("name") and (
                                not str(wl_df.at[r_idx, "Company"] or "").strip()
                                or str(wl_df.at[r_idx, "Company"]) == r_sym
                            ):
                                wl_df.at[r_idx, "Company"] = str(pg["name"]).strip()
                            if pd.isna(wl_df.at[r_idx, "CMP (₹)"]):
                                wl_df.at[r_idx, "CMP (₹)"] = parse_number(top.get("Current Price"))
                            if pd.isna(wl_df.at[r_idx, "MCap (₹ Cr)"]):
                                wl_df.at[r_idx, "MCap (₹ Cr)"] = parse_number(top.get("Market Cap"))
                            if pd.isna(wl_df.at[r_idx, "P/E"]):
                                wl_df.at[r_idx, "P/E"] = parse_number(top.get("Stock P/E"))
                            if pd.isna(wl_df.at[r_idx, "ROCE %"]):
                                wl_df.at[r_idx, "ROCE %"] = parse_number(top.get("ROCE"))
                            if not str(wl_df.at[r_idx, "Industry"] or "").strip():
                                ind_found = str(pg.get("industry") or pg.get("sector") or "").strip()
                                if ind_found:
                                    wl_df.at[r_idx, "Industry"] = ind_found
                                    wl_ind_updates[r_sym] = ind_found
                            q_tbl = pg.get("tables", {}).get("quarters", {})
                            if pd.isna(wl_df.at[r_idx, "Sales Qtr (₹ Cr)"]) and q_tbl:
                                wl_df.at[r_idx, "Sales Qtr (₹ Cr)"] = _last_table_val(q_tbl, "Sales")
                            if pd.isna(wl_df.at[r_idx, "Qtr Sales Var %"]) and q_tbl:
                                wl_df.at[r_idx, "Qtr Sales Var %"] = _last_table_val(q_tbl, "YoY Sales growth")
                            if pd.isna(wl_df.at[r_idx, "NP Qtr (₹ Cr)"]) and q_tbl:
                                wl_df.at[r_idx, "NP Qtr (₹ Cr)"] = _last_table_val(q_tbl, "Net Profit")
                        except Exception:
                            pass
                if wl_ind_updates:
                    client.save_symbol_industry_map(wl_ind_updates)

            wl_view, clear_wl_clicked = _apply_table_filter_bar(
                df=wl_df,
                key_prefix="wl",
                sort_options=["ROCE %", "MCap (₹ Cr)", "Qtr Sales Var %", "Qtr Profit Var %", "P/E", "CMP (₹)"],
                search_placeholder="Search Watchlist (company, symbol, industry)...",
                extra_action=(
                    "Clear Watchlist",
                    "wl_clear_all",
                    "Remove all companies from your Watchlist.",
                ),
            )
            if clear_wl_clicked:
                st.session_state["wl_confirm_clear"] = True
            if st.session_state.get("wl_confirm_clear"):
                with st.container(border=True):
                    cw_msg, cw_yes, cw_no = st.columns([2.6, 1.0, 0.8])
                    cw_msg.warning(f"Clear all **{len(wl_items)}** stocks from **{active_wl_name}**? This cannot be undone.")
                    if cw_yes.button("Yes, Clear All", type="primary", key="wl_confirm_yes", width="stretch"):
                        watchlist_store.clear_all(list_name=active_wl_name)
                        st.session_state["wl_confirm_clear"] = False
                        st.rerun()
                    if cw_no.button("Cancel", key="wl_confirm_no", width="stretch"):
                        st.session_state["wl_confirm_clear"] = False
                        st.rerun()

            missing_wl_syms = [
                str(wl_df.at[idx, "Symbol"])
                for idx in range(len(wl_df))
                if pd.isna(wl_df.at[idx, "CMP (₹)"]) or not str(wl_df.at[idx, "Industry"] or "").strip()
            ]
            if missing_wl_syms and st.button(
                f"Fetch Missing Watchlist Info ({len(missing_wl_syms)} stocks)",
                key="wl_fetch_missing_btn",
                help="Fetch Screener ratios & industry names for Watchlist stocks not yet cached (no deep chart audit).",
            ):
                wl_by_sym = {u.symbol: u for u in wl_universe}
                prog_wl = st.progress(0.0, text="Loading Screener ratios for Watchlist...")
                ind_updates: dict[str, str] = {}
                for i_m, sym_m in enumerate(missing_wl_syms, start=1):
                    u_m = wl_by_sym.get(sym_m)
                    if u_m:
                        try:
                            pg = client.fetch_company_page(u_m.url_path)
                            ind_v = str(pg.get("industry") or pg.get("sector") or "").strip()
                            if ind_v:
                                ind_updates[sym_m] = ind_v
                        except Exception:
                            pass
                    prog_wl.progress(i_m / len(missing_wl_syms), text=f"Loaded {i_m}/{len(missing_wl_syms)}: {sym_m}")
                if ind_updates:
                    client.save_symbol_industry_map(ind_updates)
                prog_wl.empty()
                st.rerun()

            st.caption("Click any company name below to open its full Screener dossier.")
            wl_cols_spec = [
                {"key": "Ticker", "label": "Symbol", "weight": 0.85, "fmt": "str", "align": "left"},
                {"key": "Company", "label": "Company", "weight": 2.0, "fmt": "str", "align": "left"},
                {"key": "Industry", "label": "Industry", "weight": 1.45, "fmt": "str", "align": "left"},
                {"key": "Board", "label": "Board", "weight": 0.8, "fmt": "str", "align": "left"},
                {"key": "CMP (₹)", "label": "CMP", "weight": 0.75, "fmt": "rs", "align": "right"},
                {"key": "MCap (₹ Cr)", "label": "MCap Cr", "weight": 0.8, "fmt": "cr", "align": "right"},
                {"key": "P/E", "label": "P/E", "weight": 0.55, "fmt": "1f", "align": "right"},
                {"key": "ROCE %", "label": "ROCE", "weight": 0.65, "fmt": "pct", "align": "right"},
                {"key": "Sales Qtr (₹ Cr)", "label": "Sales Qtr", "weight": 0.75, "fmt": "1f", "align": "right"},
                {"key": "Qtr Sales Var %", "label": "Sales YoY", "weight": 0.8, "fmt": "signed_pct", "align": "right"},
                {"key": "NP Qtr (₹ Cr)", "label": "PAT Qtr", "weight": 0.7, "fmt": "1f", "align": "right"},
                {"key": "Qtr Profit Var %", "label": "PAT YoY", "weight": 0.8, "fmt": "signed_pct", "align": "right"},
            ]
            wl_clicked = render_fixed_clickable_table(
                df=wl_view,
                columns=wl_cols_spec,
                click_col="Company",
                id_col="Symbol",
                table_key="wl_fixed_tbl",
                page_size=10,
            )

            tv_wl_txt = build_tradingview_watchlist_text(wl_view, bundles=bundles, bse_id_map=bse_id_map)
            if tv_wl_txt:
                w1, w2 = st.columns([1.2, 2.8])
                w1.download_button(
                    f"Download TradingView (.txt · {len(wl_view)})",
                    data=tv_wl_txt.encode("utf-8"),
                    file_name=f"sme_watchlist_tradingview_{datetime.now().strftime('%Y%m%d')}.txt",
                    mime="text/plain",
                    key="dl_tv_wl",
                    width="stretch",
                )
                with w2.expander(f"Copy TradingView Watchlist ({len(wl_view)} stocks)"):
                    st.code(tv_wl_txt, language=None, wrap_lines=True)

            if wl_clicked:
                match_wl = next((x for x in wl_universe if x.symbol == wl_clicked), None)
                if match_wl:
                    if wl_clicked not in st.session_state["scanned_bundles"]:
                        with st.spinner(f"Loading Screener dossier for {match_wl.name}..."):
                            st.session_state["scanned_bundles"][wl_clicked] = scan_single_company(client, match_wl)
                    render_screener_dossier(
                        client=client,
                        bundle=st.session_state["scanned_bundles"][wl_clicked],
                        funda_weight=funda_weight,
                        watchlist_store=watchlist_store,
                        key_prefix="wl_dos",
                    )

            with st.expander(f"Manage Notes & Removals in {active_wl_name} ({len(wl_items)})"):
                for idx, entry in enumerate(wl_items):
                    sym = entry["symbol"]
                    c1, c2, c3 = st.columns([2.5, 2.5, 1])
                    c1.markdown(f"**{entry.get('name', sym)}** (`{resolve_display_symbol(sym, bse_id_map=bse_id_map)}`) · {entry.get('board', '')}")
                    new_note = c2.text_input("Note", value=entry.get("note", ""), key=f"wl_note_{active_wl_name}_{sym}_{idx}", label_visibility="collapsed")
                    if new_note != entry.get("note", ""):
                        entry["note"] = new_note
                        watchlist_store.upsert(entry, list_name=active_wl_name)
                    if c3.button("Remove", key=f"wl_rem_{active_wl_name}_{sym}_{idx}", width="stretch"):
                        watchlist_store.remove(sym, list_name=active_wl_name)
                        st.rerun()
