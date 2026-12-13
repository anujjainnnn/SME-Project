"""Combined Techno-Funda ranking, filtering, and local watchlist storage."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from .fundamental import analyze_fundamentals
from .models import (
    CompanyFullData,
    FundamentalMetrics,
    StrategyPreset,
    TechnicalMetrics,
    UniverseStock,
)
from .screener_client import BASE_URL, ScreenerClient
from .technical import analyze_technicals


def compute_grade(score: float) -> str:
    if score >= 80:
        return "A+"
    if score >= 70:
        return "A"
    if score >= 58:
        return "B"
    if score >= 45:
        return "C"
    return "D"


def scan_single_company(
    client: ScreenerClient,
    item: UniverseStock,
    chart_days: int = 365,
    force_refresh: bool = False,
    cache_only: bool = False,
) -> CompanyFullData:
    """Fetch Screener fundamentals + daily chart + ATH and run Techno-Funda analyzers."""
    page_data = client.fetch_company_page(
        item.url_path, force_refresh=force_refresh, cache_only=cache_only
    )
    screener_id = page_data.get("screener_id") or item.screener_id
    chart_records = client.fetch_chart_series(
        screener_id, days=chart_days, force_refresh=force_refresh, cache_only=cache_only
    )
    funda = analyze_fundamentals(page_data)
    long_term_ath: float | None = None
    if screener_id and len(chart_records) >= 220:
        try:
            long_term_ath = client.fetch_ath_price(
                screener_id, force_refresh=force_refresh, cache_only=cache_only
            )
        except Exception:
            long_term_ath = None
    tech = analyze_technicals(
        chart_records,
        intraday_high_52w=funda.high_52w,
        long_term_ath=long_term_ath,
    )

    return CompanyFullData(
        screener_id=screener_id,
        symbol=item.symbol,
        name=page_data.get("name") or item.name,
        url_path=page_data.get("url_path") or item.url_path,
        exchange_board=item.exchange_board,
        raw_tables=page_data.get("tables", {}),
        chart_df_records=chart_records,
        fundamental=funda,
        technical=tech,
        fetched_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
    )


def serialize_light_bundle(b: CompanyFullData) -> dict[str, Any]:
    """Serialize CompanyFullData without raw tables/daily chart bars for compact GitHub persistence."""
    return {
        "screener_id": b.screener_id,
        "symbol": b.symbol,
        "name": b.name,
        "url_path": b.url_path,
        "exchange_board": b.exchange_board,
        "fundamental": asdict(b.fundamental),
        "technical": asdict(b.technical),
        "fetched_at": b.fetched_at,
    }


def deserialize_light_bundle(rec: dict[str, Any]) -> CompanyFullData:
    """Reconstruct a light CompanyFullData object from bundled audited_snapshot.json.gz."""
    f_raw = rec.get("fundamental") or {}
    t_raw = rec.get("technical") or {}
    return CompanyFullData(
        screener_id=str(rec.get("screener_id") or ""),
        symbol=str(rec.get("symbol") or ""),
        name=str(rec.get("name") or ""),
        url_path=str(rec.get("url_path") or ""),
        exchange_board=str(rec.get("exchange_board") or "SME"),
        raw_tables={},
        chart_df_records=[],
        fundamental=FundamentalMetrics(**f_raw),
        technical=TechnicalMetrics(**t_raw),
        fetched_at=str(rec.get("fetched_at") or ""),
    )


@lru_cache(maxsize=2)
def _load_audited_gz_by_mtime(
    path_str: str, mtime: float
) -> tuple[dict[str, Any], dict[str, CompanyFullData]]:
    _ = mtime
    raw = json.loads(gzip.decompress(Path(path_str).read_bytes()).decode("utf-8"))
    meta = {
        "generated_at": str(raw.get("generated_at") or ""),
        "count": int(raw.get("count") or 0),
    }
    bundles: dict[str, CompanyFullData] = {}
    for rec in raw.get("items", []):
        b = deserialize_light_bundle(rec)
        if b.symbol:
            bundles[b.symbol] = b
    meta["count"] = len(bundles)
    return meta, bundles


def load_bundled_audited_snapshot() -> tuple[dict[str, Any], dict[str, CompanyFullData]]:
    """Load bundled pre-audited SME Techno-Funda scores so cloud sleep never resets Deep-Audited to 0."""
    bundled = Path(__file__).with_name("audited_snapshot.json.gz")
    if not bundled.exists():
        return {"generated_at": "", "count": 0}, {}
    try:
        return _load_audited_gz_by_mtime(str(bundled), bundled.stat().st_mtime)
    except Exception:
        return {"generated_at": "", "count": 0}, {}


def ensure_full_bundle(client: ScreenerClient, bundle: CompanyFullData) -> CompanyFullData:
    """Hydrate raw Screener tables & 365D chart records for a lightweight pre-audited bundle on demand."""
    if bundle.raw_tables and bundle.chart_df_records:
        return bundle
    u_item = UniverseStock(
        screener_id=bundle.screener_id,
        symbol=bundle.symbol,
        name=bundle.name,
        url_path=bundle.url_path or f"/company/{bundle.symbol}/",
        exchange_board=bundle.exchange_board,
    )
    return scan_single_company(client, u_item, chart_days=365, force_refresh=False)


def build_scan_dataframe(
    bundles: list[CompanyFullData],
    funda_weight: float = 0.55,
) -> pd.DataFrame:
    """Flatten CompanyFullData objects into an analytics-ready DataFrame."""
    tech_weight = 1.0 - funda_weight
    rows: list[dict[str, Any]] = []

    for b in bundles:
        f = b.fundamental
        t = b.technical
        tf_score = round(
            f.fundamental_score * funda_weight + t.technical_score * tech_weight, 1
        )
        eff_sales_gr = (
            f.sales_growth_ttm_pct
            if f.sales_growth_ttm_pct is not None
            else f.sales_cagr_3y_pct
        )
        eff_profit_gr = (
            f.profit_growth_ttm_pct
            if f.profit_growth_ttm_pct is not None
            else f.profit_cagr_3y_pct
        )
        cfo_pat = f.cfo_to_pat_3y if f.cfo_to_pat_3y is not None else f.cfo_to_pat_latest
        cmp_val = t.cmp if t.cmp is not None else f.cmp

        rows.append(
            {
                "Symbol": b.symbol,
                "Ticker": resolve_display_symbol(b.symbol),
                "Company": b.name,
                "Board": b.exchange_board,
                "Sector": f.sector or "-",
                "Industry": f.industry or "-",
                "Techno-Funda": tf_score,
                "Grade": compute_grade(tf_score),
                "Funda Score": f.fundamental_score,
                "Tech Score": t.technical_score,
                "Setup": t.setup_label,
                "CMP (₹)": cmp_val,
                "MCap (₹ Cr)": f.market_cap_cr,
                "P/E": f.pe,
                "PEG": f.peg,
                "ROCE %": f.roce_pct,
                "ROE %": f.roe_pct,
                "OPM %": f.opm_latest_pct,
                "OPM Chg (bps)": f.opm_expansion_bps,
                "Sales Gr %": eff_sales_gr,
                "PAT Gr %": eff_profit_gr,
                "Qtr Sales YoY %": f.latest_period_sales_yoy_pct,
                "Qtr PAT YoY %": f.latest_period_pat_yoy_pct,
                "D/E": f.debt_to_equity,
                "CFO/PAT": cfo_pat,
                "Debtor Days": f.debtor_days,
                "Promoter %": f.promoter_holding_pct,
                "Promoter Chg %": f.promoter_change_pct,
                "Inst %": f.institutional_holding_pct,
                "RSI (14)": t.rsi_14,
                "20 DEMA": t.dema20,
                "vs 20DEMA %": t.pct_above_dema20,
                "200 DEMA": t.dema200,
                "vs 200DEMA %": t.pct_above_dema200,
                "vs 50DMA %": t.pct_above_dma50,
                "vs 200DMA %": t.pct_above_dma200,
                "50>200 DMA": t.dma50_above_dma200,
                "52W High (₹)": t.high_52w,
                "ATH (₹)": t.ath_high,
                "From 52W High %": t.pct_from_52w_high,
                "From ATH %": t.pct_from_ath,
                "1M Ret %": t.ret_1m_pct,
                "3M Ret %": t.ret_3m_pct,
                "Vol Ratio": t.vol_ratio_latest,
                "Deliv 5D %": t.avg_delivery_5d_pct,
                "Deliv 20D %": t.avg_delivery_20d_pct,
                "Turnover 20D (₹L)": t.avg_turnover_20d_lakhs,
                "Red Flags": len(f.red_flags),
                "Red Flag Details": " | ".join(f.red_flags) if f.red_flags else "None",
                "Green Flags": " | ".join(f.green_flags) if f.green_flags else "-",
                "Tech Signals": " | ".join(t.signals) if t.signals else "-",
                "Screener URL": f"{BASE_URL}{b.url_path}",
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Techno-Funda", ascending=False).reset_index(drop=True)
    return df


def _check_min(series: pd.Series, threshold: float, inactive_floor: float) -> pd.Series:
    if threshold <= inactive_floor:
        return pd.Series(True, index=series.index)
    return series.notna() & (series >= threshold)


def _check_max(series: pd.Series, threshold: float, inactive_ceil: float) -> pd.Series:
    if threshold >= inactive_ceil:
        return pd.Series(True, index=series.index)
    return series.notna() & (series <= threshold)


def apply_scanner_filters(df: pd.DataFrame, preset: StrategyPreset) -> pd.DataFrame:
    """Filter the scanned DataFrame against active Techno-Funda criteria."""
    if df.empty:
        return df

    mask = pd.Series(True, index=df.index)
    mask &= _check_min(df["MCap (₹ Cr)"], preset.min_market_cap_cr, 0.0)
    mask &= _check_max(df["MCap (₹ Cr)"], preset.max_market_cap_cr, 50000.0)
    mask &= _check_min(df["ROCE %"], preset.min_roce_pct, -100.0)
    mask &= _check_min(df["ROE %"], preset.min_roe_pct, -100.0)
    mask &= _check_max(df["P/E"], preset.max_pe, 500.0)
    mask &= _check_max(df["D/E"], preset.max_debt_to_equity, 20.0)
    mask &= _check_min(df["Sales Gr %"], preset.min_sales_growth_pct, -100.0)
    mask &= _check_min(df["PAT Gr %"], preset.min_profit_growth_pct, -100.0)
    mask &= _check_min(df["Promoter %"], preset.min_promoter_pct, 0.0)
    mask &= _check_min(df["CFO/PAT"], preset.min_cfo_to_pat, -10.0)
    mask &= df["Red Flags"] <= preset.max_red_flags

    if preset.require_above_dema20:
        mask &= df["vs 20DEMA %"].notna() & (df["vs 20DEMA %"] > 0)
    if preset.require_above_dema200_if_avail:
        # Only enforce 200 DEMA if the SME has >= 200 trading days of data
        has_200d = df["vs 200DEMA %"].notna()
        mask &= (~has_200d) | (df["vs 200DEMA %"] > 0)

    if preset.require_above_dma50:
        mask &= df["vs 50DMA %"].notna() & (df["vs 50DMA %"] > 0)
    if preset.require_above_dma200:
        mask &= df["vs 200DMA %"].notna() & (df["vs 200DMA %"] > 0)
    if preset.require_50_gt_200:
        mask &= df["50>200 DMA"] == True  # noqa: E712

    if preset.rsi_min > 0.0:
        mask &= df["RSI (14)"].notna() & (df["RSI (14)"] >= preset.rsi_min)
    if preset.rsi_max < 100.0:
        mask &= df["RSI (14)"].notna() & (df["RSI (14)"] <= preset.rsi_max)

    if preset.max_dist_from_high_pct < 100.0:
        floor = -abs(preset.max_dist_from_high_pct)
        cond_52w = df["From 52W High %"].notna() & (df["From 52W High %"] >= floor)
        cond_ath = df["From ATH %"].notna() & (df["From ATH %"] >= floor)
        if preset.high_reference_mode == "52W High Only":
            mask &= cond_52w
        elif preset.high_reference_mode == "ATH Only":
            mask &= cond_ath
        else:
            mask &= cond_52w | cond_ath

    mask &= _check_min(df["Turnover 20D (₹L)"], preset.min_avg_turnover_lakhs, 0.0)
    mask &= _check_min(df["Deliv 20D %"], preset.min_delivery_20d_pct, 0.0)
    mask &= df["Techno-Funda"] >= preset.min_techno_funda_score

    return df[mask].reset_index(drop=True)


MAX_WATCHLISTS = 5
DEFAULT_WATCHLIST_NAME = "Watchlist 1"


class WatchlistStore:
    """Persist up to 5 named SME watchlists and notes locally (with JSON backup & optional Gist sync)."""

    def __init__(self, path: str | Path = "data/watchlist.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read_store(self) -> dict[str, Any]:
        default_state = {"active": DEFAULT_WATCHLIST_NAME, "lists": {DEFAULT_WATCHLIST_NAME: []}}
        if not self.path.exists():
            # Auto-restore from private GitHub Gist if configured in Streamlit secrets / env
            restored = self._pull_from_gist()
            if restored:
                self._write_store(restored, sync_cloud=False)
                return restored
            return default_state
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return default_state

        # Migrate legacy flat list[dict] format seamlessly into Watchlist 1
        if isinstance(data, list):
            migrated = {"active": DEFAULT_WATCHLIST_NAME, "lists": {DEFAULT_WATCHLIST_NAME: data}}
            self._write_store(migrated, sync_cloud=False)
            return migrated

        if isinstance(data, dict) and isinstance(data.get("lists"), dict):
            lists_clean: dict[str, list[dict[str, Any]]] = {}
            for k, v in data["lists"].items():
                name = str(k).strip()
                if name and isinstance(v, list):
                    lists_clean[name] = v
            if not lists_clean:
                lists_clean = {DEFAULT_WATCHLIST_NAME: []}
            active = str(data.get("active") or "").strip()
            if active not in lists_clean:
                active = next(iter(lists_clean))
            return {"active": active, "lists": lists_clean}
        return default_state

    def _write_store(self, state: dict[str, Any], sync_cloud: bool = True) -> None:
        self.path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        if sync_cloud:
            self._push_to_gist(state)

    @staticmethod
    def _gist_creds() -> tuple[str, str]:
        import os
        token = os.environ.get("WATCHLIST_GIST_TOKEN", "") or os.environ.get("GITHUB_TOKEN", "")
        gist_id = os.environ.get("WATCHLIST_GIST_ID", "")
        try:
            import streamlit as st
            token = token or str(st.secrets.get("WATCHLIST_GIST_TOKEN") or st.secrets.get("GITHUB_TOKEN") or "")
            gist_id = gist_id or str(st.secrets.get("WATCHLIST_GIST_ID") or "")
        except Exception:
            pass
        return token.strip(), gist_id.strip()

    def _pull_from_gist(self) -> dict[str, Any] | None:
        token, gist_id = self._gist_creds()
        if not token or not gist_id:
            return None
        try:
            import requests
            r = requests.get(
                f"https://api.github.com/gists/{gist_id}",
                headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                timeout=8,
            )
            if r.ok:
                files = r.json().get("files") or {}
                f_obj = files.get("sme_watchlists.json") or (next(iter(files.values())) if files else None)
                if f_obj and f_obj.get("content"):
                    parsed = json.loads(f_obj["content"])
                    if isinstance(parsed, dict) and isinstance(parsed.get("lists"), dict):
                        return parsed
        except Exception:
            pass
        return None

    def _push_to_gist(self, state: dict[str, Any]) -> None:
        token, gist_id = self._gist_creds()
        if not token or not gist_id:
            return
        try:
            import requests
            requests.patch(
                f"https://api.github.com/gists/{gist_id}",
                headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                json={"files": {"sme_watchlists.json": {"content": json.dumps(state, indent=2)}}},
                timeout=8,
            )
        except Exception:
            pass

    def list_names(self) -> list[str]:
        return list(self._read_store()["lists"].keys())

    def get_active_name(self) -> str:
        return self._read_store()["active"]

    def set_active_name(self, name: str) -> None:
        state = self._read_store()
        clean = name.strip()
        if clean in state["lists"] and state["active"] != clean:
            state["active"] = clean
            self._write_store(state)

    def create_list(self, name: str) -> tuple[bool, str]:
        state = self._read_store()
        clean = " ".join(name.split()).strip()
        if not clean:
            return False, "Enter a non-empty watchlist name."
        if clean in state["lists"]:
            state["active"] = clean
            self._write_store(state)
            return True, f"Switched to '{clean}'."
        if len(state["lists"]) >= MAX_WATCHLISTS:
            return False, f"Maximum {MAX_WATCHLISTS} watchlists allowed. Rename or delete one first."
        state["lists"][clean] = []
        state["active"] = clean
        self._write_store(state)
        return True, f"Created watchlist '{clean}'."

    def rename_list(self, old_name: str, new_name: str) -> tuple[bool, str]:
        state = self._read_store()
        clean = " ".join(new_name.split()).strip()
        if old_name not in state["lists"]:
            return False, "Watchlist not found."
        if not clean:
            return False, "Name cannot be blank."
        if clean == old_name:
            return True, "No change."
        if clean in state["lists"]:
            return False, f"'{clean}' already exists."
        new_lists: dict[str, list[dict[str, Any]]] = {}
        for k, v in state["lists"].items():
            new_lists[clean if k == old_name else k] = v
        state["lists"] = new_lists
        if state["active"] == old_name:
            state["active"] = clean
        self._write_store(state)
        return True, f"Renamed '{old_name}' to '{clean}'."

    def delete_list(self, name: str) -> tuple[bool, str]:
        state = self._read_store()
        if len(state["lists"]) <= 1:
            return False, "Keep at least 1 watchlist (use Clear Watchlist to empty it)."
        if name not in state["lists"]:
            return False, "Watchlist not found."
        del state["lists"][name]
        if state["active"] not in state["lists"]:
            state["active"] = next(iter(state["lists"]))
        self._write_store(state)
        return True, f"Deleted watchlist '{name}'."

    def load(self, list_name: str | None = None) -> list[dict[str, Any]]:
        state = self._read_store()
        target = list_name if (list_name and list_name in state["lists"]) else state["active"]
        return list(state["lists"].get(target, []))

    def save(self, items: list[dict[str, Any]], list_name: str | None = None) -> None:
        state = self._read_store()
        target = list_name if (list_name and list_name in state["lists"]) else state["active"]
        state["lists"][target] = items
        self._write_store(state)

    def upsert(self, entry: dict[str, Any], list_name: str | None = None) -> None:
        items = self.load(list_name=list_name)
        sym = entry.get("symbol")
        items = [x for x in items if x.get("symbol") != sym]
        items.insert(0, entry)
        self.save(items, list_name=list_name)

    def upsert_many(self, entries: list[dict[str, Any]], list_name: str | None = None) -> int:
        """Add or update multiple watchlist entries in one save; returns total added/updated."""
        items = self.load(list_name=list_name)
        by_sym = {x.get("symbol"): x for x in items if x.get("symbol")}
        order = [x.get("symbol") for x in items if x.get("symbol")]
        for entry in entries:
            sym = entry.get("symbol")
            if not sym:
                continue
            if sym in by_sym:
                # Preserve existing personal note if incoming note is blank
                if not entry.get("note") and by_sym[sym].get("note"):
                    entry["note"] = by_sym[sym]["note"]
                by_sym[sym] = {**by_sym[sym], **entry}
            else:
                by_sym[sym] = entry
                order.append(sym)
        self.save([by_sym[s] for s in order], list_name=list_name)
        return len(entries)

    def remove(self, symbol: str, list_name: str | None = None) -> None:
        items = [x for x in self.load(list_name=list_name) if x.get("symbol") != symbol]
        self.save(items, list_name=list_name)

    def clear_all(self, list_name: str | None = None) -> None:
        self.save([], list_name=list_name)

    def export_backup_json(self) -> str:
        return json.dumps(self._read_store(), indent=2)

    def import_backup_json(self, raw_text: str) -> tuple[bool, str]:
        try:
            data = json.loads(raw_text)
        except Exception as exc:
            return False, f"Invalid JSON backup: {exc}"
        if isinstance(data, list):
            self.save(data)
            return True, f"Restored {len(data)} stocks into {self.get_active_name()}."
        if isinstance(data, dict) and isinstance(data.get("lists"), dict):
            lists_clean: dict[str, list[dict[str, Any]]] = {}
            for k, v in data["lists"].items():
                name = " ".join(str(k).split()).strip()
                if name and isinstance(v, list) and len(lists_clean) < MAX_WATCHLISTS:
                    lists_clean[name] = v
            if not lists_clean:
                return False, "Backup contained no watchlists."
            active = str(data.get("active") or "").strip()
            if active not in lists_clean:
                active = next(iter(lists_clean))
            self._write_store({"active": active, "lists": lists_clean})
            tot = sum(len(v) for v in lists_clean.values())
            return True, f"Restored {len(lists_clean)} watchlist(s) ({tot} total entries)."
        return False, "Unrecognized watchlist backup format."


@lru_cache(maxsize=2)
def _load_bse_json_by_mtime(path_str: str, mtime: float) -> dict[str, str]:
    _ = mtime
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return {str(k).strip(): str(v).strip().upper() for k, v in raw.items() if str(k).strip() and str(v).strip()}
    return {}


def _load_bundled_bse_map() -> dict[str, str]:
    """Load bundled BSE scrip_code -> scrip_id mapping (auto-refreshes when file changes on disk)."""
    bundled = Path(__file__).with_name("bse_scrip_map.json")
    if not bundled.exists():
        return {}
    try:
        return _load_bse_json_by_mtime(str(bundled), bundled.stat().st_mtime)
    except Exception:
        pass
    return {}


def _clean_bse_digits(val: str) -> str:
    """Strip Excel float suffix (e.g. '544919.0') and whitespace from a numeric code."""
    s = str(val or "").strip().upper()
    if "." in s:
        head, tail = s.split(".", 1)
        if head.isdigit() and tail and set(tail) == {"0"}:
            return head
    return s


def _lookup_bse_ticker(code: str, bse_id_map: dict[str, str] | None = None) -> str | None:
    """O(1) lookup of BSE scrip_id without rebuilding the 5,149-entry map per row."""
    if bse_id_map:
        hit = bse_id_map.get(code)
        if hit:
            return str(hit).strip().upper()
    return _load_bundled_bse_map().get(code)


def resolve_display_symbol(symbol: str, bse_id_map: dict[str, str] | None = None) -> str:
    """Resolve numeric BSE scrip codes (e.g. '544919') to readable alphabetic tickers (e.g. 'INFRAX')."""
    sym = _clean_bse_digits(symbol)
    if not sym or sym in {"NAN", "NONE"}:
        return ""
    if ":" in sym:
        exch, code = sym.split(":", 1)
        code_clean = _clean_bse_digits(code)
        if code_clean.isdigit():
            mapped = _lookup_bse_ticker(code_clean, bse_id_map)
            if mapped:
                return f"BSE:{mapped}"
        return f"{exch.strip().upper()}:{code_clean}"
    if sym.isdigit():
        mapped = _lookup_bse_ticker(sym, bse_id_map)
        if mapped:
            return mapped
    return sym


def _sanitize_tv_ticker(ticker: str) -> str:
    """Normalize ticker characters for TradingView symbology (replace & and - with _)."""
    return ticker.strip().upper().replace("&", "_").replace("-", "_")


def format_tradingview_symbol(
    symbol: str,
    board: str = "",
    exchange_tag: str = "",
    bse_id_map: dict[str, str] | None = None,
) -> str:
    """Convert an SME symbol/board pair into TradingView EXCHANGE:SYMBOL format (using alphabetic BSE IDs)."""
    sym = _clean_bse_digits(symbol)
    if not sym or sym in {"NAN", "NONE"}:
        return ""

    if ":" in sym:
        exch, code = sym.split(":", 1)
        exch = exch.strip().upper()
        code_clean = _clean_bse_digits(code)
        if code_clean.isdigit():
            exch = "BSE"
            mapped = _lookup_bse_ticker(code_clean, bse_id_map)
            if mapped:
                code_clean = mapped
        code_clean = _sanitize_tv_ticker(code_clean)
        return f"{exch}:{code_clean}" if exch in {"NSE", "BSE"} and code_clean else ""

    if sym.isdigit():
        resolved = _lookup_bse_ticker(sym, bse_id_map) or sym
        return f"BSE:{_sanitize_tv_ticker(resolved)}"

    tag = str(exchange_tag or "").upper()
    if "NSE:" in tag:
        part = tag.split("NSE:", 1)[1].split("|")[0].strip()
        if part:
            return f"NSE:{_sanitize_tv_ticker(part)}"
    if "BSE:" in tag:
        return f"BSE:{_sanitize_tv_ticker(sym)}"

    board_u = str(board or "").upper()
    if "BSE" in board_u:
        return f"BSE:{_sanitize_tv_ticker(sym)}"
    return f"NSE:{_sanitize_tv_ticker(sym)}"


def build_tradingview_watchlist_text(
    records: pd.DataFrame | list[dict[str, Any]] | list[Any],
    bundles: dict[str, CompanyFullData] | None = None,
    default_board: str = "",
    bse_id_map: dict[str, str] | None = None,
) -> str:
    """Build comma-separated TradingView watchlist .txt content from a DataFrame or item list."""
    entries: list[str] = []
    seen: set[str] = set()

    if isinstance(records, pd.DataFrame):
        if records.empty or "Symbol" not in records.columns:
            return ""
        syms_list = records["Symbol"].tolist()
        boards_list = records["Board"].tolist() if "Board" in records.columns else [default_board] * len(syms_list)
        rows_iter = zip(syms_list, boards_list)
    else:
        rows_iter = (
            (
                item.get("symbol", "") if isinstance(item, dict) else getattr(item, "symbol", ""),
                (
                    item.get("board", default_board)
                    if isinstance(item, dict)
                    else getattr(item, "exchange_board", default_board)
                ),
            )
            for item in records
        )

    for sym, board in rows_iter:
        sym_str = str(sym or "").strip()
        exch_tag = ""
        if bundles and sym_str in bundles:
            exch_tag = bundles[sym_str].fundamental.exchange_tag
        tv_sym = format_tradingview_symbol(
            sym_str, board=str(board or ""), exchange_tag=exch_tag, bse_id_map=bse_id_map
        )
        if tv_sym and tv_sym not in seen:
            seen.add(tv_sym)
            entries.append(tv_sym)

    return ",".join(entries)

