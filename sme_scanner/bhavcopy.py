"""Automated NSE & BSE UDiFF Bhavcopy downloader and daily SME universe synchronizer."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from dataclasses import asdict
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests

from .models import UniverseStock
from .screener_client import ScreenerClient

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}

BSE_HEADERS = {
    "User-Agent": NSE_HEADERS["User-Agent"],
    "Accept": "*/*",
    "Referer": "https://www.bseindia.com/",
}

NSE_SME_SERIES = {"SM", "ST"}
NSE_MAINBOARD_SERIES = {"EQ", "BE", "BZ", "BL"}
BSE_SME_SERIES = {"M", "MT", "MS"}
BSE_MAINBOARD_SERIES = {"A", "B", "T", "X", "XT", "Z"}


def _real_today() -> date:
    """Resolve current date via Screener/HTTP Date header to tolerate local clock skew."""
    try:
        r = requests.head(
            "https://www.screener.in/",
            headers={"User-Agent": NSE_HEADERS["User-Agent"]},
            timeout=8,
        )
        if "Date" in r.headers:
            return parsedate_to_datetime(r.headers["Date"]).date()
    except Exception:
        pass
    return datetime.utcnow().date()


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(str(val).replace(",", "").strip())
        return None if pd.isna(f) else round(f, 2)
    except (TypeError, ValueError):
        return None


def fetch_latest_nse_bhavcopy(max_lookback_days: int = 10) -> tuple[str, pd.DataFrame] | tuple[None, None]:
    """Download the latest available NSE UDiFF CM BhavCopy CSV automatically."""
    ref_day = _real_today()
    for offset in range(max_lookback_days):
        d = ref_day - timedelta(days=offset)
        if d.weekday() >= 5:
            continue
        ds = d.strftime("%Y%m%d")
        url = f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{ds}_F_0000.csv.zip"
        try:
            resp = requests.get(url, headers=NSE_HEADERS, timeout=20)
            if resp.ok and zipfile.is_zipfile(io.BytesIO(resp.content)):
                zf = zipfile.ZipFile(io.BytesIO(resp.content))
                csv_name = zf.namelist()[0]
                df = pd.read_csv(io.BytesIO(zf.read(csv_name)), dtype=str)
                if "TckrSymb" in df.columns and "SctySrs" in df.columns:
                    return d.strftime("%Y-%m-%d"), df
        except Exception:
            continue
    return None, None


def fetch_latest_bse_bhavcopy(max_lookback_days: int = 10) -> tuple[str, pd.DataFrame] | tuple[None, None]:
    """Download the latest available BSE UDiFF CM BhavCopy CSV automatically."""
    ref_day = _real_today()
    for offset in range(max_lookback_days):
        d = ref_day - timedelta(days=offset)
        if d.weekday() >= 5:
            continue
        ds = d.strftime("%Y%m%d")
        url = f"https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ds}_F_0000.CSV"
        try:
            resp = requests.get(url, headers=BSE_HEADERS, timeout=20)
            if resp.ok and b"TckrSymb" in resp.content[:1000]:
                df = pd.read_csv(io.BytesIO(resp.content), dtype=str)
                if "FinInstrmId" in df.columns and "TckrSymb" in df.columns and "SctySrs" in df.columns:
                    return d.strftime("%Y-%m-%d"), df
        except Exception:
            continue
    return None, None


def extract_bhavcopy_sme_universe(
    df_nse: pd.DataFrame | None,
    df_bse: pd.DataFrame | None,
) -> dict[str, Any]:
    """Extract verified SME listings, mainboard migrations, and BSE scrip_code -> ticker mapping."""
    nse_sme_rows: list[dict[str, Any]] = []
    nse_mainboard_syms: set[str] = set()
    nse_isins: set[str] = set()

    if df_nse is not None and not df_nse.empty:
        srs = df_nse["SctySrs"].astype(str).str.strip().str.upper()
        nse_mainboard_syms = set(
            df_nse.loc[srs.isin(NSE_MAINBOARD_SERIES), "TckrSymb"].astype(str).str.strip().str.upper()
        )
        sme_df = df_nse.loc[srs.isin(NSE_SME_SERIES)].copy()
        for _, row in sme_df.iterrows():
            sym = str(row.get("TckrSymb") or "").strip().upper()
            if not sym:
                continue
            isin = str(row.get("ISIN") or "").strip().upper()
            name = " ".join(str(row.get("FinInstrmNm") or sym).split()).title()
            if isin:
                nse_isins.add(isin)
            nse_sme_rows.append(
                {
                    "symbol": sym,
                    "name": name,
                    "board": "NSE-SME",
                    "isin": isin,
                    "cmp": _safe_float(row.get("ClsPric") or row.get("LastPric")),
                }
            )

    bse_sme_rows: list[dict[str, Any]] = []
    bse_mainboard_codes: set[str] = set()
    bse_scrip_map: dict[str, str] = {}

    if df_bse is not None and not df_bse.empty:
        srs = df_bse["SctySrs"].astype(str).str.strip().str.upper()
        bse_mainboard_codes = set(
            df_bse.loc[srs.isin(BSE_MAINBOARD_SERIES), "FinInstrmId"].astype(str).str.strip()
        )
        # Update alphabetic ticker map for ALL BSE equities present in today's Bhavcopy
        for _, row in df_bse.iterrows():
            code = str(row.get("FinInstrmId") or "").strip()
            tckr = str(row.get("TckrSymb") or "").strip().upper()
            if code.isdigit() and tckr:
                bse_scrip_map[code] = tckr

        sme_df = df_bse.loc[srs.isin(BSE_SME_SERIES)].copy()
        for _, row in sme_df.iterrows():
            code = str(row.get("FinInstrmId") or "").strip()
            tckr = str(row.get("TckrSymb") or "").strip().upper()
            isin = str(row.get("ISIN") or "").strip().upper()
            if not code or (isin and isin in nse_isins):
                continue
            name = " ".join(str(row.get("FinInstrmNm") or tckr or code).split()).title()
            bse_sme_rows.append(
                {
                    "symbol": code,
                    "name": name,
                    "board": "BSE-SME",
                    "isin": isin,
                    "cmp": _safe_float(row.get("ClsPric") or row.get("LastPric")),
                }
            )

    return {
        "nse_sme": nse_sme_rows,
        "bse_sme": bse_sme_rows,
        "nse_mainboard_syms": nse_mainboard_syms,
        "bse_mainboard_codes": bse_mainboard_codes,
        "bse_scrip_map": bse_scrip_map,
    }


def merge_screener_with_bhavcopy(
    screener_items: list[UniverseStock],
    bhav: dict[str, Any],
    board_filter: str = "Both (NSE Emerge + BSE SME)",
) -> list[UniverseStock]:
    """Merge Screener pre-audit ratios with official Bhavcopy SMEs (removes migrated Mainboard stocks & adds new SMEs)."""
    nse_main = bhav.get("nse_mainboard_syms", set())
    bse_main = bhav.get("bse_mainboard_codes", set())
    bhav_by_sym: dict[str, dict[str, Any]] = {}
    for rec in bhav.get("nse_sme", []) + bhav.get("bse_sme", []):
        bhav_by_sym[rec["symbol"]] = rec

    merged: dict[str, UniverseStock] = {}
    for item in screener_items:
        sym = str(item.symbol).strip().upper()
        # Drop any stock that Bhavcopy shows migrated to Mainboard
        if item.exchange_board == "NSE-SME" and sym in nse_main and sym not in bhav_by_sym:
            continue
        if item.exchange_board == "BSE-SME" and sym in bse_main and sym not in bhav_by_sym:
            continue
        if sym in bhav_by_sym and bhav_by_sym[sym].get("cmp") is not None:
            item.cmp = bhav_by_sym[sym]["cmp"]
        merged[sym] = item

    # Add active Bhavcopy SMEs that Screener's saved SME tables missed (new IPOs, recent listings, etc.)
    want_nse = board_filter in {"NSE SME Emerge", "Both (NSE Emerge + BSE SME)"}
    want_bse = board_filter in {"BSE SME", "Both (NSE Emerge + BSE SME)"}
    for sym, rec in bhav_by_sym.items():
        if sym in merged:
            continue
        if rec["board"] == "NSE-SME" and not want_nse:
            continue
        if rec["board"] == "BSE-SME" and not want_bse:
            continue
        merged[sym] = UniverseStock(
            screener_id="",
            symbol=sym,
            name=rec["name"],
            url_path=f"/company/{sym}/",
            exchange_board=rec["board"],
            cmp=rec.get("cmp"),
        )

    return list(merged.values())


def run_daily_bhavcopy_sync(
    cache_path: str = "data/sme_cache.db",
    snapshot_path: str | Path | None = None,
    bse_map_path: str | Path | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Fetch latest NSE/BSE Bhavcopies + Screener SME tables and update snapshot & BSE map JSONs."""
    pkg_dir = Path(__file__).resolve().parent
    snap_file = Path(snapshot_path) if snapshot_path else (pkg_dir / "sme_snapshot.json")
    map_file = Path(bse_map_path) if bse_map_path else (pkg_dir / "bse_scrip_map.json")

    if progress_cb:
        progress_cb(0.1, "Downloading latest NSE & BSE Bhavcopy...")
    nse_date, df_nse = fetch_latest_nse_bhavcopy()
    bse_date, df_bse = fetch_latest_bse_bhavcopy()
    bhav = extract_bhavcopy_sme_universe(df_nse, df_bse)

    # Merge new BSE scrip_code -> ticker entries into bse_scrip_map.json
    existing_map: dict[str, str] = {}
    if map_file.exists():
        try:
            loaded = json.loads(map_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_map.update(loaded)
        except Exception:
            pass
    before_map_cnt = len(existing_map)
    existing_map.update(bhav.get("bse_scrip_map", {}))
    if existing_map:
        map_file.write_text(json.dumps(existing_map, indent=2, sort_keys=True), encoding="utf-8")

    # Fetch fresh Screener tables + market industries
    client = ScreenerClient(cache_path=cache_path, min_request_interval_sec=0.35)
    if progress_cb:
        progress_cb(0.35, "Refreshing Screener.in SME ratios & industry stats...")
    screener_items = client.fetch_universe(
        "Both (NSE Emerge + BSE SME)", force_refresh=True, apply_bhavcopy=False
    )
    merged_items = merge_screener_with_bhavcopy(screener_items, bhav, board_filter="Both (NSE Emerge + BSE SME)")

    mkt_inds = client.fetch_market_industries(force_refresh=True)
    sym_inds = client.get_cached_symbol_industry_map()

    snap_payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "bhavcopy_nse_date": nse_date or "",
        "bhavcopy_bse_date": bse_date or "",
        "source": "Both (NSE Emerge + BSE SME)",
        "universe": [asdict(u) for u in merged_items],
        "symbol_industries": sym_inds,
        "market_industries": mkt_inds,
    }
    snap_file.write_text(json.dumps(snap_payload, separators=(",", ":")), encoding="utf-8")

    if progress_cb:
        progress_cb(1.0, f"Synced {len(merged_items)} SMEs (Bhavcopy NSE {nse_date} / BSE {bse_date})")

    return {
        "nse_date": nse_date,
        "bse_date": bse_date,
        "nse_sme_count": len(bhav.get("nse_sme", [])),
        "bse_sme_count": len(bhav.get("bse_sme", [])),
        "screener_raw_count": len(screener_items),
        "merged_count": len(merged_items),
        "bse_map_added": len(existing_map) - before_map_cnt,
        "bse_map_total": len(existing_map),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily NSE + BSE Bhavcopy SME sync")
    parser.add_argument("--sync", action="store_true", help="Download latest Bhavcopies & update snapshot JSONs")
    args = parser.parse_args()
    if args.sync:
        res = run_daily_bhavcopy_sync()
        print("Daily Bhavcopy Sync Complete:", json.dumps(res, indent=2))
