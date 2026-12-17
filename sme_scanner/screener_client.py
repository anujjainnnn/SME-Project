"""Screener.in HTTP client, HTML/JSON parsers, and SQLite disk cache."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

from .models import UniverseStock

BASE_URL = "https://www.screener.in"
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


@lru_cache(maxsize=4)
def _load_json_by_mtime(path_str: str, mtime: float) -> Any:
    """Cache parsed JSON keyed by file mtime so daily Bhavcopy pushes reload automatically."""
    _ = mtime
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def _load_bundled_snapshot() -> dict[str, Any]:
    """Load pre-built universe & market industry seed so cold cloud boots render in <1s."""
    snap_path = Path(__file__).with_name("sme_snapshot.json")
    if not snap_path.exists():
        return {}
    try:
        data = _load_json_by_mtime(str(snap_path), snap_path.stat().st_mtime)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _load_bundled_bse_map() -> dict[str, str]:
    bundled_path = Path(__file__).with_name("bse_scrip_map.json")
    if not bundled_path.exists():
        return {}
    try:
        loaded = _load_json_by_mtime(str(bundled_path), bundled_path.stat().st_mtime)
        if isinstance(loaded, dict):
            return {str(k).strip(): str(v).strip().upper() for k, v in loaded.items() if k and v}
    except Exception:
        pass
    return {}


def parse_number(text: str | float | int | None) -> float | None:
    """Convert Screener display strings like '₹1,886Cr.', '66.9%', '-12.3' into float."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return None if pd.isna(text) else float(text)
    cleaned = str(text).strip()
    if not cleaned or cleaned in {"--", "-", "NA", "N/A", "%", "Cr."}:
        return None
    cleaned = (
        cleaned.replace(",", "")
        .replace("₹", "")
        .replace("Rs.", "")
        .replace("Cr.", "")
        .replace("%", "")
        .strip()
    )
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def extract_symbol_from_url(url_path: str) -> str:
    """Extract Screener ticker/code from '/company/E2ERAIL/consolidated/' -> 'E2ERAIL'."""
    parts = [p for p in url_path.strip("/").split("/") if p]
    if len(parts) >= 2 and parts[0] == "company":
        return parts[1]
    return parts[-1] if parts else url_path


class ScreenerCache:
    """Lightweight SQLite cache for Screener universe, company pages, and charts."""

    def __init__(self, db_path: str | Path = "data/sme_cache.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=15)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_cache (
                    cache_key TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, cache_key: str, max_age_hours: float | None) -> Any | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT fetched_at, payload FROM kv_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if not row:
            return None
        if max_age_hours is not None:
            fetched_dt = datetime.fromisoformat(row[0])
            if datetime.now(timezone.utc) - fetched_dt > timedelta(hours=max_age_hours):
                return None
        return json.loads(row[1])

    def set(self, cache_key: str, category: str, payload: Any) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_cache (cache_key, category, fetched_at, payload)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    category = excluded.category,
                    fetched_at = excluded.fetched_at,
                    payload = excluded.payload
                """,
                (cache_key, category, now_iso, json.dumps(payload)),
            )
            conn.commit()

    def clear_all(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM kv_cache")
            conn.commit()

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT category, COUNT(*) FROM kv_cache GROUP BY category"
            ).fetchall()
        return {cat: cnt for cat, cnt in rows}


class ScreenerClient:
    """Rate-limited client for fetching SME universes, financials, and charts from Screener.in."""

    def __init__(
        self,
        cache_path: str | Path = "data/sme_cache.db",
        min_request_interval_sec: float = 0.35,
    ) -> None:
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        self.cache = ScreenerCache(cache_path)
        self.min_interval = min_request_interval_sec
        self._last_req_ts = 0.0

    def _get(self, url: str, params: dict[str, Any] | None = None) -> requests.Response:
        for attempt in range(5):
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_req_ts = time.monotonic()
            resp = self.session.get(url, params=params, timeout=20)
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                wait_sec = float(retry_after) if (retry_after and retry_after.isdigit()) else (2.5 * (2 ** attempt))
                time.sleep(min(wait_sec, 20.0))
                continue
            resp.raise_for_status()
            return resp
        resp.raise_for_status()
        return resp

    def search_companies(self, query: str) -> list[dict[str, Any]]:
        """Search Screener.in companies by name or ticker."""
        q = query.strip()
        if not q:
            return []
        resp = self._get(f"{BASE_URL}/api/company/search/", params={"q": q})
        data = resp.json()
        return data if isinstance(data, list) else []

    def _parse_table_page(
        self, html: str, exchange_board: str
    ) -> tuple[list[UniverseStock], int]:
        soup = BeautifulSoup(html, "html.parser")
        table = soup.select_one("table.data-table")
        if not table:
            return [], 1

        headers = [
            th.get_text(" ", strip=True).lower()
            for th in table.select("tr th")
        ]
        # Deduplicate repeated header rows if Screener repeats thead every 15 rows
        if headers:
            first_hdr = headers[0]
            try:
                second_idx = headers.index(first_hdr, 1)
                headers = headers[:second_idx]
            except ValueError:
                pass

        col_idx: dict[str, int] = {}
        for idx, h in enumerate(headers):
            if "company" in h or h == "name":
                col_idx["name"] = idx
            elif "cmp" in h:
                col_idx["cmp"] = idx
            elif "p/e" in h:
                col_idx["pe"] = idx
            elif "mar cap" in h:
                col_idx["mcap"] = idx
            elif "div yld" in h:
                col_idx["div_yld"] = idx
            elif "np qtr" in h:
                col_idx["np_qtr"] = idx
            elif "qtr profit var" in h:
                col_idx["qtr_profit_var"] = idx
            elif "sales qtr" in h:
                col_idx["sales_qtr"] = idx
            elif "qtr sales var" in h:
                col_idx["qtr_sales_var"] = idx
            elif "roce" in h:
                col_idx["roce"] = idx

        items: list[UniverseStock] = []
        for tr in table.select("tr[data-row-company-id]"):
            cid = str(tr.get("data-row-company-id") or "").strip()
            tds = tr.select("td")
            a_tag = tr.select_one("a[href^='/company/']")
            if not a_tag or not tds:
                continue
            href = a_tag.get("href", "").strip()
            name = a_tag.get_text(" ", strip=True)
            symbol = extract_symbol_from_url(href)

            def val(key: str) -> float | None:
                i = col_idx.get(key)
                if i is None or i >= len(tds):
                    return None
                return parse_number(tds[i].get_text(" ", strip=True))

            items.append(
                UniverseStock(
                    screener_id=cid,
                    symbol=symbol,
                    name=name,
                    url_path=href,
                    exchange_board=exchange_board,
                    cmp=val("cmp"),
                    pe=val("pe"),
                    market_cap_cr=val("mcap"),
                    div_yield_pct=val("div_yld"),
                    np_qtr_cr=val("np_qtr"),
                    qtr_profit_var_pct=val("qtr_profit_var"),
                    sales_qtr_cr=val("sales_qtr"),
                    qtr_sales_var_pct=val("qtr_sales_var"),
                    roce_pct=val("roce"),
                )
            )

        # Find real pagination max page from href="...?page=N" (ignore limit buttons)
        max_page = 1
        for a in soup.select(".pagination a[href]"):
            href = a.get("href", "")
            parsed = urlparse(href)
            qs = parse_qs(parsed.query)
            if "page" in qs:
                try:
                    p_num = int(qs["page"][0])
                    max_page = max(max_page, p_num)
                except (ValueError, IndexError):
                    pass
        return items, max_page

    def fetch_universe(
        self,
        source: str,
        custom_screen_url: str = "",
        force_refresh: bool = False,
        progress_cb: Callable[[float, str], None] | None = None,
        apply_bhavcopy: bool = True,
    ) -> list[UniverseStock]:
        """Load SME universe from Screener index pages or a custom Screener URL."""
        source_map = {
            "NSE SME Emerge": [("/company/NSMEEMERGE/", "NSE-SME")],
            "BSE SME": [("/company/1146/", "BSE-SME")],
            "Both (NSE Emerge + BSE SME)": [
                ("/company/NSMEEMERGE/", "NSE-SME"),
                ("/company/1146/", "BSE-SME"),
            ],
        }
        if source == "Custom Screener.in URL":
            parsed = urlparse(custom_screen_url.strip())
            path = parsed.path or "/"
            if parsed.query:
                # strip existing page param so we paginate cleanly
                qs = parse_qs(parsed.query)
                qs.pop("page", None)
                if qs:
                    flat = "&".join(f"{k}={v[0]}" for k, v in qs.items())
                    path = f"{path}?{flat}"
            targets = [(path, "Custom-Screen")]
        else:
            targets = source_map.get(source, source_map["NSE SME Emerge"])

        cache_key = f"universe_bhav_v1::{source}::{custom_screen_url.strip()}"
        snap = _load_bundled_snapshot() if (source == "Both (NSE Emerge + BSE SME)" and not custom_screen_url.strip()) else {}
        snap_gen = str(snap.get("generated_at") or "")
        if not force_refresh:
            cached = self.cache.get(cache_key, max_age_hours=6.0)
            if isinstance(cached, dict) and cached.get("items"):
                if not snap_gen or cached.get("generated_at", "") == snap_gen:
                    return [UniverseStock(**row) for row in cached["items"]]
            elif isinstance(cached, list) and cached and not snap_gen:
                return [UniverseStock(**row) for row in cached]
            if snap:
                snap_items = snap.get("universe")
                if isinstance(snap_items, list) and snap_items:
                    self.cache.set(cache_key, "universe", {"generated_at": snap_gen, "items": snap_items})
                    return [UniverseStock(**row) for row in snap_items]

        collected: dict[str, UniverseStock] = {}
        total_targets = len(targets)

        for t_idx, (path, board) in enumerate(targets):
            sep = "&" if "?" in path else "?"
            first_url = f"{BASE_URL}{path}{sep}page=1"
            resp = self._get(first_url)
            page_items, max_page = self._parse_table_page(resp.text, board)
            for item in page_items:
                key = item.screener_id or item.symbol
                if key not in collected:
                    collected[key] = item

            if progress_cb:
                progress_cb(
                    (t_idx + 1 / max(max_page, 1)) / total_targets,
                    f"Loaded {board} page 1/{max_page} ({len(collected)} SMEs)",
                )

            for page in range(2, max_page + 1):
                page_url = f"{BASE_URL}{path}{sep}page={page}"
                p_resp = self._get(page_url)
                more_items, _ = self._parse_table_page(p_resp.text, board)
                if not more_items:
                    break
                for item in more_items:
                    key = item.screener_id or item.symbol
                    if key not in collected:
                        collected[key] = item
                if progress_cb:
                    progress_cb(
                        (t_idx + page / max(max_page, 1)) / total_targets,
                        f"Loaded {board} page {page}/{max_page} ({len(collected)} SMEs)",
                    )

        results = list(collected.values())
        if apply_bhavcopy and force_refresh and source in {"NSE SME Emerge", "BSE SME", "Both (NSE Emerge + BSE SME)"}:
            try:
                from .bhavcopy import (
                    extract_bhavcopy_sme_universe,
                    fetch_latest_bse_bhavcopy,
                    fetch_latest_nse_bhavcopy,
                    merge_screener_with_bhavcopy,
                )

                if progress_cb:
                    progress_cb(0.92, "Cross-checking latest NSE + BSE Bhavcopy...")
                nse_dt, df_n = fetch_latest_nse_bhavcopy()
                bse_dt, df_b = fetch_latest_bse_bhavcopy()
                if df_n is not None or df_b is not None:
                    bhav = extract_bhavcopy_sme_universe(df_n, df_b)
                    prev_uni = [UniverseStock(**r) for r in (snap.get("universe") or [])] if snap else None
                    results = merge_screener_with_bhavcopy(
                        results, bhav, board_filter=source, prev_universe=prev_uni
                    )
                    self.cache.set(
                        "bhavcopy_meta",
                        "state",
                        {"nse_date": nse_dt or "", "bse_date": bse_dt or ""},
                    )
            except Exception:
                pass
        if results:
            self.cache.set(
                cache_key,
                "universe",
                {"generated_at": snap_gen, "items": [vars(r) for r in results]},
            )
        return results

    def get_snapshot_metadata(self) -> dict[str, str]:
        """Return latest synced Bhavcopy trade dates & snapshot timestamp."""
        snap = _load_bundled_snapshot()
        snap_nse = str(snap.get("bhavcopy_nse_date") or "")
        snap_bse = str(snap.get("bhavcopy_bse_date") or "")
        snap_gen = str(snap.get("generated_at") or "")
        live_meta = self.cache.get("bhavcopy_meta", max_age_hours=24.0 * 7.0)
        if isinstance(live_meta, dict) and (live_meta.get("nse_date") or live_meta.get("bse_date")):
            live_nse = str(live_meta.get("nse_date") or "")
            live_bse = str(live_meta.get("bse_date") or "")
            if max(live_nse, live_bse) >= max(snap_nse, snap_bse):
                return {
                    "nse_date": live_nse or snap_nse,
                    "bse_date": live_bse or snap_bse,
                    "generated_at": snap_gen,
                }
        return {
            "nse_date": snap_nse,
            "bse_date": snap_bse,
            "generated_at": snap_gen,
        }

    def sync_bhavcopy_fast(
        self, current_universe: list[UniverseStock], source: str = "Both (NSE Emerge + BSE SME)"
    ) -> tuple[dict[str, str], list[UniverseStock]]:
        """Download latest NSE/BSE Bhavcopies (~2-4s) and update CMPs, BSE IDs & new SME IPOs."""
        from .bhavcopy import (
            extract_bhavcopy_sme_universe,
            fetch_latest_bse_bhavcopy,
            fetch_latest_nse_bhavcopy,
            merge_screener_with_bhavcopy,
        )

        nse_dt, df_n = fetch_latest_nse_bhavcopy()
        bse_dt, df_b = fetch_latest_bse_bhavcopy()
        if df_n is None and df_b is None:
            return {"nse_date": "", "bse_date": ""}, current_universe

        bhav = extract_bhavcopy_sme_universe(df_n, df_b)
        bse_updates = bhav.get("bse_scrip_map") or {}
        if bse_updates:
            cur_map = self.get_bse_scrip_id_map(force_refresh=False)
            cur_map.update(bse_updates)
            self.cache.set("bse_scrip_id_map_v2", "bse_map", cur_map)

        merged = merge_screener_with_bhavcopy(
            current_universe,
            bhav,
            board_filter=source,
            prev_universe=current_universe,
        )
        meta = {"nse_date": nse_dt or "", "bse_date": bse_dt or ""}
        self.cache.set("bhavcopy_meta", "state", meta)
        return meta, merged

    def parse_uploaded_file(self, file_obj: Any) -> list[UniverseStock]:
        """Parse Excel, CSV, or TradingView .txt files; auto-resolve TradingView tickers & company names."""
        filename = str(getattr(file_obj, "name", "") or "").lower()
        raw_bytes: bytes | None = None
        if hasattr(file_obj, "read"):
            raw_bytes = file_obj.read()
            if hasattr(file_obj, "seek"):
                try:
                    file_obj.seek(0)
                except Exception:
                    pass

        import io as _io

        def _clean_cell(val: Any) -> str:
            if val is None or (isinstance(val, float) and pd.isna(val)):
                return ""
            s = str(val).strip()
            if s.lower() in {"", "nan", "none", "nat"}:
                return ""
            if s.endswith(".0") and s[:-2].isdigit():
                s = s[:-2]
            return s

        # Build SME universe + reverse BSE lookup maps first so any TradingView ticker resolves cleanly
        try:
            sme_ref = self.fetch_universe("Both (NSE Emerge + BSE SME)")
        except Exception:
            sme_ref = []
        by_sym: dict[str, UniverseStock] = {s.symbol.upper(): s for s in sme_ref}
        by_name: dict[str, UniverseStock] = {}
        for s in sme_ref:
            norm_nm = re.sub(r"\b(?:limited|ltd\.?|india|pvt\.?)\b", "", s.name.lower())
            norm_nm = re.sub(r"[^a-z0-9]+", "", norm_nm)
            if norm_nm:
                by_name[norm_nm] = s

        bse_fwd = _load_bundled_bse_map()
        bse_rev: dict[str, str] = {}
        for code, tckr in bse_fwd.items():
            # Prefer codes present in our active SME universe if multiple scrip codes share a ticker
            if tckr not in bse_rev or code in by_sym:
                bse_rev[tckr] = code

        raw_rows: list[tuple[str, str, dict[str, Any]]] = []
        if filename.endswith(".txt"):
            txt = (raw_bytes or b"").decode("utf-8", errors="ignore")
            for tok in re.split(r"[,\r\n;]+", txt):
                t = tok.strip()
                if t and not t.lower().startswith(("ticker", "symbol", "tradingview")):
                    raw_rows.append(("", t, {}))
        else:
            buf = _io.BytesIO(raw_bytes) if raw_bytes is not None else file_obj
            if filename.endswith((".xlsx", ".xls")):
                df = pd.read_excel(buf)
            else:
                # Detect single-line comma-separated TradingView watchlist saved as .csv
                txt_preview = (raw_bytes or b"").decode("utf-8", errors="ignore") if raw_bytes is not None else ""
                lines_nonempty = [ln.strip() for ln in txt_preview.splitlines() if ln.strip()]
                if len(lines_nonempty) == 1 and ("NSE:" in lines_nonempty[0].upper() or "BSE:" in lines_nonempty[0].upper()):
                    df = pd.DataFrame({"Ticker": [x.strip() for x in lines_nonempty[0].split(",") if x.strip()]})
                else:
                    df = pd.read_csv(buf)

            # Handle headerless 1-column spreadsheets where row 0 is already a ticker like NSE:AIMTRON
            if len(df.columns) == 1:
                col0 = str(df.columns[0]).strip()
                col0_u = col0.upper()
                known_hdrs = {"TICKER", "SYMBOL", "TRADINGVIEW", "TRADINGVIEW SYMBOL", "NSE CODE", "BSE CODE", "NSE", "BSE", "NAME", "COMPANY"}
                if col0_u not in known_hdrs and (
                    ":" in col0_u or col0_u.isdigit() or col0_u in by_sym or col0_u in bse_rev
                ):
                    df = pd.DataFrame({"Ticker": [col0] + [_clean_cell(v) for v in df.iloc[:, 0].tolist()]})

            cols_lower = {str(c).lower().strip(): c for c in df.columns}
            name_col = cols_lower.get("name") or cols_lower.get("company") or cols_lower.get("company name")
            sym_col = (
                cols_lower.get("ticker")
                or cols_lower.get("symbol")
                or cols_lower.get("tradingview")
                or cols_lower.get("tradingview symbol")
                or cols_lower.get("tv ticker")
                or cols_lower.get("ticker / symbol")
            )
            nse_col = cols_lower.get("nse code") or cols_lower.get("nse")
            bse_col = cols_lower.get("bse code") or cols_lower.get("bse")
            if not any([name_col, sym_col, nse_col, bse_col]) and len(df.columns) >= 1:
                sym_col = df.columns[0]

            for _, row in df.iterrows():
                name_val = _clean_cell(row[name_col]) if name_col else ""
                tok_val = (
                    _clean_cell(row[nse_col]) if nse_col and _clean_cell(row[nse_col]) else ""
                ) or (
                    _clean_cell(row[bse_col]) if bse_col and _clean_cell(row[bse_col]) else ""
                ) or (
                    _clean_cell(row[sym_col]) if sym_col else ""
                )
                extra = {
                    "cmp": parse_number(row.get(cols_lower.get("current price", ""), None)),
                    "pe": parse_number(row.get(cols_lower.get("price to earning", ""), None)),
                    "mcap": parse_number(row.get(cols_lower.get("market capitalization", ""), None)),
                    "roce": parse_number(row.get(cols_lower.get("return on capital employed", ""), None)),
                }
                if tok_val or name_val:
                    raw_rows.append((name_val, tok_val, extra))

        items: list[UniverseStock] = []
        seen_syms: set[str] = set()
        for name, raw_tok, extra in raw_rows:
            tok = raw_tok.upper().strip()
            exch_hint = ""
            if ":" in tok:
                exch_part, code_part = tok.split(":", 1)
                exch_hint = exch_part.strip().upper()
                tok = code_part.strip().upper()
            if tok.endswith(".0") and tok[:-2].isdigit():
                tok = tok[:-2]

            # Match by exact SME symbol, reverse BSE TradingView ticker (e.g. VANS -> 544971), or Company Name
            ref: UniverseStock | None = None
            resolved_sym = tok
            if tok and tok in by_sym:
                ref = by_sym[tok]
                resolved_sym = ref.symbol
            elif tok and tok in bse_rev and (exch_hint == "BSE" or tok not in by_sym):
                mapped_code = bse_rev[tok]
                if mapped_code in by_sym or exch_hint == "BSE":
                    resolved_sym = mapped_code
                    ref = by_sym.get(mapped_code)
            elif not tok and name:
                n_clean = re.sub(r"\b(?:limited|ltd\.?|india|pvt\.?)\b", "", name.lower())
                n_clean = re.sub(r"[^a-z0-9]+", "", n_clean)
                ref = by_name.get(n_clean)
                if ref:
                    resolved_sym = ref.symbol

            if not resolved_sym:
                continue
            if resolved_sym in seen_syms:
                continue
            seen_syms.add(resolved_sym)

            board = ref.exchange_board if ref else "Mainboard"
            url_path = f"/company/{resolved_sym}/"
            item = UniverseStock(
                screener_id="",
                symbol=resolved_sym,
                name=name or (ref.name if ref else tok or resolved_sym),
                url_path=ref.url_path if ref else url_path,
                exchange_board=ref.exchange_board if ref else board,
                cmp=extra.get("cmp"),
                pe=extra.get("pe"),
                market_cap_cr=extra.get("mcap"),
                roce_pct=extra.get("roce"),
            )
            if ref:
                item.screener_id = ref.screener_id
                item.name = name or ref.name
                item.cmp = item.cmp if item.cmp is not None else ref.cmp
                item.pe = item.pe if item.pe is not None else ref.pe
                item.market_cap_cr = item.market_cap_cr if item.market_cap_cr is not None else ref.market_cap_cr
                item.roce_pct = item.roce_pct if item.roce_pct is not None else ref.roce_pct
                item.sales_qtr_cr = ref.sales_qtr_cr
                item.qtr_sales_var_pct = ref.qtr_sales_var_pct
                item.np_qtr_cr = ref.np_qtr_cr
                item.qtr_profit_var_pct = ref.qtr_profit_var_pct
                item.div_yield_pct = ref.div_yield_pct
            elif not name or item.name == item.symbol:
                # Lightweight Screener name/URL resolution for non-SME / mainboard tickers (e.g. NSE:RELIANCE, NSE:KSHINTL)
                try:
                    hits = self.search_companies(tok or resolved_sym)
                    if hits:
                        best = hits[0]
                        item.screener_id = str(best.get("id") or "")
                        if best.get("name"):
                            item.name = str(best["name"]).strip()
                        if best.get("url"):
                            item.url_path = str(best["url"]).strip()
                except Exception:
                    pass
            items.append(item)

        return items

    def parse_uploaded_csv(self, file_obj: Any) -> list[UniverseStock]:
        """Backwards-compatible alias for parse_uploaded_file."""
        return self.parse_uploaded_file(file_obj)

    @staticmethod
    def _parse_section_table(sec: BeautifulSoup | None) -> dict[str, Any]:
        if not sec:
            return {"columns": [], "rows": []}
        table = sec.select_one("table.data-table")
        if not table:
            return {"columns": [], "rows": []}

        columns = [th.get_text(" ", strip=True) for th in table.select("thead th")]
        rows: list[dict[str, Any]] = []
        for tr in table.select("tbody tr"):
            tds = tr.select("td")
            if not tds:
                continue
            label = tds[0].get_text(" ", strip=True)
            if not label or label.lower() == "raw pdf":
                continue
            values = [parse_number(td.get_text(" ", strip=True)) for td in tds[1:]]
            raw_values = [td.get_text(" ", strip=True) for td in tds[1:]]
            rows.append(
                {
                    "label": label,
                    "values": values,
                    "raw_values": raw_values,
                }
            )
        return {"columns": columns[1:] if len(columns) > 1 else columns, "rows": rows}

    @staticmethod
    def _parse_company_html(html: str, url_path: str) -> dict[str, Any]:
        soup = BeautifulSoup(html, "html.parser")
        cid_node = soup.select_one("[data-company-id]")
        screener_id = str(cid_node.get("data-company-id")) if cid_node else ""
        h1 = soup.select_one("h1")
        name = h1.get_text(" ", strip=True) if h1 else extract_symbol_from_url(url_path)

        exchange_tag = ""
        for a in soup.select(".company-links a"):
            txt = " ".join(a.get_text(" ", strip=True).split())
            href = (a.get("href") or "").lower()
            if "nseindia.com" in href or "bseindia.com" in href:
                exchange_tag = txt if not exchange_tag else f"{exchange_tag} | {txt}"

        sector_links = [a.get_text(" ", strip=True) for a in soup.select("#peers p.sub a")]
        sector = sector_links[0] if len(sector_links) >= 1 else ""
        industry = sector_links[1] if len(sector_links) >= 2 else ""

        top_ratios: dict[str, str] = {}
        for li in soup.select("#top-ratios li"):
            k_el = li.select_one(".name")
            v_el = li.select_one(".value")
            if k_el and v_el:
                top_ratios[k_el.get_text(" ", strip=True)] = " ".join(
                    v_el.get_text(" ", strip=True).split()
                )

        pros = [li.get_text(" ", strip=True) for li in soup.select(".pros li")]
        cons = [li.get_text(" ", strip=True) for li in soup.select(".cons li")]

        ranges: dict[str, dict[str, float | None]] = {}
        for rt in soup.select("table.ranges-table"):
            th = rt.select_one("th")
            if not th:
                continue
            title = th.get_text(" ", strip=True)
            kv: dict[str, float | None] = {}
            for tr in rt.select("tr"):
                tds = tr.select("td")
                if len(tds) == 2:
                    k = tds[0].get_text(" ", strip=True).rstrip(":")
                    kv[k] = parse_number(tds[1].get_text(" ", strip=True))
            ranges[title] = kv

        tables: dict[str, Any] = {}
        for sec_id in ["quarters", "profit-loss", "balance-sheet", "cash-flow", "ratios"]:
            tables[sec_id] = ScreenerClient._parse_section_table(
                soup.select_one(f"section#{sec_id}")
            )

        # Shareholding: Screener renders quarterly + yearly tabs; take quarterly first
        shp_sec = soup.select_one("section#shareholding #quarterly-shp") or soup.select_one(
            "section#shareholding"
        )
        tables["shareholding"] = ScreenerClient._parse_section_table(shp_sec)

        return {
            "screener_id": screener_id,
            "name": name,
            "url_path": url_path,
            "exchange_tag": exchange_tag,
            "sector": sector,
            "industry": industry,
            "top_ratios": top_ratios,
            "pros": pros,
            "cons": cons,
            "ranges": ranges,
            "tables": tables,
        }

    @staticmethod
    def _has_populated_ratios(parsed: dict[str, Any] | None) -> bool:
        if not isinstance(parsed, dict):
            return False
        top = parsed.get("top_ratios") or {}
        has_mcap = parse_number(top.get("Market Cap")) is not None
        has_cmp = parse_number(top.get("Current Price")) is not None
        has_pe = parse_number(top.get("Stock P/E")) is not None
        return has_mcap or has_cmp or has_pe

    def fetch_company_page(
        self, url_path: str, force_refresh: bool = False, cache_only: bool = False
    ) -> dict[str, Any]:
        """Fetch & parse a Screener company page, falling back to standalone if consolidated lacks P&L or ratios."""
        clean_path = url_path if url_path.startswith("/") else f"/{url_path}"
        if not clean_path.endswith("/"):
            clean_path += "/"

        standalone_path = clean_path.replace("/consolidated/", "/") if "/consolidated/" in clean_path else clean_path
        cache_key = f"company::{clean_path}"
        standalone_key = f"company::{standalone_path}"

        if cache_only:
            cached = self.cache.get(cache_key, max_age_hours=None)
            if cached and (self._has_populated_ratios(cached) or standalone_path == clean_path):
                return cached
            if standalone_path != clean_path:
                s_cached = self.cache.get(standalone_key, max_age_hours=None)
                if s_cached:
                    return s_cached
            return cached or {}

        if not force_refresh:
            cached = self.cache.get(cache_key, max_age_hours=12.0)
            if cached:
                pl_c = (cached.get("tables") or {}).get("profit-loss", {}).get("rows", [])
                if (pl_c and self._has_populated_ratios(cached)) or standalone_path == clean_path:
                    return cached
                if standalone_path != clean_path:
                    s_cached = self.cache.get(standalone_key, max_age_hours=12.0)
                    if s_cached and self._has_populated_ratios(s_cached):
                        return s_cached

        resp = self._get(f"{BASE_URL}{clean_path}")
        parsed = self._parse_company_html(resp.text, clean_path)

        # Fallback to standalone whenever consolidated lacks P&L rows OR top ratios (e.g. TEAMTECH)
        pl_rows = parsed["tables"].get("profit-loss", {}).get("rows", [])
        if standalone_path != clean_path and (not pl_rows or not self._has_populated_ratios(parsed)):
            try:
                s_resp = self._get(f"{BASE_URL}{standalone_path}")
                s_parsed = self._parse_company_html(s_resp.text, standalone_path)
                s_pl = s_parsed["tables"].get("profit-loss", {}).get("rows", [])
                if self._has_populated_ratios(s_parsed) or (s_pl and not pl_rows):
                    parsed = s_parsed
                    self.cache.set(standalone_key, "company", parsed)
            except Exception:
                pass

        self.cache.set(cache_key, "company", parsed)
        return parsed

    def fetch_chart_series(
        self,
        screener_id: str,
        days: int = 365,
        force_refresh: bool = False,
        cache_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch daily Price, 50 DMA, 200 DMA, Volume, and Delivery % from Screener chart API."""
        if not screener_id:
            return []
        cache_key = f"chart::{screener_id}::{days}"
        if cache_only:
            return self.cache.get(cache_key, max_age_hours=None) or []
        if not force_refresh:
            cached = self.cache.get(cache_key, max_age_hours=4.0)
            if cached is not None:
                return cached

        url = f"{BASE_URL}/api/company/{screener_id}/chart/"
        resp = self._get(
            url, params={"q": "Price-DMA50-DMA200-Volume", "days": str(days)}
        )
        data = resp.json()
        datasets = data.get("datasets", [])

        by_date: dict[str, dict[str, Any]] = {}
        for ds in datasets:
            metric = ds.get("metric")
            for entry in ds.get("values", []):
                if not entry or len(entry) < 2:
                    continue
                dt = str(entry[0])
                rec = by_date.setdefault(
                    dt,
                    {
                        "date": dt,
                        "price": None,
                        "dma50": None,
                        "dma200": None,
                        "volume": None,
                        "delivery_pct": None,
                    },
                )
                val = parse_number(entry[1])
                if metric == "Price":
                    rec["price"] = val
                elif metric == "DMA50":
                    rec["dma50"] = val
                elif metric == "DMA200":
                    rec["dma200"] = val
                elif metric == "Volume":
                    rec["volume"] = val
                    if len(entry) >= 3 and isinstance(entry[2], dict):
                        rec["delivery_pct"] = parse_number(entry[2].get("delivery"))

        records = sorted(by_date.values(), key=lambda x: x["date"])
        if records:
            self.cache.set(cache_key, "chart", records)
        return records

    def fetch_ohlc_series(
        self,
        symbol: str,
        exchange_board: str = "",
        days: int = 365,
        url_path: str = "",
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch daily OHLC candlesticks via Groww (NSE & BSE SME) with Yahoo Finance fallback."""
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz

        sym = str(symbol or "").strip().upper()
        if not sym:
            return []
        cache_key = f"ohlc_v3::{sym}::{days}"
        if not force_refresh:
            cached = self.cache.get(cache_key, max_age_hours=2.0)
            if cached is not None:
                return cached

        bse_map = self.get_bse_scrip_id_map(force_refresh=False)
        rev_bse = {str(v).strip().upper(): str(k).strip() for k, v in bse_map.items() if v}
        url_sym = extract_symbol_from_url(url_path).strip().upper() if url_path else ""
        board_up = str(exchange_board or "").upper()
        ist = _tz(_td(hours=5, minutes=30))

        # Build prioritized (exchange, symbol) candidates for Groww
        groww_candidates: list[tuple[str, str]] = []
        bse_code = sym if sym.isdigit() else (url_sym if url_sym.isdigit() else rev_bse.get(sym, ""))
        nse_sym = bse_map.get(sym, "") if sym.isdigit() else sym

        if "BSE" in board_up or sym.isdigit():
            if bse_code:
                groww_candidates.append(("BSE", bse_code))
            groww_candidates.append(("BSE", sym))
            if nse_sym:
                groww_candidates.append(("NSE", nse_sym))
            if url_sym and url_sym not in {sym, bse_code, nse_sym}:
                groww_candidates.append(("BSE" if url_sym.isdigit() else "NSE", url_sym))
        else:
            groww_candidates.append(("NSE", sym))
            if url_sym and url_sym != sym:
                groww_candidates.append(("BSE" if url_sym.isdigit() else "NSE", url_sym))
            if bse_code:
                groww_candidates.append(("BSE", bse_code))
            groww_candidates.append(("BSE", sym))

        # Deduplicate while preserving priority
        seen_cands: set[tuple[str, str]] = set()
        groww_unique: list[tuple[str, str]] = []
        for ex, cd in groww_candidates:
            if cd and (ex, cd) not in seen_cands:
                seen_cands.add((ex, cd))
                groww_unique.append((ex, cd))

        by_date: dict[str, dict[str, Any]] = {}
        ranges_to_fetch = ["all", "1y"] if days >= 365 else ["1y"]
        for ex, cd in groww_unique:
            matched_here = False
            for rng in ranges_to_fetch:
                try:
                    resp = requests.get(
                        f"https://groww.in/v1/api/charting_service/v2/chart/exchange/{ex}/segment/CASH/{cd}/{rng}",
                        params={"intervalInDays": "1", "minimal": "false"},
                        headers={
                            "User-Agent": DEFAULT_HEADERS["User-Agent"],
                            "Accept": "application/json, text/plain, */*",
                            "Referer": "https://groww.in/",
                        },
                        timeout=6,
                    )
                    if not resp.ok:
                        continue
                    candles = resp.json().get("candles") or []
                    if not candles:
                        continue
                    matched_here = True
                    for item in candles:
                        if not isinstance(item, (list, tuple)) or len(item) < 5:
                            continue
                        ts, o, h, l, c = item[0], item[1], item[2], item[3], item[4]
                        v = item[5] if len(item) >= 6 else 0
                        if None in (ts, o, h, l, c):
                            continue
                        o_f, h_f, l_f, c_f = float(o), float(h), float(l), float(c)
                        if min(o_f, h_f, l_f, c_f) <= 0:
                            continue
                        d_str = _dt.fromtimestamp(int(ts), tz=ist).strftime("%Y-%m-%d")
                        by_date[d_str] = {
                            "date": d_str,
                            "open": round(o_f, 2),
                            "high": round(max(h_f, o_f, c_f), 2),
                            "low": round(min(l_f, o_f, c_f), 2),
                            "close": round(c_f, 2),
                            "volume": int(v or 0),
                        }
                except Exception:
                    continue
            if matched_here and by_date:
                break

        ohlc_rows = sorted(by_date.values(), key=lambda x: x["date"])

        # Fallback 2: Moneycontrol TradingView UDF API (covers NSE symbols & BSE scrip codes)
        if not ohlc_rows:
            import time as _tm

            mc_cands: list[str] = []
            for cd in [bse_code, sym, url_sym, nse_sym]:
                if cd and cd not in mc_cands:
                    mc_cands.append(cd)
            to_ts = int(_tm.time()) + 86400
            from_ts = to_ts - (max(days, 365) * 4 * 86400)
            mc_headers = {
                "User-Agent": DEFAULT_HEADERS["User-Agent"],
                "Accept": "application/json",
                "Referer": "https://www.moneycontrol.com/",
            }
            for mcsym in mc_cands:
                try:
                    resp = requests.get(
                        "https://priceapi.moneycontrol.com/techCharts/indianMarket/stock/history",
                        params={
                            "symbol": mcsym,
                            "resolution": "1D",
                            "from": str(from_ts),
                            "to": str(to_ts),
                            "countback": "1500",
                            "currencyCode": "INR",
                        },
                        headers=mc_headers,
                        timeout=6,
                    )
                    if not resp.ok or not resp.text.strip().startswith("{"):
                        continue
                    mc_data = resp.json()
                    if mc_data.get("s") != "ok":
                        continue
                    ts_l = mc_data.get("t") or []
                    o_l = mc_data.get("o") or []
                    h_l = mc_data.get("h") or []
                    l_l = mc_data.get("l") or []
                    c_l = mc_data.get("c") or []
                    v_l = mc_data.get("v") or []
                    mc_by_date: dict[str, dict[str, Any]] = {}
                    for i, ts in enumerate(ts_l):
                        if ts is None or i >= len(c_l) or c_l[i] is None:
                            continue
                        o_v = o_l[i] if i < len(o_l) else None
                        h_v = h_l[i] if i < len(h_l) else None
                        l_v = l_l[i] if i < len(l_l) else None
                        c_v = c_l[i]
                        v_v = v_l[i] if i < len(v_l) else 0
                        if None in (o_v, h_v, l_v, c_v):
                            continue
                        o_f, h_f, l_f, c_f = float(o_v), float(h_v), float(l_v), float(c_v)
                        if min(o_f, h_f, l_f, c_f) <= 0:
                            continue
                        d_str = _dt.fromtimestamp(int(ts), tz=ist).strftime("%Y-%m-%d")
                        mc_by_date[d_str] = {
                            "date": d_str,
                            "open": round(o_f, 2),
                            "high": round(max(h_f, o_f, c_f), 2),
                            "low": round(min(l_f, o_f, c_f), 2),
                            "close": round(c_f, 2),
                            "volume": int(v_v or 0),
                        }
                    if mc_by_date:
                        ohlc_rows = sorted(mc_by_date.values(), key=lambda x: x["date"])
                        break
                except Exception:
                    continue

        # Fallback 3: Yahoo Finance if Groww & Moneycontrol returned nothing
        if not ohlc_rows:
            y_candidates: list[str] = []
            if "BSE" in board_up or sym.isdigit():
                tckr = bse_map.get(sym) if sym.isdigit() else None
                if tckr:
                    y_candidates.append(f"{tckr}.BO")
                y_candidates.append(f"{sym}.BO")
                if tckr:
                    y_candidates.append(f"{tckr}.NS")
            else:
                y_candidates.append(f"{sym}.NS")
                y_candidates.append(f"{sym}.BO")

            range_str = "2y" if days > 365 else "1y"
            for ysym in y_candidates:
                try:
                    resp = requests.get(
                        f"https://query1.finance.yahoo.com/v8/finance/chart/{ysym}",
                        params={"range": range_str, "interval": "1d"},
                        headers={
                            "User-Agent": DEFAULT_HEADERS["User-Agent"],
                            "Accept": "application/json, text/plain, */*",
                            "Referer": "https://groww.in/",
                        },
                        timeout=4,
                    )
                    if not resp.ok:
                        continue
                    res_list = (resp.json().get("chart") or {}).get("result") or []
                    if not res_list:
                        continue
                    res0 = res_list[0]
                    ts_list = res0.get("timestamp") or []
                    quote = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
                    opens = quote.get("open") or []
                    highs = quote.get("high") or []
                    lows = quote.get("low") or []
                    closes = quote.get("close") or []
                    vols = quote.get("volume") or []
                    seen_dt: set[str] = set()
                    for i, ts in enumerate(ts_list):
                        if ts is None or i >= len(closes) or closes[i] is None:
                            continue
                        o = opens[i] if i < len(opens) else None
                        h = highs[i] if i < len(highs) else None
                        l = lows[i] if i < len(lows) else None
                        c = closes[i]
                        v = vols[i] if i < len(vols) else 0
                        if None in (o, h, l, c):
                            continue
                        d_str = _dt.fromtimestamp(int(ts), tz=ist).strftime("%Y-%m-%d")
                        if d_str in seen_dt:
                            continue
                        seen_dt.add(d_str)
                        ohlc_rows.append(
                            {
                                "date": d_str,
                                "open": round(float(o), 2),
                                "high": round(float(h), 2),
                                "low": round(float(l), 2),
                                "close": round(float(c), 2),
                                "volume": int(v or 0),
                            }
                        )
                    if ohlc_rows:
                        break
                except Exception:
                    continue

        if ohlc_rows:
            self.cache.set(cache_key, "ohlc", ohlc_rows)
        return ohlc_rows

    def fetch_ath_price(
        self,
        screener_id: str,
        force_refresh: bool = False,
        cache_only: bool = False,
    ) -> float | None:
        """Fetch multi-year (10Y) weekly price series from Screener to determine All-Time High."""
        if not screener_id:
            return None
        cache_key = f"ath::{screener_id}"
        if cache_only:
            cached = self.cache.get(cache_key, max_age_hours=None)
            return float(cached) if cached else None
        if not force_refresh:
            cached = self.cache.get(cache_key, max_age_hours=12.0)
            if cached is not None:
                return float(cached) if cached else None

        url = f"{BASE_URL}/api/company/{screener_id}/chart/"
        resp = self._get(url, params={"q": "Price", "days": "3650"})
        data = resp.json()
        prices: list[float] = []
        for ds in data.get("datasets", []):
            if ds.get("metric") == "Price":
                for entry in ds.get("values", []):
                    if entry and len(entry) >= 2:
                        v = parse_number(entry[1])
                        if v is not None:
                            prices.append(v)
        ath = max(prices) if prices else None
        self.cache.set(cache_key, "ath", ath)
        return ath

    def fetch_market_industries(
        self, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch Screener.in /market/ directory of all Indian industries and aggregate metrics."""
        cache_key = "market_industries"
        if not force_refresh:
            cached = self.cache.get(cache_key, max_age_hours=12.0)
            if cached:
                return cached
            snap_inds = _load_bundled_snapshot().get("market_industries")
            if isinstance(snap_inds, list) and snap_inds:
                self.cache.set(cache_key, "market", snap_inds)
                return snap_inds

        resp = self._get(f"{BASE_URL}/market/")
        soup = BeautifulSoup(resp.text, "html.parser")
        table = soup.select_one("table.data-table")
        if not table:
            return []

        headers = [th.get_text(" ", strip=True).lower() for th in table.select("tr th")]
        if headers:
            first_h = headers[0]
            try:
                headers = headers[: headers.index(first_h, 1)]
            except ValueError:
                pass

        col_map: dict[str, int] = {}
        for i, h in enumerate(headers):
            if "industry" in h:
                col_map["industry"] = i
            elif "no. of" in h or "companies" in h:
                col_map["count"] = i
            elif "total market" in h:
                col_map["total_mcap"] = i
            elif "median market" in h:
                col_map["med_mcap"] = i
            elif "median p/e" in h:
                col_map["med_pe"] = i
            elif "sales growth" in h:
                col_map["sales_gr"] = i
            elif "opm" in h:
                col_map["opm"] = i
            elif "roce" in h:
                col_map["roce"] = i
            elif "1y return" in h:
                col_map["ret_1y"] = i

        industries: list[dict[str, Any]] = []
        for tr in table.select("tbody tr"):
            tds = tr.select("td")
            a = tr.select_one("a[href^='/market/IN']")
            if not a or not tds:
                continue
            href = a.get("href", "").strip()
            name = a.get_text(" ", strip=True)

            def _gv(k: str) -> float | None:
                idx = col_map.get(k)
                return parse_number(tds[idx].get_text(" ", strip=True)) if (idx is not None and idx < len(tds)) else None

            cnt_val = _gv("count")
            industries.append(
                {
                    "Industry": name,
                    "Companies": int(cnt_val) if cnt_val is not None else None,
                    "Total MCap (₹ Cr)": _gv("total_mcap"),
                    "Median MCap (₹ Cr)": _gv("med_mcap"),
                    "Median P/E": _gv("med_pe"),
                    "Sales Growth %": _gv("sales_gr"),
                    "OPM %": _gv("opm"),
                    "Wtd Avg ROCE %": _gv("roce"),
                    "Median 1Y Ret %": _gv("ret_1y"),
                    "path": href,
                    "Screener URL": f"{BASE_URL}{href}",
                }
            )

        if industries:
            self.cache.set(cache_key, "market", industries)
        return industries

    def fetch_industry_companies(
        self, industry_path: str, force_refresh: bool = False
    ) -> list[UniverseStock]:
        """Fetch all listed companies in a Screener.in /market/IN.../ industry."""
        clean_path = industry_path if industry_path.startswith("/") else f"/{industry_path}"
        if not clean_path.endswith("/"):
            clean_path += "/"
        cache_key = f"industry_cos::{clean_path}"
        if not force_refresh:
            cached = self.cache.get(cache_key, max_age_hours=6.0)
            if cached:
                return [UniverseStock(**row) for row in cached]

        collected: dict[str, UniverseStock] = {}
        first_resp = self._get(f"{BASE_URL}{clean_path}?page=1")
        page_items, max_page = self._parse_table_page(first_resp.text, "Industry")
        for item in page_items:
            collected[item.screener_id or item.symbol] = item
        for page in range(2, min(max_page + 1, 10)):
            p_resp = self._get(f"{BASE_URL}{clean_path}?page={page}")
            more_items, _ = self._parse_table_page(p_resp.text, "Industry")
            if not more_items:
                break
            for item in more_items:
                key = item.screener_id or item.symbol
                if key not in collected:
                    collected[key] = item

        results = list(collected.values())
        if results:
            self.cache.set(cache_key, "industry_cos", [vars(r) for r in results])
        return results

    def get_bse_scrip_id_map(self, force_refresh: bool = False) -> dict[str, str]:
        """Map numeric BSE scrip codes (e.g. '544844') to alphabetic BSE scrip IDs (e.g. 'PPEL')."""
        # Return bundled map instantly without hitting api.bseindia.com (which hangs 20s on cloud IPs)
        mapping = dict(_load_bundled_bse_map())

        cache_key = "bse_scrip_id_map_v2"
        if not force_refresh:
            cached = self.cache.get(cache_key, max_age_hours=24.0 * 7.0)
            if isinstance(cached, dict) and cached:
                mapping.update(cached)
            return mapping

        live_map: dict[str, str] = {}
        try:
            resp = requests.get(
                "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w",
                params={"Group": "", "Scripcode": "", "industry": "", "segment": "Equity", "status": "Active"},
                headers={"User-Agent": DEFAULT_HEADERS["User-Agent"], "Referer": "https://www.bseindia.com/"},
                timeout=6,
            )
            if resp.ok:
                for row in resp.json():
                    cd = str(row.get("SCRIP_CD") or "").strip()
                    sid = str(row.get("scrip_id") or "").strip().upper()
                    if cd and sid:
                        live_map[cd] = sid
        except Exception:
            pass

        self.cache.set(cache_key, "bse_map", live_map)
        mapping.update(live_map)
        return mapping

    def fetch_schedule_breakdown(
        self,
        screener_id: str,
        section: str,
        parent: str,
        force_refresh: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Fetch Screener.in '+' sub-rows for quarters, profit-loss, balance-sheet, or cash-flow."""
        if not screener_id:
            return {}
        clean_parent = parent.replace("+", "").strip()
        cache_key = f"schedule::{screener_id}::{section}::{clean_parent}"
        if not force_refresh:
            cached = self.cache.get(cache_key, max_age_hours=24.0)
            if isinstance(cached, dict):
                return cached

        resp = self._get(
            f"{BASE_URL}/api/company/{screener_id}/schedules/",
            params={"parent": clean_parent, "section": section},
        )
        data = resp.json() if resp.ok else {}
        if isinstance(data, dict):
            self.cache.set(cache_key, "schedule", data)
            return data
        return {}

    def fetch_shareholder_breakdown(
        self,
        screener_id: str,
        category_label: str,
        period: str = "quarterly",
        force_refresh: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Fetch Screener.in '+' investor names & stakes for Promoters, FIIs, DIIs, or Public."""
        if not screener_id:
            return {}
        cat_map = {
            "promoters": "promoters",
            "fiis": "foreign_institutions",
            "diis": "domestic_institutions",
            "public": "public",
        }
        key_clean = category_label.lower().replace("+", "").strip()
        cls_slug = cat_map.get(key_clean)
        if not cls_slug:
            return {}

        cache_key = f"investors::{screener_id}::{cls_slug}::{period}"
        if not force_refresh:
            cached = self.cache.get(cache_key, max_age_hours=24.0)
            if isinstance(cached, dict):
                return cached

        resp = self._get(
            f"{BASE_URL}/api/3/{screener_id}/investors/{cls_slug}/{period}/"
        )
        data = resp.json() if resp.ok else {}
        if isinstance(data, dict):
            self.cache.set(cache_key, "investors", data)
            return data
        return {}

    def get_cached_symbol_industry_map(self) -> dict[str, str]:
        """Return cached {symbol: industry} mapping from SQLite merged with bundled snapshot."""
        base: dict[str, str] = {}
        snap_ind = _load_bundled_snapshot().get("symbol_industries")
        if isinstance(snap_ind, dict):
            base.update({str(k).strip(): str(v).strip() for k, v in snap_ind.items() if k and v})
        cached = self.cache.get("symbol_industry_map", max_age_hours=24.0 * 30.0)
        if isinstance(cached, dict):
            base.update(cached)
        return base

    def save_symbol_industry_map(self, updates: dict[str, str]) -> dict[str, str]:
        """Merge and persist {symbol: industry} entries into SQLite cache."""
        clean_updates = {str(k).strip(): str(v).strip() for k, v in updates.items() if k and v}
        merged = self.get_cached_symbol_industry_map()
        if clean_updates:
            merged.update(clean_updates)
            self.cache.set("symbol_industry_map", "industry_map", merged)
        return merged

    def fetch_all_symbol_industries(
        self,
        force_refresh: bool = False,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> dict[str, str]:
        """Build {symbol: industry} across Screener's /market/ directory and cache in SQLite."""
        existing = self.get_cached_symbol_industry_map()
        industries = self.fetch_market_industries(force_refresh=force_refresh)
        if not industries:
            return existing

        mapping: dict[str, str] = dict(existing)
        total = len(industries)
        for idx, ind in enumerate(industries, start=1):
            ind_name = str(ind.get("Industry") or "").strip()
            ind_path = str(ind.get("path") or "").strip()
            if ind_name and ind_path:
                try:
                    cos = self.fetch_industry_companies(ind_path, force_refresh=force_refresh)
                    for c in cos:
                        if c.symbol:
                            mapping[c.symbol] = ind_name
                except Exception:
                    pass
            if progress_cb:
                progress_cb(idx / total, f"Mapped {idx}/{total} industries ({len(mapping)} stocks)")

        if mapping:
            self.cache.set("symbol_industry_map", "industry_map", mapping)
        return mapping

