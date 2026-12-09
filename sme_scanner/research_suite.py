"""Backend persistence and analytics for the 3-Pillar Research Suite & Living SME Tracker."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .models import UniverseStock
from .research_pipeline import compute_stress_test, fetch_research_context
from .scorer import scan_single_company
from .screener_client import BASE_URL, ScreenerClient

WATCH_STATUSES = ["Tracked", "Shortlisted", "Under Review", "Rated", "Watch Flag"]


class _JsonStore:
    def __init__(self, path: str | Path, default_factory: Any) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._default_factory = default_factory

    def load(self) -> Any:
        if not self.path.exists():
            return self._default_factory()
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return self._default_factory()

    def save(self, data: Any) -> None:
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class ConvictionIdeasStore:
    """Store fixed-structure High-Conviction Initiation Notes (5-10 ideas)."""

    def __init__(self, path: str | Path = "data/research_ideas.json") -> None:
        self._store = _JsonStore(path, dict)

    def load_all(self) -> dict[str, dict[str, Any]]:
        data = self._store.load()
        return data if isinstance(data, dict) else {}

    def upsert(self, symbol: str, idea: dict[str, Any]) -> None:
        data = self.load_all()
        idea["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        data[symbol] = idea
        self._store.save(data)

    def remove(self, symbol: str) -> None:
        data = self.load_all()
        if symbol in data:
            del data[symbol]
            self._store.save(data)


class ConcallNotesStore:
    """Store dated quarterly Concall & Guidance audit notes across the universe."""

    def __init__(self, path: str | Path = "data/concall_notes.json") -> None:
        self._store = _JsonStore(path, list)

    def load_all(self) -> list[dict[str, Any]]:
        data = self._store.load()
        return data if isinstance(data, list) else []

    def add_or_update(self, entry: dict[str, Any]) -> None:
        items = self.load_all()
        entry_id = entry.get("id")
        items = [x for x in items if x.get("id") != entry_id]
        items.insert(0, entry)
        self._store.save(items)

    def remove(self, entry_id: str) -> None:
        items = [x for x in self.load_all() if x.get("id") != entry_id]
        self._store.save(items)


class TrackerStatusStore:
    """Store living SME tracker Watch Status & tags across 300+ companies."""

    def __init__(self, path: str | Path = "data/sme_tracker_status.json") -> None:
        self._store = _JsonStore(path, dict)

    def load_all(self) -> dict[str, dict[str, Any]]:
        data = self._store.load()
        return data if isinstance(data, dict) else {}

    def set_status(
        self, symbol: str, status: str, sector_override: str = "", quick_note: str = ""
    ) -> None:
        data = self.load_all()
        cur = data.get(symbol, {})
        cur["status"] = status
        if sector_override:
            cur["sector"] = sector_override
        if quick_note is not None:
            cur["quick_note"] = quick_note
        cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        data[symbol] = cur
        self._store.save(data)


def build_living_tracker_df(
    universe: list[UniverseStock],
    deep_bundles: dict[str, Any],
    status_map: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Merge Screener universe summary (300-690+ names) with deep-scanned history & watch statuses."""
    rows: list[dict[str, Any]] = []
    for u in universe:
        b = deep_bundles.get(u.symbol)
        st_info = status_map.get(u.symbol, {})
        watch_status = st_info.get("status", "Tracked")

        roce = b.fundamental.roce_pct if b else u.roce_pct
        q_sales_var = (
            b.fundamental.latest_period_sales_yoy_pct
            if (b and b.fundamental.latest_period_sales_yoy_pct is not None)
            else u.qtr_sales_var_pct
        )
        q_pat_var = (
            b.fundamental.latest_period_pat_yoy_pct
            if (b and b.fundamental.latest_period_pat_yoy_pct is not None)
            else u.qtr_profit_var_pct
        )
        cmp_val = (b.technical.cmp or b.fundamental.cmp) if b else u.cmp
        mcap = b.fundamental.market_cap_cr if b else u.market_cap_cr
        pe = b.fundamental.pe if b else u.pe
        sector = (b.fundamental.sector if b and b.fundamental.sector else st_info.get("sector", "Unclassified"))

        cfo_pat = None
        de = None
        opm = None
        red_flags = None
        dema20_pct = None
        rsi = None
        if b:
            cfo_pat = (
                b.fundamental.cfo_to_pat_3y
                if b.fundamental.cfo_to_pat_3y is not None
                else b.fundamental.cfo_to_pat_latest
            )
            de = b.fundamental.debt_to_equity
            opm = b.fundamental.opm_latest_pct
            red_flags = len(b.fundamental.red_flags)
            dema20_pct = b.technical.pct_above_dema20
            rsi = b.technical.rsi_14

        # Filter pass status
        pass_growth = bool(
            (q_sales_var is not None and q_sales_var >= 12.0)
            and (q_pat_var is not None and q_pat_var >= 15.0)
        )
        pass_quality = bool(
            (roce is not None and roce >= 15.0)
            and (de is None or de <= 0.8)
            and (cfo_pat is None or cfo_pat >= 0.5)
        )
        if b and red_flags and red_flags >= 3:
            filter_status = "Watch Flag (Red Flags)"
        elif pass_growth and pass_quality:
            filter_status = "Pass Quality + Growth"
        elif pass_growth:
            filter_status = "Growth Only"
        elif pass_quality:
            filter_status = "Quality Only"
        else:
            filter_status = "Watch / Below Cutoff"

        rows.append(
            {
                "Symbol": u.symbol,
                "Company": u.name,
                "Board": u.exchange_board,
                "Sector": sector,
                "Watch Status": watch_status,
                "Filter Status": filter_status,
                "Deep-Scanned": "Yes" if b else "Summary",
                "CMP (₹)": cmp_val,
                "MCap (₹ Cr)": mcap,
                "P/E": pe,
                "ROCE %": roce,
                "OPM %": opm,
                "Qtr Sales YoY %": q_sales_var,
                "Qtr PAT YoY %": q_pat_var,
                "CFO/PAT": cfo_pat,
                "D/E": de,
                "vs 20DEMA %": dema20_pct,
                "RSI (14)": rsi,
                "Red Flags": red_flags,
                "Quick Note": st_info.get("quick_note", ""),
                "Screener URL": f"{BASE_URL}{u.url_path}",
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        status_rank = {s: i for i, s in enumerate(["Rated", "Under Review", "Shortlisted", "Watch Flag", "Tracked"])}
        df["_sr"] = df["Watch Status"].map(status_rank).fillna(9)
        df = df.sort_values(["_sr", "ROCE %"], ascending=[True, False]).drop(columns=["_sr"]).reset_index(drop=True)
    return df


def fetch_concall_feed_for_symbols(
    client: ScreenerClient,
    items: list[UniverseStock],
    force_refresh: bool = False,
    progress_cb: Any = None,
) -> pd.DataFrame:
    """Aggregate recent concalls, PPTs, and filings across a set of tracked SMEs."""
    feed_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        if progress_cb:
            progress_cb(idx / max(len(items), 1), f"Checking concalls {idx}/{len(items)}: {item.symbol}")
        try:
            ctx = fetch_research_context(client, item.url_path, force_refresh=force_refresh)
            docs = ctx.get("docs", {})
            for cc in docs.get("concalls", [])[:4]:
                feed_rows.append(
                    {
                        "Symbol": item.symbol,
                        "Company": item.name,
                        "Type": cc.get("label", "Concall"),
                        "Details": cc.get("context", ""),
                        "Link": cc.get("url", ""),
                    }
                )
        except Exception:
            continue
    return pd.DataFrame(feed_rows)


def inspect_company_with_stress(
    client: ScreenerClient,
    item: UniverseStock,
    force_refresh: bool = False,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Fetch full bundle, financial stress-test, and concall/peer context for one SME."""
    b = scan_single_company(client, item, force_refresh=force_refresh)
    stress = compute_stress_test(b.raw_tables)
    ctx = fetch_research_context(client, b.url_path, force_refresh=force_refresh)
    return b, stress, ctx
