"""Six-stage institutional SME research pipeline engine (read-only over ScreenerClient)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup

from .screener_client import BASE_URL, ScreenerClient, extract_symbol_from_url, parse_number


def fetch_research_context(
    client: ScreenerClient,
    url_path: str,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch documents (concalls, PPTs, ARs, announcements) and industry peer table from Screener."""
    clean_path = url_path if url_path.startswith("/") else f"/{url_path}"
    if not clean_path.endswith("/"):
        clean_path += "/"

    cache_key = f"research_ctx::{clean_path}"
    if not force_refresh:
        cached = client.cache.get(cache_key, max_age_hours=12.0)
        if cached:
            return cached

    resp = client._get(f"{BASE_URL}{clean_path}")
    soup = BeautifulSoup(resp.text, "html.parser")

    # Industry hierarchy URL from #peers p.sub
    sector_links = [
        {"name": a.get_text(" ", strip=True), "href": a.get("href", "")}
        for a in soup.select("#peers p.sub a")
        if a.get("href")
    ]
    industry_href = sector_links[-1]["href"] if sector_links else ""

    # Parse #documents (Concalls, Annual reports, Announcements)
    docs: dict[str, list[dict[str, str]]] = {
        "concalls": [],
        "annual_reports": [],
        "announcements": [],
    }
    doc_sec = soup.select_one("section#documents")
    if doc_sec:
        for box in doc_sec.select(".documents"):
            h3 = box.select_one("h3")
            title = h3.get_text(" ", strip=True).lower() if h3 else ""
            if "concall" in title:
                bucket = "concalls"
            elif "annual" in title:
                bucket = "annual_reports"
            elif "announcement" in title:
                bucket = "announcements"
            else:
                continue

            for li in box.select("li"):
                text = " ".join(li.get_text(" ", strip=True).split())
                links = li.select("a[href]")
                if bucket == "concalls":
                    # Each concall li often has Transcript / PPT / REC links
                    for a in links:
                        href = a.get("href", "")
                        if href.startswith("/"):
                            href = BASE_URL + href
                        docs[bucket].append(
                            {
                                "label": a.get_text(" ", strip=True),
                                "context": text,
                                "url": href,
                            }
                        )
                else:
                    a = links[0] if links else None
                    if a:
                        href = a.get("href", "")
                        if href.startswith("/"):
                            href = BASE_URL + href
                        docs[bucket].append(
                            {
                                "label": text or a.get_text(" ", strip=True),
                                "context": text,
                                "url": href,
                            }
                        )

    # Fetch industry peers table from Screener's /market/.../ page
    peers: list[dict[str, Any]] = []
    if industry_href and industry_href.startswith("/market/"):
        try:
            p_resp = client._get(f"{BASE_URL}{industry_href}")
            p_soup = BeautifulSoup(p_resp.text, "html.parser")
            table = p_soup.select_one("table.data-table")
            if table:
                headers = [th.get_text(" ", strip=True).lower() for th in table.select("tr th")]
                if headers:
                    first_h = headers[0]
                    try:
                        headers = headers[: headers.index(first_h, 1)]
                    except ValueError:
                        pass
                col_map = {}
                for i, h in enumerate(headers):
                    if "company" in h:
                        col_map["company"] = i
                    elif "cmp" in h:
                        col_map["cmp"] = i
                    elif "p/e" in h:
                        col_map["pe"] = i
                    elif "mar cap" in h:
                        col_map["mcap"] = i
                    elif "np qtr" in h:
                        col_map["np_qtr"] = i
                    elif "qtr profit var" in h:
                        col_map["qtr_pat_var"] = i
                    elif "sales qtr" in h:
                        col_map["sales_qtr"] = i
                    elif "qtr sales var" in h:
                        col_map["qtr_sales_var"] = i
                    elif "roce" in h:
                        col_map["roce"] = i

                for tr in table.select("tr[data-row-company-id]"):
                    tds = tr.select("td")
                    a = tr.select_one("a[href^='/company/']")
                    if not a or not tds:
                        continue
                    href = a.get("href", "")
                    sym = extract_symbol_from_url(href)

                    def _gv(k: str) -> float | None:
                        idx = col_map.get(k)
                        return parse_number(tds[idx].get_text(" ", strip=True)) if (idx is not None and idx < len(tds)) else None

                    np_q = _gv("np_qtr")
                    sales_q = _gv("sales_qtr")
                    npm_q = round((np_q / sales_q) * 100.0, 1) if (np_q is not None and sales_q and sales_q > 0) else None

                    peers.append(
                        {
                            "Symbol": sym,
                            "Company": a.get_text(" ", strip=True),
                            "CMP (₹)": _gv("cmp"),
                            "MCap (₹ Cr)": _gv("mcap"),
                            "P/E": _gv("pe"),
                            "ROCE %": _gv("roce"),
                            "Qtr Sales YoY %": _gv("qtr_sales_var"),
                            "Qtr PAT YoY %": _gv("qtr_pat_var"),
                            "Qtr NPM %": npm_q,
                            "Screener URL": f"{BASE_URL}{href}",
                        }
                    )
        except Exception:
            peers = []

    result = {
        "sector_links": sector_links,
        "industry_href": industry_href,
        "docs": docs,
        "peers": peers,
    }
    client.cache.set(cache_key, "research_ctx", result)
    return result


def compute_stress_test(raw_tables: dict[str, Any]) -> dict[str, Any]:
    """Build Stage 2 financial stress-test tables & accounting normalisation metrics."""
    pl = raw_tables.get("profit-loss", {})
    bs = raw_tables.get("balance-sheet", {})
    cf = raw_tables.get("cash-flow", {})
    rat = raw_tables.get("ratios", {})

    def _clean(col: str) -> str:
        return re.sub(r"\s*\([^)]*\)", "", col).strip()

    def _row_map(tbl: dict[str, Any], prefix: str) -> dict[str, float | None]:
        cols = [_clean(c) for c in tbl.get("columns", [])]
        target = prefix.lower()
        for r in tbl.get("rows", []):
            lbl = r.get("label", "").lower().replace("+", "").strip()
            if lbl == target or lbl.startswith(target):
                vals = r.get("values", [])
                return {cols[i]: vals[i] for i in range(min(len(cols), len(vals)))}
        return {}

    pl_cols_all = [_clean(c) for c in pl.get("columns", [])]
    pl_cols = [c for c in pl_cols_all if c.upper() != "TTM"]
    sales_map = _row_map(pl, "Sales")
    pat_map = _row_map(pl, "Net Profit")
    op_map = _row_map(pl, "Operating Profit")
    opm_map = _row_map(pl, "OPM")
    oi_map = _row_map(pl, "Other Income")
    pbt_map = _row_map(pl, "Profit before tax")
    int_map = _row_map(pl, "Interest")

    cfo_map = _row_map(cf, "Cash from Operating Activity")
    fcf_map = _row_map(cf, "Free Cash Flow")
    borr_map = _row_map(bs, "Borrowings")
    eq_map = _row_map(bs, "Equity Capital")
    res_map = _row_map(bs, "Reserves")

    deb_map = _row_map(rat, "Debtor Days")
    inv_map = _row_map(rat, "Inventory Days")
    pay_map = _row_map(rat, "Days Payable")
    ccc_map = _row_map(rat, "Cash Conversion Cycle")
    wc_map = _row_map(rat, "Working Capital Days")

    all_years = sorted(
        set(pl_cols) | set(cfo_map.keys()) | set(deb_map.keys()),
        key=lambda x: (x.split()[-1] if x.split() else x, x),
    )[-6:]

    cycle_rows: list[dict[str, Any]] = []
    for yr in all_years:
        pat = pat_map.get(yr)
        cfo = cfo_map.get(yr)
        fcf = fcf_map.get(yr)
        oi = oi_map.get(yr)
        pbt = pbt_map.get(yr)
        borr = borr_map.get(yr)
        eq = eq_map.get(yr)
        res = res_map.get(yr)

        # Normalised PBT (excluding Other Income)
        norm_pbt = (pbt - oi) if (pbt is not None and oi is not None) else pbt
        oi_share = round((oi / pbt) * 100.0, 1) if (oi is not None and pbt and pbt > 0) else None
        cfo_pat = round(cfo / pat, 2) if (cfo is not None and pat and pat > 0) else None
        de = round(borr / (eq + res), 2) if (borr is not None and eq is not None and res is not None and (eq + res) > 0) else None
        debt_payback = round(borr / cfo, 1) if (borr is not None and cfo and cfo > 0) else None

        cycle_rows.append(
            {
                "Year": yr,
                "Operating Profit": op_map.get(yr),
                "Reported PBT": pbt,
                "Other Income": oi,
                "Normalised PBT (ex-OI)": round(norm_pbt, 2) if norm_pbt is not None else None,
                "OI % of PBT": oi_share,
                "Reported PAT": pat,
                "CFO": cfo,
                "FCF": fcf,
                "CFO / PAT": cfo_pat,
                "Borrowings": borr,
                "D/E": de,
                "Debt / CFO (yrs)": debt_payback,
                "Debtor Days": deb_map.get(yr),
                "Inventory Days": inv_map.get(yr),
                "Payable Days": pay_map.get(yr),
                "Cash Conv Cycle": ccc_map.get(yr),
                "WC Days": wc_map.get(yr),
            }
        )

    df_cycle = pd.DataFrame(cycle_rows)
    latest_oi_share = None
    latest_debt_payback = None
    cfo_3y_ratio = None
    if not df_cycle.empty:
        valid_oi = df_cycle["OI % of PBT"].dropna()
        if not valid_oi.empty:
            latest_oi_share = float(valid_oi.iloc[-1])
        valid_dp = df_cycle["Debt / CFO (yrs)"].dropna()
        if not valid_dp.empty:
            latest_debt_payback = float(valid_dp.iloc[-1])
        valid_cf_pat = df_cycle.dropna(subset=["CFO", "Reported PAT"]).tail(3)
        if not valid_cf_pat.empty and valid_cf_pat["Reported PAT"].sum() > 0:
            cfo_3y_ratio = round(
                float(valid_cf_pat["CFO"].sum() / valid_cf_pat["Reported PAT"].sum()), 2
            )

    stress_notes: list[str] = []
    if cfo_3y_ratio is not None and cfo_3y_ratio < 0.5:
        stress_notes.append(f"3Y cumulative CFO/PAT is weak ({cfo_3y_ratio:.2f}x < 0.50x)")
    if latest_oi_share is not None and latest_oi_share > 25.0:
        stress_notes.append(f"Other Income is {latest_oi_share:.1f}% of PBT — normalised core profit is lower")
    if latest_debt_payback is not None and latest_debt_payback > 4.0:
        stress_notes.append(f"Debt maturity stress: {latest_debt_payback:.1f} years of CFO needed to retire debt")

    # Latest interest coverage from annual P&L
    valid_int = [v for v in int_map.values() if v is not None]
    valid_op = [v for v in op_map.values() if v is not None]
    if valid_int and valid_op and valid_int[-1] > 0:
        icr = round(valid_op[-1] / valid_int[-1], 2)
        if icr < 2.5:
            stress_notes.append(f"Thin interest coverage ({icr:.1f}x < 2.5x)")

    def _latest_col_val(col_map: dict[str, float | None]) -> float | None:
        if "TTM" in col_map and col_map["TTM"] is not None:
            return float(col_map["TTM"])
        for col in reversed(pl_cols):
            if col_map.get(col) is not None:
                return float(col_map[col])
        return None

    def _cagr_up_to_3y(col_map: dict[str, float | None]) -> tuple[float | None, str]:
        series = [(c, float(col_map[c])) for c in pl_cols if col_map.get(c) is not None]
        if len(series) < 2:
            return None, "3Y CAGR"
        end_idx = len(series) - 1
        span = min(3, end_idx)
        start_val = series[end_idx - span][1]
        end_val = series[end_idx][1]
        lbl = f"{span}Y CAGR"
        if start_val > 0 and end_val > 0:
            cagr = ((end_val / start_val) ** (1.0 / span) - 1.0) * 100.0
            return round(cagr, 1), lbl
        return None, lbl

    latest_sales_cr = _latest_col_val(sales_map)
    latest_ebitda_cr = _latest_col_val(op_map)
    latest_pat_cr = _latest_col_val(pat_map)
    ebitda_margin_pct = _latest_col_val(opm_map)
    if ebitda_margin_pct is None and latest_ebitda_cr is not None and latest_sales_cr and latest_sales_cr > 0:
        ebitda_margin_pct = round((latest_ebitda_cr / latest_sales_cr) * 100.0, 1)
    pat_margin_pct = (
        round((latest_pat_cr / latest_sales_cr) * 100.0, 1)
        if (latest_pat_cr is not None and latest_sales_cr and latest_sales_cr > 0)
        else None
    )
    sales_cagr_calc, sales_cagr_lbl = _cagr_up_to_3y(sales_map)
    ebitda_cagr_calc, ebitda_cagr_lbl = _cagr_up_to_3y(op_map)
    pat_cagr_calc, pat_cagr_lbl = _cagr_up_to_3y(pat_map)

    bs_cols = [_clean(c) for c in bs.get("columns", [])]
    latest_borrowings_cr = None
    for col in reversed(bs_cols):
        if borr_map.get(col) is not None:
            latest_borrowings_cr = float(borr_map[col])
            break

    return {
        "cycle_df": df_cycle,
        "cfo_3y_ratio": cfo_3y_ratio,
        "latest_oi_share": latest_oi_share,
        "latest_debt_payback": latest_debt_payback,
        "latest_sales_cr": latest_sales_cr,
        "sales_cagr_calc": sales_cagr_calc,
        "sales_cagr_lbl": sales_cagr_lbl,
        "latest_ebitda_cr": latest_ebitda_cr,
        "ebitda_margin_pct": ebitda_margin_pct,
        "ebitda_cagr_calc": ebitda_cagr_calc,
        "ebitda_cagr_lbl": ebitda_cagr_lbl,
        "latest_pat_cr": latest_pat_cr,
        "pat_margin_pct": pat_margin_pct,
        "pat_cagr_calc": pat_cagr_calc,
        "pat_cagr_lbl": pat_cagr_lbl,
        "latest_borrowings_cr": latest_borrowings_cr,
        "stress_notes": stress_notes,
        "verdict": "PASS" if not stress_notes else ("WATCH" if len(stress_notes) == 1 else "FAIL / CAUTION"),
    }


class ResearchMemoStore:
    """Persist qualitative stage notes (Concall, Industry, Moat, Valuation) locally."""

    def __init__(self, path: str | Path = "data/research_memos.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read_all(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def get(self, symbol: str) -> dict[str, Any]:
        return self._read_all().get(symbol, {})

    def save(self, symbol: str, memo: dict[str, Any]) -> None:
        all_data = self._read_all()
        all_data[symbol] = memo
        self.path.write_text(json.dumps(all_data, indent=2), encoding="utf-8")
