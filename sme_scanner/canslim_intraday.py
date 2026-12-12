"""CANSLIM & Live Intraday SME Scanner engine (read-only companion to sme_scanner)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from .models import UniverseStock
from .scorer import scan_single_company
from .screener_client import BASE_URL, ScreenerClient

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/market-data/sme-market",
}


@dataclass
class MarketDirectionSnapshot:
    """Live SME market breadth & benchmark direction ('M' in CANSLIM)."""

    timestamp: str
    market_status: str
    sme_index_value: float | None
    sme_index_pchange: float | None
    nifty50_value: float | None
    nifty50_pchange: float | None
    advances: int
    declines: int
    unchanged: int
    total_turnover_cr: float
    regime_label: str


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if pd.isna(f) else f
    except (TypeError, ValueError):
        return None


def fetch_live_intraday_sme() -> tuple[MarketDirectionSnapshot, pd.DataFrame]:
    """Fetch live intraday NSE Emerge snapshot (~570+ SMEs) and market breadth."""
    session = requests.Session()
    session.headers.update(NSE_HEADERS)

    # Fetch live SME emerge board
    resp = session.get("https://www.nseindia.com/api/live-analysis-emerge", timeout=20)
    resp.raise_for_status()
    payload = resp.json()

    # Fetch NSE indices for M (Market Direction)
    sme_val = sme_pchg = n50_val = n50_pchg = None
    try:
        r_idx = session.get("https://www.nseindia.com/api/allIndices", timeout=15)
        if r_idx.ok:
            for idx_row in r_idx.json().get("data", []):
                idx_name = str(idx_row.get("index", "")).upper().strip()
                if idx_name == "NIFTY SME EMERGE":
                    sme_val = _safe_float(idx_row.get("last"))
                    sme_pchg = _safe_float(idx_row.get("percentChange"))
                elif idx_name == "NIFTY 50":
                    n50_val = _safe_float(idx_row.get("last"))
                    n50_pchg = _safe_float(idx_row.get("percentChange"))
    except Exception:
        pass

    adv = int(payload.get("adv") or 0)
    dec = int(payload.get("dec") or 0)
    unch = int(payload.get("noChg") or 0)
    tot_val_cr = round((_safe_float(payload.get("totalTradedValue")) or 0.0) / 1e7, 2)

    ad_ratio = adv / max(dec, 1)
    if (sme_pchg is None or sme_pchg >= 0.1) and ad_ratio >= 1.25:
        regime = "Confirmed Uptrend"
    elif (sme_pchg is not None and sme_pchg <= -0.5) and ad_ratio < 0.75:
        regime = "Market in Correction"
    else:
        regime = "Uptrend Under Pressure / Mixed"

    m_status = payload.get("marketStatus")
    if isinstance(m_status, dict):
        status_str = str(m_status.get("marketStatus") or m_status.get("status") or "Live")
    else:
        status_str = str(m_status or "Live")

    snapshot = MarketDirectionSnapshot(
        timestamp=str(payload.get("timestamp") or ""),
        market_status=status_str,
        sme_index_value=sme_val,
        sme_index_pchange=sme_pchg,
        nifty50_value=n50_val,
        nifty50_pchange=n50_pchg,
        advances=adv,
        declines=dec,
        unchanged=unch,
        total_turnover_cr=tot_val_cr,
        regime_label=regime,
    )

    rows: list[dict[str, Any]] = []
    for item in payload.get("data", []):
        sym = str(item.get("symbol") or "").strip()
        if not sym:
            continue
        op = _safe_float(item.get("open"))
        hi = _safe_float(item.get("dayHigh"))
        lo = _safe_float(item.get("dayLow"))
        ltp = _safe_float(item.get("lastPrice"))
        prev = _safe_float(item.get("previousClose"))
        pchg = _safe_float(item.get("pChange"))
        vol = _safe_float(item.get("totalTradedVolume")) or 0.0
        val_rs = _safe_float(item.get("totalTradedValue")) or 0.0
        turnover_lakhs = round(val_rs / 100_000.0, 2)
        yr_hi = _safe_float(item.get("yearHigh"))
        yr_lo = _safe_float(item.get("yearLow"))
        ret_30d = _safe_float(item.get("perChange30d"))
        ret_365d = _safe_float(item.get("perChange365d"))

        # nearWKH from NSE is positive distance % below 52W High (e.g. 18.34 means -18.34%)
        near_wkh_raw = _safe_float(item.get("nearWKH"))
        from_52w_high_pct = (
            round(-near_wkh_raw, 2)
            if near_wkh_raw is not None
            else (round(((ltp / yr_hi) - 1.0) * 100.0, 2) if (ltp and yr_hi and yr_hi > 0) else None)
        )

        gap_pct = (
            round(((op - prev) / prev) * 100.0, 2)
            if (op and prev and prev > 0)
            else None
        )
        day_range_pos = (
            round(((ltp - lo) / (hi - lo)) * 100.0, 1)
            if (ltp is not None and hi is not None and lo is not None and hi > lo)
            else (100.0 if (ltp and hi and ltp == hi) else 50.0)
        )
        open_equals_low = bool(op and lo and abs(op - lo) / max(lo, 1.0) <= 0.003)

        # Intraday CANSLIM momentum rank score (0-100)
        score = 0.0
        if pchg is not None:
            score += max(0.0, min(30.0, (pchg + 2.0) * 2.5))
        if day_range_pos is not None:
            score += max(0.0, min(20.0, day_range_pos * 0.2))
        if from_52w_high_pct is not None:
            dist = abs(from_52w_high_pct)
            if dist <= 5.0:
                score += 25.0
            elif dist <= 15.0:
                score += 18.0
            elif dist <= 25.0:
                score += 12.0
        if ret_30d is not None:
            score += max(0.0, min(15.0, (ret_30d + 5.0) * 0.45))
        if turnover_lakhs >= 100.0:
            score += 10.0
        elif turnover_lakhs >= 25.0:
            score += 6.5
        elif turnover_lakhs >= 5.0:
            score += 3.0

        # Intraday tag
        tags: list[str] = []
        if from_52w_high_pct is not None and from_52w_high_pct >= -3.0 and (pchg or 0) > 0:
            tags.append("52W High Zone")
        if gap_pct is not None and gap_pct >= 2.0 and (pchg or 0) >= gap_pct * 0.8:
            tags.append("Gap-Up Hold")
        if open_equals_low and (pchg or 0) >= 2.0:
            tags.append("Open=Low Drive")
        if day_range_pos >= 85.0 and (pchg or 0) >= 3.0:
            tags.append("Day High Breakout")
        if not tags and (pchg or 0) >= 3.0:
            tags.append("Intraday Gainer")
        if not tags:
            tags.append("Tracking")

        rows.append(
            {
                "Symbol": sym,
                "LTP (₹)": ltp,
                "Chg %": pchg,
                "Gap %": gap_pct,
                "Open": op,
                "High": hi,
                "Low": lo,
                "Prev Close": prev,
                "Day Range %": day_range_pos,
                "Volume": int(vol),
                "Turnover (₹L)": turnover_lakhs,
                "52W High": yr_hi,
                "52W Low": yr_lo,
                "From 52W High %": from_52w_high_pct,
                "30D Ret %": ret_30d,
                "365D Ret %": ret_365d,
                "Intraday Score": round(score, 1),
                "Intraday Tag": " | ".join(tags),
                "Screener URL": f"{BASE_URL}/company/{sym}/",
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Intraday Score", ascending=False).reset_index(drop=True)
    return snapshot, df


def evaluate_canslim_audit(
    client: ScreenerClient,
    intraday_rows: pd.DataFrame,
    market_snapshot: MarketDirectionSnapshot,
    max_stocks: int = 20,
    force_refresh: bool = False,
    progress_cb: Any = None,
) -> pd.DataFrame:
    """Enrich top intraday SME candidates with Screener fundamentals/technicals and score C-A-N-S-L-I-M."""
    if intraday_rows.empty:
        return pd.DataFrame()

    subset = intraday_rows.head(max_stocks).to_dict(orient="records")
    audit_rows: list[dict[str, Any]] = []

    m_pass = market_snapshot.regime_label == "Confirmed Uptrend"
    sme_idx_30d_proxy = 0.0  # benchmark baseline if 30d index series not fetched

    try:
        uni_map = {u.symbol.upper(): u for u in client.fetch_universe("Both (NSE Emerge + BSE SME)")}
    except Exception:
        uni_map = {}

    for idx, row in enumerate(subset, start=1):
        sym = row["Symbol"]
        if progress_cb:
            progress_cb(idx / len(subset), f"CANSLIM audit {idx}/{len(subset)}: {sym}")

        u_item = uni_map.get(sym.upper()) or UniverseStock(
            screener_id="",
            symbol=sym,
            name=sym,
            url_path=f"/company/{sym}/consolidated/",
            exchange_board="NSE-SME",
        )
        try:
            bundle = scan_single_company(
                client, u_item, chart_days=365, force_refresh=force_refresh
            )
        except Exception:
            continue

        f = bundle.fundamental
        t = bundle.technical

        # C: Current Quarterly / Half-Yearly Earnings & Sales acceleration (>= 20%)
        c_pat = f.latest_period_pat_yoy_pct
        c_sales = f.latest_period_sales_yoy_pct
        c_score = 0.0
        if c_pat is not None:
            c_score += max(0.0, min(10.0, (c_pat / 30.0) * 10.0))
        if c_sales is not None:
            c_score += max(0.0, min(5.0, (c_sales / 25.0) * 5.0))
        c_pass = bool((c_pat is not None and c_pat >= 20.0) or (c_sales is not None and c_sales >= 20.0))

        # A: Annual Earnings Growth (3Y / TTM >= 20%) & ROE/ROCE (>= 15%)
        a_gr = f.profit_cagr_3y_pct if f.profit_cagr_3y_pct is not None else f.profit_growth_ttm_pct
        a_ret = f.roe_pct if f.roe_pct is not None else f.roce_pct
        a_score = 0.0
        if a_gr is not None:
            a_score += max(0.0, min(10.0, (a_gr / 30.0) * 10.0))
        if a_ret is not None:
            a_score += max(0.0, min(10.0, (a_ret / 22.0) * 10.0))
        a_pass = bool((a_gr is not None and a_gr >= 18.0) and (a_ret is not None and a_ret >= 14.0))

        # N: New Highs / Near 52W or ATH High (<= 25% down) + Above 20 DEMA
        from_52w = row.get("From 52W High %") if row.get("From 52W High %") is not None else t.pct_from_52w_high
        from_ath = t.pct_from_ath
        near_high = bool(
            (from_52w is not None and from_52w >= -25.0)
            or (from_ath is not None and from_ath >= -25.0)
        )
        above_20dema = bool(t.pct_above_dema20 is not None and t.pct_above_dema20 > 0)
        n_score = 0.0
        if from_52w is not None:
            n_score += max(0.0, min(10.0, (1.0 - min(abs(from_52w), 35.0) / 35.0) * 10.0))
        if above_20dema:
            n_score += 5.0
        if t.pct_above_dema200 is None or t.pct_above_dema200 > 0:
            n_score += 5.0
        n_pass = near_high and above_20dema

        # S: Supply & Demand (Volume + Delivery + Intraday Range + Promoter skin) -> max 15
        s_score = 0.0
        if (row.get("Day Range %") or 0) >= 70.0:
            s_score += 4.0
        if (t.vol_ratio_latest or 0) >= 1.3:
            s_score += 4.0
        if (t.avg_delivery_20d_pct or 0) >= 40.0:
            s_score += 4.0
        if (f.promoter_holding_pct or 0) >= 50.0:
            s_score += 3.0
        s_pass = s_score >= 8.0

        # L: Leader / Relative Strength (30D/3M momentum + RSI > 40)
        r30 = row.get("30D Ret %") if row.get("30D Ret %") is not None else t.ret_1m_pct
        rsi_val = t.rsi_14
        l_score = 0.0
        if r30 is not None:
            l_score += max(0.0, min(8.0, ((r30 - sme_idx_30d_proxy + 5.0) / 30.0) * 8.0))
        if rsi_val is not None and rsi_val >= 40.0:
            l_score += 7.0 if 50.0 <= rsi_val <= 78.0 else 4.5
        l_pass = bool((rsi_val is not None and rsi_val >= 40.0) and (r30 is None or r30 > 0.0))

        # I: Institutional Sponsorship (FII + DII)
        inst_pct = f.institutional_holding_pct or 0.0
        i_score = max(0.0, min(10.0, inst_pct * 1.25))
        i_pass = inst_pct >= 2.0

        # M: Market Direction
        m_score = 5.0 if m_pass else (3.0 if "Mixed" in market_snapshot.regime_label else 1.0)

        canslim_total = round(
            c_score + a_score + n_score + s_score + l_score + i_score + m_score, 1
        )
        pillars_passed = sum([c_pass, a_pass, n_pass, s_pass, l_pass, i_pass, m_pass])
        letter_map = "".join(
            [
                "C" if c_pass else "·",
                "A" if a_pass else "·",
                "N" if n_pass else "·",
                "S" if s_pass else "·",
                "L" if l_pass else "·",
                "I" if i_pass else "·",
                "M" if m_pass else "·",
            ]
        )

        audit_rows.append(
            {
                "Symbol": sym,
                "Company": bundle.name,
                "Sector": f.sector or "-",
                "CANSLIM Score": canslim_total,
                "Checklist": letter_map,
                "Passed (/7)": pillars_passed,
                "LTP (₹)": row.get("LTP (₹)"),
                "Today %": row.get("Chg %"),
                "Turnover (₹L)": row.get("Turnover (₹L)"),
                "From 52W High %": from_52w,
                "From ATH %": from_ath,
                "vs 20DEMA %": t.pct_above_dema20,
                "vs 200DEMA %": t.pct_above_dema200,
                "RSI (14)": rsi_val,
                "Qtr PAT YoY %": c_pat,
                "Qtr Sales YoY %": c_sales,
                "ROE %": f.roe_pct,
                "ROCE %": f.roce_pct,
                "Inst %": inst_pct,
                "Promoter %": f.promoter_holding_pct,
                "Deliv 20D %": t.avg_delivery_20d_pct,
                "Red Flags": len(f.red_flags),
                "C_Score": round(c_score, 1),
                "A_Score": round(a_score, 1),
                "N_Score": round(n_score, 1),
                "S_Score": round(s_score, 1),
                "L_Score": round(l_score, 1),
                "I_Score": round(i_score, 1),
                "M_Score": round(m_score, 1),
                "Screener URL": f"{BASE_URL}{bundle.url_path}",
            }
        )

    out_df = pd.DataFrame(audit_rows)
    if not out_df.empty:
        out_df = out_df.sort_values(
            ["CANSLIM Score", "Passed (/7)"], ascending=[False, False]
        ).reset_index(drop=True)
    return out_df
