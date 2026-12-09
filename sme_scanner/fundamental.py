"""SME Fundamental Analyzer, Cash-Flow Quality Checker, and Red-Flag Engine."""

from __future__ import annotations

import re
from typing import Any

from .models import FundamentalMetrics
from .screener_client import parse_number


def _find_row(table: dict[str, Any], prefix: str) -> dict[str, Any] | None:
    target = prefix.lower().strip()
    for row in table.get("rows", []):
        label = row.get("label", "").lower().replace("+", "").strip()
        if label == target or label.startswith(target):
            return row
    return None


def _last_valid(values: list[float | None]) -> float | None:
    for v in reversed(values):
        if v is not None:
            return v
    return None


def _prev_valid(values: list[float | None]) -> float | None:
    found = 0
    for v in reversed(values):
        if v is not None:
            found += 1
            if found == 2:
                return v
    return None


def _clean_col_key(col: str) -> str:
    # Normalize "Mar 2023 (S)" -> "Mar 2023"
    return re.sub(r"\s*\([^)]*\)", "", col).strip()


def _parse_high_low(raw: str | None) -> tuple[float | None, float | None]:
    if not raw or "/" not in raw:
        return None, None
    parts = raw.split("/", 1)
    return parse_number(parts[0]), parse_number(parts[1])


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def analyze_fundamentals(page_data: dict[str, Any]) -> FundamentalMetrics:
    """Compute SME fundamental metrics, red/green flags, and 0-100 fundamental score."""
    top = page_data.get("top_ratios", {})
    ranges = page_data.get("ranges", {})
    tables = page_data.get("tables", {})

    high_52w, low_52w = _parse_high_low(top.get("High / Low"))
    cmp_val = parse_number(top.get("Current Price"))
    book_val = parse_number(top.get("Book Value"))
    pe_val = parse_number(top.get("Stock P/E"))
    pb_val = round(cmp_val / book_val, 2) if (cmp_val and book_val and book_val > 0) else None
    roce_val = parse_number(top.get("ROCE"))
    roe_val = parse_number(top.get("ROE"))

    # Growth ranges
    sales_rng = ranges.get("Compounded Sales Growth", {})
    profit_rng = ranges.get("Compounded Profit Growth", {})
    sales_ttm = sales_rng.get("TTM")
    sales_3y = sales_rng.get("3 Years")
    sales_5y = sales_rng.get("5 Years")
    profit_ttm = profit_rng.get("TTM")
    profit_3y = profit_rng.get("3 Years")
    profit_5y = profit_rng.get("5 Years")

    # Latest Half-Yearly / Quarterly YoY check
    q_tbl = tables.get("quarters", {})
    q_cols = q_tbl.get("columns", [])
    latest_q_label = _clean_col_key(q_cols[-1]) if q_cols else ""
    q_sales_row = _find_row(q_tbl, "Sales")
    q_yoy_row = _find_row(q_tbl, "YoY Sales growth")
    q_pat_row = _find_row(q_tbl, "Net Profit")

    latest_q_sales_yoy = _last_valid(q_yoy_row["values"]) if q_yoy_row else None
    latest_q_pat_yoy: float | None = None
    if q_pat_row and len(q_cols) >= 3:
        # Compare latest column against the matching period 1 year earlier (e.g. Sep 2026 vs Sep 2025)
        vals = q_pat_row["values"]
        latest_pat = vals[-1] if vals else None
        latest_col = _clean_col_key(q_cols[-1])
        latest_month = latest_col.split()[0] if latest_col else ""
        prior_pat = None
        for idx in range(len(q_cols) - 2, -1, -1):
            col_clean = _clean_col_key(q_cols[idx])
            if col_clean.startswith(latest_month) and idx < len(vals):
                prior_pat = vals[idx]
                break
        if latest_pat is not None and prior_pat is not None and abs(prior_pat) > 0:
            latest_q_pat_yoy = round(((latest_pat - prior_pat) / abs(prior_pat)) * 100.0, 1)

    # Annual P&L
    pl_tbl = tables.get("profit-loss", {})
    pl_cols = [_clean_col_key(c) for c in pl_tbl.get("columns", [])]
    pl_sales_row = _find_row(pl_tbl, "Sales")
    pl_op_row = _find_row(pl_tbl, "Operating Profit")
    pl_opm_row = _find_row(pl_tbl, "OPM")
    pl_int_row = _find_row(pl_tbl, "Interest")
    pl_pat_row = _find_row(pl_tbl, "Net Profit")

    # Fallback TTM sales/profit growth if ranges table left TTM blank
    if sales_ttm is None and pl_sales_row:
        s_gr_row = _find_row(pl_tbl, "Sales growth")
        if s_gr_row:
            sales_ttm = _last_valid(s_gr_row["values"])
    if sales_ttm is None and latest_q_sales_yoy is not None:
        sales_ttm = latest_q_sales_yoy

    opm_latest: float | None = None
    opm_3y_avg: float | None = None
    opm_exp_bps: float | None = None
    if pl_opm_row:
        opm_vals = [v for v in pl_opm_row["values"] if v is not None]
        if opm_vals:
            opm_latest = opm_vals[-1]
            hist = opm_vals[-4:-1] if len(opm_vals) >= 4 else opm_vals[:-1]
            if hist:
                opm_3y_avg = round(sum(hist) / len(hist), 2)
                opm_exp_bps = round((opm_latest - opm_3y_avg) * 100.0, 0)

    interest_cov: float | None = None
    if pl_op_row and pl_int_row:
        ebit_approx = _last_valid(pl_op_row["values"])
        int_val = _last_valid(pl_int_row["values"])
        if ebit_approx is not None and int_val is not None:
            if int_val > 0:
                interest_cov = round(ebit_approx / int_val, 2)
            elif ebit_approx > 0:
                interest_cov = 99.0

    # Balance Sheet
    bs_tbl = tables.get("balance-sheet", {})
    eq_cap = _last_valid((_find_row(bs_tbl, "Equity Capital") or {}).get("values", []))
    reserves = _last_valid((_find_row(bs_tbl, "Reserves") or {}).get("values", []))
    borrowings = _last_valid((_find_row(bs_tbl, "Borrowings") or {}).get("values", []))
    fixed_assets = _last_valid((_find_row(bs_tbl, "Fixed Assets") or {}).get("values", []))
    cwip = _last_valid((_find_row(bs_tbl, "CWIP") or {}).get("values", []))

    debt_to_equity: float | None = None
    if borrowings is not None and eq_cap is not None and reserves is not None:
        net_worth = eq_cap + reserves
        if net_worth > 0:
            debt_to_equity = round(borrowings / net_worth, 2)

    cwip_pct: float | None = None
    if cwip is not None and fixed_assets is not None and (fixed_assets + cwip) > 0:
        cwip_pct = round((cwip / (fixed_assets + cwip)) * 100.0, 1)

    # Cash Flow aligned by Fiscal Year column name with Annual P&L
    cf_tbl = tables.get("cash-flow", {})
    cf_cols = [_clean_col_key(c) for c in cf_tbl.get("columns", [])]
    cfo_row = _find_row(cf_tbl, "Cash from Operating Activity")
    fcf_row = _find_row(cf_tbl, "Free Cash Flow")

    cfo_latest: float | None = _last_valid(cfo_row["values"]) if cfo_row else None
    fcf_latest: float | None = _last_valid(fcf_row["values"]) if fcf_row else None

    pat_latest: float | None = None
    cfo_to_pat_latest: float | None = None
    cfo_to_pat_3y: float | None = None

    if pl_pat_row and pl_cols:
        pl_pat_by_col = {
            pl_cols[i]: pl_pat_row["values"][i]
            for i in range(min(len(pl_cols), len(pl_pat_row["values"])))
        }
        non_ttm_pat = [v for c, v in zip(pl_cols, pl_pat_row["values"]) if c.upper() != "TTM" and v is not None]
        pat_latest = non_ttm_pat[-1] if non_ttm_pat else _last_valid(pl_pat_row["values"])

        if cfo_row and cf_cols:
            matched_pairs: list[tuple[float, float]] = []
            for idx, col in enumerate(cf_cols):
                if idx < len(cfo_row["values"]):
                    cfo_v = cfo_row["values"][idx]
                    pat_v = pl_pat_by_col.get(col)
                    if cfo_v is not None and pat_v is not None:
                        matched_pairs.append((cfo_v, pat_v))
            if matched_pairs:
                last_cfo, last_pat = matched_pairs[-1]
                if last_pat > 0:
                    cfo_to_pat_latest = round(last_cfo / last_pat, 2)
                recent3 = matched_pairs[-3:]
                sum_cfo = sum(p[0] for p in recent3)
                sum_pat = sum(p[1] for p in recent3)
                if sum_pat > 0:
                    cfo_to_pat_3y = round(sum_cfo / sum_pat, 2)

    # Ratios (Debtor Days & Working Capital Days)
    rat_tbl = tables.get("ratios", {})
    deb_row = _find_row(rat_tbl, "Debtor Days")
    wc_row = _find_row(rat_tbl, "Working Capital Days")
    roce_hist_row = _find_row(rat_tbl, "ROCE")

    if roce_val is None and roce_hist_row:
        roce_val = _last_valid(roce_hist_row["values"])

    debtor_days = _last_valid(deb_row["values"]) if deb_row else None
    debtor_prev = _prev_valid(deb_row["values"]) if deb_row else None
    debtor_change = (
        round(debtor_days - debtor_prev, 1)
        if (debtor_days is not None and debtor_prev is not None)
        else None
    )

    wc_days = _last_valid(wc_row["values"]) if wc_row else None
    wc_prev = _prev_valid(wc_row["values"]) if wc_row else None
    wc_change = (
        round(wc_days - wc_prev, 1)
        if (wc_days is not None and wc_prev is not None)
        else None
    )

    # Shareholding
    shp_tbl = tables.get("shareholding", {})
    prom_row = _find_row(shp_tbl, "Promoters")
    fii_row = _find_row(shp_tbl, "FIIs")
    dii_row = _find_row(shp_tbl, "DIIs")
    sh_count_row = _find_row(shp_tbl, "No. of Shareholders")

    prom_pct = _last_valid(prom_row["values"]) if prom_row else None
    prom_prev = _prev_valid(prom_row["values"]) if prom_row else None
    prom_chg = (
        round(prom_pct - prom_prev, 2)
        if (prom_pct is not None and prom_prev is not None)
        else None
    )
    fii_pct = _last_valid(fii_row["values"]) if fii_row else 0.0
    dii_pct = _last_valid(dii_row["values"]) if dii_row else 0.0
    inst_pct = round((fii_pct or 0.0) + (dii_pct or 0.0), 2)
    sh_count_raw = _last_valid(sh_count_row["values"]) if sh_count_row else None
    sh_count = int(sh_count_raw) if sh_count_raw is not None else None

    # Effective growth metrics for scoring/PEG
    eff_sales_gr = sales_ttm if sales_ttm is not None else sales_3y
    eff_profit_gr = profit_ttm if profit_ttm is not None else profit_3y
    peg_val: float | None = None
    growth_for_peg = profit_3y if (profit_3y and profit_3y > 0) else profit_ttm
    if pe_val is not None and pe_val > 0 and growth_for_peg is not None and growth_for_peg > 0:
        peg_val = round(pe_val / growth_for_peg, 2)

    # --- SME Red Flags & Green Flags ---
    red_flags: list[str] = []
    green_flags: list[str] = []

    if prom_pct is not None:
        if prom_pct < 45.0:
            red_flags.append(f"Low Promoter Holding ({prom_pct:.1f}% < 45%)")
        elif prom_pct >= 60.0:
            green_flags.append(f"High Promoter Skin-in-the-Game ({prom_pct:.1f}%)")
    if prom_chg is not None:
        if prom_chg <= -2.0:
            red_flags.append(f"Promoter Stake Reduced ({prom_chg:+.2f}%)")
        elif prom_chg >= 0.5:
            green_flags.append(f"Promoter Stake Increased ({prom_chg:+.2f}%)")

    if debt_to_equity is not None:
        if debt_to_equity > 1.0:
            red_flags.append(f"High Leverage (D/E {debt_to_equity:.2f}x > 1.0)")
        elif debt_to_equity <= 0.2:
            green_flags.append(f"Virtually Debt-Free (D/E {debt_to_equity:.2f}x)")

    if interest_cov is not None and interest_cov < 2.5:
        red_flags.append(f"Weak Interest Coverage ({interest_cov:.1f}x < 2.5x)")

    cfo_metric = cfo_to_pat_3y if cfo_to_pat_3y is not None else cfo_to_pat_latest
    if cfo_metric is not None:
        if cfo_metric < 0.4:
            red_flags.append(f"Weak Cash Conversion (CFO/PAT {cfo_metric:.2f}x)")
        elif cfo_metric >= 0.85:
            green_flags.append(f"Strong Cash Conversion (CFO/PAT {cfo_metric:.2f}x)")
    elif cfo_latest is not None and cfo_latest < 0:
        red_flags.append(f"Negative Operating Cash Flow (₹{cfo_latest:.1f} Cr)")

    if debtor_days is not None:
        if debtor_days > 120:
            red_flags.append(f"High Receivables ({debtor_days:.0f} Debtor Days)")
        if debtor_change is not None and debtor_change > 30:
            red_flags.append(f"Receivables Spiked (+{debtor_change:.0f} days)")

    if wc_change is not None and wc_change > 40:
        red_flags.append(f"Working Capital Stretched (+{wc_change:.0f} days)")

    if opm_exp_bps is not None:
        if opm_exp_bps < -300:
            red_flags.append(f"OPM Margin Compression ({opm_exp_bps:.0f} bps vs avg)")
        elif opm_exp_bps >= 200:
            green_flags.append(f"Expanding Operating Margins (+{opm_exp_bps:.0f} bps)")

    if pe_val is not None and pe_val > 70 and (eff_profit_gr is None or eff_profit_gr < 40):
        red_flags.append(f"Expensive Valuation (P/E {pe_val:.1f}x without matching growth)")

    if cwip_pct is not None and cwip_pct >= 10.0:
        green_flags.append(f"Active Capex Pipeline (CWIP {cwip_pct:.1f}% of Fixed Assets)")

    if inst_pct >= 5.0:
        green_flags.append(f"Institutional Participation (FII+DII {inst_pct:.1f}%)")

    # --- Fundamental Sub-Scores (Total 100) ---
    # 1. Growth (25 pts)
    s_gr = 0.0
    if eff_sales_gr is not None:
        s_gr += _clamp((eff_sales_gr / 30.0) * 12.5, 0.0, 12.5)
    if eff_profit_gr is not None:
        s_gr += _clamp((eff_profit_gr / 35.0) * 12.5, 0.0, 12.5)

    # 2. Profitability & Capital Efficiency (25 pts)
    s_prof = 0.0
    if roce_val is not None:
        s_prof += _clamp((roce_val / 25.0) * 12.0, 0.0, 12.0)
    if roe_val is not None:
        s_prof += _clamp((roe_val / 22.0) * 7.0, 0.0, 7.0)
    if opm_latest is not None:
        s_prof += _clamp((opm_latest / 20.0) * 4.0, 0.0, 4.0)
    if opm_exp_bps is not None:
        s_prof += _clamp(((opm_exp_bps + 200.0) / 400.0) * 2.0, 0.0, 2.0)

    # 3. Balance Sheet & Cash Flow (30 pts)
    s_cash = 0.0
    if debt_to_equity is not None:
        if debt_to_equity <= 0.15:
            s_cash += 10.0
        elif debt_to_equity <= 0.5:
            s_cash += 8.0
        elif debt_to_equity <= 1.0:
            s_cash += 4.5
        elif debt_to_equity <= 1.5:
            s_cash += 1.5
    else:
        s_cash += 4.0

    if cfo_metric is not None:
        s_cash += _clamp(cfo_metric * 10.0, 0.0, 10.0)
    elif cfo_latest is not None and cfo_latest > 0:
        s_cash += 6.0

    if debtor_days is not None:
        if debtor_days <= 45:
            s_cash += 6.0
        elif debtor_days <= 90:
            s_cash += 4.0
        elif debtor_days <= 130:
            s_cash += 2.0
    else:
        s_cash += 3.0

    if fcf_latest is not None and fcf_latest > 0:
        s_cash += 4.0
    elif interest_cov is not None and interest_cov >= 4.0:
        s_cash += 2.5

    # 4. Governance & Valuation (20 pts)
    s_gov = 0.0
    if prom_pct is not None:
        s_gov += _clamp(((prom_pct - 25.0) / 40.0) * 8.0, 0.0, 8.0)
    if prom_chg is not None and prom_chg >= 0:
        s_gov += 2.0

    if peg_val is not None:
        if peg_val <= 0.8:
            s_gov += 10.0
        elif peg_val <= 1.5:
            s_gov += 7.5
        elif peg_val <= 2.5:
            s_gov += 4.5
        else:
            s_gov += 1.5
    elif pe_val is not None and pe_val > 0:
        if pe_val <= 20:
            s_gov += 8.5
        elif pe_val <= 35:
            s_gov += 6.0
        elif pe_val <= 55:
            s_gov += 3.5
        else:
            s_gov += 1.0

    penalty = min(25.0, len(red_flags) * 4.0)
    total_funda = _clamp(s_gr + s_prof + s_cash + s_gov - penalty, 0.0, 100.0)

    return FundamentalMetrics(
        sector=page_data.get("sector", ""),
        industry=page_data.get("industry", ""),
        exchange_tag=page_data.get("exchange_tag", ""),
        market_cap_cr=parse_number(top.get("Market Cap")),
        cmp=cmp_val,
        high_52w=high_52w,
        low_52w=low_52w,
        pe=pe_val,
        book_value=book_val,
        pb=pb_val,
        peg=peg_val,
        div_yield_pct=parse_number(top.get("Dividend Yield")),
        roce_pct=roce_val,
        roe_pct=roe_val,
        sales_growth_ttm_pct=sales_ttm,
        sales_cagr_3y_pct=sales_3y,
        sales_cagr_5y_pct=sales_5y,
        profit_growth_ttm_pct=profit_ttm,
        profit_cagr_3y_pct=profit_3y,
        profit_cagr_5y_pct=profit_5y,
        latest_period_label=latest_q_label,
        latest_period_sales_yoy_pct=latest_q_sales_yoy,
        latest_period_pat_yoy_pct=latest_q_pat_yoy,
        opm_latest_pct=opm_latest,
        opm_3y_avg_pct=opm_3y_avg,
        opm_expansion_bps=opm_exp_bps,
        debt_to_equity=debt_to_equity,
        interest_coverage=interest_cov,
        cwip_pct_fixed_assets=cwip_pct,
        cfo_latest_cr=cfo_latest,
        pat_latest_cr=pat_latest,
        cfo_to_pat_latest=cfo_to_pat_latest,
        cfo_to_pat_3y=cfo_to_pat_3y,
        fcf_latest_cr=fcf_latest,
        debtor_days=debtor_days,
        debtor_days_change=debtor_change,
        working_capital_days=wc_days,
        wc_days_change=wc_change,
        promoter_holding_pct=prom_pct,
        promoter_change_pct=prom_chg,
        institutional_holding_pct=inst_pct,
        shareholder_count=sh_count,
        pros=page_data.get("pros", []),
        cons=page_data.get("cons", []),
        red_flags=red_flags,
        green_flags=green_flags,
        score_growth=round(s_gr, 1),
        score_profitability=round(s_prof, 1),
        score_cash_balance=round(s_cash, 1),
        score_governance_val=round(s_gov, 1),
        red_flag_penalty=round(penalty, 1),
        fundamental_score=round(total_funda, 1),
    )
