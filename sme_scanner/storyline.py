"""Narrative synthesis engine converting raw Screener tables, peers, and stress metrics into cohesive storylines."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .models import CompanyFullData


def _clean_col(col: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", str(col)).strip()


def _row_series(tbl: dict[str, Any], prefix: str, exclude_ttm: bool = False) -> list[tuple[str, float]]:
    cols = [_clean_col(c) for c in tbl.get("columns", [])]
    target = prefix.lower()
    for row in tbl.get("rows", []):
        lbl = str(row.get("label", "")).lower().replace("+", "").strip()
        if lbl == target or lbl.startswith(target):
            vals = row.get("values", [])
            out: list[tuple[str, float]] = []
            for idx in range(min(len(cols), len(vals))):
                c = cols[idx]
                v = vals[idx]
                if v is None:
                    continue
                if exclude_ttm and c.upper() == "TTM":
                    continue
                out.append((c, float(v)))
            return out
    return []


def _fmt_cr(val: float | None) -> str:
    if val is None:
        return "—"
    sign = "-" if val < 0 else ""
    av = abs(val)
    return f"{sign}₹{av:,.1f} Cr" if av < 100 else f"{sign}₹{av:,.0f} Cr"


def _fmt_pct(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "—"
    return f"{val:+.1f}%" if signed else f"{val:.1f}%"


def build_financial_storyline(
    bundle: CompanyFullData,
    stress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build cohesive editorial storylines for overall company fundamentals and each financial statement."""
    f = bundle.fundamental
    t = bundle.technical
    tables = bundle.raw_tables or {}

    pl = tables.get("profit-loss", {})
    qtr = tables.get("quarters", {})
    bs = tables.get("balance-sheet", {})
    cf = tables.get("cash-flow", {})
    rat = tables.get("ratios", {})
    sh = tables.get("shareholding", {})

    sales_ann = _row_series(pl, "Sales", exclude_ttm=True)
    sales_all = _row_series(pl, "Sales", exclude_ttm=False)
    pat_ann = _row_series(pl, "Net Profit", exclude_ttm=True)
    pat_all = _row_series(pl, "Net Profit", exclude_ttm=False)
    opm_all = _row_series(pl, "OPM", exclude_ttm=False)
    op_all = _row_series(pl, "Operating Profit", exclude_ttm=False)

    borr_bs = _row_series(bs, "Borrowings")
    eq_bs = _row_series(bs, "Equity Capital")
    res_bs = _row_series(bs, "Reserves")
    fa_bs = _row_series(bs, "Fixed Assets")
    cwip_bs = _row_series(bs, "CWIP")

    cfo_cf = _row_series(cf, "Cash from Operating Activity")
    fcf_cf = _row_series(cf, "Free Cash Flow")
    deb_rat = _row_series(rat, "Debtor Days")
    wc_rat = _row_series(rat, "Working Capital Days")

    # 1. Growth Trajectory Story
    latest_sales = sales_all[-1] if sales_all else None
    first_sales = sales_ann[0] if sales_ann else None
    latest_pat = pat_all[-1] if pat_all else None
    first_pat = pat_ann[0] if pat_ann else None

    sales_gr = f.sales_growth_ttm_pct if f.sales_growth_ttm_pct is not None else f.sales_cagr_3y_pct
    pat_gr = f.profit_growth_ttm_pct if f.profit_growth_ttm_pct is not None else f.profit_cagr_3y_pct

    if first_sales and latest_sales and len(sales_ann) >= 2 and first_sales[0] != latest_sales[0]:
        scale_phrase = (
            f"expanded annual revenue from **{_fmt_cr(first_sales[1])}** ({first_sales[0]}) to "
            f"**{_fmt_cr(latest_sales[1])}** ({latest_sales[0]})"
        )
    elif latest_sales:
        scale_phrase = f"generated **{_fmt_cr(latest_sales[1])}** in revenue ({latest_sales[0]})"
    else:
        scale_phrase = "has limited multi-year P&L history on Screener"

    mom_note = ""
    if f.latest_period_sales_yoy_pct is not None and f.sales_cagr_3y_pct is not None:
        diff = f.latest_period_sales_yoy_pct - f.sales_cagr_3y_pct
        if diff >= 8:
            mom_note = f" Latest period growth ({_fmt_pct(f.latest_period_sales_yoy_pct, True)} YoY in {f.latest_period_label}) is **accelerating** above its 3Y CAGR ({_fmt_pct(f.sales_cagr_3y_pct)})."
        elif diff <= -10:
            mom_note = f" However, latest period sales ({_fmt_pct(f.latest_period_sales_yoy_pct, True)} YoY in {f.latest_period_label}) slowed compared with its 3Y CAGR ({_fmt_pct(f.sales_cagr_3y_pct)})."
        else:
            mom_note = f" Latest period momentum ({_fmt_pct(f.latest_period_sales_yoy_pct, True)} YoY) tracks its 3Y trend ({_fmt_pct(f.sales_cagr_3y_pct)})."
    elif f.latest_period_sales_yoy_pct is not None:
        mom_note = f" Recent {f.latest_period_label or 'period'} sales moved **{_fmt_pct(f.latest_period_sales_yoy_pct, True)} YoY** and PAT **{_fmt_pct(f.latest_period_pat_yoy_pct, True)} YoY**."

    growth_story = f"{bundle.name} {scale_phrase}." + mom_note

    # 2. Margin & Operating Leverage Story
    opm_now = f.opm_latest_pct if f.opm_latest_pct is not None else (opm_all[-1][1] if opm_all else None)
    pat_margin = (
        round((latest_pat[1] / latest_sales[1]) * 100.0, 1)
        if (latest_pat and latest_sales and latest_sales[1] > 0)
        else None
    )
    lev_phrase = ""
    if pat_gr is not None and sales_gr is not None:
        if pat_gr - sales_gr >= 5:
            lev_phrase = (
                f" Earnings compounded faster (**{_fmt_pct(pat_gr, True)}**) than top-line (**{_fmt_pct(sales_gr, True)}**), "
                "evidencing real operating leverage or margin expansion."
            )
        elif sales_gr - pat_gr >= 8:
            lev_phrase = (
                f" Profit growth (**{_fmt_pct(pat_gr, True)}**) trailed revenue growth (**{_fmt_pct(sales_gr, True)}**), "
                "pointing to cost, interest, or mix pressure."
            )
        else:
            lev_phrase = f" Profitability moved broadly in step with revenue (**{_fmt_pct(pat_gr, True)}** vs **{_fmt_pct(sales_gr, True)}**)."

    margin_story = (
        f"Operating margins stand at **{_fmt_pct(opm_now)}** "
        + (f"({f.opm_expansion_bps:+.0f} bps vs 3Y average) " if f.opm_expansion_bps is not None else "")
        + (f"with **{_fmt_pct(pat_margin)}** net margin and capital efficiency of **{f.roce_pct:.1f}% ROCE / {f.roe_pct or 0:.1f}% ROE**." if (pat_margin is not None and f.roce_pct is not None) else ".")
        + lev_phrase
    )

    # 3. Balance Sheet & Cash Quality Story
    cfo_ratio = stress["cfo_3y_ratio"] if (stress and stress.get("cfo_3y_ratio") is not None) else (f.cfo_to_pat_3y if f.cfo_to_pat_3y is not None else f.cfo_to_pat_latest)
    de_val = f.debt_to_equity
    cash_parts: list[str] = []
    if cfo_ratio is not None:
        if cfo_ratio >= 0.8:
            cash_parts.append(f"Strong cash conversion (**{cfo_ratio:.2f}x** CFO/PAT) confirms reported profits are backed by real cash inflows")
        elif cfo_ratio >= 0.5:
            cash_parts.append(f"Moderate cash conversion (**{cfo_ratio:.2f}x** CFO/PAT) shows part of earnings goes into growth working capital")
        else:
            cash_parts.append(f"Weak cash conversion (**{cfo_ratio:.2f}x** CFO/PAT) signals cash is tied up in receivables or inventory")
    if de_val is not None:
        if de_val <= 0.25:
            cash_parts.append(f"with a nearly debt-free balance sheet (**D/E {de_val:.2f}x**)")
        elif de_val <= 0.8:
            cash_parts.append(f"with manageable leverage (**D/E {de_val:.2f}x**)")
        else:
            cash_parts.append(f"alongside elevated leverage (**D/E {de_val:.2f}x**)")
    if f.working_capital_days is not None or f.debtor_days is not None:
        cash_parts.append(
            f"and **{f.debtor_days if f.debtor_days is not None else '—'}d** debtor days / **{f.working_capital_days if f.working_capital_days is not None else '—'}d** working capital cycle."
        )
    cash_story = " ".join(cash_parts).strip() or "Cash flow and balance-sheet depth require more annual filings."

    # 4. Headline Executive Summary Paragraph
    cmp_val = t.cmp if t.cmp is not None else f.cmp
    price_story = ""
    if cmp_val is not None:
        dema_tag = (
            "holding above its 20 DEMA"
            if (t.pct_above_dema20 is not None and t.pct_above_dema20 > 0)
            else "trading below its 20 DEMA"
        )
        high_tag = (
            f"currently **{abs(t.pct_from_52w_high):.1f}% below** its 52-week high"
            if (t.pct_from_52w_high is not None and t.pct_from_52w_high < 0)
            else "right near its 52-week high"
        )
        price_story = f" Technically, at **₹{cmp_val:,.1f}** (P/E **{f.pe or '—'}x**), the stock is {dema_tag} and {high_tag}."

    headline = (
        f"**{bundle.name}** ({f.industry or f.sector or 'SME'}) {scale_phrase}, delivering **{opm_now or '—'}% OPM** "
        f"and **{f.roce_pct or '—'}% ROCE**. "
        + (f"3Y CFO/PAT conversion stands at **{cfo_ratio:.2f}x** with **D/E {de_val:.2f}x**." if (cfo_ratio is not None and de_val is not None) else "")
        + price_story
    )

    # 5. Statement-by-Statement Tab Narratives (so Screener tables tell a story instead of looking raw)
    q_sales = _row_series(qtr, "Sales")
    q_pat = _row_series(qtr, "Net Profit")
    q_opm = _row_series(qtr, "OPM")
    quarters_story = (
        f"Across **{len(q_sales)}** reported periods, latest sales hit **{_fmt_cr(q_sales[-1][1])}** ({q_sales[-1][0]}) "
        f"with **{_fmt_cr(q_pat[-1][1]) if q_pat else '—'}** net profit and **{q_opm[-1][1] if q_opm else '—'}%** OPM."
        + (
            f" YoY momentum: Sales **{_fmt_pct(f.latest_period_sales_yoy_pct, True)}**, PAT **{_fmt_pct(f.latest_period_pat_yoy_pct, True)}**."
            if f.latest_period_sales_yoy_pct is not None
            else ""
        )
        if q_sales
        else "Half-yearly / quarterly cadence will populate once Screener publishes multiple periods."
    )

    pl_story = (
        f"Long-term P&L trajectory: Sales grew from **{_fmt_cr(first_sales[1])}** ({first_sales[0]}) to **{_fmt_cr(latest_sales[1])}** ({latest_sales[0]}), "
        f"while Net Profit scaled from **{_fmt_cr(first_pat[1]) if first_pat else '—'}** to **{_fmt_cr(latest_pat[1]) if latest_pat else '—'}**."
        + (f" 3Y Sales CAGR: **{_fmt_pct(f.sales_cagr_3y_pct)}** · 3Y PAT CAGR: **{_fmt_pct(f.profit_cagr_3y_pct)}**." if f.sales_cagr_3y_pct is not None else "")
        if (first_sales and latest_sales)
        else growth_story
    )

    nw_now = (eq_bs[-1][1] + res_bs[-1][1]) if (eq_bs and res_bs) else None
    nw_prev = (eq_bs[0][1] + res_bs[0][1]) if (len(eq_bs) >= 2 and len(res_bs) >= 2) else None
    bs_story = (
        f"Shareholders' equity stands at **{_fmt_cr(nw_now)}** "
        + (f"(up from **{_fmt_cr(nw_prev)}** in {eq_bs[0][0]}) " if nw_prev is not None else "")
        + f"against **{_fmt_cr(borr_bs[-1][1]) if borr_bs else '—'}** in borrowings (D/E **{de_val if de_val is not None else '—'}x**). "
        + (f"Fixed Assets + CWIP total **{_fmt_cr((fa_bs[-1][1] if fa_bs else 0.0) + (cwip_bs[-1][1] if cwip_bs else 0.0))}**." if fa_bs else "")
    )

    tot_cfo = round(sum(v for _, v in cfo_cf[-3:]), 1) if cfo_cf else None
    cf_story = (
        f"Latest annual Operating Cash Flow is **{_fmt_cr(cfo_cf[-1][1])}** ({cfo_cf[-1][0]})"
        + (f", bringing 3-year cumulative CFO to **{_fmt_cr(tot_cfo)}**" if len(cfo_cf) >= 2 and tot_cfo is not None else "")
        + (f" and latest Free Cash Flow to **{_fmt_cr(fcf_cf[-1][1])}**." if fcf_cf else ".")
        if cfo_cf
        else "Cash flow statement history is limited for this listing."
    )

    rat_story = (
        f"Receivable days sit at **{deb_rat[-1][1]:.0f}d** "
        + (f"(change of **{f.debtor_days_change:+.0f}d** vs prior year) " if f.debtor_days_change is not None else "")
        + (f"and overall Working Capital Days stand at **{wc_rat[-1][1]:.0f}d**." if wc_rat else ".")
        if deb_rat
        else "Working capital efficiency ratios will populate with full annual disclosures."
    )

    prom_row = _row_series(sh, "Promoters")
    fii_row = _row_series(sh, "FIIs")
    dii_row = _row_series(sh, "DIIs")
    sh_story = (
        f"Promoters hold **{prom_row[-1][1]:.2f}%** "
        + (f"({f.promoter_change_pct:+.2f}% vs earliest reported quarter)" if f.promoter_change_pct is not None else "")
        + f", alongside **{(fii_row[-1][1] if fii_row else 0.0) + (dii_row[-1][1] if dii_row else 0.0):.2f}%** institutional ownership (FII + DII)."
        if prom_row
        else "Shareholding breakdown is currently unavailable."
    )

    return {
        "headline": headline,
        "growth_story": growth_story,
        "margin_story": margin_story,
        "cash_story": cash_story,
        "quarters_story": quarters_story,
        "pl_story": pl_story,
        "bs_story": bs_story,
        "cf_story": cf_story,
        "ratios_story": rat_story,
        "shareholding_story": sh_story,
    }


def build_peer_storyline(bundle: CompanyFullData, peers_df: pd.DataFrame) -> str:
    """Summarize where the target SME ranks versus listed sector peers on ROCE, growth, and valuation."""
    if peers_df.empty:
        return "No listed peer comparison data is available on Screener for this industry yet."

    f = bundle.fundamental
    med_roce = float(peers_df["ROCE %"].dropna().median()) if peers_df["ROCE %"].notna().any() else None
    med_pe = float(peers_df["P/E"].dropna().median()) if peers_df["P/E"].notna().any() else None
    med_sales = float(peers_df["Qtr Sales YoY %"].dropna().median()) if peers_df["Qtr Sales YoY %"].notna().any() else None
    med_npm = float(peers_df["Qtr NPM %"].dropna().median()) if "Qtr NPM %" in peers_df and peers_df["Qtr NPM %"].notna().any() else None

    parts: list[str] = [f"Among **{len(peers_df)} listed peers** in **{f.industry or f.sector or 'its sector'}**:"]
    if f.roce_pct is not None and med_roce is not None:
        edge = "outperforms" if f.roce_pct >= med_roce + 2 else ("trails" if f.roce_pct <= med_roce - 2 else "matches")
        parts.append(f"**{bundle.name}** {edge} the peer median ROCE (**{f.roce_pct:.1f}%** vs **{med_roce:.1f}%**).")
    if f.latest_period_sales_yoy_pct is not None and med_sales is not None:
        grow_rel = "faster than" if f.latest_period_sales_yoy_pct > med_sales else "slower than"
        parts.append(f"Recent top-line growth (**{f.latest_period_sales_yoy_pct:+.1f}%**) is {grow_rel} sector median (**{med_sales:+.1f}%**).")
    if f.pe is not None and med_pe is not None:
        val_rel = "a premium to" if f.pe > med_pe * 1.15 else ("a discount to" if f.pe < med_pe * 0.85 else "in line with")
        parts.append(f"At **{f.pe:.1f}x P/E**, it trades at {val_rel} the peer median (**{med_pe:.1f}x**).")
    if med_npm is not None:
        parts.append(f"(Peer median quarterly net margin: **{med_npm:.1f}%**.)")
    return " ".join(parts)


def build_stage6_memo_story(
    bundle: CompanyFullData,
    stress: dict[str, Any],
    memo: dict[str, Any],
    verdict_str: str,
    cmp_val: float,
    triangulated_fair: float | None,
    downside_price: float | None,
    mos_pct: float | None,
) -> str:
    """Assemble Stages 1–6 into one readable investment thesis narrative."""
    f = bundle.fundamental
    fin_story = build_financial_storyline(bundle, stress=stress)

    s3_guid = str(memo.get("prior_guidance_vs_delivery", "")).strip() or "Not logged yet in Stage 3."
    s3_chk = str(memo.get("next_2q_checkpoints", "")).strip() or "Add 2-quarter execution checkpoints in Stage 3."
    s4_ind = f"{memo.get('demand_driver', 'Demand cycle not set')} · {memo.get('exposure_test', 'Exposure not scored')} (Tailwind {memo.get('tailwind_rating', '—')}/5)"
    s5_moat = str(memo.get("moat_answer", "")).strip() or "Competitive moat test not completed in Stage 5."

    val_line = (
        f"At CMP **₹{cmp_val:,.2f}**, blended fair value (P/E + EV/EBITDA) is **₹{triangulated_fair:,.2f}** "
        f"(downside case **₹{downside_price:,.2f}**), offering **{mos_pct:+.1f}% Margin of Safety** → Verdict: **{verdict_str}**."
        if (triangulated_fair and mos_pct is not None)
        else f"At CMP **₹{cmp_val:,.2f}**, complete valuation multiples above to compute fair value and Margin of Safety (**{verdict_str}**)."
    )

    return (
        f"### Investment Storyline — {bundle.name}\n\n"
        f"**1. Business & Growth Story:** {fin_story['headline']}\n\n"
        f"**2. Margin & Cash Stress Verdict (`{stress.get('verdict', '—')}`):** {fin_story['margin_story']} {fin_story['cash_story']}\n\n"
        f"**3. Concall & Management Story:** {s3_guid}\n- *Checkpoints:* {s3_chk}\n\n"
        f"**4. Industry Tailwind & Competitive Moat:** {s4_ind}. *Moat edge:* {s5_moat}\n\n"
        f"**5. Valuation & Action Plan:** {val_line}"
    )
