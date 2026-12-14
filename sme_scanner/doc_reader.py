"""Autonomous PDF reader & highlight extractor for Concall Transcripts, PPTs & Annual Reports."""

from __future__ import annotations

import io
import os
import re
from typing import Any

import requests
from pypdf import PdfReader

from .screener_client import ScreenerClient

DOC_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.nseindia.com/",
    "Accept": "application/pdf,application/octet-stream,*/*",
}

GUIDANCE_KW = (
    "guidance", "guided", "target", "expect", "outlook", "fy26", "fy27", "fy28",
    "ebitda margin", "opm", "revenue growth", "pat growth", "run rate", "cagr",
    "forecast", "projected", "aiming", "sustainable margin",
)
ORDER_DEMAND_KW = (
    "order book", "orderbook", "orders", "pipeline", "backlog", "tender", "loa",
    "contract", "demand", "export", "domestic", "customer", "client", "wallet share",
    "new product", "approval", "rdso", "qualification",
)
CAPEX_KW = (
    "capex", "capacity", "expansion", "plant", "facility", "commission", "greenfield",
    "brownfield", "utilization", "utilisation", "line", "warehouse", "manufacturing",
    "machinery", "phase",
)
RISK_KW = (
    "risk", "headwind", "delay", "debtor", "receivable", "working capital", "inventory",
    "slowdown", "raw material", "price pressure", "margin pressure", "competition",
    "concentration", "challenge", "shortage", "attrition", "litigation", "debt",
)

POSITIVE_TONE_KW = (
    "strong", "robust", "healthy", "confident", "accelerating", "expanding",
    "highest ever", "record", "visibility", "tailwind", "improving", "outperform",
)
CAUTION_TONE_KW = (
    "cautious", "challenging", "muted", "delay", "pressure", "headwind",
    "slowdown", "stretched", "concern", "volatile", "uncertainty", "decline",
)


def _clean_pdf_text(raw_text: str) -> str:
    """Normalize PDF breaks, strip page headers, timestamps, moderator fluff, and raw table number rows."""
    # Rejoin words and decimals broken across PDF line endings
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", raw_text)
    text = re.sub(r"(\d)\.\s*\n\s*(\d)", r"\1.\2", text)
    text = re.sub(r"\b(\d{1,3})\.\s+(?=\d)", r"\1.", text)
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        ln = re.sub(r"\s+", " ", line).strip()
        if not ln:
            cleaned_lines.append("")
            continue
        low = ln.lower()
        # Drop page counters, timestamps, and boilerplate disclosures
        if re.fullmatch(r"(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?", low):
            continue
        if re.fullmatch(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", ln):
            continue
        if any(
            noise in low
            for noise in (
                "moderator:", "operator:", "ladies and gentlemen", "good evening everyone",
                "good morning everyone", "good afternoon everyone", "over to you",
                "please go ahead", "thank you, sir", "thank you very much",
                "next question comes from", "participant:", "exchange plaza",
                "bandra kurla complex", "regulation 30", "cin:", "registered office:",
                "forward-looking statements", "disclaimer:", "conference call transcript",
                "dear sir/madam", "dear sir / madam", "pursuant to regulation",
                "yours faithfully", "company secretary", "compliance officer",
                "strictly private & confidential", "safe harbor", "sub.:", "ref.:",
                "without warranty", "provided \"as is\"", "timeliness or completeness",
                "for information purposes only", "not an offer or solicitation",
            )
        ):
            continue
        # Preserve paragraph breaks around short Title-Case slide headings ("India's Fastest-Growing...")
        if len(ln.split()) <= 8 and not ln.endswith((".", ",", ";", ":", "?", "!")) and sum(ch.isdigit() for ch in ln) <= 2:
            if not re.match(r"^(?:investor\s+presentation|q[1-4]\s+fy\d{2}|h[12]\s+fy\d{2})\b", low):
                ln = "\n" + ln + "\n"
        # Strip inline running annual-report, slide deck pipe headers, asset paths & AI-image disclaimers
        ln = re.sub(
            r"\b(?:STATUTORY REPORTS|FINANCIAL STATEMENTS|CORPORATE OVERVIEW)\b(?:\s+(?:STATUTORY REPORTS|FINANCIAL STATEMENTS|CORPORATE OVERVIEW))*\s*(?:\d{1,3}\s*)?(?:[A-Z][A-Za-z\s&]+(?:Limited|Ltd\.?)\s+Annual Report\s+\d{4}(?:-\d{2,4})?)?",
            " ",
            ln,
            flags=re.IGNORECASE,
        )
        ln = re.sub(r"\b\d{0,3}\s*[A-Z][A-Za-z\s&]+(?:Limited|Ltd\.?)\s+Annual Report\s+\d{4}(?:-\d{2,4})?\b", " ", ln)
        ln = re.sub(r"\bInvestor\s+Presentation\s*[:\-]\s*(?:H[12]|Q[1-4]|FY)\s*\d{2,4}(?:\s+\d{1,3})?\b", " ", ln, flags=re.IGNORECASE)
        ln = re.sub(r"\b[^|\n]{2,60}(?:Limited|Ltd\.?)\s*\|\s*(?:Investor Presentation|Earnings Call|Q[1-4]|H[12]|FY)[^|\n]*(?:\|\s*(?:(?:H[12]|Q[1-4])\s*)?FY\s*\d{2,4})?", " ", ln, flags=re.IGNORECASE)
        ln = re.sub(r"(?:/[a-z0-9._-]+){2,}\.(?:png|jpe?g|svg|webp|ico)\b", " ", ln, flags=re.IGNORECASE)
        ln = re.sub(r"\bImage\s+AI-generated;?\s*for\s+illustrative\s+purposes\s+only\.?", " ", ln, flags=re.IGNORECASE)
        ln = "\n" + re.sub(r"[ \t]+", " ", ln).strip() + "\n" if (ln.startswith("\n") and ln.endswith("\n")) else re.sub(r"[ \t]+", " ", ln).strip()
        if not ln:
            continue
        # Drop table-of-contents dot-leaders and pure numeric rows
        if "...." in ln or re.search(r"\.{5,}", ln):
            continue
        alpha_cnt = sum(ch.isalpha() for ch in ln)
        digit_cnt = sum(ch.isdigit() for ch in ln)
        if digit_cnt > 12 and alpha_cnt < 10:
            continue
        # Strip repetitive speaker tags and stray leading Roman numerals ("I Net profit ratio...")
        ln = re.sub(r"^[A-Z][A-Za-z.\s]{2,28}:\s+", "", ln)
        ln = re.sub(r"^(?:[IVX]{1,4})\s+(?=[A-Z])", "", ln)
        cleaned_lines.append(ln)
    return "\n".join(cleaned_lines)


def _clean_sentence(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(?:[\-\*\u2022]+|\d+[.)]|[IVX]{1,4})\s+(?=[A-Za-z₹])", "", s).strip()
    # Strip spoken concall filler openings ("So, as I mentioned, ...", "Like, earlier...")
    for _ in range(2):
        s_next = re.sub(
            r"^(?:(?:so|like|well|okay|ok|actually|basically|right|yes|yeah|sure|obviously|frankly)\b[,\s]+|(?:as\s+i\s+mentioned|i\s+mean|you\s+know|to\s+be\s+honest)\b[,\s]+)",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        if s_next == s or len(s_next) < 25:
            break
        s = s_next
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


_QA_QUESTION_RE = re.compile(
    r"(?:"
    r"\?$"
    r"|^(?:so\s+)?(?:the\s+)?(?:first|second|third|next|last|my|one)\s+question\b"
    r"|\b(?:can you|could you|would you|will you|do you|are you looking for|what is the|by,\s*what time|am i right|is that right|is that correct)\b"
    r")",
    flags=re.IGNORECASE,
)


def _is_analyst_question(s: str) -> bool:
    """Detect analyst Q&A questions or question-intro chatter so only management disclosures remain."""
    return bool(_QA_QUESTION_RE.search(s.strip()))


def _is_slide_table_dump(c: str) -> bool:
    """Reject flattened multi-column PPT chart/table label dumps from narrative prose."""
    period_hits = re.findall(r"\b(?:H[12]\s*FY\d{2}|Q[1-4]\s*FY\d{2}|FY\d{2})\b", c, flags=re.IGNORECASE)
    if len(period_hits) >= 3:
        return True
    num_hits = re.findall(r"[+\-]?\d[\d,]*(?:\.\d+)?\s*%?", c)
    if len(num_hits) >= 6 and len(re.findall(r"\b(?:is|was|were|are|has|have|had|will|grew|achieved|increased|expanded|supported|stood)\b", c.lower())) == 0:
        return True
    if len(num_hits) >= 7 and c.count(",") + c.count(";") < 2:
        return True
    return False


_DANGLING_END_RE = re.compile(
    r"\b(?:of|and|or|the|a|an|in|on|at|to|for|from|by|with|between|including|per|vs)\.$",
    flags=re.IGNORECASE,
)


def _is_complete_prose_sentence(c: str) -> bool:
    """Validate that an extracted chunk is a complete, faithful prose sentence from the PDF."""
    if not (48 <= len(c) <= 480):
        return False
    words = c.split()
    if len(words) < 7:
        return False
    if sum(ch.isalpha() for ch in c) < len(c) * 0.45:
        return False
    if c.count("(") != c.count(")"):
        return False
    if _DANGLING_END_RE.search(c):
        return False
    if _is_slide_table_dump(c):
        return False
    low = c.lower()
    if any(
        skip in low
        for skip in (
            "sebi (", "registered office", "cin:", "disclaimer", "this presentation",
            "safe harbor", "no representation or warranty", "without warranty",
            "provided \"as is\"", "timeliness or completeness", "audit committee",
            "yours faithfully", "dear sir", "submitting herewith",
        )
    ):
        return False
    return True


def _split_page_sentences(page_num: int, page_text: str) -> list[tuple[int, str]]:
    """Extract cleaned, complete sentences strictly from one PDF page, tagging each with its page number."""
    cleaned_page = _clean_pdf_text(page_text)
    cleaned_page = re.sub(r"(?<!\n)\n(?!\n)", " ", cleaned_page)
    cleaned_page = re.sub(r"\b(\d{1,3})\.\s+(?=\d)", r"\1.", cleaned_page)
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z₹\(])|\n{2,}", cleaned_page)
    out: list[tuple[int, str]] = []
    for chunk in raw:
        c = _clean_sentence(chunk)
        if not c.endswith((".", "!", "?")):
            c += "."
        if _is_complete_prose_sentence(c):
            out.append((page_num, c))
    return out


def _split_sentences(text: str) -> list[str]:
    """Extract cleaned, complete sentences from raw text (compatibility wrapper)."""
    return [s for _, s in _split_page_sentences(1, text)]


def _score_sentence(s: str, keywords: tuple[str, ...]) -> int:
    low = s.lower()
    score = sum(2 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", low))
    if re.search(r"(\d+(?:\.\d+)?\s*%|\b(?:rs\.?|₹)\s*\d+|\bcr\b|\bcrore\b)", low):
        score += 2
    return score


def _top_sentences(
    sentences: list[tuple[int, str]] | list[str],
    keywords: tuple[str, ...],
    limit: int = 6,
    seen: set[str] | None = None,
) -> list[str]:
    seen = seen if seen is not None else set()
    scored: list[tuple[int, int, str]] = []
    for item in sentences:
        pg, s = item if isinstance(item, tuple) else (0, item)
        if s in seen or _is_admin_disclosure_noise(s.lower()) or _is_analyst_question(s):
            continue
        sc = _score_sentence(s, keywords)
        if sc >= 2:
            scored.append((sc, pg, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    picked: list[str] = []
    for _, pg, s in scored:
        norm = s[:65].lower()
        if any(norm in x.lower() for x in picked):
            continue
        tagged = f"{s} [p. {pg}]" if pg > 0 else s
        picked.append(tagged)
        seen.add(s)
        if len(picked) >= limit:
            break
    return picked


_ADMIN_NOISE_KW = (
    "disclosure",
    "consideration",
    "regulation 30",
    "pursuant to",
    "allotment",
    "preferential",
    "incorporation",
    "authorized capital",
    "authorised capital",
    "related party",
    "remuneration",
    "sitting fee",
    "corporate social responsibility",
    "gratuity",
    "stamp duty",
    "postal ballot",
    "statutory auditor",
    "secretarial auditor",
    "escrow",
    "arbitration",
    "pledge of shares",
)

_OPERATING_OVERRIDE_KW = ("revenue", "ebitda", "operating profit", "net profit", "pat margin", "opm", "order book")


_MACRO_FILLER_KW = (
    "union budget",
    "public capital expenditure",
    "indian economy",
    "global economy",
    "industrial sector estimated",
    "pli schemes",
    "world bank",
    "fiscal deficit",
    "lakh crore",
    "gdp growth",
)


def _is_admin_disclosure_noise(low: str) -> bool:
    """Reject legal/compliance and macro-economy filler sentences so only company financials show."""
    if any(k in low for k in _MACRO_FILLER_KW):
        return True
    if not any(k in low for k in _ADMIN_NOISE_KW) and " csr " not in f" {low} ":
        return False
    # Never allow consideration/allotment/remuneration/sitting fee disclosures through
    if any(k in low for k in ("consideration", "allotment", "preferential", "sitting fee", "remuneration", "postal ballot", "stamp duty")):
        return True
    return not any(k in low for k in _OPERATING_OVERRIDE_KW)


def _normalize_money_token(tok: str) -> str:
    t = re.sub(r"\s+", " ", tok).strip()
    if not re.match(r"^(?:₹|rs\.?|inr)", t, flags=re.IGNORECASE):
        t = f"₹{t}"
    else:
        t = re.sub(r"^(?:rs\.?|inr)\s*", "₹", t, flags=re.IGNORECASE)
        t = re.sub(r"^₹\s+", "₹", t)
    t = re.sub(r"\b(?:crores?|cr)\b", "Cr", t, flags=re.IGNORECASE)
    t = re.sub(r"\blakhs?\b", "Lakhs", t, flags=re.IGNORECASE)
    return t


def _normalize_pct_token(tok: str) -> str:
    t = re.sub(r"\s+", " ", tok).strip()
    m = re.fullmatch(r"([+\-]?\d+(?:\.\d+)?)\s*%?\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*%", t, flags=re.IGNORECASE)
    if m:
        return f"{m.group(1)}%–{m.group(2)}%"
    return re.sub(r"\s*%", "%", t)


def _format_labeled_figure_summary(
    s: str, cur_pat: re.Pattern[str], pct_pat: re.Pattern[str], ratio_pat: re.Pattern[str]
) -> tuple[str, str]:
    """Return (labeled_figures_summary, clean_context_prose) with deduplicated tokens & range formatting."""
    card_pat = re.compile(
        rf"({cur_pat.pattern})\s+(Revenue|EBITDA|Profit After Tax \(PAT\)|PAT|Net Profit|PBT)\s*([+\-]?\d+(?:\.\d+)?\s*%)?",
        flags=re.IGNORECASE,
    )
    card_hits = card_pat.findall(s)
    if len(card_hits) >= 2:
        parts = []
        prose_parts = []
        for amt, lbl, gr in card_hits[:3]:
            lbl_clean = "PAT" if "profit after tax" in lbl.lower() else lbl
            amt_c = _normalize_money_token(amt)
            gr_c = _normalize_pct_token(gr) if gr else ""
            parts.append(f"{lbl_clean}: {amt_c}" + (f" ({gr_c})" if gr_c else ""))
            prose_parts.append(f"{lbl_clean} of {amt_c}" + (f" ({gr_c} YoY)" if gr_c else ""))
        prose = "Reported " + ", ".join(prose_parts[:-1]) + f", and {prose_parts[-1]}."
        return " · ".join(parts), prose

    raw_cur = [_normalize_money_token(h) for h in cur_pat.findall(s)]
    raw_pct: list[str] = []
    for m_p in pct_pat.finditer(s):
        tok_raw = m_p.group(0)
        tok_norm = _normalize_pct_token(tok_raw)
        if "–" in tok_norm:
            prefix = s[max(0, m_p.start() - 28) : m_p.start()].lower()
            if "between" not in prefix and any(w in prefix for w in ("from", "rose", "grew", "declined", "dropped", "improved", "increased", "reduced", "down")):
                tok_norm = tok_norm.replace("–", " → ")
        raw_pct.append(tok_norm)
    raw_rat = [re.sub(r"\s+", " ", h).strip() for h in ratio_pat.findall(s)]

    all_vals: list[str] = []
    seen_norm: set[str] = set()
    for val in raw_cur + raw_pct + raw_rat:
        key = val.lower().replace(" ", "")
        if key not in seen_norm:
            seen_norm.add(key)
            all_vals.append(val)
        if len(all_vals) >= 3:
            break

    clean_s = re.sub(r"\s+([.!?])", r"\1", s).strip()
    low_s = clean_s.lower()
    is_range_only = "between " in low_s
    has_trajectory = (
        not is_range_only
        and any(k in low_s for k in ("from ", "earlier ", "now ", "up from", "down from", "came down", "increased", "improved", "declined", "dropped", "grew", "vs ", "versus"))
    )
    if (
        len(all_vals) == 2
        and all(v.endswith("%") and "–" not in v and "→" not in v for v in all_vals)
        and has_trajectory
    ):
        return f"{all_vals[0]} → {all_vals[1]}", clean_s
    return ", ".join(all_vals), clean_s


def _extract_financial_figure_stories(
    sentences: list[tuple[int, str]] | list[str], limit: int = 10
) -> tuple[list[dict[str, str]], str, dict[str, str]]:
    """Extract only authoritative company P&L, growth, margin, guidance, capex, and ratio stories."""
    cur_pat = re.compile(
        r"(?:(?:₹|rs\.?|inr)\s*)?\d[\d,]*(?:\.\d+)?\s*(?:lakh\s+crores?|lakh\s+cr|crores|crore|cr|lakhs|lakh|mn|billion)\b"
        r"(?!\s*(?:units?|pcs|pieces|shares|equity|cameras?|customers?|dealers?|distributors?|retailers?|stores?|employees?|tonnes?|sq\.?\s*ft))",
        flags=re.IGNORECASE,
    )
    pct_pat = re.compile(
        r"(?<![\d\-])[+\-]?\d+(?:\.\d+)?\s*%?\s*(?:-|–|to)\s*\d+(?:\.\d+)?\s*%"
        r"|(?<![\d\-])[+\-]?\d+(?:\.\d+)?\s*%",
        flags=re.IGNORECASE,
    )
    ratio_pat = re.compile(r"\b\d+(?:\.\d+)?\s*(?:x|days)\b", flags=re.IGNORECASE)

    # Classify by most specific metric first (Guidance/Capex/EBITDA/PAT before broad Revenue/YoY),
    # while preserving investor display priority (1: Revenue -> 2: EBITDA -> 3: PAT -> 4: Guidance -> 5: Capex -> 6: Ratios).
    classify_order: list[tuple[int, str, tuple[str, ...]]] = [
        (4, "Guidance & Order Book", ("guidance", "guided", "target", "outlook", "order book", "orderbook", "backlog", "pipeline", "unexecuted order")),
        (5, "Capex & Capacity Utilization", ("capex", "capital expenditure", "capacity", "utilization", "utilisation", "commissioning", "greenfield", "brownfield")),
        (3, "PAT & Profitability Ratios", ("pat ", "pat(", "net profit", "net margin", "profit after tax", "eps", "earnings per share")),
        (2, "EBITDA & Operating Margins", ("ebitda", "opm", "operating profit", "operating margin", "gross margin", "contribution margin", "margin", "bps")),
        (1, "Revenue & Growth", ("revenue", "sales", "turnover", "top-line", "topline", "realisation", "realization")),
        (6, "Balance Sheet, Cash & Return Ratios", ("roce", "roe", "debt", "net cash", "borrowing", "cfo", "operating cash", "free cash", "working capital", "debtor", "receivable", "cash conversion")),
    ]

    def _classify_bucket(low: str) -> tuple[int, str] | None:
        padded = f" {low} "
        for prio, name, kws in classify_order:
            if any(k in padded for k in kws):
                return prio, name
        return None

    scored: list[tuple[int, int, int, str, str, bool]] = []
    for item in sentences:
        pg, s = item if isinstance(item, tuple) else (0, item)
        low = s.lower()
        if _is_admin_disclosure_noise(low) or _is_analyst_question(s):
            continue
        bucket = _classify_bucket(low)
        if not bucket:
            continue
        cur_hits = cur_pat.findall(s)
        pct_hits = pct_pat.findall(s)
        ratio_hits = ratio_pat.findall(s)
        if not (cur_hits or pct_hits or ratio_hits):
            continue
        prio, topic = bucket
        score = len(set(cur_hits)) * 4 + len(set(pct_hits)) * 2 + len(set(ratio_hits)) * 2
        if any(k in low for k in ("revenue", "ebitda", "pat", "net profit", "roce", "roe", "margin", "yoy", "y-o-y", "cagr", "guidance", "reported", "stood at", "achieved")):
            score += 3
        if cur_hits and pct_hits:
            score += 2
        if any(w in low for w in ("roughly", "maybe", "kind of", "sort of", "i think", "i guess")):
            score -= 3
        has_money = bool(cur_hits)
        scored.append((prio, -score, pg, topic, s, has_money))

    # Sort first by business priority (Revenue -> EBITDA -> PAT -> Guidance/Order Book -> Capex -> Ratios), then richness
    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    items: list[dict[str, str]] = []
    seen_prefix: list[str] = []
    seen_badge_sigs: set[str] = set()
    bucket_money_seen: dict[str, set[str]] = {}
    for _, _, pg, topic, s, has_money in scored:
        kind_tag = "money" if has_money else "pct"
        seen_kinds = bucket_money_seen.get(topic, set())
        # Allow at most 1 money-scale highlight + 1 percentage/guidance highlight per category (never 2 redundant ones)
        if kind_tag in seen_kinds:
            continue
        norm = s[:55].lower()
        if any(norm in x for x in seen_prefix):
            continue
        badges, clean_story = _format_labeled_figure_summary(s, cur_pat, pct_pat, ratio_pat)
        badge_sig = badges.lower().strip()
        if not badge_sig or badge_sig in seen_badge_sigs:
            continue
        seen_prefix.append(norm)
        seen_badge_sigs.add(badge_sig)
        bucket_money_seen.setdefault(topic, set()).add(kind_tag)
        if " · " in badges and ("Revenue:" in badges or "EBITDA:" in badges):
            topic = "P&L Summary"
        page_lbl = f"p. {pg}" if pg > 0 else ""
        items.append({"topic": topic, "badges": badges, "page": page_lbl, "story": clean_story})
        if len(items) >= limit:
            break

    # Extract concise P&L KPI snapshot (supporting both '<Label> ₹...' and '₹... <Label>')
    fin_kpis: dict[str, str] = {}
    kpi_patterns: list[tuple[str, list[str]]] = [
        (
            "Revenue",
            [
                rf"(?:revenue|sales|turnover)\b[^.\n]{{0,35}}?({cur_pat.pattern})",
                rf"({cur_pat.pattern})\s+(?:revenue|sales|turnover)\b",
            ],
        ),
        (
            "Rev Growth",
            [
                rf"(?:revenue|sales|top[\s\-]*line)\b[^.\n]{{0,55}}?({pct_pat.pattern})",
            ],
        ),
        (
            "EBITDA",
            [
                rf"(?:ebitda|operating\s*profit)\b[^.\n]{{0,30}}?({cur_pat.pattern})",
                rf"({cur_pat.pattern})\s+(?:ebitda|operating\s*profit)\b",
            ],
        ),
        (
            "EBITDA Margin",
            [
                rf"(?:ebitda\s*margin|opm|operating\s*margin)\b[^.\n]{{0,30}}?({pct_pat.pattern})",
            ],
        ),
        (
            "PAT",
            [
                rf"(?:\bpat\b|net\s*profit|profit\s*after\s*tax)\b[^.\n]{{0,45}}?({cur_pat.pattern})",
                rf"({cur_pat.pattern})\s+(?:profit\s*after\s*tax(?:\s*\(pat\))?|\bpat\b|net\s*profit)\b",
            ],
        ),
        (
            "ROCE / ROE",
            [
                rf"\b(?:roce|roe)\b[^.\n]{{0,20}}?({pct_pat.pattern})",
            ],
        ),
    ]
    for k_lbl, pats in kpi_patterns:
        matched_val = None
        for k_pat in pats:
            for it in items:
                m = re.search(k_pat, it["story"], flags=re.IGNORECASE)
                if m:
                    raw_v = m.group(1) if m.lastindex else m.group(0)
                    clean_v = re.sub(r"\s+", " ", raw_v).strip()
                    if re.search(r"\d", clean_v):
                        matched_val = f"{clean_v} ({it['page']})" if it["page"] else clean_v
                        break
            if matched_val:
                break
        if matched_val:
            fin_kpis[k_lbl] = matched_val

    if not items:
        return [], "", {}

    return items, "", fin_kpis


def _optional_gemini_summary(grounded_text: str, doc_title: str) -> str | None:
    """If GEMINI_API_KEY / GOOGLE_API_KEY is configured, produce a strictly PDF-grounded storyline brief."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        try:
            import streamlit as st

            api_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
        except Exception:
            api_key = None
    if not api_key:
        return None
    try:
        prompt = (
            f"You are an equity research analyst summarizing ONLY the provided Indian SME PDF ({doc_title}).\n"
            "STRICT GROUNDING RULE: Use ONLY numbers, dates, order values, capacity details, and commentary explicitly stated "
            "in the [Page X] excerpts below. Cite [p. X] inline for key figures. NEVER invent, guess, extrapolate, or add external facts. "
            "If a topic is not in the provided PDF text, explicitly write 'Not discussed in the sampled PDF pages.'\n\n"
            "Write 4 concise storyline sections: **1) Business & Demand Story**, **2) Margin & Execution Trajectory**, "
            "**3) Capex & Expansion Catalysts**, **4) Watchpoints & Management Conviction**.\n\n"
            + grounded_text[:22000]
        )
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}",
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=25,
        )
        if resp.ok:
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return None
    return None


def _extract_quant_targets(sentences: list[tuple[int, str]] | list[str]) -> dict[str, str]:
    """Pull crisp quantitative anchors strictly from verified clean prose sentences inside the PDF."""
    targets: dict[str, str] = {}
    pct_pat = r"(\d{1,3}(?:\.\d+)?(?:\s*%?\s*(?:\-|–|to)\s*\d{1,3}(?:\.\d+)?)?\s*%)"
    cr_pat = r"((?:(?:₹|rs\.?|inr)\s*)?[\d,]+(?:\.\d+)?\s*(?:crores|crore|cr|lakhs|lakh))"
    patterns = [
        ("Order Book", rf"(?:order\s*book|orderbook|unexecuted\s*order[s]?)[a-z\s:~]{{0,30}}{cr_pat}"),
        ("Capex Plan", rf"(?:capex|capital\s*expenditure)[a-z\s:~]{{0,30}}{cr_pat}"),
        (
            "Margin Guide",
            rf"(?:(?:ebitda\s*margin|opm|operating\s*margin)[a-z\s:~]{{0,35}}{pct_pat}|{pct_pat}\s*(?:ebitda\s*margin|opm|operating\s*margin))",
        ),
        (
            "Growth Guide",
            rf"(?:(?:revenue|sales|top[\s\-]*line|pat|profit)\s*(?:growth|cagr)[a-z\s:~]{{0,30}}{pct_pat}|{pct_pat}\s*(?:revenue|sales|top[\s\-]*line|pat|profit)\s*(?:growth|cagr))",
        ),
    ]
    for label, pat in patterns:
        for item in sentences:
            pg, s = item if isinstance(item, tuple) else (0, item)
            if _is_admin_disclosure_noise(s.lower()) or _is_analyst_question(s):
                continue
            m = re.search(pat, s, flags=re.IGNORECASE)
            if m:
                raw_val = next((g for g in m.groups() if g), "")
                val = _normalize_pct_token(raw_val) if "%" in raw_val else _normalize_money_token(raw_val)
                targets[label] = f"{val} (p. {pg})" if pg > 0 else val
                break
    return targets


def _format_cited_clause(
    q: str, lowercase_start: bool = False, include_page: bool = False
) -> str:
    """Clean prose sentence from 'Sentence text. [p. 3]' (omitting inline page tag when Source quotes show it)."""
    m = re.match(r"^(.*?)\s*\[p\.\s*(\d+)\]$", q.strip())
    if m:
        body, pg = m.group(1).rstrip("."), m.group(2)
        suffix = f" (p. {pg})." if include_page else "."
    else:
        body = q.strip().rstrip(".")
        suffix = "."
    if lowercase_start and body and body[0].isupper() and (len(body) < 2 or body[1].islower()):
        body = body[0].lower() + body[1:]
    return body + suffix


def _synthesize_chapter(
    title: str,
    lead_template: str,
    points: list[str],
    empty_msg: str,
) -> dict[str, Any]:
    if not points:
        return {"title": title, "narrative": empty_msg, "evidence": []}
    first = _format_cited_clause(points[0], lowercase_start=False, include_page=False)
    second = _format_cited_clause(points[1], lowercase_start=True, include_page=False) if len(points) > 1 else ""
    narrative = f"{lead_template} {first}" + (f" Additionally, {second}" if second else "")
    return {"title": title, "narrative": narrative, "evidence": points}


def _build_document_storyline(
    doc_title: str,
    guidance: list[str],
    order_demand: list[str],
    capex: list[str],
    risks: list[str],
    tone: str,
    targets: dict[str, str],
) -> tuple[str, list[dict[str, Any]]]:
    """Weave extracted guidance, order book, capex, and risks into an executive storyline."""
    target_bits = [f"**{k}:** {v}" for k, v in targets.items()]
    summary_parts = [f"Reviewing **{doc_title}**, management tone reads **{tone.split('(')[0].strip()}**."]
    if target_bits:
        summary_parts.append("Key quantified anchors flagged: " + " · ".join(target_bits) + ".")
    if guidance:
        summary_parts.append(f"On outlook, management highlights: {_format_cited_clause(guidance[0], include_page=False)}")
    elif order_demand:
        summary_parts.append(f"On demand traction: {_format_cited_clause(order_demand[0], include_page=False)}")
    if capex:
        summary_parts.append(f"Capacity roadmap notes: {_format_cited_clause(capex[0], include_page=False)}")
    if risks:
        summary_parts.append(f"Primary risk to monitor: {_format_cited_clause(risks[0], include_page=False)}")

    chapters = [
        _synthesize_chapter(
            "1. Growth & Guidance Trajectory",
            "Management outlook centers on execution visibility:",
            guidance,
            "No explicit multi-quarter revenue or profit percentage guidance was stated in the sampled pages.",
        ),
        _synthesize_chapter(
            "2. Demand, Order Book & Customer Traction",
            "Demand signals and pipeline commentary indicate:",
            order_demand,
            "No major order-book size or customer win figures were highlighted in the sampled text.",
        ),
        _synthesize_chapter(
            "3. Capex, Utilization & Expansion Catalysts",
            "On capacity additions and asset utilization:",
            capex,
            "No major new greenfield or brownfield capex announcements were detailed in this filing.",
        ),
        _synthesize_chapter(
            "4. Risks, Working Capital & Caution Cues",
            "Key downside watchpoints flagged from management commentary:",
            risks,
            "No major working-capital stress or margin warning cues stood out in the sampled pages.",
        ),
    ]
    return " ".join(summary_parts), chapters


def extract_pdf_highlights(
    pdf_bytes: bytes,
    doc_title: str = "Document",
    max_pages: int = 60,
) -> dict[str, Any]:
    """Parse a PDF buffer strictly by page and return grounded, page-cited highlights and storylines."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total_pages = len(reader.pages)

    # Read up to 60 pages directly; for larger Annual Reports sample intro + high-signal business/MD&A pages
    if total_pages <= max_pages:
        page_indices = list(range(total_pages))
    else:
        chosen = list(range(12))
        scan_hits: list[int] = []
        high_signal_terms = (
            "management discussion", "outlook", "guidance", "order book", "orderbook",
            "capex", "expansion", "capacity", "utilization", "utilisation",
            "key risks", "working capital", "segment", "consolidated financial", "q&a", "question",
        )
        for idx in range(12, total_pages):
            txt_p = (reader.pages[idx].extract_text() or "").lower()
            if any(k in txt_p for k in high_signal_terms):
                scan_hits.append(idx)
            if len(chosen) + len(scan_hits) >= max_pages:
                break
        page_indices = sorted(set(chosen + scan_hits))

    page_sentences: list[tuple[int, str]] = []
    tagged_blocks: list[str] = []
    for idx in page_indices:
        pnum = idx + 1
        t = reader.pages[idx].extract_text() or ""
        if t.strip():
            cleaned_pg = _clean_pdf_text(t)
            if cleaned_pg.strip():
                tagged_blocks.append(f"[Page {pnum}]\n{cleaned_pg}")
            page_sentences.extend(_split_page_sentences(pnum, t))

    full_text = "\n\n".join(tagged_blocks)
    if not full_text.strip():
        return {
            "title": doc_title,
            "total_pages": total_pages,
            "pages_read": len(page_indices),
            "pages_sampled": [],
            "error": "No extractable text found (PDF may be scanned images).",
            "guidance": [],
            "order_demand": [],
            "capex": [],
            "risks": [],
            "key_numbers": [],
            "key_numbers_story": "",
            "fin_kpis": {},
            "targets": {},
            "executive_story": "",
            "story_chapters": [],
            "tone": "Neutral",
            "ai_summary": None,
            "raw_excerpt": "",
        }

    seen: set[str] = set()
    guidance = _top_sentences(page_sentences, GUIDANCE_KW, limit=6, seen=seen)
    order_demand = _top_sentences(page_sentences, ORDER_DEMAND_KW, limit=6, seen=seen)
    capex = _top_sentences(page_sentences, CAPEX_KW, limit=5, seen=seen)
    risks = _top_sentences(page_sentences, RISK_KW, limit=5, seen=seen)
    key_numbers, key_numbers_story, fin_kpis = _extract_financial_figure_stories(page_sentences, limit=10)
    targets = _extract_quant_targets(page_sentences)

    low_all = full_text.lower()
    pos_hits = sum(low_all.count(w) for w in POSITIVE_TONE_KW)
    neg_hits = sum(low_all.count(w) for w in CAUTION_TONE_KW)
    if pos_hits >= neg_hits * 1.6 and pos_hits >= 5:
        tone = f"Constructive / Bullish ({pos_hits} positive vs {neg_hits} caution cues)"
    elif neg_hits > pos_hits:
        tone = f"Cautious ({neg_hits} caution vs {pos_hits} positive cues)"
    else:
        tone = f"Balanced ({pos_hits} positive vs {neg_hits} caution cues)"

    executive_story, story_chapters = _build_document_storyline(
        doc_title=doc_title,
        guidance=guidance,
        order_demand=order_demand,
        capex=capex,
        risks=risks,
        tone=tone,
        targets=targets,
    )
    ai_summary = _optional_gemini_summary(full_text, doc_title)

    return {
        "title": doc_title,
        "total_pages": total_pages,
        "pages_read": len(page_indices),
        "pages_sampled": [i + 1 for i in page_indices],
        "error": "",
        "guidance": guidance,
        "order_demand": order_demand,
        "capex": capex,
        "risks": risks,
        "key_numbers": key_numbers,
        "key_numbers_story": key_numbers_story,
        "fin_kpis": fin_kpis,
        "targets": targets,
        "executive_story": executive_story,
        "story_chapters": story_chapters,
        "tone": tone,
        "ai_summary": ai_summary,
        "raw_excerpt": full_text[:18000],
    }


def read_document_from_url(
    client: ScreenerClient,
    url: str,
    doc_title: str = "Document",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Download a PDF from Screener/NSE/BSE URL (cached in SQLite) and extract highlights."""
    cache_key = f"pdf_story_v9::{url.strip()}"
    if not force_refresh:
        cached = client.cache.get(cache_key, max_age_hours=24.0 * 30.0)
        if cached:
            return cached

    if url.lower().endswith(".zip"):
        return {
            "title": doc_title,
            "total_pages": 0,
            "pages_read": 0,
            "error": "This filing is a .zip archive; open it directly to extract the PDF inside.",
            "guidance": [],
            "order_demand": [],
            "capex": [],
            "risks": [],
            "key_numbers": [],
            "tone": "N/A",
            "ai_summary": None,
            "raw_excerpt": "",
        }

    resp = requests.get(url, headers=DOC_HEADERS, timeout=25)
    resp.raise_for_status()
    ctype = resp.headers.get("Content-Type", "").lower()
    if "pdf" not in ctype and not resp.content.startswith(b"%PDF"):
        return {
            "title": doc_title,
            "total_pages": 0,
            "pages_read": 0,
            "error": f"Link returned non-PDF content ({ctype or 'HTML/webpage'}). Open the link directly in browser.",
            "guidance": [],
            "order_demand": [],
            "capex": [],
            "risks": [],
            "key_numbers": [],
            "tone": "N/A",
            "ai_summary": None,
            "raw_excerpt": "",
        }

    result = extract_pdf_highlights(resp.content, doc_title=doc_title)
    client.cache.set(cache_key, "pdf_highlights", result)
    return result
