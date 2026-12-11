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
            )
        ):
            continue
        # Drop pure numeric table rows from financial appendices
        alpha_cnt = sum(ch.isalpha() for ch in ln)
        digit_cnt = sum(ch.isdigit() for ch in ln)
        if digit_cnt > 12 and alpha_cnt < 10:
            continue
        # Strip repetitive speaker tags at start of transcript turn ("Rajesh Sharma:")
        ln = re.sub(r"^[A-Z][A-Za-z.\s]{2,28}:\s+", "", ln)
        cleaned_lines.append(ln)
    return "\n".join(cleaned_lines)


def _clean_sentence(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(?:[\-\*\u2022]+|\d+[.)])\s+", "", s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def _split_sentences(text: str) -> list[str]:
    cleaned_doc = _clean_pdf_text(text)
    # Collapse single line wraps inside paragraphs before sentence splitting
    cleaned_doc = re.sub(r"(?<!\n)\n(?!\n)", " ", cleaned_doc)
    cleaned_doc = re.sub(r"\b(\d{1,3})\.\s+(?=\d)", r"\1.", cleaned_doc)
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z₹\(])|\n{2,}", cleaned_doc)
    out: list[str] = []
    for chunk in raw:
        c = _clean_sentence(chunk)
        if 48 <= len(c) <= 480:
            low = c.lower()
            words = c.split()
            # Ensure prose quality (avoid broken fragments or pure financial rows)
            if len(words) < 7:
                continue
            if sum(ch.isalpha() for ch in c) < len(c) * 0.55:
                continue
            if any(
                skip in low
                for skip in (
                    "sebi (", "registered office", "cin:", "disclaimer", "this presentation",
                    "safe harbor", "no representation or warranty", "audit committee",
                )
            ):
                continue
            if not c.endswith((".", "!", "?")):
                c += "."
            out.append(c)
    return out


def _score_sentence(s: str, keywords: tuple[str, ...]) -> int:
    low = s.lower()
    score = sum(2 for kw in keywords if kw in low)
    if re.search(r"(\d+(?:\.\d+)?\s*%|\b(?:rs\.?|₹)\s*\d+|\bcr\b|\bcrore\b)", low):
        score += 2
    return score


def _top_sentences(
    sentences: list[str], keywords: tuple[str, ...], limit: int = 6, seen: set[str] | None = None
) -> list[str]:
    seen = seen if seen is not None else set()
    scored: list[tuple[int, str]] = []
    for s in sentences:
        if s in seen:
            continue
        sc = _score_sentence(s, keywords)
        if sc >= 2:
            scored.append((sc, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    picked: list[str] = []
    for _, s in scored:
        norm = s[:65].lower()
        if any(norm in x.lower() for x in picked):
            continue
        picked.append(s)
        seen.add(s)
        if len(picked) >= limit:
            break
    return picked


def _extract_financial_figure_stories(sentences: list[str], limit: int = 8) -> tuple[list[dict[str, str]], str]:
    """Turn complete sentences containing ₹ Cr/Lakhs figures into categorized storyline items (no mid-phrase slices)."""
    cur_pat = re.compile(
        r"(?:₹|rs\.?|inr)\s*[\d,]+(?:\.\d+)?\s*(?:cr|crore|crores|lakh|lakhs|mn|billion)",
        flags=re.IGNORECASE,
    )
    pct_pat = re.compile(r"[+\-]?\d+(?:\.\d+)?\s*%")

    def _classify_topic(low: str) -> str:
        if any(k in low for k in ("order book", "orderbook", "tender", "contract", "backlog", "pipeline")):
            return "Order Book & Pipeline"
        if any(k in low for k in ("capex", "expansion", "plant", "machinery", "facility", "commission", "greenfield", "brownfield")):
            return "Capex & Expansion"
        if any(k in low for k in ("margin", "opm", "ebitda", "pat", "net profit", "bps")):
            return "Margins & Profitability"
        if any(k in low for k in ("debt", "borrowing", "working capital", "receivable", "debtor", "inventory", "cash")):
            return "Balance Sheet & Working Capital"
        if any(k in low for k in ("revenue", "sales", "turnover", "standalone", "consolidated", "subsidiary", "h1", "q1", "q2", "q3", "q4", "fy")):
            return "Revenue & Consolidation"
        return "Financial Highlight"

    scored: list[tuple[int, str]] = []
    for s in sentences:
        cur_hits = cur_pat.findall(s)
        if not cur_hits:
            continue
        low = s.lower()
        pct_hits = pct_pat.findall(s)
        # Prefer rich sentences (multiple figures, comparisons like 'up from', margin/growth context)
        score = len(cur_hits) * 3 + len(pct_hits) * 2
        if any(k in low for k in ("up from", "compared", "versus", "yoy", "cagr", "margin", "revenue", "ebitda", "pat", "order", "capex")):
            score += 2
        scored.append((score, s))

    scored.sort(key=lambda x: x[0], reverse=True)
    items: list[dict[str, str]] = []
    seen_prefix: list[str] = []
    for _, s in scored:
        norm = s[:60].lower()
        if any(norm in x for x in seen_prefix):
            continue
        seen_prefix.append(norm)
        cur_hits = [re.sub(r"\s+", " ", h).strip() for h in cur_pat.findall(s)]
        pct_hits = [re.sub(r"\s+", " ", h).strip() for h in pct_pat.findall(s)]
        badges = ", ".join((cur_hits + pct_hits)[:4])
        topic = _classify_topic(s.lower())
        items.append({"topic": topic, "badges": badges, "story": s})
        if len(items) >= limit:
            break

    if not items:
        return [], ""

    lead_parts = [f"**{it['topic']}** ({it['badges']}): {it['story']}" for it in items[:2]]
    summary = "Key financial numbers from this filing form a clear picture — " + " ".join(
        it["story"].rstrip(".") + "." for it in items[:2]
    )
    if len(items) > 2:
        summary += f" Further management disclosures cover **{', '.join(dict.fromkeys(it['topic'] for it in items[2:]))}**."
    _ = lead_parts
    return items, summary


def _optional_gemini_summary(text: str, doc_title: str) -> str | None:
    """If GEMINI_API_KEY / GOOGLE_API_KEY is configured, produce a storyline brief without PDF copy-paste."""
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
            f"You are an equity research analyst writing a clean storyline note for an Indian SME ({doc_title}). "
            "Synthesize the document in fluent prose (DO NOT copy-paste disconnected sentences or transcript fluff) "
            "using 4 short sections: **1) Business & Demand Story**, **2) Margin & Execution Trajectory**, "
            "**3) Capex & Expansion Catalysts**, **4) Watchpoints & Management Conviction**. "
            "Include every specific ₹ Cr figure, %, timeline, and guidance target mentioned.\n\n"
            + text[:20000]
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


def _extract_quant_targets(text: str) -> dict[str, str]:
    """Pull crisp quantitative anchors (growth target, OPM %, order book, capex ₹ Cr) from text."""
    targets: dict[str, str] = {}
    pct_pat = r"(\d{1,3}(?:\.\d+)?(?:\s*(?:\-|to)\s*\d{1,3}(?:\.\d+)?)?\s*%)"
    cr_pat = r"((?:₹|rs\.?|inr)\s*[\d,]+(?:\.\d+)?\s*(?:cr|crore|lakh|lakhs))"
    patterns = [
        ("Order Book", rf"(?:order\s*book|orderbook|unexecuted\s*order[s]?)[a-z\s:~]{{0,30}}{cr_pat}"),
        ("Capex Plan", rf"(?:capex|capital\s*expenditure)[a-z\s:~]{{0,30}}{cr_pat}"),
        ("Margin Guide", rf"(?:ebitda\s*margin|opm|operating\s*margin)[a-z\s:~]{{0,35}}{pct_pat}"),
        ("Growth Guide", rf"(?:revenue|sales|top[\s\-]*line|pat|profit)\s*(?:growth|cagr)[a-z\s:~]{{0,30}}{pct_pat}"),
    ]
    for label, pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            targets[label] = re.sub(r"\s+", " ", m.group(1)).strip()
    return targets


def _synthesize_chapter(
    title: str,
    lead_template: str,
    points: list[str],
    empty_msg: str,
) -> dict[str, Any]:
    if not points:
        return {"title": title, "narrative": empty_msg, "evidence": []}
    # Build a crisp flowing summary (1-2 clean synthesized sentences, keeping underlying quotes in evidence)
    first = points[0].rstrip(".")
    second = points[1].rstrip(".") if len(points) > 1 else ""
    narrative = f"{lead_template} {first}." + (f" Additionally, {second[0].lower() + second[1:]}." if second else "")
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
        summary_parts.append(f"On outlook, management highlights: {guidance[0].rstrip('.')}.")
    elif order_demand:
        summary_parts.append(f"On demand traction: {order_demand[0].rstrip('.')}.")
    if capex:
        summary_parts.append(f"Capacity roadmap notes: {capex[0].rstrip('.')}.")
    if risks:
        summary_parts.append(f"Primary risk to monitor: {risks[0].rstrip('.')}.")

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
    max_pages: int = 40,
) -> dict[str, Any]:
    """Parse a PDF buffer and return structured highlights for concalls, PPTs, and reports."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total_pages = len(reader.pages)

    # Smart page sampling for very large reports (e.g. 150-page Annual Reports)
    if total_pages <= max_pages:
        page_indices = list(range(total_pages))
    else:
        # First 12 pages (highlights/chairman letter) + scan remaining for MD&A/outlook pages
        chosen = list(range(12))
        scan_hits: list[int] = []
        for idx in range(12, total_pages):
            txt_p = (reader.pages[idx].extract_text() or "").lower()
            if any(
                k in txt_p
                for k in ("management discussion", "outlook", "guidance", "order book", "capex", "key risks", "segment")
            ):
                scan_hits.append(idx)
            if len(chosen) + len(scan_hits) >= max_pages:
                break
        page_indices = chosen + scan_hits

    pages_text: list[str] = []
    for idx in page_indices:
        t = reader.pages[idx].extract_text() or ""
        if t.strip():
            pages_text.append(t)

    full_text = "\n\n".join(pages_text)
    if not full_text.strip():
        return {
            "title": doc_title,
            "total_pages": total_pages,
            "pages_read": len(page_indices),
            "error": "No extractable text found (PDF may be scanned images).",
            "guidance": [],
            "order_demand": [],
            "capex": [],
            "risks": [],
            "key_numbers": [],
            "tone": "Neutral",
            "ai_summary": None,
            "raw_excerpt": "",
        }

    sentences = _split_sentences(full_text)
    seen: set[str] = set()
    guidance = _top_sentences(sentences, GUIDANCE_KW, limit=6, seen=seen)
    order_demand = _top_sentences(sentences, ORDER_DEMAND_KW, limit=6, seen=seen)
    capex = _top_sentences(sentences, CAPEX_KW, limit=5, seen=seen)
    risks = _top_sentences(sentences, RISK_KW, limit=5, seen=seen)
    key_numbers, key_numbers_story = _extract_financial_figure_stories(sentences, limit=8)
    targets = _extract_quant_targets(full_text)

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
        "error": "",
        "guidance": guidance,
        "order_demand": order_demand,
        "capex": capex,
        "risks": risks,
        "key_numbers": key_numbers,
        "key_numbers_story": key_numbers_story,
        "targets": targets,
        "executive_story": executive_story,
        "story_chapters": story_chapters,
        "tone": tone,
        "ai_summary": ai_summary,
        "raw_excerpt": full_text[:12000],
    }


def read_document_from_url(
    client: ScreenerClient,
    url: str,
    doc_title: str = "Document",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Download a PDF from Screener/NSE/BSE URL (cached in SQLite) and extract highlights."""
    cache_key = f"pdf_story_v3::{url.strip()}"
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
