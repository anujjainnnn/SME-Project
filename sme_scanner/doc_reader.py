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


def _clean_sentence(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _split_sentences(text: str) -> list[str]:
    # Split on sentence boundaries while keeping numbers like ₹12.5 Cr intact
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n{2,}", text)
    out: list[str] = []
    for chunk in raw:
        c = _clean_sentence(chunk)
        if 45 <= len(c) <= 420:
            # Skip boilerplate headers / page numbers
            low = c.lower()
            if any(
                skip in low
                for skip in (
                    "exchange plaza", "bandra kurla", "regulation 30", "sebi (",
                    "registered office", "cin:", "thank you, ladies and gentlemen",
                    "good evening, everyone", "disclaimer", "forward-looking statements",
                )
            ):
                continue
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


def _extract_key_numbers(text: str, limit: int = 8) -> list[str]:
    hits: list[str] = []
    for m in re.finditer(
        r"([^.\n]{15,120}(?:₹|rs\.?|inr)\s*[\d,]+(?:\.\d+)?\s*(?:cr|crore|lakh|lakhs)[^.\n]{0,80})",
        text,
        flags=re.IGNORECASE,
    ):
        clean = _clean_sentence(m.group(1))
        if 30 <= len(clean) <= 220 and clean not in hits:
            hits.append(clean)
        if len(hits) >= limit:
            break
    return hits


def _optional_gemini_summary(text: str, doc_title: str) -> str | None:
    """If GEMINI_API_KEY is available in env, produce an optional concise LLM brief."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
    try:
        prompt = (
            f"Summarize this Indian SME company document ({doc_title}) in 5 concise bullet points covering: "
            "1) Revenue/Margin guidance, 2) Order book & demand, 3) Capex/Capacity, 4) Working capital/Risks, "
            "5) Management tone.\n\n" + text[:18000]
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
    key_numbers = _extract_key_numbers(full_text, limit=6)

    low_all = full_text.lower()
    pos_hits = sum(low_all.count(w) for w in POSITIVE_TONE_KW)
    neg_hits = sum(low_all.count(w) for w in CAUTION_TONE_KW)
    if pos_hits >= neg_hits * 1.6 and pos_hits >= 5:
        tone = f"Constructive / Bullish ({pos_hits} positive vs {neg_hits} caution cues)"
    elif neg_hits > pos_hits:
        tone = f"Cautious ({neg_hits} caution vs {pos_hits} positive cues)"
    else:
        tone = f"Balanced ({pos_hits} positive vs {neg_hits} caution cues)"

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
    cache_key = f"pdf_highlights::{url.strip()}"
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
