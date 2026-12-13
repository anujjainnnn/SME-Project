"""Reusable UI component for autonomous Concall, PPT & Annual Report PDF highlight reading."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from sme_scanner.doc_reader import extract_pdf_highlights, read_document_from_url
from sme_scanner.screener_client import ScreenerClient


def render_autonomous_doc_reader(
    client: ScreenerClient,
    docs: dict[str, list[dict[str, str]]] | None,
    symbol: str,
    key_prefix: str = "doc",
) -> dict[str, Any] | None:
    """Render an interactive auto-reader for Screener concalls/PPTs/ARs or uploaded PDFs."""
    docs = docs or {}
    options: list[dict[str, str]] = []
    for cc in docs.get("concalls", [])[:12]:
        url = cc.get("url", "")
        if "youtube.com" in url or url.lower().endswith((".mp3", ".mp4")):
            continue
        options.append(
            {
                "kind": "Concall / PPT",
                "title": f"[Concall] {cc.get('label', 'Doc')} — {cc.get('context', '')[:65]}",
                "url": url,
            }
        )
    for ar in docs.get("annual_reports", [])[:6]:
        options.append(
            {
                "kind": "Annual Report / DRHP",
                "title": f"[Report] {ar.get('label', 'Annual Report')[:80]}",
                "url": ar.get("url", ""),
            }
        )
    for ann in docs.get("announcements", [])[:8]:
        url = ann.get("url", "")
        if url.lower().endswith(".pdf"):
            options.append(
                {
                    "kind": "Announcement",
                    "title": f"[Filing] {ann.get('label', 'Announcement')[:80]}",
                    "url": url,
                }
            )

    state_key = f"{key_prefix}_last_highlights_{symbol}"

    with st.container(border=True):
        st.markdown("**Autonomous Concall & Report Reader**")
        st.caption(
            "Automatically downloads Screener.in Concall Transcripts, Investor PPTs, Annual Reports, or your own PDFs and extracts guidance, order book, capex, and risk highlights."
        )

        r1, r2 = st.columns([2.6, 1.2])
        if options:
            chosen_doc = r1.selectbox(
                "Select Screener Document",
                options,
                format_func=lambda x: x["title"],
                key=f"{key_prefix}_sel_{symbol}",
            )
            read_clicked = r2.button(
                "Auto-Read & Extract Highlights",
                type="primary",
                key=f"{key_prefix}_read_btn_{symbol}",
                width="stretch",
            )
        else:
            r1.info("No PDF concalls/reports listed on Screener for this company yet — upload a PDF below.")
            chosen_doc = None
            read_clicked = False

        uploaded_pdf = st.file_uploader(
            "Or Upload Any Concall / Report PDF",
            type=["pdf"],
            key=f"{key_prefix}_up_{symbol}",
        )
        if uploaded_pdf is not None and st.button(
            "Read Uploaded PDF", key=f"{key_prefix}_up_btn_{symbol}"
        ):
            with st.spinner(f"Extracting highlights from {uploaded_pdf.name}..."):
                st.session_state[state_key] = extract_pdf_highlights(
                    uploaded_pdf.read(), doc_title=uploaded_pdf.name
                )

        if read_clicked and chosen_doc:
            with st.spinner("Downloading PDF and extracting key highlights..."):
                try:
                    st.session_state[state_key] = read_document_from_url(
                        client,
                        chosen_doc["url"],
                        doc_title=chosen_doc["title"],
                    )
                except Exception as exc:
                    st.error(f"Could not read document: {exc}")

        res: dict[str, Any] | None = st.session_state.get(state_key)
        if not res:
            return None

        if res.get("error"):
            st.warning(res["error"])
            return res

        m1, m2, m3 = st.columns(3)
        m1.metric("Pages Read", f"{res.get('pages_read', 0)} / {res.get('total_pages', 0)}")
        m2.metric("Management Tone", res.get("tone", "—").split("(")[0].strip())
        m3.metric(
            "Extracted Signals",
            len(res.get("guidance", []))
            + len(res.get("order_demand", []))
            + len(res.get("capex", []))
            + len(res.get("risks", [])),
        )
        st.caption(
            f"Tone breakdown: **{res.get('tone', '—')}** · "
            f"Grounded strictly in PDF text (**{res.get('pages_read', 0)}/{res.get('total_pages', 0)}** pages with **[p. X]** citations)"
        )

        targets = res.get("targets", {})
        if targets:
            t_cols = st.columns(len(targets))
            for idx, (lbl, val) in enumerate(targets.items()):
                t_cols[idx].metric(lbl, val)

        # Executive Storyline Brief + compact small-text Financial Table inside the SAME box
        exec_story = res.get("ai_summary") or res.get("executive_story")
        key_nums = res.get("key_numbers") or []
        if exec_story or key_nums:
            with st.container(border=True):
                st.markdown('<div class="suite-eyebrow" style="margin-bottom:0.2rem;">CONCALL &amp; REPORT STORYLINE BRIEF</div>', unsafe_allow_html=True)
                if exec_story:
                    st.markdown(exec_story)
                if key_nums:
                    mini_rows: list[str] = []
                    for kn in key_nums[:6]:
                        if not isinstance(kn, dict):
                            continue
                        cat_txt = html.escape(str(kn.get("topic", "Financials")))
                        fig_txt = html.escape(str(kn.get("badges", "—") or "—"))
                        ctx_txt = html.escape(str(kn.get("story", "")))
                        pg_txt = html.escape(str(kn.get("page", "—") or "—"))
                        mini_rows.append(
                            f"<tr style='border-bottom:1px solid #ECEAE3; vertical-align:top;'>"
                            f"<td style='padding:0.32rem 0.45rem; font-weight:600; color:#14213D; width:19%;'>{cat_txt}</td>"
                            f"<td style='padding:0.32rem 0.45rem; font-weight:600; color:#0F172A; width:22%;'>{fig_txt}</td>"
                            f"<td style='padding:0.32rem 0.45rem; color:#334155; line-height:1.38; width:51%;'>{ctx_txt}</td>"
                            f"<td style='padding:0.32rem 0.45rem; color:#64748B; text-align:right; white-space:nowrap; width:8%;'>{pg_txt}</td>"
                            f"</tr>"
                        )
                    if mini_rows:
                        st.markdown(
                            "<div style='margin-top:0.55rem;'>"
                            "<div style='font-size:0.70rem; font-weight:600; letter-spacing:0.06em; text-transform:uppercase; color:#64748B; margin-bottom:0.25rem;'>Key Figures At A Glance</div>"
                            "<table style='width:100%; border-collapse:collapse; background:#FFFFFF; border:1px solid #E2DFD7; font-size:0.76rem; color:#0F172A;'>"
                            "<thead><tr style='background:#F8F7F4; border-bottom:1px solid #D6D3CD; text-align:left; font-size:0.68rem; text-transform:uppercase; letter-spacing:0.04em; color:#475569;'>"
                            "<th style='padding:0.35rem 0.45rem;'>Metric</th>"
                            "<th style='padding:0.35rem 0.45rem;'>Key Figure(s)</th>"
                            "<th style='padding:0.35rem 0.45rem;'>Filing Context</th>"
                            "<th style='padding:0.35rem 0.45rem; text-align:right;'>Page</th>"
                            "</tr></thead>"
                            f"<tbody>{''.join(mini_rows)}</tbody>"
                            "</table></div>",
                            unsafe_allow_html=True,
                        )

        chapters = res.get("story_chapters") or []
        if chapters:
            c_left, c_right = st.columns(2)
            for idx, ch in enumerate(chapters):
                col_w = c_left if idx % 2 == 0 else c_right
                with col_w, st.container(border=True):
                    st.markdown(f"**{ch.get('title', '')}**")
                    st.write(ch.get("narrative", "—"))
                    ev = ch.get("evidence", [])
                    if ev:
                        with st.expander(f"Source quotes ({len(ev)})"):
                            for q_line in ev:
                                st.markdown(f"- {q_line}")
        else:
            # Backward compatibility if an older cached PDF highlight object is loaded
            h1, h2 = st.columns(2)
            with h1:
                st.markdown("**Guidance & Margin Outlook**")
                for s in res.get("guidance", []):
                    st.markdown(f'<div class="flag-green">{s}</div>', unsafe_allow_html=True)
                st.markdown("**Capex & Capacity Expansion**")
                for s in res.get("capex", []):
                    st.markdown(f'<div class="flag-green">{s}</div>', unsafe_allow_html=True)
            with h2:
                st.markdown("**Order Book, Demand & Clients**")
                for s in res.get("order_demand", []):
                    st.markdown(f'<div class="flag-green">{s}</div>', unsafe_allow_html=True)
                st.markdown("**Risks, Working Capital & Caution Cues**")
                for s in res.get("risks", []):
                    st.markdown(f'<div class="flag-red">{s}</div>', unsafe_allow_html=True)

        if res.get("key_numbers"):
            with st.expander(f"All Extracted Financial Figures & Context ({len(res['key_numbers'])})", expanded=False):
                fin_kpis = res.get("fin_kpis") or {}
                if fin_kpis:
                    k_cols = st.columns(len(fin_kpis))
                    for idx, (klbl, kval) in enumerate(fin_kpis.items()):
                        k_cols[idx].metric(klbl, kval)

                rows_html: list[str] = []
                for kn in res["key_numbers"]:
                    if isinstance(kn, dict):
                        cat_txt = html.escape(str(kn.get("topic", "Financials")))
                        fig_txt = html.escape(str(kn.get("badges", "—") or "—"))
                        ctx_txt = html.escape(str(kn.get("story", "")))
                        pg_txt = html.escape(str(kn.get("page", "—") or "—"))
                    else:
                        cat_txt = "Financials"
                        fig_txt = "—"
                        ctx_txt = html.escape(str(kn))
                        pg_txt = "—"
                    rows_html.append(
                        f"<tr style='border-bottom:1px solid #E5E7EB; vertical-align:top;'>"
                        f"<td style='padding:0.42rem 0.55rem; font-weight:600; color:#14213D; width:19%;'>{cat_txt}</td>"
                        f"<td style='padding:0.42rem 0.55rem; font-weight:600; color:#0F172A; width:22%;'>{fig_txt}</td>"
                        f"<td style='padding:0.42rem 0.55rem; color:#0F172A; line-height:1.4; width:51%;'>{ctx_txt}</td>"
                        f"<td style='padding:0.42rem 0.55rem; color:#334155; text-align:right; white-space:nowrap; width:8%;'>{pg_txt}</td>"
                        f"</tr>"
                    )

                st.markdown(
                    "<table style='width:100%; border-collapse:collapse; background:#FFFFFF; border:1px solid #E2DFD7; font-size:0.78rem; color:#0F172A;'>"
                    "<thead><tr style='background:#F8F7F4; border-bottom:1.5px solid #D6D3CD; text-align:left; font-size:0.70rem; text-transform:uppercase; letter-spacing:0.04em; color:#334155;'>"
                    "<th style='padding:0.42rem 0.55rem;'>Category</th>"
                    "<th style='padding:0.42rem 0.55rem;'>Key Figure(s)</th>"
                    "<th style='padding:0.42rem 0.55rem;'>What Changed (Company Context)</th>"
                    "<th style='padding:0.5rem 0.6rem; text-align:right;'>Page</th>"
                    "</tr></thead><tbody>"
                    + "".join(rows_html)
                    + "</tbody></table>",
                    unsafe_allow_html=True,
                )

        kw = st.text_input(
            "Search inside cleaned transcript / report text",
            placeholder="Type any keyword e.g. export, defence, margin, railway...",
            key=f"{key_prefix}_kw_{symbol}",
        ).strip().lower()
        if kw and res.get("raw_excerpt"):
            matches = [
                line.strip()
                for line in res["raw_excerpt"].split(".")
                if kw in line.lower() and len(line.strip()) > 20
            ][:8]
            if matches:
                for m in matches:
                    st.write(f"• {m}.")
            else:
                st.caption("No matching sentences found in extracted excerpt.")

        return res
