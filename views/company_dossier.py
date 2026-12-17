"""Reusable Screener-style full company dossier component for row-click inspection."""

from __future__ import annotations

import json as _json
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from sme_scanner.models import CompanyFullData
from sme_scanner.research_pipeline import fetch_research_context
from sme_scanner.scorer import (
    WatchlistStore,
    ensure_full_bundle,
    resolve_display_symbol,
    scan_single_company,
)
from sme_scanner.screener_client import BASE_URL, ScreenerClient
from sme_scanner.storyline import build_financial_storyline
from sme_scanner.technical import compute_technical_dataframe
from views.doc_reader_ui import render_autonomous_doc_reader


PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


def show_clean_chart(fig: go.Figure, key: str) -> None:
    """Render a Plotly chart with crisp white styling, no modebar menu, and no zoom."""
    fig.update_layout(
        template="plotly_white",
        dragmode=False,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#14213D", size=12)),
    )
    fig.update_xaxes(fixedrange=True, showgrid=False)
    fig.update_yaxes(fixedrange=True, gridcolor="#F1F5F9", zeroline=False)
    st.plotly_chart(fig, width="stretch", key=key, config=PLOT_CONFIG)


def _table_dict_to_df(tbl: dict[str, Any]) -> pd.DataFrame:
    cols = tbl.get("columns", [])
    rows = tbl.get("rows", [])
    if not rows:
        return pd.DataFrame()
    records = []
    for r in rows:
        vals = r.get("raw_values") or r.get("values") or []
        row_dict = {"Metric": r.get("label", "")}
        for i, col_name in enumerate(cols):
            row_dict[col_name] = vals[i] if i < len(vals) else ""
        records.append(row_dict)
    return pd.DataFrame(records)


def _breakdown_json_to_df(data: dict[str, Any], columns: list[str]) -> pd.DataFrame:
    """Convert Screener schedule / investor breakdown JSON into a clean DataFrame aligned to table columns."""
    if not data:
        return pd.DataFrame()
    clean_cols = [" ".join(c.split()) for c in columns if c and c.strip()]
    rows: list[dict[str, Any]] = []
    for item_name, vals_dict in data.items():
        if not isinstance(vals_dict, dict):
            continue
        row: dict[str, Any] = {"Name / Item": item_name}
        if clean_cols:
            for col in clean_cols:
                col_base = col.split("(")[0].strip()
                v = vals_dict.get(col)
                if v is None:
                    v = vals_dict.get(col_base)
                row[col] = v if v is not None else "—"
        else:
            for k, v in vals_dict.items():
                if k not in {"setAttributes", "tooltips"}:
                    row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def _render_expandable_table(
    client: ScreenerClient,
    bundle: CompanyFullData,
    section_key: str,
    tbl: dict[str, Any],
    key_prefix: str,
    is_shareholding: bool = False,
) -> None:
    """Render a Screener table plus working '+' breakdown buttons underneath for every expandable row."""
    df = _table_dict_to_df(tbl)
    if df.empty:
        st.caption("No data available.")
        return

    st.dataframe(
        df,
        width="stretch",
        height=min(420, 42 + max(len(df), 1) * 35),
        hide_index=True,
        key=f"{key_prefix}_{section_key}_{bundle.symbol}",
        column_config={"Metric": st.column_config.TextColumn("Metric", pinned=True)},
    )

    plus_rows = [
        r["label"]
        for r in tbl.get("rows", [])
        if str(r.get("label", "")).strip().endswith("+")
        and not str(r.get("label", "")).lower().startswith("sales")
    ]
    # Note: In quarters/profit-loss, 'Net Profit +' and 'Sales +' aren't schedules unless showSchedule supports them;
    # keep all '+' rows except 'Sales +' (which toggles YoY growth row already shown)
    if not plus_rows or not bundle.screener_id:
        return

    st.caption("Click any **+** button below to expand its Screener breakdown:")
    btn_cols = st.columns(min(len(plus_rows), 5))
    for idx, lbl in enumerate(plus_rows):
        clean_lbl = lbl.replace("+", "").strip()
        state_key = f"{key_prefix}_exp_{section_key}_{bundle.symbol}_{clean_lbl}"
        is_open = bool(st.session_state.get(state_key, False))
        btn_txt = f"{clean_lbl} −" if is_open else f"{clean_lbl} +"
        if btn_cols[idx % len(btn_cols)].button(
            btn_txt,
            key=f"{state_key}_btn",
            width="stretch",
        ):
            st.session_state[state_key] = not is_open
            st.rerun()

    # Render any currently expanded breakdowns
    cols_order = tbl.get("columns", [])
    for lbl in plus_rows:
        clean_lbl = lbl.replace("+", "").strip()
        state_key = f"{key_prefix}_exp_{section_key}_{bundle.symbol}_{clean_lbl}"
        if st.session_state.get(state_key, False):
            with st.container(border=True):
                st.markdown(f"**{clean_lbl} Breakdown**")
                try:
                    if is_shareholding:
                        raw_bd = client.fetch_shareholder_breakdown(
                            bundle.screener_id, clean_lbl, period="quarterly"
                        )
                    else:
                        raw_bd = client.fetch_schedule_breakdown(
                            bundle.screener_id, section_key, clean_lbl
                        )
                    bd_df = _breakdown_json_to_df(raw_bd, cols_order)
                    if bd_df.empty:
                        st.caption(f"No sub-items returned by Screener.in for {clean_lbl}.")
                    else:
                        st.dataframe(
                            bd_df,
                            width="stretch",
                            height=min(320, 42 + len(bd_df) * 35),
                            hide_index=True,
                            key=f"{state_key}_df",
                            column_config={
                                "Name / Item": st.column_config.TextColumn("Name / Item", pinned=True)
                            },
                        )
                except Exception as exc:
                    st.caption(f"Could not load {clean_lbl} breakdown: {exc}")


def _merge_price_and_ohlc_records(
    chart_records: list[dict[str, Any]],
    ohlc_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine Screener daily records with OHLC bars so 20 EMA and RSI cover full candle history."""
    by_date: dict[str, dict[str, Any]] = {}
    for rec in chart_records or []:
        d_str = str(rec.get("date") or "").strip()[:10]
        if not d_str:
            continue
        by_date[d_str] = dict(rec, date=d_str)

    for oh in ohlc_records or []:
        d_str = str(oh.get("date") or "").strip()[:10]
        if not d_str or oh.get("close") is None:
            continue
        cur = by_date.setdefault(d_str, {"date": d_str})
        cur["price"] = float(oh["close"])
        if oh.get("volume") is not None and (cur.get("volume") is None or float(oh["volume"]) > 0):
            cur["volume"] = float(oh["volume"])

    return [by_date[d] for d in sorted(by_date)]


def _resample_price_and_ohlc(
    chart_records: list[dict[str, Any]],
    ohlc_records: list[dict[str, Any]],
    interval: str = "Daily",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Resample daily Screener + OHLC records into Daily, Weekly, or Monthly bars."""
    merged_daily = _merge_price_and_ohlc_records(chart_records, ohlc_records)
    if interval == "Daily" or not merged_daily:
        return merged_daily, list(ohlc_records or [])

    ohlc_by_date = {str(r.get("date") or "")[:10]: r for r in (ohlc_records or []) if r.get("date")}
    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for rec in merged_daily:
        d_str = rec["date"]
        try:
            dt = datetime.strptime(d_str, "%Y-%m-%d")
        except ValueError:
            continue
        if interval == "Weekly":
            iso = dt.isocalendar()
            key = (int(iso.year), int(iso.week))
        else:
            key = (int(dt.year), int(dt.month))
        buckets.setdefault(key, []).append(rec)

    res_records: list[dict[str, Any]] = []
    res_ohlc: list[dict[str, Any]] = []
    for key in sorted(buckets):
        grp = buckets[key]
        last_rec = grp[-1]
        end_date = last_rec["date"]

        vols = [float(r["volume"]) for r in grp if r.get("volume") is not None]
        tot_vol = sum(vols) if vols else None
        delivs = [float(r["delivery_pct"]) for r in grp if r.get("delivery_pct") is not None]
        avg_deliv = round(sum(delivs) / len(delivs), 1) if delivs else None

        oh_grp = [ohlc_by_date[r["date"]] for r in grp if r["date"] in ohlc_by_date]
        if oh_grp:
            o_val = round(float(oh_grp[0]["open"]), 2)
            h_val = round(max(float(x["high"]) for x in oh_grp), 2)
            l_val = round(min(float(x["low"]) for x in oh_grp), 2)
            c_val = round(float(oh_grp[-1]["close"]), 2)
            res_ohlc.append(
                {
                    "date": end_date,
                    "open": o_val,
                    "high": h_val,
                    "low": l_val,
                    "close": c_val,
                    "volume": int(tot_vol or 0),
                }
            )
            cls_price = c_val
        else:
            cls_price = last_rec.get("price")

        if cls_price is not None:
            res_records.append(
                {
                    "date": end_date,
                    "price": float(cls_price),
                    "volume": tot_vol,
                    "delivery_pct": avg_deliv,
                }
            )

    return res_records, res_ohlc


def _to_heikin_ashi(ohlc_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform sorted OHLC records into standard Heikin Ashi candles."""
    ha_rows: list[dict[str, Any]] = []
    prev_ha_open: float | None = None
    prev_ha_close: float | None = None
    for rec in ohlc_records or []:
        try:
            o = float(rec["open"])
            h = float(rec["high"])
            l = float(rec["low"])
            c = float(rec["close"])
        except (KeyError, TypeError, ValueError):
            continue
        ha_close = (o + h + l + c) / 4.0
        ha_open = (o + c) / 2.0 if prev_ha_open is None else (prev_ha_open + prev_ha_close) / 2.0
        ha_high = max(h, ha_open, ha_close)
        ha_low = min(l, ha_open, ha_close)
        prev_ha_open, prev_ha_close = ha_open, ha_close
        ha_rows.append(
            {
                "date": rec["date"],
                "open": round(ha_open, 2),
                "high": round(ha_high, 2),
                "low": round(ha_low, 2),
                "close": round(ha_close, 2),
                "volume": int(rec.get("volume") or 0),
            }
        )
    return ha_rows


def _render_tradingview_lightweight_chart(
    df: pd.DataFrame,
    bundle: CompanyFullData,
    ohlc_records: list[dict[str, Any]] | None = None,
    interval: str = "Daily",
    chart_label: str = "Candlestick",
    show_ema20: bool = True,
    show_dema20: bool = False,
    show_dema200: bool = True,
    show_dma50: bool = False,
    display_symbol: str = "",
) -> None:
    """Render synchronized TradingView Lightweight Charts: B&W Candlesticks + Volume + RSI (55 midline)."""
    ohlc_by_date = {str(r["date"]): r for r in (ohlc_records or []) if r.get("date")}
    candle_mode = bool(ohlc_by_date)

    # Filter df to dates that have OHLC candles when candle_mode is active so candles render cleanly
    plot_df = df[df["price"] > 0].copy()
    if candle_mode:
        plot_df["_dstr"] = plot_df["date"].dt.strftime("%Y-%m-%d")
        candle_dates = set(ohlc_by_date.keys())
        # Keep from first OHLC candle onward so all 3 panes share the exact same time axis
        first_oh = min(candle_dates)
        plot_df = plot_df[plot_df["_dstr"] >= first_oh].reset_index(drop=True)

    candle_data: list[dict[str, Any]] = []
    line_data: list[dict[str, Any]] = []
    ema20_data: list[dict[str, Any]] = []
    dema20_data: list[dict[str, Any]] = []
    dema200_data: list[dict[str, Any]] = []
    dma50_data: list[dict[str, Any]] = []
    vol_data: list[dict[str, Any]] = []
    rsi_data: list[dict[str, Any]] = []
    deliv_by_date: dict[str, float | None] = {}

    for _, row in plot_df.iterrows():
        d_str = row["date"].strftime("%Y-%m-%d")
        cls_val = round(float(row["price"]), 2)
        deliv_by_date[d_str] = round(float(row["delivery_pct"]), 1) if pd.notna(row["delivery_pct"]) else None

        oh = ohlc_by_date.get(d_str)
        if candle_mode:
            if oh:
                candle_data.append(
                    {
                        "time": d_str,
                        "open": oh["open"],
                        "high": oh["high"],
                        "low": oh["low"],
                        "close": oh["close"],
                    }
                )
                up = oh["close"] >= oh["open"]
                vol_clr = "rgba(100, 116, 139, 0.48)" if up else "rgba(15, 23, 42, 0.85)"
            else:
                candle_data.append({"time": d_str})
                vol_clr = "rgba(100, 116, 139, 0.35)"
        else:
            line_data.append({"time": d_str, "value": cls_val})
            vol_clr = "rgba(20, 33, 61, 0.45)"

        if pd.notna(row["volume"]):
            vol_data.append({"time": d_str, "value": float(row["volume"]), "color": vol_clr})
        else:
            vol_data.append({"time": d_str})

        if show_ema20 and pd.notna(row.get("ema20")):
            ema20_data.append({"time": d_str, "value": round(float(row["ema20"]), 2)})
        else:
            ema20_data.append({"time": d_str})

        if show_dema20 and pd.notna(row.get("dema20")):
            dema20_data.append({"time": d_str, "value": round(float(row["dema20"]), 2)})
        else:
            dema20_data.append({"time": d_str})

        if show_dema200 and pd.notna(row.get("dema200")):
            dema200_data.append({"time": d_str, "value": round(float(row["dema200"]), 2)})
        else:
            dema200_data.append({"time": d_str})

        if show_dma50 and pd.notna(row.get("dma50")):
            dma50_data.append({"time": d_str, "value": round(float(row["dma50"]), 2)})
        else:
            dma50_data.append({"time": d_str})

        if pd.notna(row.get("rsi_14")):
            rsi_data.append({"time": d_str, "value": round(float(row["rsi_14"]), 1)})
        else:
            rsi_data.append({"time": d_str})

    title_sym = display_symbol or resolve_display_symbol(bundle.symbol)
    title_suffix = f"{interval} · Heikin Ashi · Log" if chart_label == "Heikin Ashi" else f"{interval} · Log"
    chart_payload = _json.dumps(
        {
            "title": f"{bundle.name} ({title_sym}) · {title_suffix}",
            "interval": interval,
            "candleMode": candle_mode,
            "candles": candle_data,
            "line": line_data,
            "ema20": ema20_data if show_ema20 else [],
            "dema20": dema20_data if show_dema20 else [],
            "dema200": dema200_data if show_dema200 else [],
            "dma50": dma50_data if show_dma50 else [],
            "volume": vol_data,
            "rsi": rsi_data,
            "deliv": deliv_by_date,
        }
    )

    html_doc = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        html, body {{
          margin: 0; padding: 0; background: #FFFFFF;
          font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          color: #14213D; overflow: hidden;
        }}
        .tv-shell {{
          border: 1px solid #E2DFD7; border-radius: 8px; background: #FFFFFF; overflow: hidden;
        }}
        .tv-pane-hdr {{
          display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
          gap: 8px; padding: 6px 10px; border-bottom: 1px solid #F1F5F9; background: #FFFFFF; font-size: 11.5px;
        }}
        .tv-sub-hdr {{
          display: flex; align-items: center; gap: 10px; padding: 4px 10px;
          border-top: 1px solid #E2DFD7; border-bottom: 1px solid #F1F5F9; background: #FAF9F6; font-size: 11px; color: #334155;
        }}
        .tv-legend {{
          display: flex; flex-wrap: wrap; align-items: center; gap: 10px; font-size: 11.5px; color: #334155;
        }}
        .tv-title {{ font-weight: 700; color: #14213D; font-size: 12.5px; }}
        .tv-sub-title {{ font-weight: 700; color: #14213D; font-size: 11px; text-transform: uppercase; letter-spacing: 0.03em; }}
        .tv-btns {{ display: flex; gap: 4px; }}
        .tv-btn {{
          background: #F8F7F4; border: 1px solid #E2DFD7; color: #334155;
          border-radius: 4px; padding: 2px 8px; font-size: 11px; font-weight: 600; cursor: pointer;
        }}
        .tv-btn:hover, .tv-btn.active {{
          background: #14213D; color: #FFFFFF; border-color: #14213D;
        }}
        #tv-price {{ width: 100%; height: 340px; }}
        #tv-vol-pane {{ width: 100%; height: 105px; }}
        #tv-rsi-pane {{ width: 100%; height: 125px; }}
        .tv-err {{ padding: 18px; color: #64748B; font-size: 13px; text-align: center; }}
      </style>
    </head>
    <body>
      <div class="tv-shell">
        <div class="tv-pane-hdr">
          <div class="tv-legend">
            <span class="tv-title" id="tv-title"></span>
            <span id="tv-ohlc"></span>
            <span style="color:#2563EB;font-weight:600;" id="tv-e20"></span>
            <span style="color:#0F766E;" id="tv-d20"></span>
            <span style="color:#B89348;" id="tv-d200"></span>
            <span style="color:#D97706;" id="tv-d50"></span>
          </div>
          <div class="tv-btns">
            <button class="tv-btn" onclick="setRangeDays(30, this)">1M</button>
            <button class="tv-btn" onclick="setRangeDays(90, this)">3M</button>
            <button class="tv-btn" onclick="setRangeDays(180, this)">6M</button>
            <button class="tv-btn active" onclick="setRangeDays(365, this)">1Y</button>
            <button class="tv-btn" onclick="fitAll(this)">ALL</button>
          </div>
        </div>
        <div id="tv-price"></div>

        <div class="tv-sub-hdr">
          <span class="tv-sub-title">Volume</span>
          <span id="tv-vol-readout"></span>
        </div>
        <div id="tv-vol-pane"></div>

        <div class="tv-sub-hdr">
          <span class="tv-sub-title">RSI (14)</span>
          <span style="color:#6D28D9;font-weight:600;" id="tv-rsi-readout"></span>
          <span style="color:#64748B;">· Midline: 55</span>
        </div>
        <div id="tv-rsi-pane"></div>
      </div>

      <script>
        const P = {chart_payload};
        function loadScript(src, cb, errCb) {{
          const s = document.createElement('script');
          s.src = src; s.onload = cb; s.onerror = errCb;
          document.head.appendChild(s);
        }}

        let priceChart = null, volChart = null, rsiChart = null;
        let priceSeries = null, e20Series = null, d20Series = null, d200Series = null, d50Series = null;
        let volSeries = null, rsiSeries = null;

        function buildValMap(arr) {{
          const m = new Map();
          if (!arr) return m;
          for (const it of arr) {{
            if (!it || !it.time) continue;
            if (it.close !== undefined) m.set(it.time, it.close);
            else if (it.value !== undefined) m.set(it.time, it.value);
          }}
          return m;
        }}
        function lastValid(arr) {{
          if (!arr) return null;
          for (let i = arr.length - 1; i >= 0; i--) {{
            const it = arr[i];
            if (it && (it.open !== undefined || it.value !== undefined)) return it;
          }}
          return null;
        }}

        const priceMap = buildValMap(P.candleMode ? P.candles : P.line);
        const volMap = buildValMap(P.volume);
        const rsiMap = buildValMap(P.rsi);

        function updateLegend(timeStr, param) {{
          document.getElementById('tv-title').textContent = P.title;
          const ohlcEl = document.getElementById('tv-ohlc');
          const e20El = document.getElementById('tv-e20');
          const d20El = document.getElementById('tv-d20');
          const d200El = document.getElementById('tv-d200');
          const d50El = document.getElementById('tv-d50');
          const volEl = document.getElementById('tv-vol-readout');
          const rsiEl = document.getElementById('tv-rsi-readout');

          const baseArr = P.candleMode ? P.candles : P.line;
          const lastBar = lastValid(baseArr);
          if (!lastBar) return;
          const tStr = timeStr || lastBar.time;

          let pv = (param && param.seriesData && priceSeries) ? param.seriesData.get(priceSeries) : null;
          if (!pv || (pv.open === undefined && pv.value === undefined)) {{
            const idxBar = baseArr.find(b => b && b.time === tStr && (b.open !== undefined || b.value !== undefined));
            pv = idxBar || lastBar;
          }}
          if (P.candleMode && pv && pv.open !== undefined) {{
            ohlcEl.innerHTML = `<span style="color:#64748B">${{tStr}}</span> · O <b>₹${{pv.open}}</b> H <b>₹${{pv.high}}</b> L <b>₹${{pv.low}}</b> C <b>₹${{pv.close}}</b>`;
          }} else if (pv && pv.value !== undefined) {{
            ohlcEl.innerHTML = `<span style="color:#64748B">${{tStr}}</span> · Close <b>₹${{pv.value}}</b>`;
          }}

          const pickVal = (ser, arr) => {{
            if (param && param.seriesData && ser) {{
              const d = param.seriesData.get(ser);
              if (d && d.value !== undefined) return d.value;
            }}
            if (arr && arr.length) {{
              const hit = arr.find(b => b && b.time === tStr && b.value !== undefined);
              if (hit) return hit.value;
              const lv = lastValid(arr);
              if (lv) return lv.value;
            }}
            return null;
          }};

          const ve20 = pickVal(e20Series, P.ema20);
          const vd20 = pickVal(d20Series, P.dema20);
          const vd200 = pickVal(d200Series, P.dema200);
          const vd50 = pickVal(d50Series, P.dma50);
          e20El.textContent = ve20 !== null ? `20 EMA: ₹${{ve20}}` : '';
          d20El.textContent = vd20 !== null ? `20 DEMA: ₹${{vd20}}` : '';
          d200El.textContent = vd200 !== null ? `200 DEMA: ₹${{vd200}}` : '';
          d50El.textContent = vd50 !== null ? `50 DMA: ₹${{vd50}}` : '';

          const vv = volMap.has(tStr) ? volMap.get(tStr) : (lastValid(P.volume) ? lastValid(P.volume).value : null);
          const deliv = P.deliv ? P.deliv[tStr] : null;
          const volTxt = vv !== null ? `Vol: ${{Math.round(vv).toLocaleString()}}` : '—';
          const delTxt = deliv !== null && deliv !== undefined ? `Deliv: ${{deliv}}%` : '';
          volEl.textContent = [volTxt, delTxt].filter(Boolean).join(' · ');

          const vr = rsiMap.has(tStr) ? rsiMap.get(tStr) : (lastValid(P.rsi) ? lastValid(P.rsi).value : null);
          rsiEl.textContent = vr !== null ? `${{vr}}` : '—';
        }}

        function setRangeDays(days, btn) {{
          if (!priceChart) return;
          document.querySelectorAll('.tv-btn').forEach(b => b.classList.remove('active'));
          if (btn) btn.classList.add('active');
          const baseArr = P.candleMode ? P.candles : P.line;
          const lastBar = lastValid(baseArr);
          if (!lastBar) return;
          const lastDate = new Date(lastBar.time);
          const fromDate = new Date(lastDate.getTime() - days * 86400000);
          const fromStr = fromDate.toISOString().slice(0, 10);
          let fromIdx = baseArr.findIndex(b => b && b.time >= fromStr);
          if (fromIdx < 0) fromIdx = 0;
          const toIdx = baseArr.length - 1;
          const range = {{ from: Math.max(0, fromIdx - 1), to: toIdx + 1 }};
          [priceChart, volChart, rsiChart].forEach(c => c && c.timeScale().setVisibleLogicalRange(range));
        }}

        function fitAll(btn) {{
          if (!priceChart) return;
          document.querySelectorAll('.tv-btn').forEach(b => b.classList.remove('active'));
          if (btn) btn.classList.add('active');
          [priceChart, volChart, rsiChart].forEach(c => c && c.timeScale().fitContent());
        }}

        function initCharts() {{
          const elP = document.getElementById('tv-price');
          const elV = document.getElementById('tv-vol-pane');
          const elR = document.getElementById('tv-rsi-pane');
          if (!window.LightweightCharts) {{
            elP.innerHTML = '<div class="tv-err">Could not load TradingView Lightweight Charts script from CDN. Switch to Classic Line above.</div>';
            return;
          }}

          const baseOpts = (w, h, showTime, isLog) => ({{
            width: w,
            height: h,
            layout: {{ background: {{ color: '#FFFFFF' }}, textColor: '#334155', fontSize: 11 }},
            grid: {{ vertLines: {{ color: '#F4F4F5' }}, horzLines: {{ color: '#F4F4F5' }} }},
            rightPriceScale: {{
              borderColor: '#E2DFD7',
              minimumWidth: 68,
              mode: isLog ? LightweightCharts.PriceScaleMode.Logarithmic : LightweightCharts.PriceScaleMode.Normal,
            }},
            timeScale: {{ borderColor: '#E2DFD7', visible: showTime, timeVisible: false }},
            crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
            handleScroll: {{ mouseWheel: false, pressedMouseMove: true }},
            handleScale: {{ mouseWheel: false, pinch: true }},
          }});

          const w = elP.clientWidth || 760;
          priceChart = LightweightCharts.createChart(elP, baseOpts(w, 340, false, true));
          volChart = LightweightCharts.createChart(elV, baseOpts(w, 105, false, false));
          rsiChart = LightweightCharts.createChart(elR, baseOpts(w, 125, true, false));

          if (P.candleMode && P.candles.length) {{
            priceSeries = priceChart.addCandlestickSeries({{
              upColor: '#FFFFFF',
              downColor: '#000000',
              borderUpColor: '#000000',
              borderDownColor: '#000000',
              wickUpColor: '#000000',
              wickDownColor: '#000000',
              borderVisible: true,
              wickVisible: true,
              priceLineVisible: false,
              lastValueVisible: false,
            }});
            priceSeries.setData(P.candles);
          }} else {{
            priceSeries = priceChart.addLineSeries({{
              color: '#14213D',
              lineWidth: 2,
              priceLineVisible: false,
              lastValueVisible: false,
            }});
            priceSeries.setData(P.line);
          }}

          if (P.ema20 && P.ema20.length) {{
            e20Series = priceChart.addLineSeries({{ color: '#2563EB', lineWidth: 1.8, priceLineVisible: false, lastValueVisible: false }});
            e20Series.setData(P.ema20);
          }}
          if (P.dema20 && P.dema20.length) {{
            d20Series = priceChart.addLineSeries({{ color: '#0F766E', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
            d20Series.setData(P.dema20);
          }}
          if (P.dema200 && P.dema200.length) {{
            d200Series = priceChart.addLineSeries({{ color: '#B89348', lineWidth: 1.6, lineStyle: LightweightCharts.LineStyle.Dashed, priceLineVisible: false, lastValueVisible: false }});
            d200Series.setData(P.dema200);
          }}
          if (P.dma50 && P.dma50.length) {{
            d50Series = priceChart.addLineSeries({{ color: '#D97706', lineWidth: 1.2, lineStyle: LightweightCharts.LineStyle.Dotted, priceLineVisible: false, lastValueVisible: false }});
            d50Series.setData(P.dma50);
          }}

          // Volume pane (lower panel 1)
          volSeries = volChart.addHistogramSeries({{
            priceFormat: {{ type: 'volume' }},
            priceLineVisible: false,
            lastValueVisible: false,
          }});
          volSeries.setData(P.volume);

          // RSI (14) pane (lower panel 2) — strictly ONLY middle line at 55 (no 70/30 lines, no current RSI price line)
          rsiSeries = rsiChart.addLineSeries({{
            color: '#6D28D9',
            lineWidth: 1.8,
            priceLineVisible: false,
            lastValueVisible: false,
            autoscaleInfoProvider: (original) => {{
              const res = original();
              if (!res || !res.priceRange) return {{ priceRange: {{ minValue: 20, maxValue: 85 }} }};
              return {{
                priceRange: {{
                  minValue: Math.min(res.priceRange.minValue, 25),
                  maxValue: Math.max(res.priceRange.maxValue, 80),
                }},
              }};
            }},
          }});
          rsiSeries.setData(P.rsi);
          rsiSeries.createPriceLine({{
            price: 55,
            color: '#334155',
            lineWidth: 1.2,
            lineStyle: LightweightCharts.LineStyle.Dashed,
            axisLabelVisible: true,
            title: '55',
          }});

          // Sync visible logical range across all 3 charts
          let syncingRange = false;
          const allCharts = [priceChart, volChart, rsiChart];
          allCharts.forEach((src) => {{
            src.timeScale().subscribeVisibleLogicalRangeChange((range) => {{
              if (syncingRange || !range) return;
              syncingRange = true;
              allCharts.forEach((dst) => {{
                if (dst !== src) dst.timeScale().setVisibleLogicalRange(range);
              }});
              syncingRange = false;
            }});
          }});

          // Sync crosshairs + live legend readouts across all 3 charts
          let syncingCrosshair = false;
          const chartDefs = [
            {{ chart: priceChart, series: priceSeries, map: priceMap }},
            {{ chart: volChart, series: volSeries, map: volMap }},
            {{ chart: rsiChart, series: rsiSeries, map: rsiMap }},
          ];
          chartDefs.forEach(({{ chart: src }}) => {{
            src.subscribeCrosshairMove((param) => {{
              if (syncingCrosshair) return;
              syncingCrosshair = true;
              const t = param && param.time ? String(param.time) : null;
              chartDefs.forEach(({{ chart: dst, series: dstSeries, map: dstMap }}) => {{
                if (dst === src) return;
                if (t && dstMap.has(t)) {{
                  dst.setCrosshairPosition(dstMap.get(t), t, dstSeries);
                }} else {{
                  dst.clearCrosshairPosition();
                }}
              }});
              updateLegend(t, src === priceChart ? param : null);
              syncingCrosshair = false;
            }});
          }});

          // Default 1Y for Daily, ALL for Weekly/Monthly so full structure is immediately visible
          const btns = document.querySelectorAll('.tv-btn');
          if (P.interval === 'Daily') {{
            const activeBtn = document.querySelector('.tv-btn.active');
            setRangeDays(365, activeBtn);
          }} else {{
            const allBtn = btns[btns.length - 1];
            fitAll(allBtn);
          }}
          updateLegend(null, null);

          new ResizeObserver(entries => {{
            for (const entry of entries) {{
              const nw = entry.contentRect.width;
              if (nw > 0) allCharts.forEach(c => c && c.applyOptions({{ width: nw }}));
            }}
          }}).observe(elP);
        }}

        loadScript(
          'https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js',
          initCharts,
          () => loadScript(
            'https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js',
            initCharts,
            initCharts
          )
        );
      </script>
    </body>
    </html>
    """
    components.html(html_doc, height=672, scrolling=False)


def _today_ist_str() -> str:
    from datetime import timedelta, timezone

    return datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")


def _load_today_chart_prefs(client: ScreenerClient) -> dict[str, Any]:
    """Load today's sticky chart style/timeframe/MA preferences (resets cleanly next day)."""
    today_str = _today_ist_str()
    defaults: dict[str, Any] = {
        "day": today_str,
        "engine": "Candlestick",
        "interval": "Daily",
        "ema20": True,
        "dema200": True,
        "dema20": False,
        "dma50": False,
    }
    sess = st.session_state.get("chart_prefs_v1")
    if isinstance(sess, dict) and sess.get("day") == today_str:
        merged = dict(defaults)
        merged.update(sess)
        return merged

    cached = client.cache.get(f"chart_prefs_v1::{today_str}", max_age_hours=24.0)
    if isinstance(cached, dict) and cached.get("day") == today_str:
        merged = dict(defaults)
        merged.update(cached)
        st.session_state["chart_prefs_v1"] = merged
        return merged

    st.session_state["chart_prefs_v1"] = defaults
    return defaults


def _on_chart_pref_change(widget_key: str, pref_field: str, client: ScreenerClient) -> None:
    prefs = _load_today_chart_prefs(client)
    prefs[pref_field] = st.session_state.get(widget_key)
    st.session_state["chart_prefs_v1"] = prefs
    client.cache.set(f"chart_prefs_v1::{prefs['day']}", "state", prefs)


def render_price_chart(
    bundle: CompanyFullData,
    key_prefix: str = "dos",
    client: ScreenerClient | None = None,
) -> None:
    ohlc_records: list[dict[str, Any]] = []
    active_client = client
    if active_client is None or type(active_client) is not ScreenerClient:
        db_path = getattr(getattr(active_client, "cache", None), "db_path", "data/sme_cache.db")
        active_client = ScreenerClient(cache_path=str(db_path), min_request_interval_sec=0.35)
    try:
        ohlc_records = active_client.fetch_ohlc_series(
            bundle.symbol,
            exchange_board=bundle.exchange_board,
            days=365,
            url_path=bundle.url_path,
        )
    except Exception:
        ohlc_records = []

    prefs = _load_today_chart_prefs(active_client)
    k_eng = f"{key_prefix}_chart_engine"
    k_tf = f"{key_prefix}_tf_interval"
    k_e20 = f"{key_prefix}_ma_20e"
    k_d200 = f"{key_prefix}_ma_200d"
    k_d20 = f"{key_prefix}_ma_20d"
    k_d50 = f"{key_prefix}_ma_50"

    st.session_state[k_eng] = prefs["engine"]
    st.session_state[k_tf] = prefs["interval"]
    st.session_state[k_e20] = bool(prefs["ema20"])
    st.session_state[k_d200] = bool(prefs["dema200"])
    st.session_state[k_d20] = bool(prefs["dema20"])
    st.session_state[k_d50] = bool(prefs["dma50"])

    c_top1, c_top2, _ = st.columns([2.4, 2.0, 1.2])
    chart_engine = c_top1.radio(
        "Chart Style",
        ["Candlestick", "Heikin Ashi", "Classic Line"],
        horizontal=True,
        key=k_eng,
        on_change=_on_chart_pref_change,
        args=(k_eng, "engine", active_client),
        label_visibility="collapsed",
    )
    interval = c_top2.radio(
        "Timeframe",
        ["Daily", "Weekly", "Monthly"],
        horizontal=True,
        key=k_tf,
        on_change=_on_chart_pref_change,
        args=(k_tf, "interval", active_client),
        label_visibility="collapsed",
    )

    merged_records, tf_ohlc = _resample_price_and_ohlc(
        bundle.chart_df_records, ohlc_records, interval=interval
    )
    df = compute_technical_dataframe(merged_records)
    if df.empty:
        st.info("No price chart data returned for this company.")
        return

    c_ma1, c_ma2, c_ma3, c_ma4, _ = st.columns([0.9, 1.0, 0.95, 0.95, 2.2])
    show_ema20 = c_ma1.checkbox(
        "20 EMA",
        key=k_e20,
        on_change=_on_chart_pref_change,
        args=(k_e20, "ema20", active_client),
    )
    show_dema200 = c_ma2.checkbox(
        "200 DEMA",
        key=k_d200,
        on_change=_on_chart_pref_change,
        args=(k_d200, "dema200", active_client),
    )
    show_dema20 = c_ma3.checkbox(
        "20 DEMA",
        key=k_d20,
        on_change=_on_chart_pref_change,
        args=(k_d20, "dema20", active_client),
    )
    show_dma50 = c_ma4.checkbox(
        "50 DMA",
        key=k_d50,
        on_change=_on_chart_pref_change,
        args=(k_d50, "dma50", active_client),
    )

    bse_map = active_client.get_bse_scrip_id_map() if hasattr(active_client, "get_bse_scrip_id_map") else {}
    disp_sym = resolve_display_symbol(bundle.symbol, bse_id_map=bse_map)

    if chart_engine in {"Candlestick", "Heikin Ashi"}:
        if not tf_ohlc:
            st.caption("Daily OHLC unavailable from exchanges for this ticker; showing close series with Volume & RSI.")
        render_ohlc = _to_heikin_ashi(tf_ohlc) if chart_engine == "Heikin Ashi" else tf_ohlc
        _render_tradingview_lightweight_chart(
            df=df,
            bundle=bundle,
            ohlc_records=render_ohlc,
            interval=interval,
            chart_label=chart_engine,
            show_ema20=show_ema20,
            show_dema20=show_dema20,
            show_dema200=show_dema200,
            show_dma50=show_dma50,
            display_symbol=disp_sym,
        )
    else:
        # Classic Plotly Price & EMA/DEMA Chart + Volume + RSI(55 midline)
        fig_p = go.Figure()
        fig_p.add_trace(
            go.Scatter(x=df["date"], y=df["price"], name="Price", line=dict(color="#14213D", width=2.2))
        )
        if show_ema20 and df["ema20"].notna().any():
            fig_p.add_trace(
                go.Scatter(x=df["date"], y=df["ema20"], name="20 EMA", line=dict(color="#2563EB", width=1.8))
            )
        if show_dema20 and df["dema20"].notna().any():
            fig_p.add_trace(
                go.Scatter(x=df["date"], y=df["dema20"], name="20 DEMA", line=dict(color="#0F766E", width=1.5))
            )
        if show_dema200 and df["dema200"].notna().any():
            fig_p.add_trace(
                go.Scatter(x=df["date"], y=df["dema200"], name="200 DEMA", line=dict(color="#B89348", width=1.6, dash="dash"))
            )
        if show_dma50 and df["dma50"].notna().any():
            fig_p.add_trace(
                go.Scatter(x=df["date"], y=df["dma50"], name="50 DMA", line=dict(color="#D97706", width=1.2, dash="dot"))
            )
        fig_p.update_layout(
            title=dict(text=f"{bundle.name} ({disp_sym}) · {interval} · Log — Price & Moving Averages", x=0, font=dict(size=15, color="#14213D")),
            height=360,
            margin=dict(l=16, r=16, t=62, b=18),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
            hovermode="x unified",
            yaxis=dict(title="Price (₹ · Log)", type="log"),
        )
        show_clean_chart(fig_p, key=f"{key_prefix}_price_chart_{bundle.symbol}")

        c_vol, c_rsi = st.columns(2)
        with c_vol:
            fig_v = make_subplots(specs=[[{"secondary_y": True}]])
            fig_v.add_trace(
                go.Bar(x=df["date"], y=df["volume"], name="Volume", marker_color="rgba(20, 33, 61, 0.30)"),
                secondary_y=False,
            )
            if df["delivery_pct"].notna().any():
                fig_v.add_trace(
                    go.Scatter(x=df["date"], y=df["delivery_pct"], name="Delivery %", line=dict(color="#0F766E", width=1.8)),
                    secondary_y=True,
                )
                fig_v.update_yaxes(title_text="Delivery %", range=[0, 105], secondary_y=True)
            fig_v.update_layout(
                title=dict(text="Volume & Delivery %", x=0, font=dict(size=14, color="#14213D")),
                height=240,
                margin=dict(l=12, r=12, t=44, b=16),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=10)),
                hovermode="x unified",
            )
            show_clean_chart(fig_v, key=f"{key_prefix}_vol_chart_{bundle.symbol}")

        with c_rsi:
            fig_r = go.Figure()
            if df["rsi_14"].notna().any():
                fig_r.add_trace(
                    go.Scatter(x=df["date"], y=df["rsi_14"], name="RSI (14)", line=dict(color="#6D28D9", width=2.0))
                )
                fig_r.add_hline(y=55, line_dash="dash", line_color="rgba(51,65,85,0.65)", annotation_text="55", annotation_position="top left")
            fig_r.update_layout(
                title=dict(text="RSI (14) · 55 Midline", x=0, font=dict(size=14, color="#14213D")),
                height=240,
                margin=dict(l=12, r=12, t=44, b=16),
                yaxis=dict(range=[10, 95]),
                hovermode="x unified",
            )
            show_clean_chart(fig_r, key=f"{key_prefix}_rsi_chart_{bundle.symbol}")


def render_financial_charts(bundle: CompanyFullData, key_prefix: str = "dos") -> None:
    pl = bundle.raw_tables.get("profit-loss", {})
    cf = bundle.raw_tables.get("cash-flow", {})
    rat = bundle.raw_tables.get("ratios", {})
    col1, col2 = st.columns(2)

    with col1:
        pl_cols = pl.get("columns", [])
        sales_row = next(
            (r for r in pl.get("rows", []) if r["label"].lower().startswith("sales") and "growth" not in r["label"].lower()),
            None,
        )
        pat_row = next((r for r in pl.get("rows", []) if r["label"].lower().startswith("net profit")), None)
        opm_row = next((r for r in pl.get("rows", []) if r["label"].lower().startswith("opm")), None)
        if pl_cols and sales_row and pat_row:
            fig_pl = make_subplots(specs=[[{"secondary_y": True}]])
            fig_pl.add_trace(go.Bar(x=pl_cols, y=sales_row["values"], name="Sales (₹ Cr)", marker_color="#14213D"), secondary_y=False)
            fig_pl.add_trace(go.Bar(x=pl_cols, y=pat_row["values"], name="Net Profit (₹ Cr)", marker_color="#0F766E"), secondary_y=False)
            if opm_row:
                fig_pl.add_trace(go.Scatter(x=pl_cols, y=opm_row["values"], name="OPM %", line=dict(color="#B89348", width=2.4)), secondary_y=True)
            fig_pl.update_layout(
                title=dict(text="Revenue, Net Profit & OPM %", x=0, font=dict(size=14, color="#14213D")),
                barmode="group",
                height=320,
                margin=dict(l=16, r=16, t=48, b=20),
                legend=dict(orientation="h", y=-0.22),
            )
            show_clean_chart(fig_pl, key=f"{key_prefix}_pl_chart_{bundle.symbol}")

    with col2:
        cf_cols = cf.get("columns", [])
        cfo_row = next((r for r in cf.get("rows", []) if r["label"].lower().startswith("cash from operating")), None)
        fcf_row = next((r for r in cf.get("rows", []) if r["label"].lower().startswith("free cash flow")), None)
        if cf_cols and cfo_row:
            fig_cf = go.Figure()
            fig_cf.add_trace(go.Bar(x=cf_cols, y=cfo_row["values"], name="Operating Cash Flow (₹ Cr)", marker_color="#14213D"))
            if fcf_row:
                fig_cf.add_trace(go.Bar(x=cf_cols, y=fcf_row["values"], name="Free Cash Flow (₹ Cr)", marker_color="#B89348"))
            fig_cf.update_layout(
                title=dict(text="Operating vs Free Cash Flow", x=0, font=dict(size=14, color="#14213D")),
                barmode="group",
                height=320,
                margin=dict(l=16, r=16, t=48, b=20),
                legend=dict(orientation="h", y=-0.22),
            )
            show_clean_chart(fig_cf, key=f"{key_prefix}_cf_chart_{bundle.symbol}")

    rat_cols = rat.get("columns", [])
    deb_row = next((r for r in rat.get("rows", []) if r["label"].lower().startswith("debtor days")), None)
    wc_row = next((r for r in rat.get("rows", []) if r["label"].lower().startswith("working capital")), None)
    if rat_cols and (deb_row or wc_row):
        fig_wc = go.Figure()
        if deb_row:
            fig_wc.add_trace(go.Scatter(x=rat_cols, y=deb_row["values"], mode="lines+markers", name="Debtor Days", line=dict(color="#14213D")))
        if wc_row:
            fig_wc.add_trace(go.Scatter(x=rat_cols, y=wc_row["values"], mode="lines+markers", name="Working Capital Days", line=dict(color="#B89348")))
        fig_wc.update_layout(
            title=dict(text="Working Capital Efficiency (Days)", x=0, font=dict(size=14, color="#14213D")),
            height=270,
            margin=dict(l=16, r=16, t=48, b=20),
            legend=dict(orientation="h", y=-0.25),
        )
        show_clean_chart(fig_wc, key=f"{key_prefix}_wc_chart_{bundle.symbol}")


def render_screener_dossier(
    client: ScreenerClient,
    bundle: CompanyFullData,
    funda_weight: float = 0.55,
    watchlist_store: WatchlistStore | None = None,
    key_prefix: str = "dos",
) -> None:
    """Render a complete Screener.in-style company dossier (ratios, chart, pros/cons, financials, peers, concalls)."""
    # Hydrate full raw tables & daily chart if bundle came from lightweight bundled snapshot
    if not bundle.raw_tables or not bundle.chart_df_records:
        try:
            with st.spinner(f"Loading Screener tables & daily chart for {bundle.name}..."):
                hydrated = ensure_full_bundle(client, bundle)
            if hydrated.raw_tables or hydrated.chart_df_records:
                bundle = hydrated
                if "scanned_bundles" in st.session_state:
                    st.session_state["scanned_bundles"][bundle.symbol] = hydrated
                if "rp_bundles" in st.session_state and bundle.symbol in st.session_state["rp_bundles"]:
                    st.session_state["rp_bundles"][bundle.symbol] = hydrated
        except Exception:
            pass

    # Auto-heal stale session bundles cached from an empty /consolidated/ page (e.g. TEAMTECH)
    if (
        bundle.fundamental.market_cap_cr is None
        and "/consolidated/" in (bundle.url_path or "")
    ):
        try:
            from sme_scanner.models import UniverseStock

            healed = scan_single_company(
                client,
                UniverseStock(
                    screener_id=bundle.screener_id,
                    symbol=bundle.symbol,
                    name=bundle.name,
                    url_path=bundle.url_path.replace("/consolidated/", "/"),
                    exchange_board=bundle.exchange_board,
                ),
            )
            if healed.fundamental.market_cap_cr is not None or healed.fundamental.pe is not None:
                bundle = healed
                if "scanned_bundles" in st.session_state:
                    st.session_state["scanned_bundles"][bundle.symbol] = healed
        except Exception:
            pass

    f = bundle.fundamental
    t = bundle.technical
    tf = round(f.fundamental_score * funda_weight + t.technical_score * (1.0 - funda_weight), 1)
    bse_map = client.get_bse_scrip_id_map() if hasattr(client, "get_bse_scrip_id_map") else {}
    disp_sym = resolve_display_symbol(bundle.symbol, bse_id_map=bse_map)

    with st.container(border=True):
        # Header Bar
        h1, h2, h3 = st.columns([3.2, 1, 1])
        with h1:
            st.markdown(
                f"""
                <div style="display:flex; align-items:baseline; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.2rem;">
                    <span style="font-size:1.42rem; font-weight:700; color:#14213D; line-height:1.2;">{bundle.name}</span>
                    <span style="background:#F1F5F9; color:#334155; border:1px solid #E2E8F0; border-radius:4px; padding:0.1rem 0.45rem; font-size:0.78rem; font-weight:600; letter-spacing:0.03em;">{disp_sym}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                f"{bundle.exchange_board} ({f.exchange_tag or 'SME'}) · "
                f"Sector: **{f.sector or '—'}** / {f.industry or '—'} · "
                f"[Open on Screener.in ↗]({BASE_URL}{bundle.url_path})"
            )
        with h2:
            if watchlist_store and st.button("Save to Watchlist", key=f"{key_prefix}_wl_{bundle.symbol}", width="stretch"):
                watchlist_store.upsert(
                    {
                        "symbol": bundle.symbol,
                        "name": bundle.name,
                        "url_path": bundle.url_path,
                        "board": bundle.exchange_board,
                        "added_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "note": "",
                    }
                )
                st.toast(f"Saved {disp_sym} to Watchlist.")
        with h3:
            st.link_button("Screener Page ↗", f"{BASE_URL}{bundle.url_path}", width="stretch")

        # Screener-style Top Ratios Grid (2 rows x 6 metrics)
        r1 = st.columns(6)
        r1[0].metric("Market Cap", f"₹{f.market_cap_cr:,.0f} Cr" if f.market_cap_cr else "—")
        r1[1].metric("Current Price", f"₹{t.cmp or f.cmp or '—'}")
        r1[2].metric("52W High / Low", f"₹{t.high_52w or f.high_52w or '—'} / ₹{t.low_52w or f.low_52w or '—'}")
        r1[3].metric("Stock P/E · PEG", f"{f.pe or '—'} · {f.peg or '—'}")
        r1[4].metric("Book Value · P/B", f"₹{f.book_value or '—'} · {f.pb or '—'}")
        r1[5].metric("ROCE / ROE", f"{f.roce_pct or '—'}% / {f.roe_pct or '—'}%")

        r2 = st.columns(6)
        cfo_pat = f.cfo_to_pat_3y if f.cfo_to_pat_3y is not None else f.cfo_to_pat_latest
        r2[0].metric("Techno-Funda Score", f"{tf}/100", f"F:{f.fundamental_score} | T:{t.technical_score}")
        r2[1].metric("Debt / Equity", f"{f.debt_to_equity}x" if f.debt_to_equity is not None else "—")
        r2[2].metric("CFO / PAT (3Y)", f"{cfo_pat}x" if cfo_pat is not None else "—")
        r2[3].metric("Promoter Holding", f"{f.promoter_holding_pct or '—'}%", f"{f.promoter_change_pct:+.2f}%" if f.promoter_change_pct is not None else None)
        r2[4].metric("vs 20 / 200 DEMA", f"{t.pct_above_dema20 or '—'}% / {t.pct_above_dema200 if t.pct_above_dema200 is not None else 'N/A'}%")
        r2[5].metric("RSI (14) · From ATH", f"{t.rsi_14 or '—'} · {t.pct_from_ath or '—'}%")

        # Screener Growth Ranges (cached page read)
        try:
            cached_page = client.fetch_company_page(bundle.url_path, force_refresh=False)
            ranges = cached_page.get("ranges", {})
        except Exception:
            ranges = {}

        if ranges:
            g_cols = st.columns(4)
            for idx, title in enumerate(["Compounded Sales Growth", "Compounded Profit Growth", "Stock Price CAGR", "Return on Equity"]):
                vals = ranges.get(title, {})
                with g_cols[idx], st.container(border=True):
                    st.caption(f"**{title}**")
                    for k, v in vals.items():
                        st.write(f"{k}: **{f'{v}%' if v is not None else '—'}**")

        # Cohesive Financial Storyline Summary (turns Screener figures into an instant narrative)
        fin_story = build_financial_storyline(bundle)
        with st.container(border=True):
            st.markdown('<div class="suite-eyebrow" style="margin-bottom:0.25rem;">FINANCIAL STORYLINE</div>', unsafe_allow_html=True)
            st.markdown(fin_story["headline"])
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                st.markdown(f"**Growth Story**\n\n{fin_story['growth_story']}")
            with sc2:
                st.markdown(f"**Margins & Returns**\n\n{fin_story['margin_story']}")
            with sc3:
                st.markdown(f"**Cash & Balance Sheet**\n\n{fin_story['cash_story']}")

        # Chart + Pros/Cons + Financials + Peers + Concalls Tabs
        d_tabs = st.tabs(
            [
                "Price & Technical Chart",
                "Pros, Cons & Red Flags",
                "Quarters / Half-Yearly",
                "Profit & Loss",
                "Balance Sheet",
                "Cash Flow",
                "Ratios & Working Capital",
                "Shareholding",
                "Peers",
                "Concalls & Documents",
            ]
        )

        with d_tabs[0]:
            render_price_chart(bundle, key_prefix=key_prefix, client=client)

        with d_tabs[1]:
            fl1, fl2 = st.columns(2)
            with fl1:
                st.markdown("**Strengths & Screener Pros**")
                for gf in f.green_flags:
                    st.markdown(f'<div class="flag-green">{gf}</div>', unsafe_allow_html=True)
                for p in f.pros:
                    st.markdown(f'<div class="flag-green">Screener: {p}</div>', unsafe_allow_html=True)
                for sig in t.signals:
                    st.markdown(f'<div class="flag-green">Technical: {sig}</div>', unsafe_allow_html=True)
                if not f.green_flags and not f.pros and not t.signals:
                    st.caption("No notable pros triggered.")
            with fl2:
                st.markdown("**SME Red Flags & Screener Cons**")
                for rf in f.red_flags:
                    st.markdown(f'<div class="flag-red">{rf}</div>', unsafe_allow_html=True)
                for c in f.cons:
                    st.markdown(f'<div class="flag-red">Screener: {c}</div>', unsafe_allow_html=True)
                if not f.red_flags and not f.cons:
                    st.markdown('<div class="flag-green">Zero SME Red Flags detected.</div>', unsafe_allow_html=True)

        with d_tabs[2]:
            st.info(fin_story["quarters_story"])
            _render_expandable_table(client, bundle, "quarters", bundle.raw_tables.get("quarters", {}), key_prefix)

        with d_tabs[3]:
            st.info(fin_story["pl_story"])
            render_financial_charts(bundle, key_prefix=key_prefix)
            _render_expandable_table(client, bundle, "profit-loss", bundle.raw_tables.get("profit-loss", {}), key_prefix)

        with d_tabs[4]:
            st.info(fin_story["bs_story"])
            _render_expandable_table(client, bundle, "balance-sheet", bundle.raw_tables.get("balance-sheet", {}), key_prefix)

        with d_tabs[5]:
            st.info(fin_story["cf_story"])
            _render_expandable_table(client, bundle, "cash-flow", bundle.raw_tables.get("cash-flow", {}), key_prefix)

        with d_tabs[6]:
            st.info(fin_story["ratios_story"])
            _render_expandable_table(client, bundle, "ratios", bundle.raw_tables.get("ratios", {}), key_prefix)

        with d_tabs[7]:
            st.info(fin_story["shareholding_story"])
            _render_expandable_table(client, bundle, "shareholding", bundle.raw_tables.get("shareholding", {}), key_prefix, is_shareholding=True)

        with d_tabs[8]:
            ctx = fetch_research_context(client, bundle.url_path)
            peers_df = pd.DataFrame(ctx.get("peers", []))
            if peers_df.empty:
                st.caption("No listed industry peer table available.")
            else:
                st.dataframe(
                    peers_df,
                    width="stretch",
                    hide_index=True,
                    key=f"{key_prefix}_peers_{bundle.symbol}",
                    column_config={"Screener URL": st.column_config.LinkColumn("Screener", display_text="Open ↗")},
                )

        with d_tabs[9]:
            ctx = fetch_research_context(client, bundle.url_path)
            docs = ctx.get("docs", {})
            render_autonomous_doc_reader(client, docs=docs, symbol=bundle.symbol, key_prefix=f"{key_prefix}_doc")
            with st.expander("All Document Links (Concalls, Annual Reports & Announcements)"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**Concalls & PPTs**")
                    for item in docs.get("concalls", [])[:10]:
                        st.markdown(f"- [{item['label']}]({item['url']}) — *{item['context'][:60]}*")
                with c2:
                    st.markdown("**Annual Reports & DRHP**")
                    for item in docs.get("annual_reports", [])[:6]:
                        st.markdown(f"- [{item['label']}]({item['url']})")
                with c3:
                    st.markdown("**Announcements**")
                    for item in docs.get("announcements", [])[:8]:
                        st.markdown(f"- [{item['label'][:80]}]({item['url']})")
