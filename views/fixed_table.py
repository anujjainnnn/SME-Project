"""Reusable fixed-width, non-resizable editorial table with clickable company/industry names."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def _fmt_val(val: Any, fmt: str) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    if fmt == "int":
        try:
            return f"{int(round(float(val))):,}"
        except (TypeError, ValueError):
            return str(val)
    if fmt == "cr":
        try:
            return f"₹{float(val):,.0f}"
        except (TypeError, ValueError):
            return str(val)
    if fmt == "rs":
        try:
            return f"₹{float(val):,.1f}"
        except (TypeError, ValueError):
            return str(val)
    if fmt == "1f":
        try:
            return f"{float(val):.1f}"
        except (TypeError, ValueError):
            return str(val)
    if fmt == "pct":
        try:
            return f"{float(val):.1f}%"
        except (TypeError, ValueError):
            return str(val)
    if fmt == "signed_pct":
        try:
            v = float(val)
            return f"{v:+.1f}%"
        except (TypeError, ValueError):
            return str(val)
    return str(val) if str(val).strip() else "—"


def apply_fixed_table_sort(
    df: pd.DataFrame,
    table_key: str,
    columns: list[dict[str, Any]],
) -> pd.DataFrame:
    """Sort `df` according to the active clicked column header stored in session_state."""
    if df.empty:
        return df
    sort_col = st.session_state.get(f"{table_key}_sort_col")
    if not sort_col or sort_col not in df.columns:
        return df
    sort_asc = bool(st.session_state.get(f"{table_key}_sort_asc", True))
    col_spec = next((c for c in columns if c["key"] == sort_col), {})
    fmt = col_spec.get("fmt", "str")

    out = df.copy()
    if fmt == "str":
        s_clean = out[sort_col].astype(str).str.strip()
        s_clean = s_clean.where(~s_clean.isin({"", "—", "-", "None", "none", "nan", "NaN"}), pd.NA)
        out["_ft_sort_tmp"] = s_clean.str.casefold()
        out = out.sort_values("_ft_sort_tmp", ascending=sort_asc, na_position="last", kind="mergesort")
    else:
        out["_ft_sort_tmp"] = pd.to_numeric(out[sort_col], errors="coerce")
        out = out.sort_values("_ft_sort_tmp", ascending=sort_asc, na_position="last", kind="mergesort")

    return out.drop(columns=["_ft_sort_tmp"]).reset_index(drop=True)


def render_fixed_clickable_table(
    df: pd.DataFrame,
    columns: list[dict[str, Any]],
    click_col: str,
    id_col: str,
    table_key: str,
    page_size: int = 10,
    selected_id: str | None = None,
) -> str | None:
    """Render a fixed, non-resizable paginated table with clickable sort headers and row selection.

    Each item in `columns`:
      {"key": df_col, "label": header_label, "weight": float, "fmt": "str|rs|cr|1f|pct|signed_pct|int", "align": "left|right"}
    """
    if df.empty:
        return selected_id

    page_state_key = f"{table_key}_page"
    sel_state_key = f"{table_key}_selected"
    sort_col_key = f"{table_key}_sort_col"
    sort_asc_key = f"{table_key}_sort_asc"
    if page_state_key not in st.session_state:
        st.session_state[page_state_key] = 1
    if selected_id is not None:
        st.session_state[sel_state_key] = selected_id

    sorted_df = apply_fixed_table_sort(df, table_key, columns)

    total_rows = len(sorted_df)
    total_pages = max(1, (total_rows + page_size - 1) // page_size)
    cur_page = max(1, min(st.session_state[page_state_key], total_pages))
    st.session_state[page_state_key] = cur_page

    start_idx = (cur_page - 1) * page_size
    end_idx = min(start_idx + page_size, total_rows)
    page_df = sorted_df.iloc[start_idx:end_idx]

    weights = [c["weight"] for c in columns]

    # Interactive clickable header row (clicking toggles A-Z / Z-A for text, High-Low / Low-High for numbers)
    active_sort_col = st.session_state.get(sort_col_key)
    active_sort_asc = bool(st.session_state.get(sort_asc_key, True))
    hdr_cols = st.columns(weights, gap="small")
    for idx, col_spec in enumerate(columns):
        key_name = col_spec["key"]
        fmt = col_spec.get("fmt", "str")
        lbl = col_spec["label"]
        arrow = ""
        if active_sort_col == key_name:
            arrow = " ↑" if active_sort_asc else " ↓"
        tip = (
            f"Click to sort {lbl} (A–Z / Z–A)"
            if fmt == "str"
            else f"Click to sort {lbl} (Highest / Lowest)"
        )
        if hdr_cols[idx].button(
            f"{lbl}{arrow}",
            key=f"{table_key}_hdr_{idx}",
            width="stretch",
            help=tip,
        ):
            if active_sort_col == key_name:
                st.session_state[sort_asc_key] = not active_sort_asc
            else:
                st.session_state[sort_col_key] = key_name
                # Default: text A->Z (True), numeric High->Low (False)
                st.session_state[sort_asc_key] = fmt == "str"
            st.session_state[page_state_key] = 1
            st.rerun()

    # Data rows
    for r_idx, (_, row) in enumerate(page_df.iterrows()):
        row_id = str(row[id_col])
        is_sel = st.session_state.get(sel_state_key) == row_id
        row_cols = st.columns(weights, gap="small")
        for c_idx, col_spec in enumerate(columns):
            key_name = col_spec["key"]
            fmt = col_spec.get("fmt", "str")
            align = col_spec.get("align", "left")
            raw_val = row.get(key_name)

            if key_name == click_col:
                label_txt = _fmt_val(raw_val, fmt)
                if len(label_txt) > 28:
                    label_txt = label_txt[:26] + "…"
                btn_label = f"▸ {label_txt}" if is_sel else label_txt
                if row_cols[c_idx].button(
                    btn_label,
                    key=f"{table_key}_row_{start_idx + r_idx}_{row_id}",
                    type="tertiary",
                ):
                    st.session_state[sel_state_key] = row_id
            else:
                txt = _fmt_val(raw_val, fmt)
                color = "#14213D"
                if fmt == "signed_pct" and raw_val is not None and not (isinstance(raw_val, float) and pd.isna(raw_val)):
                    try:
                        fv = float(raw_val)
                        color = "#0F766E" if fv > 0 else ("#B91C1C" if fv < 0 else "#475569")
                    except (TypeError, ValueError):
                        pass
                bg = "#FAF6EC" if is_sel else "transparent"
                row_cols[c_idx].markdown(
                    f"<div class='ft-cell' style='text-align:{align}; color:{color}; background:{bg};'>{txt}</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("<div class='ft-divider'></div>", unsafe_allow_html=True)

    # Compact pagination footer
    if total_pages > 1:
        p1, p2, p3, p4 = st.columns([2.5, 0.8, 1.2, 0.8])
        p1.caption(f"Showing **{start_idx + 1}–{end_idx}** of **{total_rows}**")
        if p2.button("◀ Prev", key=f"{table_key}_prev", disabled=cur_page <= 1, width="stretch"):
            st.session_state[page_state_key] = cur_page - 1
            st.rerun()
        p3.markdown(
            f"<div style='text-align:center; padding-top:6px; font-size:0.84rem; color:#475569;'>Page {cur_page} / {total_pages}</div>",
            unsafe_allow_html=True,
        )
        if p4.button("Next ▶", key=f"{table_key}_next", disabled=cur_page >= total_pages, width="stretch"):
            st.session_state[page_state_key] = cur_page + 1
            st.rerun()
    else:
        st.caption(f"Showing **{total_rows}** rows")

    return st.session_state.get(sel_state_key)
