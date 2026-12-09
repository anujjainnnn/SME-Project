"""SME Technical, DEMA, Delivery-Accumulation, and Liquidity Analyzer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .models import TechnicalMetrics


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def _compute_dema(series: pd.Series, span: int, min_bars: int) -> pd.Series:
    """Compute Double Exponential Moving Average: 2 * EMA(N) - EMA(EMA(N), N)."""
    if len(series) < min_bars:
        return pd.Series(np.nan, index=series.index)
    ema1 = series.ewm(span=span, adjust=False).mean()
    ema2 = ema1.ewm(span=span, adjust=False).mean()
    dema = 2.0 * ema1 - ema2
    dema.iloc[: min_bars - 1] = np.nan
    return dema


def compute_technical_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Build an enriched daily DataFrame with DEMAs, DMAs, RSI, MACD, and turnover."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    for col in ["price", "dma50", "dma200", "volume", "delivery_pct"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    df = df.dropna(subset=["price"]).reset_index(drop=True)
    if df.empty:
        return df

    # Simple DMAs fallback
    calc_dma50 = df["price"].rolling(50, min_periods=35).mean()
    calc_dma200 = df["price"].rolling(200, min_periods=150).mean()
    df["dma50"] = df["dma50"].fillna(calc_dma50)
    df["dma200"] = df["dma200"].fillna(calc_dma200)
    df["ema20"] = df["price"].ewm(span=20, adjust=False).mean()

    # Exact 20 DEMA & 200 DEMA (200 DEMA populated only if >= 200 trading days exist)
    df["dema20"] = _compute_dema(df["price"], span=20, min_bars=20)
    df["dema200"] = _compute_dema(df["price"], span=200, min_bars=200)

    df["rsi_14"] = _compute_rsi(df["price"], 14)
    ema12 = df["price"].ewm(span=12, adjust=False).mean()
    ema26 = df["price"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["vol_avg20"] = df["volume"].rolling(20, min_periods=5).mean()
    df["turnover_lakhs"] = (df["price"] * df["volume"]) / 100_000.0
    return df


def analyze_technicals(
    records: list[dict[str, Any]],
    intraday_high_52w: float | None = None,
    long_term_ath: float | None = None,
) -> TechnicalMetrics:
    """Compute technical indicators, 20/200 DEMA, ATH drawdown, and 0-100 technical score."""
    df = compute_technical_dataframe(records)
    if df.empty or len(df) < 5:
        return TechnicalMetrics(setup_label="Insufficient Price History")

    latest = df.iloc[-1]
    cmp_val = float(latest["price"])
    last_date = latest["date"].strftime("%Y-%m-%d")

    dema20 = float(latest["dema20"]) if pd.notna(latest["dema20"]) else None
    dema200 = float(latest["dema200"]) if pd.notna(latest["dema200"]) else None
    dma50 = float(latest["dma50"]) if pd.notna(latest["dma50"]) else None
    dma200 = float(latest["dma200"]) if pd.notna(latest["dma200"]) else None
    ema20 = float(latest["ema20"]) if pd.notna(latest["ema20"]) else None

    pct_above_dema20 = round(((cmp_val / dema20) - 1.0) * 100.0, 2) if dema20 else None
    pct_above_dema200 = round(((cmp_val / dema200) - 1.0) * 100.0, 2) if dema200 else None
    pct_above_50 = round(((cmp_val / dma50) - 1.0) * 100.0, 2) if dma50 else None
    pct_above_200 = round(((cmp_val / dma200) - 1.0) * 100.0, 2) if dma200 else None
    dma50_gt_200 = bool(dma50 and dma200 and dma50 > dma200)

    golden_cross_recent = False
    if len(df) >= 20 and df["dma50"].notna().iloc[-1] and df["dma200"].notna().iloc[-1]:
        recent_slice = df.tail(15).dropna(subset=["dma50", "dma200"])
        if len(recent_slice) >= 2:
            above = recent_slice["dma50"] > recent_slice["dma200"]
            if above.iloc[-1] and not above.iloc[0]:
                golden_cross_recent = True

    rsi_14 = round(float(latest["rsi_14"]), 1) if pd.notna(latest["rsi_14"]) else None
    macd = round(float(latest["macd"]), 2) if pd.notna(latest["macd"]) else None
    macd_sig = round(float(latest["macd_signal"]), 2) if pd.notna(latest["macd_signal"]) else None
    macd_hist = round(float(latest["macd_hist"]), 2) if pd.notna(latest["macd_hist"]) else None
    macd_bullish = bool(macd is not None and macd_sig is not None and macd > macd_sig)

    def _ret(bars: int) -> float | None:
        if len(df) <= bars:
            return None
        prev_p = float(df["price"].iloc[-1 - bars])
        if prev_p <= 0:
            return None
        return round(((cmp_val / prev_p) - 1.0) * 100.0, 2)

    ret_1w = _ret(5)
    ret_1m = _ret(21)
    ret_3m = _ret(63)
    ret_6m = _ret(126)
    ret_1y = _ret(min(245, len(df) - 1)) if len(df) >= 200 else None

    close_high_52w = float(df["price"].tail(252).max())
    high_52w = round(
        max(close_high_52w, intraday_high_52w or 0.0), 2
    )
    low_52w = round(float(df["price"].tail(252).min()), 2)
    ath_high = round(
        max(high_52w, long_term_ath or 0.0), 2
    )

    pct_from_52w_high = round(((cmp_val / high_52w) - 1.0) * 100.0, 2) if high_52w > 0 else None
    pct_from_ath = round(((cmp_val / ath_high) - 1.0) * 100.0, 2) if ath_high > 0 else None
    pct_from_52w_low = round(((cmp_val / low_52w) - 1.0) * 100.0, 2) if low_52w > 0 else None

    # 20D tight range & breakouts
    last20 = df["price"].tail(20)
    min20 = float(last20.min())
    max20 = float(last20.max())
    range_20d_pct = round(((max20 - min20) / min20) * 100.0, 2) if min20 > 0 else None

    prev20_high = float(df["price"].iloc[-21:-1].max()) if len(df) >= 21 else None
    prev50_high = float(df["price"].iloc[-51:-1].max()) if len(df) >= 51 else None
    is_20d_breakout = bool(prev20_high and cmp_val > prev20_high)
    is_50d_breakout = bool(prev50_high and cmp_val > prev50_high)

    # Volume & Delivery
    avg_vol_20 = float(df["volume"].tail(20).mean()) if df["volume"].tail(20).notna().any() else None
    latest_vol = float(latest["volume"]) if pd.notna(latest["volume"]) else None
    vol_ratio_latest = (
        round(latest_vol / avg_vol_20, 2)
        if (latest_vol is not None and avg_vol_20 and avg_vol_20 > 0)
        else None
    )
    avg_vol_5 = float(df["volume"].tail(5).mean()) if df["volume"].tail(5).notna().any() else None
    vol_ratio_5d = (
        round(avg_vol_5 / avg_vol_20, 2)
        if (avg_vol_5 is not None and avg_vol_20 and avg_vol_20 > 0)
        else None
    )

    avg_turnover_20d = (
        round(float(df["turnover_lakhs"].tail(20).mean()), 2)
        if df["turnover_lakhs"].tail(20).notna().any()
        else None
    )

    latest_deliv = float(latest["delivery_pct"]) if pd.notna(latest["delivery_pct"]) else None
    deliv_5_ser = df["delivery_pct"].tail(5).dropna()
    deliv_20_ser = df["delivery_pct"].tail(20).dropna()
    avg_deliv_5 = round(float(deliv_5_ser.mean()), 1) if not deliv_5_ser.empty else None
    avg_deliv_20 = round(float(deliv_20_ser.mean()), 1) if not deliv_20_ser.empty else None

    high_deliv_accum = bool(
        (avg_deliv_5 is not None and avg_deliv_5 >= 50.0 and (ret_1w is None or ret_1w >= -1.0))
        or (latest_deliv is not None and latest_deliv >= 58.0 and (vol_ratio_latest or 0) >= 1.2)
    )

    # --- Signals & Setup Classification ---
    signals: list[str] = []
    if pct_above_dema20 is not None and pct_above_dema20 > 0:
        signals.append(f"Above 20 DEMA (+{pct_above_dema20:.1f}%)")
    if pct_above_dema200 is not None and pct_above_dema200 > 0:
        signals.append(f"Above 200 DEMA (+{pct_above_dema200:.1f}%)")
    if pct_above_50 is not None and pct_above_50 > 0:
        signals.append(f"Above 50 DMA (+{pct_above_50:.1f}%)")
    if golden_cross_recent:
        signals.append("Recent Golden Cross (50 DMA > 200 DMA)")
    elif dma50_gt_200:
        signals.append("Bullish DMA Stack (50 > 200)")
    if is_50d_breakout:
        signals.append("50-Day High Breakout")
    elif is_20d_breakout:
        signals.append("20-Day High Breakout")
    if vol_ratio_latest is not None and vol_ratio_latest >= 1.8:
        signals.append(f"Volume Surge ({vol_ratio_latest:.1f}x 20D avg)")
    if high_deliv_accum:
        d_val = avg_deliv_5 if avg_deliv_5 is not None else latest_deliv
        signals.append(f"High Delivery Accumulation ({d_val:.0f}%)")
    if range_20d_pct is not None and range_20d_pct <= 12.0 and (pct_above_dema20 or 0) > -2:
        signals.append(f"Tight 20D Consolidation ({range_20d_pct:.1f}% range)")
    if rsi_14 is not None and rsi_14 >= 78:
        signals.append(f"Overbought RSI ({rsi_14:.0f})")

    if (is_50d_breakout or is_20d_breakout) and (vol_ratio_latest or 0) >= 1.4:
        setup_label = "Volume Breakout"
    elif golden_cross_recent:
        setup_label = "Golden Cross"
    elif (
        range_20d_pct is not None
        and range_20d_pct <= 12.5
        and (pct_above_dema200 is None or pct_above_dema200 > 0)
        and (pct_from_52w_high is not None and pct_from_52w_high >= -18.0)
    ):
        setup_label = "Tight Base / VCP"
    elif rsi_14 is not None and rsi_14 >= 78:
        setup_label = "Extended / Overbought"
    elif (
        pct_above_dema20 is not None
        and 0.0 <= pct_above_dema20 <= 4.0
        and (pct_above_dema200 is None or pct_above_dema200 > 0)
    ):
        setup_label = "Near 20 DEMA Support"
    elif (pct_above_dema20 or 0) > 0 and (pct_above_dema200 is None or pct_above_dema200 > 0):
        setup_label = "Stage-2 Uptrend"
    elif high_deliv_accum:
        setup_label = "Delivery Accumulation"
    elif (pct_above_dema20 is not None and pct_above_dema20 < -3) and (
        pct_above_dema200 is not None and pct_above_dema200 < -3
    ):
        setup_label = "Downtrend"
    else:
        setup_label = "Consolidating"

    # --- Technical Sub-Scores (Total 100) ---
    # 1. Trend Structure (35 pts): 20 DEMA, 200 DEMA (if available), 50/200 DMA alignment
    s_trend = 0.0
    if dema20 is not None:
        if cmp_val > dema20:
            s_trend += 13.0
        elif pct_above_dema20 is not None and pct_above_dema20 >= -2.5:
            s_trend += 6.0
    elif ema20 is not None and cmp_val > ema20:
        s_trend += 10.0

    if dema200 is not None:
        if cmp_val > dema200:
            s_trend += 13.0
        if dema20 is not None and dema20 > dema200:
            s_trend += 9.0
    elif dma200 is not None:
        if cmp_val > dma200:
            s_trend += 12.0
        if dma50_gt_200:
            s_trend += 10.0
    else:
        # Newly listed SME (<200 bars): scale from 20 DEMA & 50 DMA
        if dma50 is not None and cmp_val > dma50:
            s_trend += 11.0
        if dema20 is not None and dma50 is not None and dema20 > dma50:
            s_trend += 11.0
        elif dema20 is not None and cmp_val > dema20:
            s_trend += 11.0

    # 2. Momentum & Strength (25 pts)
    s_mom = 0.0
    if rsi_14 is not None:
        if 52.0 <= rsi_14 <= 72.0:
            s_mom += 12.0
        elif 40.0 <= rsi_14 < 52.0 or 72.0 < rsi_14 <= 80.0:
            s_mom += 9.0
        elif rsi_14 > 80.0:
            s_mom += 5.5
        else:
            s_mom += 2.0

    if macd_bullish:
        s_mom += 4.5
        if macd_hist is not None and macd_hist > 0:
            s_mom += 2.5

    mom_ret = ret_3m if ret_3m is not None else ret_1m
    if mom_ret is not None:
        s_mom += _clamp(((mom_ret + 5.0) / 35.0) * 6.0, 0.0, 6.0)

    # 3. Volume, Delivery & Liquidity (25 pts)
    s_vol = 0.0
    deliv_ref = avg_deliv_5 if avg_deliv_5 is not None else avg_deliv_20
    if deliv_ref is not None:
        s_vol += _clamp(((deliv_ref - 20.0) / 45.0) * 10.0, 0.0, 10.0)
    else:
        s_vol += 4.0

    v_ref = max(vol_ratio_latest or 0.0, vol_ratio_5d or 0.0)
    if v_ref >= 1.5:
        s_vol += 8.0
    elif v_ref >= 1.1:
        s_vol += 5.5
    elif v_ref >= 0.8:
        s_vol += 3.0

    if avg_turnover_20d is not None:
        if avg_turnover_20d >= 50.0:
            s_vol += 7.0
        elif avg_turnover_20d >= 15.0:
            s_vol += 5.5
        elif avg_turnover_20d >= 5.0:
            s_vol += 3.5
        else:
            s_vol += 1.0

    # 4. Setup & Proximity to Highs (15 pts)
    s_setup = 0.0
    if pct_from_52w_high is not None:
        dist_high = abs(pct_from_52w_high)
        if dist_high <= 10.0:
            s_setup += 8.0
        elif dist_high <= 25.0:
            s_setup += 6.0
        elif dist_high <= 35.0:
            s_setup += 3.0
        else:
            s_setup += 1.0

    if is_50d_breakout or is_20d_breakout:
        s_setup += 7.0
    elif range_20d_pct is not None and range_20d_pct <= 12.5:
        s_setup += 6.0
    elif range_20d_pct is not None and range_20d_pct <= 20.0:
        s_setup += 3.5

    total_tech = _clamp(s_trend + s_mom + s_vol + s_setup, 0.0, 100.0)

    return TechnicalMetrics(
        last_date=last_date,
        cmp=round(cmp_val, 2),
        dema20=round(dema20, 2) if dema20 is not None else None,
        dema200=round(dema200, 2) if dema200 is not None else None,
        dma50=round(dma50, 2) if dma50 is not None else None,
        dma200=round(dma200, 2) if dma200 is not None else None,
        pct_above_dema20=pct_above_dema20,
        pct_above_dema200=pct_above_dema200,
        pct_above_dma50=pct_above_50,
        pct_above_dma200=pct_above_200,
        dma50_above_dma200=dma50_gt_200,
        golden_cross_recent=golden_cross_recent,
        rsi_14=rsi_14,
        macd=macd,
        macd_signal=macd_sig,
        macd_hist=macd_hist,
        macd_bullish=macd_bullish,
        ret_1w_pct=ret_1w,
        ret_1m_pct=ret_1m,
        ret_3m_pct=ret_3m,
        ret_6m_pct=ret_6m,
        ret_1y_pct=ret_1y,
        high_52w=high_52w,
        low_52w=low_52w,
        ath_high=ath_high,
        pct_from_52w_high=pct_from_52w_high,
        pct_from_ath=pct_from_ath,
        pct_from_52w_low=pct_from_52w_low,
        range_20d_pct=range_20d_pct,
        is_20d_breakout=is_20d_breakout,
        is_50d_breakout=is_50d_breakout,
        avg_vol_20d=round(avg_vol_20, 0) if avg_vol_20 is not None else None,
        vol_ratio_latest=vol_ratio_latest,
        vol_ratio_5d=vol_ratio_5d,
        avg_turnover_20d_lakhs=avg_turnover_20d,
        latest_delivery_pct=latest_deliv,
        avg_delivery_5d_pct=avg_deliv_5,
        avg_delivery_20d_pct=avg_deliv_20,
        high_delivery_accumulation=high_deliv_accum,
        setup_label=setup_label,
        signals=signals,
        score_trend=round(s_trend, 1),
        score_momentum=round(s_mom, 1),
        score_volume_delivery=round(s_vol, 1),
        score_setup=round(s_setup, 1),
        technical_score=round(total_tech, 1),
    )
