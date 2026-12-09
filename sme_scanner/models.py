"""Data models and strategy presets for the SME Techno-Funda Scanner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class UniverseStock:
    """Summary record parsed from a Screener.in index, screen, or search result."""

    screener_id: str
    symbol: str
    name: str
    url_path: str
    exchange_board: str = "SME"
    cmp: float | None = None
    pe: float | None = None
    market_cap_cr: float | None = None
    div_yield_pct: float | None = None
    np_qtr_cr: float | None = None
    qtr_profit_var_pct: float | None = None
    sales_qtr_cr: float | None = None
    qtr_sales_var_pct: float | None = None
    roce_pct: float | None = None


@dataclass
class FundamentalMetrics:
    """Extracted fundamental ratios, growth trends, cash flow health, and red flags."""

    sector: str = ""
    industry: str = ""
    exchange_tag: str = ""
    market_cap_cr: float | None = None
    cmp: float | None = None
    high_52w: float | None = None
    low_52w: float | None = None
    pe: float | None = None
    book_value: float | None = None
    pb: float | None = None
    peg: float | None = None
    div_yield_pct: float | None = None
    roce_pct: float | None = None
    roe_pct: float | None = None

    # Growth (%)
    sales_growth_ttm_pct: float | None = None
    sales_cagr_3y_pct: float | None = None
    sales_cagr_5y_pct: float | None = None
    profit_growth_ttm_pct: float | None = None
    profit_cagr_3y_pct: float | None = None
    profit_cagr_5y_pct: float | None = None
    latest_period_label: str = ""
    latest_period_sales_yoy_pct: float | None = None
    latest_period_pat_yoy_pct: float | None = None

    # Margins & Capital Efficiency
    opm_latest_pct: float | None = None
    opm_3y_avg_pct: float | None = None
    opm_expansion_bps: float | None = None

    # Balance Sheet & Cash Flow
    debt_to_equity: float | None = None
    interest_coverage: float | None = None
    cwip_pct_fixed_assets: float | None = None
    cfo_latest_cr: float | None = None
    pat_latest_cr: float | None = None
    cfo_to_pat_latest: float | None = None
    cfo_to_pat_3y: float | None = None
    fcf_latest_cr: float | None = None
    debtor_days: float | None = None
    debtor_days_change: float | None = None
    working_capital_days: float | None = None
    wc_days_change: float | None = None

    # Governance / Shareholding
    promoter_holding_pct: float | None = None
    promoter_change_pct: float | None = None
    institutional_holding_pct: float | None = None
    shareholder_count: int | None = None

    # Screener narrative & engine outputs
    pros: list[str] = field(default_factory=list)
    cons: list[str] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)
    green_flags: list[str] = field(default_factory=list)

    # Sub-scores (0-100 total)
    score_growth: float = 0.0
    score_profitability: float = 0.0
    score_cash_balance: float = 0.0
    score_governance_val: float = 0.0
    red_flag_penalty: float = 0.0
    fundamental_score: float = 0.0


@dataclass
class TechnicalMetrics:
    """Technical indicators, delivery accumulation, and liquidity metrics."""

    last_date: str = ""
    cmp: float | None = None
    dema20: float | None = None
    dema200: float | None = None
    dma50: float | None = None
    dma200: float | None = None
    pct_above_dema20: float | None = None
    pct_above_dema200: float | None = None
    pct_above_dma50: float | None = None
    pct_above_dma200: float | None = None
    dma50_above_dma200: bool = False
    golden_cross_recent: bool = False

    rsi_14: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    macd_bullish: bool = False

    ret_1w_pct: float | None = None
    ret_1m_pct: float | None = None
    ret_3m_pct: float | None = None
    ret_6m_pct: float | None = None
    ret_1y_pct: float | None = None

    high_52w: float | None = None
    low_52w: float | None = None
    ath_high: float | None = None
    pct_from_52w_high: float | None = None
    pct_from_ath: float | None = None
    pct_from_52w_low: float | None = None
    range_20d_pct: float | None = None
    is_20d_breakout: bool = False
    is_50d_breakout: bool = False

    avg_vol_20d: float | None = None
    vol_ratio_latest: float | None = None
    vol_ratio_5d: float | None = None
    avg_turnover_20d_lakhs: float | None = None
    latest_delivery_pct: float | None = None
    avg_delivery_5d_pct: float | None = None
    avg_delivery_20d_pct: float | None = None
    high_delivery_accumulation: bool = False

    setup_label: str = "Neutral"
    signals: list[str] = field(default_factory=list)

    # Sub-scores (0-100 total)
    score_trend: float = 0.0
    score_momentum: float = 0.0
    score_volume_delivery: float = 0.0
    score_setup: float = 0.0
    technical_score: float = 0.0


@dataclass
class StrategyPreset:
    """Pre-configured Techno-Funda screening criteria."""

    name: str
    description: str
    funda_weight: float
    min_market_cap_cr: float
    max_market_cap_cr: float
    min_roce_pct: float
    min_roe_pct: float
    max_pe: float
    max_debt_to_equity: float
    min_sales_growth_pct: float
    min_profit_growth_pct: float
    min_promoter_pct: float
    min_cfo_to_pat: float
    max_red_flags: int
    require_above_dema20: bool
    require_above_dema200_if_avail: bool
    require_above_dma50: bool
    require_above_dma200: bool
    require_50_gt_200: bool
    rsi_min: float
    rsi_max: float
    max_dist_from_high_pct: float
    high_reference_mode: str  # "52W or ATH", "52W High Only", "ATH Only"
    min_avg_turnover_lakhs: float
    min_delivery_20d_pct: float
    min_techno_funda_score: float


STRATEGY_PRESETS: dict[str, StrategyPreset] = {
    "SME DEMA + RSI + Near High (Default)": StrategyPreset(
        name="SME DEMA + RSI + Near High (Default)",
        description="Above 20 DEMA, above 200 DEMA (if 200D history exists), RSI > 40, max 25% down from 52W/ATH high.",
        funda_weight=0.55,
        min_market_cap_cr=0.0,
        max_market_cap_cr=50000.0,
        min_roce_pct=12.0,
        min_roe_pct=-100.0,
        max_pe=500.0,
        max_debt_to_equity=20.0,
        min_sales_growth_pct=-100.0,
        min_profit_growth_pct=-100.0,
        min_promoter_pct=0.0,
        min_cfo_to_pat=-10.0,
        max_red_flags=10,
        require_above_dema20=True,
        require_above_dema200_if_avail=True,
        require_above_dma50=False,
        require_above_dma200=False,
        require_50_gt_200=False,
        rsi_min=40.0,
        rsi_max=100.0,
        max_dist_from_high_pct=25.0,
        high_reference_mode="52W or ATH",
        min_avg_turnover_lakhs=0.0,
        min_delivery_20d_pct=0.0,
        min_techno_funda_score=0.0,
    ),
    "Balanced Techno-Funda Compounders": StrategyPreset(
        name="Balanced Techno-Funda Compounders",
        description="High-ROCE, growing SMEs above 20/200 DEMA with clean cash flows.",
        funda_weight=0.55,
        min_market_cap_cr=50.0,
        max_market_cap_cr=3000.0,
        min_roce_pct=15.0,
        min_roe_pct=12.0,
        max_pe=55.0,
        max_debt_to_equity=0.8,
        min_sales_growth_pct=12.0,
        min_profit_growth_pct=15.0,
        min_promoter_pct=50.0,
        min_cfo_to_pat=0.5,
        max_red_flags=2,
        require_above_dema20=True,
        require_above_dema200_if_avail=True,
        require_above_dma50=False,
        require_above_dma200=False,
        require_50_gt_200=False,
        rsi_min=40.0,
        rsi_max=80.0,
        max_dist_from_high_pct=25.0,
        high_reference_mode="52W or ATH",
        min_avg_turnover_lakhs=10.0,
        min_delivery_20d_pct=30.0,
        min_techno_funda_score=55.0,
    ),
    "CANSLIM / Momentum Breakouts": StrategyPreset(
        name="CANSLIM / Momentum Breakouts",
        description="Strong quarterly earnings acceleration + near 52W/ATH high + strong DMA/DEMA alignment.",
        funda_weight=0.45,
        min_market_cap_cr=50.0,
        max_market_cap_cr=4000.0,
        min_roce_pct=12.0,
        min_roe_pct=10.0,
        max_pe=75.0,
        max_debt_to_equity=1.0,
        min_sales_growth_pct=20.0,
        min_profit_growth_pct=25.0,
        min_promoter_pct=45.0,
        min_cfo_to_pat=0.0,
        max_red_flags=3,
        require_above_dema20=True,
        require_above_dema200_if_avail=True,
        require_above_dma50=True,
        require_above_dma200=True,
        require_50_gt_200=True,
        rsi_min=55.0,
        rsi_max=85.0,
        max_dist_from_high_pct=15.0,
        high_reference_mode="52W or ATH",
        min_avg_turnover_lakhs=20.0,
        min_delivery_20d_pct=25.0,
        min_techno_funda_score=60.0,
    ),
    "GARP Value + Accumulation": StrategyPreset(
        name="GARP Value + Accumulation",
        description="Reasonably priced growth SMEs with strong promoter skin & high delivery accumulation.",
        funda_weight=0.65,
        min_market_cap_cr=30.0,
        max_market_cap_cr=2500.0,
        min_roce_pct=16.0,
        min_roe_pct=14.0,
        max_pe=30.0,
        max_debt_to_equity=0.6,
        min_sales_growth_pct=10.0,
        min_profit_growth_pct=12.0,
        min_promoter_pct=50.0,
        min_cfo_to_pat=0.6,
        max_red_flags=1,
        require_above_dema20=True,
        require_above_dema200_if_avail=True,
        require_above_dma50=False,
        require_above_dma200=False,
        require_50_gt_200=False,
        rsi_min=40.0,
        rsi_max=70.0,
        max_dist_from_high_pct=25.0,
        high_reference_mode="52W or ATH",
        min_avg_turnover_lakhs=5.0,
        min_delivery_20d_pct=40.0,
        min_techno_funda_score=55.0,
    ),
    "Strict Zero-Red-Flag Quality": StrategyPreset(
        name="Strict Zero-Red-Flag Quality",
        description="Institutional-grade SME governance: zero red flags, strong cash flow, low debt.",
        funda_weight=0.70,
        min_market_cap_cr=100.0,
        max_market_cap_cr=5000.0,
        min_roce_pct=18.0,
        min_roe_pct=15.0,
        max_pe=45.0,
        max_debt_to_equity=0.4,
        min_sales_growth_pct=12.0,
        min_profit_growth_pct=12.0,
        min_promoter_pct=55.0,
        min_cfo_to_pat=0.7,
        max_red_flags=0,
        require_above_dema20=True,
        require_above_dema200_if_avail=True,
        require_above_dma50=False,
        require_above_dma200=False,
        require_50_gt_200=False,
        rsi_min=40.0,
        rsi_max=75.0,
        max_dist_from_high_pct=25.0,
        high_reference_mode="52W or ATH",
        min_avg_turnover_lakhs=10.0,
        min_delivery_20d_pct=35.0,
        min_techno_funda_score=60.0,
    ),
    "Explore All (No Hard Filters)": StrategyPreset(
        name="Explore All (No Hard Filters)",
        description="Rank every deep-scanned SME purely by Techno-Funda score without filtering out names.",
        funda_weight=0.55,
        min_market_cap_cr=0.0,
        max_market_cap_cr=50000.0,
        min_roce_pct=-100.0,
        min_roe_pct=-100.0,
        max_pe=500.0,
        max_debt_to_equity=20.0,
        min_sales_growth_pct=-100.0,
        min_profit_growth_pct=-100.0,
        min_promoter_pct=0.0,
        min_cfo_to_pat=-10.0,
        max_red_flags=10,
        require_above_dema20=False,
        require_above_dema200_if_avail=False,
        require_above_dma50=False,
        require_above_dma200=False,
        require_50_gt_200=False,
        rsi_min=0.0,
        rsi_max=100.0,
        max_dist_from_high_pct=100.0,
        high_reference_mode="52W or ATH",
        min_avg_turnover_lakhs=0.0,
        min_delivery_20d_pct=0.0,
        min_techno_funda_score=0.0,
    ),
}


@dataclass
class CompanyFullData:
    """Complete fetched and parsed Screener.in bundle for one company."""

    screener_id: str
    symbol: str
    name: str
    url_path: str
    exchange_board: str
    raw_tables: dict[str, Any] = field(default_factory=dict)
    chart_df_records: list[dict[str, Any]] = field(default_factory=list)
    fundamental: FundamentalMetrics = field(default_factory=FundamentalMetrics)
    technical: TechnicalMetrics = field(default_factory=TechnicalMetrics)
    fetched_at: str = ""
