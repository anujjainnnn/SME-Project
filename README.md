# Indian SME Techno-Funda Stock Scanner

A Streamlit-based scanner for **NSE SME Emerge** and **BSE SME** companies powered by **Screener.in**.

## Features
- **SME Universe Loading**: Fetch NSE SME Emerge, BSE SME, any custom Screener.in screen URL, search individual stocks, or import a Screener CSV export.
- **Fundamental Engine (`sme_scanner/fundamental.py`)**: Evaluates growth (TTM & 3Y CAGR, half-yearly YoY), ROCE/ROE, OPM expansion, Debt/Equity, Interest Coverage, CWIP capex pipeline, CFO/PAT cash conversion, Debtor & Working Capital days, Promoter holding & stake changes, and SME-specific Red Flags.
- **Technical & Delivery Engine (`sme_scanner/technical.py`)**: Computes 50/200 DMA alignment, Golden Cross, RSI (14), MACD, 20D/50D breakouts, tight VCP-style bases, 20D average daily turnover (liquidity check), and Screener Delivery % accumulation.
- **Techno-Funda Ranking & Presets (`sme_scanner/scorer.py`)**: Built-in strategy presets (*Balanced Techno-Funda Compounders*, *CANSLIM / Momentum Breakouts*, *GARP Value + Accumulation*, *Strict Zero-Red-Flag Quality*, *Explore All*).
- **Local SQLite Cache & Watchlist**: Disk caching (`data/sme_cache.db`) for fast re-filtering and local watchlist persistence (`data/watchlist.json`).

## Quick Start

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```
