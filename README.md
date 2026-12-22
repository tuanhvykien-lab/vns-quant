# VNS Quant — Growth + Value + GARP

Streamlit screening app for listed Vietnamese common stocks on HOSE + HNX.

## Agreed configuration
- Investment research horizon: 6–12 months.
- Output: Top 20 stocks.
- Liquidity gate: average 20-session traded value of at least VND 2 billion/day.
- Three independent fundamental scores: Growth, Value and GARP.
- Composite VNS Quant Score: 35% Growth + 25% Value + 40% GARP.
- Technical indicators are a separate timing/confirmation overlay and do not affect the fundamental composite score.

## Data sources
- Listed-stock universe: KBS public stock master, HOSE + HNX.
- Daily price/volume: KBS public candles, Yahoo Finance as fallback.
- Fundamental statements: KBS public finance endpoint `/stock/finance-info/{symbol}`, using quarterly income statement, balance sheet, cash flow and financial-ratio reports.
- The default KBS data path does not require an SSI account or FireAnt token.
- Optional: set `FIREANT_ACCESS_TOKEN` with OAuth2 `symbols-read` scope to use FireAnt instead.

## Scoring overview
- Growth: sales growth, parent-company net-profit growth, EPS growth, ROE, gross margin and operating-cash-flow quality.
- Value: sector-relative P/E and P/B, ROE, cash-flow quality, leverage and earnings growth.
- GARP: earnings growth, sales growth, EPS growth, ROE, sector-relative PEG and cash-flow quality.
- Missing metrics remain unavailable. The composite is only calculated when all three component scores exist; Top 20 additionally requires at least 65% fundamental-data coverage.
- Valuation multiples are ranked within KBS industry groups when industry mapping is available.

## Data loading and refresh
- Financial data is requested only for stocks that pass the price-data and VND 2 billion/day liquidity gate.
- KBS requests are concurrent and cached for six hours to reduce load on the public provider.
- Use **Làm mới toàn bộ dữ liệu** to clear price, index and financial caches.
- If KBS changes its public response schema, blocks requests, or omits a report, the affected values remain missing and the app reports the coverage limitation rather than manufacturing scores.

## Important limitations
- This is a transparent research screen, not a validated return-prediction model or automated trading system.
- Financial statements must not be used for historical backtests unless historical publication dates and point-in-time values are available. The app intentionally does not report a misleading historical backtest.
- The current price history loader retrieves approximately 800 calendar days; a robust 6–12 month strategy validation requires a longer adjusted-price history, delisted-stock coverage, point-in-time fundamentals, fees, taxes, slippage and liquidity constraints.
- KBS public API availability, completeness and rate limits are controlled by the provider. A third-party KBS endpoint reference documents the report types, period fields and pagination; response details should be monitored.
- Streamlit Community Cloud may sleep while idle; automatic refresh only runs while a browser session remains active.

## Deploy
Streamlit Community Cloud entry point: `app.py`, branch `main`.
