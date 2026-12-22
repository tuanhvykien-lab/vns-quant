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
- Listed-stock universe: KBS public stock master, with the existing per-board fallback.
- Daily price/volume: KBS public candles, Yahoo Finance as fallback.
- Fundamental statements: FireAnt API `/symbols/all-financial-data?type=Q&count=8`.
- The FireAnt endpoint requires an OAuth2 access token with the `symbols-read` scope.

## Configure FireAnt on Streamlit Community Cloud
1. Open the app's **Manage app → Settings → Secrets**.
2. Add the following secret (replace the placeholder with a valid FireAnt OAuth2 access token):

```toml
FIREANT_ACCESS_TOKEN = "YOUR_FIREANT_OAUTH_ACCESS_TOKEN"
```

3. Save the secret and restart/reboot the app.
4. Use **Làm mới toàn bộ dữ liệu** in the app to refresh prices and financial data.

If the token is missing, expired, or lacks the required scope, the app deliberately shows no Growth / Value / GARP rankings. It never substitutes fake or neutral fundamental scores for missing statements.

## Scoring overview
- Growth: sales growth, parent-company net-profit growth, EPS growth, ROE, gross margin and operating-cash-flow quality.
- Value: sector-relative P/E and P/B, ROE, cash-flow quality, leverage and earnings growth.
- GARP: earnings growth, sales growth, EPS growth, ROE, sector-relative PEG and cash-flow quality.
- Missing metrics remain unavailable. The composite is only calculated when all three component scores exist; Top 20 additionally requires at least 65% fundamental-data coverage.

## Important limitations
- This is a transparent research screen, not a validated return-prediction model or automated trading system.
- Financial statement snapshots must not be used for historical backtests unless historical publication dates and point-in-time values are available. The app intentionally does not report a misleading historical backtest.
- The current price history loader retrieves approximately 800 calendar days; a robust 6–12 month strategy validation requires a longer adjusted-price history, delisted-stock coverage, point-in-time fundamentals, fees, taxes, slippage and liquidity constraints.
- FireAnt API access and data availability depend on the user's subscription and OAuth permissions.
- Streamlit Community Cloud may sleep while idle; automatic refresh only runs while a browser session remains active.

## Deploy
Streamlit Community Cloud entry point: `app.py`, branch `main`.
