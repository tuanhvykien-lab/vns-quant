# VNS Quant Web (prototype)

Streamlit app for screening a 150-symbol Vietnam equity watchlist using public Yahoo Finance daily bars (`TICKER.VN`).

## Deploy to Streamlit Community Cloud
1. Upload the contents of this folder to the root of a public GitHub repository.
2. Open https://share.streamlit.io and sign in with GitHub.
3. Create app; choose the repository, branch `main`, and main file `app.py`.
4. Deploy.

## Important limitations
- Yahoo Finance coverage, latency, historical adjustments, rate limits, and terms can change. Missing symbols are reported in the app.
- The app is a research prototype, not an execution system or investment advice.
- Auto-refresh runs only while a browser session is open. Community Cloud may sleep when idle.
- The score is a transparent technical screening heuristic; it is not a validated strategy and no performance/backtest claims are made.
- Simulated allocations omit fees, taxes, slippage, lot sizes, price limits, and liquidity constraints.
