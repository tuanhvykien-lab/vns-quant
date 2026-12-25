import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="VNS Quant – MA Breakout", page_icon="📈", layout="wide")

KBS_BASE = "https://kbbuddywts.kbsec.com.vn/iis-server/investment"
KBS_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "Accept-Language": "vi",
    "x-lang": "vi",
}

@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_market_universe():
    """Load listed stocks from KBS public master, including HOSE, HNX and UPCoM."""
    boards = ("HOSE", "HNX", "UPCOM")
    try:
        response = requests.get(KBS_BASE + "/stock/search/data", headers=KBS_HEADERS, timeout=25)
        response.raise_for_status()
        payload = response.json()
        rows = payload if isinstance(payload, list) else payload.get("data", payload.get("stocks", []))
        by_exchange = {board: set() for board in boards}
        for row in rows:
            if not isinstance(row, dict):
                continue
            symbol = str(row.get("symbol", row.get("sb", ""))).strip().upper()
            exchange = str(row.get("exchange", row.get("organ_name", ""))).strip().upper()
            if len(symbol) != 3 or not symbol.isalpha():
                continue
            if "HOSE" in exchange or "HSX" in exchange:
                by_exchange["HOSE"].add(symbol)
            elif "HNX" in exchange:
                by_exchange["HNX"].add(symbol)
            elif "UPCOM" in exchange or "UP CO" in exchange:
                by_exchange["UPCOM"].add(symbol)
        symbols = sorted(set().union(*by_exchange.values()))
        if symbols:
            return symbols, {board: len(items) for board, items in by_exchange.items()}, "KBS public stock master"
    except Exception:
        pass

    # Fallback to public per-board endpoints. Do not silently substitute a small fixed universe.
    by_exchange = {board: set() for board in boards}
    def extract(node):
        found = set()
        if isinstance(node, dict):
            for key in ("sb", "symbol", "code", "ticker", "stockCode", "StockSymbol"):
                value = node.get(key)
                if isinstance(value, str) and len(value.strip()) == 3 and value.strip().isalpha():
                    found.add(value.strip().upper())
            for value in node.values():
                if isinstance(value, (dict, list)):
                    found.update(extract(value))
        elif isinstance(node, list):
            for item in node:
                found.update(extract(item))
        return found

    errors = []
    for board in boards:
        try:
            response = requests.get(KBS_BASE + "/index/" + board + "/stocks", headers=KBS_HEADERS, timeout=20)
            response.raise_for_status()
            by_exchange[board] = extract(response.json())
            if not by_exchange[board]:
                errors.append(board)
        except Exception:
            errors.append(board)
    symbols = sorted(set().union(*by_exchange.values()))
    return symbols, {board: len(items) for board, items in by_exchange.items()}, "KBS per-board fallback" + (f" (thiếu: {', '.join(errors)})" if errors else "")


@st.cache_data(ttl=1800, show_spinner=False)
def load_prices(symbols):
    """KBS public daily candles first; Yahoo Finance is a fallback."""
    frames, failed = {}, []
    stats = {"kbs": 0, "yahoo": 0}
    end_date = pd.Timestamp.now().normalize()
    start_date = end_date - pd.Timedelta(days=900)

    def fetch_kbs(symbol):
        try:
            params = {"sdate": start_date.strftime("%d-%m-%Y"), "edate": end_date.strftime("%d-%m-%Y")}
            response = requests.get(
                KBS_BASE + "/stocks/" + symbol + "/data_day",
                params=params, headers=KBS_HEADERS, timeout=25
            )
            response.raise_for_status()
            payload = response.json()
            rows = payload.get("data_day", payload.get("data", [])) if isinstance(payload, dict) else payload
            if not rows:
                return None
            frame = pd.DataFrame(rows)
            mapping = {"t": "Date", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
            if not all(column in frame.columns for column in mapping):
                return None
            frame = frame.rename(columns=mapping)
            frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
            frame = frame.set_index("Date").sort_index()
            for column in ("Open", "High", "Low", "Close", "Volume"):
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame = frame[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            frame = frame[frame["Volume"].fillna(0) > 0]
            if not frame.empty and frame["Close"].median() < 1000:
                frame[["Open", "Close", "High", "Low"]] *= 1000
            return frame if len(frame) >= 260 else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_kbs, symbol): symbol for symbol in symbols}
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                frame = future.result()
            except Exception:
                frame = None
            if frame is not None and not frame.empty:
                frames[symbol] = frame
                stats["kbs"] += 1

    missing = [symbol for symbol in symbols if symbol not in frames]
    for start in range(0, len(missing), 10):
        batch = missing[start:start + 10]
        try:
            raw = yf.download(
                [symbol + ".VN" for symbol in batch], period="3y", interval="1d",
                auto_adjust=True, group_by="ticker", threads=False, progress=False, timeout=30
            )
            if raw is None or raw.empty:
                failed.extend(batch)
                continue
            for symbol in batch:
                try:
                    ticker = symbol + ".VN"
                    frame = None
                    if isinstance(raw.columns, pd.MultiIndex):
                        for level in range(raw.columns.nlevels):
                            if ticker in raw.columns.get_level_values(level):
                                frame = raw.xs(ticker, axis=1, level=level, drop_level=True)
                                break
                        if frame is None and len(batch) == 1:
                            frame = raw.copy()
                    elif len(batch) == 1:
                        frame = raw.copy()
                    required = ("Open", "High", "Low", "Close", "Volume")
                    if frame is None or not all(column in frame.columns for column in required):
                        failed.append(symbol)
                        continue
                    frame = frame[list(required)].copy()
                    for column in frame.columns:
                        frame[column] = pd.to_numeric(frame[column], errors="coerce")
                    frame = frame.dropna(subset=["Close"])
                    frame = frame[frame["Volume"].fillna(0) > 0]
                    if len(frame) >= 260:
                        frames[symbol] = frame
                        stats["yahoo"] += 1
                    else:
                        failed.append(symbol)
                except Exception:
                    failed.append(symbol)
        except Exception:
            failed.extend(batch)

    return frames, sorted(set(failed)), stats


def analyze_golden_cross(symbol, frame):
    """Chỉ lọc: MA50 nằm trên MA200 và MA50 đang hướng lên."""
    if frame is None or len(frame) < 220:
        return None
    data = frame.copy().sort_index()
    close = pd.to_numeric(data["Close"], errors="coerce")
    ma20 = close.rolling(20, min_periods=20).mean()
    ma50 = close.rolling(50, min_periods=50).mean()
    ma200 = close.rolling(200, min_periods=200).mean()

    if pd.isna(ma50.iloc[-1]) or pd.isna(ma200.iloc[-1]):
        return None
    if ma50.iloc[-1] <= ma200.iloc[-1]:
        return None

    # MA50 hướng lên: giá trị MA50 hiện tại cao hơn 20 phiên trước.
    if pd.isna(ma50.iloc[-21]) or ma50.iloc[-1] <= ma50.iloc[-21]:
        return None

    return {
        "Mã": symbol,
        "Giá đóng cửa": float(close.iloc[-1]),
        "MA20": float(ma20.iloc[-1]) if pd.notna(ma20.iloc[-1]) else np.nan,
        "MA50": float(ma50.iloc[-1]),
        "MA200": float(ma200.iloc[-1]),
        "MA50 tăng trong 20 phiên (%)": float((ma50.iloc[-1] / ma50.iloc[-21] - 1.0) * 100.0),
    }

st.title("📈 VNS Quant – Bộ lọc MA")
st.caption("Chỉ áp dụng 2 điều kiện: MA50 nằm trên MA200 và MA50 đang hướng lên (MA50 hiện tại cao hơn MA50 của 20 phiên trước).")

with st.sidebar:
    st.header("Cài đặt")
    auto_refresh = st.toggle("Tự tải lại mỗi 30 phút", value=True)
    st.caption("Dữ liệu giá ưu tiên KBS công khai, Yahoo Finance là nguồn dự phòng.")

if auto_refresh:
    st_autorefresh(interval=30 * 60 * 1000, key="ma_filter_refresh")

UNIVERSE, universe_counts, universe_source = load_market_universe()
if not UNIVERSE:
    st.error("Không lấy được danh sách mã từ KBS. Hệ thống dừng, không thay bằng danh sách mã mẫu.")
    st.stop()

with st.status(f"Đang tải dữ liệu cho {len(UNIVERSE):,} mã HOSE, HNX và UPCoM…", expanded=False) as status:
    price_map, failed, price_stats = load_prices(tuple(UNIVERSE))
    status.update(label=f"Đã tải dữ liệu {len(price_map)}/{len(UNIVERSE)} mã.", state="complete")

records = []
progress = st.progress(0, text="Đang kiểm tra 2 điều kiện MA…")
status_text = st.empty()
items = list(price_map.items())
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(analyze_golden_cross, symbol, frame): symbol for symbol, frame in items}
    for done, future in enumerate(as_completed(futures), start=1):
        try:
            record = future.result()
            if record is not None:
                records.append(record)
        except Exception as exc:
            status_text.warning(f"Lỗi phân tích {futures[future]}: {exc}")
        progress.progress(done / max(len(items), 1), text=f"Đang kiểm tra… {done}/{len(items)} mã")
progress.empty()
status_text.empty()

results = pd.DataFrame(records)
if not results.empty:
    results = results.sort_values("MA50 tăng trong 20 phiên (%)", ascending=False).reset_index(drop=True)

latest_dates = [frame.index.max() for frame in price_map.values() if frame is not None and not frame.empty]
latest_date = max(latest_dates) if latest_dates else pd.NaT
st.caption(
    f"Nguồn danh sách: {universe_source} • HOSE: {universe_counts.get('HOSE', 0)} • "
    f"HNX: {universe_counts.get('HNX', 0)} • UPCoM: {universe_counts.get('UPCOM', 0)} • "
    f"Tải được: {len(price_map)}/{len(UNIVERSE)} mã • KBS: {price_stats['kbs']} • "
    f"Yahoo: {price_stats['yahoo']} • Dữ liệu mới nhất: "
    f"{latest_date:%d/%m/%Y}" if pd.notna(latest_date) else "Chưa có ngày dữ liệu"
)

c1, c2, c3 = st.columns(3)
c1.metric("Mã đạt 2 điều kiện", len(results))
c2.metric("Mã có dữ liệu giá", len(price_map))
c3.metric("Thiếu dữ liệu", len(failed))

if results.empty:
    st.info("Chưa có mã nào đồng thời có MA50 trên MA200 và MA50 hướng lên.")
else:
    display = results.copy()
    for column in ("Giá đóng cửa", "MA20", "MA50", "MA200"):
        display[column] = display[column].map(lambda value: f"{value:,.0f}" if pd.notna(value) else "—")
    display["MA50 tăng trong 20 phiên (%)"] = display["MA50 tăng trong 20 phiên (%)"].map(lambda value: f"{value:+.2f}%")
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button(
        "Tải danh sách cổ phiếu CSV",
        results.to_csv(index=False).encode("utf-8-sig"),
        "vns_quant_ma50_above_ma200.csv",
        "text/csv"
    )

st.divider()
st.subheader("Biểu đồ các mã đạt bộ lọc")
if not results.empty:
    symbols_passed = results["Mã"].tolist()
    selected = st.selectbox("Chọn mã đã đạt điều kiện", symbols_passed)
    frame = price_map[selected].tail(260).copy()
    frame["MA20"] = frame["Close"].rolling(20).mean()
    frame["MA50"] = frame["Close"].rolling(50).mean()
    frame["MA200"] = frame["Close"].rolling(200).mean()
    try:
        import plotly.graph_objects as go
        figure = go.Figure()
        figure.add_trace(go.Candlestick(
            x=frame.index, open=frame["Open"], high=frame["High"],
            low=frame["Low"], close=frame["Close"], name="Giá"
        ))
        for column in ("MA20", "MA50", "MA200"):
            figure.add_trace(go.Scatter(x=frame.index, y=frame[column], mode="lines", name=column))
        figure.update_layout(
            title=f"{selected} – Giá và các đường MA",
            height=650, xaxis_rangeslider_visible=False, hovermode="x unified"
        )
        st.plotly_chart(figure, use_container_width=True)
    except Exception as exc:
        st.warning(f"Không thể vẽ biểu đồ: {exc}")
else:
    st.info("Chưa có mã nào đạt bộ lọc để hiển thị biểu đồ.")

with st.expander("Phương pháp và lưu ý"):
    st.markdown("""
    - **Điều kiện 1:** MA50 hiện tại lớn hơn MA200 hiện tại.
    - **Điều kiện 2:** MA50 hiện tại lớn hơn MA50 của 20 phiên giao dịch trước.
    - Không áp dụng điều kiện về biên độ tích lũy, độ dốc MA200, giá nằm trên MA20, breakout hay thanh khoản.
    - Dữ liệu giá ưu tiên KBS công khai, Yahoo Finance là nguồn dự phòng; một số mã có thể thiếu lịch sử hoặc dữ liệu.
    - Đây là bộ lọc kỹ thuật, không phải khuyến nghị mua bán.
    """)
st.caption("VNS Quant – Bộ lọc MA • Chỉ gồm 2 điều kiện")

st.caption("VNS Quant – MA Breakout • Bộ lọc kỹ thuật độc lập")
