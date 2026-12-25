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


def analyze_golden_cross(symbol, frame, cross_window=20, sideways_limit_pct=10.0):
    """Find stocks with sideways MA50/MA200 over 3 months and a fresh price breakout above MA20."""
    if frame is None or len(frame) < 260:
        return None
    data = frame.copy().sort_index()
    close = pd.to_numeric(data["Close"], errors="coerce")
    ma20 = close.rolling(20, min_periods=20).mean()
    ma50 = close.rolling(50, min_periods=50).mean()
    ma200 = close.rolling(200, min_periods=200).mean()

    # MA50 and MA200 must each stay within a 10% high-low range over 63 sessions.
    sideways_ranges = {}
    for name, ma in (("MA50", ma50), ("MA200", ma200)):
        window = ma.tail(63).dropna()
        if len(window) < 63 or window.min() <= 0:
            return None
        sideways_ranges[name] = float((window.max() / window.min() - 1.0) * 100.0)

    if any(value >= float(sideways_limit_pct) for value in sideways_ranges.values()):
        return None

    # Độ dốc trong 63 phiên: MA50 được đi ngang hoặc tăng nhẹ (0% đến +5%);
    # MA200 phải đi ngang (thay đổi ròng trong khoảng -3% đến +3%).
    ma50_start, ma50_end = float(ma50.iloc[-63]), float(ma50.iloc[-1])
    ma200_start, ma200_end = float(ma200.iloc[-63]), float(ma200.iloc[-1])
    if ma50_start <= 0 or ma200_start <= 0:
        return None
    ma50_change_3m = (ma50_end / ma50_start - 1.0) * 100.0
    ma200_change_3m = (ma200_end / ma200_start - 1.0) * 100.0
    if not (0.0 <= ma50_change_3m <= 5.0):
        return None
    if not (-3.0 <= ma200_change_3m <= 3.0):
        return None

    # Giá tích lũy: biên độ High cao nhất / Low thấp nhất trong 63 phiên không quá 10%.
    high = pd.to_numeric(data["High"], errors="coerce").tail(63).dropna()
    low = pd.to_numeric(data["Low"], errors="coerce").tail(63).dropna()
    if len(high) < 63 or len(low) < 63 or low.min() <= 0:
        return None
    price_range_3m = float((high.max() / low.min() - 1.0) * 100.0)
    if price_range_3m > 10.0:
        return None

    # Xu hướng hiện tại: MA50 phải nằm trên MA200.
    if pd.isna(ma50.iloc[-1]) or pd.isna(ma200.iloc[-1]) or ma50.iloc[-1] <= ma200.iloc[-1]:
        return None

    # Giá hiện tại vẫn phải nằm trên MA20; lần cắt lên phải xảy ra trong 7 phiên gần nhất.
    if len(data) < 8 or pd.isna(close.iloc[-1]) or pd.isna(ma20.iloc[-1]):
        return None
    if not (close.iloc[-1] > ma20.iloc[-1]):
        return None

    breakout_pos = None
    for pos in range(len(data) - 1, max(0, len(data) - 8), -1):
        if pos < 1:
            continue
        values = (close.iloc[pos], ma20.iloc[pos], close.iloc[pos - 1], ma20.iloc[pos - 1])
        if any(pd.isna(value) for value in values):
            continue
        if close.iloc[pos] > ma20.iloc[pos] and close.iloc[pos - 1] <= ma20.iloc[pos - 1]:
            breakout_pos = pos
            break
    if breakout_pos is None:
        return None

    breakout_date = data.index[breakout_pos]
    sessions_since_breakout = len(data) - 1 - breakout_pos
    latest_date = data.index[-1]
    # Thanh khoản: giá trị giao dịch bình quân 20 phiên gần nhất phải đạt ít nhất 2 tỷ đồng/phiên.
    avg_value_20 = (close * pd.to_numeric(data["Volume"], errors="coerce")).tail(20).mean()
    if pd.isna(avg_value_20) or avg_value_20 < 2_000_000_000:
        return None
    return {
        "Mã": symbol,
        "Ngày bứt phá MA20": breakout_date,
        "Số phiên từ bứt phá": sessions_since_breakout,
        "Giá đóng cửa": float(close.iloc[-1]),
        "MA20": float(ma20.iloc[-1]),
        "MA50": float(ma50.iloc[-1]),
        "MA200": float(ma200.iloc[-1]),
        "MA50 biên độ 3T": sideways_ranges["MA50"] / 100.0,
        "MA200 biên độ 3T": sideways_ranges["MA200"] / 100.0,
        "MA50 thay đổi 3T": ma50_change_3m / 100.0,
        "MA200 thay đổi 3T": ma200_change_3m / 100.0,
        "Biên độ giá 3T": price_range_3m / 100.0,
        "GTGD TB 20P": float(avg_value_20) if pd.notna(avg_value_20) else np.nan,
    }

st.title("📈 VNS Quant – MA Breakout")
st.caption("GTGD bình quân 20 phiên ≥ 2 tỷ đồng/phiên; MA50 đi ngang hoặc tăng nhẹ (0–5%) trong 3 tháng; MA200 đi ngang (±3%); biên độ từng MA dưới 10%; giá biến động không quá 10% trong 3 tháng; MA50 nằm trên MA200; giá cắt lên MA20 trong 7 phiên gần nhất và hiện vẫn nằm trên MA20.")

with st.sidebar:
    st.header("Điều kiện bộ lọc")
    sideways_limit = st.number_input("Biên độ đi ngang tối đa (%)", min_value=1.0, max_value=20.0, value=10.0, step=1.0)
    auto_refresh = st.toggle("Tự tải lại mỗi 30 phút", value=True)
    st.caption("Dữ liệu giá ưu tiên KBS công khai, Yahoo Finance là nguồn dự phòng.")

if auto_refresh:
    st_autorefresh(interval=30 * 60 * 1000, key="golden_cross_refresh")

UNIVERSE, universe_counts, universe_source = load_market_universe()
if not UNIVERSE:
    st.error("Không lấy được danh sách mã từ KBS. Hệ thống dừng, không thay bằng danh sách mã mẫu.")
    st.stop()

with st.status(f"Đang tải dữ liệu cho {len(UNIVERSE):,} mã HOSE, HNX và UPCoM…", expanded=False) as status:
    price_map, failed, price_stats = load_prices(tuple(UNIVERSE))
    status.update(label=f"Đã tải dữ liệu {len(price_map)}/{len(UNIVERSE)} mã.", state="complete")

records = []
progress = st.progress(0, text="Đang kiểm tra MA Breakout…")
status_text = st.empty()
items = list(price_map.items())
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(analyze_golden_cross, symbol, frame, 20, sideways_limit): symbol for symbol, frame in items}
    for done, future in enumerate(as_completed(futures), start=1):
        try:
            record = future.result()
            if record is not None:
                records.append(record)
        except Exception as exc:
            status_text.warning(f"Lỗi phân tích {futures[future]}: {exc}")
        progress.progress(done / max(len(items), 1), text=f"Đang kiểm tra Golden Cross… {done}/{len(items)} mã")
progress.empty()
status_text.empty()

results = pd.DataFrame(records)
if not results.empty:
    results = results.sort_values("MA50 biên độ 3T", ascending=True).reset_index(drop=True)

latest_dates = [frame.index.max() for frame in price_map.values() if frame is not None and not frame.empty]
latest_date = max(latest_dates) if latest_dates else pd.NaT
st.caption(
    f"Nguồn danh sách: {universe_source} • HOSE: {universe_counts.get('HOSE', 0)} • "
    f"HNX: {universe_counts.get('HNX', 0)} • UPCoM: {universe_counts.get('UPCOM', 0)} • "
    f"Tải được: {len(price_map)}/{len(UNIVERSE)} mã • KBS: {price_stats['kbs']} • "
    f"Yahoo: {price_stats['yahoo']} • Dữ liệu mới nhất: "
    f"{latest_date:%d/%m/%Y}" if pd.notna(latest_date) else "Chưa có ngày dữ liệu"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Mã đạt bộ lọc", len(results))
c2.metric("Mã có dữ liệu giá", len(price_map))
c3.metric("Thiếu dữ liệu", len(failed))
c4.metric("Ngưỡng biên độ MA", f"< {sideways_limit:.0f}%")

if results.empty:
    st.info(
        "Chưa có mã đạt đủ điều kiện biên độ đi ngang của cả ba đường MA. "
        "Không tự nới điều kiện để tạo kết quả."
    )
else:
    display = results.copy()
    for column in ("Giá đóng cửa", "MA20", "MA50", "MA200"):
        display[column] = display[column].map(lambda value: f"{value:,.0f}")
    for column in ("MA50 biên độ 3T", "MA200 biên độ 3T", "MA50 thay đổi 3T", "MA200 thay đổi 3T", "Biên độ giá 3T"):
        display[column] = display[column].map(lambda value: f"{value:+.1%}")
    display["GTGD TB 20P"] = display["GTGD TB 20P"].map(lambda value: f"{value / 1_000_000_000:,.2f}")
    display["Ngày bứt phá MA20"] = pd.to_datetime(display["Ngày bứt phá MA20"]).dt.strftime("%d/%m/%Y")
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button(
        "Tải danh sách cổ phiếu tích lũy CSV",
        results.to_csv(index=False).encode("utf-8-sig"),
        "vns_quant_ma_consolidation.csv",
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
    - **MA50:** biên độ toàn phần dưới ngưỡng ở thanh bên và mức MA50 cuối kỳ so với đầu kỳ trong 63 phiên nằm trong khoảng 0% đến +5% (đi ngang hoặc hơi hướng lên).
    - **MA200:** biên độ toàn phần dưới ngưỡng ở thanh bên và mức MA200 cuối kỳ so với đầu kỳ trong 63 phiên nằm trong khoảng -3% đến +3% (đi ngang).
    - **Thanh khoản:** giá trị giao dịch bình quân 20 phiên gần nhất (Close × Volume) phải đạt tối thiểu 2 tỷ đồng/phiên; mã không đạt bị loại.
    - **Biên độ giá:** High cao nhất / Low thấp nhất trong 63 phiên gần nhất (xấp xỉ 3 tháng) không quá 10%.\n    - **Xu hướng:** MA50 hiện tại phải nằm trên MA200.\n    - **Bứt phá MA20:** giá hiện tại vẫn nằm trên MA20; phiên cắt lên gần nhất xảy ra trong tối đa 7 phiên giao dịch gần nhất. Bảng hiển thị số phiên kể từ lúc cắt lên.
    - Không yêu cầu MA50 cắt MA200; không bắt buộc giá nằm trên MA50 hoặc MA200.
    - **Dữ liệu:** KBS công khai là nguồn chính, Yahoo Finance là nguồn dự phòng; một số mã có thể thiếu lịch sử hoặc dữ liệu điều chỉnh.
    - Đây là bộ lọc kỹ thuật, không phải khuyến nghị mua bán.
    """)
st.caption("VNS Quant – MA Breakout • Bộ lọc kỹ thuật độc lập")
