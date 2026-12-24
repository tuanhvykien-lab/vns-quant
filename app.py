import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="VNS Quant – Golden Cross", page_icon="📈", layout="wide")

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
            return frame if len(frame) >= 330 else None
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
                    if len(frame) >= 330:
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
    """Find a fresh MA50/MA200 bullish cross after 3-6 months of sideways MAs."""
    if frame is None or len(frame) < 330:
        return None
    data = frame.copy().sort_index()
    close = pd.to_numeric(data["Close"], errors="coerce")
    ma20 = close.rolling(20, min_periods=20).mean()
    ma50 = close.rolling(50, min_periods=50).mean()
    ma200 = close.rolling(200, min_periods=200).mean()

    valid_cross = (ma50 > ma200) & (ma50.shift(1) <= ma200.shift(1))
    # Use the latest 20 completed trading sessions, excluding today's partial candle if applicable.
    recent_start = max(1, len(data) - int(cross_window))
    cross_positions = np.flatnonzero(valid_cross.fillna(False).to_numpy())
    cross_positions = [int(pos) for pos in cross_positions if recent_start <= pos < len(data)]
    if not cross_positions:
        return None

    cross_pos = cross_positions[-1]
    if cross_pos < 126:
        return None

    # Sideways condition is tested at the actual cross date over both 3-month
    # (63-session) and 6-month (126-session) lookbacks.
    sideways_changes = {}
    for name, ma in (("MA50", ma50), ("MA200", ma200)):
        current_at_cross = ma.iloc[cross_pos]
        value_3m = ma.iloc[cross_pos - 63]
        value_6m = ma.iloc[cross_pos - 126]
        if pd.isna(current_at_cross) or pd.isna(value_3m) or pd.isna(value_6m) or value_3m <= 0 or value_6m <= 0:
            return None
        change_3m = float(current_at_cross / value_3m - 1)
        change_6m = float(current_at_cross / value_6m - 1)
        sideways_changes[name] = (change_3m, change_6m)

    if any(abs(change) > float(sideways_limit_pct) / 100.0 for changes in sideways_changes.values() for change in changes):
        return None

    latest_close = close.iloc[-1]
    latest_ma20, latest_ma50, latest_ma200 = ma20.iloc[-1], ma50.iloc[-1], ma200.iloc[-1]
    if any(pd.isna(value) for value in (latest_close, latest_ma20, latest_ma50, latest_ma200)):
        return None
    if not (latest_close > latest_ma20 and latest_close > latest_ma50 and latest_close > latest_ma200):
        return None

    cross_date = data.index[cross_pos]
    latest_date = data.index[-1]
    days_since_cross = len(data) - 1 - cross_pos
    avg_value_20 = (close * pd.to_numeric(data["Volume"], errors="coerce")).tail(20).mean()
    return {
        "Mã": symbol,
        "Ngày giao cắt": cross_date,
        "Số phiên từ giao cắt": int(days_since_cross),
        "Ngày dữ liệu": latest_date,
        "Giá đóng cửa": float(latest_close),
        "MA20": float(latest_ma20),
        "MA50": float(latest_ma50),
        "MA200": float(latest_ma200),
        "MA50 thay đổi 3T": sideways_changes["MA50"][0],
        "MA50 thay đổi 6T": sideways_changes["MA50"][1],
        "MA200 thay đổi 3T": sideways_changes["MA200"][0],
        "MA200 thay đổi 6T": sideways_changes["MA200"][1],
        "GTGD TB 20P": float(avg_value_20) if pd.notna(avg_value_20) else np.nan,
    }


st.title("📈 VNS Quant – Golden Cross")
st.caption("MA50 vừa cắt lên MA200 sau giai đoạn đi ngang 3–6 tháng; giá hiện tại nằm trên MA20, MA50 và MA200.")

with st.sidebar:
    st.header("Điều kiện bộ lọc")
    cross_window = st.number_input("Giao cắt trong số phiên gần nhất", min_value=1, max_value=30, value=20, step=1)
    sideways_limit = st.number_input("Biên độ đi ngang tối đa (%)", min_value=1.0, max_value=20.0, value=10.0, step=1.0)
    min_turnover = st.number_input("GTGD bình quân 20 phiên tối thiểu (tỷ đồng/ngày)", min_value=0.0, max_value=100.0, value=2.0, step=0.5)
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
progress = st.progress(0, text="Đang kiểm tra Golden Cross…")
status_text = st.empty()
items = list(price_map.items())
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(analyze_golden_cross, symbol, frame, cross_window, sideways_limit): symbol for symbol, frame in items}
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

# Optional liquidity floor, retained from the previous VNS Quant data screen.
eligible = [
    row for row in records
    if pd.notna(row["GTGD TB 20P"]) and row["GTGD TB 20P"] >= min_turnover * 1_000_000_000
]
results = pd.DataFrame(eligible)
if not results.empty:
    results = results.sort_values(
        ["Số phiên từ giao cắt", "GTGD TB 20P"],
        ascending=[True, False]
    ).reset_index(drop=True)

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
c4.metric("Ngưỡng đi ngang", f"±{sideways_limit:.0f}%")

if results.empty:
    st.info(
        "Chưa có mã đạt đầy đủ điều kiện. Có thể kiểm tra lại dữ liệu, ngưỡng thanh khoản hoặc biên độ đi ngang. "
        "Không tự nới điều kiện để tạo kết quả."
    )
else:
    display = results.copy()
    for column in ("Giá đóng cửa", "MA20", "MA50", "MA200"):
        display[column] = display[column].map(lambda value: f"{value:,.0f}")
    for column in ("MA50 thay đổi 3T", "MA50 thay đổi 6T", "MA200 thay đổi 3T", "MA200 thay đổi 6T"):
        display[column] = display[column].map(lambda value: f"{value:+.1%}")
    display["GTGD TB 20P"] = display["GTGD TB 20P"].map(lambda value: f"{value / 1_000_000_000:,.2f}")
    display["Ngày giao cắt"] = pd.to_datetime(display["Ngày giao cắt"]).dt.strftime("%d/%m/%Y")
    display["Ngày dữ liệu"] = pd.to_datetime(display["Ngày dữ liệu"]).dt.strftime("%d/%m/%Y")
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button(
        "Tải danh sách Golden Cross CSV",
        results.to_csv(index=False).encode("utf-8-sig"),
        "vns_quant_golden_cross.csv",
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
    - **Golden Cross:** MA50 chuyển từ bằng/thấp hơn MA200 sang cao hơn MA200; tín hiệu phải xuất hiện trong 20 phiên gần nhất.
    - **Đi ngang trước giao cắt:** tại đúng ngày giao cắt, MA50 và MA200 được so sánh với giá trị của chính nó 63 phiên (xấp xỉ 3 tháng) và 126 phiên (xấp xỉ 6 tháng) trước đó. Cả bốn mức thay đổi đều phải nằm trong khoảng ±10%.
    - **Xác nhận giá:** giá đóng cửa mới nhất phải cao hơn đồng thời MA20, MA50 và MA200.
    - **Thanh khoản:** mặc định GTGD bình quân 20 phiên tối thiểu 2 tỷ đồng/ngày; có thể chỉnh ở thanh bên.
    - **Vũ trụ:** lấy danh sách HOSE, HNX và UPCoM từ KBS nếu trường sàn được API công bố đầy đủ. Cần kiểm tra số lượng từng sàn hiển thị phía trên.
    - **Dữ liệu:** KBS công khai là nguồn chính, Yahoo Finance là nguồn dự phòng; một số mã có thể thiếu lịch sử hoặc dữ liệu điều chỉnh.
    - Bộ lọc chỉ nhận diện điều kiện kỹ thuật, không phải khuyến nghị mua bán.
    """)
st.caption("VNS Quant – Golden Cross • Bộ lọc kỹ thuật độc lập")
