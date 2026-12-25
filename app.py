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


def analyze_long_base_breakout(symbol, frame):
    """Find 3-6 month accumulation bases and recent high-volume breakouts."""
    if frame is None or len(frame) < 150:
        return None
    data = frame.copy().sort_index()
    required = ["High", "Low", "Close", "Volume"]
    if any(col not in data.columns for col in required):
        return None
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=required)
    if len(data) < 150:
        return None

    high, low, close, volume = (data[c] for c in required)
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    turnover = close * volume
    n = len(data)

    def base_quality(start, end):
        # The end index is exclusive; breakout day is never part of the base.
        if end - start not in (63, 126):
            return None
        bh = float(high.iloc[start:end].max())
        bl = float(low.iloc[start:end].min())
        if bl <= 0:
            return None
        base_range = (bh / bl - 1.0) * 100.0
        if base_range > 15.0:
            return None

        m50 = ma50.iloc[start:end].dropna()
        m200 = ma200.iloc[start:end].dropna()
        if len(m50) < 40 or len(m200) < 10:
            return None
        m50_range = (float(m50.max()) / float(m50.min()) - 1.0) * 100.0
        m200_range = (float(m200.max()) / float(m200.min()) - 1.0) * 100.0
        if m50_range > 15.0 or m200_range > 15.0:
            return None

        # Prefer a flat-to-rising MA50 rather than a clearly declining trend.
        slope_start = max(start, end - 21)
        slope_ma50 = ma50.iloc[slope_start:end].dropna()
        if len(slope_ma50) < 2 or slope_ma50.iloc[-1] < slope_ma50.iloc[0] * 0.97:
            return None
        if ma50.iloc[end - 1] <= ma200.iloc[end - 1]:
            return None

        # Volume should dry up toward the end of the base.
        first_vol = float(volume.iloc[start:min(start + 20, end)].mean())
        last_vol = float(volume.iloc[max(start, end - 20):end].mean())
        if first_vol <= 0 or last_vol > first_vol:
            return None
        return {
            "base_high": bh, "base_low": bl, "base_range": base_range,
            "ma50_range": m50_range, "ma200_range": m200_range,
            "volume_dryup": (1.0 - last_vol / first_vol) * 100.0,
        }

    # Search most recent 7 completed daily bars for a breakout.
    breakout_matches = []
    for idx in range(max(126, n - 7), n):
        for length in (126, 63):
            start, end = idx - length, idx
            if start < 0:
                continue
            quality = base_quality(start, end)
            if quality is None:
                continue
            resistance = quality["base_high"]
            close_now = float(close.iloc[idx])
            close_prev = float(close.iloc[idx - 1])
            vol_avg = float(volume.iloc[max(0, idx - 20):idx].mean())
            vol_now = float(volume.iloc[idx])
            vol_ratio = vol_now / vol_avg if vol_avg > 0 else 0.0
            value_now = float(turnover.iloc[idx])
            candle_range = float(high.iloc[idx] - low.iloc[idx])
            close_position = ((close_now - float(low.iloc[idx])) / candle_range) if candle_range > 0 else 0.0
            if (close_now > resistance * 1.01 and close_prev <= resistance * 1.01
                    and close_now > float(ma50.iloc[idx]) and vol_ratio >= 1.5
                    and value_now >= 2_000_000_000 and close_position >= 0.70
                    and float(close.iloc[-1]) > resistance):
                breakout_matches.append({
                    **quality, "Mã": symbol, "Trạng thái": "Mới breakout",
                    "Ngày breakout": data.index[idx].strftime("%d/%m/%Y"),
                    "Số phiên từ breakout": n - 1 - idx,
                    "Số phiên nền": length, "Kháng cự nền": resistance,
                    "Giá hiện tại": float(close.iloc[-1]),
                    "Biên độ nền (%)": quality["base_range"],
                    "KL breakout / TB20": vol_ratio,
                    "GTGD phiên breakout (tỷ)": value_now / 1e9,
                })
        if breakout_matches:
            break

    if breakout_matches:
        # Prefer the longest qualifying base when both lengths qualify.
        return max(breakout_matches, key=lambda row: row["Số phiên nền"])

    # Also surface tight bases approaching resistance but not yet broken.
    for length in (126, 63):
        start, end = n - length, n
        quality = base_quality(start, end)
        if quality is None:
            continue
        resistance = quality["base_high"]
        current = float(close.iloc[-1])
        distance = (resistance / current - 1.0) * 100.0 if current > 0 else 999.0
        if 0 <= distance <= 3.0:
            return {
                **quality, "Mã": symbol, "Trạng thái": "Nền tốt, chờ breakout",
                "Ngày breakout": "—", "Số phiên từ breakout": np.nan,
                "Số phiên nền": length, "Kháng cự nền": resistance,
                "Giá hiện tại": current, "Biên độ nền (%)": quality["base_range"],
                "KL breakout / TB20": np.nan,
                "GTGD phiên breakout (tỷ)": np.nan,
            }
    return None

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


st.divider()
st.title("🚀 VNS Quant – Long Base Breakout")
st.caption("Bộ lọc độc lập: nền tích lũy 3–6 tháng, MA đi ngang, khối lượng cạn dần; tìm breakout trong 7 phiên gần nhất với khối lượng lớn.")

long_base_records = []
lb_progress = st.progress(0, text="Đang tìm nền tích lũy và breakout…")
lb_items = list(price_map.items())
with ThreadPoolExecutor(max_workers=8) as pool:
    lb_futures = {pool.submit(analyze_long_base_breakout, symbol, frame): symbol for symbol, frame in lb_items}
    for done, future in enumerate(as_completed(lb_futures), start=1):
        try:
            item = future.result()
            if item is not None:
                long_base_records.append(item)
        except Exception as exc:
            st.warning(f"Lỗi phân tích Long Base {lb_futures[future]}: {exc}")
        lb_progress.progress(done / max(len(lb_items), 1), text=f"Đang kiểm tra nền… {done}/{len(lb_items)} mã")
lb_progress.empty()

long_base_results = pd.DataFrame(long_base_records)
if not long_base_results.empty:
    long_base_results["_priority"] = long_base_results["Trạng thái"].map(
        {"Mới breakout": 0, "Nền tốt, chờ breakout": 1}
    )
    long_base_results = long_base_results.sort_values(
        ["_priority", "KL breakout / TB20", "Biên độ nền (%)"],
        ascending=[True, False, True], na_position="last"
    ).drop(columns="_priority").reset_index(drop=True)

if long_base_results.empty:
    st.info("Chưa tìm thấy mã đáp ứng đầy đủ cấu trúc nền tích lũy và điều kiện breakout.")
else:
    breakout_only = long_base_results[long_base_results["Trạng thái"] == "Mới breakout"]
    waiting_only = long_base_results[long_base_results["Trạng thái"] == "Nền tốt, chờ breakout"]
    b1, b2, b3 = st.columns(3)
    b1.metric("Vừa breakout", len(breakout_only))
    b2.metric("Chờ breakout", len(waiting_only))
    b3.metric("Tổng ứng viên", len(long_base_results))
    st.dataframe(long_base_results[[
        "Mã", "Trạng thái", "Số phiên nền", "Ngày breakout",
        "Số phiên từ breakout", "Giá hiện tại", "Kháng cự nền",
        "Biên độ nền (%)", "KL breakout / TB20", "GTGD phiên breakout (tỷ)"
    ]].round(2), use_container_width=True, hide_index=True)
    st.download_button(
        "Tải danh sách Long Base Breakout CSV",
        long_base_results.to_csv(index=False).encode("utf-8-sig"),
        "vns_quant_long_base_breakout.csv",
        "text/csv"
    )
    chart_symbols = long_base_results["Mã"].tolist()
    lb_selected = st.selectbox("Xem biểu đồ ứng viên Long Base", chart_symbols, key="long_base_chart_symbol")
    lb_frame = price_map[lb_selected].tail(260).copy()
    lb_frame["MA20"] = lb_frame["Close"].rolling(20).mean()
    lb_frame["MA50"] = lb_frame["Close"].rolling(50).mean()
    lb_frame["MA200"] = lb_frame["Close"].rolling(200).mean()
    try:
        import plotly.graph_objects as go
        lb_fig = go.Figure()
        lb_fig.add_trace(go.Candlestick(
            x=lb_frame.index, open=lb_frame["Open"], high=lb_frame["High"],
            low=lb_frame["Low"], close=lb_frame["Close"], name="Giá"
        ))
        for column in ("MA20", "MA50", "MA200"):
            lb_fig.add_trace(go.Scatter(x=lb_frame.index, y=lb_frame[column], mode="lines", name=column))
        lb_fig.update_layout(
            title=f"{lb_selected} – Long Base Breakout", height=620,
            xaxis_rangeslider_visible=False, hovermode="x unified"
        )
        st.plotly_chart(lb_fig, use_container_width=True)
    except Exception as exc:
        st.warning(f"Không thể vẽ biểu đồ Long Base: {exc}")

with st.expander("Phương pháp Long Base Breakout"):
    st.markdown("""
    - Kiểm tra nền dài 63 hoặc 126 phiên; biên độ High cao nhất / Low thấp nhất không quá 15%.
    - MA50 và MA200 có biên độ trong nền không quá 15%; MA50 nằm trên MA200 và không giảm mạnh.
    - Khối lượng trung bình 20 phiên cuối nền không cao hơn 20 phiên đầu nền (dấu hiệu cạn cung).
    - Breakout: giá đóng cửa vượt kháng cự nền ít nhất 1%, phiên trước chưa vượt; giá vẫn giữ trên kháng cự.
    - Khối lượng phiên breakout ít nhất 1,5 lần trung bình 20 phiên trước đó; GTGD phiên breakout tối thiểu 2 tỷ đồng.
    - Giá đóng cửa nằm trong 30% phía trên biên độ nến breakout.
    - Tìm breakout trong 7 phiên gần nhất; nền chưa breakout được đưa vào nhóm chờ nếu giá cách kháng cự tối đa 3%.
    - Đây là bộ lọc kỹ thuật, cần kiểm tra biểu đồ từng mã trước khi ra quyết định.
    """)
