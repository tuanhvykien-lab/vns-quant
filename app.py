import time
import numpy as np
import pandas as pd
import streamlit as st
import requests
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(page_title="VNS Quant – Long Base", page_icon="📈", layout="wide")

KBS_BASE = "https://kbbuddywts.kbsec.com.vn/iis-server/investment"
KBS_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
    "x-lang": "vi",
    "Content-Type": "application/json",
}

def _kbs_json(url, params=None):
    response = requests.get(url, params=params, headers=KBS_HEADERS, timeout=25)
    response.raise_for_status()
    return response.json()

@st.cache_data(ttl=30 * 60, show_spinner=False)
def load_market_universe():
    """Load listed stocks from KBS exchange-group endpoints; no non-KBS/sample fallback."""
    boards = ("HOSE", "HNX", "UPCOM")
    grouped = {b: set() for b in boards}
    errors = []

    def extract_symbols(payload, board):
        found = set()
        # KBS /index/{exchange}/stocks is documented to return a string array.
        # Also accept common wrapped/list-of-dict response shapes.
        def walk(obj):
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, str):
                        symbol = item.strip().upper()
                        if len(symbol) == 3 and symbol.isalpha():
                            found.add(symbol)
                    elif isinstance(item, dict):
                        row = {str(k).lower(): v for k, v in item.items()}
                        symbol = str(
                            row.get("symbol", row.get("sb", row.get("code", row.get("stockcode", ""))))
                        ).strip().upper()
                        exchange = str(
                            row.get("exchange", row.get("ex", row.get("organ_name", board)))
                        ).strip().upper()
                        exchange = {"HSX": "HOSE", "HOSE": "HOSE", "HNX": "HNX",
                                    "UPCOM": "UPCOM", "UP CO M": "UPCOM"}.get(exchange, exchange)
                        if len(symbol) == 3 and symbol.isalpha() and exchange == board:
                            kind = str(row.get("type", "stock")).strip().lower()
                            if kind in ("", "stock", "equity", "1"):
                                found.add(symbol)
                        else:
                            walk(list(item.values()))
                return
            if isinstance(obj, dict):
                # Prefer known wrappers, but recurse through other nested containers too.
                for value in obj.values():
                    if isinstance(value, (list, dict)):
                        walk(value)
        walk(payload)
        return found

    # First query each exchange's own KBS list endpoint. If an exchange endpoint
    # fails/returns no symbols, retry using KBS's all-symbols endpoint and filter by exchange.
    for board in boards:
        try:
            payload = _kbs_json(f"{KBS_BASE}/index/{board}/stocks")
            grouped[board] = extract_symbols(payload, board)
        except Exception as exc:
            errors.append(f"{board}: {type(exc).__name__}: {exc}")

    if any(not grouped[b] for b in boards):
        try:
            payload = _kbs_json(KBS_BASE + "/stock/search/data")
            rows = payload.get("data", payload) if isinstance(payload, dict) else payload
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict):
                    continue
                item = {str(k).lower(): v for k, v in row.items()}
                symbol = str(item.get("symbol", item.get("sb", item.get("code", "")))).strip().upper()
                board = str(item.get("exchange", item.get("ex", item.get("organ_name", "")))).strip().upper()
                board = {"HSX": "HOSE", "HOSE": "HOSE", "HNX": "HNX",
                         "UPCOM": "UPCOM", "UP CO M": "UPCOM"}.get(board, board)
                kind = str(item.get("type", "stock")).strip().lower()
                if len(symbol) == 3 and symbol.isalpha() and board in grouped and kind in ("", "stock", "equity", "1"):
                    grouped[board].add(symbol)
        except Exception as exc:
            errors.append(f"stock/search/data: {type(exc).__name__}: {exc}")

    symbols = sorted(set().union(*grouped.values()))
    counts = {b: len(grouped[b]) for b in boards}
    if not symbols:
        detail = " | ".join(errors) if errors else "KBS trả về danh sách rỗng hoặc không đúng định dạng"
        return [], counts, "KBS lỗi: " + detail
    return symbols, counts, "KBS public exchange lists"

@st.cache_data(ttl=1800, max_entries=1, show_spinner=False)
def load_prices(symbols):
    """Load daily OHLCV exclusively from KBS public history API."""
    frames, failed = {}, []
    stats = {"kbs": 0}
    end_date = pd.Timestamp.now().normalize()
    start_date = end_date - pd.Timedelta(days=450)
    sdate, edate = start_date.strftime("%d-%m-%Y"), end_date.strftime("%d-%m-%Y")

    def fetch_kbs(symbol):
        try:
            payload = _kbs_json(f"{KBS_BASE}/stocks/{symbol}/data_day", {"sdate": sdate, "edate": edate})
            rows = payload.get("data_day", []) if isinstance(payload, dict) else []
            if not rows:
                rows = payload.get("data", []) if isinstance(payload, dict) else []
            if not isinstance(rows, list) or len(rows) < 150:
                return None
            df = pd.DataFrame(rows)
            required_map = {"t": "Date", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
            if not set(required_map).issubset(df.columns):
                return None
            df = df.rename(columns=required_map)
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
            for col in ("Open", "High", "Low", "Close", "Volume"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            df = df[df["Volume"].fillna(0) > 0]
            # KBS normally returns actual VND with decimals; normalize legacy integer-thousand format only.
            raw_close = pd.to_numeric(pd.Series(rows and [x.get("c") for x in rows[:20]] or []), errors="coerce").dropna()
            if len(raw_close) and (raw_close % 1 == 0).all() and raw_close.median() < 1000:
                df[["Open", "High", "Low", "Close"]] *= 1000
            df = df.loc[df.index >= start_date]
            return df if len(df) >= 150 else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(fetch_kbs, symbol): symbol for symbol in symbols}
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                frame = future.result()
            except Exception:
                frame = None
            if frame is not None and not frame.empty:
                frames[symbol] = frame.tail(260).copy()
                stats["kbs"] += 1
            else:
                failed.append(symbol)
    return frames, sorted(set(failed)), stats

@st.cache_data(ttl=6 * 60 * 60, max_entries=500, show_spinner=False)
def load_kbs_market_cap(symbol, current_price):
    """Estimate market cap from KBS profile outstanding shares and current price."""
    try:
        payload = _kbs_json(f"{KBS_BASE}/stockinfo/profile/{symbol}", {"l": 1})
        if not isinstance(payload, dict):
            return None
        shares = payload.get("KLCPLH", payload.get("outstanding_shares", payload.get("listedVolume")))
        shares = float(str(shares).replace(",", "")) if shares not in (None, "") else None
        if shares is None or shares <= 0 or current_price is None or current_price <= 0:
            return None
        return float(current_price) * shares / 1_000_000_000
    except Exception:
        return None

def _flatten_kbs_rows(payload):
    if isinstance(payload, dict):
        for key in ("data", "items", "events", "result", "Content", "content"):
            if key in payload and isinstance(payload[key], (list, dict)):
                return _flatten_kbs_rows(payload[key])
        return [payload]
    if isinstance(payload, list):
        out = []
        for item in payload:
            out.extend(_flatten_kbs_rows(item))
        return out
    return []

@st.cache_data(ttl=6 * 60 * 60, max_entries=250, show_spinner=False)
def load_kbs_value_data(symbol, current_price):
    """Read valuation ratios and cash-dividend events from KBS public endpoints."""
    result = {
        "pe": None, "eps": None, "pb": None,
        "yearly_cash": {2024: None, 2025: None, 2026: None},
        "yearly_yields": {2024: None, 2025: None, 2026: None},
    }
    try:
        ratio_payload = _kbs_json(
            f"{KBS_BASE}/stock/finance-info/{symbol}",
            {"type": "CSTC", "termtype": 2, "termType": 2, "code": symbol,
             "page": 1, "pageSize": 4, "unit": 1, "languageid": 1}
        )
        ratio_rows = _flatten_kbs_rows(ratio_payload)
        for row in ratio_rows:
            if not isinstance(row, dict):
                continue
            name = " ".join(str(row.get(k, "")) for k in ("Name", "NameEn", "name", "nameEn", "ReportComponentName"))
            norm = name.lower().replace(" ", "").replace("_", "")
            value = row.get("Value1", row.get("value1", row.get("value")))
            try:
                value = float(str(value).replace(",", "")) if value not in (None, "") else None
            except (TypeError, ValueError):
                value = None
            if value is None:
                continue
            if result["pe"] is None and ("p/e" in norm or "price/earnings" in norm or "pe(" in norm):
                result["pe"] = value
            elif result["pb"] is None and ("p/b" in norm or "price/book" in norm):
                result["pb"] = value
            elif result["eps"] is None and ("eps" in norm or "earningpershare" in norm or "lãicơbảntrêncổphiếu" in norm):
                result["eps"] = value

        event_payload = _kbs_json(
            f"{KBS_BASE}/stockinfo/event/{symbol}",
            {"l": 1, "p": 1, "s": 100, "eID": 2}
        )
        events = _flatten_kbs_rows(event_payload)
        totals = {2024: 0.0, 2025: 0.0, 2026: 0.0}
        for event in events:
            if not isinstance(event, dict):
                continue
            text_blob = " ".join(str(v) for v in event.values() if isinstance(v, (str, int, float)))
            date_value = next((event.get(k) for k in ("ExDate", "exDate", "EventDate", "eventDate", "Date", "date", "AD") if event.get(k)), None)
            event_date = pd.to_datetime(date_value, errors="coerce", dayfirst=True)
            if pd.isna(event_date) or event_date.normalize() > pd.Timestamp.now().normalize() or event_date.year not in totals:
                continue
            low = text_blob.lower()
            if not any(word in low for word in ("tiền", "cash", "đồng/cp", "vnd/cp", "cổ tức")):
                continue
            # Accept explicit cash amount per share or percentage of par value (10% = 1,000 VND/share).
            amount_match = re.search(r"([\d.,]+)\s*(?:đồng|vnd)\s*/?\s*(?:cổ phiếu|cp|share)", text_blob, re.I)
            percent_match = re.search(r"([\d.,]+)\s*%", text_blob)
            amount = None
            if amount_match:
                amount = float(amount_match.group(1).replace(",", "").replace(".", ""))
            elif percent_match and any(word in low for word in ("tiền", "cash")):
                amount = float(percent_match.group(1).replace(",", ".")) * 100
            if amount and amount > 0:
                paid_value = next((event.get(k) for k in ("PaymentDate", "paymentDate", "PaidDate", "paidDate") if event.get(k)), None)
                paid_date = pd.to_datetime(paid_value, errors="coerce", dayfirst=True) if paid_value else pd.NaT
                if pd.notna(paid_date) and paid_date.normalize() <= pd.Timestamp.now().normalize():
                    totals[int(event_date.year)] += amount
        for year, cash in totals.items():
            if cash > 0:
                result["yearly_cash"][year] = cash
                if current_price and current_price > 0:
                    result["yearly_yields"][year] = cash / float(current_price) * 100
    except Exception:
        pass
    return result

def analyze_long_base(symbol, frame):
    """Screen the latest 63-session accumulation base and label recent breakouts."""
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

    # Evaluate the latest 63 completed sessions as one accumulation base.
    base = data.tail(63)
    high, low = float(base["High"].max()), float(base["Low"].min())
    if low <= 0:
        return None
    base_range = (high / low - 1.0) * 100.0
    if base_range > 20.0:
        return None

    close = data["Close"]
    # Pivot is the highest high of the 63 sessions before the latest session.
    # This keeps today's price from moving the resistance level itself.
    pivot_window = data["High"].iloc[-64:-1]
    if len(pivot_window) < 63:
        return None
    pivot = float(pivot_window.max())
    current_price = float(close.iloc[-1])
    pivot_distance = (pivot / current_price - 1.0) * 100.0 if current_price > 0 else np.nan
    if current_price > pivot:
        pivot_status = "Đã BO"
    elif pivot_distance <= 3.0:
        pivot_status = "Sắp BO"
    else:
        pivot_status = "Chờ BO"

    # A breakout is a closing-price cross above the prior 63-session high
    # during the latest five sessions. Volume is deliberately not a condition.
    prior_63_high = data["High"].shift(1).rolling(63, min_periods=63).max()
    crossed_resistance = (close > prior_63_high) & (close.shift(1) <= prior_63_high.shift(1))
    breakout_5 = bool(crossed_resistance.tail(5).fillna(False).any())

    ma50 = close.rolling(50).mean()
    # Current closing price must be above the current MA50.
    if pd.isna(ma50.iloc[-1]) or float(close.iloc[-1]) <= float(ma50.iloc[-1]):
        return None
    ma50_base = ma50.loc[base.index].dropna()
    if len(ma50_base) < 63 or float(ma50_base.iloc[0]) <= 0:
        return None
    # Measure MA50 direction across the final 21 sessions of the base.
    ma50_recent = ma50_base.tail(21)
    if len(ma50_recent) < 21 or float(ma50_recent.iloc[0]) <= 0:
        return None
    ma50_change = (float(ma50_recent.iloc[-1]) / float(ma50_recent.iloc[0]) - 1.0) * 100.0
    if not 0.0 <= ma50_change <= 3.0:
        return None

    # Average daily traded value over the latest 20 sessions, not a single day.
    turnover = data["Close"] * data["Volume"]
    avg_turnover_20 = float(turnover.tail(20).mean())
    if avg_turnover_20 < 2_000_000_000:
        return None

    market_cap = load_kbs_market_cap(symbol, current_price)
    if market_cap is None or market_cap <= 500:
        return None

    return {
        "Mã": symbol,
        "Ngày dữ liệu": data.index[-1].strftime("%d/%m/%Y"),
        "Giá hiện tại": float(close.iloc[-1]),
        "Vốn hóa (tỷ)": market_cap,
        "Pivot chờ BO": pivot,
        "Cách Pivot (%)": pivot_distance,
        "Trạng thái Pivot": pivot_status,
        "MA50 hiện tại": float(ma50.iloc[-1]),
        "Biên độ nền (%)": base_range,
        "MA50 thay đổi 21 phiên (%)": ma50_change,
        "GTGD TB20 (tỷ)": avg_turnover_20 / 1e9,
        "Breakout 5 phiên": "Có" if breakout_5 else "Không",
        "Số phiên nền": 63,
    }




st.title("🚀 VNS Quant – Long Base")
st.caption("Lọc nền tích lũy 63 phiên: biên độ tối đa 20%, giá trên MA50, MA50 đi ngang/hơi hướng lên trong 21 phiên cuối, GTGD trung bình 20 phiên tối thiểu 2 tỷ đồng/ngày. Đánh dấu riêng breakout trong 5 phiên gần nhất, không yêu cầu vol tăng.")

with st.sidebar:
    st.header("Cài đặt")
    st.caption("Danh sách mã, giá lịch sử và vốn hóa lấy từ KBS công khai; không sử dụng Yahoo Finance hay nguồn dự phòng. Dữ liệu được làm mới khi tải lại trang và theo thời hạn cache.")

UNIVERSE, universe_counts, universe_source = load_market_universe()
if not UNIVERSE:
    st.error("Không lấy được danh sách mã từ KBS. Hệ thống dừng, không thay bằng danh sách mã mẫu.")
    st.warning(f"Chi tiết kết nối KBS: {universe_source}")
    st.caption("Thông tin này giúp phân biệt lỗi HTTP/timeout, lỗi JSON và phản hồi rỗng hoặc sai cấu trúc. Không có nguồn dữ liệu thay thế nào được sử dụng.")
    st.stop()

with st.status(f"Đang tải dữ liệu cho {len(UNIVERSE):,} mã trên HOSE, HNX và UPCoM…", expanded=False) as status:
    price_map, failed, price_stats = load_prices(tuple(UNIVERSE))
    status.update(label=f"Đã tải dữ liệu {len(price_map)}/{len(UNIVERSE)} mã.", state="complete")

latest_dates = [frame.index.max() for frame in price_map.values() if frame is not None and not frame.empty]
latest_date = max(latest_dates) if latest_dates else pd.NaT
st.caption(
    f"Nguồn danh sách: {universe_source} • Phạm vi: HOSE + HNX + UPCoM • HOSE: {universe_counts.get('HOSE', 0)} • HNX: {universe_counts.get('HNX', 0)} • UPCoM: {universe_counts.get('UPCOM', 0)} • "
    f"Tải được: {len(price_map)}/{len(UNIVERSE)} mã • KBS: {price_stats['kbs']} • "
    f"Ngày dữ liệu mới nhất: {latest_date:%d/%m/%Y}" if pd.notna(latest_date) else
    f"Tải được: {len(price_map)}/{len(UNIVERSE)} mã • KBS: {price_stats['kbs']} • Chưa có ngày dữ liệu"
)
m1, m2, m3 = st.columns(3)
m1.metric("Mã có dữ liệu giá", len(price_map))
m2.metric("Thiếu dữ liệu", len(failed))
m3.metric("Tổng mã 3 sàn", len(UNIVERSE))

tab_long_base, tab_value_dividend = st.tabs(["Long Base", "Value + Dividend"])

with tab_long_base:
    st.header("Long Base")
    long_base_records = []
    lb_progress = st.progress(0, text="Đang lọc nền tích lũy…")
    lb_items = list(price_map.items())
    with ThreadPoolExecutor(max_workers=8) as pool:
        lb_futures = {pool.submit(analyze_long_base, symbol, frame): symbol for symbol, frame in lb_items}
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
    if long_base_results.empty:
        st.info("Chưa tìm thấy mã đáp ứng đầy đủ các điều kiện nền tích lũy.")
    else:
        status_order = {"Đã BO": 0, "Sắp BO": 1, "Chờ BO": 2}
        long_base_results["_Thứ tự trạng thái"] = (
            long_base_results["Trạng thái Pivot"].map(status_order).fillna(99)
        )
        long_base_results = long_base_results.sort_values(
            ["_Thứ tự trạng thái", "GTGD TB20 (tỷ)", "Biên độ nền (%)"],
            ascending=[True, False, True]
        ).drop(columns=["_Thứ tự trạng thái"]).reset_index(drop=True)
        st.metric("Số cổ phiếu đạt điều kiện nền", len(long_base_results))
        st.dataframe(long_base_results[[
            "Mã", "Giá hiện tại", "Pivot chờ BO", "Cách Pivot (%)",
            "Trạng thái Pivot", "Breakout 5 phiên", "Vốn hóa (tỷ)", "MA50 hiện tại"
        ]].round(2), use_container_width=True, hide_index=True)
        st.download_button(
            "Tải danh sách cổ phiếu đạt điều kiện nền CSV",
            long_base_results.to_csv(index=False).encode("utf-8-sig"),
            "vns_quant_long_base.csv",
            "text/csv"
        )
        chart_symbols = long_base_results["Mã"].tolist()
        lb_selected = st.selectbox("Xem biểu đồ cổ phiếu đạt điều kiện", chart_symbols, key="long_base_chart_symbol")
        lb_frame = price_map[lb_selected].copy()
        lb_frame["MA50"] = lb_frame["Close"].rolling(50).mean()
        lb_frame = lb_frame.tail(130).copy()
        try:
            import plotly.graph_objects as go
            lb_fig = go.Figure()
            lb_fig.add_trace(go.Candlestick(
                x=lb_frame.index, open=lb_frame["Open"], high=lb_frame["High"],
                low=lb_frame["Low"], close=lb_frame["Close"], name="Giá",
                increasing_line_width=0.5, decreasing_line_width=0.5,
                whiskerwidth=0.3
            ))
            lb_fig.add_trace(go.Scatter(
                x=lb_frame.index, y=lb_frame["MA50"], mode="lines", name="MA50",
                line=dict(width=0.8)
            ))
            pivot_level = float(long_base_results.loc[
                long_base_results["Mã"] == lb_selected, "Pivot chờ BO"
            ].iloc[0])
            lb_fig.add_hline(
                y=pivot_level, line_dash="dash", line_width=1.5,
                line_color="#FFD700",
                annotation_text=f"ĐƯỜNG BO: {pivot_level:,.0f}",
                annotation_position="top left"
            )
            lb_fig.update_layout(
                title=f"{lb_selected} – Nền tích lũy", height=310,
                xaxis_rangeslider_visible=False, hovermode="x unified",
                xaxis=dict(type="date", tickformat="%b\n%Y", dtick="M1"),
                hoverlabel=dict(namelength=-1)
            )
            st.plotly_chart(lb_fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"Không thể vẽ biểu đồ: {exc}")

with tab_value_dividend:
    st.header("Value + Dividend")
    st.caption("Nguồn dữ liệu: KBS công khai (giá, danh sách mã, vốn hóa, chỉ số tài chính và sự kiện cổ tức).")
    f1, f2 = st.columns(2)
    with f1:
        max_pe = st.slider("P/E tối đa", min_value=3.0, max_value=20.0, value=10.0, step=0.5, key="value_max_pe")
    with f2:
        min_yield = st.slider("Tỷ suất cổ tức tối thiểu trong ít nhất một năm (%)", min_value=0.0, max_value=20.0, value=7.0, step=0.5, key="value_min_yield")

    value_records = []
    dividend_symbols = set(load_market_universe()[0])
    value_items = [(symbol, frame) for symbol, frame in price_map.items() if symbol in dividend_symbols and frame is not None and not frame.empty]
    if not dividend_symbols:
        st.error("Không tải được danh sách cổ phiếu có lịch sử cổ tức từ KBS; không chạy bộ lọc để tránh trả kết quả sai.")
    elif not value_items:
        st.warning("Danh sách cổ tức đã tải được nhưng không khớp với dữ liệu giá hiện có.")
    value_progress = st.progress(0, text="Đang lấy dữ liệu định giá và cổ tức từ KBS…")
    with ThreadPoolExecutor(max_workers=6) as pool:
        data_futures = {
            pool.submit(load_kbs_value_data, symbol, float(frame["Close"].iloc[-1])): (symbol, frame)
            for symbol, frame in value_items
        }
        for done, future in enumerate(as_completed(data_futures), start=1):
            symbol, frame = data_futures[future]
            try:
                metrics = future.result()
                current_price = float(frame["Close"].iloc[-1])
                cap = load_kbs_market_cap(symbol, current_price)
                pe, eps, pb = metrics["pe"], metrics["eps"], metrics["pb"]
                yearly_yields = metrics["yearly_yields"]
                if cap is None or cap <= 500:
                    continue
                if pe is None or pe <= 0 or pe > max_pe:
                    continue
                if eps is None or eps <= 3000:
                    continue
                valid_yields = [v for v in yearly_yields.values() if v is not None]
                if not valid_yields or max(valid_yields) < min_yield:
                    continue
                yearly_cash = metrics["yearly_cash"]
                latest_dividend_year = next(
                    (year for year in (2026, 2025, 2024) if yearly_cash[year] is not None),
                    None
                )
                latest_yield = (
                    yearly_yields[latest_dividend_year]
                    if latest_dividend_year is not None else None
                )
                value_records.append({
                    "Mã": symbol, "Giá": current_price,
                    "Cổ tức 2024": (f"{yearly_cash[2024]:,.0f}" if yearly_cash[2024] is not None else "—"),
                    "Cổ tức 2025": (f"{yearly_cash[2025]:,.0f}" if yearly_cash[2025] is not None else "—"),
                    "Cổ tức 2026": (f"{yearly_cash[2026]:,.0f}" if yearly_cash[2026] is not None else "—"),
                    "Tỷ suất cổ tức (%)": latest_yield,
                    "_Tỷ suất 2024": yearly_yields[2024],
                    "_Tỷ suất 2025": yearly_yields[2025],
                    "_Tỷ suất 2026": yearly_yields[2026],
                    "Vốn hóa (tỷ)": cap, "P/E": pe, "P/B": pb, "EPS": eps,
                })
            except Exception:
                pass
            value_progress.progress(done / max(len(data_futures), 1), text=f"Đang xử lý KBS… {done}/{len(data_futures)} mã")
    value_progress.empty()

    value_screen = pd.DataFrame(value_records)
    if not value_screen.empty:
        value_screen["_Cổ tức cao nhất"] = value_screen[
            ["_Tỷ suất 2024", "_Tỷ suất 2025", "_Tỷ suất 2026"]
        ].max(axis=1, skipna=True)
        value_screen = value_screen.sort_values(
            ["_Cổ tức cao nhất", "P/E"], ascending=[False, True]
        ).drop(columns=["_Cổ tức cao nhất"]).reset_index(drop=True)
    st.metric("Số cổ phiếu đạt Value + Dividend", len(value_screen))
    with st.expander("Kiểm tra dữ liệu KBS mẫu: VNM, PAN, PHR"):
        sample_rows = []
        for sample_symbol in ("VNM", "PAN", "PHR"):
            sample_frame = price_map.get(sample_symbol)
            if sample_frame is None or sample_frame.empty:
                continue
            sample_price = float(sample_frame["Close"].iloc[-1])
            sample_data = load_kbs_value_data(sample_symbol, sample_price)
            sample_rows.append({
                "Mã": sample_symbol, "Giá": sample_price,
                "P/E": sample_data["pe"], "P/B": sample_data["pb"], "EPS": sample_data["eps"],
                "Cổ tức 2024 (đ/cp)": sample_data["yearly_cash"][2024],
                "Cổ tức 2025 (đ/cp)": sample_data["yearly_cash"][2025],
                "Cổ tức 2026 (đ/cp)": sample_data["yearly_cash"][2026],
                "Vốn hóa (tỷ)": load_kbs_market_cap(sample_symbol, sample_price)
            })
        if sample_rows:
            st.dataframe(pd.DataFrame(sample_rows).round(2), use_container_width=True, hide_index=True)
        else:
            st.caption("Chưa có dữ liệu giá của VNM, PAN hoặc PHR để đối chiếu.")
    display_columns = ["Mã", "Giá", "Cổ tức 2024", "Cổ tức 2025",
                       "Cổ tức 2026", "Tỷ suất cổ tức (%)", "P/E", "P/B", "EPS", "Vốn hóa (tỷ)"]
    if value_screen.empty:
        st.info("Chưa có mã nào đáp ứng đồng thời các ngưỡng hoặc KBS chưa trả đủ dữ liệu.")
    else:
        st.dataframe(
            value_screen[display_columns].round(2),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Mã": st.column_config.TextColumn(width="small"),
                "Giá": st.column_config.NumberColumn(width="small"),
                "Cổ tức 2024": st.column_config.TextColumn(label="Cổ tức 2024", width="small"),
                "Cổ tức 2025": st.column_config.TextColumn(label="Cổ tức 2025", width="small"),
                "Cổ tức 2026": st.column_config.TextColumn(label="Cổ tức 2026", width="small"),
                "Tỷ suất cổ tức (%)": st.column_config.NumberColumn(label="Tỷ suất cổ tức (%)", width="small", format="%.2f%%"),
                "P/E": st.column_config.NumberColumn(width="small"),
                "P/B": st.column_config.NumberColumn(width="small"),
                "EPS": st.column_config.NumberColumn(width="small"),
                "Vốn hóa (tỷ)": st.column_config.NumberColumn(width="small"),
            }
        )
        st.download_button(
            "Tải danh sách Value + Dividend CSV",
            value_screen.to_csv(index=False).encode("utf-8-sig"),
            "vns_quant_value_dividend.csv", "text/csv", key="value_dividend_csv"
        )

with st.expander("Phương pháp lọc nền tích lũy"):
    st.markdown("""
- Quét cả 3 sàn: HOSE, HNX và UPCoM.
    - Lấy 63 phiên gần nhất làm nền tích lũy; biên độ từ High cao nhất đến Low thấp nhất không quá 20%.
    - Giá đóng cửa hiện tại phải nằm trên MA50.
    - MA50 trong 21 phiên cuối của nền phải đi ngang hoặc hơi hướng lên: mức thay đổi từ 0% đến +3%.
    - Vốn hóa trên 500 tỷ đồng, tính từ số cổ phiếu lưu hành và giá hiện tại do KBS cung cấp.\n    - Giá trị giao dịch trung bình 20 phiên gần nhất (Close × Volume) tối thiểu 2 tỷ đồng/phiên.
    - Đánh dấu breakout nếu giá đóng cửa vượt lên trên đỉnh cao nhất của 63 phiên trước đó trong 5 phiên gần nhất; không yêu cầu khối lượng tăng.
    - Breakout chỉ là cột thông tin tham khảo, không tham gia điều kiện loại cổ phiếu.\n    - Value + Dividend lấy P/E, EPS, P/B và lịch sử cổ tức tiền mặt từ KBS; vốn hóa tính từ số cổ phiếu lưu hành KBS × giá hiện tại. Danh sách cổ phiếu có lịch sử cổ tức được lấy từ trang công khai KBS; phạm vi đã công bố là HOSE và UPCoM, chưa xác nhận độ phủ HNX. Năm không có dữ liệu hiển thị trống, không tự suy diễn.
    """)
