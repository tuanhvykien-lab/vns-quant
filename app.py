import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import requests
import unicodedata
import re
from io import StringIO
from lxml import html as lxml_html
from concurrent.futures import ThreadPoolExecutor, as_completed
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="VNS Quant – Long Base", page_icon="📈", layout="wide")

KBS_BASE = "https://kbbuddywts.kbsec.com.vn/iis-server/investment"
KBS_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "Accept-Language": "vi",
    "x-lang": "vi",
}

@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_market_universe():
    """Load listed stocks from HOSE, HNX and UPCoM using the KBS public master."""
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
            elif "UPCOM" in exchange or "UP CO M" in exchange:
                by_exchange["UPCOM"].add(symbol)
            elif "HNX" in exchange:
                by_exchange["HNX"].add(symbol)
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


@st.cache_data(ttl=1800, max_entries=1, show_spinner=False)
def load_prices(symbols):
    """KBS public daily candles first; Yahoo Finance is a fallback."""
    frames, failed = {}, []
    stats = {"kbs": 0, "yahoo": 0}
    end_date = pd.Timestamp.now().normalize()
    start_date = end_date - pd.Timedelta(days=365)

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
            return frame if len(frame) >= 200 else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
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

    missing = [symbol for symbol in symbols if symbol not in frames]
    for start in range(0, len(missing), 10):
        batch = missing[start:start + 10]
        try:
            raw = yf.download(
                [symbol + ".VN" for symbol in batch], period="1y", interval="1d",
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
                    # Yahoo VN prices may be quoted in thousand VND; normalize to VND,
                    # matching the KBS path before calculating traded value.
                    if not frame.empty and frame["Close"].median() < 1000:
                        frame[["Open", "High", "Low", "Close"]] *= 1000
                    if len(frame) >= 200:
                        frames[symbol] = frame.tail(260).copy()
                        stats["yahoo"] += 1
                    else:
                        failed.append(symbol)
                except Exception:
                    failed.append(symbol)
        except Exception:
            failed.extend(batch)

    return frames, sorted(set(failed)), stats


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_kbs_market_cap(symbol, current_price):
    """KBS market-cap helper retained for the Long Base screen only."""
    try:
        response = requests.get(
            KBS_BASE + "/stockinfo/profile/" + symbol,
            params={"l": 1}, headers=KBS_HEADERS, timeout=20
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            return None
        shares = None
        for key in ("KLCPLH", "outstanding_shares", "OutstandingShares", "totalShares"):
            raw = payload.get(key)
            if raw not in (None, ""):
                try:
                    shares = float(str(raw).replace(",", ""))
                    break
                except (TypeError, ValueError):
                    pass
        if shares is None or shares <= 0 or current_price is None or current_price <= 0:
            return None
        return float(current_price) * shares / 1_000_000_000
    except Exception:
        return None


@st.cache_data(ttl=12 * 60 * 60, max_entries=1, show_spinner=False)
def load_deepsfinance_dividend_symbols():
    """Load the public Deepsfinance cash-dividend coverage list (no account/API key)."""
    url = "https://deepsfinance.com/lich-su-co-tuc"
    try:
        response = requests.get(
            url, headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "vi,en;q=0.9"},
            timeout=25
        )
        response.raise_for_status()
        tree = lxml_html.fromstring(response.content)
        symbols = set()
        for href in tree.xpath("//a/@href"):
            match = re.search(r"/(?:en/)?company/([A-Z0-9]{3})(?:[/?#]|$)", str(href), re.I)
            if match:
                symbols.add(match.group(1).upper())
        if not symbols:
            for table in pd.read_html(StringIO(response.text)):
                for column in table.columns:
                    for value in table[column].astype(str):
                        match = re.match(r"\s*([A-Z0-9]{3})\b", value.upper())
                        if match:
                            symbols.add(match.group(1))
        return sorted(symbols)
    except Exception:
        return []


@st.cache_data(ttl=6 * 60 * 60, max_entries=250, show_spinner=False)
def load_deepsfinance_value_data(symbol, current_price):
    """Read TTM valuation and cash-dividend events from Deepsfinance's public company page."""
    result = {
        "pe": None, "eps": None, "pb": None,
        "yearly_cash": {2024: None, 2025: None, 2026: None},
        "yearly_yields": {2024: None, 2025: None, 2026: None}
    }
    try:
        url = f"https://deepsfinance.com/en/company/{symbol.upper()}"
        response = requests.get(
            url, headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "en,vi;q=0.9"},
            timeout=20
        )
        response.raise_for_status()
        tree = lxml_html.fromstring(response.content)
        page_text = re.sub(r"\s+", " ", tree.text_content()).strip()

        def decimal_match(pattern, integer=False):
            match = re.search(pattern, page_text, flags=re.I)
            if not match:
                return None
            raw = match.group(1).replace(",", "") if integer else match.group(1).replace(",", ".")
            try:
                value = float(raw)
                return value if np.isfinite(value) else None
            except (TypeError, ValueError):
                return None

        result["pe"] = decimal_match(r"\bP/E\s*([0-9]+(?:[.,][0-9]+)?)\s*x")
        result["pb"] = decimal_match(r"\bP/B\s*([0-9]+(?:[.,][0-9]+)?)\s*x")
        result["eps"] = decimal_match(r"EPS\s*\(TTM\)\s*([\d,]+)\s*VND", integer=True)

        cash_events, stock_events = [], []
        try:
            tables = pd.read_html(StringIO(response.text))
        except Exception:
            tables = []
        for table in tables:
            columns = {str(column).strip().lower(): column for column in table.columns}
            ex_col = next((original for lower, original in columns.items() if "ex-date" in lower), None)
            div_col = next((original for lower, original in columns.items() if "dividend" in lower), None)
            paid_col = next((original for lower, original in columns.items() if "paid" in lower), None)
            if ex_col is None or div_col is None:
                continue
            for _, row in table.iterrows():
                event_date = pd.to_datetime(str(row.get(ex_col, "")), errors="coerce")
                if pd.isna(event_date) or event_date.normalize() > pd.Timestamp.now().normalize():
                    continue
                description = str(row.get(div_col, ""))
                cash_match = re.search(r"VND\s*([\d,]+)\s*/\s*share\s*Cash", description, re.I)
                stock_match = re.search(
                    r"([\d.,]+)\s*%\s*(?:Bonus shares|Stock dividend)", description, re.I
                )
                if cash_match:
                    paid_date = pd.to_datetime(str(row.get(paid_col, "")), errors="coerce") if paid_col else pd.NaT
                    # Count only cash dividends already paid; upcoming/unpaid distributions are excluded.
                    if pd.notna(paid_date) and paid_date.normalize() <= pd.Timestamp.now().normalize():
                        cash_events.append((event_date.normalize(), float(cash_match.group(1).replace(",", ""))))
                if stock_match:
                    try:
                        stock_events.append((event_date.normalize(), float(stock_match.group(1).replace(",", "."))))
                    except ValueError:
                        pass

        # Fallback for pages where the dividend table is rendered without standard table markup.
        if not cash_events and not stock_events:
            row_pattern = re.compile(
                r"((?:20\d{2}-\d{2}-\d{2}|[A-Za-z]{3,9}\s+\d{1,2},\s*20\d{2}))"
                r"\s*(?:\(upcoming\))?\s*\|\s*([^|]+)",
                re.I
            )
            for event in row_pattern.finditer(page_text):
                event_date = pd.to_datetime(event.group(1), errors="coerce")
                if pd.isna(event_date) or event_date.normalize() > pd.Timestamp.now().normalize():
                    continue
                description = event.group(2)
                cash_match = re.search(r"VND\s*([\d,]+)\s*/\s*share\s*Cash", description, re.I)
                stock_match = re.search(
                    r"([\d.,]+)\s*%\s*(?:Bonus shares|Stock dividend)", description, re.I
                )
                if cash_match:
                    cash_events.append((event_date.normalize(), float(cash_match.group(1).replace(",", ""))))
                if stock_match:
                    try:
                        stock_events.append((event_date.normalize(), float(stock_match.group(1).replace(",", "."))))
                    except ValueError:
                        pass

        totals = {2024: 0.0, 2025: 0.0, 2026: 0.0}
        for cash_date, cash_per_share in cash_events:
            year = int(cash_date.year)
            if year not in totals:
                continue
            # Convert older-share dividend amounts to today's share count after later bonus/stock issues.
            adjustment = 1.0
            for stock_date, ratio_percent in stock_events:
                if stock_date >= cash_date and ratio_percent > 0:
                    adjustment *= 1.0 + ratio_percent / 100.0
            totals[year] += cash_per_share / adjustment

        for year, cash_per_share in totals.items():
            if cash_per_share > 0:
                result["yearly_cash"][year] = cash_per_share
                if current_price and current_price > 0:
                    result["yearly_yields"][year] = cash_per_share / float(current_price) * 100.0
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
    if avg_turnover_20 < 1_000_000_000:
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
st.caption("Lọc nền tích lũy 63 phiên: biên độ tối đa 20%, giá trên MA50, MA50 đi ngang/hơi hướng lên trong 21 phiên cuối, GTGD trung bình 20 phiên tối thiểu 1 tỷ đồng/ngày. Đánh dấu riêng breakout trong 5 phiên gần nhất, không yêu cầu vol tăng.")

with st.sidebar:
    st.header("Cài đặt")
    auto_refresh = st.toggle("Tự tải lại mỗi 30 phút", value=True)
    st.caption("Dữ liệu giá chỉ lấy trong 1 năm gần nhất; ưu tiên KBS công khai, Yahoo Finance là nguồn dự phòng.")

if auto_refresh:
    st_autorefresh(interval=30 * 60 * 1000, key="long_base_refresh")

UNIVERSE, universe_counts, universe_source = load_market_universe()
# VJC is a confirmed HOSE listing; include it even if the public master endpoint omits a row.
UNIVERSE = sorted(set(UNIVERSE) | {"VJC"})
if not UNIVERSE:
    st.error("Không lấy được danh sách mã từ KBS. Hệ thống dừng, không thay bằng danh sách mã mẫu.")
    st.stop()

with st.status(f"Đang tải dữ liệu cho {len(UNIVERSE):,} mã trên HOSE, HNX và UPCoM…", expanded=False) as status:
    price_map, failed, price_stats = load_prices(tuple(UNIVERSE))
    status.update(label=f"Đã tải dữ liệu {len(price_map)}/{len(UNIVERSE)} mã.", state="complete")

latest_dates = [frame.index.max() for frame in price_map.values() if frame is not None and not frame.empty]
latest_date = max(latest_dates) if latest_dates else pd.NaT
st.caption(
    f"Nguồn danh sách: {universe_source} • Phạm vi: HOSE + HNX + UPCoM • HOSE: {universe_counts.get('HOSE', 0)} • HNX: {universe_counts.get('HNX', 0)} • UPCoM: {universe_counts.get('UPCOM', 0)} • "
    f"Tải được: {len(price_map)}/{len(UNIVERSE)} mã • KBS: {price_stats['kbs']} • "
    f"Yahoo: {price_stats['yahoo']} • Dữ liệu mới nhất: "
    f"{latest_date:%d/%m/%Y}" if pd.notna(latest_date) else "Chưa có ngày dữ liệu"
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
        lb_frame["MA200"] = lb_frame["Close"].rolling(200).mean()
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
            lb_fig.add_trace(go.Scatter(
                x=lb_frame.index, y=lb_frame["MA200"], mode="lines", name="MA200",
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
    st.caption("Nguồn: Deepsfinance (P/E, P/B, EPS và lịch sử cổ tức tiền mặt); vốn hóa tính từ giá hiện tại × số cổ phiếu lưu hành KBS. Deepsfinance công bố phạm vi HOSE và UPCoM; HNX chưa có độ phủ được xác nhận. Tỷ suất từng năm tính theo ngày giao dịch không hưởng quyền, đã quy đổi cổ tức về số cổ phiếu hiện tại. Nguồn: https://deepsfinance.com/en/nguon-du-lieu")
    f1, f2 = st.columns(2)
    with f1:
        max_pe = st.slider("P/E tối đa", min_value=3.0, max_value=20.0, value=10.0, step=0.5, key="value_max_pe")
    with f2:
        min_yield = st.slider("Tỷ suất cổ tức tối thiểu trong ít nhất một năm (%)", min_value=0.0, max_value=20.0, value=7.0, step=0.5, key="value_min_yield")

    value_records = []
    dividend_symbols = set(load_deepsfinance_dividend_symbols())
    value_items = [(symbol, frame) for symbol, frame in price_map.items() if symbol in dividend_symbols and frame is not None and not frame.empty]
    if not dividend_symbols:
        st.error("Không tải được danh sách cổ phiếu có lịch sử cổ tức từ Deepsfinance; không chạy bộ lọc để tránh trả kết quả sai.")
    elif not value_items:
        st.warning("Danh sách cổ tức đã tải được nhưng không khớp với dữ liệu giá hiện có.")
    value_progress = st.progress(0, text="Đang lấy dữ liệu định giá và cổ tức từ Deepsfinance…")
    with ThreadPoolExecutor(max_workers=6) as pool:
        data_futures = {
            pool.submit(load_deepsfinance_value_data, symbol, float(frame["Close"].iloc[-1])): (symbol, frame)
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
            value_progress.progress(done / max(len(data_futures), 1), text=f"Đang xử lý Deepsfinance… {done}/{len(data_futures)} mã")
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
    with st.expander("Kiểm tra nguồn dữ liệu mẫu: VNM, PAN, PHR"):
        sample_rows = []
        for sample_symbol in ("VNM", "PAN", "PHR"):
            sample_frame = price_map.get(sample_symbol)
            if sample_frame is None or sample_frame.empty:
                continue
            sample_price = float(sample_frame["Close"].iloc[-1])
            sample_data = load_deepsfinance_value_data(sample_symbol, sample_price)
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
        st.info("Chưa có mã nào đáp ứng đồng thời các ngưỡng hoặc Deepsfinance/KBS chưa trả đủ dữ liệu.")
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
    - Vốn hóa trên 500 tỷ đồng, tính từ số cổ phiếu lưu hành và giá hiện tại do KBS cung cấp.\n    - Giá trị giao dịch trung bình 20 phiên gần nhất (Close × Volume) tối thiểu 1 tỷ đồng/phiên.
    - Đánh dấu breakout nếu giá đóng cửa vượt lên trên đỉnh cao nhất của 63 phiên trước đó trong 5 phiên gần nhất; không yêu cầu khối lượng tăng.
    - Breakout chỉ là cột thông tin tham khảo, không tham gia điều kiện loại cổ phiếu.\n    - Value + Dividend lấy P/E, EPS, P/B và lịch sử cổ tức tiền mặt từ Deepsfinance; vốn hóa tính từ số cổ phiếu lưu hành KBS × giá hiện tại. Danh sách cổ phiếu có lịch sử cổ tức được lấy từ trang công khai Deepsfinance; phạm vi đã công bố là HOSE và UPCoM, chưa xác nhận độ phủ HNX. Năm không có dữ liệu hiển thị trống, không tự suy diễn.
    """)
