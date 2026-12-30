import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import requests
import unicodedata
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
                    # Yahoo VN prices may be quoted in thousand VND; normalize to VND,
                    # matching the KBS path before calculating traded value.
                    if not frame.empty and frame["Close"].median() < 1000:
                        frame[["Open", "High", "Low", "Close"]] *= 1000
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


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_valuation_metrics(symbol):
    """Load latest P/E and dividend yield from KBS financial ratios; never affects screening."""
    try:
        params = {
            "type": "CSTC", "termtype": 2, "termType": 2, "code": symbol,
            "page": 1, "pageSize": 4, "unit": 1000000000, "languageid": 1,
        }
        response = requests.get(
            KBS_BASE + "/stock/finance-info/" + symbol,
            params=params, headers=KBS_HEADERS, timeout=15
        )
        response.raise_for_status()
        payload = response.json()
        content = payload.get("Content", payload.get("content", {})) if isinstance(payload, dict) else {}
        rows = []

        def collect(node):
            if isinstance(node, dict):
                if any(key in node for key in ("Name", "NameEn", "name", "nameEn")):
                    rows.append(node)
                for value in node.values():
                    if isinstance(value, (dict, list)):
                        collect(value)
            elif isinstance(node, list):
                for item in node:
                    collect(item)
        collect(content)

        def number(value):
            if value is None or value == "":
                return None
            try:
                result = float(str(value).strip().replace(",", ""))
                return result if np.isfinite(result) else None
            except (TypeError, ValueError):
                return None

        pe = dividend_yield = None
        for row in rows:
            label = str(row.get("Name", row.get("name", ""))).strip()
            label_en = str(row.get("NameEn", row.get("nameEn", ""))).strip()
            normalized = unicodedata.normalize("NFKD", (label + " " + label_en).lower())
            normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
            compact = normalized.replace(" ", "").replace("_", "")
            value = next((v for i in range(1, 5)
                          if (v := number(row.get(f"Value{i}"))) is not None), None)
            if value is None:
                continue
            if pe is None and ("p/e" in compact or "price/earnings" in compact or "pe ratio" in normalized):
                pe = value
            if dividend_yield is None and (
                "tysuatcotuc" in compact or "dividendyield" in compact or
                "dividend yield" in normalized or
                ("co tuc" in normalized and ("yield" in normalized or "ty suat" in normalized))
            ):
                dividend_yield = value
        return pe, dividend_yield
    except Exception:
        return None, None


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

    pe, dividend_yield = load_valuation_metrics(symbol)
    return {
        "Mã": symbol,
        "P/E": pe,
        "Tỷ suất cổ tức": (
            f"{(dividend_yield * 100 if abs(dividend_yield) <= 1 else dividend_yield):.2f}%"
            if dividend_yield is not None else ""
        ),
        "Ngày dữ liệu": data.index[-1].strftime("%d/%m/%Y"),
        "Giá hiện tại": float(close.iloc[-1]),
        "MA50 hiện tại": float(ma50.iloc[-1]),
        "Biên độ nền (%)": base_range,
        "MA50 thay đổi 21 phiên (%)": ma50_change,
        "GTGD TB20 (tỷ)": avg_turnover_20 / 1e9,
        "Breakout 5 phiên": "Có" if breakout_5 else "Không",
        "Số phiên nền": 63,
    }



@st.cache_data(ttl=1800, show_spinner=False)
def load_vnindex_close():
    """Load VN-Index from KBS public index candles first, Yahoo Finance as fallback."""
    end_date = pd.Timestamp.now().normalize()
    start_date = end_date - pd.Timedelta(days=900)
    params = {
        "sdate": start_date.strftime("%d-%m-%Y"),
        "edate": end_date.strftime("%d-%m-%Y"),
    }

    # KBS supports historical index candles at /index/VNINDEX/data_day.
    try:
        response = requests.get(
            KBS_BASE + "/index/VNINDEX/data_day",
            params=params, headers=KBS_HEADERS, timeout=25
        )
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("data_day", payload.get("data", [])) if isinstance(payload, dict) else payload
        if rows:
            frame = pd.DataFrame(rows)
            if "t" in frame.columns and "c" in frame.columns:
                frame["Date"] = pd.to_datetime(frame["t"], errors="coerce")
                frame["Close"] = pd.to_numeric(frame["c"], errors="coerce")
                series = frame.dropna(subset=["Date", "Close"]).set_index("Date")["Close"].sort_index()
                if len(series) >= 65:
                    return series
    except Exception:
        pass

    # Fallback to Yahoo Finance if KBS is temporarily unavailable.
    try:
        raw = yf.download(
            "^VNINDEX", period="3y", interval="1d", auto_adjust=True,
            progress=False, threads=False, timeout=30
        )
        if raw is None or raw.empty:
            return pd.Series(dtype=float)
        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" not in raw.columns.get_level_values(0):
                return pd.Series(dtype=float)
            close = raw["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
        else:
            if "Close" not in raw.columns:
                return pd.Series(dtype=float)
            close = raw["Close"]
        close = pd.to_numeric(close, errors="coerce").dropna()
        close.index = pd.to_datetime(close.index).tz_localize(None)
        return close.sort_index()
    except Exception:
        return pd.Series(dtype=float)


def analyze_trend_following(symbol, frame, vnindex_close):
    """Find established uptrends using price/MA alignment, momentum, RS and liquidity."""
    if frame is None or len(frame) < 220 or vnindex_close is None or len(vnindex_close) < 65:
        return None
    data = frame.copy().sort_index()
    for col in ("Close", "Volume"):
        if col not in data.columns:
            return None
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Close", "Volume"])
    if len(data) < 220:
        return None

    close = data["Close"]
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    current_price = float(close.iloc[-1])
    current_ma50 = float(ma50.iloc[-1]) if pd.notna(ma50.iloc[-1]) else np.nan
    current_ma200 = float(ma200.iloc[-1]) if pd.notna(ma200.iloc[-1]) else np.nan
    if not np.isfinite(current_ma50) or not np.isfinite(current_ma200):
        return None
    if not (current_price > current_ma50 > current_ma200):
        return None

    # MA200 must be rising over approximately two trading months (42 sessions).
    if pd.isna(ma200.iloc[-43]) or float(ma200.iloc[-43]) <= 0:
        return None
    ma200_change = (current_ma200 / float(ma200.iloc[-43]) - 1.0) * 100.0
    if ma200_change <= 0:
        return None

    # Require at least +15% price performance over 60 trading sessions.
    if float(close.iloc[-61]) <= 0:
        return None
    return_60 = (current_price / float(close.iloc[-61]) - 1.0) * 100.0
    if return_60 < 15.0:
        return None

    # Stock must outperform VN-Index over the same 60-session window.
    benchmark = vnindex_close.dropna()
    aligned = pd.concat(
        [close.rename("stock"), benchmark.rename("vnindex")],
        axis=1, join="inner"
    ).dropna()
    if len(aligned) < 61:
        return None
    stock_return = (float(aligned["stock"].iloc[-1]) / float(aligned["stock"].iloc[-61]) - 1.0) * 100.0
    index_return = (float(aligned["vnindex"].iloc[-1]) / float(aligned["vnindex"].iloc[-61]) - 1.0) * 100.0
    if stock_return <= index_return:
        return None

    distance_ma50 = (current_price / current_ma50 - 1.0) * 100.0
    if distance_ma50 > 15.0:
        return None

    avg_turnover_20 = float((close * data["Volume"]).tail(20).mean())
    if avg_turnover_20 < 2_000_000_000:
        return None

    pe, dividend_yield = load_valuation_metrics(symbol)
    return {
        "Mã": symbol,
        "P/E": pe,
        "Tỷ suất cổ tức": (
            f"{(dividend_yield * 100 if abs(dividend_yield) <= 1 else dividend_yield):.2f}%"
            if dividend_yield is not None else ""
        ),
        "Ngày dữ liệu": data.index[-1].strftime("%d/%m/%Y"),
        "Giá hiện tại": current_price,
        "MA50": current_ma50,
        "MA200": current_ma200,
        "MA200 tăng 2 tháng (%)": ma200_change,
        "Tăng giá 60 phiên (%)": return_60,
        "VN-Index 60 phiên (%)": index_return,
        "Vượt VN-Index (điểm %)": stock_return - index_return,
        "Cách MA50 (%)": distance_ma50,
        "GTGD TB20 (tỷ)": avg_turnover_20 / 1e9,
    }

st.title("🚀 VNS Quant – Long Base")
st.caption("Lọc nền tích lũy 63 phiên: biên độ tối đa 20%, giá trên MA50, MA50 đi ngang/hơi hướng lên trong 21 phiên cuối, GTGD trung bình 20 phiên tối thiểu 2 tỷ đồng/ngày. Đánh dấu riêng breakout trong 5 phiên gần nhất, không yêu cầu vol tăng.")

with st.sidebar:
    st.header("Cài đặt")
    auto_refresh = st.toggle("Tự tải lại mỗi 30 phút", value=True)
    st.caption("Dữ liệu giá ưu tiên KBS công khai, Yahoo Finance là nguồn dự phòng.")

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

tab_long_base, tab_trend = st.tabs(["Long Base", "Trend Following"])

with tab_long_base:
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
        long_base_results = long_base_results.sort_values(
            ["GTGD TB20 (tỷ)", "Biên độ nền (%)"],
            ascending=[False, True]
        ).reset_index(drop=True)
        st.metric("Số cổ phiếu đạt điều kiện nền", len(long_base_results))
        st.dataframe(long_base_results[[
            "Mã", "P/E", "Tỷ suất cổ tức", "Ngày dữ liệu", "Giá hiện tại", "MA50 hiện tại", "Số phiên nền",
            "Biên độ nền (%)", "MA50 thay đổi 21 phiên (%)",
            "GTGD TB20 (tỷ)", "Breakout 5 phiên"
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
            lb_fig.update_layout(
                title=f"{lb_selected} – Nền tích lũy", height=310,
                xaxis_rangeslider_visible=False, hovermode="x unified",
                xaxis=dict(type="date", tickformat="%b\n%Y", dtick="M1"),
                hoverlabel=dict(namelength=-1)
            )
            st.plotly_chart(lb_fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"Không thể vẽ biểu đồ: {exc}")

with tab_trend:
    st.subheader("Trend Following – Xu hướng tăng")
    st.caption("giá > MA50 > MA200; MA200 tăng trong khoảng 2 tháng; giá tăng ít nhất 15% trong 60 phiên; mạnh hơn VN-Index; cách MA50 không quá 15%; GTGD TB20 tối thiểu 2 tỷ đồng/ngày.")
    vnindex_close = load_vnindex_close()
    if vnindex_close.empty:
        st.warning("Không tải được dữ liệu VN-Index từ Yahoo Finance nên chưa thể xác nhận điều kiện mạnh hơn VN-Index. Bộ lọc Trend Following tạm dừng để tránh trả kết quả thiếu tiêu chí.")
    else:
        trend_records = []
        trend_progress = st.progress(0, text="Đang quét xu hướng tăng…")
        trend_items = list(price_map.items())
        with ThreadPoolExecutor(max_workers=8) as pool:
            trend_futures = {
                pool.submit(analyze_trend_following, symbol, frame, vnindex_close): symbol
                for symbol, frame in trend_items
            }
            for done, future in enumerate(as_completed(trend_futures), start=1):
                try:
                    item = future.result()
                    if item is not None:
                        trend_records.append(item)
                except Exception as exc:
                    st.warning(f"Lỗi phân tích Trend Following {trend_futures[future]}: {exc}")
                trend_progress.progress(done / max(len(trend_items), 1), text=f"Đang kiểm tra xu hướng… {done}/{len(trend_items)} mã")
        trend_progress.empty()

        trend_results = pd.DataFrame(trend_records)
        if trend_results.empty:
            st.info("Chưa tìm thấy mã đáp ứng đầy đủ các điều kiện Trend Following.")
        else:
            trend_results = trend_results.sort_values(
                ["Vượt VN-Index (điểm %)", "Tăng giá 60 phiên (%)"],
                ascending=[False, False]
            ).reset_index(drop=True)
            st.metric("Số cổ phiếu đạt Trend Following", len(trend_results))
            # Keep the VN-Index relative-strength filter internally, but hide its two comparison columns.
            trend_display = trend_results.drop(
                columns=["VN-Index 60 phiên (%)", "Vượt VN-Index (điểm %)"],
                errors="ignore"
            )
            st.dataframe(trend_display, use_container_width=True, hide_index=True)
            st.download_button(
                "Tải danh sách Trend Following CSV",
                trend_display.to_csv(index=False).encode("utf-8-sig"),
                "vns_quant_trend_following.csv",
                "text/csv"
            )
            trend_symbols = trend_results["Mã"].tolist()
            trend_selected = st.selectbox("Xem biểu đồ Trend Following", trend_symbols, key="trend_chart_symbol")
            trend_frame = price_map[trend_selected].copy()
            trend_frame["MA50"] = trend_frame["Close"].rolling(50).mean()
            trend_frame["MA200"] = trend_frame["Close"].rolling(200).mean()
            trend_frame = trend_frame.tail(130).copy()
            try:
                import plotly.graph_objects as go
                trend_fig = go.Figure()
                trend_fig.add_trace(go.Candlestick(
                    x=trend_frame.index, open=trend_frame["Open"], high=trend_frame["High"],
                    low=trend_frame["Low"], close=trend_frame["Close"], name="Giá",
                    increasing_line_width=0.5, decreasing_line_width=0.5,
                    whiskerwidth=0.3
                ))
                trend_fig.add_trace(go.Scatter(
                    x=trend_frame.index, y=trend_frame["MA50"], mode="lines", name="MA50",
                    line=dict(width=0.8)
                ))
                trend_fig.add_trace(go.Scatter(
                    x=trend_frame.index, y=trend_frame["MA200"], mode="lines", name="MA200",
                    line=dict(width=0.8)
                ))
                trend_fig.update_layout(
                    title=f"{trend_selected} – Trend Following", height=310,
                    xaxis_rangeslider_visible=False, hovermode="x unified",
                    xaxis=dict(type="date", tickformat="%b\n%Y", dtick="M1"),
                    hoverlabel=dict(namelength=-1)
                )
                st.plotly_chart(trend_fig, use_container_width=True)
            except Exception as exc:
                st.warning(f"Không thể vẽ biểu đồ: {exc}")

with st.expander("Phương pháp lọc nền tích lũy"):
    st.markdown("""
- Quét cả 3 sàn: HOSE, HNX và UPCoM.
    - Lấy 63 phiên gần nhất làm nền tích lũy; biên độ từ High cao nhất đến Low thấp nhất không quá 20%.
    - Giá đóng cửa hiện tại phải nằm trên MA50.
    - MA50 trong 21 phiên cuối của nền phải đi ngang hoặc hơi hướng lên: mức thay đổi từ 0% đến +3%.
    - Giá trị giao dịch trung bình 20 phiên gần nhất (Close × Volume) tối thiểu 2 tỷ đồng/phiên.
    - Đánh dấu breakout nếu giá đóng cửa vượt lên trên đỉnh cao nhất của 63 phiên trước đó trong 5 phiên gần nhất; không yêu cầu khối lượng tăng.
    - Breakout chỉ là cột thông tin tham khảo, không tham gia điều kiện loại cổ phiếu.
    """)

with st.expander("Phương pháp lọc Trend Following"):
    st.markdown("""
- Giá đóng cửa > MA50 > MA200.
- MA200 tăng so với 42 phiên trước đó (xấp xỉ 2 tháng giao dịch).
- Giá tăng tối thiểu 15% trong 60 phiên gần nhất.
- Mức tăng 60 phiên của cổ phiếu phải cao hơn VN-Index trong cùng giai đoạn.
- Giá hiện tại cách MA50 không quá 15%.
- Giá trị giao dịch trung bình 20 phiên gần nhất tối thiểu 2 tỷ đồng/ngày.
- Điều kiện Trend Following độc lập; không thay đổi bộ lọc Long Base.
    """)
