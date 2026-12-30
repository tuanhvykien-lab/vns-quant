import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import requests
import unicodedata
from io import StringIO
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


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_analystbro_valuation():
    """Fetch the HOSE valuation table published by AnalystBro."""
    url = "https://analystbro.net/markets/HOSE/stocks/valuation"
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "text/html"},
        timeout=30
    )
    response.raise_for_status()
    tables = pd.read_html(StringIO(response.text))
    if not tables:
        raise ValueError("Trang AnalystBro không trả về bảng dữ liệu.")

    def norm(value):
        value = unicodedata.normalize("NFKD", str(value).lower())
        value = "".join(ch for ch in value if not unicodedata.combining(ch))
        return "".join(ch for ch in value if ch.isalnum())

    aliases = {
        "Mã": ("stock", "ticker", "symbol", "ma"),
        "Ngành": ("sector", "industry", "nganh"),
        "Giá": ("price", "gia"),
        "Vốn hóa (tỷ)": ("marketcapvndmillion", "marketcap", "vonhoa"),
        "P/E": ("pe", "peratio"),
        "P/B": ("pb", "pbratio"),
        "P/S": ("ps", "psratio"),
        "Tỷ suất cổ tức (%)": ("dividendyield", "dividendyieldpercent", "tysuatcotuc"),
        "Payout ratio (%)": ("payoutratio", "payoutratiopercent"),
    }

    def to_number(value):
        if pd.isna(value):
            return np.nan
        raw = str(value).strip().replace(",", "").replace("%", "").replace("−", "-")
        if not raw or raw in ("-", "—", "N/A", "n/a"):
            return np.nan
        try:
            return float(raw)
        except ValueError:
            return np.nan

    for table in tables:
        if isinstance(table.columns, pd.MultiIndex):
            table.columns = [
                " ".join(str(part) for part in col if str(part) != "nan").strip()
                for col in table.columns
            ]
        col_lookup = {norm(col): col for col in table.columns}
        selected = {}
        for target, candidates in aliases.items():
            source = next((col_lookup[key] for key in candidates if key in col_lookup), None)
            if source is not None:
                selected[target] = source
        if not all(key in selected for key in ("Mã", "P/E", "P/B", "Tỷ suất cổ tức (%)")):
            continue
        result = pd.DataFrame()
        result["Mã"] = table[selected["Mã"]].astype(str).str.extract(r"([A-Z]{3})", expand=False)
        for target in ("Ngành", "Giá", "Vốn hóa (tỷ)", "P/E", "P/B", "P/S", "Tỷ suất cổ tức (%)", "Payout ratio (%)"):
            if target in selected:
                if target == "Ngành":
                    result[target] = table[selected[target]].astype(str)
                else:
                    result[target] = table[selected[target]].map(to_number)
        result = result.dropna(subset=["Mã"]).drop_duplicates(subset=["Mã"])
        if len(result) >= 100:
            if "Vốn hóa (tỷ)" in result.columns:
                result["Vốn hóa (tỷ)"] = result["Vốn hóa (tỷ)"] / 1000.0
            return result.sort_values("Mã").reset_index(drop=True)
    raise ValueError("Không nhận diện được các cột Mã, P/E, P/B và tỷ suất cổ tức trên AnalystBro.")


@st.cache_data(ttl=30 * 60, show_spinner=False)
def load_analystbro_technical():
    """Fetch HOSE technical table and identify active/recent breakout signals."""
    url = "https://analystbro.net/markets/HOSE/stocks/technical"
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "text/html"},
        timeout=30
    )
    response.raise_for_status()
    tables = pd.read_html(StringIO(response.text))
    if not tables:
        raise ValueError("Trang AnalystBro không trả về bảng kỹ thuật.")

    def norm(value):
        value = unicodedata.normalize("NFKD", str(value).lower())
        value = "".join(ch for ch in value if not unicodedata.combining(ch))
        return "".join(ch for ch in value if ch.isalnum())

    aliases = {
        "Mã": ("stock", "ticker", "symbol", "ma"),
        "Giá": ("closevnd", "close", "price", "gia"),
        "Thay đổi (%)": ("change", "changepercent"),
        "Xu hướng ngày": ("trenddaily", "dailytrend"),
        "Xu hướng tuần": ("trendweekly", "weeklytrend"),
        "Sức mạnh": ("strength",),
        "Thanh khoản": ("liquidity",),
        "Phase": ("phase",),
        "Mốc kỹ thuật": ("keylevel",),
        "Cách điểm breakout": ("closetobreakout",),
        "Hoạt động volume": ("volumeactivity",),
        "Tín hiệu 10 ngày": ("signals10days", "signals"),
        "Mẫu hình": ("chartpatterns", "patterns"),
    }

    for table in tables:
        if isinstance(table.columns, pd.MultiIndex):
            table.columns = [
                " ".join(str(part) for part in col if str(part) != "nan").strip()
                for col in table.columns
            ]
        lookup = {norm(col): col for col in table.columns}
        selected = {}
        for target, candidates in aliases.items():
            source = next((lookup[key] for key in candidates if key in lookup), None)
            if source is not None:
                selected[target] = source
        if not all(key in selected for key in ("Mã", "Phase", "Tín hiệu 10 ngày")):
            continue
        result = pd.DataFrame()
        result["Mã"] = table[selected["Mã"]].astype(str).str.extract(r"([A-Z]{3})", expand=False)
        for target, source in selected.items():
            if target == "Mã":
                continue
            result[target] = table[source].fillna("").astype(str).str.replace(r"\\s+", " ", regex=True).str.strip()
        result = result.dropna(subset=["Mã"]).drop_duplicates(subset=["Mã"])
        if len(result) >= 100:
            signals = result["Tín hiệu 10 ngày"].str.lower()
            recent_breakout = signals.str.contains(r"breakout", regex=True) & signals.str.contains(
                r"(today|hôm nay|1 day ago|2 days ago|3 days ago|4 days ago|5 days ago|1 day|2 days|3 days|4 days|5 days)",
                regex=True
            )
            phase_breakout = result["Phase"].str.strip().str.lower().eq("breakout")
            result["Lý do vào danh sách"] = np.where(
                phase_breakout & recent_breakout, "Phase Breakout + tín hiệu mới",
                np.where(phase_breakout, "Phase Breakout", "Tín hiệu Breakout ≤ 5 phiên")
            )
            result = result[phase_breakout | recent_breakout].copy()
            result["Ưu tiên"] = np.where(phase_breakout & recent_breakout, 0, np.where(phase_breakout, 1, 2))
            return result.sort_values(["Ưu tiên", "Mã"]).drop(columns=["Ưu tiên"]).reset_index(drop=True)
    raise ValueError("Không nhận diện được bảng technical hoặc các cột Phase/Signals trên AnalystBro.")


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
    long_base_results = long_base_results.sort_values(
        ["GTGD TB20 (tỷ)", "Biên độ nền (%)"],
        ascending=[False, True]
    ).reset_index(drop=True)
    st.metric("Số cổ phiếu đạt điều kiện nền", len(long_base_results))
    st.dataframe(long_base_results[[
        "Mã", "P/E", "Tỷ suất cổ tức", "Giá hiện tại", "MA50 hiện tại",
        "Breakout 5 phiên"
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


st.divider()
st.header("Value + Dividend")
st.caption("Bộ lọc độc lập, chỉ dùng dữ liệu định giá HOSE từ AnalystBro; không thay đổi tiêu chí Long Base.")
try:
    with st.spinner("Đang tải bảng định giá HOSE từ AnalystBro…"):
        valuation_table = load_analystbro_valuation()
    st.caption(f"Nguồn: AnalystBro • {len(valuation_table)} mã đọc được • [Mở bảng định giá](https://analystbro.net/markets/HOSE/stocks/valuation)")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        max_pe = st.slider("P/E tối đa", min_value=3.0, max_value=30.0, value=12.0, step=0.5, key="value_max_pe")
    with f2:
        max_pb = st.slider("P/B tối đa", min_value=0.3, max_value=4.0, value=1.5, step=0.1, key="value_max_pb")
    with f3:
        min_yield = st.slider("Cổ tức tối thiểu (%)", min_value=0.0, max_value=15.0, value=5.0, step=0.5, key="value_min_yield")
    with f4:
        max_payout = st.slider("Payout ratio tối đa (%)", min_value=10.0, max_value=150.0, value=80.0, step=5.0, key="value_max_payout")

    value_screen = valuation_table.copy()
    value_screen = value_screen[
        value_screen["P/E"].notna()
        & (value_screen["P/E"] > 0)
        & (value_screen["P/E"] <= max_pe)
        & value_screen["P/B"].notna()
        & (value_screen["P/B"] > 0)
        & (value_screen["P/B"] <= max_pb)
        & value_screen["Tỷ suất cổ tức (%)"].notna()
        & (value_screen["Tỷ suất cổ tức (%)"] >= min_yield)
    ]
    if "Payout ratio (%)" in value_screen.columns:
        value_screen = value_screen[
            value_screen["Payout ratio (%)"].notna()
            & (value_screen["Payout ratio (%)"] >= 0)
            & (value_screen["Payout ratio (%)"] <= max_payout)
        ]
    value_screen = value_screen.sort_values(
        ["Tỷ suất cổ tức (%)", "P/E"], ascending=[False, True]
    ).reset_index(drop=True)
    st.metric("Số cổ phiếu đạt Value + Dividend", len(value_screen))
    display_columns = [
        col for col in ["Mã", "Ngành", "Giá", "Vốn hóa (tỷ)", "P/E", "P/B", "P/S", "Tỷ suất cổ tức (%)", "Payout ratio (%)"]
        if col in value_screen.columns
    ]
    if value_screen.empty:
        st.info("Chưa có mã nào đáp ứng đồng thời các ngưỡng hiện tại. Anh có thể điều chỉnh các thanh lọc phía trên.")
    else:
        st.dataframe(value_screen[display_columns].round(2), use_container_width=True, hide_index=True)
        st.download_button(
            "Tải danh sách Value + Dividend CSV",
            value_screen.to_csv(index=False).encode("utf-8-sig"),
            "vns_quant_value_dividend.csv",
            "text/csv",
            key="value_dividend_csv"
        )
except Exception as exc:
    st.error(f"Chưa tải/đọc được dữ liệu AnalystBro: {exc}")
    st.caption("Long Base vẫn hoạt động độc lập; lỗi nguồn định giá không ảnh hưởng bộ lọc này.")


st.divider()
st.header("AnalystBro Breakout")
st.caption("Lấy trực tiếp trạng thái Phase và tín hiệu Breakout mới trong tối đa 5 phiên gần nhất từ bảng Technical của AnalystBro. Đây là bộ lọc tham khảo độc lập, không thay đổi Long Base hay Value + Dividend.")
try:
    with st.spinner("Đang tải tín hiệu Breakout HOSE từ AnalystBro…"):
        breakout_table = load_analystbro_technical()
    st.caption(f"Nguồn: [AnalystBro – HOSE Technical](https://analystbro.net/markets/HOSE/stocks/technical) • {len(breakout_table)} mã có Phase Breakout hoặc tín hiệu Breakout mới.")
    if breakout_table.empty:
        st.info("Hiện chưa có mã đáp ứng trạng thái/tín hiệu Breakout.")
    else:
        breakout_columns = [
            col for col in [
                "Mã", "Giá", "Thay đổi (%)", "Xu hướng ngày", "Xu hướng tuần",
                "Sức mạnh", "Thanh khoản", "Phase", "Mốc kỹ thuật",
                "Cách điểm breakout", "Hoạt động volume", "Tín hiệu 10 ngày",
                "Mẫu hình", "Lý do vào danh sách"
            ] if col in breakout_table.columns
        ]
        st.metric("Số cổ phiếu Breakout", len(breakout_table))
        st.dataframe(breakout_table[breakout_columns], use_container_width=True, hide_index=True)
        st.download_button(
            "Tải danh sách AnalystBro Breakout CSV",
            breakout_table.to_csv(index=False).encode("utf-8-sig"),
            "vns_quant_analystbro_breakout.csv",
            "text/csv",
            key="analystbro_breakout_csv"
        )
except Exception as exc:
    st.error(f"Chưa tải/đọc được bảng Technical AnalystBro: {exc}")
    st.caption("Bộ lọc Long Base và Value + Dividend vẫn hoạt động độc lập.")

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
