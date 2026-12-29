import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="VNS Quant – Long Base Breakout", page_icon="📈", layout="wide")

KBS_BASE = "https://kbbuddywts.kbsec.com.vn/iis-server/investment"
KBS_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "Accept-Language": "vi",
    "x-lang": "vi",
}

@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_market_universe():
    """Load HOSE-listed stocks only from the KBS public master."""
    boards = ("HOSE",)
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
            # Ignore non-HOSE symbols; this app intentionally scans HOSE only.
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


def analyze_long_base_breakout(symbol, frame):
    """Find 3-month accumulation bases and recent high-volume breakouts."""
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
    turnover = close * volume
    n = len(data)

    def base_quality(start, end):
        # The end index is exclusive; breakout day is never part of the base.
        if end - start != 63:
            return None
        bh = float(high.iloc[start:end].max())
        bl = float(low.iloc[start:end].min())
        if bl <= 0:
            return None
        base_range = (bh / bl - 1.0) * 100.0
        if base_range > 25.0:
            return None

        m50 = ma50.iloc[start:end].dropna()
        if len(m50) < 40:
            return None

        # MA50 must be sideways with a slight upward bias over the final 21 sessions.
        slope_start = max(start, end - 21)
        slope_ma50 = ma50.iloc[slope_start:end].dropna()
        if len(slope_ma50) < 2 or slope_ma50.iloc[0] <= 0:
            return None
        ma50_change_21 = (float(slope_ma50.iloc[-1]) / float(slope_ma50.iloc[0]) - 1.0) * 100.0
        if ma50_change_21 < 0.0 or ma50_change_21 > 3.0:
            return None

        # Volume should dry up toward the end of the base.
        first_vol = float(volume.iloc[start:min(start + 20, end)].mean())
        last_vol = float(volume.iloc[max(start, end - 20):end].mean())
        if first_vol <= 0 or last_vol > first_vol:
            return None
        return {
            "base_high": bh, "base_low": bl, "base_range": base_range,
            "volume_dryup": (1.0 - last_vol / first_vol) * 100.0,
        }

    # Search most recent 5 completed daily bars for a breakout.
    breakout_matches = []
    for idx in range(max(126, n - 5), n):
        for length in (63,):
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
            avg_turnover_20 = float(turnover.iloc[max(0, idx - 20):idx].mean())
            candle_range = float(high.iloc[idx] - low.iloc[idx])
            close_position = ((close_now - float(low.iloc[idx])) / candle_range) if candle_range > 0 else 0.0
            # A stock that has crossed resistance must not disappear from both
            # buckets while it is between the waiting and fully-confirmed thresholds.
            crossed_resistance = (
                close_now > resistance and close_prev <= resistance
                and close_now > float(ma50.iloc[idx])
                and avg_turnover_20 >= 2_000_000_000
                and close_position >= 0.70
                and float(close.iloc[-1]) > resistance
            )
            if crossed_resistance:
                confirmed = close_now > resistance * 1.01 and vol_ratio >= 1.5
                breakout_matches.append({
                    **quality, "Mã": symbol,
                    "Trạng thái": "Mới breakout" if confirmed else "Vừa vượt kháng cự – chờ xác nhận",
                    "Ngày breakout": data.index[idx].strftime("%d/%m/%Y"),
                    "Số phiên từ breakout": n - 1 - idx,
                    "Số phiên nền": length, "Kháng cự nền": resistance,
                    "Giá hiện tại": float(close.iloc[-1]),
                    "Biên độ nền (%)": quality["base_range"],
                    "KL breakout / TB20": vol_ratio,
                    "GTGD TB20 (tỷ)": avg_turnover_20 / 1e9,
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
        # Apply the same minimum liquidity rule to waiting bases, not only breakout stocks.
        # Use the latest 20 completed sessions; turnover is close (VND) * volume (shares).
        latest_avg_turnover_20 = float(turnover.iloc[max(0, n - 20):n].mean())
        if 0 <= distance <= 5.0 and latest_avg_turnover_20 >= 2_000_000_000:
            return {
                **quality, "Mã": symbol, "Trạng thái": "Nền tốt, chờ breakout",
                "Ngày breakout": "—", "Số phiên từ breakout": np.nan,
                "Số phiên nền": length, "Kháng cự nền": resistance,
                "Giá hiện tại": current, "Biên độ nền (%)": quality["base_range"],
                "KL breakout / TB20": np.nan,
                "GTGD TB20 (tỷ)": latest_avg_turnover_20 / 1e9,
            }
    return None
st.title("🚀 VNS Quant – Long Base Breakout")
st.caption("Bộ lọc duy nhất: nền tích lũy khoảng 3 tháng (63 phiên), MA50 đi ngang hơi hướng lên, khối lượng cạn dần; breakout trong 5 phiên gần nhất với khối lượng lớn.")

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

with st.status(f"Đang tải dữ liệu cho {len(UNIVERSE):,} mã HOSE…", expanded=False) as status:
    price_map, failed, price_stats = load_prices(tuple(UNIVERSE))
    status.update(label=f"Đã tải dữ liệu {len(price_map)}/{len(UNIVERSE)} mã.", state="complete")

latest_dates = [frame.index.max() for frame in price_map.values() if frame is not None and not frame.empty]
latest_date = max(latest_dates) if latest_dates else pd.NaT
st.caption(
    f"Nguồn danh sách: {universe_source} • Phạm vi: HOSE • HOSE: {universe_counts.get('HOSE', 0)} • "
    f"Tải được: {len(price_map)}/{len(UNIVERSE)} mã • KBS: {price_stats['kbs']} • "
    f"Yahoo: {price_stats['yahoo']} • Dữ liệu mới nhất: "
    f"{latest_date:%d/%m/%Y}" if pd.notna(latest_date) else "Chưa có ngày dữ liệu"
)
m1, m2, m3 = st.columns(3)
m1.metric("Mã có dữ liệu giá", len(price_map))
m2.metric("Thiếu dữ liệu", len(failed))
m3.metric("Tổng mã HOSE", len(UNIVERSE))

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

# Explicit VJC diagnostics: show the exact gate that prevents it from appearing.
if "VJC" in price_map:
    v = price_map["VJC"].copy().sort_index()
    vdiag = []
    if len(v) >= 150:
        vh, vl, vc, vv = (pd.to_numeric(v[c], errors="coerce") for c in ("High", "Low", "Close", "Volume"))
        vm50 = vc.rolling(50).mean()
        vt = vc * vv
        vn = len(v)
        for vi in range(max(126, vn - 5), vn):
            vs, ve = vi - 63, vi
            if vs < 0:
                continue
            bh, bl = float(vh.iloc[vs:ve].max()), float(vl.iloc[vs:ve].min())
            brange = (bh / bl - 1) * 100 if bl > 0 else np.nan
            slope = vm50.iloc[max(vs, ve - 21):ve].dropna()
            ma_change = ((float(slope.iloc[-1]) / float(slope.iloc[0]) - 1) * 100
                         if len(slope) >= 2 and float(slope.iloc[0]) > 0 else np.nan)
            firstv = float(vv.iloc[vs:min(vs + 20, ve)].mean())
            lastv = float(vv.iloc[max(vs, ve - 20):ve].mean())
            avgturn = float(vt.iloc[max(0, vi - 20):vi].mean())
            volavg = float(vv.iloc[max(0, vi - 20):vi].mean())
            volratio = float(vv.iloc[vi]) / volavg if volavg > 0 else np.nan
            candle = float(vh.iloc[vi] - vl.iloc[vi])
            cpos = (float(vc.iloc[vi]) - float(vl.iloc[vi])) / candle if candle > 0 else np.nan
            tests = {
                "Nền 63 phiên": ve - vs == 63,
                "Biên độ nền ≤25%": brange <= 25,
                "MA50 21 phiên: 0% đến +3%": 0 <= ma_change <= 3,
                "Khối lượng cạn dần": firstv > 0 and lastv <= firstv,
                "Giá đóng cửa > MA50": float(vc.iloc[vi]) > float(vm50.iloc[vi]),
                "GTGD TB20 trước breakout ≥2 tỷ": avgturn >= 2_000_000_000,
                "Nến đóng ở 30% phía trên": cpos >= .70,
                "Đóng cửa vượt kháng cự": float(vc.iloc[vi]) > bh,
                "Giữ trên kháng cự đến hiện tại": float(vc.iloc[-1]) > bh,
            }
            vdiag.append({
                "Ngày kiểm tra": v.index[vi].strftime("%d/%m/%Y"),
                "Kháng cự nền": bh, "Đóng cửa": float(vc.iloc[vi]),
                "Biên độ nền (%)": brange, "MA50 đổi 21 phiên (%)": ma_change,
                "GTGD TB20 (tỷ)": avgturn / 1e9, "KL / TB20": volratio,
                "Vị trí đóng cửa nến": cpos,
                "Điều kiện chưa đạt": ", ".join(k for k, ok in tests.items() if not ok) or "Đạt các điều kiện nền/cơ bản",
            })
    with st.expander("Chẩn đoán riêng VJC – điều kiện nào đang loại mã? ", expanded=True):
        if vdiag:
            st.dataframe(pd.DataFrame(vdiag).tail(5), use_container_width=True, hide_index=True)
        else:
            st.warning("Có mã VJC trong danh sách nhưng dữ liệu giá không đủ 150 phiên.")
elif "VJC" not in price_map:
    with st.expander("Chẩn đoán riêng VJC – điều kiện nào đang loại mã?", expanded=True):
        st.error("Không tải được dữ liệu giá VJC từ cả nguồn KBS lẫn Yahoo; lỗi nằm ở khâu dữ liệu, chưa phải bộ lọc.")

if not long_base_results.empty:
    long_base_results["_priority"] = long_base_results["Trạng thái"].map(
        {"Mới breakout": 0, "Vừa vượt kháng cự – chờ xác nhận": 1, "Nền tốt, chờ breakout": 2}
    )
    long_base_results = long_base_results.sort_values(
        ["_priority", "KL breakout / TB20", "Biên độ nền (%)"],
        ascending=[True, False, True], na_position="last"
    ).drop(columns="_priority").reset_index(drop=True)

if long_base_results.empty:
    st.info("Chưa tìm thấy mã đáp ứng đầy đủ cấu trúc nền tích lũy và điều kiện breakout.")
else:
    breakout_only = long_base_results[long_base_results["Trạng thái"] == "Mới breakout"]
    pending_only = long_base_results[long_base_results["Trạng thái"] == "Vừa vượt kháng cự – chờ xác nhận"]
    waiting_only = long_base_results[long_base_results["Trạng thái"] == "Nền tốt, chờ breakout"]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Breakout xác nhận", len(breakout_only))
    b2.metric("Vượt kháng cự, chờ xác nhận", len(pending_only))
    b3.metric("Chờ breakout", len(waiting_only))
    b4.metric("Tổng ứng viên", len(long_base_results))
    st.dataframe(long_base_results[[
        "Mã", "Trạng thái", "Số phiên nền", "Ngày breakout",
        "Số phiên từ breakout", "Giá hiện tại", "Kháng cự nền",
        "Biên độ nền (%)", "KL breakout / TB20", "GTGD TB20 (tỷ)"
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
    lb_frame["MA50"] = lb_frame["Close"].rolling(50).mean()
    lb_frame["MA200"] = lb_frame["Close"].rolling(200).mean()
    try:
        import plotly.graph_objects as go
        lb_fig = go.Figure()
        lb_fig.add_trace(go.Candlestick(
            x=lb_frame.index, open=lb_frame["Open"], high=lb_frame["High"],
            low=lb_frame["Low"], close=lb_frame["Close"], name="Giá"
        ))
        for column in ("MA50", "MA200"):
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
    - Chỉ kiểm tra nền dài 63 phiên (khoảng 3 tháng); biên độ High cao nhất / Low thấp nhất không quá 25%.
    - Chỉ xét xu hướng MA50: trong 21 phiên cuối nền, MA50 phải đi ngang hoặc hơi hướng lên (thay đổi từ 0% đến tối đa 3%); không áp điều kiện biên độ MA50 trong toàn bộ nền.
    - Khối lượng trung bình 20 phiên cuối nền không cao hơn 20 phiên đầu nền (dấu hiệu cạn cung).
    - Breakout: giá đóng cửa vượt kháng cự nền ít nhất 1%, phiên trước chưa vượt; giá vẫn giữ trên kháng cự.
    - Thanh khoản bắt buộc cho cả mã chờ breakout và mã đã breakout: GTGD trung bình 20 phiên gần nhất (close × volume) tối thiểu 2 tỷ đồng/phiên. Với mã đã breakout, tính 20 phiên trước ngày breakout; với mã chờ, tính 20 phiên gần nhất.
    - Khối lượng phiên breakout ít nhất 1,5 lần trung bình 20 phiên trước đó.
    - Giá đóng cửa nằm trong 30% phía trên biên độ nến breakout.
    - Tìm breakout trong 5 phiên gần nhất; nền chưa breakout được đưa vào nhóm chờ nếu giá cách kháng cự tối đa 5%.
    - Đây là bộ lọc kỹ thuật, cần kiểm tra biểu đồ từng mã trước khi ra quyết định.
    """)

