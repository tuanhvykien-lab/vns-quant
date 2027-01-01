import re
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="VNS Quant – Market Status", page_icon="📊", layout="wide")

BOARDS = {
    "HOSE": "https://analystbro.net/markets/HOSE/stocks/technical",
    "HNX": "https://analystbro.net/markets/HNX/stocks/technical",
}
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "vi,en-US;q=0.8,en;q=0.7",
}
COLUMN_MAP = {
    "Stock": "Mã",
    "Close (VND)": "Giá đóng cửa",
    "Close (VND )": "Giá đóng cửa",
    "Change": "Thay đổi",
    "Trend (daily)": "Xu hướng ngày",
    "Trend (weekly)": "Xu hướng tuần",
    "Strength": "Sức mạnh",
    "Liquidity": "Thanh khoản",
    "Phase": "Trạng thái AnalystBro",
    "Key level": "Vùng giá quan trọng",
    "Close to breakout": "Gần điểm breakout",
    "Volume activity": "Hoạt động khối lượng",
    "Signals (10 days)": "Tín hiệu 10 phiên",
    "Chart patterns": "Mô hình giá",
}

def clean_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()

def classify_row(row):
    phase = clean_text(row.get("Trạng thái AnalystBro", "")).lower()
    daily = clean_text(row.get("Xu hướng ngày", "")).lower()
    if phase == "breakout":
        return "Breakout"
    if phase == "uptrend" or daily == "up":
        return "Uptrend"
    return ""

@st.cache_data(ttl=15 * 60, show_spinner=False)
def load_board(board: str):
    response = requests.get(BOARDS[board], headers=HEADERS, timeout=30)
    response.raise_for_status()
    html = response.text
    tables = pd.read_html(StringIO(html))
    frame = None
    for candidate in tables:
        cols = [str(c).strip() for c in candidate.columns]
        if "Stock" in cols and ("Phase" in cols or "Trend (daily)" in cols):
            frame = candidate.copy()
            break
    if frame is None:
        raise ValueError("Không tìm thấy bảng cổ phiếu kỹ thuật trên trang.")
    frame.columns = [str(c).strip() for c in frame.columns]
    frame = frame.rename(columns=COLUMN_MAP)
    if "Mã" not in frame.columns or "Giá đóng cửa" not in frame.columns:
        raise ValueError("Bảng thiếu cột mã hoặc giá đóng cửa.")
    frame["Mã"] = frame["Mã"].astype(str).str.strip().str.upper()
    frame = frame[frame["Mã"].str.fullmatch(r"[A-Z]{3}", na=False)].copy()
    frame["Giá đóng cửa"] = pd.to_numeric(
        frame["Giá đóng cửa"].astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )
    frame["Sàn"] = board
    frame["Nhóm"] = frame.apply(classify_row, axis=1)
    date_match = re.search(r"Data as of ([^<\\n]+)", html, flags=re.I)
    data_date = date_match.group(1).strip() if date_match else "Theo trang AnalystBro"
    return frame.reset_index(drop=True), data_date

def main():
    st.title("📊 VNS Quant – Long Base")
    st.caption("Bộ lọc Long Base độc lập, dùng lịch sử giá VNDirect và VPS dự phòng.")
    render_kbs_long_base()



# -------------------- LONG BASE SCANNER (KBS - ĐỘC LẬP) --------------------
KBS_BASE = "https://kbbuddywts.kbsec.com.vn/iis-server/investment"

@st.cache_data(ttl=30 * 60, show_spinner=False)
def kbs_get_symbols():
    url = f"{KBS_BASE}/stock/search/data"
    r = requests.get(url, headers={**HEADERS, "Accept": "application/json", "x-lang": "vi"}, timeout=25)
    r.raise_for_status()
    payload = r.json()
    if isinstance(payload, dict):
        payload = payload.get("data", payload.get("stocks", []))
    if not isinstance(payload, list) or not payload:
        raise ValueError("KBS không trả về danh sách mã hợp lệ.")
    rows = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol", item.get("SB", ""))).strip().upper()
        exchange = str(item.get("exchange", item.get("EX", ""))).strip().upper()
        kind = str(item.get("type", "stock")).strip().lower()
        if re.fullmatch(r"[A-Z]{3}", symbol) and exchange in ("HOSE", "HNX", "UPCOM") and kind in ("stock", "equity", ""):
            rows.append({"Mã": symbol, "Sàn": exchange})
    out = pd.DataFrame(rows).drop_duplicates("Mã")
    if out.empty:
        raise ValueError("Danh sách KBS không có cổ phiếu HOSE/HNX.")
    return out.reset_index(drop=True)

@st.cache_data(ttl=30 * 60, show_spinner=False)
def kbs_history(symbol: str, start_date: str, end_date: str):
    # VNDirect dChart là nguồn chính; VPS là nguồn dự phòng. Cả hai không cần đăng nhập.
    from datetime import datetime, timezone
    from_zone = datetime.strptime(start_date, "%d-%m-%Y").replace(hour=0, minute=0, tzinfo=timezone.utc)
    to_zone = datetime.strptime(end_date, "%d-%m-%Y").replace(hour=23, minute=59, tzinfo=timezone.utc)
    start_ts, end_ts = int(from_zone.timestamp()), int(to_zone.timestamp())
    providers = [
        (
            "VNDirect",
            "https://dchart-api.vndirect.com.vn/dchart/history",
            {"symbol": symbol, "resolution": "D", "from": start_ts, "to": end_ts},
            1000.0,
        ),
        (
            "VPS",
            "https://histdatafeed.vps.com.vn/tradingview/history",
            {"symbol": symbol, "resolution": "D", "from": start_ts, "to": end_ts},
            1.0,
        ),
    ]
    errors = []
    for provider, url, params, price_scale in providers:
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=20)
            response.raise_for_status()
            payload = response.json()
            if payload.get("s") != "ok" or not payload.get("t"):
                errors.append(f"{provider}: không có dữ liệu")
                continue
            n = min(len(payload.get(k, [])) for k in ("t", "o", "h", "l", "c", "v"))
            if n == 0:
                errors.append(f"{provider}: dữ liệu rỗng")
                continue
            df = pd.DataFrame({
                "Ngày": pd.to_datetime(payload["t"][:n], unit="s", utc=True).tz_convert(None),
                "Mở cửa": pd.to_numeric(payload["o"][:n], errors="coerce") * price_scale,
                "Cao": pd.to_numeric(payload["h"][:n], errors="coerce") * price_scale,
                "Thấp": pd.to_numeric(payload["l"][:n], errors="coerce") * price_scale,
                "Đóng cửa": pd.to_numeric(payload["c"][:n], errors="coerce") * price_scale,
                "Khối lượng": pd.to_numeric(payload["v"][:n], errors="coerce"),
            })
            df = df.dropna(subset=["Ngày", "Cao", "Thấp", "Đóng cửa", "Khối lượng"])
            if not df.empty:
                return df.sort_values("Ngày").drop_duplicates("Ngày").reset_index(drop=True)
            errors.append(f"{provider}: không có hàng hợp lệ")
        except Exception as exc:
            errors.append(f"{provider}: {type(exc).__name__}")
    raise ValueError("Không lấy được lịch sử giá từ VNDirect/VPS (" + "; ".join(errors) + ")")

def evaluate_long_base(symbol: str, exchange: str, hist: pd.DataFrame):
    if hist is None or len(hist) < 220:
        return None
    d = hist.copy().reset_index(drop=True)
    close = d["Đóng cửa"]
    value5 = (close * d["Khối lượng"]).tail(5).mean()
    if pd.isna(value5) or value5 < 1_000_000_000:
        return None

    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    if pd.isna(ma50.iloc[-1]) or close.iloc[-1] <= ma50.iloc[-1]:
        return None
    if pd.isna(ma200.iloc[-1]) or ma50.iloc[-1] <= ma200.iloc[-1]:
        return None
    if pd.isna(ma50.iloc[-1]) or pd.isna(ma50.iloc[-21]) or ma50.iloc[-21] <= 0:
        return None
    ma50_slope = (ma50.iloc[-1] / ma50.iloc[-21] - 1) * 100
    if not (ma50_slope >= 0.0):
        return None

    # Đã BO: đóng cửa vượt đỉnh của một nền hợp lệ trong 12 phiên gần nhất.
    breakout = None
    for idx in range(max(120, len(d) - 10), len(d)):
        candidates = []
        for base_len in range(25, 26):
            base = d.iloc[idx - base_len:idx]
            if len(base) != base_len:
                continue
            base_low, base_high = base["Thấp"].min(), base["Cao"].max()
            if pd.isna(base_low) or base_low <= 0:
                continue
            width = (base_high / base_low - 1) * 100
            if 5 <= width <= 15 and close.iloc[idx] > base_high:
                candidates.append((width, base_high, base_len))
        if candidates:
            breakout = (idx, min(candidates, key=lambda x: x[0]))
            break

    # Chỉ giữ trạng thái Đã BO nếu giá hiện tại vẫn cao hơn Pivot.
    if breakout and float(close.iloc[-1]) <= float(breakout[1][1]):
        breakout = None

    if breakout:
        idx, (base_range, base_high, base_len) = breakout
        status = "Đã BO"
        breakout_date = d.loc[idx, "Ngày"].strftime("%d/%m/%Y")
        distance = (float(close.iloc[-1]) / float(base_high) - 1) * 100

    if not breakout:
        # Chờ BO: giá nằm trong vùng 0–5% dưới đỉnh nền, chưa vượt đỉnh.
        idx = len(d) - 1
        candidates = []
        for base_len in range(25, 26):
            base = d.iloc[idx - base_len - 5:idx - 5]
            if len(base) != base_len:
                continue
            base_low, base_high = base["Thấp"].min(), base["Cao"].max()
            if pd.isna(base_low) or base_low <= 0:
                continue
            width = (base_high / base_low - 1) * 100
            gap = (float(close.iloc[-1]) / float(base_high) - 1) * 100
            if 5 <= width <= 15 and -6.0 <= gap < 0:
                candidates.append((width, base_high, base_len, gap))
        if not candidates:
            return None
        base_range, base_high, base_len, distance = min(candidates, key=lambda x: x[0])
        status, breakout_date = "Chờ BO", "—"

    return {
        "Trạng thái": status,
        "Mã": symbol,
        "Sàn": exchange,
        "Ngày breakout": breakout_date,
        "Giá đóng cửa": round(float(close.iloc[-1]), 2),
        "Điểm Pivot": round(float(base_high), 2),
        "GTGD TB 5 phiên (triệu)": round(float(value5 / 1e6), 1),
        "Cách đỉnh nền (%)": round(float(distance), 2),
        "Độ dài nền (phiên)": int(base_len),
        "Biên độ nền (%)": round(float(base_range), 1),
        "Độ dốc MA50 20P (%)": round(float(ma50_slope), 2),
    }

def render_kbs_long_base():
    with st.expander("🚀 Bộ lọc riêng: VNS Quant – Long Base", expanded=False):
        st.caption("Danh sách mã lấy từ KBS; lịch sử giá dùng VNDirect, dự phòng VPS. Không cần đăng nhập.")
        st.markdown("""
**Điều kiện thử nghiệm**
- Nền tích lũy 25 phiên, biên độ nền từ 5% đến tối đa 15%.
- **Đã BO:** Giá đóng cửa vượt đỉnh nền trong 10 phiên gần nhất và giá hiện tại vẫn cao hơn điểm Pivot.
- **Chờ BO:** Giá thấp hơn điểm Pivot, cách Pivot tối đa 6%.
- GTGD trung bình 5 phiên gần nhất ≥ 1 tỉ đồng/ngày.
- Giá đóng cửa nằm trên MA50; MA50 đi ngang hoặc hơi hướng lên và nằm trên MA200.
        """)
        if st.button("Quét Long Base", key="run_kbs_long_base", type="primary"):
            kbs_get_symbols.clear()
            kbs_history.clear()
            try:
                symbols = kbs_get_symbols()
                st.info(f"Danh sách KBS có {len(symbols)} mã HOSE/HNX/UPCoM. Đang lấy lịch sử giá từ VNDirect/VPS…")
                from datetime import datetime, timedelta, timezone
                end = datetime.now(timezone.utc)
                start = end - timedelta(days=400)
                sdate, edate = start.strftime("%d-%m-%Y"), end.strftime("%d-%m-%Y")
                found, failed = [], 0
                progress = st.progress(0, text="Đang quét dữ liệu KBS…")
                max_workers = 10
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    jobs = {
                        pool.submit(kbs_history, row["Mã"], sdate, edate): (row["Mã"], row["Sàn"])
                        for _, row in symbols.iterrows()
                    }
                    completed = 0
                    for job in as_completed(jobs):
                        ticker, board = jobs[job]
                        try:
                            hist = job.result()
                            item = evaluate_long_base(ticker, board, hist)
                            if item:
                                found.append(item)
                        except Exception:
                            failed += 1
                        completed += 1
                        if completed % 5 == 0 or completed == len(jobs):
                            progress.progress(completed / len(jobs), text=f"Đã quét {completed}/{len(jobs)} mã")
                progress.empty()
                st.session_state["kbs_long_base_results"] = pd.DataFrame(found)
                st.session_state["kbs_long_base_meta"] = (len(symbols), failed, datetime.now().strftime("%d/%m/%Y %H:%M"))
            except Exception as exc:
                st.error(f"Không tải được dữ liệu thị trường: {type(exc).__name__}: {exc}")

        if "kbs_long_base_meta" in st.session_state:
            total, failed, scanned_at = st.session_state["kbs_long_base_meta"]
            st.caption(f"Nguồn giá: VNDirect/VPS • Danh sách mã: KBS • Tổng mã: {total} • Lỗi mã riêng lẻ: {failed} • Quét lúc: {scanned_at}")
            result = st.session_state.get("kbs_long_base_results", pd.DataFrame())
            if result.empty:
                st.warning("Chưa tìm thấy mã đạt điều kiện Long Base theo dữ liệu KBS hiện tại.")
            else:
                result = result.sort_values("GTGD TB 5 phiên (triệu)", ascending=False)
                for status, heading, slug in [
                    ("Đã BO", "🚀 Đã BO trong 10 phiên gần nhất", "da_bo"),
                    ("Chờ BO", "⏳ Chờ BO – giá thấp hơn Pivot, cách tối đa 6%", "cho_bo"),
                ]:
                    subset = result[result["Trạng thái"] == status].copy()
                    st.subheader(f"{heading} ({len(subset)} mã)")
                    if subset.empty:
                        st.info("Chưa có cổ phiếu trong nhóm này.")
                    else:
                        st.dataframe(subset.drop(columns=["GTGD TB 5 phiên (triệu)"], errors="ignore"), use_container_width=True, hide_index=True)
                        st.download_button(
                            f"Tải danh sách {status} (CSV)",
                            subset.to_csv(index=False).encode("utf-8-sig"),
                            f"vns_quant_long_base_{slug}.csv",
                            "text/csv",
                            key=f"download_kbs_long_base_{slug}",
                        )



if __name__ == "__main__":
    main()
