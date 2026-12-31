import re
import html as html_lib
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="VNS Quant – Market Status", page_icon="📊", layout="wide")

BOARDS = {
    "HOSE": "https://analystbro.net/markets/HOSE/stocks/technical",
    "HNX": "https://analystbro.net/markets/HNX/stocks/technical",
    "UPCOM": "https://analystbro.net/markets/UPCOM/stocks/technical",
}
BASE = "https://analystbro.net"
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
    if phase == "range" or daily in ("sideways", "sideway"):
        return "Sideway"
    return ""

def number_from_text(value):
    if pd.isna(value):
        return None
    text = str(value).replace(",", "").replace("VND", "").strip()
    match = re.search(r"-?\\d+(?:\\.\\d+)?", text)
    return float(match.group(0)) if match else None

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

def visible_text(html):
    return re.sub(r"\\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", " ", html)))

def parse_market_cap(html):
    # AnalystBro company page displays market cap in T/B/M VND units.
    text = visible_text(html)
    match = re.search(r"Market cap\\s*([\\d,.]+)\\s*([TBMK])", text, flags=re.I)
    if not match:
        return None
    value = float(match.group(1).replace(",", ""))
    unit = match.group(2).upper()
    multiplier = {"T": 1_000_000_000_000, "B": 1_000_000_000,
                  "M": 1_000_000, "K": 1_000}[unit]
    return value * multiplier

def parse_avg_value_20d(html):
    # Technical report labels the 20-session traded value as VND ... cr.
    text = visible_text(html)
    match = re.search(
        r"Avg value\\s*\\(20d\\)\\s*(?:\\|\\s*)?VND\\s*([\\d,.]+)\\s*(cr|crore|b|bn|m|million)?",
        text, flags=re.I
    )
    if not match:
        return None
    value = float(match.group(1).replace(",", ""))
    unit = (match.group(2) or "").lower()
    multiplier = {
        "cr": 10_000_000, "crore": 10_000_000,
        "b": 1_000_000_000, "bn": 1_000_000_000,
        "m": 1_000_000, "million": 1_000_000, "": 1,
    }[unit]
    return value * multiplier

@st.cache_data(ttl=60 * 60, max_entries=1200, show_spinner=False)
def load_company_metrics(board: str, symbol: str):
    technical_url = f"{BASE}/symbols/{board}%3A{symbol}/technical"
    company_url = f"{BASE}/symbols/{board}%3A{symbol}"
    technical_response = requests.get(technical_url, headers=HEADERS, timeout=20)
    technical_response.raise_for_status()
    company_response = requests.get(company_url, headers=HEADERS, timeout=20)
    company_response.raise_for_status()
    technical_html = technical_response.text
    company_html = company_response.text
    return {
        "Vốn hóa (tỷ)": (
            parse_market_cap(company_html) / 1_000_000_000
            if parse_market_cap(company_html) is not None else None
        ),
        "GTGD TB20 (tỷ)": (
            parse_avg_value_20d(technical_html) / 1_000_000_000
            if parse_avg_value_20d(technical_html) is not None else None
        ),
    }

def main():
    st.title("📊 VNS Quant – Phân loại xu hướng")
    st.caption("Nguồn dữ liệu: AnalystBro. Danh mục chỉ gồm Uptrend, Breakout và Sideway; áp dụng thêm điều kiện giá, vốn hóa và GTGD trung bình 20 phiên.")
    if st.button("↻ Làm mới dữ liệu", type="primary"):
        st.cache_data.clear()
        st.rerun()

    frames, errors, dates = [], [], {}
    with st.spinner("Đang lấy danh sách kỹ thuật từ AnalystBro cho HOSE, HNX và UPCoM…"):
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {pool.submit(load_board, board): board for board in BOARDS}
            for job in as_completed(jobs):
                board = jobs[job]
                try:
                    frame, data_date = job.result()
                    frames.append(frame)
                    dates[board] = data_date
                except Exception as exc:
                    errors.append(f"{board}: {type(exc).__name__}: {exc}")

    if errors:
        st.error("Có sàn không tải được dữ liệu AnalystBro.")
        for err in errors:
            st.warning(err)
        if not frames:
            st.stop()
    if not frames:
        st.error("AnalystBro không trả về dữ liệu.")
        st.stop()

    data = pd.concat(frames, ignore_index=True)
    data = data[data["Nhóm"].isin(["Uptrend", "Breakout", "Sideway"])].copy()

    # Price filter is available in the exchange technical tables. Fetch the two
    # remaining metrics only for candidates above the price threshold.
    candidates = data[data["Giá đóng cửa"] > 10_000].copy()
    metrics, metric_errors = {}, []
    with st.spinner(f"Đang kiểm tra vốn hóa và GTGD TB20 cho {len(candidates)} mã giá trên 10.000 đồng…"):
        with ThreadPoolExecutor(max_workers=10) as pool:
            jobs = {
                pool.submit(load_company_metrics, row["Sàn"], row["Mã"]): (row["Sàn"], row["Mã"])
                for _, row in candidates.iterrows()
            }
            for job in as_completed(jobs):
                key = jobs[job]
                try:
                    metrics[key] = job.result()
                except Exception as exc:
                    metric_errors.append(f"{key[0]}:{key[1]} – {type(exc).__name__}: {exc}")

    if metrics:
        metric_frame = pd.DataFrame(
            [{"Sàn": board, "Mã": symbol, **values}
             for (board, symbol), values in metrics.items()]
        )
        data = data.merge(metric_frame, on=["Sàn", "Mã"], how="left")
    else:
        data["Vốn hóa (tỷ)"] = None
        data["GTGD TB20 (tỷ)"] = None

    # Strictly exclude missing metrics; do not treat missing values as passing.
    data["Đạt điều kiện"] = (
        (data["Giá đóng cửa"] > 10_000)
        & (pd.to_numeric(data["Vốn hóa (tỷ)"], errors="coerce") > 300)
        & (pd.to_numeric(data["GTGD TB20 (tỷ)"], errors="coerce") >= 1.0)
    )
    eligible = data[data["Đạt điều kiện"]].copy()

    order = ["Uptrend", "Breakout", "Sideway"]
    counts = eligible["Nhóm"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Uptrend", int(counts.get("Uptrend", 0)))
    c2.metric("Breakout", int(counts.get("Breakout", 0)))
    c3.metric("Sideway", int(counts.get("Sideway", 0)))
    c4.metric("Tổng mã đạt điều kiện", len(eligible))

    date_text = " • ".join(f"{b}: {dates.get(b, 'Không rõ ngày')}" for b in BOARDS if b in dates)
    st.caption(f"Ngày dữ liệu: {date_text} • Danh sách kỹ thuật cache 15 phút; vốn hóa và GTGD TB20 cache 60 phút.")
    st.caption("Điều kiện: giá > 10.000 đồng • vốn hóa > 300 tỷ đồng • GTGD trung bình 20 phiên ≥ 1 tỷ đồng/ngày.")
    if metric_errors:
        st.warning(
            f"Không lấy được chỉ tiêu vốn hóa/GTGD của {len(metric_errors)} mã. "
            "Các mã thiếu chỉ tiêu bị loại, không được tự động cho qua."
        )

    board_choice = st.selectbox("Thị trường", ["Tất cả", "HOSE", "HNX", "UPCOM"])
    group_choice = st.radio("Trạng thái", order, horizontal=True)
    result = eligible[eligible["Nhóm"] == group_choice].copy()
    if board_choice != "Tất cả":
        result = result[result["Sàn"] == board_choice]

    preferred = [
        "Mã", "Sàn", "Giá đóng cửa", "Vốn hóa (tỷ)", "GTGD TB20 (tỷ)",
        "Thay đổi", "Xu hướng ngày", "Xu hướng tuần", "Sức mạnh",
        "Thanh khoản", "Trạng thái AnalystBro", "Vùng giá quan trọng",
        "Gần điểm breakout", "Hoạt động khối lượng",
    ]
    shown = [col for col in preferred if col in result.columns]
    st.subheader(f"{group_choice} – {len(result)} cổ phiếu")
    if result.empty:
        st.info("Không có mã nào thỏa cả 3 điều kiện lọc trong nhóm này.")
    else:
        st.dataframe(result[shown].round(2), use_container_width=True, hide_index=True)
        st.download_button(
            f"Tải danh sách {group_choice} (CSV)",
            result[shown].to_csv(index=False).encode("utf-8-sig"),
            f"vns_quant_{group_choice.lower()}.csv",
            "text/csv",
        )

    with st.expander("Quy tắc phân loại và lọc"):
        st.markdown("""
- **Breakout:** AnalystBro ghi Phase = Breakout.
- **Uptrend:** AnalystBro ghi Phase = Uptrend hoặc Trend (daily) = Up.
- **Sideway:** AnalystBro ghi Phase = Range hoặc Trend (daily) = Sideways.
- Giá đóng cửa phải lớn hơn 10.000 đồng/cổ phiếu.
- Vốn hóa thị trường phải lớn hơn 300 tỷ đồng; lấy từ trang công ty AnalystBro.
- Giá trị giao dịch trung bình 20 phiên phải từ 1 tỷ đồng/ngày; lấy từ mục Avg value (20d) trên báo cáo kỹ thuật AnalystBro.
- Mã thiếu dữ liệu vốn hóa hoặc GTGD bị loại, không tự suy diễn.
        """)
    st.caption("Nguồn: " + " • ".join(f"[{b}]({u})" for b, u in BOARDS.items()))

if __name__ == "__main__":
    main()
