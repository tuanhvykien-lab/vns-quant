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
    "UPCOM": "https://analystbro.net/markets/UPCOM/stocks/technical",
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

@st.cache_data(ttl=15 * 60, show_spinner=False)
def load_board(board: str):
    url = BOARDS[board]
    response = requests.get(url, headers=HEADERS, timeout=30)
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
        raise ValueError("Trang trả về nhưng không tìm thấy bảng cổ phiếu kỹ thuật.")
    frame.columns = [str(c).strip() for c in frame.columns]
    frame = frame.rename(columns=COLUMN_MAP)
    if "Mã" not in frame.columns:
        raise ValueError("Bảng dữ liệu không có cột mã cổ phiếu.")
    frame["Mã"] = frame["Mã"].astype(str).str.strip().str.upper()
    frame = frame[frame["Mã"].str.fullmatch(r"[A-Z]{3}", na=False)].copy()
    frame["Sàn"] = board
    frame["Nhóm"] = frame.apply(classify_row, axis=1)
    date_match = re.search(r"Data as of ([^<\\n]+)", html, flags=re.I)
    data_date = date_match.group(1).strip() if date_match else "Theo trang AnalystBro"
    return frame.reset_index(drop=True), data_date

def clean_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()

def classify_row(row):
    phase = clean_text(row.get("Trạng thái AnalystBro", "")).lower()
    daily = clean_text(row.get("Xu hướng ngày", "")).lower()
    # Use AnalystBro's own phase/trend labels; do not calculate a new technical signal.
    if phase == "breakout":
        return "Breakout"
    if phase == "uptrend" or daily == "up":
        return "Uptrend"
    if phase == "range" or daily in ("sideways", "sideway"):
        return "Sideway"
    return ""

def main():
    st.title("📊 VNS Quant – Phân loại xu hướng")
    st.caption("Nguồn duy nhất: AnalystBro Technical. Chỉ hiển thị cổ phiếu được AnalystBro xếp vào Uptrend, Breakout hoặc Sideway; không dùng KBS, Yahoo Finance hay danh sách mã mẫu.")
    if st.button("↻ Làm mới dữ liệu", type="primary"):
        st.cache_data.clear()
        st.rerun()

    frames = []
    errors = []
    dates = {}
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
        st.error("Không tải được đầy đủ dữ liệu AnalystBro.")
        for err in errors:
            st.warning(err)
        if not frames:
            st.stop()

    if not frames:
        st.error("AnalystBro không trả về dữ liệu cổ phiếu.")
        st.stop()

    data = pd.concat(frames, ignore_index=True)
    data = data[data["Nhóm"].isin(["Uptrend", "Breakout", "Sideway"])].copy()
    order = ["Uptrend", "Breakout", "Sideway"]
    counts = data["Nhóm"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Uptrend", int(counts.get("Uptrend", 0)))
    c2.metric("Breakout", int(counts.get("Breakout", 0)))
    c3.metric("Sideway", int(counts.get("Sideway", 0)))
    c4.metric("Tổng mã được phân loại", len(data))

    date_text = " • ".join(f"{b}: {dates.get(b, 'Không rõ ngày')}" for b in BOARDS if b in dates)
    st.caption(f"Ngày dữ liệu: {date_text} • Cập nhật tự động theo cache 15 phút.")
    board_choice = st.selectbox("Thị trường", ["Tất cả", "HOSE", "HNX", "UPCOM"])
    group_choice = st.radio("Trạng thái", order, horizontal=True)

    result = data[data["Nhóm"] == group_choice].copy()
    if board_choice != "Tất cả":
        result = result[result["Sàn"] == board_choice]
    preferred = [
        "Mã", "Sàn", "Giá đóng cửa", "Thay đổi", "Xu hướng ngày",
        "Xu hướng tuần", "Sức mạnh", "Thanh khoản", "Trạng thái AnalystBro",
        "Vùng giá quan trọng", "Gần điểm breakout", "Hoạt động khối lượng",
    ]
    shown = [col for col in preferred if col in result.columns]
    st.subheader(f"{group_choice} – {len(result)} cổ phiếu")
    if result.empty:
        st.info("Không có mã thuộc nhóm này theo dữ liệu AnalystBro hiện tại.")
    else:
        st.dataframe(result[shown], use_container_width=True, hide_index=True)
        st.download_button(
            f"Tải danh sách {group_choice} (CSV)",
            result[shown].to_csv(index=False).encode("utf-8-sig"),
            f"vns_quant_{group_choice.lower()}.csv",
            "text/csv",
        )

    with st.expander("Quy tắc phân loại"):
        st.markdown("""
- **Breakout:** AnalystBro ghi Phase = Breakout.
- **Uptrend:** AnalystBro ghi Phase = Uptrend hoặc Trend (daily) = Up.
- **Sideway:** AnalystBro ghi Phase = Range hoặc Trend (daily) = Sideways.
- Các mã Downtrend, Breakdown, Basing hoặc không có trạng thái rõ ràng không được đưa vào 3 danh sách.
- Không tự tính lại chỉ báo; giữ nguyên trạng thái và thông tin do AnalystBro công bố.
        """)
    st.caption("Nguồn dữ liệu: " + " • ".join(f"[{b}]({u})" for b, u in BOARDS.items()))

if __name__ == "__main__":
    main()
