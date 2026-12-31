import re
import json
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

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
    st.title("📊 VNS Quant – Phân loại xu hướng")
    st.caption("Nguồn dữ liệu: AnalystBro. Chỉ phân loại cổ phiếu theo 3 trạng thái Uptrend, Breakout và Sideway; không áp dụng bộ lọc giá, vốn hóa hoặc thanh khoản.")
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

    # Loại mọi mã có xu hướng giảm ở khung ngày HOẶC tuần.
    daily_trend = data.get("Xu hướng ngày", pd.Series("", index=data.index)).astype(str).str.strip().str.lower()
    weekly_trend = data.get("Xu hướng tuần", pd.Series("", index=data.index)).astype(str).str.strip().str.lower()
    is_down = (
        daily_trend.str.contains("down", regex=False, na=False)
        | daily_trend.str.contains("bearish", regex=False, na=False)
        | daily_trend.str.fullmatch(r"[-–—−]", na=False)
        | weekly_trend.str.contains("down", regex=False, na=False)
        | weekly_trend.str.contains("bearish", regex=False, na=False)
        | weekly_trend.str.fullmatch(r"[-–—−]", na=False)
    )
    data = data[
        data["Nhóm"].isin(["Uptrend", "Breakout", "Sideway"]) & ~is_down
    ].copy()

    # Chỉ giữ cổ phiếu có giá đóng cửa lớn hơn 15.000 VND.
    data = data[data["Giá đóng cửa"] > 15000].copy()

    # Chỉ giữ cổ phiếu có mức thanh khoản High.
    if "Thanh khoản" in data.columns:
        liquidity = data["Thanh khoản"].astype(str).str.strip().str.casefold()
        data = data[liquidity == "high"].copy()
    else:
        st.error("Dữ liệu AnalystBro không có cột Thanh khoản; không thể áp dụng điều kiện High.")
        st.stop()

    eligible = data.copy()

    order = ["Uptrend", "Breakout", "Sideway"]
    counts = eligible["Nhóm"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Uptrend", int(counts.get("Uptrend", 0)))
    c2.metric("Breakout", int(counts.get("Breakout", 0)))
    c3.metric("Sideway", int(counts.get("Sideway", 0)))
    c4.metric("Tổng mã được phân loại", len(eligible))

    date_text = " • ".join(f"{b}: {dates.get(b, 'Không rõ ngày')}" for b in BOARDS if b in dates)
    st.caption(f"Ngày dữ liệu: {date_text} • Cập nhật theo cache 15 phút.")

    board_choice = st.selectbox("Thị trường", ["Tất cả", "HOSE", "HNX", "UPCOM"])
    group_choice = st.radio("Trạng thái", order, horizontal=True)
    result = eligible[eligible["Nhóm"] == group_choice].copy()
    if board_choice != "Tất cả":
        result = result[result["Sàn"] == board_choice]

    preferred = [
        "Mã", "Sàn", "Giá đóng cửa",
        "Thay đổi", "Xu hướng ngày", "Xu hướng tuần", "Sức mạnh",
        "Thanh khoản", "Trạng thái AnalystBro", "Vùng giá quan trọng",
        "Gần điểm breakout", "Hoạt động khối lượng",
    ]
    shown = [col for col in preferred if col in result.columns]
    st.subheader(f"{group_choice} – {len(result)} cổ phiếu")
    if result.empty:
        st.info("Không có mã thuộc nhóm này theo dữ liệu AnalystBro hiện tại.")
    else:
        st.dataframe(result[shown].round(2), use_container_width=True, hide_index=True)
        st.download_button(
            f"Tải danh sách {group_choice} (CSV)",
            result[shown].to_csv(index=False).encode("utf-8-sig"),
            f"vns_quant_{group_choice.lower()}.csv",
            "text/csv",
        )

        st.divider()
        st.subheader("Biểu đồ kỹ thuật")
        chart_rows = result[["Mã", "Sàn"]].drop_duplicates()
        chart_options = list(chart_rows.itertuples(index=False, name=None))
        selected_chart = st.selectbox(
            "Chọn cổ phiếu xem biểu đồ",
            chart_options,
            format_func=lambda item: f"{item[0]} ({item[1]})",
            key="chart_symbol",
        )
        chart_interval = st.radio(
            "Khung thời gian",
            ["Ngày", "Tuần"],
            horizontal=True,
            key="chart_interval",
        )
        exchange_prefix = {"HOSE": "HOSE", "HNX": "HNX", "UPCOM": "UPCOM"}
        tv_symbol = f"{exchange_prefix.get(selected_chart[1], selected_chart[1])}:{selected_chart[0]}"
        interval_code = "D" if chart_interval == "Ngày" else "W"
        widget_config = {
            "autosize": True,
            "symbol": tv_symbol,
            "interval": interval_code,
            "range": "6M",
            "timezone": "Asia/Ho_Chi_Minh",
            "theme": "light",
            "style": "1",
            "locale": "vi_VN",
            "allow_symbol_change": True,
            "withdateranges": True,
            "hide_side_toolbar": False,
            "details": True,
            "hotlist": False,
            "calendar": False,
            "studies": [
                {"id": "MASimple@tv-basicstudies", "inputs": {"length": 20}},
                {"id": "MASimple@tv-basicstudies", "inputs": {"length": 50}},
                "Volume@tv-basicstudies",
            ],
            "support_host": "https://www.tradingview.com",
        }
        config_json = json.dumps(widget_config, ensure_ascii=False)
        chart_html = f"""
        <div class="tradingview-widget-container" style="height:850px;width:100%">
          <div class="tradingview-widget-container__widget" style="height:100%;width:100%"></div>
          <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js" async>
            {config_json}
          </script>
        </div>
        """
        components.html(chart_html, height=870, scrolling=False)
        st.caption("Biểu đồ do TradingView cung cấp; dữ liệu biểu đồ độc lập với bảng phân loại AnalystBro.")

    with st.expander("Quy tắc phân loại"):
        st.markdown("""
- **Breakout:** AnalystBro ghi Phase = Breakout.
- **Uptrend:** AnalystBro ghi Phase = Uptrend hoặc Trend (daily) = Up.
- **Sideway:** AnalystBro ghi Phase = Range hoặc Trend (daily) = Sideways.
- Loại mã nếu xu hướng ngày HOẶC xu hướng tuần có trạng thái Down/Downtrend/Bearish.\n- Không tự tính lại chỉ báo; giữ nguyên trạng thái do AnalystBro công bố.
        """)
    st.caption("Nguồn: " + " • ".join(f"[{b}]({u})" for b, u in BOARDS.items()))

if __name__ == "__main__":
    main()
