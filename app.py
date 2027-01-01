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
    # Hiển thị bộ lọc Long Base độc lập trước khi tải AnalystBro,
    # để lỗi nguồn dữ liệu chính không chặn giao diện Long Base.
    render_kbs_long_base()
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


    with st.expander("Quy tắc phân loại"):
        st.markdown("""
- **Breakout:** AnalystBro ghi Phase = Breakout.
- **Uptrend:** AnalystBro ghi Phase = Uptrend hoặc Trend (daily) = Up.
- **Sideway:** AnalystBro ghi Phase = Range hoặc Trend (daily) = Sideways.
- Loại mã nếu xu hướng ngày HOẶC xu hướng tuần có trạng thái Down/Downtrend/Bearish.\n- Không tự tính lại chỉ báo; giữ nguyên trạng thái do AnalystBro công bố.
        """)
    st.caption("Nguồn: " + " • ".join(f"[{b}]({u})" for b, u in BOARDS.items()))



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
        raise ValueError("Danh sách KBS không có cổ phiếu HOSE/HNX/UPCoM.")
    return out.reset_index(drop=True)

@st.cache_data(ttl=30 * 60, show_spinner=False)
def kbs_history(symbol: str, start_date: str, end_date: str):
    url = f"{KBS_BASE}/stocks/{symbol}/data_day"
    params = {"sdate": start_date, "edate": end_date}
    r = requests.get(url, params=params, headers={**HEADERS, "Accept": "application/json", "x-lang": "vi"}, timeout=25)
    r.raise_for_status()
    payload = r.json()
    if isinstance(payload, dict):
        rows = payload.get("data_day", payload.get("data", payload.get("dataDay", [])))
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).rename(columns={"t":"Ngày", "o":"Mở cửa", "h":"Cao", "l":"Thấp", "c":"Đóng cửa", "v":"Khối lượng"})
    required = ["Ngày", "Cao", "Thấp", "Đóng cửa", "Khối lượng"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()
    df["Ngày"] = pd.to_datetime(df["Ngày"], errors="coerce")
    for c in ["Mở cửa", "Cao", "Thấp", "Đóng cửa", "Khối lượng"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # KBS thường trả giá thực tế VND; dữ liệu legacy dạng số nguyên lớn có thể ở đơn vị 1/1000.
    for c in ["Mở cửa", "Cao", "Thấp", "Đóng cửa"]:
        if c in df.columns and df[c].median(skipna=True) > 1000000:
            df[c] = df[c] / 1000.0
    df = df.dropna(subset=["Ngày", "Cao", "Thấp", "Đóng cửa", "Khối lượng"])
    return df.sort_values("Ngày").drop_duplicates("Ngày").reset_index(drop=True)

def evaluate_long_base(symbol: str, exchange: str, hist: pd.DataFrame):
    if hist is None or len(hist) < 220:
        return None
    d = hist.copy().reset_index(drop=True)
    close = d["Đóng cửa"]
    value20 = (close * d["Khối lượng"]).tail(20).mean()
    if pd.isna(value20) or value20 < 500_000_000:
        return None

    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    if pd.isna(ma200.iloc[-1]) or ma50.iloc[-1] <= ma200.iloc[-1]:
        return None
    if pd.isna(ma50.iloc[-1]) or pd.isna(ma50.iloc[-21]) or ma50.iloc[-21] <= 0:
        return None
    ma50_slope = (ma50.iloc[-1] / ma50.iloc[-21] - 1) * 100
    if not (-2.0 <= ma50_slope <= 8.0):
        return None

    # Đã BO: đóng cửa vượt đỉnh của một nền hợp lệ trong 10 phiên gần nhất.
    breakout = None
    for idx in range(max(120, len(d) - 10), len(d)):
        candidates = []
        for base_len in range(60, 121):
            base = d.iloc[idx - base_len:idx]
            if len(base) != base_len:
                continue
            base_low, base_high = base["Thấp"].min(), base["Cao"].max()
            if pd.isna(base_low) or base_low <= 0:
                continue
            width = (base_high / base_low - 1) * 100
            if 10 <= width <= 35 and close.iloc[idx] > base_high:
                candidates.append((width, base_high, base_len))
        if candidates:
            breakout = (idx, min(candidates, key=lambda x: x[0]))
            break

    if breakout:
        idx, (base_range, base_high, base_len) = breakout
        status = "Đã BO"
        breakout_date = d.loc[idx, "Ngày"].strftime("%d/%m/%Y")
        distance = (float(close.iloc[-1]) / float(base_high) - 1) * 100
    else:
        # Chờ BO: nền kết thúc trước 5 phiên gần nhất; giá đang cách đỉnh nền 0–5%.
        idx = len(d) - 1
        candidates = []
        for base_len in range(60, 121):
            base = d.iloc[idx - base_len - 5:idx - 5]
            if len(base) != base_len:
                continue
            base_low, base_high = base["Thấp"].min(), base["Cao"].max()
            if pd.isna(base_low) or base_low <= 0:
                continue
            width = (base_high / base_low - 1) * 100
            gap = (float(close.iloc[-1]) / float(base_high) - 1) * 100
            if 10 <= width <= 35 and -5.0 <= gap <= 0:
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
        "Cách đỉnh nền (%)": round(float(distance), 2),
        "Độ dài nền (phiên)": int(base_len),
        "GTGD TB 20 phiên (tỷ)": round(float(value20 / 1e9), 2),
        "Biên độ nền (%)": round(float(base_range), 1),
        "MA50": "Đi ngang / hướng lên",
        "MA50 > MA200": "Có",
        "Độ dốc MA50 20P (%)": round(float(ma50_slope), 2),
    }

def render_kbs_long_base():
    with st.expander("🚀 Bộ lọc riêng: VNS Quant – Long Base (nguồn KBS)", expanded=False):
        st.caption("Bộ lọc độc lập với bảng AnalystBro phía trên. Chỉ quét khi bấm nút; lỗi KBS không làm dừng bộ lọc hiện tại.")
        st.markdown("""
**Điều kiện thử nghiệm**
- Nền tích lũy 60–120 phiên, biên độ nền từ 10% đến 35%.
- **Đã BO:** Giá đóng cửa vượt đỉnh nền trong 5 phiên gần nhất.
- **Chờ BO:** Giá nằm trong vùng 0–5% dưới đỉnh nền, chưa vượt đỉnh.
- Giá trị giao dịch trung bình 20 phiên tối thiểu 1 tỷ đồng/ngày.
- MA50 đi ngang hoặc hơi hướng lên và MA50 hiện tại nằm trên MA200.
        """)
        if st.button("Quét Long Base bằng KBS", key="run_kbs_long_base", type="primary"):
            kbs_get_symbols.clear()
            kbs_history.clear()
            try:
                symbols = kbs_get_symbols()
                st.info(f"KBS trả về {len(symbols)} mã HOSE/HNX/UPCoM. Đang quét lịch sử giá…")
                from datetime import datetime, timedelta
                end = datetime.now()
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
                st.error(f"KBS không tải được dữ liệu: {type(exc).__name__}: {exc}")

        if "kbs_long_base_meta" in st.session_state:
            total, failed, scanned_at = st.session_state["kbs_long_base_meta"]
            st.caption(f"Nguồn: KBS • Tổng mã: {total} • Lỗi mã riêng lẻ: {failed} • Quét lúc: {scanned_at}")
            result = st.session_state.get("kbs_long_base_results", pd.DataFrame())
            if result.empty:
                st.warning("Chưa tìm thấy mã đạt điều kiện Long Base theo dữ liệu KBS hiện tại.")
            else:
                result = result.sort_values(["GTGD TB 20 phiên (tỷ)"], ascending=False)
                for status, heading, slug in [
                    ("Đã BO", "🚀 Đã BO trong 10 phiên gần nhất", "da_bo"),
                    ("Chờ BO", "⏳ Chờ BO – cách đỉnh nền tối đa 5%", "cho_bo"),
                ]:
                    subset = result[result["Trạng thái"] == status].copy()
                    st.subheader(f"{heading} ({len(subset)} mã)")
                    if subset.empty:
                        st.info("Chưa có cổ phiếu trong nhóm này.")
                    else:
                        st.dataframe(subset, use_container_width=True, hide_index=True)
                        st.download_button(
                            f"Tải danh sách {status} (CSV)",
                            subset.to_csv(index=False).encode("utf-8-sig"),
                            f"vns_quant_long_base_{slug}.csv",
                            "text/csv",
                            key=f"download_kbs_long_base_{slug}",
                        )

if __name__ == "__main__":
    main()
