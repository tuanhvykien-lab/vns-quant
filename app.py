import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="VNS Quant 3.0", page_icon="📈", layout="wide")

# Rổ VN30 HOSE tham chiếu danh sách công bố/ghi nhận gần nhất 16-18/12/2026.
# Cần rà soát lại tại mỗi kỳ cơ cấu chỉ số.
UNIVERSE = [
    "VIC", "VHM", "VCB", "CTG", "BID", "MBB", "GAS", "HPG", "VPL", "VPB",
    "MCH", "TCB", "STB", "ACB", "GVR", "BSR", "VNM", "MWG", "LPB", "VJC",
    "HDB", "MSN", "FPT", "TCX", "SAB", "SHB", "SSI", "SSB", "VRE", "VIB"
]

st.title("📈 VNS Quant 3.0")
st.caption("Statistical Quant prototype • 30 mã HOSE vốn hóa lớn • Top 20 • kỳ vọng nắm giữ 20–60 phiên")

with st.sidebar:
    st.header("Thiết lập danh mục")
    capital = st.number_input("Vốn mô phỏng (VND)", min_value=10_000_000, value=500_000_000, step=10_000_000)
    max_positions = st.slider("Số mã tối đa trong danh mục", 1, 10, 10)
    auto_refresh = st.toggle("Tự tải lại khi đang mở trang (30 phút)", value=True)
    st.caption("Tải lại chỉ chạy khi phiên trình duyệt còn hoạt động. Dữ liệu Yahoo Finance có thể trễ/thiếu.")

if auto_refresh:
    st_autorefresh(interval=30 * 60 * 1000, key="vns_quant_refresh")

@st.cache_data(ttl=1800, show_spinner=False)
def load_prices(symbols):
    frames, failed = {}, []
    for start in range(0, len(symbols), 10):
        batch = symbols[start:start + 10]
        tickers = [f"{s}.VN" for s in batch]
        try:
            raw = yf.download(
                tickers, period="2y", interval="1d", auto_adjust=True,
                group_by="ticker", threads=False, progress=False, timeout=30
            )
            if raw is None or raw.empty:
                failed.extend(batch)
                continue
            for symbol in batch:
                try:
                    ticker = f"{symbol}.VN"
                    if isinstance(raw.columns, pd.MultiIndex):
                        if ticker not in raw.columns.get_level_values(0):
                            failed.append(symbol)
                            continue
                        frame = raw[ticker].copy()
                    else:
                        frame = raw.copy()
                    cols = ["Close", "High", "Low", "Volume"]
                    if not all(c in frame.columns for c in cols):
                        failed.append(symbol)
                        continue
                    frame = frame[cols].dropna(subset=["Close"])
                    frame = frame[frame["Volume"].fillna(0) > 0]
                    if len(frame) >= 100:
                        frames[symbol] = frame
                    else:
                        failed.append(symbol)
                except Exception:
                    failed.append(symbol)
        except Exception:
            failed.extend(batch)
        time.sleep(0.3)
    return frames, sorted(set(failed))

def safe_zscore(series):
    s = pd.to_numeric(series, errors="coerce")
    med = s.median()
    mad = (s - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return pd.Series(0.0, index=s.index)
    z = (s - med) / (1.4826 * mad)
    return z.clip(-2.5, 2.5) / 2.5

def make_features(symbol, frame):
    c = frame["Close"].astype(float)
    v = frame["Volume"].astype(float)
    if len(c) < 100 or c.iloc[-1] <= 0:
        return None
    ret5 = c.pct_change(5).iloc[-1]
    ret20 = c.pct_change(20).iloc[-1]
    ret60 = c.pct_change(60).iloc[-1]
    sma20 = c.rolling(20).mean().iloc[-1]
    sma50 = c.rolling(50).mean().iloc[-1]
    sma100 = c.rolling(100).mean().iloc[-1]
    vol20 = c.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252)
    vol60 = c.pct_change().rolling(60).std().iloc[-1] * np.sqrt(252)
    avg_value20 = (c * v).rolling(20).mean().iloc[-1]
    avg_value60 = (c * v).rolling(60).mean().iloc[-1]
    volume_ratio = v.tail(5).mean() / max(v.tail(20).mean(), 1)
    return {
        "Mã": symbol, "Giá": c.iloc[-1], "Ngày dữ liệu": c.index[-1],
        "Return 5P": ret5, "Return 20P": ret20, "Return 60P": ret60,
        "SMA20": sma20, "SMA50": sma50, "SMA100": sma100,
        "Volatility 20P": vol20, "Volatility 60P": vol60,
        "GTGD TB 20P": avg_value20, "GTGD TB 60P": avg_value60,
        "Volume ratio": volume_ratio,
        "Trên SMA50": bool(c.iloc[-1] > sma50),
        "Trên SMA100": bool(c.iloc[-1] > sma100),
    }

def score_cross_section(data):
    df = data.copy()
    # Factor signals: momentum, trend, short-term reversal, liquidity and risk.
    df["F_momentum"] = 0.55 * safe_zscore(df["Return 20P"]) + 0.45 * safe_zscore(df["Return 60P"])
    df["F_trend"] = 0.55 * safe_zscore(df["Giá"] / df["SMA50"] - 1) + 0.45 * safe_zscore(df["Giá"] / df["SMA100"] - 1)
    df["F_reversal"] = -safe_zscore(df["Return 5P"])
    df["F_liquidity"] = 0.7 * safe_zscore(np.log1p(df["GTGD TB 20P"])) + 0.3 * safe_zscore(df["Volume ratio"])
    df["F_risk"] = -0.6 * safe_zscore(df["Volatility 20P"]) - 0.4 * safe_zscore(df["Volatility 60P"])
    composite = (
        0.30 * df["F_momentum"] + 0.25 * df["F_trend"] +
        0.10 * df["F_reversal"] + 0.15 * df["F_liquidity"] +
        0.20 * df["F_risk"]
    )
    # Cross-sectional relative score, displayed on a -100..+100 scale.
    df["Quant Score"] = (composite * 50).clip(-100, 100).round(1)
    df["Tín hiệu"] = np.select(
        [df["Quant Score"] >= 60, df["Quant Score"] >= 20,
         df["Quant Score"] <= -60, df["Quant Score"] <= -20],
        ["Tích cực mạnh", "Tích cực", "Tiêu cực mạnh", "Tiêu cực"],
        default="Trung tính"
    )
    return df.sort_values("Quant Score", ascending=False).reset_index(drop=True)

st.info(
    "Nguồn giá: Yahoo Finance (mã .VN), không cần tài khoản chứng khoán. "
    "Điểm hiện tại là điểm nhân tố thống kê tương đối trong rổ, KHÔNG phải xác suất sinh lời. "
    "Phiên bản này chưa tích hợp mô hình ML đã kiểm định hoặc backtest walk-forward."
)

m1, m2, m3 = st.columns(3)
m1.metric("Vốn mô phỏng", f"{capital:,.0f} đ")
m2.metric("Rổ đầu vào", "30 mã HOSE")
m3.metric("Kỳ nắm giữ nghiên cứu", "20–60 phiên")

if st.button("🔄 Cập nhật dữ liệu ngay", type="primary"):
    load_prices.clear()

with st.spinner("Đang tải dữ liệu giá công khai… lần đầu có thể mất vài phút."):
    price_map, failed = load_prices(tuple(UNIVERSE))

records = [x for sym, frame in price_map.items() if (x := make_features(sym, frame)) is not None]
if not records:
    st.error("Chưa tải được dữ liệu. Nguồn Yahoo Finance có thể giới hạn truy cập hoặc thiếu dữ liệu cho các mã.")
    st.stop()

rank = score_cross_section(pd.DataFrame(records))
rank.insert(0, "Hạng", np.arange(1, len(rank) + 1))
latest = pd.to_datetime(rank["Ngày dữ liệu"]).max()
st.caption(f"Dữ liệu mới nhất trong tập mã: {latest:%d/%m/%Y} • Tải được {len(price_map)}/30 mã • Cache 30 phút")

top20 = rank.head(20).copy()
eligible = top20[(top20["Quant Score"] > 0) & top20["Trên SMA50"]].head(max_positions).copy()
if not eligible.empty:
    inv_vol = 1 / eligible["Volatility 20P"].replace(0, np.nan)
    weights = (inv_vol / inv_vol.sum()).fillna(1 / len(eligible))
    eligible["Tỷ trọng mô phỏng"] = weights
    eligible["Vốn phân bổ"] = weights * capital
    eligible["Số cổ phiếu ước tính"] = (eligible["Vốn phân bổ"] / eligible["Giá"]).fillna(0).astype(int)

tab1, tab2, tab3 = st.tabs(["🏆 Top 20 Quant", "💼 Danh mục mô phỏng", "🧪 Phương pháp & kiểm định"])
with tab1:
    st.subheader("20 cổ phiếu có Quant Score cao nhất")
    show = top20[["Hạng", "Mã", "Giá", "Quant Score", "Tín hiệu", "Return 20P", "Return 60P",
                  "Volatility 20P", "GTGD TB 20P", "Trên SMA50"]].copy()
    for col in ["Return 20P", "Return 60P", "Volatility 20P"]:
        show[col] = show[col].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
    show["Giá"] = show["Giá"].map(lambda x: f"{x:,.0f}")
    show["GTGD TB 20P"] = show["GTGD TB 20P"].map(lambda x: f"{x:,.0f}")
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.download_button("Tải Top 20 CSV", top20.to_csv(index=False).encode("utf-8-sig"),
                       "vns_quant_top20.csv", "text/csv")
with tab2:
    st.subheader("Danh mục mô phỏng tối đa 10 mã")
    st.caption("Chọn trong Top 20, điểm dương và giá trên SMA50; phân bổ theo nghịch đảo biến động 20 phiên.")
    if eligible.empty:
        st.warning("Chưa có mã nào đồng thời nằm trong Top 20, có điểm dương và trên SMA50.")
    else:
        view = eligible[["Mã", "Giá", "Quant Score", "Tỷ trọng mô phỏng", "Vốn phân bổ", "Số cổ phiếu ước tính"]].copy()
        view["Tỷ trọng mô phỏng"] = view["Tỷ trọng mô phỏng"].map(lambda x: f"{x:.1%}")
        view["Giá"] = view["Giá"].map(lambda x: f"{x:,.0f}")
        view["Vốn phân bổ"] = view["Vốn phân bổ"].map(lambda x: f"{x:,.0f}")
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.metric("Tổng vốn phân bổ", f"{eligible['Vốn phân bổ'].sum():,.0f} đ")
        st.metric("Tiền mặt còn lại", f"{capital - eligible['Vốn phân bổ'].sum():,.0f} đ")
    st.caption("Chưa tính phí, thuế, trượt giá, lô giao dịch, biên độ, room và giới hạn thanh khoản khi khớp lệnh.")
with tab3:
    st.markdown("""
    **Các nhóm nhân tố đang dùng**
    - Momentum: lợi suất 20 và 60 phiên.
    - Trend: vị trí giá so với SMA50 và SMA100.
    - Short-term reversal: biến động 5 phiên.
    - Liquidity: giá trị giao dịch bình quân 20 phiên và tỷ lệ khối lượng gần đây.
    - Risk: biến động 20 và 60 phiên.

    **Trọng số thử nghiệm:** Momentum 30%, Trend 25%, Reversal 10%, Liquidity 15%, Risk 20%.
    Điểm được chuẩn hóa tương đối giữa các mã có dữ liệu trong lần chạy; không phải xác suất tăng giá.

    **Lộ trình nghiên cứu trước khi gọi là mô hình quant hoàn chỉnh:** lưu dữ liệu point-in-time, kiểm định walk-forward, tính phí/thuế/trượt giá, kiểm tra survivorship/look-ahead bias, sau đó mới thử ML và chỉ giữ mô hình nếu cải thiện kết quả ngoài mẫu.
    """)
    st.write(f"Mã tải thành công: {len(price_map)}/30")
    if failed:
        st.write("Mã thiếu dữ liệu: " + ", ".join(failed))

st.caption("VNS Quant 3.0 • Bản thử nghiệm nghiên cứu • Không tự động đặt lệnh")
