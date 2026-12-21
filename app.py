import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="VNS Quant 4.0", page_icon="📈", layout="wide")

# Rổ nghiên cứu mở rộng gồm cổ phiếu vốn hóa lớn và vừa; không giới hạn trong VN30.
# Thành phần là danh sách theo dõi tham chiếu, cần rà soát định kỳ về niêm yết, thanh khoản và dữ liệu.
UNIVERSE = [
    # Nhóm vốn hóa lớn và thanh khoản cao
    "VIC", "VHM", "VCB", "CTG", "BID", "MBB", "GAS", "HPG", "VPL", "VPB",
    "MCH", "TCB", "STB", "ACB", "GVR", "BSR", "VNM", "MWG", "LPB", "VJC",
    "HDB", "MSN", "FPT", "TCX", "SAB", "SHB", "SSI", "SSB", "VRE", "VIB",
    # Bổ sung nhóm vốn hóa vừa, đa ngành; vẫn cần kiểm tra thanh khoản/dữ liệu
    "DGC", "DPM", "DCM", "PHR", "DPR", "KDH", "NLG", "DXG", "KBC", "SZC",
    "VCI", "HCM", "VND", "FTS", "BMP", "DGW", "PNJ", "FRT", "PET", "GMD",
    "HAH", "ANV", "VHC", "FMC", "PC1", "REE", "POW", "HDG", "CTD", "HHV"
]

st.title("📈 VNS Quant 4.0")
st.caption("Statistical Quant prototype • 60 mã vốn hóa lớn và vừa • Top 20 • kỳ vọng nắm giữ 20–60 phiên")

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
    # Chia 60 mã thành 3 lô lớn hơn để giảm số lần gọi Yahoo Finance.
    # Timeout ngắn để ứng dụng không bị treo quá lâu khi nguồn phản hồi chậm.
    batch_size = 20
    for start in range(0, len(symbols), batch_size):
        batch = symbols[start:start + batch_size]
        tickers = [f"{s}.VN" for s in batch]
        try:
            raw = yf.download(
                tickers, period="2y", interval="1d", auto_adjust=True,
                group_by="ticker", threads=True, progress=False, timeout=12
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
    return frames, sorted(set(failed))

def safe_zscore(series):
    s = pd.to_numeric(series, errors="coerce")
    med = s.median()
    mad = (s - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return pd.Series(0.0, index=s.index)
    z = (s - med) / (1.4826 * mad)
    return z.clip(-2.5, 2.5) / 2.5

def make_features(symbol, frame, market_frame=None):
    c = frame["Close"].astype(float)
    v = frame["Volume"].astype(float)
    if len(c) < 100 or c.iloc[-1] <= 0:
        return None
    ret5 = c.pct_change(5).iloc[-1]
    ret20 = c.pct_change(20).iloc[-1]
    ret60 = c.pct_change(60).iloc[-1]
    ret120 = c.pct_change(120).iloc[-1]
    sma20 = c.rolling(20).mean().iloc[-1]
    sma50_series = c.rolling(50).mean()
    sma50 = sma50_series.iloc[-1]
    sma50_20ago = sma50_series.iloc[-21] if len(sma50_series) >= 21 else np.nan
    sma100 = c.rolling(100).mean().iloc[-1]
    sma150 = c.rolling(150).mean().iloc[-1]
    high20_prev = frame["High"].astype(float).iloc[-21:-1].max()
    high60 = frame["High"].astype(float).tail(60).max()
    distance_high60 = max(high60 - c.iloc[-1], 0) / max(high60, 1)
    breakout_volume_ratio = v.iloc[-1] / max(v.tail(20).mean(), 1)
    prev_close = c.shift(1)
    true_range = pd.concat([
        frame["High"].astype(float) - frame["Low"].astype(float),
        (frame["High"].astype(float) - prev_close).abs(),
        (frame["Low"].astype(float) - prev_close).abs()
    ], axis=1).max(axis=1)
    atr14 = true_range.rolling(14).mean().iloc[-1]
    vol20 = c.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252)
    vol60 = c.pct_change().rolling(60).std().iloc[-1] * np.sqrt(252)
    avg_value20 = (c * v).rolling(20).mean().iloc[-1]
    avg_value60 = (c * v).rolling(60).mean().iloc[-1]
    volume_ratio = v.tail(5).mean() / max(v.tail(20).mean(), 1)
    abnormal_volume = v.tail(5).mean() / max(v.iloc[-60:-5].mean(), 1)
    # Stability proxy: share of recent sessions with price above SMA50 and positive 20-session momentum.
    rolling_sma50 = c.rolling(50).mean()
    rolling_ret20 = c.pct_change(20)
    stability_window = pd.concat([(c > rolling_sma50).rename("above"), (rolling_ret20 > 0).rename("positive")], axis=1).tail(20)
    signal_stability = ((stability_window["above"] & stability_window["positive"]).mean() * 100)

    rs20 = np.nan
    rs60 = np.nan
    rs120 = np.nan
    if market_frame is not None and not market_frame.empty:
        market_close = market_frame["Close"].astype(float).dropna()
        # Align on the combined calendar so benchmark observations are carried
        # onto each stock's trading dates before computing 20/60-session returns.
        combined = pd.concat(
            [c.rename("stock"), market_close.rename("market")], axis=1
        ).sort_index()
        aligned_market = combined["market"].ffill().reindex(c.index)
        market_ret20_series = aligned_market.pct_change(20, fill_method=None)
        market_ret60_series = aligned_market.pct_change(60, fill_method=None)
        market_ret120_series = aligned_market.pct_change(120, fill_method=None)
        market_ret20 = market_ret20_series.iloc[-1]
        market_ret60 = market_ret60_series.iloc[-1]
        market_ret120 = market_ret120_series.iloc[-1]
        rs20 = ret20 - market_ret20 if pd.notna(market_ret20) else np.nan
        rs60 = ret60 - market_ret60 if pd.notna(market_ret60) else np.nan
        rs120 = ret120 - market_ret120 if pd.notna(market_ret120) else np.nan

    # VCP theo khung 3 tháng (60 phiên): ba nhịp 20 phiên, ATR co hẹp,
    # khối lượng 20 phiên gần nhất so với 40 phiên trước và vị trí so với đỉnh 60 phiên.
    # Đây là bộ lọc định lượng tham khảo, không thay thế nhận diện pivot bằng mắt.
    high_series = frame["High"].astype(float)
    low_series = frame["Low"].astype(float)
    prev_c = c.shift(1)
    tr_series = pd.concat([
        high_series - low_series,
        (high_series - prev_c).abs(),
        (low_series - prev_c).abs()
    ], axis=1).max(axis=1)
    vcp_ranges, vcp_atrs = [], []
    for start_idx in [len(frame) - 60, len(frame) - 40, len(frame) - 20]:
        seg = frame.iloc[start_idx:start_idx + 20]
        seg_close = seg["Close"].astype(float).mean()
        seg_range = (
            seg["High"].astype(float).max() - seg["Low"].astype(float).min()
        ) / max(seg_close, 1)
        seg_atr = tr_series.iloc[start_idx:start_idx + 20].mean() / max(seg_close, 1)
        vcp_ranges.append(float(seg_range))
        vcp_atrs.append(float(seg_atr))

    def contraction_component(values, points_per_step):
        score = 0.0
        for earlier, later in zip(values[:-1], values[1:]):
            ratio = later / max(earlier, 1e-9)
            score += points_per_step * float(np.clip((1.0 - ratio) / 0.40, 0, 1))
        return score

    range_points = contraction_component(vcp_ranges, 17.5)  # tối đa 35 điểm
    atr_points = contraction_component(vcp_atrs, 12.5)      # tối đa 25 điểm
    vol_dry_ratio = v.tail(20).mean() / max(v.iloc[-60:-20].mean(), 1)
    volume_points = float(np.clip((1.20 - vol_dry_ratio) / 0.70, 0, 1) * 20)
    high60 = high_series.tail(60).max()
    distance_from_high = max(high60 - c.iloc[-1], 0) / max(high60, 1)
    proximity_points = float(np.clip((0.10 - distance_from_high) / 0.08, 0, 1) * 20)
    vcp_score = float(np.clip(
        range_points + atr_points + volume_points + proximity_points, 0, 100
    ))
    vcp_label = "Tốt" if vcp_score >= 70 else ("Trung bình" if vcp_score >= 45 else "Xấu")
    return {
        "Mã": symbol, "Giá": c.iloc[-1], "Ngày dữ liệu": c.index[-1],
        "Return 5P": ret5, "Return 20P": ret20, "Return 60P": ret60, "Return 120P": ret120,
        "SMA20": sma20, "SMA50": sma50, "SMA100": sma100, "SMA150": sma150,
        "SMA50 20P trước": sma50_20ago, "Đỉnh 20P trước": high20_prev,
        "Khoảng cách đỉnh 60P": distance_high60, "KL breakout": breakout_volume_ratio, "ATR14": atr14,
        "Volatility 20P": vol20, "Volatility 60P": vol60,
        "GTGD TB 20P": avg_value20, "GTGD TB 60P": avg_value60,
        "Volume ratio": volume_ratio, "Abnormal Volume": abnormal_volume,
        "Relative Strength 20P": rs20, "Relative Strength 60P": rs60, "Relative Strength 120P": rs120,
        "Risk-adjusted Momentum": (0.5 * ret20 / max(vol20, 0.01) + 0.5 * ret60 / max(vol60, 0.01)),
        "Signal Stability": signal_stability,
        "VCP Score": vcp_score, "VCP": vcp_label,
        "VCP Co hẹp 1": vcp_ranges[0], "VCP Co hẹp 2": vcp_ranges[1], "VCP Co hẹp 3": vcp_ranges[2],
        "VCP ATR 1": vcp_atrs[0], "VCP ATR 2": vcp_atrs[1], "VCP ATR 3": vcp_atrs[2],
        "VCP Điểm co hẹp": range_points, "VCP Điểm ATR": atr_points,
        "VCP Điểm khối lượng": volume_points, "VCP Điểm vị trí": proximity_points,
        "VCP Tỷ lệ KL": vol_dry_ratio,
        "Trên SMA50": bool(c.iloc[-1] > sma50),
        "Trên SMA100": bool(c.iloc[-1] > sma100),
    }

def score_cross_section(data):
    df = data.copy()

    # Lớp 1: cổ phiếu dẫn đầu - sức mạnh tương đối 60/120 phiên và xu hướng dài hạn.
    rs60_rank = df["Relative Strength 60P"].rank(pct=True).fillna(0)
    rs120_rank = df["Relative Strength 120P"].rank(pct=True).fillna(0)
    ret60_rank = df["Return 60P"].rank(pct=True).fillna(0)
    ret120_rank = df["Return 120P"].rank(pct=True).fillna(0)
    df["Điểm dẫn đầu"] = (
        0.35 * rs60_rank + 0.35 * rs120_rank +
        0.15 * ret60_rank + 0.15 * ret120_rank
    ) * 100
    trend_ok = (
        (df["Giá"] > df["SMA50"]) &
        (df["SMA50"] > df["SMA150"]) &
        (df["SMA50"] > df["SMA50 20P trước"])
    )
    leader_ok = (df["Điểm dẫn đầu"] >= 70) & trend_ok
    df["Lớp 1 - Dẫn đầu"] = np.where(leader_ok, "Dẫn đầu", "Chưa dẫn đầu")

    # Lớp 2: điểm mua - phân biệt breakout có xác nhận và nền tích lũy.
    breakout = (
        (df["Giá"] > df["Đỉnh 20P trước"]) &
        (df["KL breakout"] >= 1.5)
    )
    accumulation = (
        (df["Khoảng cách đỉnh 60P"] <= 0.10) &
        (df["VCP Score"] >= 50) &
        (df["VCP Tỷ lệ KL"] <= 1.05)
    )
    df["Lớp 2 - Điểm mua"] = np.select(
        [breakout, accumulation],
        ["Bứt phá có khối lượng", "Đang tích lũy"],
        default="Chưa có điểm mua rõ"
    )
    proximity_score = (1 - (df["Khoảng cách đỉnh 60P"] / 0.15).clip(0, 1)) * 100
    volume_score = (df["KL breakout"].clip(0, 2) / 2) * 100
    df["Điểm thiết lập"] = (
        0.50 * df["VCP Score"].fillna(0) +
        0.30 * proximity_score.fillna(0) +
        0.20 * volume_score.fillna(0)
    )

    # Lớp 3: rủi ro - biến động và mức giá đã kéo xa khỏi MA50.
    vol_rank = df["Volatility 20P"].rank(pct=True).fillna(1)
    extension = (df["Giá"] / df["SMA50"] - 1).replace([np.inf, -np.inf], np.nan)
    extension_penalty = ((extension - 0.10) / 0.20).clip(0, 1).fillna(1)
    df["Điểm an toàn"] = ((1 - vol_rank) * 60 + (1 - extension_penalty) * 40).clip(0, 100)
    risk_ok = (vol_rank <= 0.75) & (extension <= 0.20)
    risk_good = (vol_rank <= 0.50) & (extension <= 0.12)
    df["Lớp 3 - Rủi ro"] = np.select(
        [risk_good, risk_ok],
        ["Tốt", "Trung bình"],
        default="Cao"
    )

    # Overall score combines the three layers; it is a ranking score, not a probability.
    composite = (
        0.50 * (df["Điểm dẫn đầu"] / 100) +
        0.30 * (df["Điểm thiết lập"] / 100) +
        0.20 * (df["Điểm an toàn"] / 100)
    )
    df["Quant Score"] = ((composite - 0.5) * 200).clip(-100, 100).round(1)
    # Phân nhóm theo đúng mục tiêu sử dụng:
    # A: cổ phiếu dẫn đầu + breakout/tích lũy đạt chuẩn + rủi ro chấp nhận được.
    # B: xu hướng dài hạn tốt, RS dương và rủi ro chấp nhận được, nhưng chưa có điểm mua đẹp.
    # C: có ít nhất một dấu hiệu tích cực nhưng chưa đủ điều kiện A/B.
    rs_positive = (df["Relative Strength 60P"] > 0) | (df["Relative Strength 120P"] > 0)
    strong_setup = df["Lớp 2 - Điểm mua"].isin(["Bứt phá có khối lượng", "Đang tích lũy"])
    group_a = leader_ok & strong_setup & risk_ok
    group_b = trend_ok & rs_positive & (df["Điểm dẫn đầu"] >= 50) & risk_ok & ~strong_setup
    positive_hint = (
        trend_ok |
        rs_positive |
        (df["Return 60P"] > 0) |
        (df["VCP Score"] >= 45)
    )
    df["Nhóm"] = np.select(
        [group_a, group_b, positive_hint],
        ["A - Tiềm năng mạnh", "B - Đang tăng", "C - Theo dõi"],
        default="Không đạt"
    )
    df["Tín hiệu"] = np.select(
        [df["Nhóm"] == "A - Tiềm năng mạnh",
         df["Nhóm"] == "B - Đang tăng",
         df["Nhóm"] == "C - Theo dõi"],
        ["Tiềm năng mạnh", "Xu hướng tăng", "Theo dõi"],
        default="Chưa đạt"
    )
    group_order = {"A - Tiềm năng mạnh": 0, "B - Đang tăng": 1, "C - Theo dõi": 2, "Không đạt": 3}
    df["_group_order"] = df["Nhóm"].map(group_order)
    return (df.sort_values(["_group_order", "Quant Score"], ascending=[True, False])
              .drop(columns="_group_order").reset_index(drop=True))

def run_walk_forward(price_map, max_positions=10, cost_bps=15, market_frame=None):
    """Non-overlapping 20-session walk-forward test; signals use data available at rebalance close."""
    close_panel = pd.concat(
        {sym: frame["Close"].astype(float) for sym, frame in price_map.items()},
        axis=1
    ).sort_index()
    dates = close_panel.index
    lookback, holding = 120, 20
    rows, previous_weights = [], {}
    cost_rate = float(cost_bps) / 10000.0

    for i in range(lookback, len(dates) - holding, holding):
        date, exit_date = dates[i], dates[i + holding]
        records = []
        for sym, frame in price_map.items():
            hist = frame.loc[frame.index <= date].tail(160)
            market_hist = market_frame.loc[market_frame.index <= date] if market_frame is not None else None
            feature = make_features(sym, hist, market_hist)
            if feature is not None:
                records.append(feature)
        if not records:
            continue

        ranked = score_cross_section(pd.DataFrame(records))
        eligible = ranked[ranked["Nhóm"].isin(["A - Tiềm năng mạnh", "B - Đang tăng"]) & (ranked["Quant Score"] >= 15)].copy()
        eligible["_group_order"] = eligible["Nhóm"].map({"A - Tiềm năng mạnh": 0, "B - Đang tăng": 1})
        selected = (eligible.sort_values(["_group_order", "Quant Score"], ascending=[True, False])
                    .head(max_positions).drop(columns="_group_order").copy())

        current_weights = {}
        if not selected.empty:
            inv_vol = 1 / selected["Volatility 20P"].replace(0, np.nan)
            inv_vol = inv_vol.replace([np.inf, -np.inf], np.nan)
            if inv_vol.notna().any() and inv_vol.sum() > 0:
                weights = (inv_vol / inv_vol.sum()).fillna(0)
                current_weights = dict(zip(selected["Mã"], weights))

        # Cost uses one-way traded notional, including moves into/out of cash.
        all_symbols = set(previous_weights) | set(current_weights)
        traded = sum(abs(current_weights.get(x, 0.0) - previous_weights.get(x, 0.0))
                     for x in all_symbols) / 2.0
        transaction_cost = traded * cost_rate

        period_returns = []
        for sym, weight in current_weights.items():
            if weight <= 0 or sym not in close_panel.columns:
                continue
            p0, p1 = close_panel.at[date, sym], close_panel.at[exit_date, sym]
            if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                period_returns.append((weight, p1 / p0 - 1))
        invested_weight = sum(w for w, _ in period_returns)
        strategy_return = (
            sum(w * ret for w, ret in period_returns) -
            transaction_cost
        )
        # Equal-weight all available universe names is a simple reference, not VN-Index.
        base = close_panel.loc[date]
        future = close_panel.loc[exit_date]
        valid = base.notna() & future.notna() & (base > 0)
        benchmark_return = (future[valid] / base[valid] - 1).mean() if valid.any() else np.nan

        rows.append({
            "Ngày tái cân bằng": date,
            "Ngày kết thúc": exit_date,
            "Số mã nắm giữ": len(period_returns),
            "Tỷ trọng đầu tư": invested_weight,
            "Lợi suất chiến lược": strategy_return,
            "Lợi suất rổ đều trọng số": benchmark_return,
            "Chi phí ước tính": transaction_cost,
            "Số mã chọn": ", ".join(current_weights.keys())
        })
        previous_weights = current_weights

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["NAV chiến lược"] = (1 + result["Lợi suất chiến lược"].fillna(0)).cumprod()
    result["NAV rổ tham chiếu"] = (1 + result["Lợi suất rổ đều trọng số"].fillna(0)).cumprod()
    return result


def performance_stats(returns, periods_per_year=252 / 20):
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if len(r) == 0:
        return {}
    nav = (1 + r).cumprod()
    years = len(r) / periods_per_year
    cagr = nav.iloc[-1] ** (1 / years) - 1 if years > 0 and nav.iloc[-1] > 0 else np.nan
    drawdown = nav / nav.cummax() - 1
    vol = r.std(ddof=1) * np.sqrt(periods_per_year) if len(r) > 1 else np.nan
    sharpe = (r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year)
              if len(r) > 1 and r.std(ddof=1) > 0 else np.nan)
    return {
        "CAGR": cagr,
        "MaxDD": drawdown.min(),
        "Volatility": vol,
        "Sharpe": sharpe,
        "Win rate": (r > 0).mean(),
        "Periods": len(r)
    }

st.info(
    "Nguồn giá: Yahoo Finance (mã .VN), không cần tài khoản chứng khoán. "
    "Rổ nghiên cứu gồm cả cổ phiếu vốn hóa vừa; không đặt ngưỡng vốn hóa tối thiểu. "
    "Điểm hiện tại là điểm nhân tố thống kê tương đối trong rổ, KHÔNG phải xác suất sinh lời. "
    "Backtest hiện có chỉ là kiểm định sơ bộ, chưa phải xác nhận hiệu quả đầu tư."
)

m1, m2, m3 = st.columns(3)
m1.metric("Vốn mô phỏng", f"{capital:,.0f} đ")
m2.metric("Rổ đầu vào", "60 mã lớn và vừa")
m3.metric("Kỳ nắm giữ nghiên cứu", "20–60 phiên")

if st.button("🔄 Cập nhật dữ liệu ngay", type="primary"):
    load_prices.clear()

@st.cache_data(ttl=1800, show_spinner=False)
def load_market_index():
    # Try Yahoo first, then VNDirect's public daily chart endpoint as fallback.
    for ticker in ["^VNINDEX.VN", "^VNINDEX", "VNINDEX.VN"]:
        try:
            raw = yf.download(
                ticker, period="2y", interval="1d", auto_adjust=False,
                progress=False, threads=False, timeout=8, group_by="column"
            )
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                close = None
                for level in range(raw.columns.nlevels):
                    vals = raw.columns.get_level_values(level)
                    if "Close" in vals:
                        close = raw.xs("Close", axis=1, level=level)
                        break
                if close is None:
                    continue
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                out = close.rename("Close").to_frame()
            elif "Close" in raw.columns:
                out = raw[["Close"]].copy()
            else:
                continue
            out["Close"] = pd.to_numeric(out["Close"], errors="coerce")
            out = out.dropna()
            out = out[~out.index.duplicated(keep="last")].sort_index()
            if len(out) >= 100:
                out.attrs["source"] = "Yahoo Finance"
                return out
        except Exception:
            continue

    # Fallback: VNDirect DChart provides daily VNINDEX bars without a brokerage login.
    try:
        import requests
        end_ts = int(time.time())
        start_ts = end_ts - 800 * 24 * 60 * 60
        response = requests.get(
            "https://dchart-api.vndirect.com.vn/dchart/history",
            params={"resolution": "D", "symbol": "VNINDEX", "from": start_ts, "to": end_ts},
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://dchart.vndirect.com.vn/"
            },
            timeout=8
        )
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and payload.get("s") == "ok":
            timestamps = payload.get("t", [])
            closes = payload.get("c", [])
            if len(timestamps) == len(closes) and len(closes) >= 100:
                idx = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Asia/Ho_Chi_Minh").tz_localize(None).normalize()
                out = pd.DataFrame({"Close": pd.to_numeric(closes, errors="coerce")}, index=idx)
                out = out.dropna()
                out = out[~out.index.duplicated(keep="last")].sort_index()
                if len(out) >= 100:
                    out.attrs["source"] = "VNDirect"
                    return out
    except Exception:
        pass
    return pd.DataFrame()


with st.status("Đang tải dữ liệu giá cho 60 mã…", expanded=False) as load_status:
    price_map, failed = load_prices(tuple(UNIVERSE))
    load_status.update(label=f"Đã tải dữ liệu {len(price_map)}/{len(UNIVERSE)} mã. Đang kiểm tra VN-Index…")
    market_frame = load_market_index()
    load_status.update(label=f"Hoàn tất tải dữ liệu: {len(price_map)}/{len(UNIVERSE)} mã.", state="complete")

records = [x for sym, frame in price_map.items() if (x := make_features(sym, frame, market_frame)) is not None]
if not records:
    st.error("Chưa tải được dữ liệu. Nguồn Yahoo Finance có thể giới hạn truy cập hoặc thiếu dữ liệu cho các mã.")
    st.stop()

rank = score_cross_section(pd.DataFrame(records))
vol_rank = rank["Volatility 20P"].rank(pct=True, method="average")
rank["Đánh giá Volatility"] = np.select(
    [vol_rank <= 0.50, vol_rank <= 0.75, vol_rank > 0.75],
    ["Tốt", "Trung bình", "Xấu"], default="—"
)
for rs_col, eval_col in [("Relative Strength 20P", "Đánh giá sức mạnh 20P"), ("Relative Strength 60P", "Đánh giá sức mạnh 60P")]:
    rs_rank = rank[rs_col].rank(pct=True, method="average")
    rank[eval_col] = np.select(
        [rs_rank >= 0.75, rs_rank >= 0.25],
        ["Tốt", "Trung bình"], default="Xấu"
    )
    rank.loc[rank[rs_col].isna(), eval_col] = "—"
if market_frame is not None and not market_frame.empty:
    market_close = market_frame["Close"].dropna()
    market_last = market_close.iloc[-1]
    market_sma50 = market_close.rolling(50).mean().iloc[-1]
    market_sma200 = market_close.rolling(200).mean().iloc[-1]
    market_ret20 = market_close.pct_change(20).iloc[-1]
    market_regime = ("Tích cực" if market_last > market_sma50 and market_sma50 > market_sma200
                     else ("Tiêu cực" if market_last < market_sma50 and market_sma50 < market_sma200
                           else "Trung tính"))
else:
    market_regime = "Thiếu dữ liệu VN-Index"
rs_available = int(rank["Relative Strength 20P"].notna().sum())
rs60_available = int(rank["Relative Strength 60P"].notna().sum())
if market_frame is None or market_frame.empty or rs_available == 0:
    st.warning("Chưa tải được dữ liệu lịch sử VN-Index từ Yahoo Finance; RS 20P/60P tạm thời không thể tính. Kiểm tra trạng thái nguồn dữ liệu.")
else:
    index_source = market_frame.attrs.get("source", "Nguồn dự phòng")
    st.success(f"VN-Index đã tải {len(market_frame)} phiên từ {index_source} • RS 20P: {rs_available}/{len(rank)} mã • RS 60P: {rs60_available}/{len(rank)} mã")
st.caption(f"Trạng thái VN-Index: {market_regime}")
rank.insert(0, "Hạng Quant", np.arange(1, len(rank) + 1))
latest = pd.to_datetime(rank["Ngày dữ liệu"]).max()
st.caption(f"Dữ liệu mới nhất trong tập mã: {latest:%d/%m/%Y} • Tải được {len(price_map)}/{len(UNIVERSE)} mã • Cache 30 phút")

# Top 20 chỉ gồm nhóm A/B; nhóm C chỉ để theo dõi và không đưa vào shortlist.
eligible = rank[
    rank["Nhóm"].isin(["A - Tiềm năng mạnh", "B - Đang tăng"]) &
    (rank["Giá"] > rank["SMA50"]) &
    (rank["Quant Score"] >= 15)
].copy()
eligible["_group_order"] = eligible["Nhóm"].map({"A - Tiềm năng mạnh": 0, "B - Đang tăng": 1})
eligible = eligible.sort_values(["_group_order", "Quant Score"], ascending=[True, False]).drop(columns="_group_order")
eligible["Hạng Quant"] = np.arange(1, len(eligible) + 1)
top20 = eligible.head(20).copy()

tab1, tab2, tab3 = st.tabs(["🏆 Top 20 Quant", "🧪 Phương pháp", "📊 Walk-forward Backtest"])
with tab1:
    st.subheader("Top 20 cổ phiếu tiềm năng")
    st.caption(f"Trạng thái thị trường: {market_regime}")
    group_counts = rank["Nhóm"].value_counts()
    st.caption(f"Phân nhóm toàn bộ rổ: A {int(group_counts.get('A - Tiềm năng mạnh', 0))} mã • B {int(group_counts.get('B - Đang tăng', 0))} mã • C {int(group_counts.get('C - Theo dõi', 0))} mã.")
    st.caption(f"Top 20 chỉ lấy nhóm A trước, B sau; yêu cầu giá trên MA50 và Quant Score >= 15. Nhóm C và mã không đạt bị loại khỏi Top 20.")
    show = top20[["Hạng Quant", "Mã", "Giá", "Nhóm", "Quant Score",
                  "Lớp 1 - Dẫn đầu", "Lớp 2 - Điểm mua", "Lớp 3 - Rủi ro",
                  "Đánh giá sức mạnh 60P", "VCP", "GTGD TB 20P"]].copy()
    show["Giá"] = show["Giá"].map(lambda x: f"{x:,.0f}")
    show["GTGD TB 20P"] = show["GTGD TB 20P"].map(lambda x: f"{x:,.0f}")
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.download_button("Tải Top 20 CSV", top20.to_csv(index=False).encode("utf-8-sig"),
                       "vns_quant_top20.csv", "text/csv")
with tab2:
    st.markdown("""
    **VNS Quant - mô hình 3 lớp**

    **Lớp 1 - Tìm cổ phiếu dẫn đầu (50%):** sức mạnh tương đối so với VN-Index trong 60 và 120 phiên, kết hợp hiệu suất 60/120 phiên. Cổ phiếu cần có giá trên SMA50, SMA50 trên SMA150 và SMA50 đang đi lên.

    **Lớp 2 - Tìm điểm mua (30%):**
    - Bứt phá: giá vượt đỉnh 20 phiên trước và khối lượng phiên hiện tại ít nhất 1,5 lần bình quân 20 phiên.
    - Tích lũy: giá cách đỉnh 60 phiên không quá 10%, VCP từ 50 điểm và khối lượng 10 phiên gần nhất co lại so với 10 phiên trước.
    - Nếu chưa có hai trạng thái trên, chưa xem là điểm mua rõ.

    **Lớp 3 - Kiểm soát rủi ro (20%):** đánh giá biến động tương đối và độ xa của giá so với SMA50. Rủi ro cao không tự động có nghĩa cổ phiếu xấu, nhưng không được xếp nhóm A/B.

    **Phân nhóm:** A - Tiềm năng mạnh = cổ phiếu dẫn đầu + breakout có xác nhận hoặc tích lũy đạt chuẩn + rủi ro chấp nhận được. B - Đang tăng = xu hướng MA50/MA150 tốt, RS 60 hoặc 120 phiên dương, Điểm dẫn đầu >= 50 và rủi ro chấp nhận được, nhưng chưa có setup mua rõ. C - Theo dõi = có ít nhất một dấu hiệu tích cực nhưng chưa đủ A/B. Mã không có dấu hiệu tích cực được gắn "Không đạt". Top 20 chỉ lấy A/B. Quant Score là điểm xếp hạng, không phải xác suất tăng giá.

    **Market Regime:** trạng thái VN-Index dựa trên vị trí so với SMA50/SMA200 và thứ tự hai đường trung bình; hiển thị để tham khảo bối cảnh thị trường.

    **Lưu ý kiểm định:** backtest chỉ chọn nhóm A/B tại từng thời điểm tái cân bằng. Cần kiểm định riêng hiệu quả nhóm A, nhóm B và toàn mô hình; rổ mã cố định có survivorship bias, chưa có dữ liệu point-in-time và chưa mô phỏng đầy đủ thuế, phí, trượt giá.
    """)
    st.write(f"Mã tải thành công: {len(price_map)}/{len(UNIVERSE)}")
    if failed:
        st.write("Mã thiếu dữ liệu: " + ", ".join(failed))

st.caption("VNS Quant 4.0 • Bản thử nghiệm nghiên cứu • Không tự động đặt lệnh")


with tab3:
    st.subheader("Kiểm định cuốn chiếu 20 phiên")
    st.caption(
        "Mỗi lần tái cân bằng, mô hình chỉ dùng dữ liệu có sẵn đến ngày đó để chọn tối đa "
        "số mã đã thiết lập; sau đó đo lợi suất 20 phiên tiếp theo. Các giai đoạn không chồng lấn."
    )
    cost_bps = st.number_input(
        "Chi phí giao dịch giả định mỗi chiều (điểm cơ bản)",
        min_value=0, max_value=100, value=15, step=5,
        help="15 bps = 0,15% trên giá trị giao dịch mỗi chiều; đây là giả định, không phải báo giá phí thực tế."
    )
    if st.button("▶️ Chạy walk-forward backtest", type="primary"):
        bt = run_walk_forward(price_map, max_positions=max_positions, cost_bps=cost_bps, market_frame=market_frame)
        if bt.empty:
            st.warning("Chưa đủ dữ liệu lịch sử để kiểm định. Cần tối thiểu khoảng 140 phiên.")
        else:
            strat = performance_stats(bt["Lợi suất chiến lược"])
            bench = performance_stats(bt["Lợi suất rổ đều trọng số"])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("CAGR chiến lược", f"{strat.get('CAGR', np.nan):.1%}" if pd.notna(strat.get("CAGR", np.nan)) else "—")
            c2.metric("Max drawdown", f"{strat.get('MaxDD', np.nan):.1%}" if pd.notna(strat.get("MaxDD", np.nan)) else "—")
            c3.metric("Sharpe", f"{strat.get('Sharpe', np.nan):.2f}" if pd.notna(strat.get("Sharpe", np.nan)) else "—")
            c4.metric("Số kỳ kiểm định", f"{strat.get('Periods', 0):.0f}")
            b1, b2, b3 = st.columns(3)
            b1.metric("CAGR rổ đều trọng số", f"{bench.get('CAGR', np.nan):.1%}" if pd.notna(bench.get("CAGR", np.nan)) else "—")
            b2.metric("Tỷ lệ kỳ dương", f"{strat.get('Win rate', np.nan):.1%}" if pd.notna(strat.get("Win rate", np.nan)) else "—")
            b3.metric("Biến động năm hóa", f"{strat.get('Volatility', np.nan):.1%}" if pd.notna(strat.get("Volatility", np.nan)) else "—")
            chart = bt.set_index("Ngày kết thúc")[["NAV chiến lược", "NAV rổ tham chiếu"]]
            st.line_chart(chart, use_container_width=True)
            st.dataframe(bt, use_container_width=True, hide_index=True)
            st.download_button(
                "Tải kết quả backtest CSV",
                bt.to_csv(index=False).encode("utf-8-sig"),
                "vns_quant_walk_forward.csv", "text/csv"
            )
            st.caption(
                "Lưu ý: kết quả chỉ là kiểm định sơ bộ trên dữ liệu Yahoo Finance hiện có; "
                "rổ mã cố định hiện tại có survivorship bias, chưa có dữ liệu point-in-time, "
                "chưa mô phỏng đầy đủ thuế, phí thực tế, trượt giá, thanh khoản và giới hạn giá. "
                "Rổ đều trọng số chỉ là mốc tham chiếu nội bộ, không phải VN-Index. "
                "Không dùng kết quả này làm cam kết hoặc tín hiệu mua bán."
            )
    else:
        st.info("Nhấn nút để chạy kiểm định trên dữ liệu lịch sử đang tải. Backtest chỉ chạy khi anh chủ động yêu cầu.")
