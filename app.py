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

def make_features(symbol, frame, market_frame=None):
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
        market_ret20 = market_ret20_series.iloc[-1]
        market_ret60 = market_ret60_series.iloc[-1]
        rs20 = ret20 - market_ret20 if pd.notna(market_ret20) else np.nan
        rs60 = ret60 - market_ret60 if pd.notna(market_ret60) else np.nan

    # Approximate VCP: three contracting 15-session ranges, volume dry-up, price near 20-session high.
    ranges = []
    for end in [len(frame) - 30, len(frame) - 15, len(frame)]:
        seg = frame.iloc[end - 15:end]
        seg_close = seg["Close"].astype(float).mean()
        ranges.append((seg["High"].astype(float).max() - seg["Low"].astype(float).min()) / max(seg_close, 1))
    contraction_points = (25 if ranges[0] > ranges[1] else 0) + (25 if ranges[1] > ranges[2] else 0)
    vol_dry_ratio = v.tail(10).mean() / max(v.iloc[-20:-10].mean(), 1)
    volume_points = float(np.clip((1.2 - vol_dry_ratio) / 0.6, 0, 1) * 25)
    high20 = frame["High"].astype(float).tail(20).max()
    distance_from_high = max(high20 - c.iloc[-1], 0) / max(high20, 1)
    proximity_points = float(np.clip((0.10 - distance_from_high) / 0.07, 0, 1) * 25)
    vcp_score = contraction_points + volume_points + proximity_points
    vcp_label = "Tốt" if vcp_score >= 70 else ("Theo dõi" if vcp_score >= 50 else "Chưa rõ")
    return {
        "Mã": symbol, "Giá": c.iloc[-1], "Ngày dữ liệu": c.index[-1],
        "Return 5P": ret5, "Return 20P": ret20, "Return 60P": ret60,
        "SMA20": sma20, "SMA50": sma50, "SMA100": sma100, "ATR14": atr14,
        "Volatility 20P": vol20, "Volatility 60P": vol60,
        "GTGD TB 20P": avg_value20, "GTGD TB 60P": avg_value60,
        "Volume ratio": volume_ratio, "Abnormal Volume": abnormal_volume,
        "Relative Strength 20P": rs20, "Relative Strength 60P": rs60,
        "Risk-adjusted Momentum": (0.5 * ret20 / max(vol20, 0.01) + 0.5 * ret60 / max(vol60, 0.01)),
        "Signal Stability": signal_stability,
        "VCP Score": vcp_score, "VCP": vcp_label,
        "VCP Co hẹp 1": ranges[0], "VCP Co hẹp 2": ranges[1], "VCP Co hẹp 3": ranges[2],
        "VCP Tỷ lệ KL": vol_dry_ratio,
        "Trên SMA50": bool(c.iloc[-1] > sma50),
        "Trên SMA100": bool(c.iloc[-1] > sma100),
    }

def score_cross_section(data):
    df = data.copy()
    # Six core factors: Momentum 25%, Trend 20%, Relative Strength 20%,
    # Liquidity 15%, Risk-adjusted Momentum 10%, VCP 10%.
    df["F_momentum"] = 0.55 * safe_zscore(df["Return 20P"]) + 0.45 * safe_zscore(df["Return 60P"])
    df["F_trend"] = 0.55 * safe_zscore(df["Giá"] / df["SMA50"] - 1) + 0.45 * safe_zscore(df["Giá"] / df["SMA100"] - 1)
    df["F_relative_strength"] = 0.55 * safe_zscore(df["Relative Strength 20P"]) + 0.45 * safe_zscore(df["Relative Strength 60P"])
    df["F_liquidity"] = 0.65 * safe_zscore(np.log1p(df["GTGD TB 20P"])) + 0.20 * safe_zscore(df["Volume ratio"]) + 0.15 * safe_zscore(df["Abnormal Volume"])
    df["F_risk_adjusted"] = safe_zscore(df["Risk-adjusted Momentum"])
    df["F_vcp"] = safe_zscore(df["VCP Score"])
    composite = (
        0.25 * df["F_momentum"] + 0.20 * df["F_trend"] +
        0.20 * df["F_relative_strength"] + 0.15 * df["F_liquidity"] +
        0.10 * df["F_risk_adjusted"] + 0.10 * df["F_vcp"]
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


def apply_two_stage_selection(data, min_quant_score=20):
    """Candidate filter for a broader large/mid-cap universe."""
    df = data.copy()
    vol = pd.to_numeric(df["Volatility 20P"], errors="coerce")
    vol_cutoff = vol[vol > 0].quantile(0.75)
    if not np.isfinite(vol_cutoff):
        vol_cutoff = np.inf
    df["Ngưỡng Volatility P75"] = vol_cutoff
    df["Đạt bộ lọc"] = (
        (df["Quant Score"] >= min_quant_score) &
        (df["Return 20P"] > 0) &
        (df["Giá"] > df["SMA20"]) &
        (df["Trên SMA50"]) &
        (vol > 0) & (vol <= vol_cutoff)
    )
    # Positive signals are prioritized, not used as a hard exclusion.
    df["Ưu tiên tín hiệu"] = df["Tín hiệu"].isin(["Tích cực", "Tích cực mạnh"]).astype(int)
    df["Điểm hiệu quả rủi ro"] = (
        df["Quant Score"].clip(lower=0) / vol.clip(lower=0.05)
    ).replace([np.inf, -np.inf], np.nan)
    candidates = df[df["Đạt bộ lọc"]].copy()
    candidates = candidates.sort_values(
        ["Ưu tiên tín hiệu", "VCP Score", "Điểm hiệu quả rủi ro", "Quant Score"],
        ascending=[False, False, False, False]
    ).reset_index(drop=True)
    candidates.insert(0, "Hạng hiệu quả RR", np.arange(1, len(candidates) + 1))
    return df, candidates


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
        _, candidates = apply_two_stage_selection(ranked)
        selected = candidates.head(max_positions).copy()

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
                progress=False, threads=False, timeout=25, group_by="column"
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
            timeout=20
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


with st.spinner("Đang tải dữ liệu giá công khai… lần đầu có thể mất vài phút."):

    price_map, failed = load_prices(tuple(UNIVERSE))
    market_frame = load_market_index()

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
rank, candidates = apply_two_stage_selection(rank)
latest = pd.to_datetime(rank["Ngày dữ liệu"]).max()
st.caption(f"Dữ liệu mới nhất trong tập mã: {latest:%d/%m/%Y} • Tải được {len(price_map)}/{len(UNIVERSE)} mã • Cache 30 phút")

top20 = rank[rank["Trên SMA50"]].sort_values("Quant Score", ascending=False).head(20).copy()
eligible = candidates.head(max_positions).copy()
if not eligible.empty:
    inv_vol = 1 / eligible["Volatility 20P"].replace(0, np.nan)
    weights = (inv_vol / inv_vol.sum()).fillna(1 / len(eligible))
    eligible["Tỷ trọng mô phỏng"] = weights
    eligible["Vốn phân bổ"] = weights * capital
    eligible["Số cổ phiếu ước tính"] = (eligible["Vốn phân bổ"] / eligible["Giá"]).fillna(0).astype(int)
    # ATR-based illustrative levels: entry reference = latest close; stop = 2 ATR below; target = 3 ATR above.
    eligible["Giá mua tham khảo"] = eligible["Giá"]
    eligible["Giá cắt lỗ tham khảo"] = eligible["Giá"] - 2 * eligible["ATR14"]
    eligible["Giá chốt lời tham khảo"] = eligible["Giá"] + 3 * eligible["ATR14"]

tab1, tab2, tab3, tab4 = st.tabs(["🏆 Top 20 Quant", "💼 Danh mục mô phỏng", "🧪 Phương pháp", "📊 Walk-forward Backtest"])
with tab1:
    st.subheader("Top 20 theo Quant Score")
    st.caption(f"Trạng thái thị trường: {market_regime}")
    st.caption("Quant Score xếp hạng tổng hợp; danh sách đạt bộ lọc hai tầng được xếp riêng theo hiệu quả rủi ro.")
    show = top20[["Hạng Quant", "Mã", "Giá", "Quant Score",
                  "Đánh giá sức mạnh 20P", "Đánh giá sức mạnh 60P",
                  "Tín hiệu", "VCP", "Đánh giá Volatility",
                  "Return 20P", "Return 60P", "GTGD TB 20P", "Trên SMA50"]].copy()
    for col in ["Return 20P", "Return 60P"]:
        show[col] = show[col].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
    show["Giá"] = show["Giá"].map(lambda x: f"{x:,.0f}")
    show["GTGD TB 20P"] = show["GTGD TB 20P"].map(lambda x: f"{x:,.0f}")
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.subheader(f"Danh sách đạt bộ lọc hai tầng: {len(candidates)} mã")
    if candidates.empty:
        st.warning("Hiện chưa có mã nào đạt bộ lọc ứng viên. Kiểm tra ngày dữ liệu và các chỉ báo trước khi thay đổi thêm tiêu chí.")
    else:
        st.dataframe(
            candidates[["Hạng hiệu quả RR", "Mã", "Quant Score", "VCP", "Điểm hiệu quả rủi ro",
                        "Tín hiệu", "Return 20P", "Return 60P", "Đánh giá Volatility", "Trên SMA50"]],
            use_container_width=True, hide_index=True
        )
        st.download_button("Tải danh sách đạt bộ lọc CSV",
                           candidates.to_csv(index=False).encode("utf-8-sig"),
                           "vns_quant_filtered.csv", "text/csv")
    st.download_button("Tải Top 20 CSV", top20.to_csv(index=False).encode("utf-8-sig"),
                       "vns_quant_top20.csv", "text/csv")
with tab2:
    st.subheader("Danh mục mô phỏng tối đa 10 mã")
    st.caption("Bộ lọc ứng viên: Quant Score ≥ 20, Return 20P dương, giá trên MA20 và MA50 và Volatility 20P không vượt phân vị 75% của rổ. Tín hiệu tích cực được ưu tiên khi xếp hạng; Return 60P là thông tin xác nhận, không còn là điều kiện loại cứng.")
    if eligible.empty:
        st.warning("Chưa có mã nào đồng thời nằm trong Top 20, có điểm dương và trên SMA50.")
    else:
        view = eligible[["Mã", "Giá", "Giá mua tham khảo", "Giá cắt lỗ tham khảo",
                         "Giá chốt lời tham khảo", "ATR14", "Quant Score", "VCP",
                         "Tỷ trọng mô phỏng", "Vốn phân bổ", "Số cổ phiếu ước tính"]].copy()
        view["Tỷ trọng mô phỏng"] = view["Tỷ trọng mô phỏng"].map(lambda x: f"{x:.1%}")
        for col in ["Giá", "Giá mua tham khảo", "Giá cắt lỗ tham khảo", "Giá chốt lời tham khảo", "ATR14", "Vốn phân bổ"]:
            view[col] = view[col].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.metric("Tổng vốn phân bổ", f"{eligible['Vốn phân bổ'].sum():,.0f} đ")
        st.metric("Tiền mặt còn lại", f"{capital - eligible['Vốn phân bổ'].sum():,.0f} đ")
    st.caption("Cách tính mức giá tham khảo ATR(14): giá mua tham chiếu = giá đóng cửa mới nhất; cắt lỗ = giá mua − 2×ATR; chốt lời = giá mua + 3×ATR. Đây là mức mô phỏng theo biến động lịch sử, không phải khuyến nghị hay lệnh giao dịch. Chưa tính phí, thuế, trượt giá, lô giao dịch, biên độ, room và giới hạn thanh khoản.")
with tab3:
    st.markdown("""
    **Sáu nhóm nhân tố cốt lõi VNS Quant 4.0**
    - Momentum (25%): lợi suất 20 và 60 phiên.
    - Trend (20%): vị trí giá so với SMA50 và SMA100.
    - Relative Strength (20%): lợi suất vượt trội so với VN-Index trong 20 và 60 phiên.
    - Liquidity (15%): giá trị giao dịch bình quân, tỷ lệ khối lượng gần đây và khối lượng bất thường.
    - Risk-adjusted Momentum (10%): momentum điều chỉnh theo biến động giá.
    - VCP (10%): điểm nhận diện co hẹp, khô khối lượng và giá gần đỉnh.
    Tổng trọng số: 100%. Reversal và Signal Stability không còn đóng góp vào Quant Score; các phép đo phụ này không hiển thị trong bảng Top 20.

    **Market Regime:** trạng thái VN-Index dựa trên vị trí so với SMA50/SMA200 và thứ tự hai đường trung bình; đây là bộ lọc bối cảnh, chưa tự động thay đổi tỷ trọng danh mục.
    Điểm được chuẩn hóa tương đối giữa các mã có dữ liệu trong lần chạy; không phải xác suất tăng giá.

    **Bộ lọc hai tầng hiện tại**
    1. Chất lượng: Quant Score từ 20, Return 20P dương, giá trên MA20 và MA50.
    2. Rủi ro: Volatility 20P không vượt phân vị 75% của rổ đang có dữ liệu.
    3. Xếp hạng: ưu tiên tín hiệu tích cực, VCP Score, rồi hiệu quả rủi ro.\n\n     **VCP (bản nhận diện định lượng sơ bộ):** so sánh biên độ High-Low của ba đoạn 15 phiên liên tiếp, độ khô khối lượng 10 phiên gần nhất so với 10 phiên trước và khoảng cách giá tới đỉnh 20 phiên. VCP Score 0–100 chỉ hỗ trợ sàng lọc, không thay thế xác nhận mẫu hình trên biểu đồ và không tự phát lệnh mua.

    **Lưu ý kiểm định:** bộ lọc được áp dụng trong backtest cuốn chiếu, nhưng vẫn cần dữ liệu point-in-time, kiểm tra survivorship/look-ahead bias và mô phỏng đầy đủ phí, thuế, trượt giá trước khi đánh giá hiệu quả thực tế.
    """)
    st.write(f"Mã tải thành công: {len(price_map)}/{len(UNIVERSE)}")
    st.write(f"Mã đạt bộ lọc hai tầng hiện tại: {len(candidates)}")
    if failed:
        st.write("Mã thiếu dữ liệu: " + ", ".join(failed))

st.caption("VNS Quant 4.0 • Bản thử nghiệm nghiên cứu • Không tự động đặt lệnh")


with tab4:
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
