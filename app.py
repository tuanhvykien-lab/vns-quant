import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="VNS Quant 4.0", page_icon="📈", layout="wide")

# Dynamic market-wide stock universe from KBS public market endpoint.
import requests

@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_market_universe():
    """Read KBS exchange lists and tolerate common nested API response shapes."""
    symbols_by_exchange = {}
    errors = []

    def extract_symbols(node):
        found = set()
        if isinstance(node, dict):
            for key in ("sb", "symbol", "code", "ticker", "stockCode", "StockSymbol"):
                value = node.get(key)
                if isinstance(value, str):
                    code = value.strip().upper()
                    if len(code) == 3 and code.isalpha():
                        found.add(code)
            for value in node.values():
                if isinstance(value, (dict, list)):
                    found.update(extract_symbols(value))
        elif isinstance(node, list):
            for item in node:
                found.update(extract_symbols(item))
        elif isinstance(node, str):
            code = node.strip().upper()
            if len(code) == 3 and code.isalpha():
                found.add(code)
        return found

    for exchange in ("HOSE", "HNX", "UPCOM"):
        url = f"https://kbbuddywts.kbsec.com.vn/iis-server/investment/index/{exchange}/stocks"
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
                timeout=20,
            )
            response.raise_for_status()
            exchange_symbols = extract_symbols(response.json())
            if exchange_symbols:
                symbols_by_exchange[exchange] = sorted(exchange_symbols)
            else:
                symbols_by_exchange[exchange] = []
                errors.append(exchange)
        except Exception:
            symbols_by_exchange[exchange] = []
            errors.append(exchange)

    all_symbols = sorted(set().union(*[set(v) for v in symbols_by_exchange.values()]))
    return all_symbols, errors, {k: len(v) for k, v in symbols_by_exchange.items()}

UNIVERSE, universe_errors, universe_counts = load_market_universe()

st.title("📈 VNS Quant 4.0")
st.caption("Growth Stock Screen • HOSE + HNX + UPCoM • lọc thanh khoản toàn thị trường")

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
    batch_size = 40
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
    if len(c) < 150 or c.iloc[-1] <= 0:
        return None
    ret5 = c.pct_change(5).iloc[-1]
    ret20 = c.pct_change(20).iloc[-1]
    ret60 = c.pct_change(60).iloc[-1]
    ret120 = c.pct_change(120).iloc[-1]
    sma20 = c.rolling(20).mean().iloc[-1]
    sma50_series = c.rolling(50).mean()
    sma50 = sma50_series.iloc[-1]
    sma50_20ago = sma50_series.iloc[-21] if len(sma50_series) >= 21 else np.nan
    sma50_60ago = sma50_series.iloc[-61] if len(sma50_series) >= 61 else np.nan
    sma100 = c.rolling(100).mean().iloc[-1]
    sma150 = c.rolling(150).mean().iloc[-1]
    high60_prev = frame["High"].astype(float).iloc[-61:-1].max()
    high60 = frame["High"].astype(float).tail(60).max()
    distance_high60 = max(high60 - c.iloc[-1], 0) / max(high60, 1)
    breakout_volume_ratio = v.iloc[-1] / max(v.iloc[-21:-1].mean(), 1) if len(v) >= 21 else np.nan
    prev_close = c.shift(1)
    true_range = pd.concat([
        frame["High"].astype(float) - frame["Low"].astype(float),
        (frame["High"].astype(float) - prev_close).abs(),
        (frame["Low"].astype(float) - prev_close).abs()
    ], axis=1).max(axis=1)
    atr14 = true_range.rolling(14).mean().iloc[-1]
    daily_returns = c.pct_change()
    vol20 = daily_returns.rolling(20).std().iloc[-1] * np.sqrt(252)
    vol60 = daily_returns.rolling(60).std().iloc[-1] * np.sqrt(252)
    rolling_peak60 = c.rolling(60, min_periods=20).max()
    drawdown60 = (c / rolling_peak60 - 1).tail(60).min()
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

    # Strict quantitative VCP candidate check over 120 sessions.
    high_series = frame["High"].astype(float)
    low_series = frame["Low"].astype(float)
    prev_c = c.shift(1)
    tr_series = pd.concat([
        high_series - low_series,
        (high_series - prev_c).abs(),
        (low_series - prev_c).abs()
    ], axis=1).max(axis=1)
    vcp_ranges, vcp_atrs = [], []
    for start_idx in [len(frame)-120, len(frame)-80, len(frame)-40]:
        seg = frame.iloc[start_idx:start_idx+40]
        base = max(seg["Close"].astype(float).mean(), 1)
        vcp_ranges.append(float((seg["High"].max()-seg["Low"].min())/base))
        vcp_atrs.append(float(tr_series.iloc[start_idx:start_idx+40].mean()/base))
    range_contracts = all(b <= a*0.95 for a,b in zip(vcp_ranges[:-1],vcp_ranges[1:]))
    atr_contracts = all(b <= a*0.95 for a,b in zip(vcp_atrs[:-1],vcp_atrs[1:]))

    # Detect confirmed local swing highs/lows (5-session neighborhood), then
    # measure the last three peak-to-trough pullbacks. Their depths must shrink.
    pivots = []
    for i in range(5, len(frame)-5):
        h_window = high_series.iloc[i-5:i+6]
        l_window = low_series.iloc[i-5:i+6]
        if high_series.iloc[i] >= h_window.max():
            pivots.append((i, "H", float(high_series.iloc[i])))
        if low_series.iloc[i] <= l_window.min():
            pivots.append((i, "L", float(low_series.iloc[i])))
    pivots.sort(key=lambda x: x[0])
    alternating = []
    for pivot in pivots:
        if alternating and alternating[-1][1] == pivot[1]:
            if (pivot[1] == "H" and pivot[2] > alternating[-1][2]) or (pivot[1] == "L" and pivot[2] < alternating[-1][2]):
                alternating[-1] = pivot
        else:
            alternating.append(pivot)
    pullback_depths = []
    for j in range(len(alternating)-1):
        first, second = alternating[j], alternating[j+1]
        if first[1] == "H" and second[1] == "L" and first[2] > 0:
            pullback_depths.append((first[2]-second[2])/first[2])
    last_pullbacks = pullback_depths[-3:]
    pullback_contracts = bool(
        len(last_pullbacks) == 3 and
        last_pullbacks[1] <= last_pullbacks[0]*0.90 and
        last_pullbacks[2] <= last_pullbacks[1]*0.90
    )
    vol_dry_ratio = v.tail(20).mean()/max(v.iloc[-60:-20].mean(),1)
    high120 = high_series.tail(120).max()
    distance_from_high = max(high120-c.iloc[-1],0)/max(high120,1)
    trend_for_vcp = bool(pd.notna(sma150) and pd.notna(sma50_20ago) and c.iloc[-1]>sma50>sma150 and sma50>sma50_20ago)
    volume_dry = bool(pd.notna(vol_dry_ratio) and vol_dry_ratio<=0.90)
    near_pivot = bool(distance_from_high<=0.08)
    range_points = float(sum(b<a for a,b in zip(vcp_ranges[:-1],vcp_ranges[1:]))/2*30)
    atr_points = float(sum(b<a for a,b in zip(vcp_atrs[:-1],vcp_atrs[1:]))/2*25)
    volume_points = float(np.clip((1.10-vol_dry_ratio)/0.50,0,1)*25) if pd.notna(vol_dry_ratio) else 0.0
    proximity_points = float(np.clip((0.08-distance_from_high)/0.08,0,1)*20)
    vcp_score_raw = range_points+atr_points+volume_points+proximity_points
    vcp_pass = bool(trend_for_vcp and pullback_contracts and range_contracts and atr_contracts and volume_dry and near_pivot and vcp_score_raw>=65)
    vcp_score = float(vcp_score_raw if vcp_pass else 0.0)
    vcp_label = "Ứng viên VCP" if vcp_pass else "Không đạt VCP"

    return {
        "Mã": symbol, "Giá": c.iloc[-1], "Ngày dữ liệu": c.index[-1],
        "Return 5P": ret5, "Return 20P": ret20, "Return 60P": ret60, "Return 120P": ret120,
        "SMA20": sma20, "SMA50": sma50, "SMA100": sma100, "SMA150": sma150,
        "SMA50 20P trước": sma50_20ago, "SMA50 60P trước": sma50_60ago, "Đỉnh 60P trước": high60_prev,
        "Khoảng cách đỉnh 60P": distance_high60, "KL breakout": breakout_volume_ratio, "ATR14": atr14,
        "Volatility 20P": vol20, "Volatility 60P": vol60, "Max Drawdown 60P": drawdown60,
        "GTGD TB 20P": avg_value20, "GTGD TB 60P": avg_value60,
        "Volume ratio": volume_ratio, "Abnormal Volume": abnormal_volume,
        "Relative Strength 20P": rs20, "Relative Strength 60P": rs60, "Relative Strength 120P": rs120,
        "Risk-adjusted Momentum": (0.5 * ret20 / max(vol20, 0.01) + 0.5 * ret60 / max(vol60, 0.01)),
        "Signal Stability": signal_stability,
        "VCP Score": vcp_score, "VCP": vcp_label,
        "VCP Đạt": vcp_pass,
        "VCP Co hẹp 1": vcp_ranges[0], "VCP Co hẹp 2": vcp_ranges[1], "VCP Co hẹp 3": vcp_ranges[2],
        "VCP ATR 1": vcp_atrs[0], "VCP ATR 2": vcp_atrs[1], "VCP ATR 3": vcp_atrs[2],
        "VCP Điểm co hẹp": range_points, "VCP Điểm ATR": atr_points,
        "VCP Điểm khối lượng": volume_points, "VCP Điểm vị trí": proximity_points,
        "VCP Range co hẹp": range_contracts, "VCP ATR co hẹp": atr_contracts,
        "VCP Nhịp điều chỉnh co hẹp": pullback_contracts, "VCP Độ sâu 3 nhịp": pullback_depths[-3:],
        "VCP Xu hướng": trend_for_vcp, "VCP Khối lượng cạn": volume_dry,
        "VCP Tỷ lệ KL": vol_dry_ratio,
        "Trên SMA50": bool(c.iloc[-1] > sma50),
        "Trên SMA100": bool(c.iloc[-1] > sma100),
    }

def score_cross_section(data):
    """Cross-sectional multi-factor ranking; scores are relative within the available universe."""
    df = data.copy()

    def pct_rank(series, higher_is_better=True):
        values = pd.to_numeric(series, errors="coerce")
        if not higher_is_better:
            values = -values
        return values.rank(pct=True, method="average").fillna(0.5) * 100

    # Momentum: relative strength and volatility-adjusted returns.
    momentum = (
        0.40 * pct_rank(df["Relative Strength 60P"]) +
        0.30 * pct_rank(df["Relative Strength 120P"]) +
        0.15 * pct_rank(df["Return 20P"] / df["Volatility 20P"].replace(0, np.nan)) +
        0.15 * pct_rank(df["Return 60P"] / df["Volatility 60P"].replace(0, np.nan))
    )
    # Mean reversion: short-term weakness scaled by realized volatility.
    mean_reversion = (
        0.60 * pct_rank(df["Return 5P"] / df["Volatility 20P"].replace(0, np.nan), False) +
        0.40 * pct_rank(df["Return 20P"] / df["Volatility 60P"].replace(0, np.nan), False)
    )
    # Statistical pattern: contraction proxy and persistence of constructive sessions.
    statistical_pattern = (
        0.50 * pd.to_numeric(df["VCP Score"], errors="coerce").fillna(0).clip(0, 100) +
        0.50 * pd.to_numeric(df["Signal Stability"], errors="coerce").fillna(0).clip(0, 100)
    )
    # Volume/liquidity: tradability plus a moderate, non-extreme volume regime.
    liquidity_rank = pct_rank(np.log1p(df["GTGD TB 20P"].clip(lower=0)))
    volume_ratio = pd.to_numeric(df["Volume ratio"], errors="coerce").replace(0, np.nan)
    volume_quality = (100 * np.exp(-np.abs(np.log(volume_ratio.clip(lower=0.05) / 1.20)))).clip(0, 100)
    volume_liquidity = 0.70 * liquidity_rank + 0.30 * volume_quality.fillna(50)
    # Risk/stability: lower realized volatility and shallower drawdown score better.
    risk_stability = (
        0.40 * pct_rank(df["Volatility 20P"], False) +
        0.30 * pct_rank(df["Volatility 60P"], False) +
        0.30 * pct_rank(df["Max Drawdown 60P"])
    )

    df["Momentum"] = momentum.clip(0, 100)
    df["Mean Reversion"] = mean_reversion.clip(0, 100)
    df["Statistical Pattern"] = statistical_pattern.clip(0, 100)
    df["Volume & Liquidity"] = volume_liquidity.clip(0, 100)
    df["Risk & Stability"] = risk_stability.clip(0, 100)
    df["Quant Score"] = (
        0.25 * df["Momentum"] +
        0.20 * df["Mean Reversion"] +
        0.20 * df["Statistical Pattern"] +
        0.15 * df["Volume & Liquidity"] +
        0.20 * df["Risk & Stability"]
    ).round(1)
    df["Tín hiệu"] = np.select(
        [df["Quant Score"] >= 70, df["Quant Score"] >= 55],
        ["Xếp hạng cao", "Theo dõi"],
        default="Xếp hạng thấp"
    )
    return df.sort_values("Quant Score", ascending=False).reset_index(drop=True)

def select_setup_candidates(data, return_all=False):
    """Three-stage growth-stock screen: trend, contraction, then breakout readiness."""
    df = data.copy()

    # Layer 1 — loại cổ phiếu yếu: xu hướng trung hạn phải khỏe và RS phải dương.
    trend_ok = (
        (df["Giá"] > df["SMA50"]) &
        (df["SMA50"] > df["SMA100"]) &
        (df["SMA50"] > df["SMA50 20P trước"]) &
        (df["Relative Strength 60P"] > 0) &
        (df["GTGD TB 20P"] >= 5_000_000_000)
    )

    # Layer 2 — nền tích lũy: biên độ đã co hẹp, khối lượng không phình bất thường.
    # VCP is a strong positive signal, not a mandatory gate: the strict
    # contraction detector can miss valid bases when daily data is noisy.
    accumulation_ok = (
        (df["VCP Đạt"]) |
        (
            (df["Signal Stability"] >= 55) &
            (df["Khoảng cách đỉnh 60P"] <= 0.12) &
            (df["Volatility 20P"] <= df["Volatility 20P"].median())
        )
    )

    # Layer 3 — readiness: allow a modest distance from the 60-session high
    # and slightly imperfect short-term RS, then rank the candidates.
    breakout_ok = (
        (df["Giá"] > df["SMA20"]) &
        (df["Khoảng cách đỉnh 60P"] <= 0.15) &
        (df["Relative Strength 20P"] > -0.02)
    )

    df["Lớp 1 - Xu hướng"] = np.where(trend_ok, "Đạt", "Loại")
    df["Lớp 2 - Tích lũy"] = np.where(accumulation_ok, "Đạt", "Loại")
    df["Lớp 3 - Bứt phá"] = np.where(breakout_ok, "Đạt", "Loại")
    df["Đạt bộ lọc 3 lớp"] = trend_ok & accumulation_ok & breakout_ok

    # Chỉ dùng điểm để sắp thứ tự các mã đã qua đủ 3 lớp, không dùng điểm để cứu mã bị loại.
    rs_score = df["Relative Strength 60P"].rank(pct=True).fillna(0.0) * 100
    vcp_score = pd.to_numeric(df["VCP Score"], errors="coerce").fillna(0).clip(0, 100)
    stability = pd.to_numeric(df["Signal Stability"], errors="coerce").fillna(0).clip(0, 100)
    proximity = (100 * (1 - df["Khoảng cách đỉnh 60P"].clip(0, 0.10) / 0.10)).clip(0, 100)
    liquidity = np.log1p(df["GTGD TB 20P"].clip(lower=0)).rank(pct=True).fillna(0) * 100
    df["Điểm thiết lập"] = (
        0.30 * rs_score + 0.30 * vcp_score + 0.20 * stability +
        0.10 * proximity + 0.10 * liquidity
    ).round(1)
    if return_all:
        return df.sort_values("Điểm thiết lập", ascending=False).reset_index(drop=True)
    return df[df["Đạt bộ lọc 3 lớp"]].sort_values(
        "Điểm thiết lập", ascending=False
    ).reset_index(drop=True)


def add_psca_assessment(data, market_regime):
    """PSCA focused on the latest 3–6 months (about 60–120 trading sessions)."""
    df = data.copy()
    # Price: assess the medium-term trend rather than relying on MA20 alone.
    price_good = (df["Giá"] > df["SMA50"]) & (df["Giá"] > df["SMA100"])
    price_mixed = df["Giá"] > df["SMA100"]
    # Structure: require the 50-session average to be above MA100 and rising
    # over roughly three months; MA50 rising alone is a neutral structure.
    structure_good = (
        (df["SMA50"] > df["SMA100"]) &
        (df["SMA50"] > df["SMA50 60P trước"])
    )
    structure_mixed = df["SMA50"] > df["SMA50 60P trước"]
    # Context: use six-month relative strength, not only the 60-session figure.
    rs_positive = df["Relative Strength 120P"] > 0
    context_positive = (market_regime == "Tích cực") & rs_positive
    context_neutral = (market_regime == "Trung tính") & rs_positive
    # Entry trigger uses a 60-session breakout; volume is compared with
    # the average of the 20 sessions before the current session.
    breakout = (
        (df["Giá"] > df["Đỉnh 60P trước"]) &
        (df["KL breakout"] >= 1.5) &
        structure_good & context_positive
    )
    df["PSCA - Price"] = np.select(
        [price_good, price_mixed], ["Tốt", "Trung bình"], default="Yếu"
    )
    df["PSCA - Structure"] = np.where(
        structure_good, "Tốt",
        np.where(structure_mixed, "Trung bình", "Yếu")
    )
    df["PSCA - Context"] = np.where(
        context_positive, "Thuận lợi",
        np.where(context_neutral, "Trung tính", "Bất lợi")
    )
    df["PSCA - Action"] = np.select(
        [breakout, price_good & structure_good & (context_positive | context_neutral),
         price_mixed & rs_positive],
        ["Breakout xác nhận", "Chờ điểm mua", "Theo dõi"],
        default="Đứng ngoài"
    )
    return df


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

        ranked = select_setup_candidates(pd.DataFrame(records))
        selected = ranked.head(max_positions).copy()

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
    "Nguồn danh sách: API KBS (HOSE, HNX, UPCoM); nguồn giá: Yahoo Finance (.VN). "
    "Bộ lọc thanh khoản: giá trị giao dịch bình quân 20 phiên tối thiểu 5 tỷ đồng/ngày. "
    "Giá trị giao dịch ước tính bằng giá đóng cửa × khối lượng từ nguồn giá. "
    "Bộ lọc và backtest là công cụ nghiên cứu, chưa xác nhận hiệu quả đầu tư."
)

m1, m2, m3 = st.columns(3)
m1.metric("Vốn mô phỏng", f"{capital:,.0f} đ")
m2.metric("Mã trong vũ trụ", f"{len(UNIVERSE):,} mã")
m3.metric("Kỳ nắm giữ nghiên cứu", "20–60 phiên")
with st.expander("Kiểm tra danh sách mã theo sàn", expanded=bool(universe_errors) or len(UNIVERSE) < 700):
    st.write(" • ".join(f"{exchange}: {count} mã" for exchange, count in universe_counts.items()))
    if universe_errors:
        st.warning("Không lấy được danh sách đầy đủ từ: " + ", ".join(universe_errors))
    if len(UNIVERSE) < 700:
        st.warning(
            "Danh sách nguồn hiện trả về ít hơn quy mô thị trường dự kiến. "
            "Không nên coi đây là toàn bộ HOSE, HNX và UPCoM; cần đối chiếu nguồn dữ liệu độc lập."
        )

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


if len(UNIVERSE) == 0:
    st.error("Không lấy được danh sách cổ phiếu từ API KBS. Hệ thống dừng để tránh hiển thị nhầm rổ 60 mã cũ.")
    st.stop()

with st.status(f"Đang tải dữ liệu cho {len(UNIVERSE):,} mã HOSE, HNX và UPCoM…", expanded=False) as load_status:
    price_map, failed = load_prices(tuple(UNIVERSE))
    load_status.update(label=f"Đã tải dữ liệu {len(price_map)}/{len(UNIVERSE)} mã. Đang kiểm tra VN-Index…")
    market_frame = load_market_index()
    load_status.update(label=f"Hoàn tất tải dữ liệu: {len(price_map)}/{len(UNIVERSE)} mã.", state="complete")

records = [x for sym, frame in price_map.items() if (x := make_features(sym, frame, market_frame)) is not None]
# Exclude stocks with 20-session average traded value below VND 5 billion/day.
records = [x for x in records if pd.notna(x.get("GTGD TB 20P")) and x["GTGD TB 20P"] >= 5_000_000_000]
if not records:
    st.error("Không có mã nào đủ dữ liệu và đạt thanh khoản tối thiểu 5 tỷ đồng/ngày. Kiểm tra nguồn dữ liệu hoặc ngày giao dịch.")
    st.stop()

if market_frame is not None and not market_frame.empty:
    market_close = market_frame["Close"].dropna()
    market_last = market_close.iloc[-1]
    market_sma100_series = market_close.rolling(100).mean()
    market_sma100 = market_sma100_series.iloc[-1]
    market_sma100_60ago = market_sma100_series.iloc[-61] if len(market_sma100_series) >= 61 else np.nan
    market_sma200 = market_close.rolling(200).mean().iloc[-1]
    market_regime = ("Tích cực" if market_last > market_sma100 > market_sma200 and market_sma100 > market_sma100_60ago
                     else ("Tiêu cực" if market_last < market_sma100 < market_sma200 and market_sma100 < market_sma100_60ago
                           else "Trung tính"))
else:
    market_regime = "Thiếu dữ liệu VN-Index"

# PSCA is the sole decision framework in this version.
psca = add_psca_assessment(pd.DataFrame(records), market_regime)
action_order = {
    "Breakout xác nhận": 0,
    "Chờ điểm mua": 1,
    "Theo dõi": 2,
    "Đứng ngoài": 3,
}
psca["Ưu tiên PSCA"] = psca["PSCA - Action"].map(action_order).fillna(4)
psca = psca.sort_values(
    ["Ưu tiên PSCA", "Relative Strength 120P", "GTGD TB 20P"],
    ascending=[True, False, False],
    na_position="last",
).reset_index(drop=True)
psca.insert(0, "Hạng PSCA", np.arange(1, len(psca) + 1))

rs_available = int(psca["Relative Strength 20P"].notna().sum())
rs60_available = int(psca["Relative Strength 60P"].notna().sum())
if market_frame is None or market_frame.empty or rs_available == 0:
    st.warning("Chưa tải được dữ liệu VN-Index; phần Context/Relative Strength sẽ thiếu độ tin cậy. Hãy kiểm tra nguồn dữ liệu.")
else:
    index_source = market_frame.attrs.get("source", "Nguồn dự phòng")
    st.success(f"VN-Index đã tải {len(market_frame)} phiên từ {index_source} • RS 20P: {rs_available}/{len(psca)} mã • RS 60P: {rs60_available}/{len(psca)} mã")

st.caption(f"Trạng thái thị trường: {market_regime}")
latest = pd.to_datetime(psca["Ngày dữ liệu"]).max()
st.caption(f"Dữ liệu mới nhất: {latest:%d/%m/%Y} • Mã tải được: {len(price_map)}/{len(UNIVERSE)} • Đủ thanh khoản ≥5 tỷ/ngày: {len(psca)} mã")

action_counts = psca["PSCA - Action"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Breakout xác nhận", int(action_counts.get("Breakout xác nhận", 0)))
c2.metric("Chờ điểm mua", int(action_counts.get("Chờ điểm mua", 0)))
c3.metric("Theo dõi", int(action_counts.get("Theo dõi", 0)))
c4.metric("Đứng ngoài", int(action_counts.get("Đứng ngoài", 0)))

tab0, tab1, tab2 = st.tabs(["🎯 Cơ hội PSCA", "📋 Toàn bộ mã theo PSCA", "📖 Phương pháp PSCA"])

def show_psca_table(data, key):
    cols = [
        "Hạng PSCA", "Mã", "Giá", "PSCA - Price", "PSCA - Structure",
        "PSCA - Context", "PSCA - Action", "Relative Strength 20P",
        "Relative Strength 120P", "GTGD TB 20P",
    ]
    view = data[cols].copy()
    view["Giá"] = view["Giá"].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
    view["Relative Strength 20P"] = view["Relative Strength 20P"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
    view["Relative Strength 120P"] = view["Relative Strength 120P"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
    view["GTGD TB 20P"] = view["GTGD TB 20P"].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button(
        "Tải danh sách CSV",
        data.to_csv(index=False).encode("utf-8-sig"),
        f"vns_quant_psca_{key}.csv",
        "text/csv",
        key=f"download_psca_{key}",
    )

with tab0:
    st.subheader("Cổ phiếu có hành động PSCA tích cực")
    opportunities = psca[psca["PSCA - Action"].isin(["Breakout xác nhận", "Chờ điểm mua", "Theo dõi"])].copy()
    if opportunities.empty:
        st.warning("Chưa có mã nào đạt trạng thái theo dõi trở lên. Xem tab Toàn bộ mã để kiểm tra các điều kiện Price, Structure và Context.")
    else:
        show_psca_table(opportunities, "opportunities")

with tab1:
    st.subheader("Toàn bộ cổ phiếu đủ dữ liệu và thanh khoản")
    st.caption("Danh sách không bị lọc trước bằng Quant Score hoặc VCP. Các mã được phân loại trực tiếp theo Price, Structure, Context và Action.")
    show_psca_table(psca, "all")

with tab2:
    st.markdown("""
    **PSCA — phương pháp duy nhất dùng để phân loại cổ phiếu**

    - **Thời gian nghiên cứu:** tập trung 3–6 tháng gần nhất, tương đương khoảng 60–120 phiên giao dịch; vẫn tải lịch sử dài hơn để tính các đường trung bình cần thiết.
    - **Price (Giá):** Tốt khi giá nằm trên cả MA50 và MA100; Trung bình khi giá trên MA100; Yếu khi giá không vượt MA100.
    - **Structure (Cấu trúc):** Tốt khi MA50 nằm trên MA100 và MA50 cao hơn mức 60 phiên trước; Trung bình khi MA50 tăng trong 60 phiên nhưng chưa vượt MA100; Yếu trong các trường hợp còn lại. Đây là proxy xu hướng, chưa phải nhận diện swing HH/HL hoàn chỉnh.
    - **Context (Bối cảnh):** dựa trên xu hướng VN-Index theo MA100/MA200 và độ dốc MA100 trong khoảng 60 phiên, kết hợp RS 120 phiên của cổ phiếu; RS 120 phiên dương mới được xem là tích cực.
    - **Action (Hành động):** Breakout xác nhận khi giá vượt đỉnh 60 phiên trước, khối lượng hiện tại ít nhất 1,5 lần bình quân 20 phiên trước đó, Structure tốt và Context thuận lợi. Chờ điểm mua khi Price và Structure tốt, Context thuận lợi/trung tính. Theo dõi khi giá trên MA100 và RS120 dương. Còn lại là Đứng ngoài.

    **Thứ tự ưu tiên:** Breakout xác nhận → Chờ điểm mua → Theo dõi → Đứng ngoài. PSCA là hệ thống sàng lọc và hỗ trợ quyết định, không phải lệnh mua/bán tự động.

    **Phạm vi dữ liệu:** HOSE, HNX và UPCoM; chỉ giữ mã có dữ liệu đủ dài và giá trị giao dịch bình quân 20 phiên từ 5 tỷ đồng/ngày. Nguồn giá hiện tại là Yahoo Finance, nên có thể thiếu mã hoặc dữ liệu chậm.
    """)
    st.write(f"Danh sách mã từ nguồn: {len(UNIVERSE)}")
    st.write(f"Mã tải được: {len(price_map)}")
    st.write(f"Mã đủ thanh khoản và được PSCA đánh giá: {len(psca)}")
    if failed:
        st.write("Mã thiếu dữ liệu giá: " + ", ".join(failed))

st.caption("VNS Quant 4.0 • PSCA-only • Không tự động đặt lệnh")


with tab3:
    st.subheader("Kiểm định cuốn chiếu 20 phiên")
    st.caption(
        "Mỗi lần tái cân bằng, mô hình tính lại 5 nhóm nhân tố bằng dữ liệu có sẵn đến ngày đó, "
        "chọn các mã Quant Score cao nhất rồi đo lợi suất 20 phiên tiếp theo. Các giai đoạn không chồng lấn."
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
