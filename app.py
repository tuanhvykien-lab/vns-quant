import time
import os
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="VNS Quant Growth + Value + GARP", page_icon="📈", layout="wide")

import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from fundamental_scoring import fetch_fireant_financials, fetch_kbs_financials, score_fundamentals

KBS_BASE = "https://kbbuddywts.kbsec.com.vn/iis-server/investment"
KBS_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json", "Accept-Language": "vi", "x-lang": "vi"}

@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_market_universe():
    """Load the complete KBS public stock master and split listed stocks by exchange."""
    try:
        r = requests.get(KBS_BASE + "/stock/search/data", headers=KBS_HEADERS, timeout=25)
        r.raise_for_status()
        payload = r.json()
        rows = payload if isinstance(payload, list) else payload.get("data", payload.get("stocks", []))
        by_exchange = {"HOSE": set(), "HNX": set()}
        for row in rows:
            if not isinstance(row, dict): continue
            symbol = str(row.get("symbol", row.get("sb", ""))).strip().upper()
            exchange = str(row.get("exchange", row.get("organ_name", ""))).strip().upper()
            if len(symbol) == 3 and symbol.isalpha():
                if "HOSE" in exchange: by_exchange["HOSE"].add(symbol)
                elif "HNX" in exchange: by_exchange["HNX"].add(symbol)
        symbols = sorted(set().union(*by_exchange.values()))
        if symbols:
            return symbols, [], {k: len(v) for k, v in by_exchange.items()}, "KBS public stock master"
    except Exception:
        pass
    # Compatibility fallback to the older per-board endpoint.
    by_exchange, errors = {}, []
    def extract(node):
        found = set()
        if isinstance(node, dict):
            for key in ("sb", "symbol", "code", "ticker", "stockCode", "StockSymbol"):
                value = node.get(key)
                if isinstance(value, str) and len(value.strip()) == 3 and value.strip().isalpha(): found.add(value.strip().upper())
            for value in node.values():
                if isinstance(value, (dict, list)): found.update(extract(value))
        elif isinstance(node, list):
            for item in node: found.update(extract(item))
        return found
    for board in ("HOSE", "HNX"):
        try:
            r = requests.get(KBS_BASE + "/index/" + board + "/stocks", headers=KBS_HEADERS, timeout=20)
            r.raise_for_status(); by_exchange[board] = extract(r.json())
            if not by_exchange[board]: errors.append(board)
        except Exception: by_exchange[board] = set(); errors.append(board)
    symbols = sorted(set().union(*by_exchange.values()))
    return symbols, errors, {k: len(v) for k, v in by_exchange.items()}, "KBS per-board fallback"

UNIVERSE, universe_errors, universe_counts, universe_source = load_market_universe()
st.title("📈 VNS Quant • Growth + Value + GARP")
st.caption("Fundamental ranking • HOSE + HNX • kỳ nghiên cứu 6–12 tháng")

with st.sidebar:
    st.header("Thiết lập bộ lọc")
    st.write("**Phạm vi:** HOSE + HNX")
    st.write("**Kỳ đầu tư:** 6–12 tháng")
    st.write("**Đầu ra:** Top 20")
    st.write("**Thanh khoản:** ≥ 2 tỷ đồng/ngày")
    auto_refresh = st.toggle("Tự tải lại khi đang mở trang (30 phút)", value=True)
    st.caption("Tải lại chỉ chạy khi phiên trình duyệt còn hoạt động. Nguồn giá KBS, dự phòng Yahoo Finance.")

if auto_refresh:
    st_autorefresh(interval=30 * 60 * 1000, key="vns_quant_refresh")

@st.cache_data(ttl=1800, show_spinner=False)
def load_prices(symbols):
    """Public KBS daily candles first; Yahoo Finance is only a fallback."""
    frames, failed = {}, []
    stats = {"kbs": 0, "yahoo": 0, "failed": 0}
    end_date = pd.Timestamp.now().normalize()
    start_date = end_date - pd.Timedelta(days=800)
    def fetch_kbs(symbol):
        try:
            params = {"sdate": start_date.strftime("%d-%m-%Y"), "edate": end_date.strftime("%d-%m-%Y")}
            r = requests.get(KBS_BASE + "/stocks/" + symbol + "/data_day", params=params, headers=KBS_HEADERS, timeout=25)
            r.raise_for_status(); payload = r.json()
            rows = payload.get("data_day", payload.get("data", [])) if isinstance(payload, dict) else payload
            if not rows: return None
            df = pd.DataFrame(rows)
            mapping = {"t": "Date", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
            if not all(col in df.columns for col in mapping): return None
            df = df.rename(columns=mapping)
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.set_index("Date").sort_index()
            for col in ("Open", "High", "Low", "Close", "Volume"): df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
            df = df[df["Volume"].fillna(0) > 0]
            # KBS normally returns actual VND prices; normalize legacy thousand-scaled values only.
            if not df.empty and df["Close"].median() < 1000: df[["Open", "Close", "High", "Low"]] *= 1000
            return df if len(df) >= 100 else None
        except Exception: return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_kbs, sym): sym for sym in symbols}
        for future in as_completed(futures):
            sym = futures[future]
            try: frame = future.result()
            except Exception: frame = None
            if frame is not None and not frame.empty: frames[sym] = frame; stats["kbs"] += 1
    missing = [sym for sym in symbols if sym not in frames]
    for start in range(0, len(missing), 10):
        batch = missing[start:start + 10]
        try:
            raw = yf.download([x + ".VN" for x in batch], period="2y", interval="1d", auto_adjust=True, group_by="ticker", threads=False, progress=False, timeout=30)
            if raw is None or raw.empty: failed.extend(batch); continue
            for sym in batch:
                try:
                    ticker = sym + ".VN"; frame = None
                    if isinstance(raw.columns, pd.MultiIndex):
                        for level in range(raw.columns.nlevels):
                            if ticker in raw.columns.get_level_values(level): frame = raw.xs(ticker, axis=1, level=level, drop_level=True); break
                        if frame is None and len(batch) == 1: frame = raw.copy()
                    elif len(batch) == 1: frame = raw.copy()
                    if frame is None or not all(x in frame.columns for x in ("Open", "Close", "High", "Low", "Volume")): failed.append(sym); continue
                    frame = frame[["Open", "Close", "High", "Low", "Volume"]].copy()
                    for col in frame.columns: frame[col] = pd.to_numeric(frame[col], errors="coerce")
                    frame = frame.dropna(subset=["Close"]); frame = frame[frame["Volume"].fillna(0) > 0]
                    if len(frame) >= 100: frames[sym] = frame; stats["yahoo"] += 1
                    else: failed.append(sym)
                except Exception: failed.append(sym)
        except Exception: failed.extend(batch)
    failed = sorted(set(failed)); stats["failed"] = len(failed)
    return frames, failed, stats
def safe_zscore(series):
    s = pd.to_numeric(series, errors="coerce")
    med = s.median()
    mad = (s - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return pd.Series(0.0, index=s.index)
    z = (s - med) / (1.4826 * mad)
    return z.clip(-2.5, 2.5) / 2.5


def detect_vcp(frame, rs120=np.nan):
    """Detect strict and forming Minervini-style VCP setups from the latest 60-120 sessions."""
    data = frame.tail(126).copy()  # khoảng 6 tháng giao dịch
    close = pd.to_numeric(data["Close"], errors="coerce")
    high = pd.to_numeric(data["High"], errors="coerce")
    low = pd.to_numeric(data["Low"], errors="coerce")
    volume = pd.to_numeric(data["Volume"], errors="coerce").fillna(0)
    empty = {
        "label": "Không đạt VCP", "score": 0.0, "count": 0, "depths": [], "legs": [],
        "pivot": np.nan, "pivot_distance": np.nan, "volume_ratio": np.nan,
        "atr_ratio": np.nan, "tightness": np.nan, "strict_trend": False,
        "early_trend": False, "descending": False, "volume_dry": False,
        "breakout": False, "contractions": [],
    }
    if len(data) < 60 or close.isna().sum() > 3 or close.iloc[-1] <= 0:
        return empty

    # ZigZag pivots: confirm a swing only after price reverses by 3%.
    # This avoids treating every 7-session fluctuation as a separate VCP leg.
    reversal = 0.03
    pivots = []
    direction = 0  # 1 = rising leg (track high), -1 = falling leg (track low)
    candidate_high = (0, float(high.iloc[0]))
    candidate_low = (0, float(low.iloc[0]))

    for i in range(1, len(data)):
        hi, lo = float(high.iloc[i]), float(low.iloc[i])
        if hi > candidate_high[1]:
            candidate_high = (i, hi)
        if lo < candidate_low[1]:
            candidate_low = (i, lo)

        if direction == 0:
            if candidate_high[1] > 0 and lo <= candidate_high[1] * (1 - reversal):
                pivots.append((candidate_high[0], "H", candidate_high[1]))
                direction = -1
                candidate_low = (i, lo)
            elif candidate_low[1] > 0 and hi >= candidate_low[1] * (1 + reversal):
                pivots.append((candidate_low[0], "L", candidate_low[1]))
                direction = 1
                candidate_high = (i, hi)
        elif direction == 1:
            if hi > candidate_high[1]:
                candidate_high = (i, hi)
            if candidate_high[1] > 0 and lo <= candidate_high[1] * (1 - reversal):
                pivots.append((candidate_high[0], "H", candidate_high[1]))
                direction = -1
                candidate_low = (i, lo)
        else:
            if lo < candidate_low[1]:
                candidate_low = (i, lo)
            if candidate_low[1] > 0 and hi >= candidate_low[1] * (1 + reversal):
                pivots.append((candidate_low[0], "L", candidate_low[1]))
                direction = 1
                candidate_high = (i, hi)

    # Keep pivots alternating and measure only completed peak -> next trough legs.
    alternating = []
    for point in pivots:
        if alternating and alternating[-1][1] == point[1]:
            prev = alternating[-1]
            if (point[2] > prev[2] if point[1] == "H" else point[2] < prev[2]):
                alternating[-1] = point
        else:
            alternating.append(point)

    contractions = []
    for j in range(len(alternating) - 1):
        peak, trough = alternating[j], alternating[j + 1]
        if peak[1] != "H" or trough[1] != "L" or trough[0] <= peak[0] or peak[2] <= 0:
            continue
        duration = trough[0] - peak[0]
        depth = (peak[2] - trough[2]) / peak[2]
        if 0.02 <= depth <= 0.45 and 3 <= duration <= 60:
            contractions.append({
                "peak_i": peak[0], "trough_i": trough[0],
                "peak_date": data.index[peak[0]], "trough_date": data.index[trough[0]],
                "peak": peak[2], "trough": trough[2],
                "duration": int(duration), "depth": float(depth)
            })

    contractions = contractions[-4:]
    depths = [x["depth"] for x in contractions]
    count = len(depths)
    descending = bool(
        count >= 2 and all(depths[k] < depths[k-1] for k in range(1, count))
    )
    leg_details = [
        f"N{i+1}: {x['peak']:,.0f}→{x['trough']:,.0f} ({x['depth']:.1%}, {x['duration']} phiên)"
        for i, x in enumerate(contractions)
    ]
    if count:
        last = contractions[-1]
        pivot = float(last["peak"])
        # A completed final contraction should be recent; forming patterns may still be tightening.
        final_age = len(data) - 1 - last["trough_i"]
        vol_last = volume.iloc[last["peak_i"]:last["trough_i"] + 1].mean()
        prev_vols = [
            volume.iloc[x["peak_i"]:x["trough_i"] + 1].mean()
            for x in contractions[:-1]
        ]
        prior_vol = float(np.mean(prev_vols[-2:])) if prev_vols else np.nan
    else:
        pivot, final_age, vol_last, prior_vol = np.nan, 999, np.nan, np.nan

    vol_base = float(volume.tail(50).mean()) if len(volume) >= 50 else float(volume.mean())
    vol_ref = prior_vol if pd.notna(prior_vol) and prior_vol > 0 else vol_base
    volume_ratio = float(vol_last / max(vol_ref, 1.0)) if pd.notna(vol_last) else np.nan
    volume_dry = bool(pd.notna(volume_ratio) and volume_ratio <= 0.90)

    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low, (high - prev_close).abs(), (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr14 = true_range.rolling(14).mean().iloc[-1]
    atr50 = true_range.rolling(50).mean().iloc[-1]
    atr_ratio = float(atr14 / atr50) if pd.notna(atr14) and pd.notna(atr50) and atr50 > 0 else np.nan
    tightness = float((high.tail(15).max() - low.tail(15).min()) / max(close.iloc[-1], 1))

    # Minervini Trend Template approximation, evaluated with available daily history.
    full_close = pd.to_numeric(frame["Close"], errors="coerce")
    ma50 = full_close.rolling(50).mean()
    ma150 = full_close.rolling(150).mean()
    ma200 = full_close.rolling(200).mean()
    last = float(full_close.iloc[-1])
    ma50_now = ma50.iloc[-1]
    ma150_now = ma150.iloc[-1]
    ma200_now = ma200.iloc[-1]
    ma50_20 = ma50.iloc[-21] if len(ma50) >= 21 else np.nan
    ma200_20 = ma200.iloc[-21] if len(ma200) >= 21 else np.nan
    high252 = full_close.tail(252).max()
    low252 = full_close.tail(252).min()
    # Relative Strength is a confirmation factor, not a hard data-availability gate.
    # Missing VN-Index data must not suppress otherwise valid price/volume VCP structures.
    rs_positive = bool(pd.notna(rs120) and rs120 > 0)
    trend_core = bool(
        pd.notna(ma50_now) and pd.notna(ma150_now) and
        last > ma50_now and ma50_now > ma150_now and ma50_now > ma50_20
    )
    strict_trend = bool(
        trend_core and pd.notna(ma200_now) and pd.notna(ma200_20) and
        ma150_now > ma200_now and ma200_now > ma200_20 and
        last >= 1.25 * low252 and last >= 0.75 * high252
    )
    early_trend = trend_core and (pd.isna(ma200_now) or ma150_now > ma200_now * 0.97)

    pivot_distance = float((pivot - last) / pivot) if pd.notna(pivot) and pivot > 0 else np.nan
    near_pivot = bool(pd.notna(pivot_distance) and -0.05 <= pivot_distance <= 0.08)
    breakout = bool(
        pd.notna(pivot) and last >= pivot and last <= pivot * 1.05 and
        pd.notna(vol_base) and volume.iloc[-1] >= 1.4 * max(vol_base, 1)
    )
    recent_final = final_age <= 25
    strict = bool(
        strict_trend and descending and count >= 2 and recent_final and
        volume_dry and tightness <= 0.08 and near_pivot
    )
    # Early-forming watchlist: deliberately broader than confirmed VCP, while
    # still requiring an established uptrend, at least one visible pullback,
    # a relatively tight base, and price reasonably near the pivot.
    early_near_pivot = bool(pd.notna(pivot_distance) and -0.10 <= pivot_distance <= 0.15)
    early_contraction = count >= 1 and recent_final
    early_volatility = (
        (pd.notna(atr_ratio) and atr_ratio <= 1.05) or
        (pd.notna(tightness) and tightness <= 0.15) or volume_dry
    )
    forming = bool(
        early_trend and early_contraction and early_volatility and
        tightness <= 0.15 and early_near_pivot
    )

    contraction_score = (
        float(np.clip(1 - depths[-1] / max(depths[0], 1e-6), 0, 1) * 40)
        if count >= 2 else 0.0
    )
    volume_score = float(np.clip(1 - volume_ratio, 0, 1) * 25) if pd.notna(volume_ratio) else 0.0
    tightness_score = float(np.clip(1 - tightness / 0.15, 0, 1) * 20)
    trend_score = 15.0 if strict_trend else (10.0 if early_trend else 0.0)
    score = round(contraction_score + volume_score + tightness_score + trend_score, 1)
    label = "VCP chuẩn" if strict else ("VCP đang hình thành" if forming else "Không đạt VCP")

    return {
        "label": label, "score": score, "count": count, "depths": depths, "legs": leg_details,
        "pivot": pivot, "pivot_distance": pivot_distance,
        "volume_ratio": volume_ratio, "atr_ratio": atr_ratio,
        "tightness": tightness, "strict_trend": strict_trend,
        "early_trend": early_trend, "descending": descending,
        "volume_dry": volume_dry, "breakout": breakout, "contractions": contractions,
    }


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

    # Mark Minervini VCP detector: strict setup and early-forming setup.
    vcp_info = detect_vcp(frame, rs120)
    vcp_score = vcp_info["score"]
    vcp_label = vcp_info["label"]
    vcp_pass = vcp_label == "VCP chuẩn"
    vcp_ranges = vcp_info["depths"]
    vcp_atrs = [vcp_info["atr_ratio"]] if pd.notna(vcp_info["atr_ratio"]) else []
    range_contracts = vcp_info["descending"]
    atr_contracts = bool(pd.notna(vcp_info["atr_ratio"]) and vcp_info["atr_ratio"] <= 0.95)
    pullback_contracts = vcp_info["descending"]
    trend_for_vcp = vcp_info["strict_trend"] or vcp_info["early_trend"]
    volume_dry = vcp_info["volume_dry"]
    vol_dry_ratio = vcp_info["volume_ratio"]
    range_points = float(np.clip(1 - (vcp_info["depths"][-1] / max(vcp_info["depths"][0], 1e-6)), 0, 1) * 40) if len(vcp_info["depths"]) >= 2 else 0.0
    atr_points = float(np.clip(1 - vcp_info["atr_ratio"], 0, 1) * 25) if pd.notna(vcp_info["atr_ratio"]) else 0.0
    volume_points = float(np.clip(1 - vol_dry_ratio, 0, 1) * 20) if pd.notna(vol_dry_ratio) else 0.0
    proximity_points = float(np.clip(1 - abs(vcp_info["pivot_distance"]) / 0.08, 0, 1) * 15) if pd.notna(vcp_info["pivot_distance"]) else 0.0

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
        "VCP Đạt": vcp_pass, "VCP Số nhịp": vcp_info["count"],
        "VCP Độ sâu": " → ".join(f"{x:.1%}" for x in vcp_info["depths"]),
        "VCP Chi tiết nhịp": " | ".join(vcp_info["legs"]),
        "VCP Legs Data": vcp_info["contractions"],
        "VCP Pivot": vcp_info["pivot"], "VCP Cách Pivot": vcp_info["pivot_distance"],
        "VCP Độ chặt 15P": vcp_info["tightness"], "VCP ATR ratio": vcp_info["atr_ratio"],
        "VCP Điểm co hẹp": range_points, "VCP Điểm ATR": atr_points,
        "VCP Điểm khối lượng": volume_points, "VCP Điểm vị trí": proximity_points,
        "VCP Range co hẹp": range_contracts, "VCP ATR co hẹp": atr_contracts,
        "VCP Nhịp điều chỉnh co hẹp": pullback_contracts, "VCP Độ sâu 3 nhịp": vcp_info["depths"][-3:],
        "VCP Xu hướng": trend_for_vcp, "VCP Khối lượng cạn": volume_dry,
        "VCP Tỷ lệ KL": vol_dry_ratio, "VCP Breakout": vcp_info["breakout"],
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
        (df["GTGD TB 20P"] >= 2_000_000_000)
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
    f"Nguồn danh sách: {universe_source} (HOSE, HNX); giá ưu tiên KBS công khai, dự phòng Yahoo Finance (.VN). "
    "Bộ lọc thanh khoản: giá trị giao dịch bình quân 20 phiên tối thiểu 2 tỷ đồng/ngày. "
    "Giá trị giao dịch ước tính bằng giá đóng cửa × khối lượng từ nguồn giá. "
    "Bộ lọc và backtest là công cụ nghiên cứu, chưa xác nhận hiệu quả đầu tư."
)

m1, m2, m3 = st.columns(3)
m1.metric("Mã trong vũ trụ", f"{len(UNIVERSE):,} mã")
m2.metric("Kỳ đầu tư nghiên cứu", "6–12 tháng")
m3.metric("Danh sách đầu ra", "Top 20")
with st.expander("Kiểm tra danh sách mã theo sàn", expanded=bool(universe_errors) or len(UNIVERSE) < 700):
    st.write(" • ".join(f"{exchange}: {count} mã" for exchange, count in universe_counts.items()))
    st.caption(f"Nguồn danh sách: {universe_source}. Thống kê tải giá sẽ hiển thị sau khi hoàn tất tải dữ liệu.")
    
    if universe_errors:
        st.warning("Không lấy được danh sách đầy đủ từ: " + ", ".join(universe_errors))
    if len(UNIVERSE) < 700:
        st.warning(
            "Danh sách nguồn hiện trả về ít hơn quy mô thị trường dự kiến. "
            "Không nên coi đây là toàn bộ HOSE và HNX; cần đối chiếu nguồn dữ liệu độc lập."
        )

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

with st.status(f"Đang tải dữ liệu cho {len(UNIVERSE):,} mã HOSE và HNX…", expanded=False) as load_status:
    price_map, failed, price_stats = load_prices(tuple(UNIVERSE))
    load_status.update(label=f"Đã tải dữ liệu {len(price_map)}/{len(UNIVERSE)} mã. Đang kiểm tra VN-Index…")
    market_frame = load_market_index()
    load_status.update(label=f"Hoàn tất tải dữ liệu: {len(price_map)}/{len(UNIVERSE)} mã.", state="complete")

records = [x for sym, frame in price_map.items() if (x := make_features(sym, frame, market_frame)) is not None]
# Exclude stocks with 20-session average traded value below VND 2 billion/day.
records = [x for x in records if pd.notna(x.get("GTGD TB 20P")) and x["GTGD TB 20P"] >= 2_000_000_000]

def get_fireant_token():
    token = os.getenv("FIREANT_ACCESS_TOKEN", "")
    try:
        token = token or st.secrets.get("FIREANT_ACCESS_TOKEN", "")
    except Exception:
        pass
    return str(token).strip()


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_fundamental_snapshot(token, symbols):
    if token:
        rows, error = fetch_fireant_financials(token)
        source = "FireAnt"
    else:
        rows, error = fetch_kbs_financials(symbols)
        source = "KBS public API"
    if not rows:
        return pd.DataFrame(), error, source
    allowed = set(symbols)
    rows = [row for row in rows if str(row.get("symbol", "")).strip().upper() in allowed]
    return score_fundamentals(rows), "", source


fireant_token = get_fireant_token()
liquid_symbols = tuple(pd.DataFrame(records)["Mã"].astype(str).tolist())
with st.spinner("Đang tải BCTC và tính điểm Growth / Value / GARP…"):
    fundamental_scores, fundamental_error, fundamental_source = load_fundamental_snapshot(
        fireant_token, liquid_symbols
    )

if st.button("🔄 Làm mới toàn bộ dữ liệu", type="primary"):
    load_prices.clear()
    load_market_index.clear()
    load_fundamental_snapshot.clear()
    st.rerun()

if not fundamental_scores.empty:
    fundamental_scores = fundamental_scores[
        fundamental_scores["Mã"].isin(set(UNIVERSE))
    ].copy()

if not records:
    st.error("Không có mã nào đủ dữ liệu và đạt thanh khoản tối thiểu 2 tỷ đồng/ngày. Kiểm tra nguồn dữ liệu hoặc ngày giao dịch.")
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

# Growth + Value + GARP is the primary screening framework.
records_df = pd.DataFrame(records)
latest = pd.to_datetime(records_df["Ngày dữ liệu"]).max()
st.caption(
    f"Dữ liệu giá mới nhất: {latest:%d/%m/%Y} • Universe: {len(UNIVERSE)} mã HOSE + HNX • "
    f"Giá tải được: {len(price_map)}/{len(UNIVERSE)} • Đạt thanh khoản ≥2 tỷ/ngày: {len(records)}"
)
if fundamental_scores.empty:
    st.warning(
        "Chưa có điểm Growth / Value / GARP thực tế. " + fundamental_error +
        " Hệ thống không tự tạo điểm thay thế khi thiếu BCTC."
    )
else:
    scored_count = int(fundamental_scores["VNS Quant Score"].notna().sum())
    st.success(
        f"Nguồn BCTC: {fundamental_source} • Đã nhận dữ liệu cho {len(fundamental_scores)} mã HOSE + HNX • "
        f"{scored_count} mã đủ dữ liệu để xếp hạng tổng hợp."
    )

technical = records_df.copy()
technical["MA50 & MA150"] = (
    (technical["Giá"] > technical["SMA50"]) &
    (technical["SMA50"] > technical["SMA150"])
)
technical["RS tích cực"] = technical["Relative Strength 60P"] > 0
vol_median = pd.to_numeric(technical["Volatility 20P"], errors="coerce").median()
technical["Biến động ổn định"] = technical["Volatility 20P"] <= vol_median
technical["Điểm kỹ thuật"] = (
    technical["MA50 & MA150"].astype(int) +
    technical["RS tích cực"].fillna(False).astype(int) +
    technical["Biến động ổn định"].fillna(False).astype(int)
)
technical["Đánh giá kỹ thuật"] = np.select(
    [technical["Điểm kỹ thuật"] >= 3, technical["Điểm kỹ thuật"] == 2],
    ["Tốt", "Trung bình"], default="Yếu"
)
technical_view = technical[[
    "Mã", "Giá", "SMA50", "SMA150", "Relative Strength 60P",
    "Volatility 20P", "GTGD TB 20P", "Đánh giá kỹ thuật"
]].copy()

if not fundamental_scores.empty:
    ranked = fundamental_scores.merge(
        technical_view[["Mã", "Giá", "Relative Strength 60P", "Đánh giá kỹ thuật"]],
        on="Mã", how="left"
    )
    ranked = ranked[
        (ranked["Fundamental Coverage"] >= 65) &
        ranked["VNS Quant Score"].notna()
    ].sort_values("VNS Quant Score", ascending=False).reset_index(drop=True)
else:
    ranked = pd.DataFrame()

tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏆 Top 20 tổng hợp", "🚀 Growth", "💎 Value", "⚖️ GARP",
    "📈 Kỹ thuật riêng", "📚 Phương pháp", "🧪 Kiểm định"
])

def display_rank_table(frame, columns, key):
    if frame.empty:
        st.info("Chưa có mã đủ dữ liệu để xếp hạng trong nhóm này.")
        return
    view = frame[columns].copy()
    st.dataframe(view, use_container_width=True, hide_index=True, key=key)


with tab0:
    st.subheader("Top 20 cổ phiếu Growth + Value + GARP")
    st.caption(
        "Xếp hạng theo 35% Growth + 25% Value + 40% GARP. "
        "Điểm kỹ thuật được hiển thị riêng và không cộng vào Quant Score."
    )
    if ranked.empty:
        st.info("Chưa thể tạo Top 20: cần dữ liệu BCTC hợp lệ và đủ độ phủ từ KBS/FireAnt.")
    else:
        top20 = ranked.head(20).copy()
        display_rank_table(
            top20,
            ["Mã", "Giá", "Growth Score", "Value Score", "GARP Score",
             "VNS Quant Score", "Đánh giá", "Fundamental Coverage",
             "Đánh giá kỹ thuật"],
            "growth_value_top20"
        )
        st.download_button(
            "Tải Top 20 CSV", top20.to_csv(index=False).encode("utf-8-sig"),
            "vns_quant_growth_value_garp_top20.csv", "text/csv",
            key="download_growth_value_top20"
        )
        selected = st.selectbox("Phân tích chi tiết mã trong Top 20", top20["Mã"].tolist())
        detail = top20[top20["Mã"] == selected].iloc[0]
        a, b, c, d = st.columns(4)
        a.metric("Growth", f'{detail["Growth Score"]:.1f}/100')
        b.metric("Value", f'{detail["Value Score"]:.1f}/100')
        c.metric("GARP", f'{detail["GARP Score"]:.1f}/100')
        d.metric("VNS Quant", f'{detail["VNS Quant Score"]:.1f}/100')
        st.write({
            "Doanh thu tăng trưởng": detail.get("Doanh thu tăng trưởng"),
            "LNST tăng trưởng": detail.get("LNST tăng trưởng"),
            "EPS tăng trưởng": detail.get("EPS tăng trưởng"),
            "ROE": detail.get("ROE"),
            "P/E": detail.get("P/E"),
            "P/B": detail.get("P/B"),
            "PEG": detail.get("PEG"),
            "CFO / LNST": detail.get("CFO/ LN"),
            "Nợ / Vốn chủ": detail.get("Nợ/VCSH"),
            "Độ phủ dữ liệu": detail.get("Fundamental Coverage"),
            "Đánh giá kỹ thuật riêng": detail.get("Đánh giá kỹ thuật"),
        })


with tab1:
    st.subheader("Growth – doanh nghiệp tăng trưởng")
    if not fundamental_scores.empty:
        growth = fundamental_scores[
            fundamental_scores["Fundamental Coverage"] >= 55
        ].sort_values("Growth Score", ascending=False).head(20)
        display_rank_table(
            growth,
            ["Mã", "Doanh thu tăng trưởng", "LNST tăng trưởng", "EPS tăng trưởng",
             "ROE", "Biên LN gộp", "Growth Score", "Fundamental Coverage"],
            "growth_rank"
        )
    else:
        st.info("Chưa nhận được BCTC hợp lệ từ nguồn dữ liệu.")


with tab2:
    st.subheader("Value – doanh nghiệp có định giá hấp dẫn")
    if not fundamental_scores.empty:
        value = fundamental_scores[
            fundamental_scores["Fundamental Coverage"] >= 55
        ].sort_values("Value Score", ascending=False).head(20)
        display_rank_table(
            value,
            ["Mã", "P/E", "P/B", "ROE", "CFO/ LN", "Nợ/VCSH",
             "Value Score", "Fundamental Coverage"],
            "value_rank"
        )
    else:
        st.info("Chưa nhận được BCTC hợp lệ từ nguồn dữ liệu.")


with tab3:
    st.subheader("GARP – tăng trưởng với giá hợp lý")
    if not fundamental_scores.empty:
        garp = fundamental_scores[
            fundamental_scores["Fundamental Coverage"] >= 55
        ].sort_values("GARP Score", ascending=False).head(20)
        display_rank_table(
            garp,
            ["Mã", "EPS tăng trưởng", "Doanh thu tăng trưởng", "ROE",
             "P/E", "PEG", "GARP Score", "Fundamental Coverage"],
            "garp_rank"
        )
    else:
        st.info("Chưa nhận được BCTC hợp lệ từ nguồn dữ liệu.")


with tab4:
    st.subheader("Bộ lọc kỹ thuật – lớp xác định thời điểm")
    st.caption(
        "Không tham gia tính Growth / Value / GARP hoặc VNS Quant Score. "
        "Dùng riêng để đánh giá xu hướng, sức mạnh tương đối và độ ổn định giá."
    )
    st.dataframe(
        technical_view.sort_values(
            ["Đánh giá kỹ thuật", "Relative Strength 60P"],
            ascending=[True, False], na_position="last"
        ),
        use_container_width=True, hide_index=True
    )
    if not technical.empty:
        chart_symbol = st.selectbox(
            "Chọn mã xem biểu đồ kỹ thuật",
            technical["Mã"].astype(str).tolist(), key="technical_chart_symbol"
        )
        chart_frame = price_map.get(chart_symbol)
        if chart_frame is not None and not chart_frame.empty:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            chart = chart_frame.tail(250).copy()
            chart["MA50"] = chart_frame["Close"].rolling(50).mean().reindex(chart.index)
            chart["MA150"] = chart_frame["Close"].rolling(150).mean().reindex(chart.index)
            chart["MA200"] = chart_frame["Close"].rolling(200).mean().reindex(chart.index)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                vertical_spacing=0.04, row_heights=[0.72, 0.28])
            fig.add_trace(go.Candlestick(
                x=chart.index, open=chart["Open"], high=chart["High"],
                low=chart["Low"], close=chart["Close"], name="Giá"
            ), row=1, col=1)
            for name in ["MA50", "MA150", "MA200"]:
                fig.add_trace(go.Scatter(
                    x=chart.index, y=chart[name], mode="lines", name=name
                ), row=1, col=1)
            fig.add_trace(go.Bar(
                x=chart.index, y=chart["Volume"], name="Khối lượng"
            ), row=2, col=1)
            fig.update_layout(
                title=f"{chart_symbol} • Technical overlay",
                height=650, xaxis_rangeslider_visible=False,
                hovermode="x unified", legend_orientation="h"
            )
            st.plotly_chart(fig, use_container_width=True)


with tab5:
    st.subheader("Phương pháp Growth + Value + GARP")
    st.markdown("""
    **Phạm vi và kỳ đầu tư**
    - Vũ trụ: cổ phiếu phổ thông HOSE + HNX.
    - Thanh khoản tối thiểu: giá trị giao dịch bình quân 20 phiên ≥ 2 tỷ đồng/ngày.
    - Kỳ đầu tư nghiên cứu: 6–12 tháng.
    - Đầu ra: Top 20 cổ phiếu có điểm tổng hợp cao nhất.
    
    **Trọng số VNS Quant Score**
    - Growth Score: 35%.
    - Value Score: 25%.
    - GARP Score: 40%.
    - Lớp kỹ thuật độc lập, không cộng điểm tổng hợp và không loại doanh nghiệp tốt chỉ vì xu hướng ngắn hạn.
    
    **Growth Score**
    - Doanh thu tăng trưởng 20%; LNST tăng trưởng 25%; EPS tăng trưởng 25%;
      ROE 15%; biên lợi nhuận gộp 10%; chất lượng dòng tiền 5%.
    
    **Value Score**
    - P/E so với ngành 25%; P/B so với ngành 15%; ROE 15%;
      CFO/LNST 20%; nợ/vốn chủ 10%; tăng trưởng lợi nhuận 15%.
    
    **GARP Score**
    - LNST tăng trưởng 20%; doanh thu tăng trưởng 10%; EPS tăng trưởng 10%;
      ROE 20%; PEG so với ngành 25%; CFO/LNST 15%.
    
    **Kiểm soát chất lượng dữ liệu**
    - Chỉ chấm điểm khi có trường dữ liệu thực tế; không thay dữ liệu thiếu bằng 0 hoặc 50.
    - Điểm tổng hợp chỉ được tạo khi cả ba điểm thành phần tồn tại.
    - Cần tối thiểu 65% độ phủ chỉ tiêu để vào Top 20.
    - Định giá được xếp hạng tương đối trong ngành; tránh so P/E ngân hàng với doanh nghiệp sản xuất.
    - Ngân hàng, bảo hiểm và chứng khoán có cấu trúc BCTC riêng; các chỉ tiêu không phù hợp sẽ để trống, không áp công thức doanh nghiệp sản xuất.
    
    **Nguồn dữ liệu BCTC**
    - Mặc định: KBS public API, lấy BCTC quý, chỉ tiêu tài chính, dòng tiền và bảng cân đối; không cần tài khoản SSI.
    - Có thể cấu hình FIREANT_ACCESS_TOKEN (OAuth2, scope symbols-read) để dùng FireAnt thay KBS.
    - Khi nguồn dữ liệu lỗi hoặc thiếu chỉ tiêu, hệ thống không tự tạo điểm giả.
    
    **Giới hạn**
    - Điểm số hiện là bộ lọc định lượng minh bạch, chưa phải mô hình đã được chứng minh có lợi nhuận vượt trội.
    - API snapshot hiện tại không đủ để backtest point-in-time 6–12 tháng; cần lịch sử ngày công bố BCTC và dữ liệu giá dài hơn.
    """)


with tab6:
    st.subheader("Kiểm định chiến lược 6–12 tháng")
    st.warning(
        "Chưa bật backtest Growth / Value / GARP vì cần dữ liệu BCTC point-in-time "
        "(chỉ tiêu đúng theo ngày công bố tại từng thời điểm). Dùng BCTC hiện tại để "
        "kiểm định quá khứ sẽ gây look-ahead bias và làm kết quả sai lệch."
    )
    st.write("Điều kiện để mở backtest chính thức:")
    st.markdown("""
    1. Có lịch sử báo cáo tài chính kèm ngày công bố thực tế.
    2. Có dữ liệu giá điều chỉnh tối thiểu 5 năm và cả mã đã hủy niêm yết nếu có.
    3. Tái cân bằng theo tháng hoặc quý; đo hiệu suất sau 6 và 12 tháng.
    4. Bao gồm phí, thuế, trượt giá, thanh khoản và giới hạn giá.
    5. So sánh riêng Growth, Value, GARP, danh mục tổng hợp và VN-Index.
    """)
    st.caption("Không hiển thị kết quả backtest giả hoặc dùng mô hình kỹ thuật cũ thay cho chiến lược cơ bản.")


st.caption("VNS Quant Growth + Value + GARP • Horizon 6–12 tháng • Top 20 • Technical overlay riêng")
