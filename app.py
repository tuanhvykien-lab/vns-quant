import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="VNS Quant 4.0", page_icon="📈", layout="wide")

import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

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
st.title("📈 VNS Quant 4.0")
st.caption("Growth Stock Screen • HOSE + HNX • lọc thanh khoản toàn thị trường")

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
    """Detect VCP from a prior advance followed by distinct, tightening pullbacks."""
    data = frame.tail(126).copy()
    close = pd.to_numeric(data["Close"], errors="coerce")
    high = pd.to_numeric(data["High"], errors="coerce")
    low = pd.to_numeric(data["Low"], errors="coerce")
    volume = pd.to_numeric(data["Volume"], errors="coerce").fillna(0)
    empty = {
        "label": "Không đạt VCP", "score": 0.0, "count": 0, "depths": [], "legs": [],
        "pivot": np.nan, "pivot_distance": np.nan, "volume_ratio": np.nan,
        "atr_ratio": np.nan, "tightness": np.nan, "strict_trend": False,
        "early_trend": False, "descending": False, "higher_lows": False, "volume_dry": False,
        "breakout": False, "contractions": [],
    }
    if len(data) < 60 or close.isna().sum() > 3 or close.iloc[-1] <= 0:
        return empty

    # Detect 5-session local swing pivots. This is deliberately more sensitive
    # than a fixed 3% ZigZag so shallow T3/T4 contractions are not discarded.
    swings = []
    swing_window = 2
    for i in range(swing_window, len(data) - swing_window):
        hi_window = high.iloc[i-swing_window:i+swing_window+1]
        lo_window = low.iloc[i-swing_window:i+swing_window+1]
        is_high = high.iloc[i] >= hi_window.max()
        is_low = low.iloc[i] <= lo_window.min()
        if is_high and not is_low:
            swings.append((i, "H", float(high.iloc[i])))
        elif is_low and not is_high:
            swings.append((i, "L", float(low.iloc[i])))

    # Collapse consecutive pivots of the same type to the most extreme point.
    alternating = []
    for point in swings:
        if alternating and alternating[-1][1] == point[1]:
            prev = alternating[-1]
            if (point[2] > prev[2] if point[1] == "H" else point[2] < prev[2]):
                alternating[-1] = point
        else:
            alternating.append(point)

    # Completed contractions: each H -> following L must be followed by a
    # meaningful recovery before another contraction can be counted.
    contractions = []
    for j in range(len(alternating) - 2):
        peak, trough, rebound = alternating[j:j+3]
        if peak[1] != "H" or trough[1] != "L" or rebound[1] != "H":
            continue
        if not (peak[0] < trough[0] < rebound[0]) or peak[2] <= 0:
            continue
        depth = (peak[2] - trough[2]) / peak[2]
        duration = trough[0] - peak[0]
        recovery = (rebound[2] - trough[2]) / trough[2] if trough[2] > 0 else 0
        if 0.008 <= depth <= 0.40 and 2 <= duration <= 60 and recovery >= 0.010:
            contractions.append({
                "peak_i": peak[0], "trough_i": trough[0],
                "peak_date": data.index[peak[0]], "trough_date": data.index[trough[0]],
                "peak": peak[2], "trough": trough[2],
                "duration": int(duration), "depth": float(depth),
                "status": "Hoàn thành",
            })

    # Include the latest live H -> current low pullback even though it has not
    # rebounded yet. This is essential for identifying a VCP still forming.
    last_high = next((p for p in reversed(alternating) if p[1] == "H"), None)
    if last_high is not None:
        later_highs = [p for p in alternating if p[1] == "H" and p[0] > last_high[0]]
        active_start = last_high[0]
        active_low_i = active_start + int(np.argmin(low.iloc[active_start:].to_numpy()))
        active_low = float(low.iloc[active_low_i])
        active_depth = (last_high[2] - active_low) / last_high[2] if last_high[2] > 0 else 0
        active_duration = active_low_i - active_start
        last_completed_trough_i = contractions[-1]["trough_i"] if contractions else -1
        if (not later_highs and active_start > last_completed_trough_i
                and 0.008 <= active_depth <= 0.40 and 2 <= active_duration <= 60):
            # Avoid duplicating the same H-L leg already recorded as completed.
            duplicate = bool(contractions and contractions[-1]["peak_i"] == active_start)
            if not duplicate:
                contractions.append({
                    "peak_i": active_start, "trough_i": active_low_i,
                    "peak_date": data.index[active_start], "trough_date": data.index[active_low_i],
                    "peak": float(last_high[2]), "trough": active_low,
                    "duration": int(active_duration), "depth": float(active_depth),
                    "status": "Đang hình thành",
                })

    # Keep the most recent four candidate contractions FIRST. Re-anchor
    # only after this selection, otherwise the corrected N1 can be discarded
    # by the later [-4:] slice and the chart will still display the old peak.
    contractions = contractions[-4:]

    # Define N1 from the prior advance: locate the lowest Low in the
    # 126 sessions before the first pullback trough, then take the highest
    # High AFTER that low and BEFORE the first trough. Only accept this
    # anchor when the advance from that low to N1 is at least 30%.
    if contractions:
        first_leg = contractions[0]
        trough_i = int(first_leg["trough_i"])
        prior_start = max(0, trough_i - 126)
        prior_lows = low.iloc[prior_start:trough_i]
        if not prior_lows.empty and prior_lows.notna().any():
            advance_low_i = prior_start + int(np.nanargmin(prior_lows.to_numpy()))
            advance_low = float(low.iloc[advance_low_i])
            post_advance_highs = high.iloc[advance_low_i:trough_i + 1]
            if not post_advance_highs.empty and post_advance_highs.notna().any():
                n1_i = advance_low_i + int(np.nanargmax(post_advance_highs.to_numpy()))
                n1_price = float(high.iloc[n1_i])
                prior_rise = n1_price / advance_low - 1 if advance_low > 0 else 0
                if n1_i < trough_i and prior_rise >= 0.30:
                    # N1 trough is the absolute lowest Low AFTER N1 within
                    # the first pullback leg, not merely the initially detected
                    # local swing-low candidate.
                    post_n1_lows = low.iloc[n1_i:trough_i + 1]
                    n1_trough_i = n1_i + int(np.nanargmin(post_n1_lows.to_numpy()))
                    n1_trough = float(low.iloc[n1_trough_i])
                    first_leg["peak_i"] = n1_i
                    first_leg["peak_date"] = data.index[n1_i]
                    first_leg["peak"] = n1_price
                    first_leg["trough_i"] = n1_trough_i
                    first_leg["trough_date"] = data.index[n1_trough_i]
                    first_leg["trough"] = n1_trough
                    first_leg["depth"] = (n1_price - n1_trough) / n1_price
                    first_leg["duration"] = int(n1_trough_i - n1_i)
                    first_leg["left_anchor"] = True
                    first_leg["advance_low"] = advance_low
                    first_leg["prior_rise"] = prior_rise
                else:
                    first_leg["left_anchor"] = False

    depths = [x["depth"] for x in contractions]
    count = len(depths)
    # A small tolerance is allowed for forming patterns; strict VCP remains
    # required to contract monotonically.
    descending = bool(count >= 2 and all(depths[k] < depths[k-1] for k in range(1, count)))
    forming_descending = bool(
        count >= 2 and all(depths[k] <= depths[k-1] * 1.25 for k in range(1, count))
    )
    # A genuine VCP base should generally hold progressively higher lows.
    # Allow a small 5% tolerance only while the pattern is still forming.
    higher_lows_strict = bool(
        count >= 2 and all(
            contractions[k]["trough"] >= contractions[k-1]["trough"]
            for k in range(1, count)
        )
    )
    higher_lows_forming = bool(
        count >= 2 and all(
            contractions[k]["trough"] >= contractions[k-1]["trough"] * 0.95
            for k in range(1, count)
        )
    )
    legs = [
        f"N{i+1}: {x['peak']:,.0f}→{x['trough']:,.0f} ({x['depth']:.1%}, {x['duration']} phiên, {x.get('status', 'Hoàn thành')})"
        for i, x in enumerate(contractions)
    ]

    if count:
        last_leg = contractions[-1]
        pivot = float(last_leg["peak"])
        final_age = len(data) - 1 - last_leg["trough_i"]
        vol_last = float(volume.iloc[last_leg["peak_i"]:last_leg["trough_i"] + 1].mean())
        prior_vols = [float(volume.iloc[x["peak_i"]:x["trough_i"] + 1].mean()) for x in contractions[:-1]]
        prior_vol = float(np.mean(prior_vols[-2:])) if prior_vols else np.nan
    else:
        pivot, final_age, vol_last, prior_vol = np.nan, 999, np.nan, np.nan

    # Prior advance is measured BEFORE the first left-side peak of the VCP base.
    # Search the full price history for the lowest low in the preceding 126 sessions;
    # do not search only inside the 126-session base window.
    first_peak_i = contractions[0]["peak_i"] if contractions else 0
    first_peak = float(contractions[0]["peak"]) if contractions else np.nan
    first_peak_date = contractions[0]["peak_date"] if contractions else None
    prior_uptrend = False
    prior_advance = 0.0
    prior_low = np.nan
    if first_peak_date is not None and pd.notna(first_peak):
        peak_pos = frame.index.get_indexer([first_peak_date])[0]
        if peak_pos >= 0:
            full_low = pd.to_numeric(frame["Low"], errors="coerce")
            prior_start = max(0, peak_pos - 126)
            prior_window = full_low.iloc[prior_start:peak_pos]
            if not prior_window.empty and pd.notna(prior_window.min()) and prior_window.min() > 0:
                prior_low = float(prior_window.min())
                prior_advance = first_peak / prior_low - 1
                prior_uptrend = bool(prior_advance >= 0.30)

    vol_base = float(volume.tail(50).mean()) if len(volume) >= 50 else float(volume.mean())
    vol_ref = prior_vol if pd.notna(prior_vol) and prior_vol > 0 else vol_base
    volume_ratio = float(vol_last / max(vol_ref, 1.0)) if pd.notna(vol_last) else np.nan
    volume_dry = bool(pd.notna(volume_ratio) and volume_ratio <= 0.90)

    prev_close = close.shift(1)
    true_range = pd.concat([high-low, (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    atr14, atr50 = true_range.rolling(14).mean().iloc[-1], true_range.rolling(50).mean().iloc[-1]
    atr_ratio = float(atr14 / atr50) if pd.notna(atr14) and pd.notna(atr50) and atr50 > 0 else np.nan
    tightness = float((high.tail(15).max() - low.tail(15).min()) / max(close.iloc[-1], 1))

    full_close = pd.to_numeric(frame["Close"], errors="coerce")
    ma50, ma150, ma200 = full_close.rolling(50).mean(), full_close.rolling(150).mean(), full_close.rolling(200).mean()
    last = float(full_close.iloc[-1])
    ma50_now, ma150_now, ma200_now = ma50.iloc[-1], ma150.iloc[-1], ma200.iloc[-1]
    ma50_20 = ma50.iloc[-21] if len(ma50) >= 21 else np.nan
    ma200_20 = ma200.iloc[-21] if len(ma200) >= 21 else np.nan
    high252, low252 = full_close.tail(252).max(), full_close.tail(252).min()
    trend_core = bool(pd.notna(ma50_now) and pd.notna(ma150_now) and last > ma50_now and ma50_now > ma150_now and ma50_now > ma50_20)
    strict_trend = bool(trend_core and pd.notna(ma200_now) and pd.notna(ma200_20) and ma150_now > ma200_now and ma200_now > ma200_20 and last >= 1.25*low252 and last >= 0.75*high252)
    early_trend = bool(pd.notna(ma50_now) and last > ma50_now and pd.notna(ma50_20) and ma50_now > ma50_20)

    pivot_distance = float((pivot-last)/pivot) if pd.notna(pivot) and pivot > 0 else np.nan
    near_pivot = bool(pd.notna(pivot_distance) and -0.03 <= pivot_distance <= 0.08)
    breakout = bool(pd.notna(pivot) and last >= pivot and last <= pivot*1.05 and volume.iloc[-1] >= 1.4*max(vol_base, 1))
    recent_final = final_age <= 20
    final_leg_completed = bool(count and contractions[-1].get("status") == "Hoàn thành")
    strict = bool(
        prior_uptrend and strict_trend and descending and higher_lows_strict and count >= 3
        and final_leg_completed and recent_final and volume_dry
        and tightness <= 0.07 and near_pivot
    )
    # Early-forming VCP is a watchlist setup, so use wider tolerances than strict VCP.
    forming_age = final_age <= 45
    forming = bool(
        prior_uptrend and early_trend and count >= 2 and forming_age
        and forming_descending and higher_lows_forming and tightness <= 0.25
        and pd.notna(pivot_distance) and -0.18 <= pivot_distance <= 0.25
    )

    contraction_score = float(np.clip(1-depths[-1]/max(depths[0], 1e-6), 0, 1)*40) if count >= 2 else 0.0
    volume_score = float(np.clip(1-volume_ratio, 0, 1)*25) if pd.notna(volume_ratio) else 0.0
    tightness_score = float(np.clip(1-tightness/0.15, 0, 1)*20)
    trend_score = 15.0 if strict_trend else (10.0 if early_trend else 0.0)
    score = round(contraction_score + volume_score + tightness_score + trend_score, 1)
    label = "VCP chuẩn" if strict else ("VCP đang hình thành" if forming else "Không đạt VCP")
    return {
        "label": label, "score": score, "count": count, "depths": depths, "legs": legs,
        "pivot": pivot, "pivot_distance": pivot_distance, "volume_ratio": volume_ratio,
        "atr_ratio": atr_ratio, "tightness": tightness, "strict_trend": strict_trend,
        "early_trend": early_trend, "descending": descending,
        "higher_lows": higher_lows_strict, "volume_dry": volume_dry,
        "breakout": breakout, "contractions": contractions,
    }

@st.cache_data(ttl=1800, show_spinner=False)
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

    # Detect the current VCP setup, then look back for a confirmed base
    # that broke out during the last 10 completed sessions.
    vcp_info = detect_vcp(frame, rs120)
    vcp_label = vcp_info["label"]
    recent_breakout = None
    lookback_sessions = min(10, len(frame) - 150)
    for days_ago in range(1, max(1, lookback_sessions) + 1):
        breakout_i = len(frame) - days_ago
        if breakout_i < 151:
            continue
        base_frame = frame.iloc[:breakout_i]
        base_info = detect_vcp(base_frame)
        if base_info["label"] != "VCP chuẩn" or pd.isna(base_info.get("pivot")):
            continue
        pivot_level = float(base_info["pivot"])
        breakout_close = float(c.iloc[breakout_i])
        prior_close = float(c.iloc[breakout_i - 1])
        breakout_volume = float(v.iloc[breakout_i])
        prior_avg50 = float(v.iloc[max(0, breakout_i - 50):breakout_i].mean())
        crossed_pivot = prior_close <= pivot_level and breakout_close > pivot_level
        volume_confirmed = prior_avg50 > 0 and breakout_volume >= 1.4 * prior_avg50
        if crossed_pivot and volume_confirmed:
            current_price = float(c.iloc[-1])
            # Keep only breakouts that remain valid: price has not fallen back
            # below the pivot and is not excessively extended from it.
            if pivot_level <= current_price <= pivot_level * 1.10:
                recent_breakout = {
                    "pivot": pivot_level,
                    "age": int(days_ago),
                    "breakout_date": c.index[breakout_i],
                    "breakout_volume_ratio": breakout_volume / prior_avg50,
                }
                break
    if recent_breakout is not None:
        # Preserve the VCP structure measured immediately before the breakout,
        # rather than showing a newly recalculated/possibly vanished base.
        vcp_info = base_info.copy()
        vcp_info["pivot_distance"] = (
            (recent_breakout["pivot"] - float(c.iloc[-1])) / recent_breakout["pivot"]
        )
        vcp_info["breakout"] = True
        vcp_label = "VCP vừa breakout"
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
        "VCP Score": vcp_info["score"], "VCP": vcp_label,
        "VCP Đạt": vcp_label == "VCP chuẩn", "VCP Số nhịp": vcp_info["count"],
        "VCP Breakout mới": recent_breakout is not None,
        "VCP Breakout cách đây (phiên)": recent_breakout["age"] if recent_breakout else np.nan,
        "VCP Ngày breakout": recent_breakout["breakout_date"] if recent_breakout else pd.NaT,
        "VCP Giá pivot breakout": recent_breakout["pivot"] if recent_breakout else np.nan,
        "VCP KL ngày breakout": recent_breakout["breakout_volume_ratio"] if recent_breakout else np.nan,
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
m1.metric("Vốn mô phỏng", f"{capital:,.0f} đ")
m2.metric("Mã trong vũ trụ", f"{len(UNIVERSE):,} mã")
m3.metric("Kỳ nắm giữ nghiên cứu", "20–60 phiên")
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

with st.status(f"Đang tải dữ liệu cho {len(UNIVERSE):,} mã HOSE và HNX…", expanded=False) as load_status:
    price_map, failed, price_stats = load_prices(tuple(UNIVERSE))
    load_status.update(label=f"Đã tải dữ liệu {len(price_map)}/{len(UNIVERSE)} mã. Đang kiểm tra VN-Index…")
    market_frame = load_market_index()
    load_status.update(label=f"Hoàn tất tải dữ liệu: {len(price_map)}/{len(UNIVERSE)} mã.", state="complete")

# Feature results are cached per symbol/frame for 30 minutes. Streamlit reruns
# after tab changes, chart selection and downloads should not recalculate VCP
# for the entire market each time.
records = []
feature_items = list(price_map.items())
feature_progress = st.progress(0, text="Đang tính chỉ báo và nhận diện VCP…")
feature_status = st.empty()
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {
        pool.submit(make_features, sym, frame, market_frame): sym
        for sym, frame in feature_items
    }
    for completed, future in enumerate(as_completed(futures), start=1):
        try:
            item = future.result()
            if item is not None:
                records.append(item)
        except Exception as exc:
            feature_status.warning(f"Lỗi tính dữ liệu một số mã ({futures[future]}): {exc}")
        feature_progress.progress(
            completed / max(len(feature_items), 1),
            text=f"Đang tính chỉ báo và nhận diện VCP… {completed}/{len(feature_items)} mã"
        )
feature_progress.empty()
feature_status.empty()

# Exclude stocks with 20-session average traded value below VND 2 billion/day.
records = [x for x in records if pd.notna(x.get("GTGD TB 20P")) and x["GTGD TB 20P"] >= 2_000_000_000]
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

# VCP is the primary and independent screening framework.
vcp_data = pd.DataFrame(records)
vcp_data = vcp_data[vcp_data["VCP"].isin(["VCP chuẩn", "VCP đang hình thành", "VCP vừa breakout"])].copy()
vcp_data = vcp_data.sort_values(
    ["VCP", "VCP Score", "Relative Strength 120P", "GTGD TB 20P"],
    key=lambda col: col.map({"VCP vừa breakout": 0, "VCP chuẩn": 1, "VCP đang hình thành": 2}) if col.name == "VCP" else col,
    ascending=[True, False, False, False],
    na_position="last",
).reset_index(drop=True)

rs_available = int(pd.DataFrame(records)["Relative Strength 20P"].notna().sum())
rs120_available = int(pd.DataFrame(records)["Relative Strength 120P"].notna().sum())
if market_frame is None or market_frame.empty or rs120_available == 0:
    st.warning("Thiếu dữ liệu VN-Index/Relative Strength. VCP vẫn được phân tích cấu trúc giá, nhưng đánh giá xu hướng sẽ kém tin cậy.")
else:
    index_source = market_frame.attrs.get("source", "Nguồn dự phòng")
    st.success(f"VN-Index đã tải {len(market_frame)} phiên từ {index_source} • RS 120P: {rs120_available}/{len(records)} mã")

latest = pd.to_datetime(pd.DataFrame(records)["Ngày dữ liệu"]).max()
st.caption(f"Dữ liệu mới nhất: {latest:%d/%m/%Y} • Mã tải được: {len(price_map)}/{len(UNIVERSE)} • KBS: {price_stats['kbs']} • Yahoo: {price_stats['yahoo']} • Đủ thanh khoản ≥2 tỷ/ngày: {len(records)} mã")

standard_count = int((vcp_data["VCP"] == "VCP chuẩn").sum())
forming_count = int((vcp_data["VCP"] == "VCP đang hình thành").sum())
breakout_count = int(vcp_data["VCP Breakout mới"].fillna(False).sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("VCP chuẩn", standard_count)
c2.metric("VCP đang hình thành", forming_count)
c3.metric("VCP vừa breakout (10P)", breakout_count)
c4.metric("Tổng mã đạt VCP", len(vcp_data))

tab0, tab1, tab2 = st.tabs(["🔎 Bộ lọc VCP", "📖 Phương pháp VCP", "🧪 Backtest"])

with tab0:
    st.subheader("Sàng lọc VCP theo Mark Minervini")
    st.caption(
        "VCP là tiêu chí sàng lọc chính. Ba trạng thái được hiển thị riêng: VCP chuẩn, VCP đang hình thành và VCP vừa breakout trong 10 phiên gần nhất. "
        "Vũ trụ gồm HOSE và HNX; danh sách cổ phiếu lấy từ KBS công khai; giá ưu tiên KBS, dự phòng Yahoo Finance; thanh khoản bình quân 20 phiên tối thiểu 2 tỷ đồng/ngày. VCP chuẩn giữ tiêu chuẩn nghiêm ngặt; VCP đang hình thành là danh sách theo dõi sớm với điều kiện co hẹp linh hoạt hơn. Relative Strength là tiêu chí bổ trợ."
    )
    if vcp_data.empty:
        st.info("Chưa có cổ phiếu đạt VCP chuẩn hoặc VCP đang hình thành ở lần cập nhật dữ liệu này. Kiểm tra ngày dữ liệu, độ phủ mã và các điều kiện nhận diện.")
    else:
        cols = [
            "Mã", "Giá", "VCP Số nhịp", "VCP Độ sâu",
            "VCP Pivot", "VCP Cách Pivot", "VCP Chi tiết nhịp", "VCP Độ chặt 15P",
            "VCP Tỷ lệ KL", "VCP Breakout cách đây (phiên)", "VCP Ngày breakout",
            "VCP Giá pivot breakout", "VCP KL ngày breakout",
            "Relative Strength 120P", "GTGD TB 20P"
        ]

        def show_vcp_group(group, heading, explanation):
            st.markdown(f"**{heading}**")
            st.caption(explanation)
            if group.empty:
                st.info("Chưa có mã nào thuộc nhóm này ở lần cập nhật hiện tại.")
                return
            view = group[cols].copy()
            view["Giá"] = view["Giá"].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
            view["VCP Pivot"] = view["VCP Pivot"].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
            view["VCP Giá pivot breakout"] = view["VCP Giá pivot breakout"].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
            view["VCP KL ngày breakout"] = view["VCP KL ngày breakout"].map(lambda x: f"{x:.2f}x" if pd.notna(x) else "—")
            view["VCP Ngày breakout"] = pd.to_datetime(view["VCP Ngày breakout"], errors="coerce").dt.strftime("%d/%m/%Y").fillna("—")
            view["VCP Breakout cách đây (phiên)"] = view["VCP Breakout cách đây (phiên)"].map(lambda x: f"{int(x)}" if pd.notna(x) else "—")
            for col in ["VCP Cách Pivot", "VCP Độ chặt 15P", "VCP Tỷ lệ KL", "Relative Strength 120P"]:
                view[col] = view[col].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
            view["GTGD TB 20P"] = view["GTGD TB 20P"].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
            st.dataframe(view, use_container_width=True, hide_index=True)

        breakout_recent = vcp_data[vcp_data["VCP"] == "VCP vừa breakout"].copy()
        standard = vcp_data[vcp_data["VCP"] == "VCP chuẩn"].copy()
        forming = vcp_data[vcp_data["VCP"] == "VCP đang hình thành"].copy()
        show_vcp_group(
            breakout_recent, "VCP VỪA BREAKOUT (10 PHIÊN GẦN NHẤT)",
            "Đã có VCP chuẩn trước ngày vượt Pivot; đóng cửa vượt Pivot với khối lượng ít nhất 1,4 lần bình quân 50 phiên và hiện vẫn giữ trên Pivot, không tăng quá 10% so với Pivot."
        )
        st.divider()
        show_vcp_group(
            standard, "VCP CHUẨN",
            "Mẫu hình đạt bộ điều kiện nghiêm ngặt hơn; đang ở gần vùng Pivot và chưa được xếp vào nhóm breakout mới."
        )
        st.divider()
        show_vcp_group(
            forming, "VCP ĐANG HÌNH THÀNH",
            "Mẫu hình co hẹp sớm, chưa xác nhận đầy đủ như VCP chuẩn; đưa vào danh sách theo dõi, không xem là tín hiệu mua."
        )
        st.download_button(
            "Tải danh sách tổng hợp VCP CSV",
            vcp_data.to_csv(index=False).encode("utf-8-sig"),
            "vns_quant_vcp.csv", "text/csv", key="download_vcp"
        )

        st.divider()
        st.subheader("Biểu đồ kiểm tra mô hình VCP")
        chart_symbols = vcp_data["Mã"].dropna().astype(str).tolist()
        selected_symbol = st.selectbox(
            "Chọn cổ phiếu để xem biểu đồ",
            chart_symbols,
            key="vcp_chart_symbol"
        )
        chart_frame = price_map.get(selected_symbol)
        if chart_frame is None or chart_frame.empty:
            st.warning("Không có dữ liệu giá để vẽ biểu đồ cho mã này.")
        else:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots

            chart_data = chart_frame.tail(180).copy()
            chart_data["MA50"] = chart_frame["Close"].rolling(50).mean().reindex(chart_data.index)
            chart_data["MA150"] = chart_frame["Close"].rolling(150).mean().reindex(chart_data.index)
            chart_data["MA200"] = chart_frame["Close"].rolling(200).mean().reindex(chart_data.index)
            chart_vcp = detect_vcp(chart_frame)
            fig = make_subplots(
                rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                row_heights=[0.72, 0.28]
            )
            fig.add_trace(go.Candlestick(
                x=chart_data.index, open=chart_data["Open"], high=chart_data["High"],
                low=chart_data["Low"], close=chart_data["Close"], name="Giá"
            ), row=1, col=1)
            for ma_name, ma_color in [("MA50", "#f59e0b"), ("MA150", "#3b82f6"), ("MA200", "#a855f7")]:
                fig.add_trace(go.Scatter(
                    x=chart_data.index, y=chart_data[ma_name], mode="lines",
                    name=ma_name, line={"width": 1.3, "color": ma_color}
                ), row=1, col=1)
            if pd.notna(chart_vcp.get("pivot")):
                fig.add_hline(
                    y=float(chart_vcp["pivot"]), line_dash="dash",
                    line_color="#d97706", annotation_text="Pivot",
                    row=1, col=1
                )
            contractions = chart_vcp.get("contractions", [])
            peak_x, peak_y, trough_x, trough_y = [], [], [], []
            for i, leg in enumerate(contractions, start=1):
                peak_x.append(leg["peak_date"]); peak_y.append(leg["peak"])
                trough_x.append(leg["trough_date"]); trough_y.append(leg["trough"])
            if peak_x:
                fig.add_trace(go.Scatter(
                    x=peak_x, y=peak_y, mode="markers+text",
                    text=[f"Đỉnh N{i}" for i in range(1, len(peak_x)+1)],
                    textposition="top center", name="Đỉnh nhịp",
                    marker={"symbol": "triangle-down", "size": 10, "color": "#dc2626"}
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=trough_x, y=trough_y, mode="markers+text",
                    text=[f"Đáy N{i}" for i in range(1, len(trough_x)+1)],
                    textposition="bottom center", name="Đáy nhịp",
                    marker={"symbol": "triangle-up", "size": 10, "color": "#16a34a"}
                ), row=1, col=1)
            fig.add_trace(go.Bar(
                x=chart_data.index, y=chart_data["Volume"], name="Khối lượng",
                marker_color="#64748b"
            ), row=2, col=1)
            fig.update_layout(
                title=f"{selected_symbol} • {chart_vcp['label']}",
                height=760, xaxis_rangeslider_visible=False,
                legend_orientation="h", legend_y=1.02,
                margin={"l": 10, "r": 10, "t": 75, "b": 10},
                hovermode="x unified"
            )
            fig.update_yaxes(title_text="Giá (VND)", row=1, col=1)
            fig.update_yaxes(title_text="Khối lượng", row=2, col=1)
            st.plotly_chart(fig, use_container_width=True)
            if contractions:
                leg_table = pd.DataFrame([{
                    "Nhịp": f"N{i+1}",
                    "Ngày đỉnh": pd.to_datetime(x["peak_date"]).strftime("%d/%m/%Y"),
                    "Giá đỉnh": x["peak"],
                    "Ngày đáy": pd.to_datetime(x["trough_date"]).strftime("%d/%m/%Y"),
                    "Giá đáy": x["trough"],
                    "Biên độ co hẹp": x["depth"],
                    "Thời gian (phiên)": x["duration"]
                } for i, x in enumerate(contractions)])
                st.dataframe(
                    leg_table.style.format({
                        "Giá đỉnh": "{:,.0f}", "Giá đáy": "{:,.0f}",
                        "Biên độ co hẹp": "{:.1%}"
                    }),
                    use_container_width=True, hide_index=True
                )
            else:
                st.info("Thuật toán chưa xác nhận được nhịp co hẹp hoàn chỉnh cho mã này.")


with tab1:
    st.markdown("""
    **VCP theo Mark Minervini — ba trạng thái:**

    - **VCP vừa breakout:** trong 10 phiên gần nhất, cổ phiếu đã có VCP chuẩn trước phiên vượt Pivot, đóng cửa vượt Pivot với khối lượng ít nhất 1,4 lần bình quân 50 phiên; giá hiện vẫn trên Pivot và không cao hơn Pivot quá 10%.
    - **VCP chuẩn:** xu hướng kiểu Trend Template (giá trên MA50, MA50 trên MA150, MA150 trên MA200, MA200 đi lên; giá nằm trong vùng 25% so với đỉnh 52 tuần và cao hơn ít nhất 25% so với đáy 52 tuần), tối thiểu 2 nhịp co hẹp giảm dần, khối lượng co lại, nền 15 phiên chặt không quá 8%, giá cách Pivot không quá 8%.
    - **VCP đang hình thành:** xu hướng tăng sớm hơn, tối thiểu 2 nhịp co hẹp giảm dần, độ chặt tối đa 12%, có dấu hiệu cạn cung qua volume hoặc ATR và ở gần Pivot.
    - **Pivot:** đỉnh của nhịp co hẹp cuối; breakout được đánh dấu riêng khi giá vượt Pivot không quá 5% với khối lượng phiên ít nhất 1,4 lần trung bình 50 phiên.
    - **Thời gian:** dùng tối đa 126 phiên gần nhất (xấp xỉ 6 tháng) để nhận diện cấu trúc, nhưng cần lịch sử dài hơn để kiểm tra MA150/MA200 và vùng đỉnh/đáy 52 tuần.
    - **Relative Strength:** so sánh hiệu suất 120 phiên với VN-Index; đây là proxy, chưa phải RS Rating percentile chính thức của Minervini.
    - **Thanh khoản:** bình quân giá trị giao dịch 20 phiên tối thiểu 2 tỷ đồng/ngày.
    - **Phạm vi:** HOSE và HNX. Nguồn danh sách ưu tiên SSI FastConnect, dự phòng KBS; giá ưu tiên KBS công khai, dự phòng Yahoo Finance; có thể thiếu dữ liệu ở một số mã.
    - **Lưu ý:** nhận diện swing tự động là phép xấp xỉ kỹ thuật, cần kiểm tra biểu đồ trước khi ra quyết định.
    """)
    st.write(f"Danh sách mã từ nguồn: {len(UNIVERSE)}")
    st.write(f"Mã tải được: {len(price_map)}")
    st.write(f"Mã đủ dữ liệu và thanh khoản: {len(records)}")
    if failed:
        st.write("Mã thiếu dữ liệu giá: " + ", ".join(failed))

st.caption("VNS Quant 4.0 • VCP theo Mark Minervini • Không tự động đặt lệnh")


with tab2:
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
