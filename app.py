import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title='VNS Quant', page_icon='📈', layout='wide')

UNIVERSE = '''AAA ACB ANV ASM BCM BID BMP BSR BVH BWE CII CMG CNG CTD CTG CTR DBC DCM DGC DGW DIG DPM DPR DRI DXG EIB EVF FPT FRT GAS GEX GMD HAG HCM HDB HDG HPG HSG HT1 HVN IDC IJC KBC KDH KSB LCG LPB MBB MSN MWG NKG NLG NT2 NVL OCB PAN PC1 PDR PET PHR PLX PNJ POW PPC PVD PVT REE SAB SBT SHB SSB SSI STB SZC TCB TCH TCL TLG TPB TRA VCB VCG VCI VGC VHC VHM VIB VIC VIX VJC VND VNM VPB VPI VRE VTP ACV BAF BFC BIC BMC BTT CEO CSV D2D DCL DHT DMC DPG DXS ELC FCN FIT GIL HAH HAX HDC HHS HNG HQC HUT ITA KDC KHG LIX LSS MSH NAF NCT NTL OIL PGC PGV QCG SCS SJF SJS SMC SRA TDC TNG TTA TV2 VAF VOS VTO'''.split()
UNIVERSE = list(dict.fromkeys(UNIVERSE))[:150]

st.title('📈 VNS Quant – Vietnam Stock Screener')
st.caption('Hybrid quant model • 20–60 phiên • 150 mã theo dõi • vốn mô phỏng 500.000.000 VND')

with st.sidebar:
    st.header('Thiết lập')
    capital = st.number_input('Vốn mô phỏng (VND)', min_value=10_000_000, value=500_000_000, step=10_000_000)
    max_positions = st.slider('Số mã tối đa', 5, 15, 10)
    refresh_auto = st.toggle('Tự tải lại trang mỗi 30 phút', value=True)
    st.caption('Tự tải lại chỉ hoạt động khi trình duyệt đang mở. Dữ liệu Yahoo Finance có thể trễ, thiếu hoặc bị giới hạn.')

if refresh_auto:
    st_autorefresh(interval=30 * 60 * 1000, key='vns_auto_refresh')

@st.cache_data(ttl=1800, show_spinner=False)
def load_prices(symbols, period='1y'):
    frames = {}
    errors = []
    # Chia lô để giảm nguy cơ bị giới hạn truy cập.
    for start in range(0, len(symbols), 25):
        batch = symbols[start:start+25]
        yf_symbols = [f'{s}.VN' for s in batch]
        try:
            raw = yf.download(yf_symbols, period=period, interval='1d', auto_adjust=False,
                              group_by='ticker', threads=False, progress=False, timeout=25)
            if raw is None or raw.empty:
                errors.extend(batch)
                continue
            for sym in batch:
                key = f'{sym}.VN'
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if key not in raw.columns.get_level_values(0):
                            errors.append(sym); continue
                        df = raw[key].copy()
                    else:
                        df = raw.copy()
                    needed = ['Close', 'High', 'Low', 'Volume']
                    if not all(c in df.columns for c in needed):
                        errors.append(sym); continue
                    df = df[needed].dropna(subset=['Close'])
                    df = df[df['Volume'].fillna(0) > 0]
                    if len(df) >= 60:
                        frames[sym] = df
                    else:
                        errors.append(sym)
                except Exception:
                    errors.append(sym)
        except Exception:
            errors.extend(batch)
        time.sleep(0.25)
    return frames, sorted(set(errors))

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def score_stock(sym, df):
    c = df['Close'].astype(float)
    v = df['Volume'].astype(float)
    last = c.iloc[-1]
    if len(c) < 60 or not np.isfinite(last) or last <= 0:
        return None
    ret20 = c.pct_change(20).iloc[-1]
    ret60 = c.pct_change(60).iloc[-1]
    sma20, sma50 = c.rolling(20).mean().iloc[-1], c.rolling(50).mean().iloc[-1]
    vol_ratio = v.iloc[-5:].mean() / max(v.iloc[-20:].mean(), 1)
    r = rsi(c).iloc[-1]
    vol = c.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252)
    # Điểm tổng hợp 0-100: xu hướng + động lượng + thanh khoản + tránh quá mua.
    trend = 50 + 25 * np.tanh(((last / sma50) - 1) * 4) if sma50 else 50
    momentum = 50 + 25 * np.tanh((0.55 * ret20 + 0.45 * ret60) * 3)
    volume = 50 + 15 * np.tanh((vol_ratio - 1) * 1.5)
    meanrev = 100 - min(abs(float(r) - 58) * 1.15, 65) if np.isfinite(r) else 50
    risk = 100 - min(float(vol) * 65, 60) if np.isfinite(vol) else 50
    score = 0.30*trend + 0.30*momentum + 0.15*volume + 0.15*meanrev + 0.10*risk
    return {'Mã': sym, 'Giá gần nhất': last, '20 phiên': ret20, '60 phiên': ret60,
            'RSI14': r, 'Vol/Vol20': vol_ratio, 'Biến động năm': vol,
            'Điểm VNS': score, 'Trên SMA50': bool(last > sma50), 'Ngày dữ liệu': df.index[-1]}

st.info('Nguồn dữ liệu ban đầu: Yahoo Finance (mã dạng FPT.VN). Đây là nguồn công khai không yêu cầu tài khoản chứng khoán; độ phủ và độ trễ không được bảo đảm. Chưa dùng cho đặt lệnh thật.')
col1, col2, col3 = st.columns(3)
col1.metric('Vốn mô phỏng', f'{capital:,.0f} đ')
col2.metric('Vũ trụ theo dõi', f'{len(UNIVERSE)} mã')
col3.metric('Thời gian nắm giữ mục tiêu', '20–60 phiên')

if st.button('🔄 Cập nhật dữ liệu ngay', type='primary'):
    load_prices.clear()

with st.spinner('Đang tải dữ liệu giá công khai… lần đầu có thể mất vài phút.'):
    prices, failed = load_prices(tuple(UNIVERSE))

rows = []
for sym, df in prices.items():
    item = score_stock(sym, df)
    if item:
        rows.append(item)
rank = pd.DataFrame(rows)

if rank.empty:
    st.error('Hiện chưa tải được dữ liệu. Yahoo Finance có thể đang giới hạn truy cập hoặc không có dữ liệu cho các mã này. Hãy thử lại sau.')
    st.stop()

rank = rank.sort_values('Điểm VNS', ascending=False).reset_index(drop=True)
rank.insert(0, 'Hạng', np.arange(1, len(rank)+1))
last_date = pd.to_datetime(rank['Ngày dữ liệu']).max()
st.caption(f'Cập nhật dữ liệu gần nhất trong tập mã: {last_date:%d/%m/%Y} • Tải được {len(prices)}/{len(UNIVERSE)} mã • Cache 30 phút')

buy_candidates = rank[(rank['Điểm VNS'] >= 60) & (rank['Trên SMA50'])].head(max_positions).copy()
per_stock = capital / max_positions
buy_candidates['Vốn phân bổ (ước tính)'] = per_stock
buy_candidates['Số cổ phiếu (ước tính)'] = (per_stock / buy_candidates['Giá gần nhất']).fillna(0).astype(int)

p1, p2 = st.tabs(['🏆 Xếp hạng 150 mã', '💼 Danh mục mô phỏng'])
with p1:
    st.subheader('Bảng xếp hạng tín hiệu')
    view = rank.copy()
    for col in ['20 phiên', '60 phiên', 'Biến động năm']:
        view[col] = view[col].map(lambda x: f'{x:.1%}' if pd.notna(x) else '—')
    view['Giá gần nhất'] = view['Giá gần nhất'].map(lambda x: f'{x:,.0f}')
    view['Điểm VNS'] = view['Điểm VNS'].map(lambda x: f'{x:.1f}')
    view['RSI14'] = view['RSI14'].map(lambda x: f'{x:.1f}' if pd.notna(x) else '—')
    view['Vol/Vol20'] = view['Vol/Vol20'].map(lambda x: f'{x:.2f}x' if pd.notna(x) else '—')
    st.dataframe(view.drop(columns=['Ngày dữ liệu']), use_container_width=True, hide_index=True)
    st.download_button('Tải bảng xếp hạng CSV', rank.to_csv(index=False).encode('utf-8-sig'), 'vns_quant_ranking.csv', 'text/csv')
with p2:
    st.subheader('Danh mục mô phỏng theo điểm số')
    st.caption(f'Chỉ chọn mã có điểm từ 60 và giá trên SMA50. Phân bổ đều tối đa {max_positions} vị thế; không phải khuyến nghị mua.')
    if buy_candidates.empty:
        st.warning('Chưa có mã nào đạt điều kiện sàng lọc hiện tại.')
    else:
        display = buy_candidates[['Mã','Giá gần nhất','Điểm VNS','20 phiên','60 phiên','RSI14','Vốn phân bổ (ước tính)','Số cổ phiếu (ước tính)']].copy()
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.metric('Tổng vốn dự kiến phân bổ', f'{buy_candidates["Vốn phân bổ (ước tính)"].sum():,.0f} đ')
    st.caption('Mô phỏng chưa tính phí, thuế, trượt giá, lô giao dịch, room, thanh khoản thực tế và giới hạn biên độ.')

with st.expander('Thông tin dữ liệu và giới hạn mô hình'):
    st.write(f'- Mã tải thành công: {len(prices)} / {len(UNIVERSE)}')
    st.write(f'- Mã chưa tải được: {len(failed)}')
    if failed:
        st.write(', '.join(failed))
    st.write('- Điểm số là bộ lọc kỹ thuật thử nghiệm, không phải xác suất sinh lời.')
    st.write('- Dữ liệu Yahoo Finance có thể trễ, thiếu, bị điều chỉnh hoặc giới hạn truy cập; cần đối chiếu nguồn chính thức trước khi sử dụng.')
    st.write('- Ứng dụng chỉ cập nhật khi được mở/được tải lại; Community Cloud có thể ngủ khi không hoạt động.')

st.caption('VNS Quant Web • Bản thử nghiệm 0.1 • Không tự động đặt lệnh')
