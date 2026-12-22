"""Fundamental Growth / Value / GARP scoring for VNS Quant.

KBS public financial reports are the default source. FireAnt can be selected
with an optional OAuth2 token. Missing fields remain NaN; the scorer never
fabricates fundamental values or assigns neutral scores to missing reports.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed

FIREANT_BASE = "https://api.fireant.vn"


def _as_float(value):
    if isinstance(value, dict):
        value = value.get("value", value.get("currentValue"))
    try:
        number = float(value)
        return number if np.isfinite(number) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _value(values, *keys):
    if not isinstance(values, dict):
        return np.nan
    lookup = {str(k).lower(): v for k, v in values.items()}
    for key in keys:
        if key.lower() in lookup:
            value = _as_float(lookup[key.lower()])
            if pd.notna(value):
                return value
    return np.nan



KBS_FINANCE_BASE = "https://kbbuddywts.kbsec.com.vn/iis-server/investment"


def _norm_label(value):
    value = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(value.lower().replace("/", " ").replace("-", " ").split())


def _kbs_get_finance(symbol, report_type, page=1, timeout=18):
    url = f"{KBS_FINANCE_BASE}/stock/finance-info/{symbol}"
    params = {
        "type": report_type, "termtype": 2, "termType": 2, "code": symbol,
        "page": page, "pageSize": 4, "unit": 1000000000, "languageid": 1,
    }
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json",
               "Accept-Language": "vi", "x-lang": "vi"}
    try:
        response = requests.get(url, params=params, headers=headers, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        return payload if isinstance(payload, dict) else {}
    except (requests.RequestException, ValueError):
        return {}


def _kbs_rows(payload):
    content = payload.get("Content", {}) if isinstance(payload, dict) else {}
    rows = []
    if isinstance(content, dict):
        for group_rows in content.values():
            if isinstance(group_rows, list):
                rows.extend(x for x in group_rows if isinstance(x, dict))
    return rows


def _kbs_find_row(payload, aliases):
    wanted = [_norm_label(x) for x in aliases]
    rows = _kbs_rows(payload)
    # Match preferred aliases first so "net revenue" wins over gross "revenue".
    for alias in wanted:
        for row in rows:
            label = _norm_label(row.get("NameEn", "")) + " " + _norm_label(row.get("Name", ""))
            if label.strip() == alias:
                return row
    for alias in wanted:
        for row in rows:
            label = _norm_label(row.get("NameEn", "")) + " " + _norm_label(row.get("Name", ""))
            if alias and alias in label:
                return row
    return None


def _kbs_series(payload, aliases):
    row = _kbs_find_row(payload, aliases)
    if row is None:
        return {}
    output = {}
    for i, head in enumerate(payload.get("Head", [])[:4]):
        try:
            year = int(head.get("YearPeriod"))
            term = str(head.get("TermCode", head.get("TermName", ""))).upper().strip()
            digits = [char for char in term if char in "1234"]
            quarter = int(digits[-1]) if digits else 0
            value = _as_float(row.get(f"Value{i+1}"))
            if quarter in (1, 2, 3, 4) and pd.notna(value):
                output[(year, quarter)] = value
        except (TypeError, ValueError, AttributeError):
            continue
    return output


def _kbs_industry_map():
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json",
               "Accept-Language": "vi", "x-lang": "vi"}
    try:
        response = requests.get(KBS_FINANCE_BASE + "/sector/all", headers=headers, timeout=15)
        response.raise_for_status()
        sectors = response.json()
    except Exception:
        return {}
    if not isinstance(sectors, list):
        return {}
    mapping = {}
    def fetch_sector(sector):
        code = sector.get("code")
        try:
            r = requests.get(KBS_FINANCE_BASE + "/sector/stock",
                             params={"code": code, "l": 1}, headers=headers, timeout=15)
            r.raise_for_status()
            payload = r.json()
            stocks = payload.get("stocks", []) if isinstance(payload, dict) else []
            return [(str(x.get("sb", x.get("symbol", ""))).upper(),
                     str(sector.get("name", code))) for x in stocks if isinstance(x, dict)]
        except Exception:
            return []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch_sector, x) for x in sectors if isinstance(x, dict)]
        for future in as_completed(futures):
            for symbol, industry in future.result():
                if symbol:
                    mapping[symbol] = industry
    return mapping


def fetch_kbs_financials(symbols, max_workers=12):
    """Fetch public KBS quarterly statements; no SSI/FireAnt login is required."""
    symbols = sorted(set(str(x).upper() for x in symbols if x))
    if not symbols:
        return [], "Không có mã đủ thanh khoản để tải BCTC."
    industry_map = _kbs_industry_map()
    jobs = []
    for symbol in symbols:
        jobs.extend([
            (symbol, "KQKD", 1), (symbol, "KQKD", 2),
            (symbol, "CSTC", 1), (symbol, "LCTT", 1), (symbol, "CDKT", 1),
        ])
    payloads = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_kbs_get_finance, *job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                payloads[job] = future.result()
            except Exception:
                payloads[job] = {}

    normalized = []
    for symbol in symbols:
        income1 = payloads.get((symbol, "KQKD", 1), {})
        income2 = payloads.get((symbol, "KQKD", 2), {})
        ratios = payloads.get((symbol, "CSTC", 1), {})
        cashflow = payloads.get((symbol, "LCTT", 1), {})
        balance = payloads.get((symbol, "CDKT", 1), {})

        sales = {}
        profit = {}
        eps = {}
        for report in (income1, income2):
            sales.update(_kbs_series(report, [
                "Net revenue", "Revenue from sales and services", "Doanh thu thuần",
                "Doanh thu bán hàng và cung cấp dịch vụ", "Revenue"
            ]))
            profit.update(_kbs_series(report, [
                "Profit after tax attributable to parent company",
                "Profit after tax of parent company", "Lợi nhuận sau thuế của cổ đông công ty mẹ",
                "Lợi nhuận sau thuế"
            ]))
            eps.update(_kbs_series(report, [
                "Basic earnings per share", "Earnings per share", "Lãi cơ bản trên cổ phiếu", "EPS"
            ]))
        cfo = _kbs_series(cashflow, [
            "Net cash flows from operating activities", "Net cash flow from operating activities",
            "Lưu chuyển tiền thuần từ hoạt động kinh doanh",
            "Cash flow from operating activities"
        ])
        debt = _kbs_series(balance, ["Total liabilities", "Tổng nợ phải trả"])
        equity = _kbs_series(balance, ["Total equity", "Owner's equity", "Vốn chủ sở hữu"])
        pe = _kbs_series(ratios, ["P/E", "Price earnings ratio"])
        pb = _kbs_series(ratios, ["P/B", "Price book value"])
        roe = _kbs_series(ratios, ["ROE", "Return on equity"])
        margin = _kbs_series(ratios, ["Gross profit margin", "Gross margin", "Biên lợi nhuận gộp"])

        periods = sorted(set(sales) | set(profit) | set(eps) | set(cfo) |
                         set(debt) | set(equity) | set(pe) | set(pb) | set(roe) | set(margin))
        for year, quarter in periods:
            values = {}
            mapping = [
                ("NetSale", sales), ("ParentCompanyShareholderProfitAfterTax", profit),
                ("BasicEPS", eps), ("CashflowFromOperatingActivity", cfo),
                ("TotalDebt", debt), ("StockHolderEquity", equity),
                ("PE", pe), ("PB", pb), ("ROE", roe), ("GrossMargin", margin),
            ]
            for key, series in mapping:
                if (year, quarter) in series:
                    values[key] = series[(year, quarter)]
            if "TotalDebt" in values and "StockHolderEquity" in values and values["StockHolderEquity"] > 0:
                values["TotalDebtOverEquity"] = values["TotalDebt"] / values["StockHolderEquity"]
            normalized.append({
                "symbol": symbol, "year": year, "quarter": quarter,
                "icbCode": industry_map.get(symbol, "Chưa phân ngành"),
                "icbName": industry_map.get(symbol, "Chưa phân ngành"),
                "financialValues": values,
            })
    if not normalized:
        return [], "KBS không trả về dữ liệu BCTC hợp lệ cho các mã đã lọc."
    return normalized, ""


def fetch_fireant_financials(access_token: str, timeout: int = 30):
    """Fetch eight recent quarterly periods for all listed companies in one call."""
    if not access_token:
        return [], "Chưa cấu hình FIREANT_ACCESS_TOKEN."
    url = FIREANT_BASE + "/symbols/all-financial-data"
    headers = {"Authorization": "Bearer " + access_token, "Accept": "application/json"}
    try:
        response = requests.get(url, params={"type": "Q", "count": 8},
                                headers=headers, timeout=timeout)
        if response.status_code in (401, 403):
            return [], "FireAnt từ chối xác thực (401/403). Kiểm tra token và quyền symbols-read."
        response.raise_for_status()
        payload = response.json()
        rows = payload if isinstance(payload, list) else payload.get("data", payload.get("items", []))
        if not isinstance(rows, list) or not rows:
            return [], "FireAnt không trả về dữ liệu BCTC quý."
        return rows, ""
    except requests.RequestException as exc:
        return [], "Không tải được BCTC FireAnt: " + str(exc)
    except (ValueError, TypeError, AttributeError) as exc:
        return [], "Dữ liệu BCTC FireAnt không đúng định dạng: " + str(exc)


def _quarter_rows(rows):
    clean = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            year = int(row.get("year"))
            quarter = int(row.get("quarter", 0))
        except (TypeError, ValueError):
            continue
        if 1 <= quarter <= 4:
            clean.append((year, quarter, row))
    return [x[2] for x in sorted(clean, key=lambda x: (x[0], x[1]))]


def _growth(current, previous):
    if pd.notna(current) and pd.notna(previous) and previous > 0:
        return current / previous - 1
    return np.nan


def _weighted_score(items):
    valid = [(float(score), float(weight)) for score, weight in items
             if pd.notna(score) and np.isfinite(score)]
    if not valid:
        return np.nan
    return sum(score * weight for score, weight in valid) / sum(weight for _, weight in valid)


def _linear(value, low, high):
    if pd.isna(value) or high <= low:
        return np.nan
    return float(np.clip((value - low) / (high - low) * 100, 0, 100))


def build_fundamental_frame(rows):
    """Create one point-in-time-latest snapshot per ticker from quarterly records."""
    grouped = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol", "")).strip().upper()
        if symbol:
            grouped.setdefault(symbol, []).append(row)

    records = []
    for symbol, raw_rows in grouped.items():
        periods = _quarter_rows(raw_rows)
        if not periods:
            continue
        latest = periods[-1]
        vals = latest.get("financialValues", {})
        prior4 = periods[-8:-4]
        recent4 = periods[-4:]

        def ttm_sum(period_set, *keys):
            values = [_value(p.get("financialValues", {}), *keys) for p in period_set]
            if len(values) != 4 or not all(pd.notna(x) for x in values):
                return np.nan
            return float(sum(values))

        revenue_ttm = ttm_sum(recent4, "NetSale", "TotalRevenue")
        revenue_prev = ttm_sum(prior4, "NetSale", "TotalRevenue")
        profit_ttm = ttm_sum(recent4, "ParentCompanyShareholderProfitAfterTax",
                             "ProfitAfterTax")
        profit_prev = ttm_sum(prior4, "ParentCompanyShareholderProfitAfterTax",
                              "ProfitAfterTax")
        cfo_ttm = ttm_sum(recent4, "CashflowFromOperatingActivity")
        eps_now = _value(vals, "BasicEPS")
        eps_old = _value(periods[-5].get("financialValues", {}), "BasicEPS") if len(periods) >= 5 else np.nan
        eps_growth = _value(vals, "BasicEPSGrowth")
        if pd.isna(eps_growth):
            eps_growth = _growth(eps_now, eps_old)

        roe = _value(vals, "ROE")
        gross_margin = _value(vals, "GrossMargin")
        pe = _value(vals, "PE")
        pb = _value(vals, "PB")
        debt_equity = _value(vals, "TotalDebtOverEquity")
        if pd.isna(debt_equity):
            debt = _value(vals, "TotalDebt")
            equity = _value(vals, "StockHolderEquity")
            debt_equity = debt / equity if pd.notna(debt) and pd.notna(equity) and equity > 0 else np.nan
        cash_quality = cfo_ttm / profit_ttm if pd.notna(cfo_ttm) and pd.notna(profit_ttm) and profit_ttm > 0 else np.nan

        # FireAnt ratio fields are stored as decimals; tolerate percent-style values.
        if pd.notna(roe) and abs(roe) > 1.5: roe /= 100
        if pd.notna(gross_margin) and abs(gross_margin) > 1.5: gross_margin /= 100
        sale_growth = _value(vals, "SaleGrowth")
        profit_growth = _value(vals, "ProfitGrowth")
        if pd.notna(sale_growth) and abs(sale_growth) > 2: sale_growth /= 100
        if pd.notna(profit_growth) and abs(profit_growth) > 2: profit_growth /= 100
        if pd.isna(sale_growth):
            sale_growth = _growth(revenue_ttm, revenue_prev)
        if pd.isna(profit_growth):
            profit_growth = _growth(profit_ttm, profit_prev)
        if pd.notna(eps_growth) and abs(eps_growth) > 2: eps_growth /= 100

        industry = str(latest.get("icbName") or latest.get("icbCode") or "Unknown")
        industry_key = _norm_label(industry)
        if any(term in industry_key for term in ("ngan hang", "bao hiem", "chung khoan")):
            # Debt/equity, gross margin and operating cash conversion are not comparable
            # with non-financial companies for banks, insurers and brokers.
            debt_equity = np.nan
            gross_margin = np.nan
            cash_quality = np.nan
        records.append({
            "Mã": symbol, "Ngành": industry,
            "Doanh thu tăng trưởng": sale_growth,
            "LNST tăng trưởng": profit_growth,
            "EPS tăng trưởng": eps_growth,
            "ROE": roe, "Biên LN gộp": gross_margin,
            "P/E": pe if pe > 0 else np.nan,
            "P/B": pb if pb > 0 else np.nan,
            "PEG": (pe / (eps_growth * 100)) if pd.notna(pe) and pd.notna(eps_growth) and eps_growth > 0 else np.nan,
            "CFO/ LN": cash_quality,
            "Nợ/VCSH": debt_equity if debt_equity >= 0 else np.nan,
            "Doanh thu TTM": revenue_ttm, "LNST TTM": profit_ttm,
            "Dòng tiền KD TTM": cfo_ttm,
            "Số quý": len(periods),
        })
    return pd.DataFrame(records)


def score_fundamentals(rows):
    """Return separate Growth, Value, GARP and composite scores (0-100)."""
    df = build_fundamental_frame(rows)
    if df.empty:
        return df

    # Cross-sectional valuation ranks are calculated within industry, not across unlike sectors.
    for source, target, ascending in [
        ("P/E", "P/E ngành", False), ("P/B", "P/B ngành", False),
        ("PEG", "PEG ngành", False),
    ]:
        # For lower valuation multiples, the lowest value should receive the highest score.
        df[target] = np.nan
        valid = df[source].where(df[source] > 0)
        df[target] = valid.groupby(df["Ngành"]).rank(pct=True, ascending=False) * 100
        small_groups = df.groupby("Ngành")["Mã"].transform("count") < 4
        if small_groups.any():
            df.loc[small_groups, target] = valid.rank(pct=True, ascending=False)[small_groups] * 100

    growth_scores, value_scores, garp_scores = [], [], []
    for _, row in df.iterrows():
        rev = _linear(row["Doanh thu tăng trưởng"], -0.05, 0.25)
        profit = _linear(row["LNST tăng trưởng"], -0.10, 0.35)
        eps = _linear(row["EPS tăng trưởng"], -0.10, 0.35)
        roe = _linear(row["ROE"], 0.05, 0.25)
        margin = _linear(row["Biên LN gộp"], 0.05, 0.40)
        cash = _linear(row["CFO/ LN"], -0.25, 1.25)
        debt = (100 - _linear(row["Nợ/VCSH"], 0.0, 3.0)) if pd.notna(row["Nợ/VCSH"]) else np.nan

        growth_inputs = [rev, profit, eps, roe, margin, cash]
        value_inputs = [row["P/E ngành"], row["P/B ngành"], roe, cash, debt, profit]
        garp_inputs = [profit, rev, eps, roe, row["PEG ngành"], cash]
        growth = (_weighted_score([(rev, 20), (profit, 25), (eps, 25),
                                   (roe, 15), (margin, 10), (cash, 5)])
                  if sum(pd.notna(x) for x in growth_inputs) >= 3 and
                  sum(pd.notna(x) for x in [rev, profit, eps]) >= 2 else np.nan)
        value = (_weighted_score([(row["P/E ngành"], 25), (row["P/B ngành"], 15),
                                  (roe, 15), (cash, 20), (debt, 10),
                                  (profit, 15)])
                 if sum(pd.notna(x) for x in value_inputs) >= 3 and
                 any(pd.notna(x) for x in [row["P/E ngành"], row["P/B ngành"]]) else np.nan)
        garp = (_weighted_score([(profit, 20), (rev, 10), (eps, 10),
                                 (roe, 20), (row["PEG ngành"], 25),
                                 (cash, 15)])
                if sum(pd.notna(x) for x in garp_inputs) >= 3 and
                sum(pd.notna(x) for x in [rev, profit, eps]) >= 2 else np.nan)
        growth_scores.append(growth)
        value_scores.append(value)
        garp_scores.append(garp)

    df["Growth Score"] = np.round(growth_scores, 1)
    df["Value Score"] = np.round(value_scores, 1)
    df["GARP Score"] = np.round(garp_scores, 1)
    df["Fundamental Coverage"] = df[[
        "Doanh thu tăng trưởng", "LNST tăng trưởng", "EPS tăng trưởng",
        "ROE", "Biên LN gộp", "P/E", "P/B", "CFO/ LN", "Nợ/VCSH"
    ]].notna().mean(axis=1) * 100

    # Do not rank a composite when any of the three lenses is unavailable.
    complete = df[["Growth Score", "Value Score", "GARP Score"]].notna().all(axis=1)
    df["VNS Quant Score"] = np.nan
    df.loc[complete, "VNS Quant Score"] = (
        0.35 * df.loc[complete, "Growth Score"] +
        0.25 * df.loc[complete, "Value Score"] +
        0.40 * df.loc[complete, "GARP Score"]
    ).round(1)
    df["Đánh giá"] = np.select(
        [df["VNS Quant Score"] >= 85, df["VNS Quant Score"] >= 75,
         df["VNS Quant Score"] >= 65, df["VNS Quant Score"] >= 50],
        ["Xuất sắc", "Rất tốt", "Tốt", "Trung bình"], default="Chưa đủ dữ liệu / Yếu"
    )
    return df.sort_values("VNS Quant Score", ascending=False, na_position="last").reset_index(drop=True)
