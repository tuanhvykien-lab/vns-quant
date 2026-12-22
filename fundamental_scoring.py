"""Fundamental Growth / Value / GARP scoring for VNS Quant.

FireAnt's all-financial-data endpoint requires an OAuth2 access token with
symbols-read scope. Missing fields remain NaN; the scorer never fabricates
fundamental values or assigns a neutral score to missing reports.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests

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

        industry = str(latest.get("icbCode") or latest.get("icbName") or "Unknown")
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
