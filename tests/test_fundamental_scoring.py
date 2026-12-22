import unittest

from fundamental_scoring import _kbs_series, score_fundamentals


class FundamentalScoringTests(unittest.TestCase):
    def test_kbs_quarter_series_parser(self):
        payload = {
            "Head": [
                {"YearPeriod": 2026, "TermCode": "Q3"},
                {"YearPeriod": 2026, "TermCode": "Q2"},
                {"YearPeriod": 2026, "TermCode": "Q1"},
                {"YearPeriod": 2025, "TermCode": "Q4"},
            ],
            "Content": {
                "Kết quả kinh doanh": [
                    {"Name": "Doanh thu thuần", "NameEn": "Net revenue",
                     "Value1": 30, "Value2": 20, "Value3": 10, "Value4": 8}
                ]
            }
        }
        series = _kbs_series(payload, ["Net revenue", "Doanh thu thuần"])
        self.assertEqual(series[(2026, 3)], 30)
        self.assertEqual(series[(2025, 4)], 8)

    def test_three_scores_and_composite_are_generated_with_coverage(self):
        rows = []
        for symbol, sector, scale in [("AAA", "Industry A", 1.0),
                                      ("BBB", "Industry A", 1.2),
                                      ("CCC", "Industry A", 0.8)]:
            for year, quarter in [
                (2024, 4), (2025, 1), (2025, 2), (2025, 3),
                (2025, 4), (2026, 1), (2026, 2), (2026, 3)
            ]:
                factor = 1.0 + (year - 2024) * 0.12 + quarter * 0.02
                values = {
                    "NetSale": 100 * scale * factor,
                    "ParentCompanyShareholderProfitAfterTax": 12 * scale * factor,
                    "BasicEPS": 1200 * factor,
                    "CashflowFromOperatingActivity": 15 * scale * factor,
                    "ROE": 0.18,
                    "GrossMargin": 0.25,
                    "PE": 12 / scale,
                    "PB": 1.8 / scale,
                    "TotalDebtOverEquity": 1.0,
                }
                rows.append({
                    "symbol": symbol, "year": year, "quarter": quarter,
                    "icbCode": sector, "icbName": sector,
                    "financialValues": values,
                })
        result = score_fundamentals(rows)
        self.assertEqual(len(result), 3)
        for column in ["Growth Score", "Value Score", "GARP Score", "VNS Quant Score"]:
            self.assertTrue(result[column].notna().all(), column)
            self.assertTrue(result[column].between(0, 100).all(), column)
        self.assertTrue((result["Fundamental Coverage"] >= 65).all())


if __name__ == "__main__":
    unittest.main()
