from __future__ import annotations

import logging
from typing import Any

from models import CandidateCompany, CompanyProfile, FinancialSummary

logger = logging.getLogger(__name__)


class FinancialAnalystAgent:
    """Compute a lightweight financial profile for each candidate company."""

    def __init__(self, exchange: Any | None = None, scraper: Any | None = None) -> None:
        self._exchange = exchange
        self._scraper = scraper

    def analyze_financials(self, company: CandidateCompany | CompanyProfile, periods: int = 3) -> FinancialSummary:
        candidate = company.candidate if isinstance(company, CompanyProfile) else company
        if not getattr(candidate, "ticker", None):
            return FinancialSummary(
                company_name=getattr(candidate, "name", "Unknown"),
                fiscal_years=[f"FY{i}" for i in range(1, periods + 1)],
                revenue_cr=[None] * periods,
                ebitda_margin_pct=[None] * periods,
                net_profit_cr=[None] * periods,
                debt_equity_ratio=[None] * periods,
                capex_cr=[None] * periods,
                budget_capacity_score=5.0,
                growth_signals=[],
                risk_flags=["Financials unavailable — private company"],
            )

        try:
            data = self._exchange.get_financials(candidate.ticker, years=periods) if self._exchange else None
        except Exception as exc:  # noqa: BLE001
            logger.debug("Financial lookup failed for %s: %s", getattr(candidate, "name", "Unknown"), exc)
            data = None

        if data:
            revenue = data.get("revenue_cr") or [None] * periods
            ebitda = data.get("ebitda_margin_pct") or [None] * periods
            profit = data.get("net_profit_cr") or [None] * periods
            debt = data.get("debt_equity_ratio") or [None] * periods
            capex = data.get("capex_cr") or [None] * periods
            fiscal_years = data.get("fiscal_years") or [f"FY{i}" for i in range(1, periods + 1)]
            score = self._compute_budget_capacity_score(revenue, ebitda, profit, capex)
            risk_flags = []
            if any(val is not None and val < 0 for val in profit):
                risk_flags.append("Consecutive losses flagged")
            if any(val is not None and val > 2 for val in debt):
                risk_flags.append("High leverage flagged")
            growth_signals = []
            if any(val is not None and val > 500 for val in capex):
                growth_signals.append("Expansion/capex intensity")
            return FinancialSummary(
                company_name=getattr(candidate, "name", "Unknown"),
                fiscal_years=fiscal_years[:periods],
                revenue_cr=list(revenue[:periods]),
                ebitda_margin_pct=list(ebitda[:periods]),
                net_profit_cr=list(profit[:periods]),
                debt_equity_ratio=list(debt[:periods]),
                capex_cr=list(capex[:periods]),
                budget_capacity_score=score,
                growth_signals=growth_signals,
                risk_flags=risk_flags,
            )

        return FinancialSummary(
            company_name=getattr(candidate, "name", "Unknown"),
            fiscal_years=[f"FY{i}" for i in range(1, periods + 1)],
            revenue_cr=[None] * periods,
            ebitda_margin_pct=[None] * periods,
            net_profit_cr=[None] * periods,
            debt_equity_ratio=[None] * periods,
            capex_cr=[None] * periods,
            budget_capacity_score=5.0,
            growth_signals=[],
            risk_flags=["Financials unavailable — private company"],
        )

    def _compute_budget_capacity_score(
        self,
        revenue: list[float | None],
        ebitda: list[float | None],
        profit: list[float | None],
        capex: list[float | None],
    ) -> float:
        valid_profit = [p for p in profit if p is not None]
        valid_margin = [m for m in ebitda if m is not None]
        valid_capex = [c for c in capex if c is not None]
        if not valid_profit and not valid_margin and not valid_capex:
            return 5.0

        profitability_component = 0.0
        if valid_profit:
            profitability_component = min(10.0, max(0.0, sum(valid_profit) / max(len(valid_profit), 1) / 100.0))
        margin_component = 0.0
        if valid_margin:
            margin_component = min(10.0, max(0.0, sum(valid_margin) / max(len(valid_margin), 1) / 10.0))
        capex_component = 0.0
        if valid_capex and any(revenue_i is not None and revenue_i > 0 for revenue_i in revenue):
            ratio = sum(c for c in valid_capex if c is not None) / sum(r for r in revenue if r is not None and r > 0)
            capex_component = min(10.0, max(0.0, ratio * 10.0))

        score = (profitability_component + margin_component + capex_component) / 3.0
        return round(max(0.0, min(10.0, score)), 2)
