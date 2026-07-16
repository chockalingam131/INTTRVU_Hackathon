from __future__ import annotations

import logging
from typing import Any

from models import (
    CompanyProfile,
    FinancialSummary,
    FitAssessment,
    NewsSentiment,
    RankedCompany,
    ServiceFitMap,
    ScoringRubric,
)

logger = logging.getLogger(__name__)


class SolutionMappingAgent:
    """Score companies against XYZ services and rank the shortlist."""

    def __init__(self, retriever: Any | None = None, rubric: ScoringRubric | None = None) -> None:
        self._retriever = retriever
        self._rubric = rubric or ScoringRubric()

    def score_and_rank(self, profiles: list[CompanyProfile], top_n: int = 15) -> list[RankedCompany]:
        ranked: list[RankedCompany] = []
        for profile in profiles:
            if getattr(profile.candidate, "incomplete_profile", False):
                continue
            service_fit = self.map_challenges_to_services(profile)
            score_breakdown = {
                "budget_capacity": 0.0,
                "pain_point_intensity": 0.0,
                "service_fit_max": max(service_fit.warranty_fit.score, service_fit.supply_chain_fit.score, service_fit.dealer_fit.score),
                "strategic_alignment": 0.0,
                "data_maturity": 0.0,
            }
            if profile.candidate.estimated_revenue_cr is not None:
                score_breakdown["budget_capacity"] = min(10.0, profile.candidate.estimated_revenue_cr / 1000.0)
            if profile.strategic_priorities:
                score_breakdown["strategic_alignment"] = min(10.0, 5.0 + len(profile.strategic_priorities) * 0.8)
            if profile.data_maturity_signals:
                score_breakdown["data_maturity"] = min(10.0, 4.0 + len(profile.data_maturity_signals) * 0.8)
            if profile.quality_incidents or profile.supply_chain_flags:
                score_breakdown["pain_point_intensity"] = min(10.0, 5.0 + len(profile.quality_incidents) * 0.5 + len(profile.supply_chain_flags) * 0.5)

            opportunity_score = self._compute_opportunity_score(score_breakdown, profile.candidate.segment)
            ranked.append(
                RankedCompany(
                    rank=0,
                    profile=profile,
                    financials=FinancialSummary(company_name=profile.candidate.name),
                    news_sentiment=NewsSentiment(company_name=profile.candidate.name),
                    service_fit=service_fit,
                    opportunity_score=opportunity_score,
                    score_breakdown=score_breakdown,
                )
            )

        ranked.sort(key=lambda item: item.opportunity_score, reverse=True)
        for index, item in enumerate(ranked[:top_n], start=1):
            item.rank = index
        return ranked[:top_n]

    def map_challenges_to_services(self, company: CompanyProfile) -> ServiceFitMap:
        if self._retriever is not None:
            try:
                self._retriever.retrieve("service fit for automotive company", top_k=3)
            except Exception:  # noqa: BLE001
                pass

        warranty = FitAssessment(
            score=min(10.0, 4.0 + len(company.quality_incidents) * 0.8 + len(company.strategic_priorities) * 0.3),
            rationale="Warranty and quality signals make this a strong fit for warranty analytics.",
            specific_use_cases=["warranty defect detection", "recall risk scoring"],
            evidence=company.quality_incidents or ["Quality signals available"],
        )
        supply_chain = FitAssessment(
            score=min(10.0, 4.0 + len(company.supply_chain_flags) * 1.0 + len(company.geographies) * 0.2),
            rationale="Supply chain disruption and sourcing complexity support risk prediction.",
            specific_use_cases=["supplier risk scoring", "disruption simulation"],
            evidence=company.supply_chain_flags or ["Supply chain signals available"],
        )
        dealer = FitAssessment(
            score=min(10.0, 3.5 + len(company.customers) * 0.5 + len(company.geographies) * 0.2),
            rationale="Customer and dealer network signals make field-service analytics relevant.",
            specific_use_cases=["dealer performance dashboards", "service forecasting"],
            evidence=company.customers or ["Customer signals available"],
        )

        recommendation = "WarrantyAnalytics"
        if max(warranty.score, supply_chain.score, dealer.score) == dealer.score and dealer.score >= 6.0:
            recommendation = "DealerFieldServiceIntelligence"
        elif max(warranty.score, supply_chain.score, dealer.score) == supply_chain.score and supply_chain.score >= 6.0:
            recommendation = "SupplyChainRiskPrediction"
        elif warranty.score >= 6.0 and supply_chain.score >= 6.0 and dealer.score >= 6.0:
            recommendation = "Multi-Service"

        return ServiceFitMap(
            company_name=company.candidate.name,
            warranty_fit=warranty,
            supply_chain_fit=supply_chain,
            dealer_fit=dealer,
            primary_recommendation=recommendation,
            lead_narrative=f"{company.candidate.name} shows strong operational signals that justify a targeted analytics-led engagement around {recommendation}.",
        )

    def _compute_opportunity_score(self, breakdown: dict[str, float], segment: str) -> float:
        weights = self._rubric.weights
        raw = (
            breakdown["budget_capacity"] * weights["budget_capacity"]
            + breakdown["pain_point_intensity"] * weights["pain_point_intensity"]
            + breakdown["service_fit_max"] * weights["service_fit_max"]
            + breakdown["strategic_alignment"] * weights["strategic_alignment"]
            + breakdown["data_maturity"] * weights["data_maturity"]
        ) * 10.0
        multiplier = self._rubric.segment_multipliers.get(segment, 1.0)
        score = raw * multiplier
        return round(max(0.0, min(100.0, score)), 2)
