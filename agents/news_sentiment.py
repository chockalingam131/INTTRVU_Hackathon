from __future__ import annotations

import logging
from typing import Any

from models import CandidateCompany, CompanyProfile, NewsSentiment

logger = logging.getLogger(__name__)


class NewsSentimentAgent:
    """Classify recent news into pain-point categories and derive a sentiment score."""

    def __init__(self, news_aggregator: Any | None = None) -> None:
        self._news_aggregator = news_aggregator

    def analyze_news_sentiment(self, company: CandidateCompany | CompanyProfile, lookback_days: int = 180) -> NewsSentiment:
        candidate = company.candidate if isinstance(company, CompanyProfile) else company
        articles = []
        if self._news_aggregator is not None:
            try:
                articles = self._news_aggregator.fetch_news(
                    company=candidate.name,
                    keywords=[getattr(candidate, "sub_segment", "automotive"), "automotive"],
                    days=lookback_days,
                    sources=["google_news", "et_auto", "autocar_professional"],
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("News fetch failed for %s: %s", candidate.name, exc)

        if len(articles) < 3:
            return NewsSentiment(
                company_name=candidate.name,
                articles_analysed=len(articles),
                sentiment_score=0.0,
                pain_point_vector=self._build_pain_point_vector_from_profile(company),
                notable_headlines=[a.title for a in articles[:3]],
                analysis_window_days=lookback_days,
                low_news_coverage=True,
            )

        categories = [self._classify_article(a.content or a.title) for a in articles]
        severity = {key: 0.0 for key in [
            "warranty_issues",
            "supply_disruption",
            "quality_recall",
            "ev_transition_pressure",
            "cost_pressure",
            "dealer_performance",
        ]}
        for category in categories:
            if category == "quality-issue":
                severity["quality_recall"] = max(severity["quality_recall"], 0.8)
                severity["warranty_issues"] = max(severity["warranty_issues"], 0.8)
            elif category == "supply-disruption":
                severity["supply_disruption"] = max(severity["supply_disruption"], 0.85)
            elif category == "expansion":
                severity["ev_transition_pressure"] = max(severity["ev_transition_pressure"], 0.6)
            elif category == "regulatory":
                severity["cost_pressure"] = max(severity["cost_pressure"], 0.6)
            elif category == "financial":
                severity["cost_pressure"] = max(severity["cost_pressure"], 0.7)
            elif category == "leadership-change":
                severity["dealer_performance"] = max(severity["dealer_performance"], 0.4)

        sentiment = 0.0
        for article in articles[:5]:
            text = f"{article.title} {article.content}".lower()
            if any(word in text for word in ["growth", "expansion", "launch", "strong", "recovery"]):
                sentiment += 0.2
            elif any(word in text for word in ["recall", "loss", "default", "shutdown", "delayed"]):
                sentiment -= 0.25
            else:
                sentiment += 0.05
        sentiment = max(-1.0, min(1.0, round(sentiment / max(1, len(articles[:5])), 3)))

        return NewsSentiment(
            company_name=candidate.name,
            articles_analysed=len(articles),
            sentiment_score=sentiment,
            pain_point_vector=severity,
            notable_headlines=[a.title for a in articles[:5]],
            analysis_window_days=lookback_days,
            low_news_coverage=False,
        )

    def analyze_news(self, company: CandidateCompany | CompanyProfile, lookback_days: int = 180) -> NewsSentiment:
        return self.analyze_news_sentiment(company, lookback_days=lookback_days)

    def _build_pain_point_vector_from_profile(self, company: CandidateCompany) -> dict[str, float]:
        return {
            "warranty_issues": 0.3,
            "supply_disruption": 0.3,
            "quality_recall": 0.3,
            "ev_transition_pressure": 0.3,
            "cost_pressure": 0.3,
            "dealer_performance": 0.3,
        }

    def _classify_article(self, text: str) -> str:
        lowered = (text or "").lower()
        if any(word in lowered for word in ["recall", "warranty", "quality", "defect"]):
            return "quality-issue"
        if any(word in lowered for word in ["supply", "disruption", "shortage", "chip"]):
            return "supply-disruption"
        if any(word in lowered for word in ["expansion", "launch", "new plant", "capacity"]):
            return "expansion"
        if any(word in lowered for word in ["leadership", "ceo", "management", "appointment"]):
            return "leadership-change"
        if any(word in lowered for word in ["regulation", "policy", "compliance", "ban"]):
            return "regulatory"
        return "financial"
