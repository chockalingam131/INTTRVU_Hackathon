from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from models import CompanyBrief, RankedCompany, ReportBundle, ReportMetadata
from utils.content_filter import ContentFilter

logger = logging.getLogger(__name__)


class ReportWriterAgent:
    """Generate markdown reports and the final report bundle."""

    def __init__(self, retriever: Any | None = None) -> None:
        self._retriever = retriever
        self._filter = ContentFilter()

    def generate_market_research_report(self, industry_context: str, top_companies: list[RankedCompany]) -> str:
        if self._retriever is not None:
            try:
                self._retriever.retrieve("market research report automotive", top_k=3)
            except Exception:  # noqa: BLE001
                pass

        lines = [
            "# Market Research Report",
            "",
            f"{industry_context}",
            "",
            "## Summary",
            "The shortlist highlights automotive companies that show operational complexity, strong spend capacity, and credible signals for analytics-led interventions.",
            "",
            "## Top Targets",
        ]
        for company in top_companies:
            lines.append(f"- {company.profile.candidate.name} — opportunity score {company.opportunity_score:.1f}")
        return self._filter.sanitize("\n".join(lines))

    def generate_company_brief(self, company: RankedCompany) -> CompanyBrief:
        key_challenges = [
            "Operational complexity across product lines and regions",
            "Quality and warranty leakage risk",
            "Supply chain exposure to disruption",
        ]
        if company.profile.quality_incidents:
            key_challenges.append(company.profile.quality_incidents[0])
        if company.profile.supply_chain_flags:
            key_challenges.append(company.profile.supply_chain_flags[0])
        executive_summary = (
            f"{company.profile.candidate.name} is a high-priority target for analytics-led transformation. "
            f"The company shows meaningful operational complexity, a credible spending profile, and strong fit with "
            f"the recommended solution area. The opportunity is especially relevant where warranty leakage, "
            f"supply chain exposure, and service performance variability are shaping commercial priorities."
        )
        return CompanyBrief(
            company_name=company.profile.candidate.name,
            rank=company.rank,
            executive_summary=self._filter.sanitize(executive_summary),
            key_challenges=[self._filter.sanitize(item) for item in key_challenges],
            solution_fit=self._filter.sanitize(f"Primary recommendation: {company.service_fit.primary_recommendation}"),
            expected_value=self._filter.sanitize(f"Expected business value: {company.opportunity_score:.1f} opportunity score / high potential ROI"),
            suggested_entry_point=company.service_fit.primary_recommendation,
            opportunity_score=company.opportunity_score,
        )

    def compile_report_bundle(
        self,
        market_report: str,
        company_briefs: list[CompanyBrief],
        metadata: ReportMetadata,
    ) -> ReportBundle:
        summary_rows = [
            "| Rank | Company | Opportunity Score |",
            "| --- | --- | ---: |",
        ]
        for brief in company_briefs:
            summary_rows.append(f"| {brief.rank} | {brief.company_name} | {brief.opportunity_score:.1f} |")
        summary_table_md = "\n".join(summary_rows)
        return ReportBundle(
            generated_at=datetime.utcnow(),
            pipeline_version=metadata.pipeline_version or "1.0.0",
            market_research_report_md=market_report,
            target_company_list_json=[json.loads(json.dumps(br.__dict__)) for br in company_briefs],
            company_briefs=company_briefs,
            architecture_diagram_mmd="graph TD\nA[Research] --> B[Profiling]\nB --> C[Scoring]\nC --> D[Reports]",
            summary_table_md=summary_table_md,
            metadata=metadata,
        )
