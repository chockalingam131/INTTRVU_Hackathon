from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from agents.company_profiler import CompanyProfilerAgent
from agents.financial_analyst import FinancialAnalystAgent
from agents.industry_research import IndustryResearchAgent
from agents.news_sentiment import NewsSentimentAgent
from agents.report_writer import ReportWriterAgent
from agents.solution_mapping import SolutionMappingAgent
from config import PipelineConfig, load_config
from export import write_all_outputs
from knowledge_base import KnowledgeBase
from models import AgentMemory, CompanyProfile, ReportMetadata
from tools.exchange_data import ExchangeDataTool
from tools.news_aggregator import NewsAggregatorTool
from tools.rag_retriever import RAGRetrieverTool
from tools.web_scraper import WebScraperTool
from tools.web_search import WebSearchTool

logger = logging.getLogger(__name__)


class SalesIntelligenceOrchestrator:
    """Coordinate the full research, scoring, and reporting pipeline."""

    def __init__(self, config: PipelineConfig | None = None, output_dir: str | Path | None = None) -> None:
        self.config = config or load_config()
        self.output_dir = Path(output_dir or self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.knowledge_base = KnowledgeBase(
            handbook_path=self.config.handbook_path,
            chunk_size=self.config.chunk_size,
            overlap=self.config.overlap,
            embedding_model=self.config.embedding_model,
            index_dir=self.config.index_dir,
        )
        self.web_search = WebSearchTool(cache_dir=self.config.cache_dir)
        self.web_scraper = WebScraperTool(cache_dir=self.config.cache_dir)
        self.exchange_data = ExchangeDataTool(cache_dir=self.config.cache_dir)
        self.news_aggregator = NewsAggregatorTool(cache_dir=self.config.cache_dir)
        self.rag_retriever = RAGRetrieverTool(self.knowledge_base)

        self.industry_research = IndustryResearchAgent(self.rag_retriever)
        self.company_profiler = CompanyProfilerAgent(
            scraper=self.web_scraper,
            exchange=self.exchange_data,
            search=self.web_search,
        )
        self.financial_analyst = FinancialAnalystAgent(self.exchange_data)
        self.news_sentiment = NewsSentimentAgent(self.news_aggregator)
        self.solution_mapping = SolutionMappingAgent(self.rag_retriever)
        self.report_writer = ReportWriterAgent(self.rag_retriever)

        self.memory = AgentMemory()

    def run(self, industry: str = "automotive", top_n: int = 15) -> dict[str, Any]:
        candidate_companies = self.industry_research.discover_candidate_companies(
            segments=self.config.segments,
            min_revenue_cr=self.config.min_revenue_cr,
        )
        profiles: list[CompanyProfile] = []
        for company in candidate_companies[: self.config.max_candidates]:
            try:
                profile = self.company_profiler.profile_company(company)
                financial_summary = self.financial_analyst.analyze_financials(profile)
                profile.financial_summary = financial_summary
                news_items = self.news_sentiment.analyze_news(profile, lookback_days=self.config.lookback_days)
                profile.news_sentiment = news_items
                profiles.append(profile)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Profile failed for %s: %s", company.name, exc)

        ranked_companies = self.solution_mapping.score_and_rank(profiles, top_n=top_n)
        company_briefs = [self.report_writer.generate_company_brief(company) for company in ranked_companies]
        market_report = self.report_writer.generate_market_research_report(
            industry_context=f"Analysis focused on {industry} companies with strong fit potential.",
            top_companies=ranked_companies,
        )
        metadata = ReportMetadata(
            pipeline_version=self.config.pipeline_version,
            generated_by="SalesIntelligenceOrchestrator",
            source_count=len(candidate_companies),
            company_count=len(ranked_companies),
            notes="Generated from deterministic local workflow",
        )
        bundle = self.report_writer.compile_report_bundle(market_report, company_briefs, metadata)

        self.memory.candidate_companies = list(candidate_companies)
        self.memory.company_profiles = profiles
        self.memory.ranked_companies = list(ranked_companies)
        self.memory.report_bundle = bundle
        self.checkpoint("phase_4", {"bundle": bundle.__dict__})
        self._write_outputs(bundle, market_report, company_briefs)

        return {
            "candidate_count": len(candidate_companies),
            "profile_count": len(profiles),
            "ranked_count": len(ranked_companies),
            "bundle": bundle,
            "output_dir": str(self.output_dir),
        }

    def _write_outputs(self, bundle: Any, market_report: str, company_briefs: list[Any]) -> None:
        write_all_outputs(self.output_dir, bundle, market_report, company_briefs)

    def get_memory(self) -> AgentMemory:
        return self.memory

    def checkpoint(self, stage: str, data: dict[str, Any]) -> None:
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = checkpoint_dir / f"{stage}.json"
        path.write_text(json.dumps(data, default=str), encoding="utf-8")
        return None

    def run_pipeline(self, industry: str = "automotive", top_n: int = 15) -> dict[str, Any]:
        return self.run(industry=industry, top_n=top_n)


if __name__ == "__main__":
    orchestrator = SalesIntelligenceOrchestrator()
    result = orchestrator.run_pipeline()
    print(json.dumps({key: value for key, value in result.items() if key != "bundle"}, default=str, indent=2))
