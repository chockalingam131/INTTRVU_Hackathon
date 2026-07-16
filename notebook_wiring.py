from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import load_config
from export import write_all_outputs
from knowledge_base import KnowledgeBase
from orchestrator import SalesIntelligenceOrchestrator
from tools.exchange_data import ExchangeDataTool
from tools.news_aggregator import NewsAggregatorTool
from tools.rag_retriever import RAGRetrieverTool
from tools.web_scraper import WebScraperTool
from tools.web_search import WebSearchTool


def build_orchestrator(output_dir: str | Path | None = None) -> SalesIntelligenceOrchestrator:
    return SalesIntelligenceOrchestrator(output_dir=output_dir)


def run_pipeline(output_dir: str | Path | None = None) -> dict[str, Any]:
    orchestrator = build_orchestrator(output_dir=output_dir)
    return orchestrator.run_pipeline()


def export_bundle(bundle: Any, output_dir: str | Path | None = None) -> None:
    output_path = Path(output_dir or "exports")
    write_all_outputs(output_path, bundle, bundle.market_research_report_md, bundle.company_briefs)
