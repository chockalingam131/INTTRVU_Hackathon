"""
models.py — Core data models for the AI Sales Intelligence Agent pipeline.

All dataclasses are defined here with proper type annotations, Literal types,
and datetime fields. This module is the single source of truth for all shared
data structures used across agents, tools, and the orchestrator.

Requirements: 6.3, 7.4, 8.7, 9.6
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional


# ---------------------------------------------------------------------------
# Phase 1 — Discovery models
# ---------------------------------------------------------------------------

@dataclass
class CandidateCompany:
    """
    A single candidate company discovered during Phase 1 (Industry Discovery).

    Fields:
        name: Canonical company name (brand name, not legal entity).
        ticker: NSE/BSE ticker symbol, or None if the company is unlisted.
        segment: High-level industry segment.
        sub_segment: More granular product/service category (e.g. "2W OEM",
            "Brake Systems", "Castings").
        hq_city: City where the company's headquarters is located.
        website: Company website URL, or None if unknown.
        estimated_revenue_cr: Estimated annual revenue in INR crore from
            directory data, or None when unknown.
        source: The data source where this candidate was discovered (e.g.
            "SIAM", "ACMA", "NSE").
        incomplete_profile: Set True by the Orchestrator when one or more
            downstream agents failed after retry exhaustion.
    """

    name: str
    ticker: str | None
    segment: Literal["OEM", "Tier1", "Component"]
    sub_segment: str
    hq_city: str
    website: str | None
    estimated_revenue_cr: float | None
    source: str
    incomplete_profile: bool = False


# ---------------------------------------------------------------------------
# Phase 2 — Company intelligence models
# ---------------------------------------------------------------------------

@dataclass
class CompanyProfile:
    """
    Structured profile for a single company built by the Company Profiler Agent.

    Fields:
        candidate: The originating CandidateCompany record.
        description: 2–3 sentence company summary.
        product_portfolio: Key products or service lines.
        customers: Known OEM / Tier-1 customers.
        employee_count_band: Approximate headcount band, e.g. "1000-5000".
        geographies: States / countries of operation.
        strategic_priorities: EV transition, exports, localisation, etc.
        quality_incidents: Recalls, warranty notices sourced from public data.
        supply_chain_flags: Disruption mentions from public sources.
        data_maturity_signals: ERP, IoT, telematics mentions.
        scraped_at: UTC timestamp when the profile was built.
        scraped_from_snippet: True when the scraper fell back to search
            snippets because the target URL was inaccessible.
    """

    candidate: CandidateCompany
    description: str
    product_portfolio: list[str] = field(default_factory=list)
    customers: list[str] = field(default_factory=list)
    employee_count_band: str = ""
    geographies: list[str] = field(default_factory=list)
    strategic_priorities: list[str] = field(default_factory=list)
    quality_incidents: list[str] = field(default_factory=list)
    supply_chain_flags: list[str] = field(default_factory=list)
    data_maturity_signals: list[str] = field(default_factory=list)
    scraped_at: datetime = field(default_factory=datetime.utcnow)
    scraped_from_snippet: bool = False


@dataclass
class FinancialSummary:
    """
    Key financial health indicators extracted by the Financial Analyst Agent.

    Fields:
        company_name: Canonical company name (matches CandidateCompany.name).
        fiscal_years: Ordered list of fiscal year labels, e.g. ["FY22","FY23","FY24"].
        revenue_cr: Revenue in INR crore for each fiscal year (same order as
            fiscal_years). None values indicate unavailable data.
        ebitda_margin_pct: EBITDA margin as a percentage for each fiscal year.
        net_profit_cr: Net profit in INR crore for each fiscal year.
        debt_equity_ratio: Debt-to-equity ratio for each fiscal year.
        capex_cr: Capital expenditure in INR crore for each fiscal year.
        budget_capacity_score: Derived score in [0, 10] reflecting the
            company's ability to spend on analytics services.
        growth_signals: Fund-raise, IPO, expansion announcement flags.
        risk_flags: Financial distress signals (consecutive losses, covenant
            breaches, private-company notice, etc.).
    """

    company_name: str
    fiscal_years: list[str] = field(default_factory=list)
    revenue_cr: list[float | None] = field(default_factory=list)
    ebitda_margin_pct: list[float | None] = field(default_factory=list)
    net_profit_cr: list[float | None] = field(default_factory=list)
    debt_equity_ratio: list[float | None] = field(default_factory=list)
    capex_cr: list[float | None] = field(default_factory=list)
    budget_capacity_score: float = 5.0
    growth_signals: list[str] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)


@dataclass
class NewsSentiment:
    """
    Recent news analysis produced by the News & Sentiment Agent.

    Fields:
        company_name: Canonical company name.
        articles_analysed: Number of articles found and processed.
        sentiment_score: Aggregate sentiment in [-1.0, +1.0].
        pain_point_vector: Six-key dictionary mapping pain-point categories to
            severity scores in [0, 1]:
            "warranty_issues", "supply_disruption", "quality_recall",
            "ev_transition_pressure", "cost_pressure", "dealer_performance".
        notable_headlines: Top 3–5 representative headlines.
        analysis_window_days: Lookback window used for news retrieval.
        low_news_coverage: True when fewer than 3 articles were found.
    """

    company_name: str
    articles_analysed: int = 0
    sentiment_score: float = 0.0
    pain_point_vector: dict[str, float] = field(default_factory=dict)
    notable_headlines: list[str] = field(default_factory=list)
    analysis_window_days: int = 180
    low_news_coverage: bool = False


# ---------------------------------------------------------------------------
# Phase 3 — Scoring and ranking models
# ---------------------------------------------------------------------------

@dataclass
class FitAssessment:
    """
    Scored evaluation of how well a company matches a specific XYZ service.

    Fields:
        score: Fit score in [0, 10].
        rationale: LLM-generated reasoning behind the score.
        specific_use_cases: XYZ use cases matched from the handbook.
        evidence: Supporting facts from company profile and news data.
    """

    score: float = 0.0
    rationale: str = ""
    specific_use_cases: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)


@dataclass
class ServiceFitMap:
    """
    Complete service fit evaluation for a single company across all three
    XYZ services.

    Fields:
        company_name: Canonical company name.
        warranty_fit: FitAssessment for Warranty Analytics.
        supply_chain_fit: FitAssessment for Supply-Chain Risk Prediction.
        dealer_fit: FitAssessment for Dealer & Field Service Intelligence.
        primary_recommendation: The service (or multi-service) recommended
            as the primary sales entry point.
        lead_narrative: 2–3 sentence sales narrative for the top service.
    """

    company_name: str
    warranty_fit: FitAssessment = field(default_factory=FitAssessment)
    supply_chain_fit: FitAssessment = field(default_factory=FitAssessment)
    dealer_fit: FitAssessment = field(default_factory=FitAssessment)
    primary_recommendation: Literal[
        "WarrantyAnalytics",
        "SupplyChainRiskPrediction",
        "DealerFieldServiceIntelligence",
        "Multi-Service",
    ] = "WarrantyAnalytics"
    lead_narrative: str = ""


@dataclass
class RankedCompany:
    """
    A fully-scored and ranked company produced by the Solution Mapping Agent.

    Fields:
        rank: 1-based rank position; strictly unique across all ranked companies.
        profile: Full CompanyProfile for this company.
        financials: FinancialSummary for this company.
        news_sentiment: NewsSentiment for this company.
        service_fit: ServiceFitMap with per-service fit assessments.
        opportunity_score: Composite OpportunityScore in [0, 100].
        score_breakdown: Five-key dictionary with individual dimension scores:
            "budget_capacity", "pain_point_intensity", "service_fit_max",
            "strategic_alignment", "data_maturity".
    """

    rank: int
    profile: CompanyProfile
    financials: FinancialSummary
    news_sentiment: NewsSentiment
    service_fit: ServiceFitMap
    opportunity_score: float = 0.0
    score_breakdown: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Phase 4 — Report generation models
# ---------------------------------------------------------------------------

@dataclass
class CompanyBrief:
    """
    Per-company report section with four sub-sections, generated by the
    Report Writer Agent.

    Fields:
        company_name: Canonical company name.
        rank: Rank of this company in the final shortlist.
        executive_summary: 150–200 word narrative overview of the company
            and the sales opportunity.
        key_challenges: Bulleted list of the company's operational challenges
            relevant to XYZ's services.
        solution_fit: Recommended service(s) and rationale (narrative text).
        expected_value: Quantified value proposition where possible.
        suggested_entry_point: Opening hook for the first sales conversation.
        opportunity_score: Composite OpportunityScore in [0, 100].
    """

    company_name: str
    rank: int
    executive_summary: str = ""
    key_challenges: list[str] = field(default_factory=list)
    solution_fit: str = ""
    expected_value: str = ""
    suggested_entry_point: str = ""
    opportunity_score: float = 0.0


@dataclass
class ReportMetadata:
    """
    Pipeline execution metadata attached to every ReportBundle.

    Fields:
        llm_provider: LLM provider used (e.g. "openai").
        llm_model: Model name used (e.g. "gpt-4o-mini").
        total_candidates_evaluated: Number of candidates processed in Phase 2.
        total_tokens_used: Aggregate LLM tokens consumed, or None if not
            tracked by the provider.
        data_sources_used: List of external data sources queried.
        execution_time_seconds: Wall-clock duration of the full pipeline run.
        pipeline_version: Semantic version string (e.g. "1.0.0").
        generated_at: UTC timestamp when the bundle was compiled.
    """

    llm_provider: str = ""
    llm_model: str = ""
    total_candidates_evaluated: int = 0
    total_tokens_used: int | None = None
    data_sources_used: list[str] = field(default_factory=list)
    execution_time_seconds: float = 0.0
    pipeline_version: str = "1.0.0"
    generated_at: datetime = field(default_factory=datetime.utcnow)
    generated_by: str = ""
    source_count: int = 0
    company_count: int = 0
    notes: str = ""


@dataclass
class ReportBundle:
    """
    Aggregate output object produced at the end of Phase 4.

    Fields:
        generated_at: UTC timestamp when the bundle was compiled.
        pipeline_version: Semantic version string.
        market_research_report_md: Full Market Research Report in Markdown.
        target_company_list_json: Serialised list of RankedCompany dicts.
        company_briefs: Per-company brief objects (one per ranked company).
        architecture_diagram_mmd: Mermaid source for the architecture diagram.
        summary_table_md: Ranked table of all top companies in Markdown.
        metadata: Pipeline execution metadata.
    """

    generated_at: datetime = field(default_factory=datetime.utcnow)
    pipeline_version: str = "1.0.0"
    market_research_report_md: str = ""
    target_company_list_json: list[dict] = field(default_factory=list)
    company_briefs: list[CompanyBrief] = field(default_factory=list)
    architecture_diagram_mmd: str = ""
    summary_table_md: str = ""
    metadata: ReportMetadata = field(default_factory=ReportMetadata)


# ---------------------------------------------------------------------------
# Scoring configuration models
# ---------------------------------------------------------------------------

@dataclass
class ScoringRubric:
    """
    Weighted scoring configuration consumed by the Solution Mapping Agent.

    Fields:
        weights: Five-key dictionary of dimension weights that MUST sum to 1.0:
            budget_capacity=0.20, pain_point_intensity=0.25,
            service_fit_max=0.30, strategic_alignment=0.15, data_maturity=0.10.
        pain_point_to_service_map: Maps detected pain-point categories to the
            XYZ services most likely to address them.
        segment_multipliers: Per-segment scaling factor applied to the final
            OpportunityScore: OEM=1.0, Tier1=0.9, Component=0.8.
    """

    weights: dict[str, float] = field(default_factory=lambda: {
        "budget_capacity":      0.20,
        "pain_point_intensity": 0.25,
        "service_fit_max":      0.30,
        "strategic_alignment":  0.15,
        "data_maturity":        0.10,
    })
    pain_point_to_service_map: dict[str, list[str]] = field(default_factory=dict)
    segment_multipliers: dict[str, float] = field(default_factory=lambda: {
        "OEM":       1.0,
        "Tier1":     0.9,
        "Component": 0.8,
    })


@dataclass
class ServiceProfile:
    """
    XYZ service description retrieved from the RAG Knowledge Base.

    Fields:
        name: Service name (e.g. "WarrantyAnalytics").
        description: Overview of the service.
        use_cases: Specific use cases the service addresses.
        ideal_customer_profile: Characteristics of the ideal customer.
        key_differentiators: What sets this service apart from alternatives.
    """

    name: str
    description: str = ""
    use_cases: list[str] = field(default_factory=list)
    ideal_customer_profile: str = ""
    key_differentiators: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pipeline configuration model
# NOTE: The full PipelineConfig with secrets handling lives in config.py.
#       This lightweight version is provided here for modules that need the
#       type annotation without importing the heavy config module.
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """
    Centralised pipeline configuration. Mirrors the richer version in
    config.py; prefer importing from config.py when the full secrets-loading
    logic is needed.

    Fields:
        llm_provider: LLM backend — "openai", "anthropic", or "google".
        llm_model: Model name scoped to the provider.
        pdf_export_enabled: Whether to convert Markdown reports to PDF.
        search_provider: Web-search backend — "serpapi", "tavily", or
            "duckduckgo".
        search_api_key: API key for the selected search provider.
        news_api_key: API key for the news aggregator.
        min_revenue_cr: Minimum revenue threshold (INR crore) for candidates.
        segments: Automotive segments to include in discovery.
        top_n: Number of companies to include in the final ranked output.
        lookback_days: News lookback window in days.
        rate_limit_per_sec: Maximum external requests per second per domain.
        cache_dir: Filesystem path for the web-content cache.
        checkpoint_dir: Filesystem path for pipeline checkpoints.
        output_dir: Filesystem path for exported artifacts.
        handbook_path: Path to the Product Knowledge Handbook file.
    """

    llm_provider: Literal["openai", "anthropic", "google"] = "openai"
    llm_model: str = "gpt-4o-mini"
    pdf_export_enabled: bool = False
    search_provider: Literal["serpapi", "tavily", "duckduckgo"] = "duckduckgo"
    search_api_key: str | None = None
    news_api_key: str | None = None
    min_revenue_cr: float = 500.0
    segments: list[str] = field(
        default_factory=lambda: ["OEM", "Tier1", "ComponentManufacturer"]
    )
    top_n: int = 15
    lookback_days: int = 180
    rate_limit_per_sec: float = 1.0
    cache_dir: str = "/tmp/xyz_cache"
    checkpoint_dir: str = "/tmp/xyz_checkpoints"
    output_dir: str = "./exports"
    handbook_path: str = "product_knowledge_handbook.pdf"
    max_workers: int = 4
    llm_max_retries: int = 3
    llm_backoff_base_seconds: float = 2.0


# ---------------------------------------------------------------------------
# Inter-agent memory store
# ---------------------------------------------------------------------------

@dataclass
class AgentMemory:
    """
    Typed in-memory state store shared across all agents via the Orchestrator.

    Each field is populated by the corresponding pipeline phase and consumed
    by later phases. Using a dataclass (rather than a plain dict) ensures
    type safety and enables IDE auto-completion across agent implementations.

    Fields:
        candidate_companies: Output of Phase 1 — Industry Discovery.
        company_profiles: Output of Phase 2 — Company Profiling.
        financial_summaries: Output of Phase 2 — Financial Analysis.
        news_sentiments: Output of Phase 2 — News & Sentiment Analysis.
        ranked_companies: Output of Phase 3 — Scoring & Ranking.
        report_bundle: Output of Phase 4 — Report Generation.
    """

    candidate_companies: list[CandidateCompany] = field(default_factory=list)
    company_profiles: list[CompanyProfile] = field(default_factory=list)
    financial_summaries: list[FinancialSummary] = field(default_factory=list)
    news_sentiments: list[NewsSentiment] = field(default_factory=list)
    ranked_companies: list[RankedCompany] = field(default_factory=list)
    report_bundle: ReportBundle | None = None


# ---------------------------------------------------------------------------
# Knowledge base models
# ---------------------------------------------------------------------------

@dataclass
class KnowledgeChunk:
    """
    A single chunk produced by the RAG Knowledge Base chunker.

    Fields:
        text: The raw chunk text (non-empty).
        section: Section of the handbook this chunk belongs to (e.g.
            "Warranty Analytics").
        chunk_index: Zero-based position of this chunk within its section.
        source_file: Path or name of the source file (e.g. handbook filename).
    """

    text: str
    section: str = ""
    chunk_index: int = 0
    source_file: str = ""


# ---------------------------------------------------------------------------
# Tool result models
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    """
    A single result returned by WebSearchTool.

    Fields:
        title: Page title.
        url: Full URL of the result.
        snippet: Short excerpt / description from the search engine.
        source: Search provider that returned this result (e.g. "serpapi").
    """

    title: str
    url: str
    snippet: str = ""
    source: str = ""


@dataclass
class ScrapedContent:
    """
    Parsed web page content returned by WebScraperTool.

    Fields:
        url: The URL that was scraped.
        title: Page <title> tag value.
        text: Full visible text extracted from the page.
        sections: Mapping of detected section headings to their text content.
        scraped_at: UTC timestamp when the page was scraped.
        scraped_from_snippet: True when the scraper fell back to a cached
            search snippet (e.g. due to 403 / timeout / CAPTCHA).
        cached: True when this result was returned from the on-disk cache
            without making an external HTTP request (Req 10.3).
        company_name: Optional company name used for contextual warning
            log messages when scraping fails (Req 3.6, 11.1).
    """

    url: str
    title: str = ""
    text: str = ""
    sections: dict[str, str] = field(default_factory=dict)
    scraped_at: datetime = field(default_factory=datetime.utcnow)
    scraped_from_snippet: bool = False
    cached: bool = False
    company_name: str | None = None


@dataclass
class NewsArticle:
    """
    A single news article returned by NewsAggregatorTool.

    Fields:
        title: Article headline.
        url: Full URL of the article.
        content: Body text of the article.
        published_at: Publication datetime (UTC).
        source: News source name (e.g. "Economic Times Auto").
        category: Classification assigned by the News & Sentiment Agent
            (one of: quality-issue, supply-disruption, expansion,
            leadership-change, regulatory, financial), or None if not yet
            classified.
    """

    title: str
    url: str
    content: str = ""
    published_at: datetime = field(default_factory=datetime.utcnow)
    source: str = ""
    category: Optional[Literal[
        "quality-issue",
        "supply-disruption",
        "expansion",
        "leadership-change",
        "regulatory",
        "financial",
    ]] = None
