"""
knowledge_base.py — RAG Knowledge Base for the AI Sales Intelligence Agent.

Chunks and embeds the Product Knowledge Handbook at initialisation, stores
embeddings in an in-memory FAISS flat index, and exposes semantic retrieval
with optional section filtering.

Requirements: 1.1, 1.2
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import faiss
import numpy as np

from models import KnowledgeChunk, ScoringRubric, ServiceProfile

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default handbook content (XYZ Analytics Consulting)
# Used when handbook_path does not exist.
# ---------------------------------------------------------------------------

DEFAULT_HANDBOOK = """
# XYZ Analytics Consulting — Product Knowledge Handbook

## Overview

XYZ Analytics Consulting delivers AI-powered analytics solutions to the
Indian automotive ecosystem. Our three core service lines address the most
pressing operational and strategic challenges facing OEMs, Tier-1 suppliers,
and component manufacturers today.

---

## Warranty Analytics

### Overview
WarrantyAnalytics is XYZ's flagship early-defect-detection platform. It
applies machine learning to warranty claims data, telematics feeds, and
field-service records to surface latent quality issues before they escalate
into full-scale recalls.

### Use Cases
- Early detection of systematic defects from warranty claim patterns
- Predictive recall risk scoring by model year, assembly line, and supplier lot
- Root-cause attribution of warranty spend to specific components and suppliers
- Telematics-driven durability prediction for EV battery packs and powertrains
- Warranty cost forecasting and reserve optimisation for finance teams
- Supplier quality scorecards linked to field failure rates

### Ideal Customer Profile
OEMs and large Tier-1 suppliers with:
- Annual warranty spend exceeding INR 50 crore
- Multi-model vehicle portfolios generating heterogeneous warranty data
- Active telematics or connected-vehicle programmes
- Quality or after-sales teams seeking to reduce warranty reserves

### Key Differentiators
- Proprietary ML models pre-trained on Indian automotive warranty taxonomies
- Real-time integration with DMS and telematics APIs
- Explainable AI outputs aligned with IATF 16949 audit requirements
- Average 25–35% reduction in warranty cost within 18 months of deployment

### Scoring Rubric Alignment
Companies with high `warranty_issues` or `quality_recall` pain-point scores
should receive an elevated WarrantyAnalytics fit score.

---

## Supply Chain Risk Prediction

### Overview
SupplyChainRiskPrediction delivers AI-driven risk scoring and disruption
simulation across multi-tier supplier networks. It combines graph-based
supplier relationship mapping with external signal feeds (commodity prices,
weather events, geopolitical news) to give procurement and supply-chain
teams actionable early warnings.

### Use Cases
- Tier-N supplier risk scoring using financial health, geographic, and news signals
- Supply disruption simulation (what-if scenarios for single-source dependencies)
- Graph-based supplier network visualisation and concentration risk identification
- Commodity price sensitivity analysis and hedging recommendation
- Sub-supplier discovery and alternative sourcing pathway mapping
- Regulatory compliance tracking (conflict minerals, ESG supplier codes)

### Ideal Customer Profile
OEMs and large Tier-1 suppliers with:
- Complex multi-tier supply chains spanning 200+ active suppliers
- High single-source dependency ratios (>30% of critical components)
- Active exposure to imported commodities or geopolitically sensitive regions
- Procurement or supply-chain resilience mandates from parent OEMs

### Key Differentiators
- Knowledge graph spanning 10,000+ Indian automotive suppliers
- Real-time integration with commodity exchanges and logistics disruption feeds
- Monte Carlo disruption simulation engine validated against historical events
- Integrates with SAP, Oracle, and home-grown ERP systems via REST API

### Scoring Rubric Alignment
Companies with high `supply_disruption` pain-point scores or complex
multi-tier supply networks should receive an elevated SupplyChainRiskPrediction
fit score.

---

## Dealer & Field Service Intelligence

### Overview
DealerFieldServiceIntelligence transforms raw DMS (Dealer Management System)
and CRM data into actionable performance intelligence. The platform delivers
dealer performance dashboards, service demand forecasting, and parts inventory
optimisation to OEM channel management and aftersales teams.

### Use Cases
- Dealer performance benchmarking across sales, service throughput, and NPS
- Service bay utilisation and labour efficiency analytics
- Parts demand forecasting with seasonal and model-lifecycle adjustments
- Customer retention analytics and proactive service outreach
- Warranty claim audit and fraud detection at dealer level
- EV aftersales readiness scoring for dealer network transitions

### Ideal Customer Profile
OEMs and large distribution networks with:
- Dealer networks of 100+ outlets requiring consistent performance management
- High service revenue contribution (>15% of total revenue)
- Active DMS platforms (CDK, Reynolds & Reynolds, Automaster, homegrown)
- Customer retention or NPS improvement initiatives underway

### Key Differentiators
- Pre-built connectors for the top 5 DMS platforms used in India
- Dealer performance AI that accounts for catchment area demographics
- Real-time exception alerting for fraud and compliance anomalies
- Average 12–18% improvement in dealer service revenue within 12 months

### Scoring Rubric Alignment
Companies with high `dealer_performance` pain-point scores or large dealer
networks should receive an elevated DealerFieldServiceIntelligence fit score.

---

## Scoring Rubric

### Dimension Weights

The composite OpportunityScore is calculated using the following weights:

| Dimension              | Weight |
|------------------------|--------|
| budget_capacity        | 0.20   |
| pain_point_intensity   | 0.25   |
| service_fit_max        | 0.30   |
| strategic_alignment    | 0.15   |
| data_maturity          | 0.10   |
| **Total**              | **1.00** |

### Segment Multipliers

| Segment   | Multiplier |
|-----------|------------|
| OEM       | 1.0        |
| Tier1     | 0.9        |
| Component | 0.8        |

### Pain Point to Service Mapping

| Pain Point Category       | Primary Service                        |
|---------------------------|----------------------------------------|
| warranty_issues           | WarrantyAnalytics                      |
| quality_recall            | WarrantyAnalytics                      |
| supply_disruption         | SupplyChainRiskPrediction              |
| ev_transition_pressure    | WarrantyAnalytics, DealerFieldServiceIntelligence |
| cost_pressure             | SupplyChainRiskPrediction              |
| dealer_performance        | DealerFieldServiceIntelligence         |

---

## Report Templates

### Executive Summary Template
Provide a 150–200 word narrative that covers:
1. Company overview and strategic context
2. Top operational challenge mapped to XYZ's service
3. Expected business value and ROI range

### Key Challenges Section
List 4–6 specific, evidence-backed challenges sourced from:
- Warranty or quality incident data
- Supply chain disruption signals
- Dealer or field service performance metrics
- Financial health indicators

### Solution Fit Section
Identify the primary recommended service and two supporting services.
Include specific use cases from the handbook that match the company's profile.

### Expected Value Section
Quantify impact where possible using XYZ's benchmark ranges:
- WarrantyAnalytics: 25–35% reduction in warranty cost
- SupplyChainRiskPrediction: 15–25% reduction in supply disruption losses
- DealerFieldServiceIntelligence: 12–18% improvement in dealer service revenue
"""


# ---------------------------------------------------------------------------
# KnowledgeBase implementation
# ---------------------------------------------------------------------------

# Chunk configuration
CHUNK_TOKENS = 400
OVERLAP_TOKENS = 50
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class KnowledgeBase:
    """
    RAG Knowledge Base that chunks, embeds, and indexes the Product Knowledge
    Handbook for semantic retrieval.

    Args:
        handbook_path: Path to the handbook file (.pdf or plain text).
            If the file does not exist, the built-in default handbook is used.
    """

    def __init__(
        self,
        handbook_path: str = "product_knowledge_handbook.pdf",
        chunk_size: int = CHUNK_TOKENS,
        overlap: int = OVERLAP_TOKENS,
        embedding_model: str = EMBEDDING_MODEL,
        index_dir: str | None = None,
    ) -> None:
        self.handbook_path = handbook_path
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.embedding_model = embedding_model
        self.index_dir = index_dir
        self._chunks: list[KnowledgeChunk] = []
        self._index: faiss.IndexFlatIP | None = None
        self._embeddings: np.ndarray | None = None

        # Load the sentence-transformer model (lazy-imported to keep the
        # module importable even before sentence-transformers is installed,
        # though initialisation will fail at runtime without it).
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", self.embedding_model)
        self._model = SentenceTransformer(self.embedding_model)

        # Load handbook text
        raw_text = self._load_handbook()

        # Parse sections and chunk text
        sections = self._parse_sections(raw_text)
        self._chunks = self._chunk_sections(
            sections,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )

        logger.info("Chunked handbook into %d chunks", len(self._chunks))

        # Embed and index
        self._build_index()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def chunk_count(self) -> int:
        """Total number of chunks stored in the index."""
        return len(self._chunks)

    @property
    def sections(self) -> list[str]:
        """Unique section names found in the handbook."""
        seen: set[str] = set()
        result: list[str] = []
        for chunk in self._chunks:
            if chunk.section not in seen:
                seen.add(chunk.section)
                result.append(chunk.section)
        return result

    # ------------------------------------------------------------------
    # Internal helpers — loading
    # ------------------------------------------------------------------

    def _load_handbook(self) -> str:
        """Load handbook text from file, or fall back to the default."""
        if not os.path.exists(self.handbook_path):
            logger.warning(
                "Handbook file not found at '%s'. Using built-in default handbook.",
                self.handbook_path,
            )
            return DEFAULT_HANDBOOK

        ext = os.path.splitext(self.handbook_path)[1].lower()
        if ext == ".pdf":
            return self._load_pdf(self.handbook_path)
        else:
            return self._load_text(self.handbook_path)

    def _load_pdf(self, path: str) -> str:
        """Extract text from a PDF file using pdfplumber (preferred) or PyPDF2."""
        try:
            import pdfplumber  # type: ignore

            text_parts: list[str] = []
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            logger.info("Loaded PDF via pdfplumber: %d pages", len(text_parts))
            return "\n\n".join(text_parts)
        except ImportError:
            pass

        try:
            import PyPDF2  # type: ignore

            text_parts = []
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            logger.info("Loaded PDF via PyPDF2: %d pages", len(text_parts))
            return "\n\n".join(text_parts)
        except ImportError:
            logger.error(
                "Neither pdfplumber nor PyPDF2 is installed. Cannot read PDF '%s'.",
                path,
            )
            raise

    def _load_text(self, path: str) -> str:
        """Load a plain-text or Markdown handbook file."""
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    # ------------------------------------------------------------------
    # Internal helpers — section parsing
    # ------------------------------------------------------------------

    def _parse_sections(self, text: str) -> dict[str, str]:
        """
        Parse markdown-style headings (# or ##) into a dict mapping
        section name → section body text.

        Returns an ordered dict where the first key is '' (preamble before
        the first heading, if any).
        """
        sections: dict[str, str] = {}
        current_section = ""
        current_lines: list[str] = []

        for line in text.splitlines():
            heading_match = re.match(r"^#{1,2}\s+(.+)$", line)
            if heading_match:
                # Save accumulated lines under previous section
                body = "\n".join(current_lines).strip()
                if body or current_section == "":
                    sections[current_section] = (
                        sections.get(current_section, "") + "\n" + body
                    ).strip()
                current_section = heading_match.group(1).strip()
                current_lines = []
            else:
                current_lines.append(line)

        # Flush final section
        body = "\n".join(current_lines).strip()
        if body:
            sections[current_section] = (
                sections.get(current_section, "") + "\n" + body
            ).strip()

        return sections

    # ------------------------------------------------------------------
    # Internal helpers — chunking
    # ------------------------------------------------------------------

    def _tokenize(self, text: str) -> list[str]:
        """
        Approximate tokenisation using the sentence-transformers tokenizer.
        Falls back to simple whitespace-split word approximation when the
        model tokenizer is unavailable.
        """
        try:
            tokenizer = self._model.tokenizer  # type: ignore
            return tokenizer.tokenize(text)
        except AttributeError:
            # Word-based fallback: split on whitespace
            return text.split()

    def _chunk_text(
        self,
        text: str,
        section: str,
        source_file: str,
        chunk_size: int = CHUNK_TOKENS,
        overlap: int = OVERLAP_TOKENS,
    ) -> list[KnowledgeChunk]:
        """
        Split `text` into overlapping windows of approximately `chunk_size`
        tokens with `overlap` tokens of overlap between consecutive chunks.
        """
        tokens = self._tokenize(text)
        if not tokens:
            return []

        chunks: list[KnowledgeChunk] = []
        start = 0
        chunk_index = 0

        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            token_window = tokens[start:end]

            # Reconstruct text from token window.
            # For wordpiece tokenizers, join without spaces and strip ##
            # sub-word markers; for word-based fallback, join with spaces.
            try:
                chunk_text = self._model.tokenizer.convert_tokens_to_string(  # type: ignore
                    token_window
                )
            except AttributeError:
                chunk_text = " ".join(token_window)

            chunk_text = chunk_text.strip()
            if chunk_text:
                chunks.append(
                    KnowledgeChunk(
                        text=chunk_text,
                        section=section,
                        chunk_index=chunk_index,
                        source_file=source_file,
                    )
                )
                chunk_index += 1

            if end == len(tokens):
                break
            start = end - overlap

        return chunks

    def _chunk_sections(
        self,
        sections: dict[str, str],
        chunk_size: int = CHUNK_TOKENS,
        overlap: int = OVERLAP_TOKENS,
    ) -> list[KnowledgeChunk]:
        """Chunk all sections and return a flat list of KnowledgeChunk objects."""
        source_file = os.path.basename(self.handbook_path)
        all_chunks: list[KnowledgeChunk] = []

        for section_name, section_text in sections.items():
            if not section_text.strip():
                continue
            section_chunks = self._chunk_text(
                text=section_text,
                section=section_name,
                source_file=source_file,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            all_chunks.extend(section_chunks)

        return all_chunks

    # ------------------------------------------------------------------
    # Internal helpers — embedding and FAISS index
    # ------------------------------------------------------------------

    def _build_index(self) -> None:
        """Embed all chunks and build an in-memory FAISS IndexFlatIP index."""
        if not self._chunks:
            logger.warning("No chunks to index.")
            return

        texts = [chunk.text for chunk in self._chunks]
        logger.info("Embedding %d chunks…", len(texts))

        # Produce L2-normalised embeddings (required for cosine similarity
        # via inner-product index).
        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = embeddings.astype(np.float32)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)  # type: ignore[arg-type]

        self._embeddings = embeddings
        self._index = index
        logger.info(
            "FAISS index built: %d vectors, dimension %d", index.ntotal, dim
        )

    # ------------------------------------------------------------------
    # Public retrieval API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_section: Optional[str] = None,
    ) -> list[KnowledgeChunk]:
        """
        Return at most `top_k` semantically relevant KnowledgeChunk objects.

        Args:
            query: Natural-language retrieval query.
            top_k: Maximum number of chunks to return.
            filter_section: When provided, only chunks from this section are
                returned. The filter is applied post-retrieval by expanding the
                candidate pool so that `top_k` filtered results can be found.

        Returns:
            List of KnowledgeChunk objects, length ≤ top_k.
        """
        if self._index is None or not self._chunks:
            logger.warning("Index is empty; returning [].")
            return []

        # Embed the query with the same normalised encoding
        query_vec = self._model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        # When a section filter is active, over-fetch to ensure we can fill
        # top_k results after filtering.
        fetch_k = len(self._chunks) if filter_section else top_k

        distances, indices = self._index.search(query_vec, fetch_k)  # type: ignore[arg-type]

        results: list[KnowledgeChunk] = []
        for idx in indices[0]:
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            if filter_section is not None and chunk.section != filter_section:
                continue
            results.append(chunk)
            if len(results) >= top_k:
                break

        # Two-tier fallback: full-text search when vector search returns nothing
        if not results:
            logger.info(
                "Vector search returned 0 results for query='%s'. "
                "Falling back to full-text search.",
                query,
            )
            results = self._fulltext_search(query, top_k, filter_section)

        return results

    def _fulltext_search(
        self,
        query: str,
        top_k: int,
        filter_section: Optional[str],
    ) -> list[KnowledgeChunk]:
        """Simple case-insensitive substring search over chunk texts."""
        query_lower = query.lower()
        query_terms = query_lower.split()
        scored: list[tuple[int, KnowledgeChunk]] = []

        for chunk in self._chunks:
            if filter_section is not None and chunk.section != filter_section:
                continue
            text_lower = chunk.text.lower()
            score = sum(1 for term in query_terms if term in text_lower)
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [chunk for _, chunk in scored[:top_k]]

        if not results:
            logger.warning(
                "Full-text search also returned 0 results for query='%s'. "
                "Retrieval miss logged. Falling back to default handbook chunks.",
                query,
            )
            results = self._default_handbook_fallback(top_k, filter_section)

        return results

    def _default_handbook_fallback(
        self,
        top_k: int,
        filter_section: Optional[str],
    ) -> list[KnowledgeChunk]:
        """
        Final fallback: return chunks derived from the built-in DEFAULT_HANDBOOK
        when both vector search and full-text search over the loaded index yield
        zero results (Requirement 1.6).

        This ensures agents always receive at least some grounded service
        description content rather than an empty response.
        """
        sections = self._parse_sections(DEFAULT_HANDBOOK)
        fallback_chunks: list[KnowledgeChunk] = []

        for section_name, section_text in sections.items():
            if not section_text.strip():
                continue
            if filter_section is not None and section_name != filter_section:
                continue
            # Use simple paragraph-level splitting for the fallback to keep
            # it lightweight (avoids re-running the full embedding pipeline).
            paragraphs = [p.strip() for p in section_text.split("\n\n") if p.strip()]
            for idx, para in enumerate(paragraphs):
                fallback_chunks.append(
                    KnowledgeChunk(
                        text=para,
                        section=section_name,
                        chunk_index=idx,
                        source_file="default_handbook",
                    )
                )

        if not fallback_chunks:
            logger.error(
                "Default handbook fallback also produced no chunks "
                "(filter_section=%r). Returning empty list.",
                filter_section,
            )
            return []

        logger.info(
            "Returning %d chunk(s) from default handbook fallback.",
            min(top_k, len(fallback_chunks)),
        )
        return fallback_chunks[:top_k]

    def get_scoring_rubric(self) -> ScoringRubric:
        """
        Parse and return the structured ScoringRubric from the handbook.

        The rubric values are hard-coded to match the canonical weights
        defined in the handbook's Scoring Rubric section.
        """
        return ScoringRubric(
            weights={
                "budget_capacity": 0.20,
                "pain_point_intensity": 0.25,
                "service_fit_max": 0.30,
                "strategic_alignment": 0.15,
                "data_maturity": 0.10,
            },
            pain_point_to_service_map={
                "warranty_issues": ["WarrantyAnalytics"],
                "quality_recall": ["WarrantyAnalytics"],
                "supply_disruption": ["SupplyChainRiskPrediction"],
                "ev_transition_pressure": [
                    "WarrantyAnalytics",
                    "DealerFieldServiceIntelligence",
                ],
                "cost_pressure": ["SupplyChainRiskPrediction"],
                "dealer_performance": ["DealerFieldServiceIntelligence"],
            },
            segment_multipliers={
                "OEM": 1.0,
                "Tier1": 0.9,
                "Component": 0.8,
            },
        )

    def get_service_profiles(self) -> list[ServiceProfile]:
        """
        Return the three ServiceProfile objects for XYZ Analytics' services.
        """
        return [
            ServiceProfile(
                name="WarrantyAnalytics",
                description=(
                    "AI-powered early-defect-detection platform that applies "
                    "machine learning to warranty claims data, telematics feeds, "
                    "and field-service records to surface latent quality issues "
                    "before they escalate into full-scale recalls."
                ),
                use_cases=[
                    "Early detection of systematic defects from warranty claim patterns",
                    "Predictive recall risk scoring by model year, assembly line, and supplier lot",
                    "Root-cause attribution of warranty spend to specific components and suppliers",
                    "Telematics-driven durability prediction for EV battery packs and powertrains",
                    "Warranty cost forecasting and reserve optimisation for finance teams",
                    "Supplier quality scorecards linked to field failure rates",
                ],
                ideal_customer_profile=(
                    "OEMs and large Tier-1 suppliers with annual warranty spend "
                    "exceeding INR 50 crore, multi-model vehicle portfolios, "
                    "active telematics or connected-vehicle programmes, and quality "
                    "or after-sales teams seeking to reduce warranty reserves."
                ),
                key_differentiators=[
                    "Proprietary ML models pre-trained on Indian automotive warranty taxonomies",
                    "Real-time integration with DMS and telematics APIs",
                    "Explainable AI outputs aligned with IATF 16949 audit requirements",
                    "Average 25–35% reduction in warranty cost within 18 months of deployment",
                ],
            ),
            ServiceProfile(
                name="SupplyChainRiskPrediction",
                description=(
                    "AI-driven risk scoring and disruption simulation across "
                    "multi-tier supplier networks, combining graph-based supplier "
                    "relationship mapping with external signal feeds for actionable "
                    "early warnings."
                ),
                use_cases=[
                    "Tier-N supplier risk scoring using financial health, geographic, and news signals",
                    "Supply disruption simulation (what-if scenarios for single-source dependencies)",
                    "Graph-based supplier network visualisation and concentration risk identification",
                    "Commodity price sensitivity analysis and hedging recommendation",
                    "Sub-supplier discovery and alternative sourcing pathway mapping",
                    "Regulatory compliance tracking (conflict minerals, ESG supplier codes)",
                ],
                ideal_customer_profile=(
                    "OEMs and large Tier-1 suppliers with complex multi-tier supply "
                    "chains spanning 200+ active suppliers, high single-source dependency "
                    "ratios, active exposure to imported commodities or geopolitically "
                    "sensitive regions."
                ),
                key_differentiators=[
                    "Knowledge graph spanning 10,000+ Indian automotive suppliers",
                    "Real-time integration with commodity exchanges and logistics disruption feeds",
                    "Monte Carlo disruption simulation engine validated against historical events",
                    "Integrates with SAP, Oracle, and home-grown ERP systems via REST API",
                ],
            ),
            ServiceProfile(
                name="DealerFieldServiceIntelligence",
                description=(
                    "Transforms raw DMS and CRM data into actionable performance "
                    "intelligence, delivering dealer performance dashboards, service "
                    "demand forecasting, and parts inventory optimisation to OEM "
                    "channel management and aftersales teams."
                ),
                use_cases=[
                    "Dealer performance benchmarking across sales, service throughput, and NPS",
                    "Service bay utilisation and labour efficiency analytics",
                    "Parts demand forecasting with seasonal and model-lifecycle adjustments",
                    "Customer retention analytics and proactive service outreach",
                    "Warranty claim audit and fraud detection at dealer level",
                    "EV aftersales readiness scoring for dealer network transitions",
                ],
                ideal_customer_profile=(
                    "OEMs and large distribution networks with dealer networks of 100+ "
                    "outlets, high service revenue contribution (>15% of total revenue), "
                    "active DMS platforms, and customer retention or NPS improvement "
                    "initiatives underway."
                ),
                key_differentiators=[
                    "Pre-built connectors for the top 5 DMS platforms used in India",
                    "Dealer performance AI that accounts for catchment area demographics",
                    "Real-time exception alerting for fraud and compliance anomalies",
                    "Average 12–18% improvement in dealer service revenue within 12 months",
                ],
            ),
        ]
