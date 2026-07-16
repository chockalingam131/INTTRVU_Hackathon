"""
tools/rag_retriever.py — RAGRetrieverTool: agent tool-call interface for the RAG Knowledge Base.

Wraps KnowledgeBase.retrieve() so that specialist agents (especially the
Solution_Mapping_Agent) can perform semantic retrieval via a clean, typed
interface without holding a direct reference to the KnowledgeBase internals.

Requirements: 1.3, 6.1
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from models import KnowledgeChunk

if TYPE_CHECKING:
    from knowledge_base import KnowledgeBase

logger = logging.getLogger(__name__)


class RAGRetrieverTool:
    """
    Agent tool-call wrapper around :class:`~knowledge_base.KnowledgeBase`.

    The :class:`RAGRetrieverTool` exposes a single public method,
    :meth:`retrieve`, that delegates to ``KnowledgeBase.retrieve()`` and
    returns the top-k semantically relevant :class:`~models.KnowledgeChunk`
    objects (Requirement 1.3).

    This thin wrapper keeps agent code decoupled from the KnowledgeBase
    implementation and provides a consistent tool-call interface for the
    Solution_Mapping_Agent and any other agent that needs grounded service
    descriptions from the Product Knowledge Handbook (Requirement 6.1).

    Args:
        knowledge_base: An initialised :class:`~knowledge_base.KnowledgeBase`
            instance that has already chunked and indexed the handbook.

    Example::

        from knowledge_base import KnowledgeBase
        from tools.rag_retriever import RAGRetrieverTool

        kb = KnowledgeBase("product_knowledge_handbook.pdf")
        retriever = RAGRetrieverTool(kb)

        chunks = retriever.retrieve(
            query="warranty defect detection for automotive OEMs",
            top_k=3,
        )
        for chunk in chunks:
            print(chunk.section, chunk.text[:120])
    """

    def __init__(self, knowledge_base: "KnowledgeBase") -> None:
        self._kb = knowledge_base
        logger.info(
            "RAGRetrieverTool initialised with KnowledgeBase "
            "(%d chunks indexed).",
            self._kb.chunk_count,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_section: str | None = None,
    ) -> list[KnowledgeChunk]:
        """
        Return the top-k most semantically relevant chunks for *query*.

        Delegates directly to :meth:`~knowledge_base.KnowledgeBase.retrieve`
        which performs cosine-similarity search over the FAISS index,
        applies an optional section filter, and falls back to full-text
        search (then default handbook content) if the vector index returns
        no results.

        Args:
            query: Natural-language question or retrieval prompt. For example:
                ``"XYZ warranty analytics service use cases"`` or
                ``"supply chain risk scoring differentiators"``.
            top_k: Maximum number of chunks to return.  Defaults to 5.
                Must be a positive integer; values ≤ 0 are clamped to 1.
            filter_section: When provided, only chunks whose ``section``
                field matches this string exactly are returned.  Pass a
                value such as ``"Warranty Analytics"`` or
                ``"Supply Chain Risk Prediction"`` to restrict results to a
                specific handbook section.  ``None`` (default) returns
                chunks from any section.

        Returns:
            A list of :class:`~models.KnowledgeChunk` objects with length
            between 0 and *top_k*, ordered by descending semantic relevance.
            An empty list is returned only when both vector search and the
            full-text fallback yield no results.

        Raises:
            ValueError: If *query* is an empty string.

        Example::

            # Retrieve top-3 chunks about dealer service intelligence
            chunks = retriever.retrieve(
                query="dealer performance benchmarking NPS",
                top_k=3,
                filter_section="Dealer & Field Service Intelligence",
            )
        """
        if not query or not query.strip():
            raise ValueError("retrieve() requires a non-empty query string.")

        # Clamp top_k to a sensible minimum
        effective_top_k = max(1, top_k)
        if effective_top_k != top_k:
            logger.warning(
                "top_k=%d is invalid; clamped to %d.", top_k, effective_top_k
            )

        logger.debug(
            "RAGRetrieverTool.retrieve: query=%r, top_k=%d, filter_section=%r",
            query[:80],
            effective_top_k,
            filter_section,
        )

        results = self._kb.retrieve(
            query=query,
            top_k=effective_top_k,
            filter_section=filter_section,
        )

        logger.debug(
            "RAGRetrieverTool.retrieve: returned %d chunk(s) for query=%r",
            len(results),
            query[:80],
        )
        return results
