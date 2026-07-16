"""
tools/test_rag_retriever.py — Unit tests for RAGRetrieverTool.

Tests verify that RAGRetrieverTool correctly wraps KnowledgeBase.retrieve()
and enforces its own input-validation contract.

Requirements: 1.3, 6.1
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, call

from models import KnowledgeChunk
from tools.rag_retriever import RAGRetrieverTool


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_chunk(text: str = "chunk text", section: str = "Warranty Analytics") -> KnowledgeChunk:
    return KnowledgeChunk(text=text, section=section, chunk_index=0, source_file="handbook.pdf")


def _make_kb(chunks: list[KnowledgeChunk] | None = None) -> MagicMock:
    """Return a mock KnowledgeBase whose retrieve() returns *chunks*."""
    kb = MagicMock()
    kb.chunk_count = 42
    kb.retrieve.return_value = chunks or []
    return kb


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

class TestInit:
    def test_stores_knowledge_base(self):
        kb = _make_kb()
        tool = RAGRetrieverTool(kb)
        assert tool._kb is kb

    def test_chunk_count_logged_without_error(self):
        kb = _make_kb()
        kb.chunk_count = 7
        # Should not raise
        tool = RAGRetrieverTool(kb)
        assert tool is not None


# ---------------------------------------------------------------------------
# retrieve() — delegation to KnowledgeBase
# ---------------------------------------------------------------------------

class TestRetrieveDelegate:
    def test_delegates_query_to_kb(self):
        chunks = [_make_chunk("w1"), _make_chunk("w2")]
        kb = _make_kb(chunks)
        tool = RAGRetrieverTool(kb)

        result = tool.retrieve("warranty claims machine learning")

        kb.retrieve.assert_called_once_with(
            query="warranty claims machine learning",
            top_k=5,
            filter_section=None,
        )
        assert result == chunks

    def test_custom_top_k_passed_through(self):
        kb = _make_kb()
        tool = RAGRetrieverTool(kb)
        tool.retrieve("some query", top_k=3)
        kb.retrieve.assert_called_once_with(query="some query", top_k=3, filter_section=None)

    def test_filter_section_passed_through(self):
        kb = _make_kb()
        tool = RAGRetrieverTool(kb)
        tool.retrieve("dealer NPS", filter_section="Dealer & Field Service Intelligence")
        kb.retrieve.assert_called_once_with(
            query="dealer NPS",
            top_k=5,
            filter_section="Dealer & Field Service Intelligence",
        )

    def test_all_params_passed_through(self):
        chunks = [_make_chunk("sc chunk", "Supply Chain Risk Prediction")]
        kb = _make_kb(chunks)
        tool = RAGRetrieverTool(kb)

        result = tool.retrieve(
            "supplier risk scoring",
            top_k=2,
            filter_section="Supply Chain Risk Prediction",
        )

        kb.retrieve.assert_called_once_with(
            query="supplier risk scoring",
            top_k=2,
            filter_section="Supply Chain Risk Prediction",
        )
        assert result == chunks

    def test_returns_empty_list_when_kb_returns_empty(self):
        kb = _make_kb([])
        tool = RAGRetrieverTool(kb)
        result = tool.retrieve("no match query")
        assert result == []


# ---------------------------------------------------------------------------
# retrieve() — return type
# ---------------------------------------------------------------------------

class TestReturnType:
    def test_returns_list(self):
        kb = _make_kb([_make_chunk()])
        tool = RAGRetrieverTool(kb)
        result = tool.retrieve("test query")
        assert isinstance(result, list)

    def test_elements_are_knowledge_chunks(self):
        chunks = [_make_chunk("text A"), _make_chunk("text B")]
        kb = _make_kb(chunks)
        tool = RAGRetrieverTool(kb)
        result = tool.retrieve("query")
        for item in result:
            assert isinstance(item, KnowledgeChunk)

    def test_result_length_does_not_exceed_top_k(self):
        # KB mock returns exactly top_k results (simulates real behaviour)
        top_k = 3
        chunks = [_make_chunk(f"chunk {i}") for i in range(top_k)]
        kb = _make_kb(chunks)
        tool = RAGRetrieverTool(kb)
        result = tool.retrieve("query", top_k=top_k)
        assert len(result) <= top_k


# ---------------------------------------------------------------------------
# retrieve() — input validation
# ---------------------------------------------------------------------------

class TestInputValidation:
    def test_empty_string_raises_value_error(self):
        kb = _make_kb()
        tool = RAGRetrieverTool(kb)
        with pytest.raises(ValueError, match="non-empty query"):
            tool.retrieve("")

    def test_whitespace_only_raises_value_error(self):
        kb = _make_kb()
        tool = RAGRetrieverTool(kb)
        with pytest.raises(ValueError, match="non-empty query"):
            tool.retrieve("   ")

    def test_top_k_zero_clamped_to_one(self):
        kb = _make_kb()
        tool = RAGRetrieverTool(kb)
        tool.retrieve("query", top_k=0)
        # After clamping, KB should be called with top_k=1
        kb.retrieve.assert_called_once_with(query="query", top_k=1, filter_section=None)

    def test_negative_top_k_clamped_to_one(self):
        kb = _make_kb()
        tool = RAGRetrieverTool(kb)
        tool.retrieve("query", top_k=-5)
        kb.retrieve.assert_called_once_with(query="query", top_k=1, filter_section=None)


# ---------------------------------------------------------------------------
# retrieve() — default argument values (Req 1.3)
# ---------------------------------------------------------------------------

class TestDefaults:
    def test_default_top_k_is_5(self):
        kb = _make_kb()
        tool = RAGRetrieverTool(kb)
        tool.retrieve("any query")
        _, kwargs = kb.retrieve.call_args
        assert kwargs["top_k"] == 5

    def test_default_filter_section_is_none(self):
        kb = _make_kb()
        tool = RAGRetrieverTool(kb)
        tool.retrieve("any query")
        _, kwargs = kb.retrieve.call_args
        assert kwargs["filter_section"] is None
