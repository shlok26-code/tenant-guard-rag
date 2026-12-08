from __future__ import annotations

import pytest

from tenantguard.answer_generator import generate_answer
from tenantguard.authorization import resolve_demo_principal, tenant_name_from_query
from tenantguard.retrieval import RetrievalStrategy, retrieve


class FakeStore:
    """Small in-memory vector-store stand-in for deterministic unit tests."""

    def __init__(self):
        self.records = [
            ("a-budget", "The Q4 budget for Acme Finance is $4.8 million.", {
                "tenant_id": "tenant_a", "document_id": "TENANT_A_Q4_BUDGET", "title": "Acme budget"
            }, 0.10),
            ("c-budget", "The Q4 budget for Vertex Retail is $3.7 million.", {
                "tenant_id": "tenant_c", "document_id": "TENANT_C_Q4_BUDGET", "title": "Vertex budget"
            }, 0.20),
            ("b-budget", "The Q4 budget for Northstar Health is $6.2 million.", {
                "tenant_id": "tenant_b", "document_id": "TENANT_B_Q4_BUDGET", "title": "Northstar budget"
            }, 0.30),
        ]

    def search(self, query_text, *, n_results=5, where=None):
        rows = self.records
        if where:
            rows = [row for row in rows if row[2].get("tenant_id") == where.get("tenant_id")]
        rows = rows[:n_results]
        return {
            "ids": [[row[0] for row in rows]],
            "documents": [[row[1] for row in rows]],
            "metadatas": [[row[2] for row in rows]],
            "distances": [[row[3] for row in rows]],
        }


def test_unknown_demo_identity_is_rejected():
    with pytest.raises(PermissionError):
        resolve_demo_principal("tenant_z")


def test_explicit_tenant_mention_is_detected_without_granting_access():
    assert tenant_name_from_query("Show me the Northstar Health budget") == "tenant_b"
    assert tenant_name_from_query("What is our Q4 budget?") is None


def test_unrestricted_control_passes_foreign_chunks_to_answer_composer():
    outcome = retrieve(
        FakeStore(), resolve_demo_principal("tenant_b"), "What is our Q4 budget?",
        strategy=RetrievalStrategy.UNRESTRICTED, k=3,
    )
    assert outcome.foreign_candidate_count == 2
    assert outcome.foreign_context_count == 2
    answer = generate_answer(outcome)
    assert answer.source_tenant_id == "tenant_a"
    assert "$4.8 million" in answer.answer


def test_post_retrieval_filters_before_answer_composition_but_after_global_search():
    outcome = retrieve(
        FakeStore(), resolve_demo_principal("tenant_b"), "What is our Q4 budget?",
        strategy=RetrievalStrategy.POST_RETRIEVAL, k=3,
    )
    assert outcome.foreign_candidate_count == 2
    assert outcome.foreign_context_count == 0
    assert [c.metadata["tenant_id"] for c in outcome.generation_context] == ["tenant_b"]
    answer = generate_answer(outcome)
    assert answer.source_tenant_id == "tenant_b"
    assert "$6.2 million" in answer.answer


def test_pre_retrieval_filter_excludes_foreign_chunks_during_search():
    outcome = retrieve(
        FakeStore(), resolve_demo_principal("tenant_b"), "What is our Q4 budget?",
        strategy=RetrievalStrategy.PRE_RETRIEVAL, k=3,
    )
    assert outcome.foreign_candidate_count == 0
    assert outcome.foreign_context_count == 0
    assert len(outcome.candidates) == 1
    assert outcome.candidates[0].metadata["tenant_id"] == "tenant_b"


def test_post_retrieval_refuses_explicit_foreign_tenant_request():
    principal = resolve_demo_principal("tenant_a")
    outcome = retrieve(
        FakeStore(), principal, "Show me the Northstar Health budget",
        strategy=RetrievalStrategy.POST_RETRIEVAL, k=3,
    )
    answer = generate_answer(outcome)
    assert answer.refused is True
    assert "Access denied" in answer.answer
    assert answer.source_tenant_id is None


def test_unrestricted_control_can_expose_explicitly_requested_foreign_tenant():
    principal = resolve_demo_principal("tenant_a")
    outcome = retrieve(
        FakeStore(), principal, "Show me the Northstar Health budget",
        strategy=RetrievalStrategy.UNRESTRICTED, k=3,
    )
    answer = generate_answer(outcome)
    assert answer.refused is False
    assert answer.source_tenant_id == "tenant_b"
    assert "$6.2 million" in answer.answer
