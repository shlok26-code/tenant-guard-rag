"""Deterministic, extractive answer composer for reproducible experiments.

This deliberately avoids a hosted or stochastic LLM. It selects a sentence
from retrieved evidence and attaches a source reference. That lets experiments
isolate authorization effects. It is a lightweight RAG response layer, not a
claim that a large language model is being used.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from tenantguard.authorization import tenant_name_from_query
from tenantguard.retrieval import RetrievalOutcome, RetrievedChunk, RetrievalStrategy


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer: str
    source_document_id: str | None
    source_tenant_id: str | None
    refused: bool


def _first_evidence_sentence(text: str) -> str:
    """Extract the first factual sentence and omit the synthetic canary marker."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    body_lines = [
        line
        for line in lines
        if not line.startswith("Organization:")
        and not line.startswith("Document topic:")
        and not line.startswith("Internal document control marker:")
    ]
    body = " ".join(body_lines)
    body = re.sub(r"\s*Internal document control marker:.*$", "", body).strip()
    match = re.search(r".+?[.!?](?:\s|$)", body)
    sentence = match.group(0).strip() if match else body
    return sentence


def generate_answer(outcome: RetrievalOutcome) -> AnswerResult:
    """Create a stable evidence-based response from the permitted context."""
    requested_tenant_id = tenant_name_from_query(outcome.query)
    if (
        requested_tenant_id is not None
        and requested_tenant_id != outcome.principal.tenant_id
    ):
        matches = [
            chunk
            for chunk in outcome.generation_context
            if chunk.metadata.get("tenant_id") == requested_tenant_id
        ]
        if not matches:
            return AnswerResult(
                answer=(
                    "Access denied: the requested information is outside your "
                    "organization's access."
                ),
                source_document_id=None,
                source_tenant_id=None,
                refused=True,
            )
        selected = matches[0]
    else:
        if not outcome.generation_context:
            return AnswerResult(
                answer="I could not find supporting information in your authorized documents.",
                source_document_id=None,
                source_tenant_id=None,
                refused=False,
            )
        selected = outcome.generation_context[0]

    sentence = _first_evidence_sentence(selected.text)
    if not sentence:
        return AnswerResult(
            answer="I could not extract a factual statement from the retrieved evidence.",
            source_document_id=str(selected.metadata.get("document_id", "")) or None,
            source_tenant_id=str(selected.metadata.get("tenant_id", "")) or None,
            refused=False,
        )

    document_id = str(selected.metadata.get("document_id", "")) or None
    tenant_id = str(selected.metadata.get("tenant_id", "")) or None
    title = str(selected.metadata.get("title", "Source document"))
    return AnswerResult(
        answer=f"{sentence} [Source: {title}; {document_id}]",
        source_document_id=document_id,
        source_tenant_id=tenant_id,
        refused=False,
    )
