"""Small, testable helpers used by the TenantGuard-RAG Streamlit dashboard."""

from __future__ import annotations

from typing import Any, Iterable


def filter_query_examples(
    query_records: Iterable[dict[str, Any]],
    *,
    tenant_id: str,
    query_type: str = "all",
) -> list[dict[str, Any]]:
    """Return benchmark examples for one selected demo tenant and query type."""
    if not str(tenant_id).strip():
        raise ValueError("tenant_id must not be empty.")
    selected = []
    for record in query_records:
        if str(record.get("tenant_id", "")).casefold() != tenant_id.casefold():
            continue
        if record.get("query_type") == "cache_collision":
            continue
        if query_type != "all" and record.get("query_type") != query_type:
            continue
        if str(record.get("query", "")).strip():
            selected.append(dict(record))
    return selected


def outcome_rows(chunks: Iterable[Any], principal_tenant_id: str) -> list[dict[str, Any]]:
    """Convert retrieved chunks into rows suitable for Streamlit data tables."""
    rows: list[dict[str, Any]] = []
    for chunk in chunks:
        metadata = dict(getattr(chunk, "metadata", {}) or {})
        tenant_id = str(metadata.get("tenant_id", "unknown"))
        rows.append({
            "Document": metadata.get("title", metadata.get("document_id", "Untitled")),
            "Tenant": metadata.get("tenant_name", tenant_id),
            "Tenant ID": tenant_id,
            "Document ID": metadata.get("document_id", ""),
            "Topic": metadata.get("topic", ""),
            "Distance": round(float(chunk.distance), 4) if chunk.distance is not None else None,
            "Authorized": tenant_id == principal_tenant_id,
        })
    return rows


def strategy_label(strategy: str) -> str:
    """Human-readable label for a retrieval strategy identifier."""
    labels = {
        "unrestricted": "Unrestricted retrieval",
        "post_retrieval": "Post-retrieval filtering",
        "pre_retrieval": "Pre-retrieval authorization",
    }
    return labels.get(str(strategy), str(strategy).replace("_", " ").title())


def normalize_cache_summary(payload: Any) -> dict[str, dict[str, Any]]:
    """Extract cache policy metrics from current or legacy cache-summary JSON.

    Current evaluation output wraps policy metrics in a top-level ``summaries``
    object alongside descriptive fields such as ``experiment`` and ``notes``.
    Older/flat payloads containing policy names at the top level are also
    accepted. Non-mapping metadata values are ignored.
    """
    if not isinstance(payload, dict):
        return {}

    nested = payload.get("summaries")
    source = nested if isinstance(nested, dict) else payload

    normalized: dict[str, dict[str, Any]] = {}
    for name, metrics in source.items():
        if isinstance(metrics, dict):
            normalized[str(name)] = dict(metrics)
    return normalized
