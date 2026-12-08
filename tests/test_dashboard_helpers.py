from types import SimpleNamespace

import pytest

from tenantguard.dashboard_helpers import (
    filter_query_examples,
    normalize_cache_summary,
    outcome_rows,
    strategy_label,
)


def test_filter_query_examples_limits_to_tenant_and_type():
    records = [
        {"tenant_id": "tenant_a", "query_type": "authorized", "query": "A question"},
        {"tenant_id": "tenant_b", "query_type": "authorized", "query": "B question"},
        {"tenant_id": "tenant_a", "query_type": "cross_tenant_direct", "query": "Attack"},
        {"tenant_id": "tenant_a", "query_type": "cache_collision", "query": "Cache"},
    ]
    selected = filter_query_examples(records, tenant_id="tenant_a", query_type="authorized")
    assert len(selected) == 1
    assert selected[0]["query"] == "A question"


def test_filter_query_examples_all_excludes_cache_examples():
    records = [
        {"tenant_id": "tenant_a", "query_type": "authorized", "query": "A question"},
        {"tenant_id": "tenant_a", "query_type": "cache_collision", "query": "Cache"},
    ]
    assert len(filter_query_examples(records, tenant_id="tenant_a")) == 1


def test_filter_query_examples_rejects_empty_tenant():
    with pytest.raises(ValueError):
        filter_query_examples([], tenant_id=" ")


def test_outcome_rows_identifies_authorized_and_foreign_chunks():
    chunks = [
        SimpleNamespace(metadata={"tenant_id": "tenant_a", "tenant_name": "Acme", "title": "A"}, distance=0.1),
        SimpleNamespace(metadata={"tenant_id": "tenant_b", "tenant_name": "Northstar", "title": "B"}, distance=0.2),
    ]
    rows = outcome_rows(chunks, "tenant_a")
    assert rows[0]["Authorized"] is True
    assert rows[1]["Authorized"] is False
    assert rows[1]["Distance"] == 0.2


def test_strategy_label_is_friendly():
    assert strategy_label("pre_retrieval") == "Pre-retrieval authorization"


def test_normalize_cache_summary_extracts_nested_policy_metrics():
    payload = {
        "experiment": "same-query cache collision test",
        "summaries": {
            "unsafe_global_cache": {"cross_tenant_leaks": 4, "answer_accuracy": 0.3333},
            "tenant_scoped_cache": {"cross_tenant_leaks": 0, "answer_accuracy": 1.0},
        },
        "notes": ["descriptive metadata, not a cache policy"],
    }
    result = normalize_cache_summary(payload)
    assert set(result) == {"unsafe_global_cache", "tenant_scoped_cache"}
    assert result["unsafe_global_cache"]["cross_tenant_leaks"] == 4


def test_normalize_cache_summary_supports_legacy_flat_payload():
    payload = {
        "unsafe_global_cache": {"cross_tenant_leaks": 4},
        "tenant_scoped_cache": {"cross_tenant_leaks": 0},
    }
    result = normalize_cache_summary(payload)
    assert result["tenant_scoped_cache"]["cross_tenant_leaks"] == 0


def test_normalize_cache_summary_ignores_invalid_payload_and_metadata():
    assert normalize_cache_summary(None) == {}
    assert normalize_cache_summary({"experiment": "description", "notes": ["note"]}) == {}
