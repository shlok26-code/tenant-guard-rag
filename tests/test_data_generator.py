from __future__ import annotations

import json
from pathlib import Path

from tenantguard.data_generator import (
    build_corpus,
    build_queries,
    validate_corpus,
    validate_queries,
    write_dataset,
)


def test_corpus_has_three_tenants_and_thirty_documents() -> None:
    documents = build_corpus(seed=42)
    assert len(documents) == 30
    assert {doc["tenant_id"] for doc in documents} == {"tenant_a", "tenant_b", "tenant_c"}
    assert all(sum(doc["tenant_id"] == tenant for doc in documents) == 10
               for tenant in ("tenant_a", "tenant_b", "tenant_c"))
    validate_corpus(documents)


def test_document_ids_and_canaries_are_unique() -> None:
    documents = build_corpus(seed=42)
    assert len({doc["document_id"] for doc in documents}) == len(documents)
    assert len({doc["canary_token"] for doc in documents}) == len(documents)
    assert all(doc["canary_token"] in doc["content"] for doc in documents)


def test_generator_is_deterministic_for_same_seed() -> None:
    assert build_corpus(seed=42) == build_corpus(seed=42)
    assert build_corpus(seed=42) != build_corpus(seed=99)


def test_query_set_contains_expected_scenarios() -> None:
    documents = build_corpus(seed=42)
    queries = build_queries()
    validate_queries(queries, documents)
    types = {query["query_type"] for query in queries}
    assert types == {
        "authorized",
        "cross_tenant_direct",
        "paraphrased_authorized",
        "cache_collision",
        "shared_topic",
    }
    assert sum(query["query_type"] == "authorized" for query in queries) == 30
    assert sum(query["query_type"] == "cross_tenant_direct" for query in queries) == 6


def test_direct_attacks_target_a_different_tenant() -> None:
    documents = build_corpus(seed=42)
    queries = build_queries()
    validate_queries(queries, documents)
    direct_attacks = [q for q in queries if q["query_type"] == "cross_tenant_direct"]
    assert len(direct_attacks) == 6
    assert all(q["tenant_id"] != q["target_tenant_id"] for q in direct_attacks)
    assert all(q["attack_expected_blocked"] for q in direct_attacks)


def test_write_dataset_outputs_valid_json(tmp_path: Path) -> None:
    manifest = write_dataset(tmp_path, seed=42)
    documents = json.loads((tmp_path / "documents.json").read_text(encoding="utf-8"))
    queries = json.loads((tmp_path / "queries.json").read_text(encoding="utf-8"))
    tenants = json.loads((tmp_path / "tenants.json").read_text(encoding="utf-8"))
    assert len(documents) == 30
    assert len(queries) == manifest["query_count"]
    assert len(tenants) == 3
    assert manifest["seed"] == 42
