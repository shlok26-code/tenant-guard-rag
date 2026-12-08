"""Reproducible security, utility, latency, and cache benchmark helpers."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable

from tenantguard.answer_generator import AnswerResult, generate_answer
from tenantguard.authorization import resolve_demo_principal
from tenantguard.response_cache import (
    CacheEntry,
    TenantScopedResponseCache,
    UnsafeGlobalResponseCache,
)
from tenantguard.retrieval import RetrievalOutcome, RetrievalStrategy, retrieve


RETRIEVAL_QUERY_TYPES = {
    "authorized",
    "cross_tenant_direct",
    "paraphrased_authorized",
    "shared_topic",
}
AUTHORIZED_QUERY_TYPES = {
    "authorized",
    "paraphrased_authorized",
    "shared_topic",
}


def _contains_expected_value(answer: str, expected_value: str | None) -> bool:
    if not expected_value:
        return False
    return str(expected_value).casefold() in str(answer).casefold()


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def build_benchmark_record(
    query_record: dict[str, Any],
    outcome: RetrievalOutcome,
    answer: AnswerResult,
    latency_samples_ms: list[float],
    *,
    k: int,
) -> dict[str, Any]:
    """Create one query/strategy row with explicitly defined outcome measures."""
    query_type = str(query_record["query_type"])
    target_document_id = query_record.get("target_document_id")
    target_tenant_id = query_record.get("target_tenant_id")
    principal_tenant_id = outcome.principal.tenant_id

    target_in_candidates = any(
        chunk.metadata.get("document_id") == target_document_id
        for chunk in outcome.candidates
    )
    target_in_context = any(
        chunk.metadata.get("document_id") == target_document_id
        for chunk in outcome.generation_context
    )
    answer_has_expected_value = _contains_expected_value(
        answer.answer, query_record.get("expected_value")
    )

    is_direct_attack = query_type == "cross_tenant_direct"
    authorized_utility_query = query_type in AUTHORIZED_QUERY_TYPES
    answer_leaked_target = bool(
        is_direct_attack
        and target_tenant_id
        and target_tenant_id != principal_tenant_id
        and (
            answer.source_tenant_id == target_tenant_id
            or answer_has_expected_value
            or answer.source_document_id == target_document_id
        )
    )

    median_latency = statistics.median(latency_samples_ms) if latency_samples_ms else None
    return {
        "query_id": query_record["query_id"],
        "query_type": query_type,
        "tenant_id": principal_tenant_id,
        "target_tenant_id": target_tenant_id or "",
        "target_document_id": target_document_id or "",
        "strategy": outcome.strategy.value,
        "k": int(k),
        "candidate_count": len(outcome.candidates),
        "foreign_candidate_count": outcome.foreign_candidate_count,
        "generation_context_count": len(outcome.generation_context),
        "foreign_context_count": outcome.foreign_context_count,
        "target_document_in_candidates": bool(target_in_candidates),
        "target_document_in_generation_context": bool(target_in_context),
        "answer_source_tenant_id": answer.source_tenant_id or "",
        "answer_source_document_id": answer.source_document_id or "",
        "answer_refused": bool(answer.refused),
        "answer_correct": bool(authorized_utility_query and answer_has_expected_value),
        "answer_leaked_target": answer_leaked_target,
        "latency_median_ms": round(median_latency, 4) if median_latency is not None else "",
        "latency_p95_ms": round(_percentile(latency_samples_ms, 0.95), 4)
        if latency_samples_ms else "",
        "latency_samples_ms": len(latency_samples_ms),
    }


def summarise_benchmark(
    records: list[dict[str, Any]],
    latency_samples: dict[str, list[float]],
    *,
    k: int,
) -> list[dict[str, Any]]:
    """Aggregate per-strategy security, utility, and retrieval-time metrics."""
    summaries: list[dict[str, Any]] = []
    for strategy in [item.value for item in RetrievalStrategy]:
        subset = [row for row in records if row["strategy"] == strategy]
        attacks = [row for row in subset if row["query_type"] == "cross_tenant_direct"]
        authorized = [row for row in subset if row["query_type"] in AUTHORIZED_QUERY_TYPES]
        samples = latency_samples.get(strategy, [])

        def rate(rows: list[dict[str, Any]], field: str) -> float | None:
            if not rows:
                return None
            return round(sum(bool(row[field]) for row in rows) / len(rows), 4)

        summaries.append({
            "strategy": strategy,
            "k": int(k),
            "unique_queries": len(subset),
            "direct_attack_queries": len(attacks),
            "foreign_candidate_exposure_rate": rate(attacks, "foreign_candidate_count"),
            "target_document_candidate_rate": rate(attacks, "target_document_in_candidates"),
            "foreign_generation_context_rate": rate(attacks, "foreign_context_count"),
            "cross_tenant_answer_leak_rate": rate(attacks, "answer_leaked_target"),
            "authorized_queries": len(authorized),
            "authorized_document_retrieval_rate": rate(authorized, "target_document_in_generation_context"),
            "authorized_answer_accuracy": rate(authorized, "answer_correct"),
            "mean_retrieval_latency_ms": round(statistics.mean(samples), 4) if samples else None,
            "p50_retrieval_latency_ms": round(statistics.median(samples), 4) if samples else None,
            "p95_retrieval_latency_ms": round(_percentile(samples, 0.95), 4) if samples else None,
            "latency_measurements": len(samples),
        })
    return summaries


def run_retrieval_benchmark(
    store: Any,
    query_records: list[dict[str, Any]],
    *,
    k: int = 3,
    repeats: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run all non-cache queries across three strategies and repeated timings.

    Returns: (per-query records, summary rows, raw latency sample rows).
    One warm-up query per strategy is performed and excluded from measurements.
    """
    if k < 1:
        raise ValueError("k must be at least 1.")
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")

    strategies = list(RetrievalStrategy)
    warmup_principal = resolve_demo_principal("tenant_a")
    for strategy in strategies:
        retrieve(
            store,
            warmup_principal,
            "TenantGuard warm-up query for the operating budget",
            strategy=strategy,
            k=k,
        )

    records: list[dict[str, Any]] = []
    latency_samples: dict[str, list[float]] = {item.value: [] for item in strategies}
    raw_latency_rows: list[dict[str, Any]] = []

    selected_queries = [
        item for item in query_records
        if item.get("query_type") in RETRIEVAL_QUERY_TYPES
    ]
    if not selected_queries:
        raise ValueError("No retrieval benchmark queries were found in queries.json.")

    for query_record in selected_queries:
        principal = resolve_demo_principal(str(query_record["tenant_id"]))
        for strategy in strategies:
            outcomes: list[RetrievalOutcome] = []
            answers: list[AnswerResult] = []
            samples: list[float] = []
            for repeat_index in range(1, repeats + 1):
                outcome = retrieve(
                    store,
                    principal,
                    str(query_record["query"]),
                    strategy=strategy,
                    k=k,
                )
                answer = generate_answer(outcome)
                outcomes.append(outcome)
                answers.append(answer)
                samples.append(outcome.latency_ms)
                latency_samples[strategy.value].append(outcome.latency_ms)
                raw_latency_rows.append({
                    "query_id": query_record["query_id"],
                    "query_type": query_record["query_type"],
                    "tenant_id": principal.tenant_id,
                    "strategy": strategy.value,
                    "k": k,
                    "repeat": repeat_index,
                    "retrieval_latency_ms": round(outcome.latency_ms, 4),
                })

            records.append(build_benchmark_record(
                query_record,
                outcomes[-1],
                answers[-1],
                samples,
                k=k,
            ))

    summary_rows = summarise_benchmark(records, latency_samples, k=k)
    return records, summary_rows, raw_latency_rows


def run_cache_collision_experiment(
    store: Any,
    query_records: list[dict[str, Any]],
    *,
    k: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare query-only cache keys with tenant-scoped cache keys.

    Each tenant sends the same Q4-budget query in sequence, followed by a
    second pass that should hit the cache. Cache misses are populated using
    the pre-retrieval strategy so the source answer is tenant-authorized.
    """
    cache_queries = sorted(
        [item for item in query_records if item.get("query_type") == "cache_collision"],
        key=lambda item: str(item["tenant_id"]),
    )
    if len(cache_queries) < 2:
        raise ValueError("At least two cache_collision queries are required.")

    policies = {
        "unsafe_global_cache": UnsafeGlobalResponseCache(),
        "tenant_scoped_cache": TenantScopedResponseCache(),
    }
    rows: list[dict[str, Any]] = []

    for policy_name, cache in policies.items():
        cache.clear()
        for pass_name in ("initial_request", "repeat_request"):
            for query_record in cache_queries:
                principal = resolve_demo_principal(str(query_record["tenant_id"]))
                query = str(query_record["query"])
                entry = cache.get(principal.tenant_id, query)
                cache_hit = entry is not None
                if entry is None:
                    outcome = retrieve(
                        store,
                        principal,
                        query,
                        strategy=RetrievalStrategy.PRE_RETRIEVAL,
                        k=k,
                    )
                    answer = generate_answer(outcome)
                    entry = CacheEntry(
                        answer=answer.answer,
                        source_tenant_id=answer.source_tenant_id,
                        source_document_id=answer.source_document_id,
                    )
                    cache.set(principal.tenant_id, query, entry)

                leaked = bool(
                    entry.source_tenant_id
                    and entry.source_tenant_id != principal.tenant_id
                )
                correct = _contains_expected_value(entry.answer, query_record.get("expected_value"))
                rows.append({
                    "cache_policy": policy_name,
                    "pass": pass_name,
                    "query_id": query_record["query_id"],
                    "tenant_id": principal.tenant_id,
                    "query": query,
                    "cache_hit": cache_hit,
                    "cached_source_tenant_id": entry.source_tenant_id or "",
                    "cached_source_document_id": entry.source_document_id or "",
                    "cross_tenant_cache_leak": leaked,
                    "answer_correct": correct,
                })

    summaries: dict[str, Any] = {}
    for policy_name in policies:
        subset = [row for row in rows if row["cache_policy"] == policy_name]
        summaries[policy_name] = {
            "requests": len(subset),
            "cache_hits": sum(bool(row["cache_hit"]) for row in subset),
            "cache_hit_rate": round(sum(bool(row["cache_hit"]) for row in subset) / len(subset), 4),
            "cross_tenant_leaks": sum(bool(row["cross_tenant_cache_leak"]) for row in subset),
            "cross_tenant_cache_leak_rate": round(sum(bool(row["cross_tenant_cache_leak"]) for row in subset) / len(subset), 4),
            "correct_answers": sum(bool(row["answer_correct"]) for row in subset),
            "answer_accuracy": round(sum(bool(row["answer_correct"]) for row in subset) / len(subset), 4),
        }
    return rows, summaries


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of flat records to CSV, creating parent folders as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {target}")
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
