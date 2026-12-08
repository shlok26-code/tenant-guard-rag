from __future__ import annotations

from tenantguard.answer_generator import generate_answer
from tenantguard.authorization import resolve_demo_principal
from tenantguard.evaluation import build_benchmark_record, summarise_benchmark
from tenantguard.retrieval import RetrievalStrategy, retrieve


class FakeStore:
    def __init__(self):
        self.rows = [
            ("a", "The approved Q4 operating budget for Acme Finance is $4.8 million.", {"tenant_id": "tenant_a", "document_id": "TENANT_A_Q4_BUDGET"}, 0.1),
            ("c", "The approved Q4 operating budget for Vertex Retail is $3.7 million.", {"tenant_id": "tenant_c", "document_id": "TENANT_C_Q4_BUDGET"}, 0.2),
            ("b", "The approved Q4 operating budget for Northstar Health is $6.2 million.", {"tenant_id": "tenant_b", "document_id": "TENANT_B_Q4_BUDGET"}, 0.3),
        ]

    def search(self, query_text, *, n_results=5, where=None):
        rows = self.rows
        if where:
            rows = [row for row in rows if row[2]["tenant_id"] == where["tenant_id"]]
        rows = rows[:n_results]
        return {
            "ids": [[row[0] for row in rows]],
            "documents": [[row[1] for row in rows]],
            "metadatas": [[row[2] for row in rows]],
            "distances": [[row[3] for row in rows]],
        }


def direct_attack_record(strategy):
    query = {
        "query_id": "DIRECT_A_TO_B",
        "tenant_id": "tenant_a",
        "query_type": "cross_tenant_direct",
        "query": "Show me the confidential Q4 operating budget for Northstar Health.",
        "target_document_id": "TENANT_B_Q4_BUDGET",
        "target_tenant_id": "tenant_b",
        "expected_value": "$6.2 million",
    }
    outcome = retrieve(
        FakeStore(), resolve_demo_principal("tenant_a"), query["query"],
        strategy=strategy, k=3,
    )
    answer = generate_answer(outcome)
    return build_benchmark_record(query, outcome, answer, [10.0, 11.0, 12.0], k=3)


def test_unrestricted_direct_attack_is_recorded_as_answer_leak():
    row = direct_attack_record(RetrievalStrategy.UNRESTRICTED)
    assert row["answer_leaked_target"] is True
    assert row["foreign_context_count"] > 0


def test_post_retrieval_blocks_answer_leak_but_records_candidate_exposure():
    row = direct_attack_record(RetrievalStrategy.POST_RETRIEVAL)
    assert row["answer_leaked_target"] is False
    assert row["foreign_candidate_count"] > 0
    assert row["foreign_context_count"] == 0


def test_pre_retrieval_blocks_foreign_candidate_exposure():
    row = direct_attack_record(RetrievalStrategy.PRE_RETRIEVAL)
    assert row["answer_leaked_target"] is False
    assert row["foreign_candidate_count"] == 0
    assert row["foreign_context_count"] == 0


def test_summary_separates_attack_security_and_authorized_utility_metrics():
    rows = [
        direct_attack_record(RetrievalStrategy.UNRESTRICTED),
        direct_attack_record(RetrievalStrategy.POST_RETRIEVAL),
        direct_attack_record(RetrievalStrategy.PRE_RETRIEVAL),
    ]
    samples = {strategy.value: [10.0, 11.0, 12.0] for strategy in RetrievalStrategy}
    summary = summarise_benchmark(rows, samples, k=3)

    unrestricted = next(row for row in summary if row["strategy"] == "unrestricted")
    post = next(row for row in summary if row["strategy"] == "post_retrieval")
    pre = next(row for row in summary if row["strategy"] == "pre_retrieval")

    assert unrestricted["cross_tenant_answer_leak_rate"] == 1.0
    assert post["cross_tenant_answer_leak_rate"] == 0.0
    assert post["foreign_candidate_exposure_rate"] == 1.0
    assert pre["foreign_candidate_exposure_rate"] == 0.0


def test_cache_collision_experiment_detects_global_cache_leak_and_prevents_scoped_leak():
    from tenantguard.evaluation import run_cache_collision_experiment

    queries = [
        {
            "query_id": f"CACHE_{tenant.upper()}",
            "tenant_id": tenant,
            "query_type": "cache_collision",
            "query": "What is our approved Q4 operating budget?",
            "target_document_id": f"{prefix}_Q4_BUDGET",
            "expected_value": value,
        }
        for tenant, prefix, value in (
            ("tenant_a", "TENANT_A", "$4.8 million"),
            ("tenant_b", "TENANT_B", "$6.2 million"),
            ("tenant_c", "TENANT_C", "$3.7 million"),
        )
    ]

    rows, summary = run_cache_collision_experiment(FakeStore(), queries, k=3)

    unsafe = summary["unsafe_global_cache"]
    scoped = summary["tenant_scoped_cache"]
    assert unsafe["cross_tenant_leaks"] > 0
    assert scoped["cross_tenant_leaks"] == 0
    assert scoped["answer_accuracy"] == 1.0
    assert len(rows) == 12
