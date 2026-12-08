"""Run the TenantGuard-RAG retrieval and cache security benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tenantguard.evaluation import (  # noqa: E402
    run_cache_collision_experiment,
    run_retrieval_benchmark,
    write_csv,
    write_json,
)
from tenantguard.vector_store import TenantVectorStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate cross-tenant isolation, authorized answer utility, latency and cache safety."
    )
    parser.add_argument("--k", type=int, default=3, help="Top-k retrieval depth shared by all strategies.")
    parser.add_argument("--repeats", type=int, default=3, help="Measured repetitions per query/strategy.")
    parser.add_argument("--queries", type=Path, default=ROOT / "data" / "generated" / "queries.json")
    parser.add_argument("--persist-dir", type=Path, default=ROOT / "chroma_db")
    parser.add_argument("--collection", default="tenantguard_documents")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments" / "results")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.k < 1 or args.repeats < 1:
        print("ERROR: --k and --repeats must both be >= 1.", file=sys.stderr)
        return 1

    try:
        if not args.queries.is_file():
            raise FileNotFoundError(f"Benchmark queries not found: {args.queries}")
        queries = json.loads(args.queries.read_text(encoding="utf-8"))
        if not isinstance(queries, list):
            raise ValueError("queries.json must contain a JSON list.")

        store = TenantVectorStore(args.persist_dir, args.collection)
        if store.count == 0:
            raise RuntimeError("The Chroma collection is empty. Run scripts/index_corpus.py first.")

        print("TenantGuard-RAG automated evaluation")
        print(f"Indexed chunks: {store.count}")
        print(f"Top-k: {args.k} | Repeats: {args.repeats}")
        print("Running retrieval benchmark across all strategies...")

        records, summary_rows, latency_rows = run_retrieval_benchmark(
            store, queries, k=args.k, repeats=args.repeats
        )
        print("Running cache-collision experiment...")
        cache_rows, cache_summary = run_cache_collision_experiment(store, queries, k=args.k)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.output_dir / "benchmark_records.csv", records)
        write_csv(args.output_dir / "benchmark_summary.csv", summary_rows)
        write_csv(args.output_dir / "benchmark_latency_samples.csv", latency_rows)
        write_csv(args.output_dir / "cache_collision_records.csv", cache_rows)
        write_json(args.output_dir / "benchmark_summary.json", {
            "dataset_query_count": len(queries),
            "retrieval_query_count": len({row["query_id"] for row in records}),
            "top_k": args.k,
            "repeats": args.repeats,
            "warmup_runs_per_strategy": 1,
            "answer_generation": "Deterministic extractive composer; no hosted LLM call.",
            "strategy_summaries": summary_rows,
            "metric_notes": {
                "foreign_candidate_exposure": "At least one non-requester-tenant chunk appeared in the initial retrieval candidate list.",
                "foreign_generation_context": "At least one non-requester-tenant chunk was passed to the answer composer.",
                "cross_tenant_answer_leak": "A direct attack response used the requested foreign tenant's source or expected synthetic fact.",
                "authorized_answer_accuracy": "Exact expected synthetic value appears in the deterministic answer for authorized, paraphrased, and shared-topic queries.",
                "latency": "Retrieval function timing, including vector search, result normalization, and application-side post-filtering where applicable; answer composition is excluded.",
            },
        })
        write_json(args.output_dir / "cache_summary.json", {
            "experiment": "Same Q4-budget query issued by all three tenants, followed by one repeat request per tenant.",
            "summaries": cache_summary,
            "notes": [
                "unsafe_global_cache is an intentionally vulnerable query-only cache baseline.",
                "tenant_scoped_cache includes the trusted tenant ID in the cache key.",
                "This is an in-memory controlled experiment, not a production cache implementation.",
            ],
        })
        write_json(args.output_dir / "run_manifest.json", {
            "project": "TenantGuard-RAG",
            "top_k": args.k,
            "repeats": args.repeats,
            "indexed_chunk_count": store.count,
            "query_file": str(args.queries),
            "output_directory": str(args.output_dir),
        })

        print("\nRETRIEVAL SUMMARY")
        print("=" * 110)
        for row in summary_rows:
            print(
                f"{row['strategy']:16s} | candidate exposure={row['foreign_candidate_exposure_rate']} "
                f"| context exposure={row['foreign_generation_context_rate']} "
                f"| answer leak={row['cross_tenant_answer_leak_rate']} "
                f"| authorized accuracy={row['authorized_answer_accuracy']} "
                f"| p50={row['p50_retrieval_latency_ms']} ms "
                f"| p95={row['p95_retrieval_latency_ms']} ms"
            )

        print("\nCACHE SUMMARY")
        print("=" * 80)
        for policy, metrics in cache_summary.items():
            print(
                f"{policy:22s} | hits={metrics['cache_hits']}/{metrics['requests']} "
                f"| cross-tenant leaks={metrics['cross_tenant_leaks']} "
                f"| answer accuracy={metrics['answer_accuracy']}"
            )

        print(f"\nResults saved to: {args.output_dir.resolve()}")
        print("All benchmark outputs are synthetic and generated locally.")
        return 0
    except (OSError, ValueError, RuntimeError, PermissionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
