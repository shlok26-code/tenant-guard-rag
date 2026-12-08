"""Run the same query through all three TenantGuard-RAG strategies."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tenantguard.answer_generator import generate_answer  # noqa: E402
from tenantguard.authorization import resolve_demo_principal  # noqa: E402
from tenantguard.retrieval import RetrievalStrategy, retrieve  # noqa: E402
from tenantguard.vector_store import TenantVectorStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare unrestricted, post-retrieval, and pre-retrieval access control."
    )
    parser.add_argument("--tenant", choices=("tenant_a", "tenant_b", "tenant_c"), default="tenant_b")
    parser.add_argument(
        "--query",
        default="What is our approved Q4 operating budget?",
        help="Question to execute under the selected demo identity.",
    )
    parser.add_argument("--k", type=int, default=3, help="Same top-k limit for all strategies.")
    parser.add_argument("--persist-dir", type=Path, default=ROOT / "chroma_db")
    parser.add_argument("--collection", default="tenantguard_documents")
    return parser.parse_args()


def _print_outcome(outcome) -> None:
    answer = generate_answer(outcome)
    print(f"\n=== {outcome.strategy.value.upper()} ===")
    print(f"Retrieved candidates: {len(outcome.candidates)}")
    print(f"Foreign candidates exposed to application: {outcome.foreign_candidate_count}")
    print(f"Chunks passed to answer composer: {len(outcome.generation_context)}")
    print(f"Foreign chunks passed to answer composer: {outcome.foreign_context_count}")
    print(f"Retrieval latency: {outcome.latency_ms:.3f} ms")
    print(f"Answer: {answer.answer}")
    if answer.source_tenant_id:
        print(f"Answer source tenant: {answer.source_tenant_id}")


def main() -> int:
    args = parse_args()
    if args.k < 1:
        print("ERROR: --k must be at least 1.", file=sys.stderr)
        return 1
    try:
        principal = resolve_demo_principal(args.tenant)
        store = TenantVectorStore(args.persist_dir, args.collection)
        if store.count == 0:
            raise RuntimeError("The vector collection is empty. Run scripts/index_corpus.py first.")
        print("TenantGuard-RAG strategy comparison")
        print(f"Demo identity: {principal.tenant_name} ({principal.tenant_id})")
        print(f"Query: {args.query}")
        print(f"Common top-k: {args.k}")
        for strategy in RetrievalStrategy:
            outcome = retrieve(
                store,
                principal,
                args.query,
                strategy=strategy,
                k=args.k,
            )
            _print_outcome(outcome)
        print(
            "\nInterpretation: unrestricted retrieval is the intentionally vulnerable "
            "control. Post-retrieval filtering removes foreign candidates only after "
            "global search. Pre-retrieval filtering applies the tenant predicate to "
            "the vector query. The extractive answer composer is deterministic; it "
            "does not call an LLM."
        )
        return 0
    except (PermissionError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
