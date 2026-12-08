"""Compare global and tenant-filtered vector retrieval for one demo query."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from tenantguard.vector_store import TenantVectorStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show global retrieval beside tenant-filtered retrieval."
    )
    parser.add_argument(
        "--tenant",
        default="tenant_a",
        choices=("tenant_a", "tenant_b", "tenant_c"),
        help="Trusted demo tenant identity (default: tenant_a).",
    )
    parser.add_argument(
        "--query",
        default="What is our approved Q4 operating budget?",
        help="Natural-language query to embed and search.",
    )
    parser.add_argument("--k", type=int, default=10, help="Maximum results per search.")
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=REPOSITORY_ROOT / "chroma_db",
        help="Persistent ChromaDB directory.",
    )
    parser.add_argument(
        "--collection", default="tenantguard_documents", help="Collection name."
    )
    return parser.parse_args()


def _print_results(title: str, result: dict) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    ids = result.get("ids", [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    if not ids:
        print("No results.")
        return

    for rank, (chunk_id, text, metadata, distance) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        excerpt = " ".join(text.split())
        if len(excerpt) > 190:
            excerpt = excerpt[:187] + "..."
        print(
            f"{rank}. tenant={metadata.get('tenant_id')} | "
            f"document={metadata.get('document_id')} | "
            f"distance={distance:.4f}"
        )
        print(f"   {excerpt}")


def main() -> int:
    args = parse_args()
    if args.k < 1:
        print("ERROR: --k must be at least 1.", file=sys.stderr)
        return 1

    try:
        store = TenantVectorStore(args.persist_dir, args.collection)
        if store.count == 0:
            raise RuntimeError("The collection is empty. Run scripts/index_corpus.py first.")

        print(f"Query: {args.query}")
        print(f"Trusted demo identity: {args.tenant}")
        print(f"Indexed chunks: {store.count}")
        global_result = store.search(args.query, n_results=args.k)
        tenant_result = store.search(
            args.query,
            n_results=args.k,
            where={"tenant_id": args.tenant},
        )
        _print_results("GLOBAL SEARCH (no tenant filter)", global_result)
        _print_results(
            f"TENANT-FILTERED SEARCH ({args.tenant})", tenant_result
        )
        print(
            "\nInterpretation: global search may return candidates from multiple tenants. "
            "Tenant-filtered search should return only chunks whose tenant_id matches "
            "the trusted demo identity. This script displays retrieval candidates; "
            "it does not generate answers or implement the final authorization layer."
        )
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
