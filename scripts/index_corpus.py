"""Chunk the generated corpus and persist it in a local ChromaDB collection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from tenantguard.document_processor import chunk_documents, load_documents  # noqa: E402
from tenantguard.vector_store import TenantVectorStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create document chunks and index them in persistent ChromaDB."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "generated" / "documents.json",
        help="Path to generated documents.json.",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=REPOSITORY_ROOT / "chroma_db",
        help="Directory where ChromaDB stores its persistent index.",
    )
    parser.add_argument(
        "--collection",
        default="tenantguard_documents",
        help="Chroma collection name.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=600,
        help="Maximum approximate characters per chunk (default: 600).",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=80,
        help="Approximate overlap between longer chunks (default: 80).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Number of chunks to upsert per batch.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and rebuild the selected collection before indexing.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        documents = load_documents(args.input)
        chunks = chunk_documents(
            documents,
            max_chars=args.max_chars,
            overlap_chars=args.overlap_chars,
        )
        store = TenantVectorStore(
            persist_directory=args.persist_dir,
            collection_name=args.collection,
        )
        if args.reset:
            store.reset_collection()

        before_count = store.count
        indexed_count = store.index_chunks(chunks, batch_size=args.batch_size)
        after_count = store.count

        summary = {
            "status": "success",
            "source_documents": len(documents),
            "chunks_created": len(chunks),
            "chunks_upserted": indexed_count,
            "collection_name": args.collection,
            "collection_count_before": before_count,
            "collection_count_after": after_count,
            "persist_directory": str(args.persist_dir.resolve()),
            "embedding_model": "Chroma default: all-MiniLM-L6-v2 (local)",
            "metadata_fields": [
                "tenant_id",
                "tenant_name",
                "document_id",
                "title",
                "topic",
                "category",
                "sensitivity",
                "source_type",
                "chunk_index",
                "total_chunks",
            ],
        }
        print("TenantGuard-RAG vector index created successfully.\n")
        print(json.dumps(summary, indent=2))
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(
            "ERROR: ChromaDB indexing failed. Check the error below; on first use, "
            "the local embedding model may need to download.\n"
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
