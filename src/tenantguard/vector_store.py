"""Persistent ChromaDB wrapper for the TenantGuard-RAG document collection."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class TenantVectorStore:
    """Manage a local Chroma collection containing all tenant-owned chunks.

    This class deliberately exposes both unfiltered and metadata-filtered
    retrieval. The later authorization layer will decide which mode to call.
    A metadata filter is an application-level control in this prototype; it is
    not a substitute for production database isolation or authenticated access.
    """

    def __init__(
        self,
        persist_directory: str | Path = "chroma_db",
        collection_name: str = "tenantguard_documents",
    ) -> None:
        try:
            import chromadb
            from chromadb.utils import embedding_functions
        except ImportError as exc:  # pragma: no cover - depends on local environment
            raise RuntimeError(
                "ChromaDB is not installed. Run: pip install chromadb"
            ) from exc

        self.persist_directory = Path(persist_directory).resolve()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        # Chroma's default embedding model runs locally (all-MiniLM-L6-v2).
        # The model files are downloaded automatically on first use if needed.
        embedding_function = embedding_functions.DefaultEmbeddingFunction()
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=embedding_function,
        )

    @property
    def count(self) -> int:
        """Return the number of indexed chunks."""
        return int(self.collection.count())

    def reset_collection(self) -> None:
        """Delete and recreate the collection. Use only when intentionally resetting."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception as exc:
            # Chroma raises when the collection does not yet exist. Avoid hiding
            # unrelated errors by checking collection existence where possible.
            message = str(exc).lower()
            if "not found" not in message and "does not exist" not in message:
                raise
        from chromadb.utils import embedding_functions

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=embedding_functions.DefaultEmbeddingFunction(),
        )

    def index_chunks(
        self,
        chunks: list[dict[str, Any]],
        *,
        batch_size: int = 64,
    ) -> int:
        """Upsert chunks and their scalar metadata into the collection."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if not chunks:
            raise ValueError("No chunks supplied for indexing.")

        indexed = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self.collection.upsert(
                ids=[str(chunk["chunk_id"]) for chunk in batch],
                documents=[str(chunk["text"]) for chunk in batch],
                metadatas=[dict(chunk["metadata"]) for chunk in batch],
            )
            indexed += len(batch)
        return indexed

    def search(
        self,
        query_text: str,
        *,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Search globally or with a Chroma metadata filter.

        For the later comparison:
        - post-retrieval baseline: call with where=None, then filter results;
        - pre-retrieval strategy: call with where={"tenant_id": trusted_tenant_id}.
        """
        if not query_text.strip():
            raise ValueError("query_text must not be empty.")
        if n_results < 1:
            raise ValueError("n_results must be at least 1.")
        if self.count == 0:
            raise RuntimeError("The Chroma collection is empty. Index documents first.")

        query_args: dict[str, Any] = {
            "query_texts": [query_text],
            "n_results": min(n_results, self.count),
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            query_args["where"] = where
        return self.collection.query(**query_args)
