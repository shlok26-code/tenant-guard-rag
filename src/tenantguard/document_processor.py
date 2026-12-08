"""Load and prepare tenant-owned source documents for vector indexing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_REQUIRED_FIELDS = {
    "document_id",
    "tenant_id",
    "tenant_name",
    "title",
    "topic",
    "category",
    "sensitivity",
    "source_type",
    "content",
}


def load_documents(path: str | Path) -> list[dict[str, Any]]:
    """Load the generated document JSON and perform basic structural checks."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Document file was not found: {file_path}")

    try:
        documents = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {file_path}: {exc}") from exc

    if not isinstance(documents, list) or not documents:
        raise ValueError("The document file must contain a non-empty JSON list.")

    seen_ids: set[str] = set()
    for index, document in enumerate(documents):
        if not isinstance(document, dict):
            raise ValueError(f"Document at index {index} must be a JSON object.")
        missing = _REQUIRED_FIELDS.difference(document)
        if missing:
            raise ValueError(
                f"Document at index {index} is missing fields: {sorted(missing)}"
            )
        document_id = str(document["document_id"]).strip()
        if not document_id:
            raise ValueError(f"Document at index {index} has an empty document_id.")
        if document_id in seen_ids:
            raise ValueError(f"Duplicate document_id found: {document_id}")
        seen_ids.add(document_id)
        if not str(document["tenant_id"]).strip():
            raise ValueError(f"Document {document_id} has an empty tenant_id.")
        if not str(document["content"]).strip():
            raise ValueError(f"Document {document_id} has empty content.")

    return documents


def _split_by_words(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split long text into bounded, overlapping chunks without cutting words."""
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start
        current_length = 0
        while end < len(words):
            added_length = len(words[end]) if end == start else len(words[end]) + 1
            if end > start and current_length + added_length > max_chars:
                break
            if end == start and len(words[end]) > max_chars:
                # A single unusually long token is retained rather than dropped.
                end += 1
                break
            current_length += added_length
            end += 1

        if end == start:  # Defensive progress guard.
            end += 1
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break

        # Move the next start backward enough to retain a small context overlap.
        overlap_length = 0
        next_start = end
        while next_start > start + 1:
            candidate_length = len(words[next_start - 1])
            if overlap_length and overlap_length + candidate_length + 1 > overlap_chars:
                break
            if not overlap_length and candidate_length > overlap_chars:
                break
            overlap_length += candidate_length + (1 if overlap_length else 0)
            next_start -= 1
        start = max(start + 1, next_start)

    return chunks


def chunk_documents(
    documents: list[dict[str, Any]],
    *,
    max_chars: int = 600,
    overlap_chars: int = 80,
) -> list[dict[str, Any]]:
    """Convert source documents into Chroma-ready chunks with inherited metadata.

    The current synthetic source documents are short enough to remain one chunk
    each at the default 600-character limit. Longer documents are split with a
    modest word-boundary overlap. Tenant ownership is copied to every chunk.
    """
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100 characters.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be >= 0 and smaller than max_chars.")

    chunks: list[dict[str, Any]] = []
    seen_document_ids: set[str] = set()

    for document in documents:
        missing = _REQUIRED_FIELDS.difference(document)
        if missing:
            raise ValueError(
                f"Document {document.get('document_id', '<unknown>')} is missing "
                f"fields: {sorted(missing)}"
            )

        document_id = str(document["document_id"])
        if document_id in seen_document_ids:
            raise ValueError(f"Duplicate document_id found: {document_id}")
        seen_document_ids.add(document_id)

        content = str(document["content"]).strip()
        if not content:
            raise ValueError(f"Document {document_id} has empty content.")

        if len(content) <= max_chars:
            pieces = [content]
        else:
            pieces = _split_by_words(content, max_chars, overlap_chars)

        total_chunks = len(pieces)
        for chunk_index, piece in enumerate(pieces):
            chunk_id = f"{document_id}::chunk_{chunk_index:03d}"
            metadata = {
                "tenant_id": str(document["tenant_id"]),
                "tenant_name": str(document["tenant_name"]),
                "document_id": document_id,
                "title": str(document["title"]),
                "topic": str(document["topic"]),
                "category": str(document["category"]),
                "sensitivity": str(document["sensitivity"]),
                "source_type": str(document["source_type"]),
                "chunk_index": chunk_index,
                "total_chunks": total_chunks,
            }
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "tenant_id": str(document["tenant_id"]),
                    "text": piece,
                    "metadata": metadata,
                }
            )

    validate_chunks(chunks)
    return chunks


def validate_chunks(chunks: list[dict[str, Any]]) -> None:
    """Validate chunk identifiers and tenant metadata before indexing."""
    if not chunks:
        raise ValueError("No chunks were produced.")

    chunk_ids = [chunk.get("chunk_id") for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Chunk IDs must be unique.")

    for chunk in chunks:
        metadata = chunk.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("Every chunk must contain a metadata object.")
        if not chunk.get("text", "").strip():
            raise ValueError(f"Chunk {chunk.get('chunk_id')} has empty text.")
        if not metadata.get("tenant_id") or not metadata.get("document_id"):
            raise ValueError(
                f"Chunk {chunk.get('chunk_id')} is missing tenant/document metadata."
            )
        if metadata["tenant_id"] != chunk.get("tenant_id"):
            raise ValueError(
                f"Tenant metadata mismatch for chunk {chunk.get('chunk_id')}."
            )
