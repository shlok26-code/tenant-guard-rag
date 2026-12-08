from __future__ import annotations

import json
from pathlib import Path

import pytest

from tenantguard.document_processor import chunk_documents, load_documents, validate_chunks


def _sample_document(content: str = "A short synthetic confidential document.") -> dict:
    return {
        "document_id": "TENANT_A_TEST",
        "tenant_id": "tenant_a",
        "tenant_name": "Acme Finance",
        "title": "Test document",
        "topic": "test_topic",
        "category": "operations",
        "sensitivity": "confidential",
        "source_type": "synthetic",
        "content": content,
    }


def test_short_source_document_remains_one_chunk() -> None:
    chunks = chunk_documents([_sample_document()])
    assert len(chunks) == 1
    assert chunks[0]["text"] == "A short synthetic confidential document."
    assert chunks[0]["metadata"]["tenant_id"] == "tenant_a"
    assert chunks[0]["metadata"]["document_id"] == "TENANT_A_TEST"


def test_long_document_is_split_and_keeps_tenant_metadata() -> None:
    content = " ".join([f"sentence{i}" for i in range(120)])
    chunks = chunk_documents([_sample_document(content)], max_chars=150, overlap_chars=25)
    assert len(chunks) > 1
    assert all(chunk["metadata"]["tenant_id"] == "tenant_a" for chunk in chunks)
    assert all(chunk["metadata"]["total_chunks"] == len(chunks) for chunk in chunks)
    assert len({chunk["chunk_id"] for chunk in chunks}) == len(chunks)


def test_duplicate_document_ids_are_rejected() -> None:
    document = _sample_document()
    with pytest.raises(ValueError, match="Duplicate document_id"):
        chunk_documents([document, document])


def test_invalid_chunk_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        chunk_documents([_sample_document()], max_chars=20)
    with pytest.raises(ValueError, match="overlap_chars"):
        chunk_documents([_sample_document()], max_chars=150, overlap_chars=150)


def test_validate_chunks_rejects_tenant_metadata_mismatch() -> None:
    chunks = chunk_documents([_sample_document()])
    chunks[0]["metadata"]["tenant_id"] = "tenant_b"
    with pytest.raises(ValueError, match="Tenant metadata mismatch"):
        validate_chunks(chunks)


def test_load_documents_checks_json_structure(tmp_path: Path) -> None:
    path = tmp_path / "documents.json"
    path.write_text(json.dumps([_sample_document()]), encoding="utf-8")
    documents = load_documents(path)
    assert len(documents) == 1
    assert documents[0]["tenant_id"] == "tenant_a"


def test_load_documents_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "documents.json"
    path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_documents(path)
