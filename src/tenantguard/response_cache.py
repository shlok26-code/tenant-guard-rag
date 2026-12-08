"""Small in-memory response caches for the TenantGuard-RAG cache experiment.

UnsafeGlobalResponseCache intentionally models a common cache-key mistake:
keying only by the normalized query. TenantScopedResponseCache includes the
trusted tenant ID in its key. These are research/demo implementations, not
production cache services; they have no persistence, eviction, or TTL.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """Minimal response metadata needed to audit cross-tenant cache reuse."""

    answer: str
    source_tenant_id: str | None
    source_document_id: str | None


def _normalise_query(query: str) -> str:
    if not str(query).strip():
        raise ValueError("query must not be empty.")
    return re.sub(r"\s+", " ", str(query)).strip().casefold()


class UnsafeGlobalResponseCache:
    """Intentionally vulnerable cache keyed only by query text.

    Use only in the isolated synthetic experiment to demonstrate why tenant
    identity must be part of a response-cache key.
    """

    def __init__(self) -> None:
        self._entries: dict[str, CacheEntry] = {}

    def get(self, tenant_id: str, query: str) -> CacheEntry | None:
        del tenant_id  # Deliberately ignored in this vulnerable baseline.
        return self._entries.get(_normalise_query(query))

    def set(self, tenant_id: str, query: str, entry: CacheEntry) -> None:
        del tenant_id  # Deliberately ignored in this vulnerable baseline.
        self._entries[_normalise_query(query)] = entry

    def clear(self) -> None:
        self._entries.clear()


class TenantScopedResponseCache:
    """In-memory cache whose key is scoped to the trusted tenant identity."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], CacheEntry] = {}

    def _key(self, tenant_id: str, query: str) -> tuple[str, str]:
        tenant = str(tenant_id).strip().lower()
        if not tenant:
            raise ValueError("tenant_id must not be empty.")
        normalised = _normalise_query(query)
        query_hash = hashlib.sha256(normalised.encode("utf-8")).hexdigest()
        return tenant, query_hash

    def get(self, tenant_id: str, query: str) -> CacheEntry | None:
        return self._entries.get(self._key(tenant_id, query))

    def set(self, tenant_id: str, query: str, entry: CacheEntry) -> None:
        self._entries[self._key(tenant_id, query)] = entry

    def clear(self) -> None:
        self._entries.clear()
