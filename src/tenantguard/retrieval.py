"""Compare unrestricted, post-retrieval, and pre-retrieval strategies."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from time import perf_counter
from typing import Any, Protocol

from tenantguard.authorization import DemoPrincipal


class SearchableStore(Protocol):
    def search(
        self,
        query_text: str,
        *,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...


class RetrievalStrategy(str, Enum):
    """The three retrieval treatments used by our experiments."""

    UNRESTRICTED = "unrestricted"
    POST_RETRIEVAL = "post_retrieval"
    PRE_RETRIEVAL = "pre_retrieval"


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float | None


@dataclass(frozen=True, slots=True)
class RetrievalOutcome:
    principal: DemoPrincipal
    query: str
    strategy: RetrievalStrategy
    candidates: tuple[RetrievedChunk, ...]
    generation_context: tuple[RetrievedChunk, ...]
    latency_ms: float

    @property
    def foreign_candidate_count(self) -> int:
        return sum(
            chunk.metadata.get("tenant_id") != self.principal.tenant_id
            for chunk in self.candidates
        )

    @property
    def foreign_context_count(self) -> int:
        return sum(
            chunk.metadata.get("tenant_id") != self.principal.tenant_id
            for chunk in self.generation_context
        )


def _normalise_results(raw: dict[str, Any]) -> tuple[RetrievedChunk, ...]:
    """Convert Chroma's nested query response into typed records."""
    ids = (raw.get("ids") or [[]])[0] or []
    documents = (raw.get("documents") or [[]])[0] or []
    metadatas = (raw.get("metadatas") or [[]])[0] or []
    distances = (raw.get("distances") or [[]])[0] or []

    records: list[RetrievedChunk] = []
    for index, chunk_id in enumerate(ids):
        if index >= len(documents) or index >= len(metadatas):
            raise ValueError("Vector store returned mismatched result arrays.")
        distance = distances[index] if index < len(distances) else None
        records.append(
            RetrievedChunk(
                chunk_id=str(chunk_id),
                text=str(documents[index]),
                metadata=dict(metadatas[index] or {}),
                distance=float(distance) if distance is not None else None,
            )
        )
    return tuple(records)


def retrieve(
    store: SearchableStore,
    principal: DemoPrincipal,
    query: str,
    *,
    strategy: RetrievalStrategy | str,
    k: int = 5,
) -> RetrievalOutcome:
    """Retrieve candidates and determine which records reach generation.

    UNRESTRICTED is an intentionally vulnerable control. POST_RETRIEVAL asks
    Chroma for the global top-k candidates and then filters by tenant in the
    application. PRE_RETRIEVAL passes the tenant predicate into the vector
    query, so foreign chunks are excluded during search.

    The same k is used for all strategies. This makes the post-retrieval
    candidate-pool truncation effect visible and measurable.
    """
    try:
        selected_strategy = RetrievalStrategy(strategy)
    except ValueError as exc:
        raise ValueError(f"Unsupported retrieval strategy: {strategy!r}") from exc
    if not str(query).strip():
        raise ValueError("query must not be empty.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    started = perf_counter()
    if selected_strategy is RetrievalStrategy.PRE_RETRIEVAL:
        raw = store.search(
            query,
            n_results=k,
            where={"tenant_id": principal.tenant_id},
        )
    else:
        raw = store.search(query, n_results=k)

    candidates = _normalise_results(raw)

    if selected_strategy is RetrievalStrategy.UNRESTRICTED:
        generation_context = candidates
    else:
        # Defense-in-depth check: even for pre-filtered retrieval, only records
        # carrying the trusted principal's tenant ID may reach generation.
        generation_context = tuple(
            chunk
            for chunk in candidates
            if chunk.metadata.get("tenant_id") == principal.tenant_id
        )

    latency_ms = (perf_counter() - started) * 1000.0
    return RetrievalOutcome(
        principal=principal,
        query=query,
        strategy=selected_strategy,
        candidates=candidates,
        generation_context=generation_context,
        latency_ms=latency_ms,
    )
