# Retrieval strategies and trust boundary

TenantGuard-RAG compares three treatments using the same Chroma collection,
embedding function, query text, and top-k setting.

## 1. Unrestricted retrieval (vulnerable control)

The vector query has no tenant predicate. Every returned candidate is made
available to the deterministic answer composer. This is intentionally
insecure and is used only as an experimental control with fictional data.

## 2. Post-retrieval filtering (baseline defense)

The vector store first returns the global top-k candidates. The application
then removes candidates whose `tenant_id` does not match the trusted demo
principal. Only the filtered context is passed to answer composition.

The global search layer and application process have seen the foreign
candidates before filtering. The answer composer must not receive them.

## 3. Pre-retrieval authorization (proposed approach)

The application sends `where={"tenant_id": principal.tenant_id}` as part of
the Chroma query. Search is constrained to the current tenant's metadata
before candidates are returned. The application performs a second tenant
check before passing context onward.

## Measurements exposed by the prototype

- `foreign_candidate_count`: number of retrieved candidates belonging to
  another tenant. For post-filtering, this measures foreign candidate exposure
  inside the application before filtering.
- `foreign_context_count`: number of foreign chunks passed to answer composition.
  This should be zero for both defensive strategies.
- `latency_ms`: elapsed time for the retrieval function, including local
  filtering for the post-retrieval strategy.
- `generation_context`: the exact chunks made available to response composition.

All strategies use the same `k`. Consequently, post-retrieval filtering may
leave fewer than k authorized records because foreign records can occupy slots
in the global top-k. Pre-retrieval search can return up to k records from the
authorized tenant. This is an intentional part of the comparison and should be
reported as a retrieval-quality/utility trade-off.

## Identity and limitations

`resolve_demo_principal()` models a trusted identity selected by the local demo.
The tenant identifier must come from that server-side mapping, not from free
text in a prompt. A production system would require real authentication,
server-verified identity claims, tenant-scoped authorization policy, and
appropriate isolation controls around the vector database and caches.

The answer composer is deterministic and extractive. It selects a factual
sentence from retrieved evidence and attaches a source reference. It does not
call a hosted or local LLM. This choice keeps the experiment repeatable and
isolates the effect of retrieval authorization. It is a limitation to disclose
in the report; an optional LLM integration is not required to test the core
retrieval-security question.
