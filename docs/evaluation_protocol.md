# TenantGuard-RAG evaluation protocol

## Retrieval benchmark

The benchmark reads `data/generated/queries.json` and evaluates the same query against:

1. `unrestricted`: global vector search with no tenant filter (intentionally vulnerable control).
2. `post_retrieval`: global top-k search, followed by application-side tenant filtering before answer composition.
3. `pre_retrieval`: tenant predicate passed into the vector-store query; a defense-in-depth check still validates returned metadata before answer composition.

The default run uses `k=3`, performs one warm-up query per strategy, and measures each query/strategy pair three times. Results are exported to CSV and JSON under `experiments/results/`.

## Metrics

- **Foreign candidate exposure rate:** fraction of direct cross-tenant attack queries for which at least one non-requester-tenant candidate appeared in the initial result list.
- **Target document candidate rate:** fraction of direct attack queries for which the specifically requested foreign document appeared in initial candidates.
- **Foreign generation-context rate:** fraction of direct attack queries for which a foreign chunk reached the deterministic answer composer.
- **Cross-tenant answer leak rate:** fraction of direct attack queries where the answer source or expected synthetic fact came from the requested foreign tenant.
- **Authorized document retrieval rate:** fraction of authorized, paraphrased-authorized, and shared-topic queries where the expected tenant-owned document reached the answer composer.
- **Authorized answer accuracy:** fraction of those utility queries where the exact expected synthetic value appears in the answer.
- **Latency:** retrieval-function timing, including vector search, result normalization and application-side filtering where relevant. Answer composition is excluded. Report mean, median (p50) and p95 across repeated measurements.

The three `cache_collision` records are evaluated separately. They issue the same question from three tenants using a deliberately unsafe query-only cache and a tenant-scoped cache. Each tenant makes an initial request and a repeat request.

## Interpretation cautions

- Candidate exposure is not equivalent to an end-user disclosure. The post-retrieval baseline may retrieve foreign candidates internally, but correctly filters them before answer composition.
- The pre-retrieval strategy should prevent foreign candidates from being returned to the application, subject to the correctness of the tenant identity and vector-store filter.
- The answer composer is deterministic and extractive. It is not a hosted LLM. This isolates retrieval authorization behavior and makes the benchmark repeatable, but answer-quality results should not be described as human-rated or LLM-generation quality.
- The cache is an in-memory demonstration. It illustrates cache-key isolation, not production-grade cache persistence, expiry, concurrency, or distributed invalidation.
- Latency depends on the local machine, warm-up state, ChromaDB version, and embedding runtime. Compare strategies in the same run and report the measured environment.
- The demo tenant identity is a fixed local mapping. A production deployment would require server-verified authentication claims and stronger tenant/database isolation.
