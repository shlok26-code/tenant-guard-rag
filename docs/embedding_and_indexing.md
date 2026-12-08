# Document processing and vector indexing

TenantGuard-RAG uses ChromaDB's local default embedding function, `all-MiniLM-L6-v2`, to embed document chunks and incoming queries. The embedding model runs on the local machine; on first use, Chroma may automatically download its model files. No paid embedding API is required.

## Build the index

Run these commands from the repository root after generating the synthetic dataset:

```powershell
python scripts\index_corpus.py
```

The default persistent database directory is `chroma_db/` and the collection is `tenantguard_documents`. The generated chunks preserve tenant ownership and source-document metadata.

To intentionally rebuild the collection from scratch:

```powershell
python scripts\index_corpus.py --reset
```

Do not use `--reset` unless you want to delete and recreate the local collection.

## Retrieval modes supported by the store

- Global retrieval (used by the unrestricted control and the post-retrieval baseline): call `search(query, where=None)` and apply any post-retrieval tenant filter in the authorization layer.
- Tenant-filtered retrieval (used by the pre-retrieval strategy): call `search(query, where={"tenant_id": trusted_tenant_id})`.

The tenant identity must come from the authenticated server-side session or trusted identity mapping, never from the user's natural-language prompt. The demo will use fixed demo identities. This single-process prototype demonstrates application-level filtering; it is not a production multi-tenant security boundary.

## Reproducibility notes

- Source corpus: `data/generated/documents.json`
- Corpus generator seed: `42` by default
- Default chunk size: 600 characters
- Default overlap for longer documents: 80 characters
- Vector distance space: cosine
- Persistent local index: `chroma_db/` (excluded from Git; rebuild using the command above)

## Inspect retrieval candidates

After indexing, compare a global search with a tenant-filtered search:

```powershell
python scripts\search_demo.py --tenant tenant_a
```

The script prints the matched tenant, source document, cosine distance, and a short excerpt. It is a retrieval inspection utility, not an answer-generation or authorization implementation.
