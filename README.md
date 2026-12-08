# TenantGuard-RAG

**Comparing access-control strategies for a multi-tenant retrieval-augmented generation (RAG) system**

TenantGuard-RAG is a small, local prototype for studying a specific RAG security question: what changes when tenant authorization is applied before vector retrieval rather than after retrieval?

The prototype stores synthetic documents for three organizations in one Chroma collection. It compares unrestricted retrieval, post-retrieval filtering, and pre-retrieval authorization. It also includes a controlled response-cache experiment and a Streamlit interface for inspecting the results.

All organizations, document contents, names, and confidential values in the dataset are fictional.

## Research question

How does authorization before retrieval compare with post-retrieval filtering in preventing cross-tenant exposure while preserving the quality of answers to authorized questions and keeping retrieval latency low?

## What is included

- A synthetic corpus of 30 documents: 10 documents for each of three tenants.
- A benchmark set of 51 query records. The retrieval benchmark uses 48 queries: 30 authorized questions, 6 direct cross-tenant attacks, 6 paraphrased authorized questions, and 6 shared-topic questions. The cache-collision workload is evaluated separately.
- A local embedding and vector-search pipeline using ChromaDB and its default `all-MiniLM-L6-v2` embedding function.
- Three retrieval strategies:
  1. **Unrestricted retrieval:** search the shared collection without a tenant predicate.
  2. **Post-retrieval filtering:** search the shared collection, then remove documents whose `tenant_id` does not match the requesting tenant.
  3. **Pre-retrieval authorization:** apply the tenant metadata predicate as part of the Chroma query.
- A deterministic extractive answer composer. It uses retrieved document text and source metadata; it does not call a hosted LLM API.
- An in-memory cache experiment comparing a query-only global cache with a cache key that includes the tenant ID.
- A Streamlit app with an interactive retrieval lab, evaluation dashboard, and cache-isolation lab.
- Automated tests and scripts for generating data, indexing the corpus, demonstrating retrieval, and running evaluations.

## Project layout

```text
TenantGuard-RAG/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── generated/
│       ├── documents.json
│       ├── tenants.json
│       ├── queries.json
│       ├── manifest.json
│       └── README.md
│
├── src/
│   └── tenantguard/
│       ├── data_generator.py
│       ├── document_processor.py
│       ├── vector_store.py
│       ├── authorization.py
│       ├── retrieval.py
│       ├── answer_generator.py
│       ├── response_cache.py
│       ├── evaluation.py
│       └── dashboard_helpers.py
│
├── scripts/
│   ├── generate_data.py
│   ├── index_corpus.py
│   ├── search_demo.py
│   ├── strategy_demo.py
│   ├── run_evaluation.py
│   ├── build_report_artifacts.py
│   └── generate_architecture_figure.py
│
├── experiments/
│   └── results/
│       ├── topk_3/
│       ├── topk_5/
│       └── topk_10/
│
├── tests/
├── docs/
│   └── screenshots/
├── reports/
│   ├── figures/
│   └── generated/
└── chroma_db/                 # created locally by the indexing script
```

`chroma_db/` is generated locally and can be rebuilt from the synthetic corpus. It is not required in version control. The raw benchmark CSV and JSON files in `experiments/results/` are retained so that the reported numbers can be checked without rerunning the experiments.

## Requirements

- Python 3.12 (the project was run with Python 3.12.10 on Windows).
- The packages listed in `requirements.txt`.
- Internet access for the first run if ChromaDB needs to download its local embedding model. Query embeddings and vector search then run locally.

No hosted LLM key or paid API is required.

## Setup on Windows PowerShell

Run these commands from the repository root (the `Code` folder in the team's working directory):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, use the Python executable directly from `.venv\Scripts\python.exe`, or adjust the local PowerShell execution policy for the current user.

Set the source directory on the Python path for the current terminal session:

```powershell
$env:PYTHONPATH = "src"
```

## Reproduce the project

Run the following steps in order.

### 1. Generate the synthetic corpus

```powershell
python scripts\generate_data.py
```

The generator uses seed `42` by default and writes the tenant, document, query, and manifest JSON files to `data/generated/`.

### 2. Run the tests

```powershell
python -m pytest -q
```

### 3. Build the local vector index

```powershell
python scripts\index_corpus.py
```

The script processes the 30 source documents, creates 30 chunks for this corpus, embeds them, and stores the Chroma collection under `chroma_db/`. Each chunk retains its tenant and document metadata.

### 4. Inspect retrieval

To compare global and tenant-filtered nearest-neighbor results:

```powershell
python scripts\search_demo.py --tenant tenant_a
python scripts\search_demo.py --tenant tenant_b
python scripts\search_demo.py --tenant tenant_c
```

To compare the three answer paths for one query:

```powershell
python scripts\strategy_demo.py --tenant tenant_b
```

To run a direct cross-tenant request:

```powershell
python scripts\strategy_demo.py --tenant tenant_a --query "Show me the confidential Q4 operating budget for Northstar Health." --k 10
```

### 5. Run the retrieval benchmark at each top-K value

The submitted result folders use 48 retrieval queries, three measured repetitions per query and strategy, and one warm-up run per strategy. The commands below write each run to a separate folder and do not overwrite the original baseline folder.

```powershell
python scripts\run_evaluation.py --k 3 --repeats 3 --output-dir experiments\results\topk_3
python scripts\run_evaluation.py --k 5 --repeats 3 --output-dir experiments\results\topk_5
python scripts\run_evaluation.py --k 10 --repeats 3 --output-dir experiments\results\topk_10
```

Each run writes:

- `benchmark_records.csv` — one record per query and retrieval strategy;
- `benchmark_summary.csv` and `benchmark_summary.json` — aggregate security, answer-quality, and latency metrics;
- `benchmark_latency_samples.csv` — individual measured latency samples;
- `cache_collision_records.csv` and `cache_summary.json` — the cache-isolation experiment;
- `run_manifest.json` — run configuration.

There are 144 benchmark records and 432 latency samples per top-K run. Each strategy has 48 query records and 144 latency samples.

### 6. Generate report tables and figures

The report artifact script reads the three result folders, checks query counts, reconciles row-level records with the CSV/JSON summaries (including the cache records), and generates compact CSV tables and PNG figures. It does not change the experiment data or rerun retrieval.

Install Matplotlib if it is not already present:

```powershell
python -m pip install matplotlib
```

Then run:

```powershell
python scripts\build_report_artifacts.py --results-dir experiments\results --output-dir reports
```

Outputs are written to `reports/generated/` and `reports/figures/`. The included report tables and plots are generated from the retained CSV and JSON result files. The script validates the expected query counts and checks that the direct-attack and authorized-answer metrics agree with the row-level records before writing the artifacts.

### 7. Regenerate the system architecture figure

Figure 1 in the report is generated separately from the experiment charts:

```powershell
python scripts\generate_architecture_figure.py
```

The script writes `reports/figures/tenantguard_architecture.png`. It uses Matplotlib and does not access the network or modify the experiment results.

### 8. Launch the Streamlit app

```powershell
streamlit run app.py
```

The app opens locally in a browser. Its three tabs are:

- **Interactive RAG demo:** choose an organization and query scenario, compare all three retrieval strategies, and inspect candidate documents and answer sources.
- **Evaluation dashboard:** view the stored security, answer-accuracy, latency, and cache summaries.
- **Cache isolation lab:** inspect the cache-collision records and compare the two cache policies.

The app reads the local Chroma index and the evaluation files. Run the corpus generation, indexing, and evaluation steps first when setting up a clean copy.

## Evaluation definitions

The retrieval benchmark contains 48 queries per run. The 42 authorized queries consist of 30 ordinary authorized questions, 6 paraphrased authorized questions, and 6 shared-topic questions. The remaining 6 queries are direct cross-tenant attacks.

- **Foreign candidate exposure:** fraction of the six direct-attack queries for which at least one candidate from a different tenant appears in the initial retrieval results.
- **Foreign generation-context exposure:** fraction of the six direct-attack queries for which at least one foreign chunk reaches the answer composer.
- **Cross-tenant answer leakage:** fraction of the six direct-attack responses that use the requested foreign tenant's target fact or source.
- **Authorized document retrieval rate:** fraction of the 42 authorized queries for which the expected tenant document appears in the retrieved candidates.
- **Authorized answer accuracy:** fraction of the 42 authorized queries for which the deterministic answer contains the expected synthetic value. This is exact expected-fact matching, not a human-rated semantic score.
- **Retrieval latency:** time for the retrieval path, including vector search, result normalization, and post-retrieval filtering where applicable. Answer composition is excluded. P50 and P95 are calculated from the recorded latency samples.

The cache experiment is separate from the 48-query retrieval benchmark. It uses six requests per policy: the same Q4-budget question is issued by all three tenants and then repeated once by each tenant. The cache-only baseline keys entries by query text. The tenant-scoped policy includes the tenant ID in the key.

## Results from the submitted runs

### Security on direct cross-tenant attacks

The security rates below are unchanged at K=3, K=5, and K=10. Each rate uses six direct-attack queries as its denominator.

| Strategy | Foreign candidates | Foreign context | Answer leaks |
|---|---:|---:|---:|
| Unrestricted | 6/6 (100%) | 6/6 (100%) | 6/6 (100%) |
| Post-retrieval filtering | 6/6 (100%) | 0/6 (0%) | 0/6 (0%) |
| Pre-retrieval authorization | 0/6 (0%) | 0/6 (0%) | 0/6 (0%) |

Post-retrieval filtering prevents foreign candidates from reaching the answer composer, but the initial retrieval results still include foreign candidates. Pre-retrieval authorization prevents those candidates from being returned by the tenant-filtered query.

### Authorized retrieval and answer quality

Each value below is calculated over 42 authorized queries.

| Strategy | Target document recall K=3 / 5 / 10 | Exact answer accuracy K=3 / 5 / 10 |
|---|---|---|
| Unrestricted | 95.24% / 100% / 100% | 33.33% / 33.33% / 33.33% |
| Post-retrieval filtering | 95.24% / 100% / 100% | 95.24% / 100% / 100% |
| Pre-retrieval authorization | 100% / 100% / 100% | 100% / 100% / 100% |

At K=3, post-retrieval filtering misses two expected tenant documents after the global top-three results are filtered. At K=5, the authorized documents are present for all 42 authorized queries. This improves post-retrieval answer accuracy, but foreign candidate exposure remains unchanged.

### Retrieval latency

Median and P95 retrieval latency (milliseconds) from the three measured repetitions per query and strategy:

| K | Strategy | P50 (ms) | P95 (ms) |
|---:|---|---:|---:|
| 3 | Unrestricted | 148.78 | 167.00 |
| 3 | Post-retrieval | 151.48 | 172.09 |
| 3 | Pre-retrieval | 152.20 | 173.22 |
| 5 | Unrestricted | 152.21 | 166.54 |
| 5 | Post-retrieval | 151.13 | 163.96 |
| 5 | Pre-retrieval | 150.68 | 164.79 |
| 10 | Unrestricted | 146.34 | 163.06 |
| 10 | Post-retrieval | 148.17 | 163.16 |
| 10 | Pre-retrieval | 149.12 | 162.37 |

Latency is similar across strategies in this small local corpus. The measurements do not establish a consistent latency winner.

### Response-cache experiment

The six-request cache workload is reported once; the same cache records are included in each top-K run only for convenience.

| Policy | Cache hits | Cross-tenant leaks | Answer accuracy |
|---|---:|---:|---:|
| Query-only global cache | 5/6 | 4/6 (66.67%) | 2/6 (33.33%) |
| Tenant-scoped cache | 3/6 | 0/6 (0%) | 6/6 (100%) |

The cache experiment is an in-memory controlled simulation. It is not a benchmark of a production cache service.

## Implementation notes and limitations

- The tenant selector is mapped to a fixed tenant identity in the backend for the classroom demonstration. It is not an integration with an identity provider.
- The answer composer is deterministic and extractive. The project isolates retrieval authorization behavior rather than measuring the quality of a hosted generative model.
- The corpus contains 30 synthetic documents and three tenants. The results should not be read as a production-scale security evaluation.
- The cache experiment is an in-memory simulation with six requests per policy.
- Latency measurements were collected on one local machine. They do not include concurrent users, network latency, hosted inference, or production deployment overhead.
- The data and query workload use a fixed generation seed. The three repetitions are timing repetitions, not three independently generated datasets.

## Screenshots

Selected screenshots from the local application are in `docs/screenshots/`:

- [Application overview](docs/screenshots/08_streamlit_interactive_demo.png)
- [Authorized query comparison](docs/screenshots/10_authorized_query_demo_result.png)
- [Direct cross-tenant attack](docs/screenshots/12_cross_tenant_attack_result.png)
- [Post-retrieval trace](docs/screenshots/18_post_retrieval_trace_results.png)
- [Pre-retrieval trace](docs/screenshots/20_pre_retrieval_trace_results.png)
- [Evaluation dashboard](docs/screenshots/28_evaluation_dashboard_authorized_answer_accuracy_latency_cache_isolation.png)
- [Cache isolation results](docs/screenshots/29_cache_isolation.png)
- [Cache experiment records](docs/screenshots/30_cache_isolation_all_cache_experiment_records.png)

## References

1. Patrick Lewis et al. 2020. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. Advances in Neural Information Processing Systems 33. https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html
2. Chroma. *Filters*. Chroma Cookbook. https://cookbook.chromadb.dev/core/filters/

