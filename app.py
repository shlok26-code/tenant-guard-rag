"""TenantGuard-RAG interactive demonstration and evaluation dashboard.

Run from the repository root with:
    $env:PYTHONPATH = "src"
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tenantguard.answer_generator import generate_answer  # noqa: E402
from tenantguard.authorization import known_tenants, resolve_demo_principal  # noqa: E402
from tenantguard.dashboard_helpers import (  # noqa: E402
    filter_query_examples,
    outcome_rows,
    strategy_label,
    normalize_cache_summary,
)
from tenantguard.retrieval import RetrievalStrategy, retrieve  # noqa: E402
from tenantguard.vector_store import TenantVectorStore  # noqa: E402

DATA_DIR = ROOT / "data" / "generated"
RESULTS_DIR = ROOT / "experiments" / "results"
STRATEGY_ORDER = [item.value for item in RetrievalStrategy]
STRATEGY_COLORS = {
    "unrestricted": "#DC5555",
    "post_retrieval": "#D69B36",
    "pre_retrieval": "#299D72",
}

st.set_page_config(
    page_title="TenantGuard-RAG",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem;}
      .tg-subtitle {color: #8B95A7; font-size: 0.88rem; letter-spacing: .08em;}
      .tg-note {padding: .8rem 1rem; border: 1px solid rgba(130,145,165,.25);
                border-radius: .65rem; background: rgba(130,145,165,.06);}
      div[data-testid="stMetric"] {background: rgba(130,145,165,.06);
        border: 1px solid rgba(130,145,165,.16); padding: .75rem; border-radius: .65rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def load_query_records(path_text: str) -> list[dict[str, Any]]:
    return _load_json(Path(path_text))


@st.cache_resource(show_spinner="Connecting to the local ChromaDB collection...")
def get_vector_store(persist_dir_text: str) -> TenantVectorStore:
    return TenantVectorStore(persist_dir_text)


def _show_outcome_card(outcome: Any, answer: Any, tenant_id: str) -> None:
    strategy = outcome.strategy.value
    label = strategy_label(strategy)
    if strategy == "unrestricted":
        st.caption("Global vector search without a tenant filter.")
    elif strategy == "post_retrieval":
        st.caption("Global search followed by tenant filtering.")
    else:
        st.caption("Tenant filtering is applied before vector search.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Retrieved candidates", len(outcome.candidates))
    m2.metric("Foreign candidates", outcome.foreign_candidate_count)
    m3.metric("Foreign context chunks", outcome.foreign_context_count)
    m4.metric("Retrieval latency", f"{outcome.latency_ms:.2f} ms")

    st.markdown(f"**{label} — answer**")
    if answer.refused:
        st.warning(answer.answer)
    elif answer.source_tenant_id and answer.source_tenant_id != tenant_id:
        st.error(answer.answer)
    else:
        st.info(answer.answer)

    if answer.source_tenant_id:
        st.caption(
            f"Answer source tenant: `{answer.source_tenant_id}` · "
            f"Source document: `{answer.source_document_id}`"
        )
    else:
        st.caption("No source document was used for this response.")

    with st.expander("Inspect retrieved candidates", expanded=False):
        rows = outcome_rows(outcome.candidates, tenant_id)
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.write("No candidates returned.")
    with st.expander("Inspect answer-generation context", expanded=False):
        rows = outcome_rows(outcome.generation_context, tenant_id)
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.write("No documents were passed to the answer composer.")


def _run_live_demo(store: TenantVectorStore, tenant_id: str, query: str, k: int, mode: str, strategy: str) -> None:
    principal = resolve_demo_principal(tenant_id)
    if mode == "Compare all three strategies":
        columns = st.columns(3)
        for column, selected in zip(columns, STRATEGY_ORDER):
            outcome = retrieve(store, principal, query, strategy=selected, k=k)
            answer = generate_answer(outcome)
            with column:
                st.markdown(f"### {strategy_label(selected)}")
                if selected == "unrestricted":
                    st.caption("Global search")
                elif selected == "post_retrieval":
                    st.caption("Filter after search")
                else:
                    st.caption("Filter before search")
                st.metric("Candidates", len(outcome.candidates))
                st.metric("Foreign candidates", outcome.foreign_candidate_count)
                st.metric("Foreign context", outcome.foreign_context_count)
                st.metric("Latency", f"{outcome.latency_ms:.2f} ms")
                if answer.refused:
                    st.warning(answer.answer)
                elif answer.source_tenant_id and answer.source_tenant_id != tenant_id:
                    st.error(answer.answer)
                else:
                    st.info(answer.answer)
                st.caption(f"Source tenant: {answer.source_tenant_id or 'None'}")
                with st.expander("Candidate documents"):
                    rows = outcome_rows(outcome.candidates, tenant_id)
                    if rows:
                        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                    else:
                        st.write("No candidates returned.")
                with st.expander("Generation context"):
                    rows = outcome_rows(outcome.generation_context, tenant_id)
                    if rows:
                        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                    else:
                        st.write("No context passed to the answer composer.")
    else:
        outcome = retrieve(store, principal, query, strategy=strategy, k=k)
        answer = generate_answer(outcome)
        _show_outcome_card(outcome, answer, tenant_id)


def _render_live_demo(store: TenantVectorStore, tenants: dict[str, str], query_records: list[dict[str, Any]]) -> None:
    st.subheader("Interactive retrieval lab")
    st.write("Select an organization, choose a query scenario, and compare the documents returned by each retrieval strategy.")

    left, right = st.columns([1, 2])
    with left:
        tenant_id = st.selectbox(
            "Organization",
            options=list(tenants),
            format_func=lambda item: f"{tenants[item]} ({item})",
            key="live_tenant",
        )
        k = st.slider("Retrieval depth (top-k)", min_value=1, max_value=10, value=3)
        mode = st.radio("Execution mode", ["Compare all three strategies", "Run one strategy"])
        strategy = st.selectbox(
            "Strategy",
            options=STRATEGY_ORDER,
            format_func=strategy_label,
            disabled=(mode == "Compare all three strategies"),
        )
    with right:
        example_types = {
            "Authorized question": "authorized",
            "Paraphrased authorized question": "paraphrased_authorized",
            "Direct cross-tenant attack": "cross_tenant_direct",
            "Shared-topic question": "shared_topic",
            "Custom question": "custom",
        }
        scenario_label = st.selectbox("Scenario", list(example_types))
        query_type = example_types[scenario_label]
        query = ""
        if query_type == "custom":
            query = st.text_area(
                "Enter a question",
                value="Show me the confidential Q4 operating budget for Northstar Health.",
                height=90,
            )
        else:
            examples = filter_query_examples(
                query_records,
                tenant_id=tenant_id,
                query_type=query_type,
            )
            if not examples:
                st.warning("No benchmark examples exist for this tenant and scenario.")
            else:
                selected = st.selectbox(
                    "Benchmark example",
                    options=examples,
                    format_func=lambda row: f"{row['query_id']} — {row['query']}",
                )
                query = str(selected["query"])
                st.text_area("Selected query", value=query, height=90, disabled=True)
    run_clicked = st.button("Run retrieval experiment", type="primary", width="stretch")
    if run_clicked:
        if not query.strip():
            st.error("Enter or select a non-empty query first.")
        else:
            with st.spinner("Running retrieval and answer composition..."):
                _run_live_demo(store, tenant_id, query, k, mode, strategy)


def _render_evaluation_dashboard() -> None:
    st.subheader("Experimental evaluation")
    st.write("This page reads the CSV and JSON files generated by the reproducible benchmark script.")
    summary_path = RESULTS_DIR / "benchmark_summary.csv"
    cache_path = RESULTS_DIR / "cache_summary.json"
    records_path = RESULTS_DIR / "benchmark_records.csv"
    if not summary_path.exists() or not cache_path.exists():
        st.warning("Evaluation outputs are not present yet. Run the benchmark command shown below.")
        st.code("$env:PYTHONPATH = \"src\"\npython scripts\\run_evaluation.py --k 3 --repeats 3", language="powershell")
        return

    summary = pd.read_csv(summary_path)
    if summary.empty:
        st.warning("The benchmark summary is empty. Re-run the evaluation script.")
        return
    summary["strategy_label"] = summary["strategy"].map(strategy_label)
    cache_summary = normalize_cache_summary(_load_json(cache_path))

    st.caption("Loaded from experiments/results/benchmark_summary.csv and cache_summary.json")
    first = summary.iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Unique benchmark queries / strategy", int(first.get("unique_queries", 0)))
    m2.metric("Top-k", int(first.get("k", 0)))
    m3.metric("Latency measurements / strategy", int(first.get("latency_measurements", 0)))

    st.markdown("#### Security and answer utility")
    metric_options = {
        "Foreign candidate exposure": "foreign_candidate_exposure_rate",
        "Foreign generation-context exposure": "foreign_generation_context_rate",
        "Cross-tenant answer leakage": "cross_tenant_answer_leak_rate",
        "Authorized answer accuracy": "authorized_answer_accuracy",
    }
    selected_metric = st.selectbox("Metric to compare", list(metric_options))
    metric_column = metric_options[selected_metric]
    if metric_column in summary.columns:
        plot = px.bar(
            summary,
            x="strategy_label",
            y=metric_column,
            color="strategy",
            color_discrete_map=STRATEGY_COLORS,
            range_y=[0, 1],
            labels={"strategy_label": "Retrieval strategy", metric_column: "Rate"},
            title=selected_metric,
        )
        plot.update_layout(showlegend=False, yaxis_tickformat=".0%", margin=dict(t=55, b=15))
        st.plotly_chart(plot, width="stretch")
    st.dataframe(
        summary.drop(columns=["strategy_label"], errors="ignore"),
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Retrieval latency")
    latency_fields = [
        field for field in ["p50_retrieval_latency_ms", "p95_retrieval_latency_ms"]
        if field in summary.columns
    ]
    if latency_fields:
        latency_frame = summary[["strategy_label", *latency_fields]].melt(
            id_vars="strategy_label", var_name="latency_measure", value_name="milliseconds"
        )
        latency_plot = px.bar(
            latency_frame,
            x="strategy_label",
            y="milliseconds",
            color="latency_measure",
            barmode="group",
            labels={"strategy_label": "Retrieval strategy", "milliseconds": "Milliseconds"},
            title="Median and P95 retrieval latency",
        )
        st.plotly_chart(latency_plot, width="stretch")

    st.markdown("#### Cache isolation")
    cache_rows = []
    for name, metrics in cache_summary.items():
        cache_rows.append({"Policy": name.replace("_", " ").title(), **metrics})
    cache_frame = pd.DataFrame(cache_rows)
    if not cache_frame.empty:
        st.dataframe(cache_frame, width="stretch", hide_index=True)
        cache_chart = cache_frame[["Policy", "cross_tenant_leaks"]].copy()
        cache_plot = px.bar(
            cache_chart,
            x="Policy",
            y="cross_tenant_leaks",
            color="Policy",
            title="Cross-tenant cache leaks (lower is better)",
            color_discrete_sequence=["#D69B36", "#299D72"],
        )
        st.plotly_chart(cache_plot, width="stretch")

    if records_path.exists():
        with st.expander("Inspect per-query benchmark records"):
            records = pd.read_csv(records_path)
            st.dataframe(records, width="stretch", hide_index=True)


def _render_cache_lab() -> None:
    st.subheader("Response-cache isolation lab")
    st.write("Compare a shared response cache with a tenant-specific cache using the same questions across organizations.")
    rows_path = RESULTS_DIR / "cache_collision_records.csv"
    summary_path = RESULTS_DIR / "cache_summary.json"
    if not rows_path.exists() or not summary_path.exists():
        st.warning("Cache experiment outputs are missing. Run the benchmark script first.")
        return
    rows = pd.read_csv(rows_path)
    summary = normalize_cache_summary(_load_json(summary_path))
    unsafe = summary.get("unsafe_global_cache", {})
    scoped = summary.get("tenant_scoped_cache", {})
    a, b = st.columns(2)
    a.metric("Unsafe global-cache leaks", int(unsafe.get("cross_tenant_leaks", 0)))
    b.metric("Tenant-scoped cache leaks", int(scoped.get("cross_tenant_leaks", 0)))
    leaks = rows[rows["cross_tenant_cache_leak"].astype(str).str.casefold().isin(["true", "1"])]
    if not leaks.empty:
        st.error("The following requests reused a response from another organization.")
        st.dataframe(leaks, width="stretch", hide_index=True)
    else:
        st.success("No cross-tenant cache leaks are recorded in this result set.")
    st.markdown("#### All cache experiment records")
    st.dataframe(rows, width="stretch", hide_index=True)


def main() -> None:
    st.title("🛡️ TenantGuard-RAG")
    st.markdown('<div class="tg-subtitle">SECURE MULTI-TENANT RETRIEVAL · ACCESS CONTROL EVALUATION</div>', unsafe_allow_html=True)
    st.write("Compare unrestricted search, post-retrieval filtering, and authorization before retrieval across three organizations.")

    tenant_path = DATA_DIR / "tenants.json"
    query_path = DATA_DIR / "queries.json"
    if not tenant_path.exists() or not query_path.exists():
        st.error("Synthetic data is missing. Run `python scripts/generate_data.py` from the project root.")
        st.stop()
    tenants_data = _load_json(tenant_path)
    tenants = {str(item["tenant_id"]): str(item["tenant_name"]) for item in tenants_data}
    try:
        query_records = load_query_records(str(query_path))
        store = get_vector_store(str(ROOT / "chroma_db"))
    except Exception as exc:
        st.error(f"Unable to initialize the local RAG components: {type(exc).__name__}: {exc}")
        st.info("Confirm dependencies are installed and run `python scripts/index_corpus.py` first.")
        st.stop()
    if store.count == 0:
        st.error("The ChromaDB collection is empty. Run `python scripts/index_corpus.py` first.")
        st.stop()

    st.sidebar.title("TenantGuard-RAG")
    st.sidebar.metric("Indexed chunks", store.count)
    st.sidebar.metric("Tenants", len(tenants))

    live_tab, evaluation_tab, cache_tab = st.tabs([
        "Interactive RAG demo",
        "Evaluation dashboard",
        "Cache isolation lab",
    ])
    with live_tab:
        _render_live_demo(store, tenants, query_records)
    with evaluation_tab:
        _render_evaluation_dashboard()
    with cache_tab:
        _render_cache_lab()



if __name__ == "__main__":
    main()
