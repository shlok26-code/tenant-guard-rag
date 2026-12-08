#!/usr/bin/env python3
"""Build report tables and figures from TenantGuard-RAG top-K result folders.

Expected input layout:
    experiments/results/topk_3/
    experiments/results/topk_5/
    experiments/results/topk_10/

Outputs are written to reports/generated/ and reports/figures/.
The script validates the result files before generating artifacts. It does not
run retrieval or modify the experiment records.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover - user-facing dependency message
    raise SystemExit(
        "This report-only script requires matplotlib. Install it with: "
        "python -m pip install matplotlib"
    ) from exc


STRATEGIES = ("unrestricted", "post_retrieval", "pre_retrieval")
TOP_K_VALUES = (3, 5, 10)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def close_enough(a: float, b: float, tolerance: float = 0.0002) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=tolerance)


def validate_run(k: int, run_dir: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]:
    required = (
        "benchmark_summary.json",
        "benchmark_summary.csv",
        "benchmark_records.csv",
        "benchmark_latency_samples.csv",
        "cache_summary.json",
        "cache_collision_records.csv",
        "run_manifest.json",
    )
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"K={k}: missing required files in {run_dir}: {', '.join(missing)}")

    summary = read_json(run_dir / "benchmark_summary.json")
    cache = read_json(run_dir / "cache_summary.json")
    manifest = read_json(run_dir / "run_manifest.json")
    summary_csv = read_csv(run_dir / "benchmark_summary.csv")
    records = read_csv(run_dir / "benchmark_records.csv")
    latency = read_csv(run_dir / "benchmark_latency_samples.csv")
    cache_records = read_csv(run_dir / "cache_collision_records.csv")

    if int(summary.get("top_k", -1)) != k or int(manifest.get("top_k", -1)) != k:
        raise ValueError(f"K={k}: top_k does not match in summary/manifest")
    if int(summary.get("retrieval_query_count", -1)) != 48:
        raise ValueError(f"K={k}: expected 48 retrieval queries")
    if len(summary_csv) != 3:
        raise ValueError(f"K={k}: expected three rows in benchmark_summary.csv")
    if len(records) != 144:
        raise ValueError(f"K={k}: expected 144 benchmark records, found {len(records)}")
    if len(latency) != 432:
        raise ValueError(f"K={k}: expected 432 latency samples, found {len(latency)}")
    if len(cache_records) != 12:
        raise ValueError(f"K={k}: expected 12 cache records (six per policy), found {len(cache_records)}")

    for strategy in STRATEGIES:
        strategy_records = [row for row in records if row["strategy"] == strategy]
        strategy_samples = [row for row in latency if row["strategy"] == strategy]
        if len(strategy_records) != 48:
            raise ValueError(f"K={k}/{strategy}: expected 48 records, found {len(strategy_records)}")
        if len(strategy_samples) != 144:
            raise ValueError(f"K={k}/{strategy}: expected 144 latency samples, found {len(strategy_samples)}")

        direct = [row for row in strategy_records if row["query_type"] == "cross_tenant_direct"]
        authorized = [row for row in strategy_records if row["query_type"] != "cross_tenant_direct"]
        if len(direct) != 6 or len(authorized) != 42:
            raise ValueError(f"K={k}/{strategy}: unexpected query category counts")

        # Cross-check direct-attack exposure rates against the stored summary.
        summary_row = next(
            (row for row in summary["strategy_summaries"] if row["strategy"] == strategy),
            None,
        )
        if summary_row is None:
            raise ValueError(f"K={k}: missing summary for {strategy}")
        candidate_rate = sum(int(row["foreign_candidate_count"]) > 0 for row in direct) / 6
        context_rate = sum(int(row["foreign_context_count"]) > 0 for row in direct) / 6
        leak_rate = sum(row["answer_leaked_target"] == "True" for row in direct) / 6
        if not close_enough(candidate_rate, float(summary_row["foreign_candidate_exposure_rate"])):
            raise ValueError(f"K={k}/{strategy}: candidate exposure does not reconcile")
        if not close_enough(context_rate, float(summary_row["foreign_generation_context_rate"])):
            raise ValueError(f"K={k}/{strategy}: context exposure does not reconcile")
        if not close_enough(leak_rate, float(summary_row["cross_tenant_answer_leak_rate"])):
            raise ValueError(f"K={k}/{strategy}: answer leakage does not reconcile")

        answer_accuracy = sum(row["answer_correct"] == "True" for row in authorized) / 42
        if not close_enough(answer_accuracy, float(summary_row["authorized_answer_accuracy"])):
            raise ValueError(f"K={k}/{strategy}: authorized answer accuracy does not reconcile")

        summary_csv_row = next((row for row in summary_csv if row["strategy"] == strategy), None)
        if summary_csv_row is None:
            raise ValueError(f"K={k}: missing {strategy} row in benchmark_summary.csv")
        for metric in (
            "foreign_candidate_exposure_rate", "foreign_generation_context_rate",
            "cross_tenant_answer_leak_rate", "authorized_document_retrieval_rate",
            "authorized_answer_accuracy", "p50_retrieval_latency_ms", "p95_retrieval_latency_ms",
        ):
            if not close_enough(float(summary_csv_row[metric]), float(summary_row[metric])):
                raise ValueError(f"K={k}/{strategy}: {metric} differs between CSV and JSON summaries")

    cache_summaries = cache.get("summaries", {})
    for policy in ("unsafe_global_cache", "tenant_scoped_cache"):
        policy_rows = [row for row in cache_records if row["cache_policy"] == policy]
        if len(policy_rows) != 6:
            raise ValueError(f"K={k}/{policy}: expected six cache records")
        measured = {
            "requests": len(policy_rows),
            "cache_hits": sum(row["cache_hit"] == "True" for row in policy_rows),
            "cross_tenant_leaks": sum(row["cross_tenant_cache_leak"] == "True" for row in policy_rows),
            "correct_answers": sum(row["answer_correct"] == "True" for row in policy_rows),
        }
        stored = cache_summaries.get(policy, {})
        for metric, value in measured.items():
            if int(stored.get(metric, -1)) != value:
                raise ValueError(f"K={k}/{policy}: {metric} does not reconcile with cache records")

    return summary, cache, records


def build_architecture_figure(path: Path) -> None:
    """Draw a compact, readable architecture diagram for one ACM column."""
    fig, ax = plt.subplots(figsize=(3.25, 3.15))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")

    def box(y: float, height: float, heading: str, lines: list[str], fontsize: float = 6.7):
        patch = plt.Rectangle(
            (0.35, y), 9.3, height,
            facecolor="#F4F6F8", edgecolor="#374151", linewidth=0.85,
        )
        ax.add_patch(patch)
        block = "\n".join([heading, *lines])
        ax.text(
            5.0, y + height / 2, block,
            ha="center", va="center", fontsize=fontsize,
            linespacing=1.12, color="#20252B",
        )

    def down(y_top: float, y_bottom: float):
        ax.annotate(
            "", xy=(5.0, y_bottom), xytext=(5.0, y_top),
            arrowprops={"arrowstyle": "->", "lw": 0.85, "color": "#374151"},
        )

    box(10.2, 1.2, "TENANT USERS", [
        "Acme Finance  |  Northstar Health  |  Vertex Retail",
    ], 6.5)
    down(10.2, 9.75)
    box(8.45, 1.25, "REQUEST IDENTITY", [
        "Resolve tenant ID from the application principal",
        "Accept the user's query",
    ], 6.3)
    down(8.45, 8.0)
    box(5.65, 2.05, "RETRIEVAL POLICY", [
        "Unrestricted: global vector search",
        "Post: global search, then tenant filter",
        "Pre: tenant predicate inside the vector query",
    ], 6.4)
    down(5.65, 5.2)
    box(3.8, 1.25, "SHARED CHROMA COLLECTION", [
        "30 document chunks with tenant and document metadata",
    ], 6.3)
    down(3.8, 3.35)
    box(1.55, 1.45, "PERMITTED EVIDENCE", [
        "Deterministic answer with source reference",
        "Tenant-scoped response cache",
    ], 6.4)

    ax.set_title("TenantGuard-RAG system overview", fontsize=8.8, weight="bold", pad=2)
    fig.tight_layout(pad=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_accuracy_figure(rows: list[dict[str, Any]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    labels = ["Unrestricted", "Post-retrieval", "Pre-retrieval"]
    keys = list(STRATEGIES)
    for key, label in zip(keys, labels):
        selected = sorted([r for r in rows if r["strategy"] == key], key=lambda r: int(r["k"]))
        x = [int(r["k"]) for r in selected]
        y = [100 * float(r["authorized_answer_accuracy"]) for r in selected]
        ax.plot(x, y, marker="o", linewidth=1.6, label=label)
    ax.set_xlabel("Retrieval depth (K)")
    ax.set_ylabel("Exact answer accuracy (%)")
    ax.set_xticks([3, 5, 10])
    ax.set_ylim(0, 105)
    ax.grid(True, axis="y", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title("Authorized answer accuracy by retrieval depth", fontsize=9, weight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_latency_figure(rows: list[dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65))
    labels = [("unrestricted", "Unrestricted"), ("post_retrieval", "Post-retrieval"), ("pre_retrieval", "Pre-retrieval")]
    for key, label in labels:
        selected = sorted([r for r in rows if r["strategy"] == key], key=lambda r: int(r["k"]))
        x = [int(r["k"]) for r in selected]
        axes[0].plot(x, [float(r["p50_retrieval_latency_ms"]) for r in selected], marker="o", linewidth=1.4, label=label)
        axes[1].plot(x, [float(r["p95_retrieval_latency_ms"]) for r in selected], marker="o", linewidth=1.4, label=label)
    for ax, title in zip(axes, ("Median (P50)", "95th percentile (P95)")):
        ax.set_xlabel("Retrieval depth (K)")
        ax.set_ylabel("Retrieval latency (ms)")
        ax.set_xticks([3, 5, 10])
        ax.grid(True, axis="y", linewidth=0.5, alpha=0.5)
        ax.set_title(title, fontsize=9, weight="bold")
    axes[1].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle("Retrieval latency by strategy and top-K", fontsize=10, weight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    result_dir = args.results_dir
    output_dir = args.output_dir
    generated_dir = output_dir / "generated"
    figure_dir = output_dir / "figures"

    all_summaries: dict[int, dict[str, Any]] = {}
    caches: dict[int, dict[str, Any]] = {}
    records: dict[int, list[dict[str, str]]] = {}
    for k in TOP_K_VALUES:
        all_summaries[k], caches[k], records[k] = validate_run(k, result_dir / f"topk_{k}")

    # Cache workload is independent of K. Ensure the three stored copies agree,
    # then use a single copy in the report rather than tripling the sample size.
    normalized_cache = [caches[k].get("summaries", {}) for k in TOP_K_VALUES]
    if not (normalized_cache[0] == normalized_cache[1] == normalized_cache[2]):
        raise ValueError("Cache summaries differ across top-K runs; inspect before consolidating.")

    summary_rows: list[dict[str, Any]] = []
    security_rows: list[dict[str, Any]] = []
    for k in TOP_K_VALUES:
        summary = all_summaries[k]
        for strategy_summary in summary["strategy_summaries"]:
            row = {key: strategy_summary[key] for key in (
                "strategy", "k", "unique_queries", "direct_attack_queries",
                "foreign_candidate_exposure_rate", "foreign_generation_context_rate",
                "cross_tenant_answer_leak_rate", "authorized_document_retrieval_rate",
                "authorized_answer_accuracy", "mean_retrieval_latency_ms",
                "p50_retrieval_latency_ms", "p95_retrieval_latency_ms", "latency_measurements",
            )}
            summary_rows.append(row)
        if k == 3:
            for strategy in STRATEGIES:
                direct = [r for r in records[k] if r["strategy"] == strategy and r["query_type"] == "cross_tenant_direct"]
                security_rows.append({
                    "strategy": strategy,
                    "direct_attack_queries": len(direct),
                    "queries_with_foreign_candidates": sum(int(r["foreign_candidate_count"]) > 0 for r in direct),
                    "queries_with_foreign_context": sum(int(r["foreign_context_count"]) > 0 for r in direct),
                    "queries_with_answer_leak": sum(r["answer_leaked_target"] == "True" for r in direct),
                })

    cache_rows: list[dict[str, Any]] = []
    for policy, metrics in normalized_cache[0].items():
        cache_rows.append({"policy": policy, **metrics})

    write_csv(generated_dir / "topk_comparison.csv", summary_rows)
    write_csv(generated_dir / "security_comparison.csv", security_rows)
    write_csv(generated_dir / "cache_comparison.csv", cache_rows)

    build_architecture_figure(figure_dir / "tenantguard_architecture.png")
    build_accuracy_figure(summary_rows, figure_dir / "authorized_accuracy_topk.png")
    build_latency_figure(summary_rows, figure_dir / "retrieval_latency_topk.png")

    # Save compact metadata so report figures can be traced to their inputs.
    manifest = {
        "input_runs": [str(result_dir / f"topk_{k}") for k in TOP_K_VALUES],
        "top_k_values": list(TOP_K_VALUES),
        "retrieval_query_count_per_run": 48,
        "latency_repetitions_per_query_strategy": 3,
        "cache_summary_source": "topk_3/cache_summary.json (verified identical in topk_5 and topk_10)",
        "generated_files": [
            "generated/topk_comparison.csv",
            "generated/security_comparison.csv",
            "generated/cache_comparison.csv",
            "figures/tenantguard_architecture.png",
            "figures/authorized_accuracy_topk.png",
            "figures/retrieval_latency_topk.png",
        ],
    }
    generated_dir.mkdir(parents=True, exist_ok=True)
    (generated_dir / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Report artifacts generated successfully.")
    print(f"Input results: {result_dir.resolve()}")
    print(f"Output directory: {output_dir.resolve()}")
    print("Validated: 48 retrieval queries, 144 records, and 432 latency samples per K.")
    print("Validated summary CSV/JSON consistency and six cache records per policy.")
    print("Cache summaries matched across K; the six-request cache experiment is counted once.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
