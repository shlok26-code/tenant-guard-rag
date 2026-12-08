#!/usr/bin/env python3
"""Generate the TenantGuard-RAG architecture figure used in the report.

Run from the repository root:
    python scripts/generate_architecture_figure.py

By default, the figure is written to:
    reports/figures/tenantguard_architecture.png

This script only generates the architecture diagram. It does not run the
benchmark or modify any experiment records, tables, or other report figures.
"""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
except ImportError as exc:  # pragma: no cover - user-facing dependency message
    raise SystemExit(
        "This figure-generation script requires matplotlib. Install it with: "
        "python -m pip install matplotlib"
    ) from exc


def build_architecture_figure(path: Path) -> None:
    """Draw the shared index, alternative retrieval policies and separate cache test.

    The three retrieval-policy boxes are alternatives over the same Chroma
    collection. Their outputs converge on the same deterministic extractive
    answer composer. The cache comparison is shown separately because it is a
    separate experiment, not a stage in the normal retrieval path.
    """
    fig, ax = plt.subplots(figsize=(3.30, 4.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 125)
    ax.axis("off")

    edge = "#344054"
    fill = "#F7F8FA"
    text = "#20252B"

    def rounded_box(
        x: float,
        y: float,
        w: float,
        h: float,
        heading: str,
        lines: list[str],
        *,
        body_size: float = 4.9,
        heading_size: float = 5.8,
        linestyle: str = "solid",
        facecolor: str = fill,
        linewidth: float = 0.75,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.45,rounding_size=1.1",
            facecolor=facecolor,
            edgecolor=edge,
            linewidth=linewidth,
            linestyle=linestyle,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h - 2.0,
            heading,
            ha="center",
            va="top",
            fontsize=heading_size,
            weight="bold",
            color=text,
        )
        ax.text(
            x + w / 2,
            y + h / 2 - 1.0,
            "\n".join(lines),
            ha="center",
            va="center",
            fontsize=body_size,
            linespacing=1.08,
            color=text,
        )

    def arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str = edge,
        lw: float = 0.75,
    ) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": lw,
                "color": color,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )

    # Request identity is resolved by the application before the vector query.
    rounded_box(
        8,
        106,
        84,
        10,
        "REQUEST",
        ["Question + tenant principal resolved by the application"],
        body_size=5.0,
        heading_size=5.9,
    )
    arrow(50, 106, 50, 102)

    # All three policies operate over the same indexed collection.
    rounded_box(
        8,
        89,
        84,
        13,
        "SHARED CHROMA COLLECTION",
        [
            "Same 30-chunk index queried by each policy.",
            "Metadata: tenant_id and document_id.",
        ],
        body_size=4.75,
        heading_size=5.9,
    )

    # Branch from the shared collection into three alternative retrieval paths.
    arrow(50, 89, 50, 85)
    ax.plot([50, 4.5], [85, 85], color=edge, linewidth=0.75)
    ax.plot([4.5, 4.5], [85, 46], color=edge, linewidth=0.75)

    strategies = [
        (
            72,
            "1  UNRESTRICTED RETRIEVAL",
            [
                "Global top-K search; no tenant filter.",
                "Foreign chunks may reach answer context.",
            ],
        ),
        (
            56,
            "2  POST-RETRIEVAL FILTERING",
            [
                "Global top-K, then application-side tenant check.",
                "Foreign candidates are returned before filtering.",
            ],
        ),
        (
            40,
            "3  PRE-RETRIEVAL AUTHORIZATION",
            [
                "Chroma query uses where tenant_id = principal.",
                "Application re-checks tenant before generation.",
            ],
        ),
    ]

    for y, heading, lines in strategies:
        center_y = y + 6.0
        arrow(4.5, center_y, 8, center_y)
        rounded_box(
            8,
            y,
            84,
            12,
            heading,
            lines,
            body_size=4.65,
            heading_size=5.6,
        )
        arrow(92, center_y, 96, center_y)

    # The alternative retrieval paths converge on the same answer composer.
    ax.plot([96, 96], [78, 28.5], color=edge, linewidth=0.75)
    arrow(96, 28.5, 92, 28.5)
    rounded_box(
        8,
        23,
        84,
        11,
        "DETERMINISTIC EXTRACTIVE COMPOSER",
        ["Uses generation context; attaches source document and tenant."],
        body_size=4.9,
        heading_size=5.7,
    )

    # Cache key comparison is intentionally separate from the retrieval flow.
    rounded_box(
        8,
        3,
        84,
        16,
        "SEPARATE RESPONSE-CACHE EXPERIMENT",
        [
            "Query-only key: normalized question text",
            "Tenant-scoped key: tenant_id + normalized question",
            "Six requests per policy; evaluated separately",
        ],
        body_size=4.75,
        heading_size=5.5,
        linestyle="dashed",
        facecolor="#FBFBFC",
        linewidth=0.8,
    )

    ax.set_title("TenantGuard-RAG system flow", fontsize=7.8, weight="bold", pad=2)
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.02, top=0.93)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=400, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/figures/tenantguard_architecture.png"),
        help="Output PNG path (default: reports/figures/tenantguard_architecture.png).",
    )
    args = parser.parse_args()

    build_architecture_figure(args.output)
    print("TenantGuard-RAG architecture figure generated successfully.")
    print(f"Output: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
