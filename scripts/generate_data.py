"""Command-line entry point for generating TenantGuard-RAG synthetic data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from tenantguard.data_generator import write_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Deterministic dataset seed (default: 42).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "generated",
        help="Directory for generated JSON files.",
    )
    args = parser.parse_args()

    try:
        manifest = write_dataset(args.output_dir, seed=args.seed)
    except (OSError, ValueError) as exc:
        print(f"ERROR: Dataset generation failed: {exc}", file=sys.stderr)
        return 1

    print("TenantGuard-RAG synthetic dataset generated successfully.\n")
    print(json.dumps(manifest, indent=2))
    print(f"\nOutput directory: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
