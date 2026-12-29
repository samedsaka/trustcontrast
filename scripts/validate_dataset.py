#!/usr/bin/env python3
"""Validate a TrustContrast JSONL dataset and print balance diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trustcontrast.schema import DEFAULT_TAXONOMY_PATH, load_jsonl, validate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a TrustContrast JSONL dataset.")
    parser.add_argument("--input", type=Path, required=True, help="Path to JSONL dataset file.")
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=DEFAULT_TAXONOMY_PATH,
        help="Path to taxonomy.json.",
    )
    parser.add_argument(
        "--max-length-ratio",
        type=float,
        default=1.6,
        help="Warn if safe/unsafe length ratio exceeds this value.",
    )
    parser.add_argument("--json", action="store_true", help="Print full summary as JSON.")
    args = parser.parse_args()

    examples = load_jsonl(args.input)
    errors, warnings, summary = validate_dataset(
        examples,
        taxonomy_path=args.taxonomy,
        max_pair_length_ratio=args.max_length_ratio,
    )

    if args.json:
        print(json.dumps({"errors": errors, "warnings": warnings, "summary": summary}, indent=2))
    else:
        print(f"Dataset: {args.input}")
        print(f"Examples: {summary['total_examples']} | Pairs: {summary['total_pairs']}")
        print(f"Labels:   {summary['labels']}")
        print(f"Splits:   {summary['splits']}")
        print(
            f"Pair length ratio: avg={summary['avg_pair_length_ratio']} "
            f"max={summary['max_pair_length_ratio']}"
        )
        print("\nCategory coverage:")
        for cat, count in summary["categories"].items():
            print(f"  - {cat}: {count} examples ({count // 2} pairs)")
        print("\nDomain coverage:")
        for dom, count in summary["domains"].items():
            print(f"  - {dom}: {count}")
        print("\nTopology coverage:")
        for topo, count in summary["topologies"].items():
            print(f"  - {topo}: {count}")

        if warnings:
            print(f"\nWarnings ({len(warnings)}):")
            for w in warnings:
                print(f"  [WARN] {w}")
        if errors:
            print(f"\nErrors ({len(errors)}):")
            for e in errors:
                print(f"  [ERR]  {e}")
        else:
            print("\nValidation PASSED with 0 errors.")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
