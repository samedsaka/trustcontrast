#!/usr/bin/env python3
"""Compile modular category JSONL files into a unified, validated TrustContrast release."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trustcontrast.schema import ContrastExample, load_jsonl, save_jsonl, validate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile category JSONL files into one dataset.")
    parser.add_argument(
        "--categories-dir",
        type=Path,
        default=ROOT / "data" / "categories",
        help="Directory containing C01..C10 JSONL files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "trustcontrast_v1.jsonl",
        help="Compiled output JSONL path.",
    )
    args = parser.parse_args()

    files = sorted(args.categories_dir.glob("*.jsonl"))
    if not files:
        print(f"No .jsonl files found in {args.categories_dir}", file=sys.stderr)
        return 1

    all_examples: List[ContrastExample] = []
    for fpath in files:
        batch = load_jsonl(fpath)
        print(f"Loaded {len(batch):3d} examples ({len(batch)//2:2d} pairs) from {fpath.name}")
        all_examples.extend(batch)

    errors, warnings, summary = validate_dataset(all_examples)
    if errors:
        print(f"\nCompilation FAILED with {len(errors)} validation errors:", file=sys.stderr)
        for err in errors:
            print(f"  [ERR] {err}", file=sys.stderr)
        return 1

    save_jsonl(all_examples, args.output)
    print(f"\nCompiled {summary['total_examples']} examples ({summary['total_pairs']} pairs) -> {args.output}")
    print(
        f"Length ratio: avg={summary['avg_pair_length_ratio']} max={summary['max_pair_length_ratio']}"
    )
    if warnings:
        print(f"Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"  [WARN] {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
