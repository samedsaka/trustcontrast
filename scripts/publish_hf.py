#!/usr/bin/env python3
"""Helper script to package (optional Parquet) and upload TrustContrast to Hugging Face Hub."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish hf_export/ to Hugging Face Hub.")
    parser.add_argument("--repo-id", type=str, required=True, help="e.g. username/TrustContrast")
    parser.add_argument("--export-dir", type=Path, default=ROOT / "hf_export")
    parser.add_argument("--private", action="store_true", help="Create a private HF dataset repo.")
    args = parser.parse_args()

    if not args.export_dir.exists():
        print(f"Export directory not found: {args.export_dir}. Run scripts/export_hf.py first.", file=sys.stderr)
        return 1

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print(
            "huggingface_hub is not installed. Install it via:\n"
            "  pip install huggingface_hub\n"
            "Then authenticate with `huggingface-cli login` and re-run this script.",
            file=sys.stderr,
        )
        return 1

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(args.export_dir),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Upload TrustContrast v2.0 (250 minimal-contrast pairs / 500 examples)",
    )
    print(f"Successfully published {args.export_dir} -> https://huggingface.co/datasets/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
