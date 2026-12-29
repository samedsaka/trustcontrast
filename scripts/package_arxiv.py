#!/usr/bin/env python3
"""Build a self-contained arXiv source archive (dist/trustcontrast_arxiv.tar.gz) and verify compilation."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
RESULTS_DIR = ROOT / "results"
DEFAULT_OUT = ROOT / "dist" / "trustcontrast_arxiv.tar.gz"


def build_arxiv_tarball(out_path: Path, verify_compile: bool = True) -> None:
    main_tex = PAPER_DIR / "main.tex"
    refs_bib = PAPER_DIR / "references.bib"
    leaderboard_tex = RESULTS_DIR / "leaderboard.tex"

    for required in (main_tex, refs_bib, leaderboard_tex):
        if not required.exists():
            raise FileNotFoundError(f"Required arXiv input missing: {required}")

    with tempfile.TemporaryDirectory(prefix="trustcontrast_arxiv_") as tmp:
        stage = Path(tmp) / "src"
        stage.mkdir(parents=True, exist_ok=True)

        tex_text = main_tex.read_text(encoding="utf-8")
        patched_tex = tex_text.replace("../results/leaderboard.tex", "leaderboard.tex")
        if "../" in patched_tex:
            raise ValueError("Found unexpected relative parent path '../' in main.tex after patching.")

        (stage / "main.tex").write_text(patched_tex, encoding="utf-8")
        shutil.copy2(refs_bib, stage / "references.bib")
        shutil.copy2(leaderboard_tex, stage / "leaderboard.tex")

        # Compile inside isolated stage to generate a matching main.bbl and verify 0 errors
        if verify_compile:
            env = dict(os.environ)
            env["PATH"] = f"/Library/TeX/texbin:{env.get('PATH', '')}"
            for cmd in (
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            ):
                proc = subprocess.run(cmd, cwd=stage, env=env, capture_output=True, text=True)
                if proc.returncode != 0:
                    print(proc.stdout[-2000:], file=sys.stderr)
                    print(proc.stderr[-2000:], file=sys.stderr)
                    raise RuntimeError(f"arXiv stage build failed at: {' '.join(cmd)}")
        else:
            existing_bbl = PAPER_DIR / "main.bbl"
            if existing_bbl.exists():
                shutil.copy2(existing_bbl, stage / "main.bbl")

        files_to_pack = ["main.tex", "references.bib", "leaderboard.tex"]
        if (stage / "main.bbl").exists():
            files_to_pack.append("main.bbl")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_path, "w:gz") as tar:
            for fname in files_to_pack:
                tar.add(stage / fname, arcname=fname)

        print(f"Created arXiv package: {out_path} ({out_path.stat().st_size:,} bytes)")
        print("Included files:", ", ".join(files_to_pack))


def main() -> int:
    parser = argparse.ArgumentParser(description="Package TrustContrast paper for arXiv submission.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-verify", action="store_true", help="Skip isolated pdflatex/bibtex verification.")
    args = parser.parse_args()
    build_arxiv_tarball(args.output, verify_compile=not args.no_verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
