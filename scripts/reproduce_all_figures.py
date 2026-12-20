#!/usr/bin/env python3
"""Unified deterministic figure reproduction driver for HyphAeon-Gen.

Executes all 12 manuscript and supplement figure generators directly from bundled
data ledgers in `paper/data/` and `experiments/generative_fidelity/data/`, verifies
every resulting vector PDF and raster PNG, syncs supplementary figures into
`paper/figures/`, and optionally compiles `paper/main.pdf` and `paper/supplement.pdf`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"
PAPER_SCRIPTS = PAPER_DIR / "scripts"
PAPER_FIGS = PAPER_DIR / "figures"
EXP_GF = REPO_ROOT / "experiments" / "generative_fidelity"
EXP_SCRIPTS = EXP_GF / "scripts"
EXP_FIGS = EXP_GF / "figures"

PAPER_FIGURE_JOBS: List[Tuple[str, str]] = [
    ("make_fig0_conceptual_framework.py", "fig0_conceptual_framework.pdf"),
    ("make_fig_tpk1_fitness_costs.py", "fig_tpk1_fitness_costs.pdf"),
    ("make_fig_tpk1_evaluation_tests.py", "fig_tpk1_evaluation_tests.pdf"),
    ("make_fig1_hierarchy.py", "fig1_model_hierarchy.pdf"),
    ("make_fig_rung3_rung4_schematic.py", "fig_rung3_rung4_schematic.pdf"),
    ("make_fig_mechanistic_anatomy.py", "fig_mechanistic_anatomy.pdf"),
    ("make_fig2_corpus_sim.py", "fig2_corpus_physics_sim.pdf"),
    ("make_fig3_variants.py", "fig3_variants_clinvar_dms.pdf"),
    ("make_fig_proteingym_multimutant.py", "fig_proteingym_multimutant.pdf"),
    ("make_fig_fixation_law.py", "fig_fixation_law.pdf"),
]

EXP_FIGURE_JOBS: List[Tuple[str, List[Tuple[str, str]]]] = [
    (
        "plot_structural_deterioration.py",
        [
            ("fig1_branch_length_deterioration.pdf", "fig_s_branch_deterioration.pdf"),
            ("fig1_branch_length_deterioration.png", "fig_s_branch_deterioration.png"),
        ],
    ),
    (
        "plot_sequence_naturalness.py",
        [
            ("fig6_hyphaeon_vs_evodiff_matched_divergence.pdf", "fig_s_evodiff_matched_div.pdf"),
            ("fig6_hyphaeon_vs_evodiff_matched_divergence.png", "fig_s_evodiff_matched_div.png"),
        ],
    ),
]

EXPECTED_PAPER_PDFS = [
    "fig0_conceptual_framework.pdf",
    "fig_tpk1_fitness_costs.pdf",
    "fig_tpk1_evaluation_tests.pdf",
    "fig1_model_hierarchy.pdf",
    "fig_rung3_rung4_schematic.pdf",
    "fig_mechanistic_anatomy.pdf",
    "fig2_corpus_physics_sim.pdf",
    "fig3_variants_clinvar_dms.pdf",
    "fig_proteingym_multimutant.pdf",
    "fig_fixation_law.pdf",
    "fig_s_branch_deterioration.pdf",
    "fig_s_evodiff_matched_div.pdf",
]


def run_step(cmd: List[str], cwd: Path, env: dict) -> None:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    print(f"  [OK {dt:5.2f}s] {' '.join(cmd)}")


def compile_latex_doc(tex_name: str) -> None:
    env = os.environ.copy()
    stem = tex_name.replace(".tex", "")
    for idx, cmd in enumerate(
        [
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name],
            ["bibtex", stem],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name],
        ]
    ):
        res = subprocess.run(cmd, cwd=str(PAPER_DIR), env=env, capture_output=True, text=True)
        if res.returncode != 0 and idx != 1:
            print(res.stdout[-2000:])
            print(res.stderr[-2000:], file=sys.stderr)
            raise RuntimeError(f"LaTeX failed on {' '.join(cmd)}")
    pdf_p = PAPER_DIR / f"{stem}.pdf"
    if not pdf_p.exists() or pdf_p.stat().st_size < 10_000:
        raise RuntimeError(f"Compiled PDF missing or empty: {pdf_p}")
    print(f"  [PDF OK] {pdf_p.name} ({pdf_p.stat().st_size / 1024:.1f} KB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce all manuscript and supplement figures for HyphAeon-Gen.")
    ap.add_argument("--compile-latex", action="store_true", help="Also recompile paper/main.pdf and paper/supplement.pdf")
    args = ap.parse_args()

    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    EXP_FIGS.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if not shutil.which("pdflatex") and Path("/Library/TeX/texbin/pdflatex").is_file():
        tex_bin = "/Library/TeX/texbin"
        cur_path = env.get("PATH", "")
        env["PATH"] = f"{tex_bin}:{cur_path}" if cur_path else tex_bin
        os.environ["PATH"] = env["PATH"]
    env["MPLBACKEND"] = "Agg"
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    py = sys.executable

    print("[1/3] Generating primary & S1 figures (paper/scripts/)...")
    for script_name, out_pdf in PAPER_FIGURE_JOBS:
        run_step([py, str(PAPER_SCRIPTS / script_name)], REPO_ROOT, env)
        out_p = PAPER_FIGS / out_pdf
        if not out_p.exists() or out_p.stat().st_size == 0:
            raise RuntimeError(f"Missing expected output figure: {out_p}")

    print("[2/3] Generating generative-fidelity & evolutionary trajectory figures (S2, S3)...")
    for script_name, sync_pairs in EXP_FIGURE_JOBS:
        run_step([py, str(EXP_SCRIPTS / script_name)], REPO_ROOT, env)
        for src_name, dst_name in sync_pairs:
            src_p = EXP_FIGS / src_name
            dst_p = PAPER_FIGS / dst_name
            if not src_p.exists() or src_p.stat().st_size == 0:
                raise RuntimeError(f"Missing expected experiment figure: {src_p}")
            shutil.copy2(src_p, dst_p)

    missing = [f for f in EXPECTED_PAPER_PDFS if not (PAPER_FIGS / f).exists() or (PAPER_FIGS / f).stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing expected manuscript PDF figures: {missing}")
    print(f"[Verified] All {len(EXPECTED_PAPER_PDFS)} manuscript/supplement PDFs ready in {PAPER_FIGS}")

    if args.compile_latex:
        if not shutil.which("pdflatex"):
            raise RuntimeError("--compile-latex requested, but pdflatex was not found on PATH.")
        print("[3/3] Compiling paper/main.pdf and paper/supplement.pdf...")
        compile_latex_doc("main.tex")
        compile_latex_doc("supplement.tex")
    else:
        print("[3/3] Skipped LaTeX compilation (pass --compile-latex to recompile PDFs).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
