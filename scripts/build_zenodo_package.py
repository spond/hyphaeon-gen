#!/usr/bin/env python3
"""Assemble, sanitize, checksum, and package the HyphAeon-Gen Zenodo Replication Package (v1.0.2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]
ZENODO_DIR = ROOT / "zenodo"
PROMPTS_OUT = ZENODO_DIR / "prompts"
DIST_DIR = ROOT / "dist"
ARCHIVE_NAME = "hyphaeon-gen-zenodo-v1.0.2"

_HOME = Path.home()
_PROMPT_ROOT = Path(os.environ.get("HYPHAEON_PROMPTS_DIR", str(_HOME / "Dropbox" / "PROMPTS")))
_REVIEWS_ROOT = Path(
    os.environ.get("HYPHAEON_REVIEWS_DIR", str(_HOME / "Projects" / "lit-estimation" / "reviews_anon"))
)
_PAPER_ROOT = Path(os.environ.get("HYPHAEON_PAPER_MIRROR_DIR", str(ROOT.parent / "hyphaeon_gen_paper")))

EXTERNAL_PROMPTS = [
    (_PROMPT_ROOT / "nature_figure_aesthetic_prompt.md", "01_figure_aesthetic_specification.md"),
    (_PROMPT_ROOT / "nature_biology_first_revision_prompt.md", "02_prose_revision_specification.md"),
    (_PROMPT_ROOT / "lint_manuscript_style.py", "03_lint_manuscript_style.py"),
    (_PROMPT_ROOT / "clear_compelling_paper_writing_prompt.md", "04_clear_compelling_paper_writing_prompt.md"),
    (_PROMPT_ROOT / "narrative_revision_guide.md", "05_narrative_revision_guide.md"),
    (_PROMPT_ROOT / "informatics_workbench_ui_ux_prompt.md", "06_informatics_workbench_ui_ux_prompt.md"),
    (ROOT / "paper" / "STYLE_SPEC.md", "07_manuscript_style_contract.md"),
    (_REVIEWS_ROOT / "ADHOC_HYPHAEON_GEN.md", "08_adversarial_review_round1.md"),
    (_REVIEWS_ROOT / "ADHOC_HYPHAEON_GEN_V2.md", "09_adversarial_review_round2.md"),
    (_PAPER_ROOT / "BARS_review.md", "10_adversarial_review_round3.md"),
    (_PROMPT_ROOT / "rules" / "academic_norms_audit.md", "11_academic_norms_audit.md"),
    (_PROMPT_ROOT / "rules" / "reference_validation.md", "12_reference_validation.md"),
]

TOP_FILES = [
    "README.md",
    "AGENT.md",
    "CITATION.cff",
    "LICENSE",
    "LICENSE-WEIGHTS",
    "MANIFEST.in",
    "pyproject.toml",
]

TOP_DIRS = [
    "zenodo",
    "src",
    "tests",
    "scripts",
    "checkpoints",
    "examples/tpk1",
    "examples/foxp3",
    "experiments/generative_fidelity",
    "paper",
    "wasm",
    "docs",
]

EXCLUDE_DIR_NAMES: Set[str] = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "target",
    "runs",
    "test_out",
    "build",
    "hiv1_rt_tutorial",
    "epistasis_scaling_bloom",
}

EXCLUDE_EXTS: Set[str] = {
    ".aux",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".log",
    ".out",
    ".pyc",
    ".pyo",
    ".synctex.gz",
    ".toc",
    ".tmp",
}

EXCLUDE_FILENAMES: Set[str] = {
    ".DS_Store",
}

HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{20,}")
USER_PATH_RE = re.compile(r"/" + r"Users/sergei\b")


def sanitize_prompt_text(txt: str) -> str:
    home_str = str(Path.home())
    for prefix, repl in (
        (f"{home_str}/Dropbox/PROMPTS/rules/", "zenodo/prompts/"),
        (f"{home_str}/Dropbox/PROMPTS/", "zenodo/prompts/"),
        (f"{home_str}/Projects/lit-estimation/reviews_anon/", "zenodo/prompts/"),
        (f"{home_str}/Projects/full-sequence/hyphaeon-gen/", ""),
        (f"{home_str}/Projects/full-sequence/hyphaeon-gen", "."),
        (f"{home_str}/Projects/full-sequence/hyphaeon_gen_paper/", "paper/"),
        (f"{home_str}/Projects/full-sequence/", ""),
        (f"{home_str}/", "~/"),
        ("/Users/" + "sergei/", "~/"),
    ):
        txt = txt.replace(prefix, repl)
    txt = txt.replace("DARREN:", "REVIEW_NOTE:")
    txt = txt.replace("[REDACTED FOR BLINDED REVIEW]", "Authors (anonymized review record)")
    txt = re.sub(r"\bBARS\b", "Adversarial Review", txt)
    txt = txt.replace("eval_steven_weaver_review_controls.json", "eval_methodology_sensitivity_controls.json")
    txt = txt.replace("proteingym69_steven_review_controls.json", "eval_methodology_sensitivity_controls.json")
    return txt


def stage_prompts() -> List[str]:
    PROMPTS_OUT.mkdir(parents=True, exist_ok=True)
    staged: List[str] = []
    for src, dst_name in EXTERNAL_PROMPTS:
        if not src.exists():
            continue
        dst = PROMPTS_OUT / dst_name
        raw = src.read_text(encoding="utf-8")
        dst.write_text(sanitize_prompt_text(raw), encoding="utf-8")
        os.chmod(dst, 0o755 if dst_name.endswith(".py") else 0o644)
        staged.append(dst_name)
    repro = ZENODO_DIR / "REPRODUCE.sh"
    if repro.exists():
        os.chmod(repro, 0o755)
    return staged


def collect_archival_files() -> List[str]:
    rel_paths: List[str] = []
    for rel in TOP_FILES:
        fp = ROOT / rel
        if fp.is_file():
            rel_paths.append(rel)

    for rel_dir in TOP_DIRS:
        base = ROOT / rel_dir
        if not base.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in EXCLUDE_DIR_NAMES and not d.endswith(".egg-info")
            )
            for fn in sorted(filenames):
                if fn in EXCLUDE_FILENAMES or fn.startswith(".hyphaeon_"):
                    continue
                if any(fn.endswith(ext) for ext in EXCLUDE_EXTS):
                    continue
                rp = os.path.relpath(os.path.join(dirpath, fn), ROOT)
                if rp in ("zenodo/MANIFEST.sha256", "zenodo/PACKAGE_SUMMARY.json", "zenodo/.zenodo.json", "zenodo/ZENODO_DOI.json"):
                    continue
                rel_paths.append(rp)
    return sorted(set(rel_paths))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def hygiene_scan(rel_paths: List[str]) -> None:
    text_exts = {".py", ".sh", ".md", ".tex", ".bib", ".js", ".html", ".css", ".rs", ".toml", ".cff", ".yml", ".yaml", ".txt"}
    skip_user_path = {"paper/data/tpk1/tpk1_mg94_rungs0_2.json"}
    for rp in rel_paths:
        fp = ROOT / rp
        suf = fp.suffix.lower()
        is_text = suf in text_exts or fp.name in ("AGENT.md", "LICENSE", "LICENSE-WEIGHTS")
        is_json = suf == ".json"
        if not (is_text or is_json):
            continue
        content = fp.read_text(encoding="utf-8", errors="replace")
        if HF_TOKEN_RE.search(content):
            raise RuntimeError(f"Secret hygiene violation: HF token pattern found in {rp}")
        if (is_text or is_json) and rp not in skip_user_path and USER_PATH_RE.search(content):
            raise RuntimeError(f"Portability hygiene violation: hardcoded user path found in {rp}")


def build_package(build_tar: bool = False) -> None:
    staged_prompts = stage_prompts()
    files = collect_archival_files()
    hygiene_scan(files)

    manifest_lines: List[str] = []
    by_category: Dict[str, Dict[str, int]] = {}
    total_bytes = 0
    for rp in files:
        fp = ROOT / rp
        sz = fp.stat().st_size
        # Normalize restrictive 0600 permissions inside data ledgers
        if (fp.stat().st_mode & 0o444) != 0o444:
            os.chmod(fp, 0o755 if os.access(fp, os.X_OK) else 0o644)
        total_bytes += sz
        cat = rp.split("/")[0]
        by_category.setdefault(cat, {"files": 0, "bytes": 0})
        by_category[cat]["files"] += 1
        by_category[cat]["bytes"] += sz
        manifest_lines.append(f"{sha256_file(fp)}  {rp}")

    manifest_path = ZENODO_DIR / "MANIFEST.sha256"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    summary: Dict[str, object] = {
        "package_title": "Replication Package for: Reviving Phylogenetic Likelihoods to Beat Large Brute-Force Protein Models",
        "version": "1.0.2",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_files": len(files),
        "total_bytes": total_bytes,
        "total_megabytes": round(total_bytes / (1024.0 * 1024.0), 2),
        "categories": {
            k: {"files": v["files"], "megabytes": round(v["bytes"] / (1024.0 * 1024.0), 2)}
            for k, v in sorted(by_category.items())
        },
        "prompts_bundled": staged_prompts,
    }
    summary_path = ZENODO_DIR / "PACKAGE_SUMMARY.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Staged Zenodo manifest: {len(files)} files ({summary['total_megabytes']} MB) -> {manifest_path}")

    if build_tar:
        DIST_DIR.mkdir(parents=True, exist_ok=True)
        tar_path = DIST_DIR / f"{ARCHIVE_NAME}.tar.gz"
        all_to_pack = files + [
            "zenodo/.zenodo.json",
            "zenodo/MANIFEST.sha256",
            "zenodo/PACKAGE_SUMMARY.json",
        ]
        with tarfile.open(tar_path, "w:gz") as tf:
            # Place .zenodo.json at archive root as expected by Zenodo
            tf.add(ZENODO_DIR / ".zenodo.json", arcname=f"{ARCHIVE_NAME}/.zenodo.json")
            for rp in all_to_pack:
                tf.add(ROOT / rp, arcname=f"{ARCHIVE_NAME}/{rp}")
        tar_mb = round(tar_path.stat().st_size / (1024.0 * 1024.0), 2)
        tar_sha = sha256_file(tar_path)
        sha_path = DIST_DIR / f"{ARCHIVE_NAME}.tar.gz.sha256"
        sha_path.write_text(f"{tar_sha}  {tar_path.name}\n", encoding="utf-8")
        summary["tarball_path"] = f"dist/{tar_path.name}"
        summary["tarball_megabytes"] = tar_mb
        summary["tarball_sha256"] = tar_sha
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Built Zenodo archive: {tar_path} ({tar_mb} MB, SHA-256: {tar_sha})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the checksummed Zenodo replication package.")
    ap.add_argument("--tar", action="store_true", help=f"Build compressed dist/{ARCHIVE_NAME}.tar.gz")
    args = ap.parse_args()
    build_package(build_tar=args.tar)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
