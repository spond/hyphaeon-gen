#!/usr/bin/env bash
# ==============================================================================
# Clean-Room Verification & Reproduction Runner for the HyphAeon-Gen Zenodo Package
#
# Usage:
#   bash zenodo/REPRODUCE.sh --from-results  # Checksums, tests, provenance, figures & PDFs
#   bash zenodo/REPRODUCE.sh --with-smoke    # Also executes live TPK1 smoke-test + WASM tests
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MODE="${1:---from-results}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export MPLBACKEND="Agg"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

if [[ -d "${HOME}/.cargo/bin" ]]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi
if [[ -d "/Library/TeX/texbin" ]] && [[ ":${PATH}:" != *":/Library/TeX/texbin:"* ]]; then
  export PATH="/Library/TeX/texbin:${PATH}"
fi

echo "======================================================================"
echo "HyphAeon-Gen Zenodo Replication Pipeline (${MODE})"
echo "Workspace: ${ROOT_DIR}"
echo "======================================================================"

echo "[1/6] Verifying cryptographic SHA-256 manifest (zenodo/MANIFEST.sha256)..."
"${PYTHON_BIN}" - <<'PY'
import hashlib
from pathlib import Path

root = Path(".")
manifest = root / "zenodo" / "MANIFEST.sha256"
lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
checked = 0
for ln in lines:
    digest, rel = ln.split(None, 1)
    fp = root / rel
    if not fp.is_file():
        raise SystemExit(f"MISSING FILE: {rel}")
    h = hashlib.sha256()
    with fp.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    actual = h.hexdigest()
    if actual != digest:
        raise SystemExit(f"CHECKSUM MISMATCH on {rel}: expected {digest}, got {actual}")
    checked += 1
print(f"  Verified {checked} files against SHA-256 manifest.")
PY

echo "[2/6] Running core Python unit, parity, Rung-6, and paper-contract test suite..."
"${PYTHON_BIN}" -m pytest -q

echo "[3/6] Running mathematical primitives & supplementary provenance verification..."
"${PYTHON_BIN}" paper/scripts/verify_supplementary_provenance.py
if [[ -f "checkpoints/hyphaeon_gen_mg94_site_best.pt" ]]; then
  "${PYTHON_BIN}" paper/scripts/verify_locked_v4_primitives.py
else
  echo "  (Skipping archival v3->v4 training comparison verify_locked_v4_primitives.py; legacy v3 checkpoint not bundled)"
fi

echo "[4/6] Regenerating all 12 manuscript & supplement figures..."
if command -v pdflatex >/dev/null 2>&1; then
  "${PYTHON_BIN}" scripts/reproduce_all_figures.py --compile-latex
else
  echo "  (pdflatex not found; generating vector PDF/PNG figures only)"
  "${PYTHON_BIN}" scripts/reproduce_all_figures.py
fi

if [[ -f "zenodo/prompts/03_lint_manuscript_style.py" ]]; then
  echo "[5/6] Checking deterministic manuscript style rules..."
  "${PYTHON_BIN}" zenodo/prompts/03_lint_manuscript_style.py --abstract-only paper/main.tex
  "${PYTHON_BIN}" zenodo/prompts/03_lint_manuscript_style.py paper/main.tex
fi

if [[ "${MODE}" == "--with-smoke" ]]; then
  echo "[6/6] Running live end-to-end TPK1 smoke test & Rust WASM release tests..."
  "${PYTHON_BIN}" -m hyphaeon_gen.cli smoke-test --device cpu
  if command -v cargo >/dev/null 2>&1 && [[ -f "wasm/Cargo.toml" ]]; then
    (cd wasm && cargo test --release)
  else
    echo "  (cargo not found; skipping Rust WASM tests)"
  fi
else
  echo "[6/6] Skipping live smoke-test & Rust build (--from-results mode; pass --with-smoke to enable)."
fi

echo "======================================================================"
echo "Zenodo clean-room reproduction complete (${MODE})."
echo "  Verified Figures : paper/figures/*.pdf"
echo "  Compiled PDFs    : paper/main.pdf, paper/supplement.pdf"
echo "======================================================================"
