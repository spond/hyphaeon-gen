# Zenodo Replication Package — *Reviving Phylogenetic Likelihoods to Beat Large Brute-Force Protein Models*

**Authors:** Sergei L. Kosakovsky Pond, Steven Weaver, and Simon D. W. Frost  
**Correspondence:** `spond@temple.edu`  
**Source Repository:** <https://github.com/spond/hyphaeon-gen>  
**Browser Workbench:** <https://spond.github.io/hyphaeon-gen/>  
**Pretrained Weights Mirror:** <https://huggingface.co/sergeilkp/hyphaeon-gen>  
**Zenodo DOI:** <https://doi.org/10.5281/zenodo.25498335>  
**Licenses:** Source code & browser engine under PolyForm Noncommercial License 1.0.0 (`LICENSE`); trained checkpoints, benchmark datasets, figures, and manuscript text under `CC-BY-NC-4.0` (`LICENSE-WEIGHTS`).

---

## 1. Archive Structure

```text
hyphaeon-gen-zenodo-v1.0.1/
├── .zenodo.json                          # Zenodo deposit metadata
├── CITATION.cff                          # Machine-readable citation metadata
├── LICENSE / LICENSE-WEIGHTS             # Dual non-commercial licenses
├── README.md / AGENT.md                  # Package overview & agentic testing playbook
├── pyproject.toml / MANIFEST.in          # Python package configuration
├── src/hyphaeon_gen/                     # Core HyphAeon-Gen library & CLI
├── tests/                                # 72 unit, parity, Rung-6, & paper-contract tests
├── checkpoints/
│   └── hyphaeon_gen_v4_sparsej.pt        # Promoted 1.37M-parameter checkpoint (SHA-256 verified)
├── examples/
│   ├── tpk1/                             # Bundled TPK1 (64 mammals) FASTA, Newick, K=4 cache, JSON
│   └── foxp3/                            # Bundled FOXP3 (64 mammals) FASTA, Newick, K=4 cache, JSON
├── paper/
│   ├── main.tex / main.pdf               # Manuscript source & compiled PDF
│   ├── supplement.tex / supplement.pdf   # Supplementary Information source & compiled PDF
│   ├── refs.bib                          # BibTeX references
│   ├── data/                             # Strict RFC-8259 JSON summaries & TOGA split manifest
│   ├── figures/                          # 12 Type-42 TrueType vector PDF & PNG figures
│   ├── scripts/                          # Benchmark audits & paper figure generators
│   └── provenance_scripts/               # Stage-A/B training & cross-kingdom scripts
├── experiments/generative_fidelity/      # Longitudinal trajectory, EvoDiff & Rung 6 audits
├── wasm/ & docs/                         # Rust WASM (SQUINT + BUSHWHACKER) & zero-server web app
├── scripts/
│   ├── reproduce_all_figures.py          # Unified deterministic 12-figure & LaTeX driver
│   ├── build_zenodo_package.py           # Checksums, prompt sanitization, & tarball builder
│   ├── upload_to_zenodo.py               # Official Zenodo API draft uploader
│   ├── export_browser_weights_and_onnx.py
│   └── verify_webapp_playwright.py
└── zenodo/
    ├── README_ZENODO.md                  # This replication manual
    ├── DATA_PROVENANCE.md                # Full claim-to-script & accession ledger
    ├── AGENT_PROMPTS_AND_WORKFLOW.md     # Prompt governance & BARS Rounds 1-4 audit log
    ├── REPRODUCE.sh                      # One-command verification script (--from-results / --with-smoke)
    ├── MANIFEST.sha256                   # Cryptographic SHA-256 inventory of every file
    ├── PACKAGE_SUMMARY.json              # Machine-readable file count & size telemetry
    └── prompts/                          # Bundled prompts, style linter, & BARS reviews
```

---

## 2. Software Requirements

### Modes A & B (Checksum, Tests, Provenance, Figures, PDFs & `TPK1` Smoke Test)
- **Python `>= 3.9`** with `numpy`, `scipy`, `torch >= 2.0`, `matplotlib`, `pytest` (`pip install -e ".[test]"` or activate an existing environment and run `PYTHONPATH=src`).
- **LaTeX (optional, for PDF recompilation):** `pdflatex` + `bibtex` (`TeX Live 2020+` with `lmodern`, `microtype`, `booktabs`, `natbib`, `hyperref`).
- **Rust + `cargo` (optional, under `--with-smoke`):** Builds and tests `wasm/` (`rustc 1.99+` with `isolate_lowest_one` stabilized, offline only if Cargo cache is populated; `docs/pkg/` contains the prebuilt WebAssembly bundle).

---

## 3. Clean-Room Verification & Reproduction

### Mode A: Verify Checksums, Suite, Provenance & All 12 Manuscript Figures (`< 3 min`)

```bash
bash zenodo/REPRODUCE.sh --from-results
```

This runs:
1. Cryptographic **SHA-256 verification** of every archived file against `zenodo/MANIFEST.sha256`.
2. **All 72 automated tests** (`pytest -q`), checking primitives, tree compilation, golden parity, `Rung 6` CpG/RSCU, and manuscript statistical contract invariants.
3. **Locked mathematical & supplementary provenance checks** (`paper/scripts/verify_supplementary_provenance.py` runs unconditionally; `paper/scripts/verify_locked_v4_primitives.py` also runs when legacy v3 training checkpoints are present).
4. **All 12 manuscript & supplement vector PDF/PNG figures** (`scripts/reproduce_all_figures.py` + optional `pdflatex` compilation).
5. **Deterministic manuscript prose lint check** (`zenodo/prompts/03_lint_manuscript_style.py`).

### Mode B: Add Live `TPK1` End-to-End Inference (`--with-smoke`)

```bash
bash zenodo/REPRODUCE.sh --with-smoke
```

Adds `hyphaeon-gen smoke-test --device cpu` using bundled `checkpoints/hyphaeon_gen_v4_sparsej.pt` and `examples/tpk1/` (`Rung 0 → Rung 4`, detailed-balance residual `< 1e-12`, Hobolth–Stone bridge diagnostic, and `D54A:R76A` epistasis check) plus `wasm/` Rust `cargo test --release`.

### Mode C: Rebuilding This Zenodo Tarball & Staging a Draft Deposit

```bash
python3 scripts/build_zenodo_package.py --tar
# Creates dist/hyphaeon-gen-zenodo-v1.0.1.tar.gz (+ .sha256)

# Optional: upload unpublished draft with reserved DOI (token only from env var)
ZENODO_TOKEN=... python3 scripts/upload_to_zenodo.py --sandbox
```
