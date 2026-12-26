---
trigger: model_decision
description: Audit manuscripts, supplements, and companion repositories prior to preprint or journal submission for divergences between AI-agent engineering habits and academic research norms.
---

# Academic Research Norms & Agent-Parity Audit Directive
Authorial Standard: Dr. Sergei L. Kosakovsky Pond

AI coding and writing agents frequently satisfy prompt-local unit checks or benchmark criteria in ways that silently diverge from academic research standards. Every manuscript, supplement, and public code repository must pass this six-pillar audit before preprint posting, journal submission, or public release.

---

## 1. Six Divergence Axes to Audit

1. **No "Known-Bug-Left-in-Prod" / Ablation-Armor Workarounds:**
   - **Rule:** If an audit, ablation, or reviewer control exposes a mathematical, statistical, or implementation bug in a core shipped operator (e.g., degenerate tree-weight collapse, wrong normalization, sign/indexing error, broken fallback), fix the shipped code, retrain or rerun affected artifacts, and report the corrected system.
   - **Violation:** Leaving the defective implementation or checkpoint in production and adding a supplementary table or sensitivity check arguing that the defect "barely changes headline numbers."

2. **Exact Manuscript–Code–Checkpoint–Artifact Parity:**
   - **Rule:** Every equation, hyperparameter, ridge/regularization constant, train/val/test split count, parameter count, edge-case fallback, and reported metric in `main.tex` and `supplement.tex` must match the executed `src/` code, CLI defaults, exported checkpoints/browser packs, and `paper/data/*.json` files.
   - **Violation:** Prose describing idealized math while `src/` implements a different heuristic, stale metrics from superseded runs, or undocumented silent code branches.

3. **100% Co-Author, Initial, Suffix & Consortium Bibliographic Fidelity:**
   - **Rule:** Never synthesize BibTeX/bibitem entries from memory or validate only `first_author + DOI`. Every co-author surname, given-name initial, suffix (`Jr.`, `II`, `III`, `IV`), and institutional/consortium author (`{Zoonomia Consortium}`, etc.) must match official CrossRef, PubMed/PMC, or arXiv metadata verified by `validate_references.py --strict`.
   - **Violation:** Dropped middle/senior authors, altered initials, missing suffixes, or omitted consortium attributions.

4. **Zero Agentic Harness & Provenance Residue ("Repo/Supplement Slop"):**
   - **Rule:** Manuscripts, supplements, figure labels, and public docs must read strictly as archival scholarly communication.
   - **Violation:** Leaking machine-local paths (`/Users/...`, `/home/...`), cluster hostnames (`*.local`, `silverback`, compute-node names), internal agent orchestration names (`bars_v2`, `round1_controls`, `v4_locked`, `overnight`, collaborator names in script filenames), RLHF/harness jargon (*"zero-lookahead certified"*, *"gate passed"*, *"locked contract"*), draft markers (`TODO`, `FIXME`, `[REDACTED`, `[SLKP`), or leftover `.gemini` paths.

5. **Split Discipline, Symmetric Baselines & Honest Negative Results:**
   - **Rule:** Development/holdout calibration boundaries must be enforced and traceable in executable code (not merely asserted in prose); baseline methods must run under symmetric budgets and preprocessing; and components that show null or negative lift in specific regimes must be framed transparently without hedging or euphemisms.

6. **Publication Governance & Archival Integrity:**
   - **Rule:** Verify target-venue AI-assistance disclosures, confirm all public Data/Code Availability DOIs, GitHub tags, and Zenodo/HuggingFace URLs resolve without placeholders, match funding acknowledgements strictly to the contributing author subset, and confirm `git status` excludes scratch/private/unreviewed files.

---

## 2. Mandatory Automated & Subagent Verification Gate

Run all three deterministic checks before final PDF certification or submission:

```bash
# 1. Static academic-norms & repo-parity scan
python3 zenodo/prompts/audit_academic_norms.py --manuscript paper/main.tex --repo . --strict

# 2. Full co-author, consortium, title & DOI verification
python3 zenodo/prompts/validate_references.py --strict paper/refs.bib

# 3. Prose & anti-LLM style lint
python3 zenodo/prompts/lint_manuscript_style.py paper/main.tex
```

Whenever preparing a major submission or addressing external review flags, also execute the adversarial code-vs-manuscript audit via the `academic-norms-auditor` skill:
> *"Review this manuscript, supplement, and companion repository for evidence of disagreement between work by agents and academic research norms."*

For invariant-level engineering gates covering artifact SHA-256 lineage, LaTeX-to-JSON numeric bindings, metamorphic non-degeneracy checks, cross-device canary fixtures, small-state `expm` oracles, and clean-room builds, see `zenodo/prompts/formal_verification_gates_guide.md`.
