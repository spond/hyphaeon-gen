# Agentic Workflow, Prompts, Style Contracts, and Adversarial Audit Log

To maintain full methodological transparency for AI-assisted computational biology research, this directory archives the exact user/agent playbook (`AGENT.md`), editorial & figure specifications, deterministic style linter, and anonymized adversarial review reports generated alongside author oversight. Agentic coding and language-model tools wrote the software, analysis pipelines, and figure scripts, ran adversarial audits, and drafted the initial manuscript text under author direction; rather than verifying generated code line by line by hand, implementations were validated through automated unit and numerical-invariant tests, null and forward simulations, and independent stress-test experiments, while S.L.K.P. reviewed the mathematical derivations and the authors checked empirical outputs and refined the text.

---

## 1. Scientific Integrity & Reproducibility Mandates

1. **Zero Synthetic Placeholders:** No parametric placeholder curves, mocked metrics, hardcoded $p$-values, or manually typed table entries are permitted. Every manuscript table, figure panel, and summary scalar reads deterministically from executed outputs in `paper/data/` or `experiments/generative_fidelity/data/`.
2. **Strict Data-Leakage & Split Hygiene:**
   - All `15,053` `TOGA` alignments were clustered at `<30%` amino-acid identity prior to Stage-A/B training (`paper/data/toga_v4_splits_manifest.json.gz`).
   - Case studies (`TPK1`, `FOXP3`) are held out from neural training, and `K=4` dispersed medoids strictly exclude human `hg38` (`includes_hg38 = 0`), preventing circular human reference memorization during clinical/DMS evaluation.
   - Clade-prediction likelihoods split aligned taxa cleanly prior to branch likelihood evaluation.
3. **Contract Testing (`tests/test_paper_scripts.py`, `paper/scripts/_paper_contracts.py`):** Automated unit and regression tests check Newick parsing (`sys.getrecursionlimit` safety), tie-aware AP/AUROC invariants, scarce-stratum pair deduplication, provenance banners, and RFC-8259 strict JSON compliance (`allow_nan=False`).

---

## 2. Archived Prompt & Review Artifacts (`zenodo/prompts/`)

| File | Role in Workflow |
| :--- | :--- |
| [`AGENT.md`](../AGENT.md) | Executable playbook for AI coding agents running `hyphaeon-gen` (`smoke-test`, codon alignment hygiene, variant scoring, `Rung 6` synthesis). |
| `zenodo/prompts/01_figure_aesthetic_specification.md` | Editorial typography, color hierarchy, panel spacing, and Type-42 vector PDF rules (`nature_figure_aesthetic_prompt.md`). |
| `zenodo/prompts/02_prose_revision_specification.md` | Biological-first paragraph structure, one-concept-one-name glossary, and anti-cliché prose rules. |
| `zenodo/prompts/03_lint_manuscript_style.py` | Deterministic regex/AST LaTeX style linter checking sentence bounds, acronyms, and formatting. |
| `zenodo/prompts/04_clear_compelling_paper_writing_prompt.md` | Clarity, lead-in structure, and claim-qualification guidelines. |
| `zenodo/prompts/05_narrative_revision_guide.md` | Narrative flow and transition revision rubric used during manuscript tightening (~6,500-word structure). |
| `zenodo/prompts/06_informatics_workbench_ui_ux_prompt.md` | Dual-density (`Guided \| Workbench`), Parameter Ribbon + Delta Pill, synchronized multi-track, and Playwright audit spec guiding `docs/` + `wasm/`. |
| `zenodo/prompts/07_manuscript_style_contract.md` | Copy of `paper/STYLE_SPEC.md` defining manuscript notation (`G/E/S-PRIME` vs. `HyphAeon-Gen` Rungs `0–4`). |
| `zenodo/prompts/08_adversarial_review_round1.md` | First anonymized adversarial statistical & biological review (`ADHOC_HYPHAEON_GEN.md`). |
| `zenodo/prompts/09_adversarial_review_round2.md` | Second-round adversarial verification and edge-case follow-up (`ADHOC_HYPHAEON_GEN_V2.md`). |
| `zenodo/prompts/10_adversarial_review_round3.md` | Third-round pre-submission adversarial audit and controls (`BARS_review.md`). |
| `zenodo/prompts/11_academic_norms_audit.md` | Academic norms and code-vs-prose parity specification (`academic_norms_audit.md`). |
| `zenodo/prompts/12_reference_validation.md` | Strict CrossRef and PubMed/PMC reference validation specification (`reference_validation.md`). |

---

## 3. Chronological Adversarial Review & Remediation Record

1. **Adversarial Review Round 1 (`08_adversarial_review_round1.md` -> `paper/scripts/eval_100gene_eb_controls.py`):**
   - Added matched `100`-gene phylogenetic controls (`FEL`, `ExcessFEL`, empirical `LG`/`WAG`, `CherryML`) and orthogonal single-sequence structure validation via independent **`OmegaFold`** alongside `ESMFold` (`paper/data/eval_30gene_omegafold.json`).
2. **Adversarial Review Round 2 (`09_adversarial_review_round2.md` -> `paper/scripts/eval_chemistry_and_overlap_controls.py` & `export_rung4_learned_chemistry.py`):**
   - Audited Rank-6 `Sparse-J` distilled contact chemistry, zero-sum $\pi$-gauge invariance, steric clash / compensatory rescue signs, and pretraining overlap sensitivity controls (`paper/data/eval_chemistry_controls.json`, `eval_overlap_controls.json`, `rung4_learned_chemistry.json`).
3. **Generative Fidelity & Naturalness Audits (`experiments/generative_fidelity/` & `paper/scripts/eval_baseline_controls.py`):**
   - Evaluated divergence-controlled trajectories vs. `EvoDiff` (`OADM`, `D3PM`, `MSA`) across 6 orthogonal judges (`ESMFold`, `OmegaFold`, `ProGen2`, `ProteinMPNN`, `ProtBert`, `HMMER3`), quantified clade-horizon ceilings (`FOXP3`), exposed coding-DNA `C3pG1` / `RSCU` relaxation under protein-only $E(\mathbf{s})$, and implemented modular **Rung 6** (`src/hyphaeon_gen/rung6.py`) fixing `C3pG1` and synonymous naturalness cleanly atop frozen Rungs `1–3`.
4. **Statistical & Mathematical Edge-Case Audit (`paper/scripts/eval_methodology_sensitivity_controls.py`, `paper/scripts/verify_supplementary_provenance.py`, `paper/scripts/eval_pinion_finegrained_strata.py`, `tests/test_paper_scripts.py`):**
   - Replaced approximate AP/AUROC handling on ties with exact tie-aware estimators tested under adversarial permutations.
   - Enforced zero pair duplication in scarce evolutionary strata and clarified directed vs. unique cherry counts.
   - Verified `float64` detailed-balance residuals (`< 2e-15`), Loewner–Fréchet backward derivative parity vs. central finite differences (`SymTreeFelsensteinFn`), sequence deduplication counts across `969` evaluated folds, and stratified `Pinion` (`rbcL`) novel-vs-recurrent amino-acid substitution comparisons.
5. **Browser Workbench Deployment (`wasm/`, `docs/`, `scripts/verify_webapp_playwright.py`):**
   - Compiled repo-current `SQUINT` + `BUSHWHACKER` + Rung `0–6` likelihood engine into WebAssembly (`docs/pkg/`), distilled `35M`/`150M` browser `.hgw` checkpoints + dynamic-shape `INT8` `ESM-2` ONNX models (`sergeilkp/hyphaeon-gen`), verified end-to-end via headless Chromium Playwright tests, and deployed opt-in on GitHub Pages (`https://spond.github.io/hyphaeon-gen/`).
6. **Adversarial Review Round 3 & Matched `Holdout-47` `ProteinGym v1.3` Controls (`paper/scripts/eval_benchmark_controls.py`, `paper/data/eval_benchmark_controls.json`):**
   - Verified matched official `ProteinGym v1.3` comparators across `Holdout-47` (zero `Dev-22` overlap), `All-69`, `Strict-Disjoint-27`, and `Non-mammalian-41` (excluding human and mouse) with 5,000-rep hierarchical bootstrap CIs, $K=4$ `ESM-2` MPS runtime & `Midpoint-NJ` vs. `Leaf-Ref` pooling sensitivity, and $M \in \{12, 64, 256\}$ `100`-gene `LCO` bridge scaling.
7. **Preprint v2 Post-Publication Remediation & Academic Norms Audit (`v1.0.2`):**
   - Following post-publication inspection triggered by `@outsideNIAID`, replaced leaf-referenced `ACL` tree weighting in Stage-A/B inference, Python, and WASM with midpoint-rooted Saitou–Nei Neighbor-Joining covariance (`build_midpoint_nj_covariance`), retrained Rungs 3 and 4 end-to-end (`hyphaeon_gen_v4_sparsej.pt`, `SHA-256: e156d0c4...`), updated all downstream benchmarks and CPD partitioning (`274 + 110 + 92 = 476`, `57.6%` overall / `71.4%` non-zero), canonicalized all 64 BibTeX author/metadata entries against CrossRef/PubMed, and verified zero collaborator/local-path/harness leakage across scripts, data ledgers, and manuscripts (`audit_academic_norms.py --strict`, `lint_manuscript_style.py`, `validate_references.py --strict`).
