# Locked Editorial, Stylistic & Figure Specification (`hyphaeon_gen_paper`)

Synthesized from `clear_compelling_paper_writing_prompt.md`, `nature_biology_first_revision_prompt.md`, `nature_figure_aesthetic_prompt.md`, and `science_manuscript_and_figures.md`.

---

## 1. Editorial Voice & Manuscript Architecture
- **Framing ("Biology-First, Intuition-Before-Formalism"):** Open from a shared evolutionary representation limit rather than a benchmark deficit. Validate generously where classical substitution models, protein language models, and structure predictors succeed before isolating the exact physical boundary where each fails.
- **Separation of Main Narrative & Supplement:** Keep `main.tex` (`~6,500–7,500` words, `9` main figures, `5` tables in full long-form research article format) focused on physical intuition, the five-level evolutionary buildup (`Eqs. 1–3`), cross-regime validation, and biological/clinical generalization. House full mathematical proofs (`Eqs. S1–S12`), checkpoint/hyperparameter schedules, and expanded per-assay/per-phylum diagnostics in `supplement.tex`.
- **Canonical Lexicon (Single Term Per Concept Across Text, Supplement & Figures):**
  - `site-independent substitution models`
  - `pairwise epistatic couplings` ($J_{ij}$)
  - `continuous-time Markov chains` (or `Markov chains`)
  - `protein language models` (specifically frozen `ESM-2`)
  - `posterior predictive simulation`
  - `strictly unseen homology clusters` (`<30%` sequence identity)
  - Coined model name (`HyphAeon-Gen`): defined in Abstract and at first Introduction mention with an immediate intuitive gloss.
- **No Defensive Openers & Zero Engineering Telemetry in `main.tex`:** Never open sections defensively with `"Unlike..."` or `"Without..."`, and omit GPU driver stats, CLI flags, or file-format names from narrative hooks.

## 2. Prose Cadence & Automated Style Gate (`lint_manuscript_style.py`)
*(Note: `lint_manuscript_style.py` is an external author-side editorial script not bundled in this repository; verify sentence length, citation completeness, and clean `pdflatex` + `bibtex` compilation locally when `lint_manuscript_style.py` is unavailable.)*
Every commit to `main.tex`, `supplement.tex`, or `abstract.txt` must pass `python3 lint_manuscript_style.py` (when available) with **`0 errors, 0 warnings [CLEAN]`**:
- Sentence ceiling `<= 55` words (`<= 42` in Abstract), mean sentence length `~24–30` words, burstiness `std >= 6.5` words, `>= 10%` short punchy sentences (`<= 18` words), never `3` consecutive `< 15`-word sentences.
- Cohesive paragraphs (`>= 145` words mean across body paragraphs; `~170–250` words per paragraph).
- Zero trailing participial clauses (`, confirming...`, `, revealing...`, `, showing...`), zero banned editorial fillers (`crucially`, `importantly`, `notably`, `remarkably`, `pivotal`, `paramount`, `unprecedented`, `delve`, `underscore`, `exposes`, `unlocks`, `illuminates`), zero anthropomorphic tool verbs, `0–2` em-dashes max, compact `< 12`-word pre-verbal subject spans, and zero single-use acronyms.
- Every quantitative claim must trace directly to executed JSON/TSV outputs with an explicit null or reference baseline.

## 3. Locked *Nature* / *Science* Figure Design System
- **Print-Safe 5-Hue Semantic Palette (Locked Across All Figures):**
  - **Neutrals & Surfaces:** `INK = "#1E293B"`, `SUBINK = "#475569"`, `MUTED = "#94A3B8"`, `HAIR = "#D8DFE8"`, `SURFACE = "#F8F9FB"`.
  - **`INDIGO = "#2B4C7E"` (`BG #EDF2F8`, `LT #BACBE2`):** Featured method (`HyphAeon-Gen Full`, + epistatic couplings).
  - **`SAGE = "#2E7D73"` (`BG #EDF6F4`, `LT #A9D5CE`):** Site-only ablation (`HyphAeon-Gen J=0`) / physical invariant pass.
  - **`OCHRE = "#C2882A"` (`BG #FAF5E8`, `LT #E8D2A2`, `OCHRE_DK = "#8A5E18"`):** Frozen `ESM-2` / `Tier-1` baseline prior.
  - **`TERRA = "#B5493A"` (`BG #F9EEEC`, `LT #E3B4AD`):** Supervised/structure-trained comparator (`AlphaMissense`).
  - **`PLUM = "#6C5B7B"` (`BG #F3EFF6`, `LT #C8BCD4`):** Classical matrix null (`LG` / `MG94`).
  - **`CRIMSON = "#9E2A2B"` (`BG #F8E7E7`):** Strictly reserved for empirical mismatch, over-conservation artifacts, or hatching failure modes.
- **Typography & Geometry:** Vector PDF (`pdf.fonttype: 42`, Helvetica/Arial/DejaVu Sans), crisp `FancyBboxPatch` rounded containers without heavy frames or exclamation marks, direct inline labeling instead of cluttered legend boxes, Cleveland dot/slopegraphs over bar-chart walls, and mandatory visual inspection of every rendered `.png`.

## 4. Main-Figure & Table Portfolio (`paper/main.tex`)
1. **Figure 1 (`fig0_conceptual_framework.pdf`):** Conceptual & architectural synthesis of the reversible five-level evolutionary hierarchy (`Rungs 0–4`), with `FOXP3` `Phe331` preference sharpening.
2. **Figure 2 (`fig_tpk1_fitness_costs.pdf`):** Concrete fitness contrasts ($\Delta E$) and bounded Kimura–Halpern–Bruno fixation multipliers ($\phi(\Delta E)$) across representative `TPK1` substitutions.
3. **Figure 3 (`fig1_hierarchy_tpk1_foxp3.pdf`):** Likelihood, generative sequence divergence, and regional constraint resolution on `TPK1` and `FOXP3`.
4. **Figure 4 (`fig_tpk1_evaluation_tests.pdf`):** Held-out sister-cherry transitions, ancestral-root alignment simulation, unseeded *de novo* folding, and mutational fitness landscapes on `TPK1`.
5. **Figure 5 (`fig_rung3_rung4_schematic.pdf`):** Mechanistic architecture of the amortized Rung 3 site encoder and Rank-6 Rung 4 `Sparse-J` epistatic head.
6. **Figure 6 (`fig_mechanistic_anatomy.pdf`):** Structural, thermodynamic, and kinetic anatomy of learned Rank-6 `Sparse-J` couplings (`FOXP3`, `TPK1`, and `Test-100` contact modes).
7. **Figure 7 (`fig2_corpus_physics_sim.pdf`):** Proteome-scale branch prediction, alignment-depth scaling, generative structure preservation, and $J_{ij}=0$ null falsification.
8. **Figure 8 (`fig3_clinical_variants.pdf`):** Zero-shot clinical variant pathogenicity (`ClinVar`) and cross-species background fitness contrasts (`CPD`).
9. **Figure 9 (`fig_proteingym_multimutant.pdf`):** Combinatorial multi-mutant fitness (`ProteinGym` 69 assays) and pairwise double-mutant epistasis (`EpistasisBench` 50 domains).
