# Locked Editorial, Stylistic & Figure Specification (`hyphaeon_gen_paper`)

Synthesized from `clear_compelling_paper_writing_prompt.md`, `nature_biology_first_revision_prompt.md`, `nature_figure_aesthetic_prompt.md`, and `science_manuscript_and_figures.md`.

---

## 1. Editorial Voice & Manuscript Architecture
- **Framing ("Biology-First, Intuition-Before-Formalism"):** Open from a shared evolutionary representation limit rather than a benchmark deficit. Validate generously where classical substitution models, protein language models, and structure predictors succeed before isolating the exact physical boundary where each fails.
- **Separation of Main Narrative & Supplement:** Keep `main.tex` (`~2,500–3,600` words, `4–5` main figures, `1` summary table) focused on intuition, cross-regime validation, and biological/clinical discovery. House matrix-exponential derivations, checkpoint/hyperparameter schedules, and expanded per-assay tables in `supplement.tex`.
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

## 4. Planned Main-Figure Portfolio (Next Writing Stages)
1. **Figure 1 (Conceptual & Architectural Contrast + Micro-Instance):** Classical site-independent chain vs uncalibrated neural predictor vs `HyphAeon-Gen` (`ESM-2` Halpern–Bruno prior + phylogenetic transformer + sparse symmetric Potts CTMC).
2. **Figure 2 (Evolutionary Likelihood & Generative Sequence Realism):** `<30%`-ID held-out test likelihood decomposition (Joint, Stationary, Conditional, Variable-Conditional across shallow/medium/deep strata) and 64-taxon Gillespie simulation JSD, diversity, and pair energy.
3. **Figure 3 (Zero-Shot Clinical Pathogenicity Generalization):** Unsupervised ClinVar GRCh38 AUROC/AUPRC across `85,955` variants, `AlphaMissense`-matched genes, and strictly unseen `<30%`-ID test genes, plus compensation audit honesty check.
4. **Figure 4 (Experimental Fitness Boundary & Co-Evolution Refinement):** Human ProteinGym single/multi-mutant DMS comparison vs `ESM-2`, pairwise epistasis boundary (`CBX4` vs `AMFR`), and `v2` tree-whitened co-evolution sparsity analysis (`VarCond` + simulation diversity diagnosis).
