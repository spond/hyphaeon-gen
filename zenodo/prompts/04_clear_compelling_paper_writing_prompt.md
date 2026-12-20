# Clear & Compelling Scientific Papers: Editorial Writing & Figure Revision Prompt

Use this prompt when drafting, revising, or polishing a research manuscript and its figures for flagship general-audience journals (*Nature*, *Science*, *Cell*, or top-tier disciplinary venues). Its goal is to turn technically dense drafts into transparent, well-motivated, evidence-anchored prose paired with restrained, insight-driven figures.

Companion resources in `zenodo/prompts/`:
- Style & rhetoric: `nature_biology_first_revision_prompt.md`, `narrative_revision_guide.md`, `paper_writing_style_guide.md`, `anti_llm_style_guide.md`
- Figures & visuals: `nature_figure_aesthetic_prompt.md`, `science_manuscript_and_figures.md`, `FIGURES.md`
- Automated checks: `lint_manuscript_style.py`, `validate_references.py`

---

## 1. Make Every Name, Term, and Mechanism Transparent

Never make a reader work to decode your vocabulary, method names, or domain shorthand.

1. **Explain coined names at first mention:**
   - Whenever you introduce a branded tool, framework, or paradigm name, state immediately *why* it carries that name: give a compact gloss in the Abstract (*"ToolName (short intuitive gloss)"*) and a crisp appositive sentence where it first enters the Introduction.
2. **Define assays and abbreviations inline:**
   - Introduce specialist assays or acronyms with a 2–4 word appositive on first appearance (*"ATAC-seq (chromatin-accessibility)..."*; *"CUT&RUN targeted protein–DNA profiling..."*).
   - Never introduce an acronym that appears only once (`ISO24495_SINGLE_USE_ACRONYM`). Spell out single-use terms in plain English.
3. **Prefer plain English over specialist jargon:**
   - Swap niche taxonomic, mathematical, or software-engineering labels for universally understood descriptions whenever nothing in precision is lost (for instance, *"placental and marsupial mammals"* over niche clade labels; plain physical descriptions of data structures rather than internal algorithm names).
4. **Enforce one canonical term per concept—and check for collisions:**
   - Choose one unambiguous physical term per concept and use it uniformly across `main.tex`, `supplement.tex`, and every figure axis/legend.
   - Retire repetitive technical slogans or file-format catchphrases once a clean physical term has been introduced.
   - Audit for cross-field homonyms or term collisions (words, gene symbols, or acronyms that mean something different in an adjacent community or companion paper) and eliminate ambiguity.

---

## 2. Motivate Every Analysis Before Showing a Single Number

Readers disengage when results open with data dumps or tool chains instead of scientific questions.

1. **Question $\rightarrow$ Stakes $\rightarrow$ Design $\rightarrow$ Result:**
   - Open every Results section—and every multi-step analytical paragraph—by stating:
     1. What biological or physical **question** we are asking,
     2. **Why** existing methods or partial views cannot answer it cleanly, and
     3. **Why this specific comparison or control** isolates the true answer—*before* reporting sample counts, runtimes, or $p$-values.
2. **One clear idea per paragraph, accurately titled:**
   - If a paragraph jumps between two distinct questions or cohorts, split it cleanly.
   - Verify that every section heading, topic sentence, and figure title accurately covers all sub-results beneath it (for example, never file a hemizygous sex chromosome under a "diploid" banner).
3. **Present mechanistic proofs as step-by-step eliminations:**
   - Walk readers linearly through how each piece of evidence rules out a competing artifact (such as technical collapse, sampling bias, or selection alone) until only the true mechanism remains.

---

## 3. Anchor Every Number, Label Controls Explicitly, and Ban Hyperbole

Credibility in flagship journals rests on restraint and transparent calibration.

1. **Separate calibration checks from biological discoveries:**
   - Explicitly flag positive/negative controls and parity checks (*"as an expected calibration check..."*, *"establishing baseline fidelity..."*) so readers never suspect you are overselling a sanity check as a surprise finding.
2. **Always anchor magnitudes against a baseline or null expectation:**
   - Never report an isolated fold change or score without its physical, neutral, or theoretical baseline (e.g., anchor sex-chromosome diversity collapse against the neutral $4\times$ ploidy expectation; pair every differential contrast against negative-control false-positive counts).
3. **Verify every unit, scale, and metric against raw outputs:**
   - Audit every prose number, runtime, disk footprint, and order-of-magnitude phrase directly against executed outputs (committed JSON/TSV logs). Never round "hundreds of gigabytes" up to "terabytes" for rhetorical punch, and never rely on memory from an earlier draft.
4. **Absolute data integrity:**
   - Every statistic, curve, and comparison in text, tables, and figures must come straight from executed code operating on authentic data—never fabricate summary metrics, smooth curves, or hardcoded thresholds.

---

## 4. Make Every Figure and Panel Earn Its Place

Space in flagship papers is scarce; every panel must convey visual structure that prose alone cannot.

1. **Apply the ruthless deletion test:**
   - Ask of every figure and every panel: *"What does this add to the section that two sentences in the text do not already make obvious?"*
   - Move purely confirmatory or catalog-style figures to Supplementary Information (`supplement.tex`).
   - Delete trivial two- or three-number summary panels and expand the core mechanistic/architectural panels so each main figure delivers immediate visual insight.
2. **Ban default bar-chart walls:**
   - Replace monotonous bar charts with domain-native quantitative or structural visuals: aligned locus/synteny schematics, 3-frame translation or sequence maps, slopegraphs, split-triangle heatmaps, dot/forest intervals, or live wave trajectories.
3. **Maintain *Nature*-grade visual restraint:**
   - Use white hairline cards with subtle colored accent bars instead of heavy tinted text boxes.
   - **Ban exclamation marks (`!`), hype banners, and prose paragraphs inside figure panels.**
   - Never draw a schematic cladogram or tree branch structure unless the exact phylogenetic topology is scientifically accurate—use a clean progression rail (`Ancestral -> Derived`) instead.
4. **Keep figure captions crisp (`~40–50%` tighter than draft legends):**
   - Lead with a bold single-sentence takeaway title, followed by concise `(\textbf{A})~` panel descriptions. Do not repeat Methods details or re-narrate the Results paragraph inside the caption.

---

## 5. Write a Bold, Aspirational Discussion (Zero Boilerplate)

Do not end a flagship paper by summarizing what the Results already showed, followed by a defensive list of limitations and generic future directions.

1. **Put technical boundaries in Methods:**
   - Document edge cases, parameter regimes, and formal scope limits cleanly in a dedicated **Limitations / Architectural boundaries** subsection of `methods.tex` so rigor is intact without deflating the Discussion.
2. **Structure the Discussion around `2–4` direct, consequential theses:**
   - **Pillar 1 — Scope, power, and standalone significance:** Open with a clear, punchy thesis stating what legacy practice is finished and why. Emphasize the breadth of the demonstration—especially when individual applications in the paper would normally stand as substantial standalone studies in their own right.
   - **Pillar 2 — Why the status quo is no longer justifiable:** Ground the shift in computational, infrastructural, economic, and equity reality (scaling work with scientific uncertainty instead of raw volume; eliminating unjustified compute, disk, and energy waste; breaking infrastructure monopolies).
   - **Pillar 3 — The structural upgrade to scientific publishing or community practice:** Define the concrete new artifact or standard the work introduces (e.g., compact, verified, queryable state archives serving as a live middle tier between cold raw vaults and dead supplementary tables).
   - **Pillar 4 — What new mode of science this unlocks:** Articulate the forward horizon—for example, why closed-loop, stateful instruments make research genuinely agentic for both humans and autonomous AI agents—and end on a memorable closing sentence that reframes the field without copying the Abstract.

---

## 6. Prose Rhythm, Syntax Hygiene, and Verification Gates

Clean thought shows up in clean sentence geometry.

1. **Control sentence length and rhythm:**
   - Pair short, decisive thesis sentences (`6–16` words) with clear explanatory sentences (`22–38` words); enforce a strict hard cap of `<= 55` words per sentence (and `<= 42` words in the Abstract).
2. **Eliminate mechanical LLM & academic tics:**
   - Replace trailing participial clauses (`, making...`, `, confirming...`, `, leaving...`, `, highlighting...`, `, turning...`) with direct finite clauses or a new sentence.
   - Cut filler hype adjectives (`unprecedented`, `crucially`, `pivotal`, `paramount`) and SaaS/editorial clichés (`exposes`, `unlocks`, `leverages`, `delivers`, `illuminates`).
   - Ration transitional crutches (`rather than`, `directly`, `notably`) across the whole manuscript so no phrase repeats noticeably.
3. **Mind LaTeX formatting & citation boundaries:**
   - Use curly quotes (`` ``...'' ``) and `\texttt{...}` instead of straight backticks in LaTeX; place `\label` inside or immediately after `\caption` consistently.
   - Whenever paragraphs are trimmed or rewritten, verify that citations removed from one spot are either still cited in Methods/Results or cleanly dropped without leaving unused or broken references.
4. **Mandatory pre-commit verification sequence:**
   - Run style audit: `python3 zenodo/prompts/lint_manuscript_style.py main.tex` (and `--abstract-only`) $\rightarrow$ `0 errors, 0 warnings`.
   - Rebuild cleanly: `pdflatex` + `bibtex` + `pdflatex` $\times 2$ $\rightarrow$ verify `0` undefined citations, unresolved references, or BibTeX errors in `.log` and `.blg`.
   - Visually inspect every newly generated or modified figure PNG/PDF to confirm zero overlapping labels, zero clipped margins, and exact terminology match with `main.tex`.

---

## 7. Quick Pre-Submission Checklist

| Check | Pass Criterion |
| :--- | :--- |
| **Names & Terms** | Every coined name, assay, and term is transparently explained once and named identically in text and figures |
| **Motivation** | Every section/paragraph opens with question + stakes + design before metrics |
| **Calibration & Baselines** | Sanity checks are explicitly labeled as calibration; effect sizes sit next to physical/null expectations |
| **Quantitative Audit** | Every number matches executed JSON/TSV outputs with exact units (zero rounded hype) |
| **Figure Discipline** | Redundant figures moved to Supplement; trivial panels cut; zero exclamation marks or heavy text boxes |
| **Discussion** | `2–4` aspirational, field-shaping theses; no recap; technical boundaries housed in `methods.tex` |
| **Rhythm & Style** | `lint_manuscript_style.py` reports `[CLEAN]` (`0` violations) on full doc and abstract |
| **Build Integrity** | Clean `pdflatex` + `bibtex` compile (`0` warnings/errors) and visual pass on all modified figures |
