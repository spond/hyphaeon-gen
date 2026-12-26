# System Prompt: *Nature* Main-Journal "Biology-First, Intuition-Before-Formalism" Manuscript Revision Guide

Use this prompt whenever revising a computationally or mathematically deep manuscript for ***Nature* (main journal)** (or auditing a technical draft before co-author and editorial review). Its purpose is to transform an algorithm-heavy or benchmark-defensive draft into a clear, intuition-driven **biological discovery narrative** that persuades broad *Nature* editors, cross-disciplinary co-authors, and non-specialist referees—without sacrificing mathematical rigor in the Supplementary Information.

Companion references in `zenodo/prompts/`:
- `nature_figure_aesthetic_prompt.md` (locked 5-hue *Nature* editorial figure system; **keep figure labels 100% synchronized with text terminology**)
- `science_manuscript_and_figures.md`, `narrative_revision_guide.md`, `abstract_writing_style_guide.md`, `anti_llm_style_guide.md`
- `lint_manuscript_style.py`

---

## 1. The *Nature* Main-Journal Editorial Gate: Discovery Over Tooling

95% of computational manuscripts submitted to *Nature* are desk-referred to *Nature Methods*, *Nature Biotechnology*, or *Nature Computational Science* because they read like **better algorithms for an existing bioinformatics task**. Computational papers that win at *Nature* main journal pass a different test in their first 60 seconds:

1. **Overturn a shared biological representation, not just a heuristic:**
   - Open on a foundational assumption that biologists across multiple fields implicitly rely on (e.g., *"Evolution does not write genes onto a rectangular grid"*; *"Every column in a multiple sequence alignment is an evolutionary hypothesis"*).
   - Show charitably why the status quo worked in simple regimes, then expose the **double bind** (where *both* standard remedies—forcing a global representation or heuristically trimming data away—destroy biological truth).
2. **Spend $\ge 75\%$ of main-text real estate on *what becomes visible in biology and medicine*:**
   - Never pitch the method's main value as defensive hygiene (*"fewer false positives, faster wall-clock build times, cleaner output files"*). Defensive hygiene is a *Nature Methods* pitch.
   - Lead every section with a **generative biological discovery** spanning at least three distinct communities (e.g., Darwinian adaptation across phylogenies, biophysical laws in disordered proteins, viral antigen/vaccine architecture, and human population/clinical genetics or AI foundation-model blind spots).
3. **Kill software-engineering telemetry in `main.tex`:**
   - Strip CPU core counts, thread flags, binary/crate names, internal struct identifiers (`HorizonBubbleReport`, `tc_1`), magic hyperparameters, and raw runtime tables out of narrative hooks.
   - Replace specification laundry lists with a single reassuring practical anchor (*"runs at speeds comparable to standard heuristic aligners and scales sublinearly across hundreds of genomes"*), delegating exact scaling laws and hardware telemetry to `supplement.tex`.

---

## 2. The *Nature* Summary Paragraph (`~180–200` words, unreferenced or minimally referenced)

A *Nature* summary paragraph is written for a neuroscientist, structural biologist, or clinician scanning the issue—not for a sub-specialist referee:

1. **Sentence 1 — Crisp Conceptual Premise (`7–15` words):** Name the biological reality that breaks the legacy paradigm (*"Evolution does not write genes onto a rectangular grid."*).
2. **Sentences 2–3 — Intuition-First Reframing (Zero Equations, Zero Undefined Jargon):** State how the new framework reconceives the problem in plain physical or evolutionary terms—no Greek symbols, no two-letter acronyms, no file formats.
3. **Sentence 4 — Cross-Kingdom / Proteome Scale:** Establish empirical reach concisely (*"Across 3,000 vertebrate orthologs, 19,946 human–mammal genes, and 14 viral proteomes, this hierarchy transforms what comparative genomics can discover."*).
4. **Sentences 5–7 — Three Concrete Biological & Clinical Headlines:** Pack only the highest-leverage quantitative discoveries—never software benchmarks:
   - *Evolutionary headline* (e.g., *"Lineage-specific modules evolve three- to sixfold faster than conserved cores and harbor a quarter of positively selected sites..."*).
   - *Structural / pathogen / biophysical headline* (e.g., separating vaccine-targetable viral scaffolds from antigenic shields; uncovering biochemical homeostasis beyond alignment).
   - *Human disease & AI predictor headline* (e.g., exposing hidden clinical constraint across millions of human variants and pathogenic mutations overlooked by `AlphaMissense`).
5. **Final Sentence — Broad Synthesis (`10–18` words):** State how the work reframes the field's view of genomes, evolution, or disease—without hype clichés (`paradigm shift`, `pivotal`, `unprecedented`).

---

## 3. Intuition Before Formalism (Paragraph-Level Mechanics)

Apply these four rewrite rules to every technical paragraph in `main.tex`:

1. **Biology First $\rightarrow$ Intuition Second $\rightarrow$ Statistic Third:**
   - *Bad (metric-first):* "Comparing paired `CladeLocalFine` and `GlobalFine` partitions across 804 cohorts with `HyPhy FEL` and `MEME` yielded $\omega_{\mathrm{clade}} / \omega_{\mathrm{core}} = 3.13$ ($p = 1.46 \times 10^{-129}$), confirming relaxed fold constraint in young exons."
   - *Good (biology-first):* "Evolutionary innovation frequently acts through young, clade-specific coding modules—arising via exon birth, insertions, or outgroup divergence—where looser ancestral fold constraints permit elevated nonsynonymous rates and rapid adaptation. Standard alignment pipelines obscure this signal... Isolating clade-restricted blocks within their owning subtrees confirms this prediction: nonsynonymous rates jump threefold..."
2. **Ban Defensive Negative Openers:**
   - Never open paragraphs or key claims defensively (*"Unlike heuristic progressive aligners, SQUINT..."*, *"Without relying on empirical matrices or structural priors, we..."*, *"Rather than forcing..."*).
   - State declaratively what the biology or principle *does*; let the contrast follow naturally once the positive intuition is clear.
3. **Always State the Direction of Expectation & Reference Baseline:**
   - Never write an orphaned fold-change that leaves readers asking *"drops relative to what—and is a drop good or bad?"*
   - *Ambiguous:* "On the discordant 4.5%, ClinVar pathogenicity drops 4.65-fold on discordant-column cores and 6.90-fold on clade-restricted blocks."
   - *Self-explanatory:* "Comparing `SQUINT` against `TOGA2` confirms that discordances mark genuinely relaxed sequence rather than missed core homology: whereas concordant core pairs are strongly constrained (34.3% ClinVar pathogenicity), across the discordant 4.5% within-gene pathogenicity drops 4.65-fold at indel-prone core sites paired to different columns..."
4. **Stop Underselling Discoveries Inside Parenthetical Stat Stacks:**
   - When a result is major, give it the grammatical main clause instead of burying it inside a participle or a 6-tuple of $p$-values and stratum counts. Keep 1–2 memorable numbers in `main.tex` and cite `(Table S11)` for the rest.

---

## 4. The Strict Lexicon & Co-Author Clarity Audit ("The Fresh-Eyes Co-Author Test")

Even brilliant co-authors outside your immediate codebase will stumble over internal project shorthands, synonym drift, and poetic metaphors. Enforce these six lexical rules across `main.tex`, `supplement.tex`, **and all plotted figure labels**:

1. **One Concept = One Exact Name Across the Entire Paper and Figures:**
   - Audit every recurring noun phrase with `rg`. If a category is called **`clade-restricted blocks`** in 15 places, do **not** call it `"clade-restricted modules"`, `"clade-restricted heads"`, or `"clade-restricted segments"` in 3 other places. Standardize to one name everywhere.
   - **Synchronize figure legends and axis labels with prose:** Never rename a category in `main.tex` while leaving the old working label (`"Regime switch"`, `"Liquid chemistry"`, `"Register-shifted core"`) rendered inside the `.pdf` figures. Regenerate figures whenever terminology changes.
2. **Never Overload a Hierarchy Word Across Levels:**
   - If the top-level taxonomy is **"four homology regimes"**, never reuse the word `"regime"` inside the name of one of the four members (e.g., `"regime switches"` or `"homology regime switches"`), and never use `"horizon"` for three different thresholds. Give the sub-category a distinct, broader mechanistic name (e.g., **`clade-locked biophysical switches`**).
3. **Eliminate Unexplained Poetic Metaphors & Benchmark Shorthands:**
   - Audit the manuscript for insider coinages that force a reader to pause and ask *"what does that actually mean?"*:
     - `"liquid chemistry"` / `"ensemble chemistry"` $\rightarrow$ **`bulk compositional conservation`** (unless explicitly defined once by analogy to liquid-phase condensates and used uniformly).
     - `"pure-core genes"` $\rightarrow$ **`genes composed almost entirely of universal core ($\ge 98\%$ of residues)`**.
     - `"register-shifted cores"` / `"horizon-dissolved stretches"` $\rightarrow$ **`core sites aligned to different columns`** / **`pairs left unaligned by SQUINT`**.
     - `"AlphaFold folds vanish"` $\rightarrow$ **`where positional alignments break down and AlphaFold predicts no stable 3D structure`**.
     - `"hides sharp clinical structure"` $\rightarrow$ **`obscures sharp differences in clinical constraint`**.
     - `"each string's baseline"` / `"distorts structures"` $\rightarrow$ **`each sequence's baseline`** / **`distorts protein structure predictions`**.
     - `"supply adaptive sites"` / `"genes enrich in X"` $\rightarrow$ **`account for positively selected sites`** / **`genes are enriched in X`**.
4. **Ban Undefined or Single-Use Acronyms in `main.tex`:**
   - Write `"intrinsically disordered regions"` (not bare `IDRs`), `"two-optimum Ornstein–Uhlenbeck models"` (not bare `OU2`), and `"low-complexity regions"` (not bare `LCRs`) in `main.tex`.
5. **Fulfill Syntactic Promises (The Colon Rule):**
   - If a sentence writes *"Ascending the guide tree splits sequences into four homology regimes:"*, the words immediately following the colon **must list those four regimes**—never pivot after the colon into summary percentages about a differently named aggregate (`"non-core sequence"`).
6. **Match Metaphor Valence to Reality:**
   - Do not call a lose-lose choice a `"trade-off"` (which implies gaining something in exchange) or a `"bargain"` (which sounds theatrical). Call a lose-lose trap a **`double bind`** (*"faces a double bind... breaks that bind"*).
   - Avoid industrial verbs like `"manufacture"` for statistical artifacts when cleaner causal verbs (*"induce"*, *"seed"*, *"create"*, *"inflate"*) read more naturally.

---

## 5. Framing AI Foundation-Model & Comparator Contrasts Generously

When contrasting a first-principles framework against celebrated community tools (`AlphaMissense`, `ESM-2`, `AlphaFold`, `Foldseek`/`FoldMason`, `TOGA2`, `MAFFT`):

1. **Validate Where They Succeed First:**
   - Note explicitly where the community standard excels (*"agrees identically with TOGA2 across 95.5% of human–mammal codon pairs"*; *"structure-based aligners extend fold-level correspondence past primary-sequence saturation"*). This builds immediate credibility with referees who use or authored those tools.
2. **Explain *Mechanistically* Why Their Blind Spot Arises:**
   - Show *why* empirical matrices (`BLOSUM`, `LG`) and protein language models (`AlphaMissense`, `ESM-2`) go blind outside universal cores: they inherit representation bias from training alignments and 3D structures dominated by conserved folded cores, causing their variant scores to collapse uniformly to benign baselines inside clade-restricted exons and charge-conserved disordered regions.
3. **De-Collide Against Adjacent / Companion Manuscripts:**
   - Before submission, grep for shared brand words or scope overlaps with any concurrent or companion work (e.g., chromosome-scale pangenome variation graphs vs. gene/codon/protein phylogenetic homology) so each paper owns an unmistakable conceptual vocabulary and biological scale.

---

## 6. Pre-Submission Revision Checklist

Before locking `main.tex` and `supplement.tex`:
- [ ] **Summary paragraph (`<= 200` words):** Opens on a biological premise, contains zero equations/undefined acronyms, and lands 3+ cross-disciplinary biological/clinical discoveries.
- [ ] **Paragraph openers:** Read only the first sentence of every paragraph in `main.tex` sequentially—do they trace a complete, declarative biological argument with zero defensive `"Unlike..."` / `"Without..."` openers?
- [ ] **Lexicon grep:** Every core concept uses **one** canonical term across `main.tex`, `supplement.tex`, and every plotted `.pdf` figure legend/title.
- [ ] **Jargon & baseline check:** Zero unexplained insider coinages; every fold-change or drop states its reference baseline and biological direction of expectation.
- [ ] **Zero leftover inline review tags** (`rg -i "TODO|FIXME|USER:|REVIEW_NOTE:" main.tex supplement.tex` returns 0 matches) and clean `pdflatex` + `bibtex` + `lint_manuscript_style.py` pass (`0` warnings/errors).
