# Narrative & Editorial Revision Guide for Scientific Manuscripts

This guide codifies the structural, narrative, and stylistic principles for transforming technically dense or draft scientific manuscripts into clear, authoritative, high-impact papers. It complements `paper_writing_style_guide.md`, `anti_llm_style_guide.md`, and `lint_manuscript_style.py` by focusing on **narrative architecture, biological grounding, analytical judgment, and reader comprehension**, in full alignment with **ISO 24495-3:2026 (*Plain language — Part 3: Science writing*)**.

---

## 1. Ground Every System in Biological Stakes Before Introducing Tools or Numbers

### The Failure Mode
Draft manuscripts routinely open a Results subsection or case study by dropping database accessions, sample sizes, software names, and naked gene symbols on the reader cold:
> *Bad:* "We next analyzed PRJEB86181 ($n = 2$ vs. $n = 3$ replicates) using `nf-core/rnaseq` and `DESeq2`. The original study reported that *geneA* was downregulated ($\log_2\text{FC} = -2.3$), *geneB* was upregulated, and *geneC* was unexpressed."

To any reader outside that narrow organismal subfield, this paragraph is meaningless noise. They do not know what the organism does, why the experiment was performed, what the genes encode, or why the direction of change matters.

### The Editorial Rule ("Define-in-Stride" Biological Breadcrumbs)
Whenever a new organism, clinical cohort, experimental assay, or molecular target enters the narrative, orient the general life-science reader *in stride* using compact appositives before reporting pipeline steps or test statistics. Every empirical system requires three mandatory breadcrumbs:

1. **The Organismal / Clinical Stakes (Why this system exists in the paper):**
   - Add a 5–12 word appositive naming the disease, ecological role, or evolutionary puzzle (*"...in the foodborne pathogen X, which causes diarrheal illness by secreting pore-forming toxins in the gut"*; *"...in the airborne mold Y, a leading cause of invasive fungal mortality where frontline azole resistance is rising"*; *"...across midguts and salivary glands of the mosquito vector Z—the two epithelial barriers traversed by malaria parasites during infection"*).
2. **The Baseline Experimental Logic (Why the original experiment was done and how):**
   - State the biological hypothesis the original authors tested, their experimental design, and their headline biological conclusion *before* introducing your reanalysis or method comparison.
3. **Functional Appositives for Every Focal Gene, Protein, or Locus:**
   - Never leave a gene or protein symbol naked on first mention. Attach its physiological role immediately (*"the primary pore-forming subunit `geneA`"*, *"the regulatory subunit `geneB`"*, *"the vascular smooth-muscle marker `geneC`"*).
   - Once the reader knows that `geneA` is a lethal pore-forming toxin and `geneB` is a cell-wall adhesin, a 5-fold repression of `geneA` carries immediate biological meaning.

---

## 2. Lead with "Why Do I Care?"—Never with Debug-Log Plumbing

### The Failure Mode
When describing computational pipelines, method validations, or replication audits, authors (and coding agents) often write Results prose that reads like an engineering commit log or troubleshooting diary:
> *Bad:* "When step A was connected to step B, the parser threw a collection-to-table type mismatch on the 5-column TSV, so we passed the lookup table into flag `--tx2gene` and ran a subset pilot that caught duplicate FASTA headers."

This buries the scientific point inside low-level plumbing. The reader does not care about file extensions or flag names in the Results section; they care about **validity, failure modes, and scientific consequences**.

### The Editorial Rule (Consequence-First Framing)
1. **Invert the sentence structure—lead with the scientific hazard:**
   - **Step 1 (The Principle / Risk):** State what scientific error happens when a pipeline lacks the feature or check you are demonstrating (*"Formal workflow validation prevents the silent scripting hacks that plague ad-hoc analyses..."*).
   - **Step 2 (The Mechanism in Plain English):** Explain how the check caught a structural or biological error before compute was wasted or data were corrupted.
   - **Step 3 (Relegate Plumbing to Methods):** Move exact file names, flag syntax, column indices, and wrapper parameters to the `Methods` section via a clean `(see Methods)` pointer.
2. **Test every technical sentence with the question: *"What happens to the biology if this step goes wrong?"***
   - If the answer is *"a gene disappears from the count matrix"* or *"damaged droplets pass quality control because mitochondrial reads are zeroed out,"* put **that biological consequence** in the main clause.

---

## 3. Judge Methodological Choices Directly and State Their Biological Trade-Offs

### The Failure Mode
Drafts frequently describe flawed analytical choices neutrally—leaving the reader to guess whether a choice is acceptable—or justify a better method purely on superficial grounds like runtime speed:
> *Bad:* "Pipeline A used a spliced aligner on the bacterial genome, whereas Pipeline B used pseudoalignment against the coding sequences, which ran in 40 seconds instead of 2 hours."

### The Editorial Rule (Direct Scientific Verdict + First-Principles Trade-Offs)
1. **Judge inappropriate methods directly:**
   - If a model or tool violates the biology of the organism or assay, state directly that the choice is **biologically inappropriate**, **suboptimal**, or **statistically misspecified**.
   - Explain *why* it is wrong on biological first principles (e.g., applying a eukaryotic spliced aligner to an intronless bacterial genome searches for nonexistent introns, risks spurious split-read alignments across repetitive loci, and wastes gigabytes of disk space on intermediate alignment files).
2. **Justify the superior method beyond "it's faster"—and state its boundary conditions:**
   - Speed is a bonus, not a scientific justification. Explain why the alternative method is **biologically or mathematically cleaner** for the problem at hand.
   - **State the caveats honestly:** Every method has assumptions. State what must be true for the method to hold (e.g., quantifying against annotated coding sequences is cleaner for intronless prokaryotes *provided* the focal genes do not suffer from overlapping operon UTR read-bleed and frameshift duplicate headers are resolved). Showing that you checked those boundary conditions builds immediate credibility with reviewers.

---

## 4. Explain the *Why* Behind Discrepancies, Not Just the *What*

### The Failure Mode
When a reanalysis, benchmark, or new model disagrees with a published result, authors often present the discrepancy as a flat "gotcha":
> *Bad:* "Our pairwise model missed 39% of the published differentially expressed genes. Inspecting the authors' supplementary table showed that every gene had the exact same `baseMean` across all four timepoints, proving they fitted one pooled 30-sample model."

A flat "gotcha" leaves two critical questions unanswered: *Why would the original authors do that?* and *What does that choice actually do to the statistics?*

### The Editorial Rule (The Three-Step Forensic Explanation)
Whenever you uncover an unstated analytical choice, filter, or discrepancy in prior work, unpack it in three steps:
1. **The Forensic Evidence (How you proved it):** Name the exact quantitative signature in the data that revealed the unstated choice (e.g., identical `baseMean` values across all contrasts; unmerged replicate rows in a peak table; a zeroed-out quality-control distribution).
2. **The Charitable Statistical/Biological Rationale (Why the choice was made):** Explain why a competent investigator would make that choice (e.g., in a time-course design with only 2 replicates per condition, pooling all 30 libraries into a single generalized linear model provides 25 residual degrees of freedom to stabilize dispersion estimates, boosts statistical power, and applies a uniform expression threshold across all timepoints).
3. **The Reproducibility Consequence (Why omitting it matters):** Show how leaving that single decision unstated in the Methods section causes any standard reproduction to appear to lose 40% to 50% of the published signal—and show quantitatively that restoring the exact model specification reconciles the results ($r > 0.999$).

---

## 5. Account for Numerical or Algorithmic Variance Transparently

### The Failure Mode
Reporting slightly different intermediate numbers across hardware architectures, random seeds, or execution branches without explanation:
> *Bad:* "The pipeline collapsed the 203 sequence clusters into 73 classes on the local CPU branch and 76 classes on the cloud GPU and CPU branches."

Left unexplained, a reviewer will immediately suspect a software bug, version mismatch, or non-reproducible pipeline.

### The Editorial Rule (Mechanism + Invariance Proof)
Whenever two valid runs produce slightly different intermediate counts (e.g., 73 vs. 76 clusters, or $86.46\%$ vs. $86.49\%$ coverage):
1. **Name the exact numerical mechanism in stride:** Explain why the minor divergence occurs (e.g., floating-point accumulation order in neural embedding inference across GPU/CPU architectures, greedy-clustering tie-breaking on borderline similarity scores, or stochastic $k$-means initialization).
2. **Prove that the biological punchline is invariant:** Immediately follow the intermediate count with the downstream scientific metric across all branches (e.g., *"Regardless of hardware branch, the biological conclusion was invariant: 21 core classes contained members from all three continents and accounted for 97.3% of the repertoire locally and 97.6% on cloud GPUs"*).

---

## 6. Let Benchmark Failures Speak Through Irony and Numbers—Not Snark

### The Failure Mode
When exposing a serious flaw in a competing tool or benchmark paper, authors often err in one of two directions:
- **Too timid:** Burying the flaw in euphemisms so the reader misses how badly the competing method failed.
- **Too hostile:** Using snarky or personal adjectives that make reviewers defensive.

### The Editorial Rule (Contrast Claim vs. Reality with Exact Metrics)
Let the juxtaposition between the competing work's stated premise and the empirical audit numbers deliver the punch:
1. **State the competing paper's own promise:** Note what the benchmark or tool was explicitly designed to demonstrate (e.g., *"a benchmark designed specifically to showcase automated reproducibility"*).
2. **State the factual discrepancy plainly:** Show what actually happened in the data (e.g., *"silently substituted a 1,000-cell tutorial demo file bundled in the repository for the 5,613-cell reference atlas cited in its Data Availability statement, omitting 82% of the data"*).
3. **Quantify both the failure and the rescue:** Give the exact performance on the flawed run ($r = 0.0861$, nearly uncorrelated with ground truth) alongside the exact performance once properly executed on the full dataset ($r = 0.2553$, a threefold gain). When the numbers are that stark, no rhetorical adjectives are needed.

---

## 7. Thread a Single Unifying Thesis ("Refrain") Across Multi-Part Results

### The Failure Mode
Papers that span multiple biological case studies, pathogen cohorts, or validation tiers often read like a stapled-together collection of mini-reports ("First we did bacteria. Then we did spatial mouse cortex. Then we did fungi. Then we did malaria...").

### The Editorial Rule (The Thematic Refrain)
1. **Establish a non-negotiable central thesis in the Introduction:** State clearly what structural problem in the field your work solves and what principle is required to solve it (e.g., *"Without complete workflow, tool, and dataset provenance on shared public infrastructure, autonomous analyses are scientifically unverifiable"*).
2. **Close every Results subsection by tying the empirical finding back to that refrain:**
   - Every case study must earn its place by proving a distinct aspect of the central thesis (e.g., Case 1 shows provenance catches bad tool selection before execution; Case 2 shows dataset provenance catches subsampled benchmark files; Case 3 shows workflow provenance diagnoses unstated statistical pooling; Case 4 shows public infrastructure scales to GPU discovery).
3. **State practical resource realities explicitly:** If your method or infrastructure runs on **free** public supercomputing, runs offline in a web browser in **under 10 seconds** without violating clinical privacy firewalls, or drops compute time from **48 hours of MCMC to 3 seconds**, state that practical reality clearly—because that is what determines real-world adoption.

---

## 8. ISO 24495-3:2026 Science Writing Mandate (Relevant, Findable, Understandable, Usable)

Every manuscript and scientific communication must satisfy the four governing principles of **ISO 24495-3:2026 (*Plain language — Part 3: Science writing*)** without sacrificing mathematical or biological rigor:

1. **Principle 1 — Relevant (Clause 5.1: Readers get what they need):**
   - **Audience Calibration Across Subfields (Clause 5.1.2):** Maintain a high domain floor on statistical and evolutionary fundamentals, but never assume readers know narrow organismal accessions, clinical cohorts, or gene symbols outside their specialty. Always provide the three "Define-in-Stride" biological breadcrumbs (Rule 1).
   - **Ethical & Boundary Transparency (Clause 5.1.5):** State model assumptions, failure modes, and sample sizes transparently without selective reporting or benchmark boosterism (Rule 3).
2. **Principle 2 — Findable (Clause 5.2: Readers can easily find what they need):**
   - **Front-Loaded Overviews & Consequence-First Structure (Clause 5.2.2):** Open paragraphs and subsections with the scientific takeaway or biological consequence rather than burying results inside pipeline troubleshooting logs (Rule 2).
   - **Progressive Disclosure Ordering (Clause 5.2.3):** Layer technical exposition in three ordered beats: (1) high-level biological/operational purpose $\rightarrow$ (2) conceptual or architectural mechanism $\rightarrow$ (3) exact mathematical parameterization or `Methods` implementation coordinates.
3. **Principle 3 — Understandable (Clause 5.3: Readers can easily understand what they find):**
   - **Indicate the Status of Information (Clause 5.3.2 — Epistemic Status Signaling):** Explicitly distinguish established empirical facts, closed-form mathematical derivations, pragmatic model approximations (*"Since all models are wrong..."*), and unproven hypotheses or candidate explanations (*"We hypothesize that..."*).
   - **One-Term-Per-Concept Consistency (Clause 5.3.3):** Use the exact same term and mathematical symbol for the same concept throughout the paper. Never cycle synonyms for stylistic variety ("elegant variation").
   - **Decompose Noun Strings & Enforce Acronym Discipline (Clause 5.3.3):** Break up dense stacks of four or more consecutive nouns using active verbs or prepositions. Define specialized acronyms on first use, and **never coin single-use acronyms**—if an abbreviation appears only once, write the full term out in plain text.
   - **Visual & Data Characterization (Clauses 5.3.4–5.3.6):** Ensure every figure, diagram, and table is accompanied by prose stating *what the visual pattern demonstrates scientifically* (not merely what variables are plotted), and report uncertainty alongside point estimates.
4. **Principle 4 — Usable (Clause 5.4: Readers can easily use the information):**
   - **Explicit Causal & Logical Connections (Clause 5.4.2):** State relationships explicitly (*because, therefore, consequently, provided that*) rather than leaving readers to infer how adjacent claims connect.
   - **Actionable Practitioner Guidance:** Conclude sections with concrete rules of thumb, explicit parameter thresholds where methods break down, and verifiable open-science coordinates.

---

## 9. Collaborative Section-by-Section Workflow & Deterministic Hygiene

When revising a full manuscript, never rewrite the entire document in a single opaque pass. Follow this disciplined workflow:

1. **Logical Section-by-Section Iteration:**
   - Revise and review in self-contained blocks:
     1. `Abstract` (verify with `lint_manuscript_style.py --abstract-only`)
     2. `Introduction`
     3. `Results` subsections (grouped 2–3 subsections at a time, including their accompanying `Figure` captions and `Tables` so prose and captions never drift out of sync)
     4. `Discussion`
     5. `Methods`
2. **Enforce Unhurried Compound-Complex Cadence & Paragraph Fullness:**
   - Build sustained, cohesive body paragraphs of **180–280 words (6–10 flowing sentences)** rather than choppy 100-word fragments.
   - Connect related clauses smoothly with subordinate conjunctions (*", whereas..."*, *", although..."*, *", because..."*) and occasional semicolons (*"; however,..."*), paced by concise declarative sentences (10–18 words; target 10–22% of all sentences, never artificial 3-to-6-word fragments).
   - Keep every sentence $\le 55$ words ($\le 42$ words in the Abstract) and maintain sentence-length standard deviation $\ge 6.5$ words.
   - Use natural conversational signposts (*"In other words,"*, *"More specifically,"*, *"For context,"*, *"In practice,"*, *"As one would expect,"*) so technical terms never compress into a telegraphic wall of nouns.
3. **Eliminate Lexical Tells While Preserving Natural Cohesion:**
   - Use `This/These + [noun]` openers naturally for inter-sentence cohesion (*"This assumption..."*, *"This approach..."*), while avoiding consecutive `This/These` sentence starts and keeping total usage $\le 12\%$ of sentences.
   - Avoid LLM clichés (`crucially`, `pivotal`, `paramount`, `landscape`, `tapestry`, `underscores`, `delve`, `seamless`, `intricate`) and keep `directly` to genuinely meaningful mathematical/physical uses.
   - Zero cliché trailing participial clauses (`, highlighting...`, `, demonstrating...`, `, underscoring...`). Turn them into subordinate clauses (*", which demonstrates that..."*) or separate declarative sentences.
4. **Final Verification Gate Before Commit / PR:**
   - Run `python3 zenodo/prompts/lint_manuscript_style.py` across the entire combined main text + captions + Methods and achieve **`[CLEAN]` (`0 errors, 0 warnings`)**.
   - Cross-check every `\cite{...}` key against `.bib` and every `\ref{...}` against `\label{...}` (zero missing citations, zero broken cross-references).
   - Compile the PDF via `latexmk -pdf` to verify clean typesetting before committing to a branch and opening a Pull Request.
