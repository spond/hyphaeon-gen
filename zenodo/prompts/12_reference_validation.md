# Reference Integrity & Hallucination Prevention Directive
Authorial Standard: Dr. Sergei L. Kosakovsky Pond

Every scientific manuscript, grant application, or report generated in this workspace must strictly comply with the following reference validation and anti-hallucination mandates.

---

## 1. Zero-Hallucination Mandate
1. Zero Tolerance for Unverified Citations:
   - Every citation (`\cite{key}`) and bibliography entry (`\bibitem{key}` or `@article{key}`) must correspond to an authentic, peer-reviewed scientific publication or officially deposited preprint.
   - Fabricated titles, invented co-authors, misattributed journals, and synthetic volume/page coordinates are treated as critical integrity failures.
2. Title Paraphrasing Prohibition:
   - Citing a real paper with a paraphrased, altered, or hallucinated title is strictly prohibited. The cited title must match the official canonical title registered in CrossRef or NCBI PubMed.
3. Preprint and Archive Scrutiny:
   - Preprints (bioRxiv, medRxiv, arXiv, openRxiv) must specify the exact repository DOI and registered title.

---

## 2. Forensic CrossRef & PubMed/PMC Verification Pipeline
All references must be programmatically verified against official bibliographic databases using `validate_references.py`:
- CrossRef Works API: Resolves canonical metadata, DOIs, official titles, container titles, volumes, issues, and page ranges.
- NCBI PubMed / PMC E-utilities: Verifies biomedical literature, cross-referencing PMIDs, PMCID open-access records, and MeSH indexing.
- Persistent Local Cache: All network lookups are persistently cached in `~/.cache/reference_checker_cache.json` to enable rapid, rate-limited, zero-overhead re-auditing.

---

## 3. Discrepancy & Hallucination Severity Classification
The validator evaluates citations under three forensic thresholds:
1. `VERIFIED_CANONICAL`:
   - Title similarity >= 85% against CrossRef/PubMed canonical title.
   - Full BibTeX author list concordance: author count, every co-author surname, first given-name initial, suffix (`Jr.`, `III`, `IV`), and consortium/institutional authors (`{...Consortium}`) match official registry records.
   - Publication year matches within +/- 1 year.
   - DOI / PMID verified in official registry.
2. `VERIFIED_WITH_DISCREPANCIES` / `VERIFIED_WITH_MUTATED_TITLE`:
   - The paper exists, but title, author spelling, or year in the cited text deviates from the canonical record.
   - Must be corrected immediately using `--fix-tex` or canonical replacement.
3. `POTENTIAL_HALLUCINATION`:
   - Title and DOI fail resolution across CrossRef and PubMed/PMC, or author-journal-year fallback finds no matching work.
   - Flagged as a fatal error; manuscript cannot be finalized.

---

## 4. Citation Hygiene & Orphan Checks
1. No Orphaned Citations: Every `\cite{key}` appearing in prose, captions, or tables must have a corresponding entry in the bibliography.
2. No Unused References: Every entry in `\begin{thebibliography}` or `.bib` must be actively cited in the text. Dead or decorative references must be removed.

---

## 5. Automated Validation Gate & CLI Workflow
Before finalizing or compiling any manuscript, execute the strict reference audit:

```bash
# Run strict validation gate
python3 zenodo/prompts/validate_references.py --strict paper/phiX174_planetary_dms.tex

# Export clean verified BibTeX
python3 zenodo/prompts/validate_references.py --generate-bib paper/references_canonical.bib paper/phiX174_planetary_dms.tex
```

The manuscript gate is satisfied only when the report outputs:
`[PASS] All citations verified through CrossRef and PubMed/PMC records.`
with 0 discrepancies, 0 potential hallucinations, 0 orphaned citations, and 0 unused references.
