# AGENT.md — Autonomous Testing & Analysis Playbook for `HyphAeon-Gen`

This document is written specifically for an AI coding/research agent (Claude Code, Antigravity, Cursor, Codex, etc.) assisting a researcher in testing `HyphAeon-Gen` on custom coding-sequence alignments (viral, bacterial, eukaryotic, or mammalian).

Follow the steps below in order. Do **not** skip Step 1 (`smoke-test`) or Step 2 (input alignment hygiene).

---

## 1. Environment Setup & Offline Verification

1. **Create or activate a Python >= 3.9 environment** with `numpy`, `scipy`, `torch >= 2.0`, and `fair-esm >= 2.0.0`:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -U pip
   pip install -e ".[pretrained,test]"
   ```
   *(If `torch` and `fair-esm` are already installed in an existing conda/venv environment on the machine, activate that environment and run `pip install --no-deps --no-build-isolation -e .` to avoid re-downloading PyTorch.)*

2. **Run the bundled offline smoke test first** (requires zero internet downloads from a source checkout using bundled `checkpoints/hyphaeon_gen_v4_sparsej.pt` and `examples/tpk1/`; wheel installs without bundled weights automatically fetch and SHA-256-verify `hyphaeon_gen_v4_sparsej.pt` from `https://huggingface.co/sergeilkp/hyphaeon-gen`):
   ```bash
   hyphaeon-gen smoke-test
   ```
   **Expected regression gates on `TPK1_smoke` (`L=243, N=64`, ~10–25 s on CPU):**
   - Sampled 40-move `61^L` microscopic detailed balance max error `< 1e-12` (`~2.27e-13`).
   - `Rung0_MG94_CF3x4_MultiHit` Tree LogL `= -14576.99`.
   - `Rung2a_Dispersed_K4_ESM2` converged Tree LogL `= -12953.35` (`fit_status = "converged"`).
   - `Rung3_HyphAeon_Site` (1 tree-scale param) Tree LogL `= -12299.24`.
   - `Rung4_HyphAeon_SparseJ` `tree_total_ll = null` (`tree_likelihood_status = "unsupported"`), Hobolth–Stone coupled path-integral diagnostic `~ +140.5` nats (`64` bridges; `~ +141.5` nats at `32` bridges) across 16 distance-stratified tip pairs (`composite_diagnostic_nats ~ -12158.7`, `1,410` active undirected edges out of `2,092` retained candidates / `4,475` initial candidates, top active contact `C44–A45` with `||J||_F = 11.09`), `mean_site_jsd < 0.08` (`~0.053`) on forward 64-taxon Gillespie simulation, `C44A:A45V` double-mutant `epistatic_ddE_rung4 = +0.46655`, and `SMOKE TEST PASSED` (enforced even under `python -O`).

   *(Apple Silicon memory note: if running large $L > 800$ or $N > 500$ alignments on macOS and MPS memory is constrained, pass `--device cpu`. Do **not** set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`, as disabling PyTorch's MPS upper watermark risks system-wide macOS memory exhaustion.)*

---

## 2. Input Alignment Hygiene Checklist (Check Before Running `analyze`)

`HyphAeon-Gen` operates on **codon-level** ($61 \times 61$) continuous-time Markov models. Before running `hyphaeon-gen analyze` on a user's dataset, verify:

1. **In-frame aligned coding nucleotides (`length % 3 == 0`):**
   - Sequences must all have the same aligned nucleotide length divisible by 3 (DNA `A/C/G/T` or RNA `A/C/G/U`).
   - **If the user gives unaligned coding FASTAs:** translate to amino acids (checking for internal frameshifts/stops), align proteins with `mafft --auto`, and thread the nucleotide triplets back onto the amino-acid alignment columns (codon-aware back-translation) before calling `hyphaeon-gen analyze`.
   - **If the user only has amino-acid alignments:** ask whether the corresponding nucleotide CDS FASTA is available; `HyphAeon-Gen`'s neutral `CF3x4 + MultiHit` clock and synonymous rate baseline $\alpha_i$ require nucleotide triplets (do **not** fabricate synthetic uniform back-translated codons without explicitly warning the user that synonymous rate calibration $\alpha_i$ and `FEL` $dN/dS$ will not reflect true synonymous divergence).
2. **Stop codons, gaps, and ambiguous bases:**
   - Non-IUPAC characters raise an explicit `ValueError` (never silently masked as gaps).
   - Column filtering (stripping trailing stop columns and all-gap columns across the **retained** taxon set) runs *after* FASTA/tree taxon intersection, while preserving exact original 1-based alignment codon numbering (`orig_codon_pos_1based`) in `sites.csv`, `epistatic_pairs.csv`, and `score-variants`.
   - Alignment gaps (`---`), `NNN`s, or IUPAC ambiguities are marginalized via Felsenstein missing-data likelihoods (`L_leaf = 1`).
   - If `summary.json` reports a large `internal_stop_triplets_masked` count (`> 1%` of retained codons), warn the user that some sequences in the FASTA are out-of-frame or contain frameshift indels.
3. **Reference sequence (`--ref-taxon` / `Taxon 0`) convention:**
   - Pass `--ref-taxon <taxon_id>` to pin a specific focal reference sequence explicitly (if omitted, `hyphaeon-gen` defaults to the first FASTA sequence surviving tree intersection and records `ref_taxon` + `ref_imputed_sites` in `summary.json`).
   - If the reference sequence has a gap or stop at a queried site, `score-variants` refuses to score against a medoid-imputed wild type unless `--allow-imputed-ref` is explicitly supplied (`ref_sites_imputed: true`).
4. **Phylogenetic tree (`--tree`):**
   - Passing an ML Newick tree (`FastTree -nt -gtr` or `iqtree2`) via `--tree` is recommended when available. Newick trees are validated strictly (balanced parentheses, single root, finite non-negative explicit branch lengths unless `--allow-missing-branch-lengths`, no duplicate tips). Leaf names match the first whitespace-delimited token of each FASTA header (duplicate FASTA IDs fail unless `--dedupe-fasta-headers`). Taxa are intersected (requiring $\ge 4$ shared taxa).
   - If no tree is available, omit `--tree`: `hyphaeon-gen` deterministically builds a JC69-corrected Saitou–Nei Neighbor-Joining tree (failing if any taxon pair shares zero non-gap codons unless `--allow-disjoint-pairs`) and saves it to `<out_dir>/tree.nwk`.
5. **First-run `ESM-2 (650M)` download & input-verified caching:**
   - On the first run without a matching cache, `fair-esm` loads `esm2_t33_650M_UR50D` (~2.5 GB in `~/.cache/torch/hub/checkpoints/`) and evaluates $K = \min(4, N)$ phylogenetically dispersed medoids in `float32`.
   - Caches (`hyphaeon_k4_esm2_cache_v2`) bind a SHA-256 fingerprint of the retained alignment, taxon order, distance matrix, and medoid settings; mismatched caches raise `ValueError` unless `--overwrite-cache` is passed.

---

## 3. Core Workflows & Commands

### Workflow A: Full 6-Rung Evolutionary Analysis & Epistasis Discovery
```bash
hyphaeon-gen analyze \
  --fasta /path/to/alignment.fasta \
  --tree /path/to/tree.nwk \
  --out-dir runs/target_protein
```
- **Fast batch mode (`< 3 s` after `ESM-2` cache):** Add `--skip-fel` if you are scanning many genes/serotypes and only want `Rung 0`, `Rung 2a`, `Rung 3 (HyphAeon-Site)`, and `Rung 4 (HyphAeon Sparse-J)` without fitting classical $2L$-parameter `FEL`/`ExcessFEL` baselines.

### Workflow B: Scoring Specific Mutations, Escape Pathways, or Double-Mutant Cycles
Once `analyze` has written `runs/target_protein/landscape.npz`:
```bash
hyphaeon-gen score-variants \
  --landscape runs/target_protein/landscape.npz \
  --mutations "A45V,K120E,A45V:K120E" \
  --out-csv runs/target_protein/variant_scores.csv
```
- Multi-mutants can use `:`, `+`, or `/` separators (`A45V:K120E` or `A45V+K120E+D214N`).
- Codon numbers are **1-based alignment codon positions** matching `codon_1based` in `sites.csv`.
- Key output columns:
  - `delta_E_rung4_sparsej`: Total predicted evolutionary log-fitness shift $\Delta E$ (`> 0` favorable / compensatory, `< 0` deleterious).
  - `sum_single_delta_E_rung4`: Expected additive shift from the individual single mutations in the reference background.
  - `epistatic_ddE_rung4`: Pure non-additive pairwise coupling $\Delta\Delta E = \Delta E_{\mathrm{multi}} - \sum \Delta E_{\mathrm{single}}$ (`> 0` positive epistatic rescue / compensation; `< 0` synthetic incompatibility / clash).
  - `predicted_damage_score`: $-\Delta E_{\mathrm{Rung\,4}}$ (higher = more evolutionarily unfavorable relative to the focal reference background; this is an **uncalibrated** zero-shot ranking score, not a clinically calibrated pathogenicity probability).

### Workflow C: Forward Coupled Tree Simulation or Finite-Budget *De Novo* MH Sampling
```bash
# 1. Evolve synthetic coding sequences down the phylogeny (add --rung6 for vertebrate CpG suppression, RSCU, & branch GC3/gBGC drift)
hyphaeon-gen simulate \
  --landscape runs/target_protein/landscape.npz \
  --mode tree \
  --rung6 \
  --seed 42 \
  --out-fasta runs/target_protein/simulated_alignment.fasta

# 2. Sample coupled sequences targeting pi_theta(s) via single-site Metropolis-Hastings (--rung6-cds-only omits AA macrostates)
hyphaeon-gen simulate \
  --landscape runs/target_protein/landscape.npz \
  --mode denovo \
  --rung6 \
  --n-samples 20 \
  --out-fasta runs/target_protein/denovo_equilibrium.fasta
```

---

## 4. How to Interpret & Summarize Results for the Researcher

When presenting findings from `<out_dir>/` (`summary.json`, `sites.csv`, `epistatic_pairs.csv`), always inspect and report these four layers:

1. **Model Fit & Generalization (`summary.json` $\to$ `rungs`, schema `hyphaeon_gen_summary_v2`):**
   - Compare `BIC` and `tree_total_ll` across `Rungs 0–3` (where exact site-independent Felsenstein likelihoods are computed). Note that `Rung 3` fits 1 gene-specific scalar `c_tree` conditional on frozen pretrained mammalian weights (the complete 15,053-alignment `<30%`-identity train/val/test split manifest is bundled at `paper/data/toga_v4_splits_manifest.json.gz`), so `AIC`/`BIC` reflect per-gene optimized scalars rather than pretrained network degrees of freedom.
   - At `Rung 4`, `tree_total_ll`, `AIC`, and `BIC` are intentionally `null` (`tree_likelihood_status = "unsupported"`). Inspect `hobolth_stone_status`, `hobolth_stone_delta_nats`, `hobolth_stone_delta_se`, and `hobolth_stone_mean_ESS` separately: positive `delta_nats` measures coupled path-integral improvement over `Rung 3` across the sampled distance-stratified tip pairs (`composite_diagnostic_nats` is a descriptive sum, never a full-tree log-likelihood).

2. **Candidate Rapid-Turnover Sites (`sites.csv`):**
   - In conserved proteins, classical `FEL` (`fel_omega`, nominal 1-df $\chi^2$ `fel_lrt_pval` unadjusted for multiple testing across $L$ sites) often estimates $\omega_i < 1$ because strong amino-acid preference constraint depresses whole-tree $dN/dS$.
   - Sites with **`r3_omega_e > 1.05`** (and/or **`excess_fel_omega > 1.0`** with small nominal `excess_fel_lrt_pval`; verify after multiple-testing adjustment across sites) indicate elevated amino-acid turnover relative to the `ESM-2`/clade stationary profile—treat these as exploratory functional/antigenic hypotheses rather than proof of positive selection.
   - Inspect `r3_eta_evidence_gate` $\in [0, 1)$ and `r3_gamma_prior_weight`: shallow alignments (`t_eff -> 0`) shrink toward the scaled `ESM-2` prior (`eta -> 0`), whereas deeper/variable sites (`eta > 0.5`) weight alignment evidence $\Delta h_i(a)$ more heavily.

3. **Exploratory Co-Evolution & Epistasis Candidates (`epistatic_pairs.csv`):**
   - Candidate edges undergo two-stage sparsity: Stage 1 retains local backbone (`|i-j|<=2`), top-6 `ESM-2` contacts, and up to 4 whitened APC co-evolving pairs per site (`4,475 -> 2,092` retained undirected candidates on `TPK1`; `8,420 -> 4,040` retained on `FOXP3`), and Stage 2's rectified gate sets `~33–45%` of retained candidates (`~69–74%` of Stage-1 candidates; `1,410` active on `TPK1`, `2,214` active on `FOXP3`) to exact `0.0` while preserving conserved 3D contacts via $\pi$-gauge `ESM-2` contact distillation.
   - Cross-reference **`J_frobenius`** with the child-order-invariant plurality Fitch parsimony branch columns (which are `null` when tree polytomies make parsimony counts ambiguous):
     - `n_branches_mut_i`, `n_branches_mut_j`: inferred branch substitutions at sites $i$ and $j$.
     - `n_same_branch_co_mut` & `branch_co_mut_fisher_p`: nominal unadjusted one-sided Fisher exact p-value testing **strictly same-branch** co-substitution across tree branches (`n_same_or_parent_child_co_mut` adds consecutive parent $\to$ child branches as an exploratory descriptive count and is **not** the event tested by `branch_co_mut_fisher_p`).
     - Treat concordant high `J_frobenius` and recurrent multi-branch co-substitution as **associative/exploratory** hypotheses for structural compensation or functional coupling, not standalone proof of causal epistasis or episode timing.
   - Also check `esm2_contact_prob` vs `aeon_coevo_z` (note: `aeon_coevo_z` is clipped at `10.0`, indicated by `aeon_coevo_z_clipped = True`) and `top_favorable_pairs` / `top_clash_pairs`.

---

## 5. Direct Python API for Batch Scanning Multiple Alignments

When scanning a folder of many alignments (e.g. 10+ genes or viral serotypes), load `HyphAeon-Gen` **once** in Python so `ESM-2 (650M)` stays resident in memory across all alignments:

```python
from pathlib import Path
from hyphaeon_gen import (
    build_site_table,
    evaluate_alignment_ladder,
    extract_epistatic_pairs,
    extract_k4_esm2_and_graph,
    infer_sparsej_landscape,
    load_hyphaeon_gen,
    prepare_alignment_bundle,
    save_landscape_artifact,
)

models = load_hyphaeon_gen(device="auto")

for fasta_path in sorted(Path("my_alignments").glob("*.fasta")):
    gid = fasta_path.stem
    tree_path = fasta_path.with_suffix(".nwk")
    out_dir = Path("runs") / gid

    bundle = prepare_alignment_bundle(
        str(fasta_path),
        tree_path=str(tree_path) if tree_path.exists() else None,
        gene_id=gid,
    )
    k4 = extract_k4_esm2_and_graph(
        gid,
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=out_dir / "k4_esm2_cache.npz",
    )
    land = infer_sparsej_landscape(bundle, k4, models)
    ladder = evaluate_alignment_ladder(bundle, land, models, run_fel=True, n_bridges=64)
    sites = build_site_table(bundle, land, ladder)
    pairs = extract_epistatic_pairs(bundle, land)
    save_landscape_artifact(out_dir, bundle, k4, land, ladder, sites, pairs)
    print(gid, ladder["rungs"]["Rung4_HyphAeon_SparseJ"])
```

### Reading Raw $20 \times 20$ $J_{ij}(a, b)$ Matrices from `landscape.npz`
```python
import numpy as np
from hyphaeon_gen.primitives import AA_ORDER

z = np.load("runs/target_protein/landscape.npz")
m_max = float(z["m_max"])                 # Fixation cap M_max (default 15.0, persisted in v2 archives)
pos_1based = z["orig_codon_pos_1based"]   # [L] original 1-based alignment codon positions
w_r3 = z["w_r3"]                          # [L, 20] Rung-3 site log-fitness fields (AA_ORDER = ACDEFGHIKLMNPQRSTVWY)
w_r4_unary = z["w_r4_unary"]              # [L, 20] Rung-4 attenuated unary fields (rho_i * w_r3)
j_src, j_dst, j_mats = z["j_src"], z["j_dst"], z["j_mats"]  # [E_active], [E_active], [E_active, 20, 20]
```
