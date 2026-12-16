# AGENT.md — Autonomous Testing & Analysis Playbook for `HyphAeon-Gen`

This document is written specifically for an AI coding/research agent (Claude Code, Antigravity, Cursor, Codex, etc.) assisting a researcher in testing `HyphAeon-Gen` on custom coding-sequence alignments (viral, bacterial, eukaryotic, or mammalian).

Follow the steps below in order. Do **not** skip Step 1 (`smoke-test`) or Step 2 (input alignment hygiene).

---

## 1. Environment Setup & Instant Offline Verification (~3 seconds)

1. **Create or activate a Python >= 3.9 environment** with `numpy`, `scipy`, `torch >= 2.0`, and `fair-esm >= 2.0.0`:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -U pip
   pip install -e .
   ```
   *(If `torch` and `fair-esm` are already installed in an existing conda/venv environment on the machine, activate that environment and run `pip install --no-deps -e .` to avoid re-downloading PyTorch.)*

2. **Run the bundled offline smoke test first** (requires zero internet downloads; uses bundled `checkpoints/hyphaeon_gen_v4_sparsej.pt` and `examples/tpk1/`):
   ```bash
   hyphaeon-gen smoke-test
   ```
   **Expected assertions / reference numbers on `TPK1_smoke` (`L=243, N=64`):**
   - `61^L` microscopic detailed balance max error `< 1e-10` (`2.27e-13`).
   - `Rung0_MG94_CF3x4_MultiHit` Tree LogL `= -14576.99`.
   - `Rung2a_Dispersed_K4_ESM2` Tree LogL `= -13176.97`.
   - `Rung3_HyphAeon_Site` (1 tree-scale param) Tree LogL `= -12374.29`.
   - `Rung4_HyphAeon_SparseJ` Hobolth–Stone coupled path-integral gain `= +145.14` nats (`Tree LogL = -12229.15`, `807` active undirected edges), `mean_site_jsd = 0.0555` on forward 64-taxon Gillespie simulation, and `SMOKE TEST PASSED.`

   *(Optional Apple Silicon memory tuning if running large $L > 800$ or $N > 500$ alignments on macOS MPS: export `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` or pass `--device cpu` if GPU/MPS VRAM is constrained.)*

---

## 2. Input Alignment Hygiene Checklist (Check Before Running `analyze`)

`HyphAeon-Gen` operates on **codon-level** ($61 \times 61$) continuous-time Markov models. Before running `hyphaeon-gen analyze` on a user's dataset, verify:

1. **In-frame aligned coding nucleotides (`length % 3 == 0`):**
   - Sequences must all have the same aligned nucleotide length divisible by 3 (DNA `A/C/G/T` or RNA `A/C/G/U`).
   - **If the user gives unaligned coding FASTAs:** translate to amino acids (checking for internal frameshifts/stops), align proteins with `mafft --auto`, and thread the nucleotide triplets back onto the amino-acid alignment columns (codon-aware back-translation) before calling `hyphaeon-gen analyze`.
   - **If the user only has amino-acid alignments:** ask whether the corresponding nucleotide CDS FASTA is available; `HyphAeon-Gen`'s neutral `CF3x4 + MultiHit` clock and synonymous rate baseline $\alpha_i$ require nucleotide triplets (do **not** fabricate synthetic uniform back-translated codons without explicitly warning the user that synonymous rate calibration $\alpha_i$ and `FEL` $dN/dS$ will not reflect true synonymous divergence).
2. **Stop codons, gaps, and ambiguous bases:**
   - A trailing stop-codon column (`TAA`/`TAG`/`TGA` at the C-terminus) is automatically detected and stripped (`stripped_terminal_stop: true` in `summary.json`), while preserving exact 1-based codon numbering in `sites.csv` and `epistatic_pairs.csv`.
   - Alignment gaps (`---`), `NNN`s, or rare sequencing ambiguities are automatically marginalized via Felsenstein missing-data likelihoods (`L_leaf = 1`).
   - If `summary.json` reports a large `internal_stop_triplets_masked` count (`> 1%` of codons), warn the user that some sequences in the FASTA are out-of-frame or contain frameshift indels!
3. **Reference sequence (`Taxon 0`) convention:**
   - The **first sequence** in `--fasta` is used as the reference sequence for 1-based residue labels (`ref_aa`, `ref_codon`, and `score-variants` wild-type validation, e.g., `I143T`).
   - If the user cares about a specific reference strain (e.g., a vaccine strain, prototype isolate, or `WT` reference), place that sequence **first** in the FASTA before running `analyze`!
4. **Phylogenetic tree (`--tree`):**
   - Passing an ML Newick tree (`FastTree -nt -gtr` or `iqtree2`) via `--tree` is recommended when available. Leaf names in the Newick tree are matched against the **first whitespace-delimited token** of each FASTA header (`>strain_A metadata` $\to$ `strain_A`). Any extra leaves present in only one of FASTA/Newick are automatically pruned to the shared taxon intersection (requires $\ge 4$ shared taxa).
   - If no tree is available, simply omit `--tree`: `hyphaeon-gen` deterministically builds a JC69-corrected Saitou–Nei Neighbor-Joining tree and saves it to `<out_dir>/tree.nwk`.
5. **First-run `ESM-2 (650M)` download & caching:**
   - On the very first run on a new alignment (without a precomputed `--k4-cache`), `fair-esm` downloads `esm2_t33_650M_UR50D` (~2.5 GB, once per machine into `~/.cache/torch/hub/checkpoints/`) and evaluates $K = \min(4, N)$ phylogenetically dispersed medoid sequences strictly in `float32`.
   - Results are automatically cached to `<out_dir>/k4_esm2_cache.npz`, so re-running `analyze` on the same output folder takes `< 3 seconds`.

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
  - `predicted_damage_score`: $-\Delta E_{\mathrm{Rung\,4}}$ (higher = more evolutionarily deleterious; calibrated zero-shot pathogenicity proxy).

### Workflow C: Forward Coupled Tree Simulation or *De Novo* Equilibrium Sampling
```bash
# 1. Evolve synthetic coding sequences down the phylogeny from the coupled ancestral root posterior
hyphaeon-gen simulate \
  --landscape runs/target_protein/landscape.npz \
  --mode tree \
  --seed 42 \
  --out-fasta runs/target_protein/simulated_alignment.fasta

# 2. Sample unconditioned stationary Boltzmann equilibrium sequences s ~ pi_theta(s)
hyphaeon-gen simulate \
  --landscape runs/target_protein/landscape.npz \
  --mode denovo \
  --n-samples 20 \
  --out-fasta runs/target_protein/denovo_equilibrium.fasta
```

---

## 4. How to Interpret & Summarize Results for the Researcher

When presenting findings from `<out_dir>/` (`summary.json`, `sites.csv`, `epistatic_pairs.csv`), always inspect and report these four layers:

1. **Model Fit & Generalization (`summary.json` $\to$ `rungs`):**
   - Compare `BIC` and `tree_total_ll` across the ladder. Remember `HyphAeon-Gen` was trained **100% on mammalian alignments**; beating gene-specific $2L$-parameter `FEL` (`Rung1_Sitewise_FEL`) or `ExcessFEL` (`Rung2b_Sitewise_ExcessFEL`) with **1 tree-scale parameter** at `Rung 3` / `Rung 4` on a viral, bacterial, or plant alignment is a zero-shot out-of-distribution generalization test.
   - Check `hobolth_stone_delta_nats` and `hobolth_stone_mean_ESS`: positive `delta_nats` measures how much real coupled substitution trajectories along sister branches improve over site-independent `Rung 3`.

2. **Adaptive / Rapid-Turnover Hotspots Masked by Classical `dN/dS` (`sites.csv`):**
   - In conserved proteins (such as viral capsids or core enzymes), classical `FEL` (`fel_omega`) often estimates $\omega_i < 1$ even at genuine adaptive/antigenic/gatekeeper sites because strong amino-acid preference constraint depresses average whole-tree $dN/dS$.
   - Look for sites where **`r3_omega_e > 1.05`** (and/or **`excess_fel_omega > 1.0` with `excess_fel_lrt_pval < 0.10`**): these are positions evolving **faster at the amino-acid level than expected from their biophysical/structural fitness profile** (classic signature of immune escape, host-switching, vaccine reversion, or active functional turnover).
   - Inspect `r3_eta_evidence_gate` $\in [0, 1)$ and `r3_gamma_prior_weight`: shallow alignments (`t_eff -> 0`) shrink smoothly toward the `ESM-2` prior (`eta -> 0`), whereas deep/variable sites (`eta > 0.5`) allow phylogenetic evidence $\Delta h_i(a)$ to override `ESM-2` (crucial in disordered regions, viral loops, and lineage-specific motifs).

3. **Distinguishing True Multi-Origin Epistasis from Founder Drift (`epistatic_pairs.csv`):**
   - `epistatic_pairs.csv` ranks all active Rung-4 `Sparse-J` edges (`||J_ij||_F > 0`; typically ~80–85% of candidate edges are gated to exact `0.0`).
   - Cross-reference **`J_frobenius`** with the built-in Fitch phylogenetic branch co-substitution columns:
     - `n_branches_mut_i`, `n_branches_mut_j`: how many independent branches on the tree substituted site $i$ and site $j$.
     - `n_same_or_parent_child_co_mut` & `branch_co_mut_fisher_p`: how many times $i$ and $j$ co-substituted on the **same branch or consecutive parent $\to$ child branches** across the phylogeny.
     - **High-confidence biological epistasis hits** have **both** strong `J_frobenius` (e.g. top 15–30 pairs) **and** convergent multi-origin co-substitution (`n_same_or_parent_child_co_mut >= 2`, small `branch_co_mut_fisher_p`).
   - Also separate **direct 3D structural contacts** (`esm2_contact_prob > 0.3` or `seq_sep <= 5`) from **long-range allosteric / inter-subunit / quaternary interface couplings** (`esm2_contact_prob < 0.1` but `aeon_coevo_z >= 2.0` and high `J_frobenius` — e.g., homodimer/capsid protomer interfaces that monomer `ESM-2` cannot see in contact maps!).
   - Inspect `top_favorable_pairs` (e.g. `VI(+0.84);IL(+0.61)`) vs `top_clash_pairs` (e.g. `VD(-0.92)`) to explain the concrete biochemical compensation mechanism (charge-swap salt bridges, hydrophobic core volume swaps, loop-packing pairs).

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
pos_1based = z["orig_codon_pos_1based"]  # [L]
w_r3 = z["w_r3"]                          # [L, 20] Rung-3 site log-fitness fields (AA_ORDER = ACDEFGHIKLMNPQRSTVWY)
w_r4_unary = z["w_r4_unary"]              # [L, 20] Rung-4 attenuated unary fields (rho_i * w_r3)
j_src, j_dst, j_mats = z["j_src"], z["j_dst"], z["j_mats"]  # [E_active], [E_active], [E_active, 20, 20]
```
