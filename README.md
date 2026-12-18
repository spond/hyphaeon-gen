# HyphAeon-Gen

**Amortized reversible codon-level epistatic evolutionary landscapes (`Rungs 0–4 Sparse-J`).**

`HyphAeon-Gen` (`2.33M` stored float32 parameters across the Rung-3 `PhyloAxialTransformer` backbone and Rung-4 `Sparse-J` head; `~1.31M` in the Rung-4 head + backbone interface; exact Stage-A/B freeze manifest pending archival confirmation) maps any homologous in-frame coding nucleotide alignment and phylogeny—in a single zero-shot forward pass, without per-gene neural retraining—to an explicit, microscopically reversible continuous-time Markov generator over all $61^L$ sense-codon sequences:

$$E(\mathbf{s}) = \sum_{i=1}^{L} \rho_i\, w_i(a_i) + \sum_{(i,j)\in\mathcal{E},\,i<j} J_{ij}(a_i, a_j)$$

paired with an empirical per-gene stop-renormalized `F3x4`-style (`CF3x4` schema identifier) `+ 1H/2H/3H MultiHit` neutral DNA mutation baseline (normalized to `3.0` expected codon jump events per codon per unit branch length) and a smoothly bounded fourth-order Kimura–Halpern–Bruno fixation law $\phi(\Delta E)$.

---

## 6-Rung Evolutionary Ladder

*(Inclusion relations: `Rung 0` $\subset$ `Rung 1` and `Rung 2a` $\subset$ `Rung 2b`. `Rung 2a` is non-nested with respect to `Rung 1`; `Rung 3` and `Rung 4` fit 1 gene-specific tree-scale scalar `c_tree` conditional on frozen pretrained weights and per-gene empirical `CF3x4` frequencies. At `Rung 4`, exact $61^L$ whole-tree Felsenstein pruning is intractable, so `tree_total_ll`, `AIC`, and `BIC` are reported as `null` (`unsupported`) and coupled branch fit is evaluated via a separate Hobolth–Stone path-integral diagnostic.)*

| Rung | Model | Free Gene Params | Biological Processes Captured |
| :--- | :--- | :---: | :--- |
| **Rung 0** | `MG94 + CF3x4 + MultiHit` | $2$ (`c_tree, omega_0`) | Nucleotide mutation bias, genetic-code degeneracy, multi-nucleotide hits, uniform $\omega_0$ |
| **Rung 1** | `+ Sitewise FEL` | $2L + 1$ | Per-site synonymous rate $\alpha_i$ and nonsynonymous/synonymous ratio $\omega_i$ |
| **Rung 2a** | `+ K=4 Dispersed ESM-2` | $3$ (`c_tree, beta_0, omega`) | Phylogenetically dispersed (`K=4` medoid, ACL tree-weighted) `ESM-2 (650M)` amino-acid preferences |
| **Rung 2b** | `+ Sitewise ExcessFEL` | $2L + 2$ | Per-site residual turnover $\omega_{\mathrm{excess},i}$ after factoring out `ESM-2` purifying constraints |
| **Rung 3** | `HyphAeon-Gen Site` | $1$ (`c_tree`) | Zero-shot Empirical-Bayes update of site fields $w_i(a)$, rates $\alpha_i$, and excess diversifying turnover $\omega_{e,i} \ge 1$ |
| **Rung 4** | `HyphAeon-Gen Sparse-J` | $1$ (`c_tree`, proxy) | Zero-shot sparse symmetric $\pi_i$-centered rank-4 Potts couplings $J_{ij}(a,b)$, site attenuation $\rho_i$, and 61-state Hobolth–Stone coupled path-integral diagnostic across distance-stratified tip pairs |
| **Rung 4b** *(opt-in `--rung4b`)* | `Conserved-Contact Pathway` | $0$ | Alternative epistatic completion pathway when phylogenetic co-substitutions are sparse (`ReLU`-pruned ultraconserved cores/interfaces): Hoeffding-orthogonalized bidirectional `ESM-2` couplings, burial-screened one-sided steric clash, optional `--pdb` sidechain-orientation/holo/prosthetic-`HETATM` (`CRO`/`GYS`/`GDP`) + confidence-gated $(\phi,\psi)$ Ramachandran/H-bond/crowding potentials, and turnover-vetoed support separation |
| **Rung 5** *(opt-in `--rung5`)* | `ACL-EB + Assay Link g(E)` | $0$ | Downstream phenotype readout layer on top of `Rung 4/4b`: ACL inverse-Simpson effective-polymorphism shrinkage ($N_{\mathrm{eff},i} H_{\mathrm{ACL},i}$), gauge-invariant $(2/k)^\alpha$ multi-mutant unary scaling, 3-body clique $K_{ijk}$, and assay observation links (`proteolysis-floor`, `abundance-burial`, `survival-cliff`; see [`experiments/`](experiments/README.md)) |

---

## Quickstart

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[pretrained,test]"
```
*(Source checkouts bundle `checkpoints/hyphaeon_gen_v4_sparsej.pt` and `examples/`; wheel/sdist builds distribute Python code only so code (`LICENSE`) and non-commercial weight (`LICENSE-WEIGHTS`) terms stay cleanly separated. When running outside a source checkout, set `HYPHAEON_GEN_CHECKPOINT=/path/to/hyphaeon_gen_v4_sparsej.pt` or pass `--checkpoint`.)*

### 2. Offline Smoke & Numerical Regression Test (No External Downloads Needed)
```bash
hyphaeon-gen smoke-test
```
Verifies checkpoint loading (`checkpoints/hyphaeon_gen_v4_sparsej.pt`), sampled 40-move $61^L$ microscopic detailed balance (`< 1e-12`), exact Felsenstein tree log-likelihoods on `examples/tpk1` (`Rungs 0, 2a, 3`), 32-bridge Hobolth–Stone coupled path-integral gain (`Rung 4`), coupled 64-taxon Gillespie simulation, and multi-mutant epistatic $\Delta\Delta E$ scoring (~10–25 s on CPU; works identically under `python -O`).

### 3. Run on Any Coding Alignment (`FASTA` + Optional `Newick`)
```bash
hyphaeon-gen analyze \
  --fasta path/to/aligned_codons.fasta \
  --tree path/to/tree.nwk \
  --out-dir runs/my_gene
```
*(If `--tree` is omitted, `hyphaeon-gen` deterministically recovers a Saitou–Nei Neighbor-Joining phylogeny from pairwise JC69 codon distances. Add `--skip-fel --n-bridges 0` to skip per-site `FEL`/`ExcessFEL` optimization and bridge sampling for `< 3 s` cached Rung 3/4 inference after model load.)*

Outputs atomically staged and published to `runs/my_gene/`:
- `summary.json` (`hyphaeon_gen_summary_v2`) & `run_manifest.json` — Versioned 6-rung log-likelihoods (`Rungs 0–3`), `LL/codon`, `AIC`, `BIC`, Rung-4 Hobolth–Stone coupled path-integral diagnostic (with explicit `not_requested`/`no_observations`/`ok` status), sampled $61^L$ detailed-balance check, input/cache SHA-256 provenance, stage timings, and top epistatic pairs.
- `sites.csv` — 1-based original alignment codon coordinates, observed AA diversity ($N_{\mathrm{eff}}$), effective tree depth $T_{\mathrm{eff},i}$, `FEL` / `ExcessFEL` $(\alpha_i, \omega_i, p_i)$, `Rung 3` $(\alpha_i, \omega_{e,i}, \gamma_i, \eta_i)$, and `Rung 4` attenuation $\rho_i$ & active partner count.
- `epistatic_pairs.csv` — All active `Sparse-J` coupled pairs ranked by $\|J_{ij}\|_F$, with `ESM-2` contact score, tree-whitened co-evolution $z$-scores (capped at `10.0`, flagged via `aeon_coevo_z_clipped`), compensatory & clash amino-acid state pairs, and child-order-invariant plurality Fitch branch co-substitution counts + nominal same-branch Fisher exact p-values.
- `landscape.npz` (`hyphaeon_landscape_npz_v2`), `landscape.hyphy3.json` (`hyphy3_landscape_v1`), & `tree.nwk` — Serialized $(w_i, \rho_i, J_{ij}, Q_{\mathrm{syn}}, Q_{\mathrm{nsyn}}, \pi_{\mathrm{CF}}, M_{\max})$ landscape for downstream simulation and variant scoring.

### 4. Simulate Alignments or Sample *De Novo* Sequences via Coupled MH
```bash
# Coupled 61^L continuous-time Gillespie simulation down the phylogeny (initialized from coupled MH over a unary root surrogate)
hyphaeon-gen simulate --landscape runs/my_gene/landscape.npz --mode tree --out-fasta runs/my_gene/sim_tree.fasta

# Finite-budget single-site Metropolis-Hastings sampling targeting pi_theta(s) (default 80 sweeps/site from decoupled marginals)
hyphaeon-gen simulate --landscape runs/my_gene/landscape.npz --mode denovo --n-samples 10 --out-fasta runs/my_gene/denovo.fasta
```

### 5. Score Single & Combinatorial Multi-Mutants (`Rung 4` vs `Rung 4b + Rung 5`)
```bash
# Default Rung 4 Sparse-J evolutionary energy Delta E
hyphaeon-gen score-variants \
  --landscape runs/my_gene/landscape.npz \
  --mutations "V45A,D118N,V45A:D118N"

# With Rung 4b conserved-contact completion (--rung4b on `analyze`) + Rung 5 phenotype readout (--rung5):
hyphaeon-gen analyze --fasta path/to/aligned_codons.fasta --tree path/to/tree.nwk --rung4b --out-dir runs/my_gene_r4b
hyphaeon-gen score-variants \
  --landscape runs/my_gene_r4b/landscape.npz \
  --rung5 --observation-link proteolysis-floor \
  --mutations "V45A,D118N,V45A:D118N"
```
Empirical validation across 6 viral/mechanistic case studies and all 69 `ProteinGym v1.3` multi-mutant DMS assays (`1.84M` variants + `EpistasisBench`) is documented with self-contained alignments and tables in [`experiments/`](experiments/README.md).

> **Using an AI coding agent (Claude Code, Antigravity, Cursor, Codex)?** Point your agent at [`AGENT.md`](AGENT.md) for a complete autonomous testing, batch-scanning, and interpretation playbook.

---

## Licensing & Distribution Boundaries

- **Source Code & Tests (`src/`, `tests/`, `docs/` — `LICENSE`):** [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/) (academic, university, non-profit, and peer-review research). Distributed in both `sdist` and `wheel` builds along with `LICENSE` and `LICENSE-WEIGHTS` notices.
- **Trained Model Checkpoints (`checkpoints/*.pt` — `LICENSE-WEIGHTS`):** [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial research use). Omitted from `sdist` and `wheel` archives so Python software distribution remains decoupled from weight redistribution; point installed wheels at a local checkout via `HYPHAEON_GEN_CHECKPOINT` / `--checkpoint` (and `HYPHAEON_GEN_EXAMPLE_DIR` / `--example-dir` for `smoke-test`).
- **Source-Checkout Examples, Experiments & Manuscript Assets (`examples/`, `experiments/`, `paper/`):** Retained in the Git repository only (pruned from `sdist`/`wheel` via `MANIFEST.in`). Note that `examples/*/*_landscape.hyphy3.json` and `*_k4_esm2_cache.npz` contain model/checkpoint-derived parameters, and `LICENSE-WEIGHTS` includes upstream non-commercial usage language covering model weights and outputs; consult the upstream rights holder before redistributing `examples/`, `experiments/`, `paper/`, or commercializing outputs.
- **Commercial Licensing:** Available upon request — contact Sergei L. Kosakovsky Pond (`spond@temple.edu`).

## Citation

Kosakovsky Pond, S. L. & Frost, S. D. W. (2026). *Reversible Epistasis Unites Protein Language Models and Phylogenetics.* (`paper/main.pdf`).
