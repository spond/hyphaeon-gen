# HyphAeon-Gen

**Amortized reversible codon-level epistatic evolutionary landscapes (`Rungs 0–4 Sparse-J`).**

`HyphAeon-Gen` (~`1.4M` trainable parameters) maps any homologous in-frame coding nucleotide alignment and phylogeny—in a single zero-shot forward pass, without per-gene retraining—to an explicit, microscopically reversible continuous-time Markov generator over all $61^L$ sense-codon sequences:

$$E(\mathbf{s}) = \sum_{i=1}^{L} \rho_i\, w_i(a_i) + \sum_{(i,j)\in\mathcal{E},\,i<j} J_{ij}(a_i, a_j)$$

paired with an empirical per-gene `CF3x4 + 1H/2H/3H MultiHit` neutral DNA mutation baseline and a smoothly bounded fourth-order Kimura–Halpern–Bruno fixation law $\phi(\Delta E)$.

---

## Nested 6-Rung Evolutionary Hierarchy

| Rung | Model | Free Tree Params | Biological Processes Captured |
| :--- | :--- | :---: | :--- |
| **Rung 0** | `MG94 + CF3x4 + MultiHit` | $2$ (`c_tree, omega_0`) | Nucleotide mutation bias, genetic-code degeneracy, multi-nucleotide hits, uniform $\omega_0$ |
| **Rung 1** | `+ Sitewise FEL` | $2L + 1$ | Per-site synonymous rate $\alpha_i$ and nonsynonymous/synonymous ratio $\omega_i$ |
| **Rung 2a** | `+ K=4 Dispersed ESM-2` | $3$ (`c_tree, beta_0, omega`) | Phylogenetically dispersed (`K=4` medoid, ACL tree-weighted) `ESM-2 (650M)` amino-acid preferences |
| **Rung 2b** | `+ Sitewise ExcessFEL` | $2L + 2$ | Per-site residual turnover $\omega_{\mathrm{excess},i}$ after factoring out `ESM-2` purifying constraints |
| **Rung 3** | `HyphAeon-Gen Site` | $1$ (`c_tree`) | Zero-shot Empirical-Bayes update of site fields $w_i(a)$, rates $\alpha_i$, and excess diversifying turnover $\omega_{e,i} \ge 1$ |
| **Rung 4** | `HyphAeon-Gen Sparse-J` | $1$ (`c_tree`) | Zero-shot sparse symmetric $\pi_i$-centered rank-4 Potts couplings $J_{ij}(a,b)$, site attenuation $\rho_i$, and exact 61-state Hobolth–Stone coupled path-integral likelihood |

---

## Quickstart

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

### 2. Offline 3-Second Smoke Test (No External Downloads Needed)
```bash
hyphaeon-gen smoke-test
```
Verifies checkpoint loading (`checkpoints/hyphaeon_gen_v4_sparsej.pt`), $61^L$ microscopic detailed balance (`< 1e-12`), exact Felsenstein tree log-likelihoods on `examples/tpk1`, Hobolth–Stone coupled path-integral gain, coupled 64-taxon Gillespie simulation, and multi-mutant epistatic $\Delta\Delta E$ scoring.

### 3. Run on Any Coding Alignment (`FASTA` + Optional `Newick`)
```bash
hyphaeon-gen analyze \
  --fasta path/to/aligned_codons.fasta \
  --tree path/to/tree.nwk \
  --out-dir runs/my_gene
```
*(If `--tree` is omitted, `hyphaeon-gen` deterministically recovers a Saitou–Nei Neighbor-Joining phylogeny from pairwise JC69 codon distances. Add `--skip-fel` to skip classical per-site `FEL`/`ExcessFEL` optimization for `< 3 s` inference once `ESM-2` priors are cached.)*

Outputs written to `runs/my_gene/`:
- `summary.json` — Complete 6-rung log-likelihood, `LL/codon`, `AIC`, `BIC`, Hobolth–Stone coupled path-integral gain, $61^L$ detailed-balance check, and top epistatic pairs.
- `sites.csv` — 1-based codon coordinates, observed AA diversity ($N_{\mathrm{eff}}$), effective tree depth $T_{\mathrm{eff},i}$, `FEL` / `ExcessFEL` $(\alpha_i, \omega_i, p_i)$, `Rung 3` $(\alpha_i, \omega_{e,i}, \gamma_i, \eta_i)$, and `Rung 4` attenuation $\rho_i$ & active partner count.
- `epistatic_pairs.csv` — All active `Sparse-J` coupled pairs ranked by $\|J_{ij}\|_F$, with `ESM-2` contact score, tree-whitened co-evolution $z$-scores, compensatory & clash amino-acid state pairs, and Fitch phylogenetic multi-origin branch co-substitution counts + Fisher exact p-values.
- `landscape.npz` & `tree.nwk` — Serialized $(w_i, \rho_i, J_{ij}, Q_{\mathrm{syn}}, Q_{\mathrm{nsyn}}, \pi_{\mathrm{CF}})$ landscape for instant downstream simulation and variant scoring.

### 4. Simulate Alignments or Sample *De Novo* Equilibrium Sequences
```bash
# Coupled 61^L continuous-time Gillespie simulation down the phylogeny
hyphaeon-gen simulate --landscape runs/my_gene/landscape.npz --mode tree --out-fasta runs/my_gene/sim_tree.fasta

# Unconditioned stationary Boltzmann sampling s ~ pi_theta(s)
hyphaeon-gen simulate --landscape runs/my_gene/landscape.npz --mode denovo --n-samples 10 --out-fasta runs/my_gene/denovo.fasta
```

### 5. Score Single & Combinatorial Multi-Mutants
```bash
hyphaeon-gen score-variants \
  --landscape runs/my_gene/landscape.npz \
  --mutations "V45A,D118N,V45A:D118N"
```

> **Using an AI coding agent (Claude Code, Antigravity, Cursor, Codex)?** Point your agent at [`AGENT.md`](AGENT.md) for a complete autonomous testing, batch-scanning, and interpretation playbook.

---

## Licensing

- **Source Code (`LICENSE`):** [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/) (free for academic, university, non-profit, and peer-review research).
- **Trained Model Checkpoints (`LICENSE-WEIGHTS`):** [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial research use).
- **Commercial Licensing:** Available upon request — contact Sergei L. Kosakovsky Pond (`spond@temple.edu`).
