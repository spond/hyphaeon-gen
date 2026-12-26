# HyphAeon-Gen

**Amortized reversible codon-level epistatic evolutionary landscapes (`Rungs 0–4 Sparse-J`).**

> **Interactive Browser Suite (Zero Server Uploads):** [Live Workbench](https://spond.github.io/hyphaeon-gen/) · [9 Interactive Showcase Tutorials](https://spond.github.io/hyphaeon-gen/showcases.html) · [Plain-English Visual Explainer](https://spond.github.io/hyphaeon-gen/explainer.html) · [bioRxiv Preprint](https://www.biorxiv.org/content/10.64898/2026.12.21.775832v1) · [Paper PDF](paper/main.pdf)

`HyphAeon-Gen` (`2.38M` stored float32 parameters [`2,379,425` slots, excluding `147` registered buffer elements] across the Rung-3 `PhyloAxialTransformer` backbone and Unified Rank-6 Rung-4 `Sparse-J` head; `1.37M` [`1,365,419`] active trained parameters: `1,158,611` in Stage-A Rung 3 + `206,808` in Stage-B Rung 4) maps any homologous in-frame coding nucleotide alignment and phylogeny—in a single zero-shot forward pass, without per-gene neural retraining—to an explicit, microscopically reversible continuous-time Markov generator over all $61^L$ sense-codon sequences:

$$
E(\mathbf{s}) = \sum_{i=1}^{L} \rho_i w_i(a_i) + \sum_{(i,j) \in \mathcal{E},\ i < j} J_{ij}(a_i, a_j)
$$

paired with an empirical per-gene stop-renormalized `F3x4`-style (`CF3x4` schema identifier) `+ 1H/2H/3H MultiHit` neutral DNA mutation baseline (normalized to `3.0` expected codon jump events per codon per unit branch length) and a smoothly bounded cubic-order Kimura–Halpern–Bruno fixation law $\phi(\Delta E)$ ($O(\Delta E^4)$ departure near neutrality).

---

## Five-Level Evolutionary Hierarchy (Six Named Models + Optional Generative Rung 6)

> **Inclusion relations:** `Rung 0` $\subset$ `Rung 1` and `Rung 2a` $\subset$ `Rung 2b`. `Rung 2a` is non-nested with respect to `Rung 1`; `Rung 3` and `Rung 4` fit 1 gene-specific tree-scale scalar `c_tree` conditional on frozen pretrained weights and per-gene empirical `CF3x4` frequencies. At `Rung 4`, exact $61^L$ whole-tree Felsenstein pruning is intractable, so `tree_total_ll`, `AIC`, and `BIC` are reported as `null` (`unsupported`) and coupled branch fit is evaluated via a separate Hobolth–Stone path-integral diagnostic.

| Rung | Model | Free Gene Params | Biological Processes Captured |
| :--- | :--- | :---: | :--- |
| **Rung 0** | `MG94 + CF3x4 + MultiHit` | $2$ (`c_tree, omega_0`) | Nucleotide mutation bias, genetic-code degeneracy, multi-nucleotide hits, uniform $\omega_0$ |
| **Rung 1** | `+ Sitewise FEL` | $2L + 1$ | Per-site synonymous rate $\alpha_i$ and nonsynonymous rate $\beta_i = \alpha_i \omega_i$ (`FEL`) |
| **Rung 2a** | `+ K=4 Dispersed ESM-2` | $3$ (`c_tree, beta_0, omega`) | Phylogenetically dispersed (`K=4` medoid, midpoint-NJ ACL tree-weighted) `ESM-2 (650M)` amino-acid preferences |
| **Rung 2b** | `+ Sitewise ExcessFEL` | $2L + 2$ | Per-site residual turnover $\omega_{\mathrm{excess},i}$ after factoring out `ESM-2` purifying constraints |
| **Rung 3** | `HyphAeon-Gen Site` | $1$ (`c_tree`) | Zero-shot Empirical-Bayes update of site fields $w_i(a)$, rates $\alpha_i$, and excess diversifying turnover $\omega_{e,i} \ge 1$ |
| **Rung 4** | `HyphAeon-Gen Sparse-J` | $1$ (`c_tree`, proxy) | Zero-shot sparse symmetric $\pi_i$-centered rank-6 Potts couplings $J_{ij}(a,b)$, equilibrium-gated site attenuation $\rho_i$, and 61-state Hobolth–Stone coupled path-integral diagnostic across distance-stratified tip pairs |
| **Rung 6** *(generative)* | `CDS & Macrostate Naturalness` (`simulate --rung6`) | $0$ (empirical-Bayes) | Three-tier `site → F61 → DF61` synonymous `RSCU` (AA-marginal invariant), Hoeffding `C3pG1` junction coupling, reversible `5mCpG ↔ TpG/CpA` hypermutability, branch `GC3/gBGC` drift, and clade net-charge / hydropathy / disulfide `Cys`-parity macrostates |

---

## Quickstart

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[pretrained,test]"
```
> Source checkouts bundle `checkpoints/hyphaeon_gen_v4_sparsej.pt` and `examples/`; wheel/sdist builds distribute Python code only so code (`LICENSE`) and non-commercial weight (`LICENSE-WEIGHTS`) terms stay cleanly separated. When running from a wheel/sdist install without local weights, `hyphaeon-gen` automatically downloads and SHA-256-verifies `hyphaeon_gen_v4_sparsej.pt` from [`sergeilkp/hyphaeon-gen`](https://huggingface.co/sergeilkp/hyphaeon-gen) into `~/.cache/hyphaeon-gen/checkpoints/`; set `HYPHAEON_GEN_CHECKPOINT=/path/to/hyphaeon_gen_v4_sparsej.pt` or `--checkpoint` to override, or `HYPHAEON_GEN_OFFLINE=1` for air-gapped environments.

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
> If `--tree` is omitted, `hyphaeon-gen` deterministically recovers a Saitou–Nei Neighbor-Joining phylogeny from pairwise JC69 codon distances. Add `--skip-fel --n-bridges 0` to skip per-site `FEL`/`ExcessFEL` optimization and bridge sampling for `< 3 s` cached Rung 3/4 inference after model load.

Outputs atomically staged and published to `runs/my_gene/`:
- `summary.json` (`hyphaeon_gen_summary_v2`) & `run_manifest.json` — Versioned 6-rung log-likelihoods (`Rungs 0–3`), `LL/codon`, `AIC`, `BIC`, Rung-4 Hobolth–Stone coupled path-integral diagnostic (with explicit `not_requested`/`no_observations`/`ok` status), sampled $61^L$ detailed-balance check, input/cache SHA-256 provenance, stage timings, and top epistatic pairs.
- `sites.csv` — 1-based original alignment codon coordinates, observed AA diversity ($N_{\mathrm{eff}}$), effective tree depth $T_{\mathrm{eff},i}$, `FEL` / `ExcessFEL` $(\alpha_i, \omega_i, p_i)$, `Rung 3` $(\alpha_i, \omega_{e,i}, \gamma_i, \eta_i)$, and `Rung 4` attenuation $\rho_i$ & active partner count.
- `epistatic_pairs.csv` — All active `Sparse-J` coupled pairs ranked by $\lVert J_{ij} \rVert_F$, with `ESM-2` contact score, tree-whitened co-evolution $z$-scores (capped at `10.0`, flagged via `aeon_coevo_z_clipped`), compensatory & clash amino-acid state pairs, and child-order-invariant plurality Fitch branch co-substitution counts + nominal same-branch Fisher exact p-values.
- `landscape.npz` (`hyphaeon_landscape_npz_v2`), `landscape.hyphy3.json` (`hyphy3_landscape_v1`), & `tree.nwk` — Serialized $(w_i, \rho_i, J_{ij}, Q_{\mathrm{syn}}, Q_{\mathrm{nsyn}}, \pi_{\mathrm{CF}}, M_{\max})$ landscape for downstream simulation and variant scoring.

### 4. Simulate Alignments or Sample *De Novo* Sequences via Coupled MH
```bash
# Coupled 61^L continuous-time Gillespie simulation down the phylogeny (add --rung6 for CpG/RSCU/GC3 & macrostate naturalness)
hyphaeon-gen simulate --landscape runs/my_gene/landscape.npz --mode tree --rung6 --out-fasta runs/my_gene/sim_tree.fasta

# Finite-budget single-site Metropolis-Hastings sampling targeting pi_theta(s) (default 40 sweeps/site; pass --mh-sweeps 350 for full stationary mixing)
hyphaeon-gen simulate --landscape runs/my_gene/landscape.npz --mode denovo --rung6 --n-samples 10 --out-fasta runs/my_gene/denovo.fasta
```

### 5. Score Single & Combinatorial Multi-Mutants
```bash
hyphaeon-gen score-variants \
  --landscape runs/my_gene/landscape.npz \
  --mutations "V45A,D118N,V45A:D118N"
```

### 6. Zero-Server Browser Workbench (`docs/` + `wasm/`)
**Live Workbench:** [https://spond.github.io/hyphaeon-gen/](https://spond.github.io/hyphaeon-gen/)  
**Interactive Tutorial Showcases (9 Cases):** [https://spond.github.io/hyphaeon-gen/showcases.html](https://spond.github.io/hyphaeon-gen/showcases.html)  
**Plain-English Interactive Explainer:** [https://spond.github.io/hyphaeon-gen/explainer.html](https://spond.github.io/hyphaeon-gen/explainer.html)

Run full client-side codon alignment ([SQUINT](https://github.com/veg/squint)), Neighbor-Joining phylogeny induction ([BUSHWHACKER](https://github.com/veg/bushwhacker)), Felsenstein likelihood rungs (`R0 → R3`), Rank-6 `Sparse-J` co-evolution (`R4`), and `Rung 6` coding DNA generation inside any modern browser via Rust WebAssembly + `onnxruntime-web` (WebGPU / WASM):

```bash
# Serve the static web app locally (no backend server required)
python3 -m http.server -d docs 8080
# Open http://localhost:8080/ in Chromium/Safari/Firefox

# Optional: rebuild the Rust WASM core (docs/pkg/) from source
RUSTFLAGS="-C target-feature=+simd128" wasm-pack build wasm --target web --release --out-dir docs/pkg
rm -f docs/pkg/.gitignore
```

- **Codon-only inputs:** Accepts aligned or unaligned coding DNA FASTA (with optional Newick tree).
- **Browser ESM-2 tiers (cached in Browser Cache API):** `ESM-2 35M INT8` (~36 MB fastest fallback), `ESM-2 150M INT8` (~155 MB default), and `ESM-2 650M INT8` (~660 MB WebGPU opt-in), hosted on Hugging Face (`sergeilkp/hyphaeon-gen/onnx/`) and paired with compact `.hgw` Rung 3+4 checkpoints in `docs/weights/`.
- **Dual-Density UI:** Press `m` (or use `?mode=guided|pro`) to toggle between `Guided` 1-2-3 mode and the `Workbench` Master-Detail site matrix, synchronized 4-track inspector, `Sparse-J` contact heatmap, multi-mutant / CPD stack, and Rung 6 homolog generator.

> **Using an AI coding agent (Claude Code, Antigravity, Cursor, Codex)?** Point your agent at [`AGENT.md`](AGENT.md) for a complete autonomous testing, batch-scanning, and interpretation playbook.

---

## Licensing & Distribution Boundaries

- **Source Code & Tests (`src/`, `tests/`, `docs/` — `LICENSE`):** [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/) (academic, university, non-profit, and peer-review research). Distributed in both `sdist` and `wheel` builds along with `LICENSE` and `LICENSE-WEIGHTS` notices.
- **Trained Model Checkpoints (`checkpoints/*.pt` — `LICENSE-WEIGHTS`, hosted on Hugging Face at [`sergeilkp/hyphaeon-gen`](https://huggingface.co/sergeilkp/hyphaeon-gen)):** [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial research use). Omitted from `sdist` and `wheel` archives so Python software distribution remains decoupled from weight redistribution; wheel installs automatically fetch and SHA-256-verify `hyphaeon_gen_v4_sparsej.pt` (`e156d0c4f0f5a6373d10cdde2444d96f1423984cbb89346b8edaa6acaaf29802`) from [`https://huggingface.co/sergeilkp/hyphaeon-gen`](https://huggingface.co/sergeilkp/hyphaeon-gen) (or point at an offline file via `HYPHAEON_GEN_CHECKPOINT` / `--checkpoint`, and `HYPHAEON_GEN_EXAMPLE_DIR` / `--example-dir` for `smoke-test`).
- **Source-Checkout Examples & Manuscript Assets (`examples/`, `paper/`):** Retained in the Git repository only (pruned from `sdist`/`wheel` via `MANIFEST.in`). Note that `examples/*/*_landscape.hyphy3.json` and `*_k4_esm2_cache.npz` contain model/checkpoint-derived parameters, and `LICENSE-WEIGHTS` includes upstream non-commercial usage language covering model weights and outputs; consult the upstream rights holder before redistributing `examples/`, `paper/`, or commercializing outputs.
- **Commercial Licensing:** Available upon request — contact Sergei L. Kosakovsky Pond (`spond@temple.edu`).

## Citation

Kosakovsky Pond, S. L., Weaver, S. & Frost, S. D. W. (2026). *Reviving Phylogenetic Likelihoods to Beat Large Brute-Force Protein Models.* bioRxiv, <https://www.biorxiv.org/content/10.64898/2026.12.21.775832v1> (DOI: `10.64898/2026.12.21.775832`; [paper/main.pdf](paper/main.pdf)). Zenodo Replication Package: <https://doi.org/10.5281/zenodo.25498335>.
