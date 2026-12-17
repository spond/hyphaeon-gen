# HyPhy 3 Implementation Spec Addendum: Optimizations, Rung 4 Decomposition, EB Baseline, & Epistatic ASR

**Base Specification:** `docs/HYPHY3_IMPLEMENTATION_REQUEST.md` (all core math and **Gates 1–8** remain unchanged and normative)  
**Target Repository:** `<HYPHY3_REPO>` (**STRICT RULE:** modify ONLY `<HYPHY3_REPO>`; NEVER touch legacy `<LEGACY_HYPHY_REPO>`.)  
**Reference Python Package:** `<HYPHAEON_GEN_REPO>` (`https://github.com/spond/hyphaeon-gen`, `v0.4.x`)

---

## Overview of Changes Relative to `HYPHY3_IMPLEMENTATION_REQUEST.md`

The base specification (`HYPHY3_IMPLEMENTATION_REQUEST.md`) already reflects the `v2` non-likelihood reporting contract for Rung 4 (`tree_total_ll: null`) and the converged `Rung 2a` golden likelihoods (`-13013.24` on `TPK1`, `-20054.47` on `FOXP3`). However, **six concrete updates and extensions**—arising from recent Python reference-engine optimizations, BARS review diagnostics, and Ancestral Sequence Reconstruction (ASR)—should be incorporated into the `<HYPHY3_REPO>` implementation:

1. **Schema & Provenance Sync (`hyphy3_landscape_v1` + `hyphaeon_gen_summary_v2`):** Support 4 added top-level keys in `hyphy3_landscape_v1` and emit SHA-256 input/landscape provenance + stage timings in `hyphy3 hyphaeon-gen` output JSON.
2. **Four C++20 Algorithmic Speed & Convergence Upgrades:** Mirror the Python PR optimizations (`src/hyphaeon_gen/inference.py`)—cached `[L, 61, 61]` eigensystems across 1D `c_tree` line searches, `LBFGSpp` (`L-BFGS-B`) for 3-parameter `Rung 2a`, deduplicated homogeneous eigensystems + batched grid pruning for `Rung 1 FEL`, and static uncoupled-site skipping + `std::lower_bound` categorical sampling in Hobolth–Stone uniformization.
3. **Mandatory Rung 4 Decomposition & Stratum Diagnostics:** Decompose `hobolth_stone_delta_nats` into analytical 1-body shifts (`onebody_mf_rho_delta_nats`, `onebody_medoid_delta_nats`) vs. `pure_dynamic_epistasis_delta_nats`, report bridge `ESS` by divergence stratum (`shallow` / `medium` / `deep`), and emit the exact 1-body-invariant sister-cherry chimera co-substitution work $W_{\mathrm{cherry}}$.
4. **Non-Neural Empirical-Bayes Alignment Baseline (`Rung 2c: EB-Dirichlet`, `--include-eb-baseline`):** Fast pure-C++20 $O(NL)$ alignment-count + `K=4` `ESM-2` Dirichlet-shrinkage baseline (`k = 1` scalar `c_tree`) separating simple column-count shrinkage from `HyphAeon`'s learned cross-site context.
5. **Evidence-Gated Pairwise Shrinkage for Ultra-Shallow Outbreaks (`--depth-gate-pairs`):** Optional $\eta_i \eta_j J_{ij}$ shrinkage using the exported `eta_evidence_gate` vector when analyzing intra-species outbreak alignments ($T_{\mathrm{eff}} \ll \tau_0$).
6. **Epistatic Ancestral Sequence Reconstruction & Branch Mutation-Order Posteriors (`--asr` / `hyphy3 asr --landscape`):** Exact `Rung 3` marginal + joint Pupko ASR across all internal nodes, `Rung 4` coupled Gibbs ancestral refinement with **"Epistatic Alt-All Clash"** detection, and Hobolth–Stone importance-weighted branch mutation-order posteriors $P(i \prec j \mid \hat{\mathbf{s}}_u, \hat{\mathbf{s}}_v, t_b)$, verified by **Gate 9**.

---

## 1. Schema & Provenance Sync (`preferences.hpp`, `hyphy_hyphaeon_gen.cpp`)

### 1.1 Additional Top-Level Fields in `hyphy3_landscape_v1`
The reference fixtures `examples/tpk1/tpk1_landscape.hyphy3.json` and `examples/foxp3/foxp3_landscape.hyphy3.json` now include four additional top-level keys alongside those listed in Section 3 of `HYPHY3_IMPLEMENTATION_REQUEST.md`:

```json
{
  "reference_taxon": "hg38",
  "reference_imputed_positions_1based": [],
  "c_tree_bridge_eval": 2.0297579786688784,
  "c_tree_r4_role": "medoid_context_site_independent_proxy"
}
```

**C++20 Loader Requirements (`LandscapePriors::from_json`):**
- Parse `reference_taxon` (`std::string`, default `""`), `reference_imputed_positions_1based` (`std::vector<int>`, default `{}`), and `c_tree_bridge_eval` (`Scalar`, fallback `c_tree_r3`).
- Ignore unknown optional metadata keys gracefully (do **not** reject `hyphy3_landscape_v1` files containing extra provenance keys).
- When `SQUINT` `slice_for_alignment(aln)` runs, filter and remap `reference_imputed_positions_1based` alongside `orig_codon_pos_1based`.

### 1.2 Provenance & Stage Timings in `hyphy3 hyphaeon-gen --output <out.HYPHAEON.json>`
Include a top-level `"provenance"` object and `"stage_timings_sec"` breakdown matching `hyphaeon_gen_summary_v2`:
- `"provenance"`: `hyphy3_version`, `alignment_path`, `alignment_sha256`, `tree_path`, `tree_sha256`, `landscape_path`, `landscape_sha256`, `ref_taxon_name`, `m_max`, `depth_gate_pairs_active` (`bool`), and `n_bridges`.
- `"stage_timings_sec"`: separate wall-clock seconds for `landscape_load_or_bridge_sec`, `rung0_to_2_sec`, `rung3_tree_mle_sec`, `rung4_hobolth_stone_bridges_sec`, and (when requested) `asr_sec`.

---

## 2. Four C++20 Algorithmic Speed & Convergence Upgrades (`rate_matrix.hpp`, `epistatic_landscape.hpp`)

### 2.1 Cache `[L, 61, 61]` Site Eigensystems Across 1D `c_tree` Optimization
In `Rung 3`, `Rung 2c (EB-Dirichlet)`, and the `Rung 4` medoid-context proxy (`w_eff_medoid`), the site generators $Q_i$ are **invariant** to the scalar tree-length multiplier $c_{\mathrm{tree}}$:
$$P_i(c_{\mathrm{tree}}\, t_b) = \operatorname{diag}(\pi_i^{-1/2})\, U_i \operatorname{diag}\!\big(e^{c_{\mathrm{tree}}\, t_b\, \lambda_i}\big) U_i^\top \operatorname{diag}(\pi_i^{1/2}).$$
- Compute `Eigen::SelfAdjointEigenSolver<Matrix61Codon::Base>` (or `Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor, 64, 64>`, respecting the genetic code's dynamic sense-codon count $K$) **exactly once per site** (`#pragma omp parallel for`) before running 1D Brent / Golden-section search on $\log c_{\mathrm{tree}} \in [\ln 0.05, \ln 20.0]$.
- Each function evaluation during `c_tree` optimization then performs only matrix-vector / matrix-matrix products over pre-factored $(U_i, \lambda_i)$, eliminating $\sim 17\times$ redundant eigendecompositions.

### 2.2 `LBFGSpp` (`L-BFGS-B`) Optimizer for 3-Parameter `Rung 2a` (`c_tree, beta_0, omega_2a`)
As noted in Gate 5 of `HYPHY3_IMPLEMENTATION_REQUEST.md`, naive 3D Nelder–Mead initialized near $\ln c_{\mathrm{tree}} \approx 0.0026$ stalls on `TPK1` and `FOXP3`.
- Include `"LBFGSB.h"` (`LBFGSpp`) and optimize $\boldsymbol{\theta} = (\ln c_{\mathrm{tree}}, \ln \beta_0, \ln \omega_{2a}) \in [\ln 10^{-3}, \ln 100.0] \times [\ln 10^{-4}, \ln 20.0] \times [\ln 10^{-4}, \ln 50.0]$ via `LBFGSpp::LBFGSBSolver<Scalar>` (matching Python `inference.py` bounds where $\beta_0$ reaches $> 5$).
- Within each gradient evaluation (`eps_fd = 1e-6`) at $(\beta_0, \omega_{2a})$, factorize the $L$ site eigensystems **once**, reuse that cached eigensystem for central finite differences in $\ln c_{\mathrm{tree}}$ ($\pm 10^{-6}$), and use forward differences ($+10^{-6}$, or backward at the upper bound) in $\ln \beta_0$ and $\ln \omega_{2a}$ (3 eigensystem sweeps total per L-BFGS-B evaluation).
- Retain a `NelderMeadND<3>` polish / multi-start fallback (`step = {0.35, 0.25, 0.35}`) if L-BFGS-B line search throws or fails to improve over seed probes. Verify convergence to Gate 5 (`-13013.24` on `TPK1`, `-20054.47` on `FOXP3`).

### 2.3 Homogeneous Eigensystem Deduplication & Batched Grid Pruning in `Rung 1 FEL` / `Rung 2b ExcessFEL`
- **Homogeneous `Rung 1 FEL` ($w_i = \mathbf{0}$):** Because $w_i \equiv \mathbf{0}$ across all $L$ sites, $Q_i(\alpha=1, \omega)$ depends only on the scalar $\omega$—not on site $i$. Perform **1** eigendecomposition per trial $\omega$ (instead of $L$, deduplicating identical codon columns), and evaluate the initial 15-point $\alpha$ grid in batched `[K, 15]` Felsenstein matrix-matrix passes per `(omega, site)` before per-site 2D refinement.
- **`Rung 2b ExcessFEL` ($w_i = \beta_0 w_{\mathrm{ESM},i}$):** Evaluate the initial 15-point $\alpha$ grid in batched `[K, 15]` Felsenstein passes across cached $\omega$ grid slices before per-site refinement.

### 2.4 Hobolth–Stone Uniformization Hot-Loop Optimizations
In `eval_hobolth_stone_sparsej`:
1. **Static Pure-R3 & Uncoupled-Site Bypass:** When $\deg(i) = 0$ and $\max_a |w_{\mathrm{R4,unary},i}(a) - w_{\mathrm{R3},i}(a)| < 10^{-12}$, $w_{\mathrm{loc},i}(b) \equiv w_{0,i}(b)$ for every sequence background $\mathbf{s}$, so both jump log-ratios and exit-rate shifts $\Delta\lambda_i(\mathbf{s})$ vanish identically (`0.0`). Exclude such pure-R3 static uncoupled sites from uniformization matrix construction (`R`, `u_vecs`, `SiteCache`) and bridge jump sampling altogether (still adding the exact analytical $\ln P_{0,i}(y_i \mid x_i, T)$ to the conditional pair likelihood). For uncoupled sites ($\deg(i) = 0$) where $\rho_i \neq 1$, keep the 61-entry lookup table `static_dlam_uncoupled[i][c]` precomputed once per run.
2. **Binary-Search Bridge State Sampling:** Sample both jump counts $N_i$ (`std::upper_bound`) and intermediate bridge codons $c_k$ by accumulating unnormalized weights into a stack buffer `double cdf[64]` and calling `std::lower_bound(cdf, cdf + K, u * cdf[K - 1])`.

---

## 3. Mandatory Rung 4 Decomposition, Stratum ESS, & Chimera Work (`epistatic_landscape.hpp`)

Because Rung 4 introduces **both** sitewise unary attenuation $\rho_i \in [0.55, 1.05]$ and pairwise couplings $J_{ij}$, `hyphy3 hyphaeon-gen` MUST decompose the held-out pair/cherry gain $\Delta\ln L_{\mathrm{HS}}$ into its exact 1-body and genuine dynamic-epistasis components (evaluated on the **exact same** stratified pairs and intersection columns $L_v$ at `c_tree_used = c_tree_r3`):

1. **Analytical 1-Body Mean-Field Shifts (`O(L_v)` closed form from precomputed eigensystems):**
   - `onebody_mf_rho_delta_nats`:
     $$\Delta \ln L_{\mathrm{1body,\rho}} = \sum_{(x,y)\in\mathcal{P}} \sum_{i \in L_v(x,y)} \Big[\ln P_{Q_i(\rho_i w_{\mathrm{R3},i})}(y_i \mid x_i, c_{\mathrm{tree,R3}} d_{xy}) - \ln P_{Q_i(w_{\mathrm{R3},i})}(y_i \mid x_i, c_{\mathrm{tree,R3}} d_{xy})\Big].$$
   - `onebody_medoid_delta_nats`: same formula substituting $w_{\mathrm{eff,med},i}$ (`w_eff_medoid` from `hyphy3_landscape_v1`) in place of $\rho_i w_{\mathrm{R3},i}$.
2. **Pure Dynamic Epistasis Component:**
   - `pure_dynamic_epistasis_delta_nats = hobolth_stone_delta_nats - onebody_mf_rho_delta_nats`
   - `pure_dynamic_over_medoid_delta_nats = hobolth_stone_delta_nats - onebody_medoid_delta_nats`
3. **Divergence-Stratified Bridge `ESS` (`ess_by_stratum`):**
   Report `{ "n_pairs", "mean_ess", "min_ess", "delta_nats", "pure_dynamic_delta_nats" }` separately for each patristic distance stratum:
   - `"shallow"`: $0 < d_{xy} \le 0.15$
   - `"medium"`: $0.15 < d_{xy} \le 0.35$
   - `"deep"`: $d_{xy} > 0.35$
4. **Exact One-Body-Invariant Sister-Cherry Chimera Work $W_{\mathrm{cherry}}$:**
   For every active coupled edge $(i, j) \in \mathcal{E}_{\mathrm{act}}$ and every evaluated pair $(x, y)$ where **both** sites are non-gap and differ in amino acid ($a_{x,i} \neq a_{y,i}$ and $a_{x,j} \neq a_{y,j}$), compute:
   $$W_{\mathrm{cherry}}(i, j; x, y) = \frac{1}{2}\Big[J_{ij}(a_{x,i}, a_{x,j}) + J_{ij}(a_{y,i}, a_{y,j}) - J_{ij}(a_{x,i}, a_{y,j}) - J_{ij}(a_{y,i}, a_{x,j})\Big].$$
   *(Mathematical property: adding any 1-body potentials $u_i(a) + v_j(b)$ to $J_{ij}(a,b)$ cancels identically in $W_{\mathrm{cherry}}$, making $W_{\mathrm{cherry}} > 0$ a pure second-order signature that natural sister lineages avoid low-fitness cross-chimeras.)*  
   Emit both sampled-pair (`mean_cherry_chimera_work_W`, `n_double_var_coupled_cherry_events`) and true phylogenetic sister-cherry (`true_sister_cherry_chimera_work_W`, `n_true_sister_double_var_events`) statistics in `Rung4_HyphAeon_SparseJ`. Add `n_cherry_events` and `mean_cherry_chimera_work_W` to each edge record in `epistatic_pairs` (serializing `mean_cherry_chimera_work_W: null` when `n_cherry_events == 0`).

---

## 4. Non-Neural Empirical-Bayes Alignment Baseline (`--include-eb-baseline`)

Add optional CLI flag `--include-eb-baseline` to `hyphy3 hyphaeon-gen`, inserting **`Rung2c_EB_Dirichlet`** (`k = 1` fitted scalar `c_tree`, zero neural parameters beyond `K=4` `ESM-2` `w_esm`) between `Rung 2b` and `Rung 3`:

1. Using the full $N\times N$ patristic distance matrix $D$, `bundle.tree`, and valid-codon mask `valid[L, N]`, compute all-leaf `ACL` weights $w^{\mathrm{ACL}}_{i, t}$ (Section 2.6 of base spec applied to all $N$ taxa) and exact $O(NL)$ sitewise effective tree depth $T_{\mathrm{eff}, i}$ directly on `bundle.tree` (sum of branch lengths over edges whose subtree contains $\ge 1$ valid and $\ge 1$ invalid/other valid leaves, i.e., $1 \le \mathrm{sub\_cnt}_i(u) < n_{\mathrm{valid},i}$; `0.0` if $<2$ valid leaves).
2. Form the tree-weighted empirical amino-acid distribution $p_{\mathrm{ACL}, i}(a) = \sum_{t:\,\mathrm{aa}(s_{t,i})=a} w^{\mathrm{ACL}}_{i,t}$ (normalized over $a \in \{0,\dots,19\}$) and the `ESM-2`-tilted prior $p_{0, i}(a) \propto \pi_{\mathrm{AA}}(a)\exp(\beta_0\, w_{\mathrm{ESM}, i}(a))$.
3. With frozen LCO-calibrated conjugate Empirical-Bayes constants $\beta_0 = 0.8409375$ (`calib.beta_0`), $\gamma_{\mathrm{EB}} = 1.0$, $\tau_{\mathrm{EB}} = 0.01832$, and $\alpha_{\mathrm{EB}} = 14.51$:
   $$p_{\mathrm{post}, i}(a) = \frac{T_{\mathrm{eff}, i}\, p_{\mathrm{ACL}, i}(a) + \alpha_{\mathrm{EB}}\, p_{0, i}(a)}{T_{\mathrm{eff}, i} + \alpha_{\mathrm{EB}}}, \qquad \ell_i(a) = \ln p_{\mathrm{post}, i}(a) - \ln \pi_{\mathrm{AA}}(a) - \frac{1}{20}\sum_{b=0}^{19}\ln\frac{p_{\mathrm{post}, i}(b)}{\pi_{\mathrm{AA}}(b)},$$
   $$\tilde{w}_i^{\mathrm{EB}}(a) = \beta_0\, w_{\mathrm{ESM}, i}(a) + \frac{T_{\mathrm{eff}, i}}{T_{\mathrm{eff}, i} + \tau_{\mathrm{EB}}}\Big[\gamma_{\mathrm{EB}}\, \ell_i(a) - \beta_0\, w_{\mathrm{ESM}, i}(a)\Big], \qquad w_i^{\mathrm{EB}}(a) = \tilde{w}_i^{\mathrm{EB}}(a) - \frac{1}{20}\sum_{b=0}^{19}\tilde{w}_i^{\mathrm{EB}}(b).$$
4. Set $\alpha_i = 1.0$, $\omega_i = 1.0$ (matching the LCO-calibrated `eb_2p_conjugate` specification in `eval_bars_controls_100gene.py`), fit the single scalar `c_tree` via cached-eigensystem 1D Brent search over $[\ln 0.05, \ln 20.0]$, and report `tree_total_ll`, `tree_ll_per_codon`, `n_fitted_params = 1`, `aic`, and `bic`.

---

## 5. Evidence-Gated Pairwise Shrinkage for Ultra-Shallow Outbreaks (`--depth-gate-pairs`)

On ultra-shallow intra-species outbreak alignments (e.g., SARS-CoV-2 Spike, where $T_{\mathrm{eff}, i} \ll \tau_0 \approx 0.838$ so $\eta_i = T_{\mathrm{eff},i}/(T_{\mathrm{eff},i}+\tau_0) < 0.15$), zero-shot structural priors can over-couple contact pairs that have experienced zero compensatory co-substitutions, inflating single-step variant fitness penalties.

Add `--depth-gate-pairs <off|auto|on>` (default: `off`; `auto` activates when $\operatorname{median}_i(\texttt{eta\_evidence\_gate}[i]) < 0.25$):
- When active, apply the transformation idempotently inside `LandscapePriors::apply_depth_pair_gate(mode)`:
  $$J_{ij}^{\mathrm{gated}}(a, b) = \eta_i\, \eta_j\, J_{ij}(a, b), \qquad \alpha_{\mathrm{sym}, e}^{\mathrm{gated}} = \eta_i\, \eta_j\, \alpha_{\mathrm{sym}, e}, \qquad \|\cdot\|_F^{\mathrm{gated}} = \eta_i\, \eta_j\, \|\cdot\|_F,$$
  interpolate unary attenuation toward Rung 3 proportionally to each site's mean incident gating:
  $$\rho_i^{\mathrm{gated}} = 1.0 - \bar{\eta}_{\mathcal{N}(i)}\,(1.0 - \rho_i), \qquad \bar{\eta}_{\mathcal{N}(i)} = \frac{1}{|\mathcal{N}(i)|}\sum_{j\in\mathcal{N}(i)} \eta_i \eta_j \quad (\text{or } 0 \text{ if } \mathcal{N}(i)=\emptyset),$$
  and update $w_{\mathrm{R4,unary}, i}^{\mathrm{gated}} = \rho_i^{\mathrm{gated}}\, w_{\mathrm{R3}, i}$ and $w_{\mathrm{eff,med}, i}^{\mathrm{gated}} = w_{\mathrm{R4,unary}, i}^{\mathrm{gated}} + \bar{\eta}_{\mathcal{N}(i)}(w_{\mathrm{eff,med}, i} - w_{\mathrm{R4,unary}, i})$.
- Calling `apply_depth_pair_gate` inside `hyphaeon_gen::resolve_landscape` propagates gated parameters transparently to `hyphaeon-gen`, `esm-*`, `forecast`, `walrus`, Hobolth–Stone bridges, simulation, and ASR, recording `"depth_gate_pairs_active": true` in `"provenance"`.

---

## 6. New Capability: Epistatic Ancestral Sequence Reconstruction (`--asr` on `hyphy3 hyphaeon-gen`)

Because `HyphAeon-Gen` embeds neural inference inside an explicit reversible $61^L$ CTMC generator $E(\mathbf{s})$ rather than predicting ancestral states directly with a fixed-tree neural network, `HyPhy 3` can perform **exact Rung 3 ASR** and **coupled Rung 4 epistatic ASR** across arbitrary phylogenies ($N$ from 4 to $>10{,}000$ taxa) while ordering permissive vs. compensatory mutations along branches.

### 6.1 CLI Interface
- Within `hyphy3 hyphaeon-gen`:
  ```text
  --asr <out.asr.json> [--asr-fasta <out.ancestors.fa>] [--asr-gibbs-sweeps <12>] [--asr-order-bridges <128>]
  ```
  (Standalone `hyphy3 asr` is omitted because `hyphy3` exposes ASR directly through `hyphy3 hyphaeon-gen --asr`.)

### 6.2 `Rung 3` Exact Marginal & Joint Pupko ASR (`O(N * L * 61^2)`)
At converged `c_tree = c_tree_r3`, using the cached site eigensystems $(U_i, \lambda_i)$ (noting that `alpha_r3[i]` is already embedded in $Q_i$, so branch transition matrices evaluate $P_i(c_{\mathrm{tree}}\, t_b)$ without multiplying by $\alpha_i$ a second time):
1. **Upward (postorder) Felsenstein pass:** Compute conditional subtree likelihoods $L_{u, i}(c) = P(\mathbf{Y}_{u,i} \mid s_{u,i}=c)$ with standard log-scaling for underflow protection.
2. **Downward (preorder) pass:** Compute outside likelihoods $R_{u, i}(c)$ from parent/sibling subtrees (with $R_{\mathrm{root}, i}(c) = \pi_{\mathrm{R3}, i}(c)$) using prefix/suffix sibling message products (avoiding division by zero) and exact marginal codon posteriors at every internal node $u$:
   $$P_{\mathrm{R3}}(s_{u, i} = c \mid \mathbf{Y}_i) = \frac{R_{u, i}(c)\, L_{u, i}(c)}{\sum_{c'=0}^{K-1} R_{u, i}(c')\, L_{u, i}(c')}, \qquad P_{\mathrm{R3}}(a_{u, i} = a \mid \mathbf{Y}_i) = \sum_{c:\,\mathrm{aa}(c)=a} P_{\mathrm{R3}}(s_{u, i} = c \mid \mathbf{Y}_i).$$
3. **Joint MAP Reconstruction (`Pupko et al. 2000`):** Run standard 2-pass dynamic programming over the tree to obtain the exact joint maximum-a-posteriori codon states $\hat{s}^{\mathrm{R3,joint}}_{u, i}$ alongside marginal MAP states $\hat{s}^{\mathrm{R3,marg}}_{u, i} = \arg\max_c P_{\mathrm{R3}}(s_{u, i}=c \mid \mathbf{Y}_i)$ and amino-acid Shannon entropy $H_{u, i} = -\sum_{a=0}^{19} P_{\mathrm{R3}}(a_{u,i}=a\mid\mathbf{Y}_i)\ln P_{\mathrm{R3}}(a_{u,i}=a\mid\mathbf{Y}_i)$.

### 6.3 `Rung 4` Coupled Epistatic Refinement & "Epistatic Alt-All Clash" Detection
Independent site-by-site marginal MAP reconstruction can assemble **incompatible ancestral chimeras** at co-evolving contacts whenever two sites are each individually ambiguous and their marginal winners clash under $J_{ij}$.
1. **Clash Detection (`epistatic_clash_sites`):** Define node-level surrogate log-posterior in codon space:
   $$\mathcal{S}_u(\mathbf{c}_u) = \sum_{i=1}^{L} \Big[\ln P_{\mathrm{R3}}(s_{u, i} = c_{u, i} \mid \mathbf{Y}_i) + \big(w_{\mathrm{R4,unary}, i}(\mathrm{aa}(c_{u,i})) - w_{\mathrm{R3}, i}(\mathrm{aa}(c_{u,i}))\big)\Big] + \sum_{(i, j)\in\mathcal{E}_{\mathrm{act}}} J_{ij}\!\big(\mathrm{aa}(c_{u, i}), \mathrm{aa}(c_{u, j})\big).$$
   At each internal node $u$ and active edge $(i, j) \in \mathcal{E}_{\mathrm{act}}$, with baseline modal codons $\hat{c}_{u,i} = \hat{s}^{\mathrm{R3,marg}}_{u,i}$ ($\hat{a}_{u,i} = \mathrm{aa}(\hat{c}_{u,i})$), flag an **Epistatic Alt-All Clash** whenever:
   - $\min(H_{u,i}, H_{u,j}) > 0.10$, **and**
   - there exists a doubly alternative amino-acid pair $(a'_i, a'_j)$ with $a'_i \neq \hat{a}_{u,i}$, $a'_j \neq \hat{a}_{u,j}$, and $\min\!\big(P_{\mathrm{R3}}(a'_{u,i}=a'_i), P_{\mathrm{R3}}(a'_{u,j}=a'_j)\big) \ge 0.05$ whose modal codons $c^*(a') = \arg\max_{c:\mathrm{aa}(c)=a'} P_{\mathrm{R3}}(s_{u,\cdot}=c \mid \mathbf{Y}_\cdot)$ yield a joint 2-site gain $\Delta \mathcal{S}_u > 0.25$ nats over $(\hat{c}_{u,i}, \hat{c}_{u,j})$ (evaluated with the remaining $L-2$ sites fixed at $\hat{\mathbf{s}}^{\mathrm{R3,marg}}_u$, avoiding codon-degeneracy mismatch between summed AA vs. codon MAP).
2. **Coupled Coordinate Ascent (ICM) + Blocked Gibbs Sampling (`--asr-gibbs-sweeps 12`):**
   - At each internal node $u$ (parallelized across nodes via OpenMP), initialize $\mathbf{c}_u \leftarrow \hat{\mathbf{s}}^{\mathrm{R3,marg}}_u$, run deterministic Iterated Conditional Modes (ICM) sweeps updating each site $i$ with $\deg(i) > 0$ or $|w_{\mathrm{R4,unary},i} - w_{\mathrm{R3},i}| > 0$ to strictly maximize (`> 1e-14`) $\ln P_{\mathrm{R3}}(c \mid \mathbf{Y}_i) + [w_{\mathrm{R4,unary},i}(\mathrm{aa}(c)) - w_{\mathrm{R3},i}(\mathrm{aa}(c))] + \sum_{j\in\mathcal{N}(i)} J_{ij}(\mathrm{aa}(c), \mathrm{aa}(c_{u, j}))$ (`<= 12` sweeps) to obtain $\hat{\mathbf{s}}^{\mathrm{R4,MAP}}_u$.
   - Run `S = 64` Gibbs sweeps after `12` burn-in sweeps to estimate coupled node amino-acid marginals $\widehat{P}_{\mathrm{R4}}(a_{u, i} = a \mid \mathbf{Y})$.
   - *(Exactness invariant: when $J_{ij} \equiv 0$ and $w_{\mathrm{R4,unary}} \equiv w_{\mathrm{R3}}$, $\mathcal{S}_u(\mathbf{c}_u) \equiv \sum_i \ln P_{\mathrm{R3}}(c_{u,i}\mid\mathbf{Y}_i)$ identically in codon space, so $\hat{\mathbf{s}}^{\mathrm{R4,MAP}}_u \equiv \hat{\mathbf{s}}^{\mathrm{R3,marg}}_u$ and `0` clashes are flagged.)*

### 6.4 Branch Mutation-Order Posteriors $P(i \prec j \mid \hat{\mathbf{s}}_u, \hat{\mathbf{s}}_v, t_b)$
For every tree branch $u \to v$ (length $T_b = c_{\mathrm{tree,R3}}\, t_b$) and active edge $(i, j) \in \mathcal{E}_{\mathrm{act}}$ on which the reconstructed ancestor and descendant differ at **both** amino acids ($\hat{a}_{u, i} \neq \hat{a}_{v, i}$ and $\hat{a}_{u, j} \neq \hat{a}_{v, j}$):
1. Draw $M_{\mathrm{ord}}$ (`default = 128`, `--asr-order-bridges`) 61-state Hobolth–Stone endpoint-conditioned whole-sequence bridges $\mathcal{H}_m$ from $\hat{\mathbf{s}}^{\mathrm{R4,MAP}}_u$ to $\hat{\mathbf{s}}^{\mathrm{R4,MAP}}_v$ over $[0, T_b]$.
2. Define $t_{m, i}^* \in (0, T_b)$ canonically as the timestamp of the **last amino-acid-changing jump** at site $i$ along bridge $\mathcal{H}_m$ (the final absorption into derived AA $\hat{a}_{v, i}$, unique whenever $\hat{a}_{u, i} \neq \hat{a}_{v, i}$, with exact tie measure `0` a.s.), and similarly $t_{m, j}^*$ for site $j$. With normalized Radon–Nikodym bridge weights $\tilde{w}_m = W(\mathcal{H}_m)/\sum_{m'} W(\mathcal{H}_{m'})$, report:
   $$\widehat{P}(i \prec j \mid \hat{\mathbf{s}}_u, \hat{\mathbf{s}}_v, T_b) = \sum_{m=1}^{M_{\mathrm{ord}}} \tilde{w}_m\, \mathbb{I}[t_{m, i}^* < t_{m, j}^*], \qquad \widehat{P}(j \prec i) = 1 - \widehat{P}(i \prec j) - \widehat{P}_{\mathrm{tie}},$$
   together with branch `ESS`, intermediate-state energy contrast $\Delta E_{\mathrm{int}}(i\text{ first}) - \Delta E_{\mathrm{int}}(j\text{ first}) = [E(\hat{a}_{v,i}, \hat{a}_{u,j}) - E(\hat{a}_{u,i}, \hat{a}_{v,j})]$, and the neutral Rung-3 proposal ordering probability $P_0(i \prec j)$.

---

## 7. Additional CTest Acceptance Gate (`Gate 9` in `tests/hyphy_hyphaeon_gen_test.cpp`)

Append **Gate 9** to Gates 1–8 without altering any threshold in Gates 1–8:

### Gate 9: Rung 4 Decomposition, `EB-Dirichlet`, & Epistatic ASR Invariants
1. **Rung 4 Decomposition & $W_{\mathrm{cherry}}$ One-Body Invariance:**
   - Assert `std::abs((onebody_mf_rho_delta_nats + pure_dynamic_epistasis_delta_nats) - hobolth_stone_delta_nats) < 1e-12` and the exact analog for `onebody_medoid_delta_nats` + `pure_dynamic_over_medoid_delta_nats`, plus completeness of `ess_by_stratum` counts.
   - Perturb every active edge's $J_{ij}(a,b) \leftarrow J_{ij}(a,b) + u(a) + v(b)$ for arbitrary random vectors $u, v \in \mathbb{R}^{20}$ and assert both global and non-null per-edge $W_{\mathrm{cherry}}$ are invariant to `< 1e-13`.
2. **`EB-Dirichlet` Limiting Behavior & Depth-Gate Shrinkage:**
   - When $T_{\mathrm{eff}, i} = 0$, assert $w_i^{\mathrm{EB}} == \mathrm{center}(\beta_0 w_{\mathrm{ESM}, i})$ (`< 1e-12`).
   - With `k = 1` scalar `c_tree` ($\alpha_i = 1, \omega_i = 1, \tau_{\mathrm{EB}} = 0.01832, \alpha_{\mathrm{EB}} = 14.51$), assert on `FOXP3` that `Rung2c_EB_Dirichlet` `tree_total_ll` (`~ -19786.06`) lies strictly between `Rung 2a` (`-20054.47`) and `Rung 3` (`-18506.56`), and on `TPK1` that `Rung2c_EB_Dirichlet` (`~ -13103.94`) lies strictly above `Rung 1 FEL` (`-13110.85`) and below `Rung 3` (`-12374.29`).
   - Verify `apply_depth_pair_gate("auto")` leaves deep alignments unchanged (`median(eta) >= 0.25`) while synthetic shallow `eta_i` triggers shrinkage and `eta = 0` collapses $J_{ij} \to 0, \rho_i \to 1$.
3. **Epistatic ASR & Branch Mutation Ordering:**
   - On `TPK1`, assert $\max_{u, i} |\sum_{c=0}^{60} P_{\mathrm{R3}}(s_{u,i}=c \mid \mathbf{Y}_i) - 1.0| < 10^{-12}$ across all $N-1 = 63$ internal nodes and $L = 243$ sites.
   - When `alpha_sym`/`J_ij` are zeroed and `rho_i = 1.0` (`w_r4_unary = w_r3`), assert `Rung 4` ICM ancestral MAP sequence matches `Rung 3` marginal MAP codon-for-codon across all `63 x 243` internal node-sites (`0` differences, `0` flagged clashes).
   - Construct a 2-site synthetic branch test `GCT(A) -> GTT(V)` over $T_b = 0.25$ with $\alpha_1 = \alpha_2 = 1.0$, $\omega_1 = \omega_2 = 1.0$, symmetric site fields $w_1 = w_2 = \mathbf{0}$, and asymmetric intermediate coupling $J_{12}(V, A) = +2.5$ (permissive intermediate) vs. $J_{12}(A, V) = -6.5$ (deleterious intermediate) with $M_{\mathrm{ord}} = 256$: assert neutral proposal $P_0(1 \prec 2) \in [0.40, 0.60]$ while coupled Hobolth–Stone $\widehat{P}(1 \prec 2) > 0.88$.
