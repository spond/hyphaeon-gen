# HyPhy 3 Implementation Request: Native Integration of `HyphAeon-Gen` (`Rungs 2a–4 Sparse-J`)

**Target Repository:** `<HYPHY3_REPO>` (**STRICT RULE:** modify ONLY `<HYPHY3_REPO>`; NEVER touch legacy `<LEGACY_HYPHY_REPO>`.)  
**Reference Python Package & Golden Test Data:** `<HYPHAEON_GEN_REPO>` (`https://github.com/spond/hyphaeon-gen`)  
**Engine Language & Build Constraints:** Modern C++20 (`Eigen` + `OpenMP` + `LBFGSpp` + `nlohmann::json` + `doctest`), zero `libtorch` C++ linkage, full Emscripten WebAssembly (`build-wasm`) compatibility preserved.

---

## 1. Executive Summary & Integration Goals

`HyphAeon-Gen` (`v0.4.0`, `v4 Sparse-J`, `1.4M` trainable parameters) maps any homologous in-frame coding alignment and phylogeny in a single zero-shot forward pass to an explicit, microscopically reversible $61^L$-state continuous-time Markov generator governed by:

$$E(\mathbf{s}) = \sum_{i=1}^{L} \rho_i\, w_i(a_i) + \sum_{(i,j)\in\mathcal{E},\,i<j} J_{ij}(a_i, a_j)$$

paired with an empirical per-gene `CF3x4 + 1H/2H/3H MultiHit` neutral DNA mutation baseline and an overflow-free fourth-order smoothly capped Kimura–Halpern–Bruno fixation law $\phi_{\mathrm{cap}}(\Delta E; M_{\max}=15.0)$.

Your task in `<HYPHY3_REPO>` is to implement native C++20 execution, selection testing, path-integral likelihood evaluation, coupled simulation, and variant/forecast scoring for `HyphAeon-Gen` while keeping neural inference cleanly isolated behind `hyphy-3`'s existing `posix_spawn` Python subprocess bridge + `nlohmann::json` artifact pattern (`esm_bridge.hpp` / `hyphaeon.hpp`).

Specifically, deliver **five cohesive capabilities**:
1. **Core Rate & Prior Upgrades (`preferences.hpp`, `esm_bridge.hpp`, `rate_matrix.hpp`):**
   - `K=4` phylogenetically dispersed MaxMin medoids + sitewise Altschul–Carroll–Lipman (`ACL`) tree-weighted `ESM-2` prior pooling (`--ref-mode k4_dispersed`, upgrading single-reference `map_root`/`consensus`).
   - Full `1H + 2H + 3H` MultiHit neutral codon mutation matrix (`Edge3NT` alongside existing `Edge` and `Edge2NT`) and the exact overflow-free fourth-order capped Kimura–Halpern–Bruno fixation law $\phi_{\mathrm{cap}}(\Delta E; M_{\max}=15.0)$.
   - Native `hyphy3_landscape_v1` JSON loader (`LandscapePriors`, backward-compatible superset of `hyphy3_site_priors_v1`) with full `SQUINT` `hierarchical_meta->orig_col_map` site **and active-edge** slicing.
2. **Subprocess Bridge (`include/hyphy/core/hyphaeon_gen_bridge.hpp`):**
   - Invokes `$HYPHY3_PYTHON` (default `python3`) running `python3 -m hyphaeon_gen.cli analyze --skip-fel --export-hyphy3-json ...` via `posix_spawn` (`#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)`), or loads a precomputed `--landscape <file.hyphy3.json>` directly in pure C++20 (works identically in native CLI, Python bindings `_hyphy3`, and `build-wasm`).
3. **Native C++20 Coupled Epistatic Kernel (`include/hyphy/analyses/epistatic_landscape.hpp`):**
   - Fast OpenMP + `Eigen` 1-scalar `c_tree` Felsenstein pruning for `Rung 3` (`w_r3`, `alpha_r3`, `omega_r3`) and medoid-context `Rung 4` (`w_eff_medoid`).
   - Exact OpenMP **61-state MultiHit Hobolth–Stone Uniformization Bridge Path-Integral Evaluator** with $O(\mathrm{degree})$ incremental local-field updates (`w_loc`), computing coupled branch/cherry log-likelihood gain $\Delta \ln L_{\mathrm{HS}}$ and effective sample size (`ESS`).
   - Exact **$61^L$ Coupled Continuous-Time Gillespie Tree Simulator**, **Ancestral-Root Coupled Metropolis–Hastings Sampler**, **De Novo Stationary Boltzmann Sampler**, **Fitch Branch Co-Substitution Counter + Fisher Exact Test**, and **Single/Multi-Mutant $\Delta E$ & Epistatic $\Delta\Delta E$ Scorer**.
4. **First-Class CLI Subcommand (`hyphy3 hyphaeon-gen`, `src/apps/hyphy_hyphaeon_gen.cpp`):**
   - Runs the nested 6-rung evolutionary ladder (`Rung 0 MG94+MultiHit`, `Rung 1 FEL`, `Rung 2a K=4 ESM-2`, `Rung 2b ExcessFEL`, `Rung 3 HyphAeon-Site`, `Rung 4 HyphAeon Sparse-J`), emits modern `HyPhy 3.0` JSON + self-contained HTML report (`--html`), and supports `--simulate`, `--denovo`, and `--mutations` / `--variants-csv`.
5. **Drop-In Integration Across Existing `hyphy-3` Analyses:**
   - `--hyphaeon-gen` / `--landscape <file.hyphy3.json>` accepted by `esm-fel`, `esm-busted`, `esm-meme`, `esm-relax`, and `esm-contrast-fel` (replacing frozen single-sequence `ESM-2` potentials with alignment-updated `Rung 3` $w_i(a)$ or context-averaged `Rung 4` $w_{\mathrm{eff},i}(a)$).
   - `hyphy3 forecast --landscape <file.hyphy3.json>`: incorporates pairwise couplings $J_{ij}(a,b)$ into local mutational fitness landscapes and multi-step codon trajectory probabilities.
   - `hyphy3 walrus --hyphaeon-gen` (`characterize.hpp` Stage 5 `--coevolution`): enriches heuristic co-evolution pairs with physical Potts coupling norms $\|J_{ij}\|_F$, compensatory state pairs, and Hobolth–Stone coupled likelihood gains.

---

## 2. Exact Mathematical Specification (Must Match Golden Fixtures)

All calculations in C++20 MUST run in `double` (`hyphy::core::Scalar`) precision.

### 2.1 Codon & Amino-Acid Indexing Convention
- **20 standard amino acids (`AA_ORDER`):**
  ```text
  0:A 1:C 2:D 3:E 4:F 5:G 6:H 7:I 8:K 9:L 10:M 11:N 12:P 13:Q 14:R 15:S 16:T 17:V 18:W 19:Y
  ```
  *(Matches `hyphy::core::Preferences::INDEX_TO_AA`.)*
- **61 Universal sense codons in `hyphy3_landscape_v1` (`sense_codons` array in JSON):**
  Ordered `TTT, TTC, TTA, TTG, TCT, ..., GGG` (excluding `TAA, TAG, TGA`). When mapping onto `hyphy::core::GeneticCode`, build a 61-element permutation table `json_codon_to_hyphy_codon[61]` by matching the 3-letter string `doc["sense_codons"][c]` against `gcode.sense_codons`! Do **not** assume identical codon array ordering without mapping through the 3-letter codon string.
- **Nucleotide order in `pi_pos_3x4_TCAG`:** Row `p in {0, 1, 2}` is codon position 1, 2, 3; column `n in {0:T, 1:C, 2:A, 3:G}` (remap to `hyphy::core`'s `A,C,G,T` index order when populating `pos_nuc_freqs`!).

### 2.2 Per-Gene Empirical `CF3x4` + `1H/2H/3H` MultiHit Neutral Baseline (`Q_mut`, `Q_syn`, `Q_nsyn`)
1. **Position-specific nucleotide frequencies $\pi_{\mathrm{pos}}[p, n]$ (`p in 0..2`, `n in {T,C,A,G}`):**
   Count observed nucleotides at codon position $p$ across all non-gap sense codons (`0 <= c < 61`) in the alignment, add pseudocount `1e-3` to every cell, and normalize each row $p$ to sum to `1.0`:
   $$\pi_{\mathrm{pos}}[p, n] = \frac{\mathrm{count}(p, n) + 10^{-3}}{\sum_{n'\in\{T,C,A,G\}} (\mathrm{count}(p, n') + 10^{-3})}.$$
2. **Stop-renormalized `F3x4`-style plug-in codon equilibrium $\pi_{\mathrm{CF}}(c)$ (`c in 0..60`, retained under schema key `pi_cf_61` / `CF3x4` for compatibility):**
   $$\tilde{\pi}_{\mathrm{CF}}(c) = \prod_{p=0}^{2} \pi_{\mathrm{pos}}[p, c_p], \qquad \pi_{\mathrm{CF}}(c) = \frac{\tilde{\pi}_{\mathrm{CF}}(c)}{\sum_{c'=0}^{60} \tilde{\pi}_{\mathrm{CF}}(c')}.$$
   *(Note: this is the standard stop-renormalized `F3x4` product-of-marginals plug-in estimator rather than iterative `CF3x4` fixed-point marginal correction; codon-position marginals under $\pi_{\mathrm{CF}}$ therefore differ from $\pi_{\mathrm{pos}}$ by ~0.02 due to excluded stop triplets.)*
3. **Reversible `1H + 2H + 3H` MultiHit off-diagonal neutral rates ($c \neq c'$):**
   Let $h(c, c') \in \{1, 2, 3\}$ be the nucleotide Hamming distance between codons $c$ and $c'$, and let $n_{\mathrm{ti}}(c, c') \in \{0, 1, 2, 3\}$ be the number of differing positions that are transitions (`A <-> G` or `C <-> T`). With multi-hit weights $w_1 = 1$, $w_2 = \delta_{2\mathrm{H}}$, $w_3 = \delta_{3\mathrm{H}}$ and transition/transversion ratio $\kappa_0$:
   $$\tilde{Q}_{\mathrm{mut}}(c, c') = w_{h(c,c')} \, \kappa_0^{\,n_{\mathrm{ti}}(c,c')} \prod_{p:\, c_p \neq c'_p} \pi_{\mathrm{pos}}[p, c'_p].$$
4. **Jump-event flux normalization to `3.0` expected codon jump events per codon per unit branch length:**
   $$Z_{\mathrm{mut}} = \sum_{c=0}^{60} \pi_{\mathrm{CF}}(c) \sum_{c' \neq c} \tilde{Q}_{\mathrm{mut}}(c, c'), \qquad Q_{\mathrm{mut}}(c, c') = \frac{3.0}{Z_{\mathrm{mut}}}\, \tilde{Q}_{\mathrm{mut}}(c, c').$$
   *(Note on units: each 1H, 2H, or 3H jump counts as 1 codon substitution event in $Z_{\mathrm{mut}}$ rather than being weighted by $h(c,c')$.)*
   Split off-diagonal entries into synonymous $Q_{\mathrm{syn}}(c, c') = Q_{\mathrm{mut}}(c, c')\,\mathbb{I}[\mathrm{aa}(c) = \mathrm{aa}(c')]$ and nonsynonymous $Q_{\mathrm{nsyn}}(c, c') = Q_{\mathrm{mut}}(c, c')\,\mathbb{I}[\mathrm{aa}(c) \neq \mathrm{aa}(c')]$.
   **Unit invariant:** $\max_{c,c'} |\pi_{\mathrm{CF}}(c) Q_{\mathrm{mut}}(c,c') - \pi_{\mathrm{CF}}(c') Q_{\mathrm{mut}}(c',c)| < 10^{-14}$.

### 2.3 Overflow-Free 4th-Order Capped Kimura–Halpern–Bruno Link $\phi_{\mathrm{cap}}(\Delta E; M_{\max})$
For fitness difference $d = \Delta E = E(\mathbf{s}') - E(\mathbf{s}) \in (-\infty, +\infty)$ and cap $M_{\max} = 15.0$, define $u = \frac{1}{2}|d| \ge 0$:
$$a(u) = \begin{cases}
e^{-u}\!\left(1 + \dfrac{u^2}{6} + \dfrac{u^4}{120}\right), & u < 10^{-4}, \\[8pt]
\dfrac{-\operatorname{expm1}(-2u)}{2u}, & u \ge 10^{-4},
\end{cases}
\qquad
b(u) = \frac{\big(-\operatorname{expm1}(-u)\big)^2}{M_{\max}}.$$
Then:
$$\phi_{\mathrm{cap}}(d) = \frac{d \ge 0 \ ? \ 1.0 : \exp(d)}{\sqrt{a(u)^2 + b(u)^2}}, \qquad \log \phi_{\mathrm{cap}}(d) = \min(d, 0.0) - \frac{1}{2}\log\!\big(a(u)^2 + b(u)^2\big).$$
**Exact mathematical invariants (must be asserted in `doctest`):**
- $\phi_{\mathrm{cap}}(0) = 1.0$, $\phi'_{\mathrm{cap}}(0) = 0.5$, $\lim_{d\to +\infty} \phi_{\mathrm{cap}}(d) = M_{\max} = 15.0$, $\lim_{d\to -\infty} \phi_{\mathrm{cap}}(d) = 0.0$.
- Because $a(u)$ and $b(u)$ are strictly even functions of $d$, $\log \phi_{\mathrm{cap}}(d) - \log \phi_{\mathrm{cap}}(-d) \equiv d$ holds to **IEEE-754 float64 machine precision (`< 1e-13`)** for all $d \in [-200, +200]$, with zero `NaN`/`Inf` even at $|d| = 10^4$.

### 2.4 Sitewise (`Rung 0–3`) and Coupled (`Rung 4 Sparse-J`) Codon Generators
- **Site-independent generator at site $i$ (`Rungs 0, 1, 2a, 2b, 3`) given site field $w_i \in \mathbb{R}^{20}$, synonymous rate $\alpha_i > 0$, and nonsynonymous multiplier $\omega_i > 0$:**
  - Site codon equilibrium: $\pi_i(c) \propto \pi_{\mathrm{CF}}(c) \exp\!\big(w_i(\mathrm{aa}(c))\big)$, normalized over $c \in \{0,\dots,60\}$.
  - Off-diagonal rate ($c \neq c'$):
    $$Q_i(c, c') = \alpha_i \Big[ Q_{\mathrm{syn}}(c, c') + \omega_i\, Q_{\mathrm{nsyn}}(c, c')\, \phi_{\mathrm{cap}}\!\big(w_i(\mathrm{aa}(c')) - w_i(\mathrm{aa}(c)); M_{\max}\big) \Big],$$
    with $Q_i(c, c) = -\sum_{c' \neq c} Q_i(c, c')$ and symmetric similarity matrix $S_i = \operatorname{diag}(\sqrt{\pi_i})\, Q_i\, \operatorname{diag}(1/\sqrt{\pi_i})$ solved via `Eigen::SelfAdjointEigenSolver`.
  - Note: in `HyphAeon-Gen`, branch lengths $t_b$ in the Newick tree are scaled directly by the scalar multiplier $c_{\mathrm{tree}}$ ($P_i(t_b) = \exp(c_{\mathrm{tree}}\, t_b\, Q_i)$) **without** dividing $Q_i$ by its site-specific equilibrium flux $-\sum_c \pi_i(c) Q_i(c,c)$ (because $Q_{\mathrm{mut}}$ is already normalized to neutral flux `3.0` and $\alpha_i$ has unit mean across sites!). **Critical:** do not re-normalize each site's $Q_i$ by `avg_rate` when evaluating `HyphAeon-Gen` site likelihoods, or you will erase $\alpha_i$ and $\phi_{\mathrm{cap}}$ rate modulation!
- **Full-sequence coupled generator (`Rung 4 Sparse-J`):**
  - Rank-$R$ (`rank = 6` in Unified Rank-6 `v4 Sparse-J`, dynamically read from `"rank"` in `hyphy3_landscape_v1`) symmetric $20 \times 20$ coupling reconstruction for active undirected edge $e = (i, j)$ ($i < j$):
    $$J_{ij}(a, b) = \sum_{r=0}^{R-1} \alpha_{\mathrm{sym}, e}[r]\, u_{i, r}(a)\, u_{j, r}(b), \qquad J_{ji} = J_{ij}^\top.$$
  - Total sequence fitness potential for amino-acid sequence $\mathbf{a} = (\mathrm{aa}(s_1),\dots,\mathrm{aa}(s_L))$:
    $$E(\mathbf{s}) = \sum_{i=1}^{L} \rho_i\, w_{\mathrm{R3}, i}(a_i) + \sum_{(i,j)\in\mathcal{E}_{\mathrm{act}},\, i<j} J_{ij}(a_i, a_j).$$
  - Local effective field at site $i$ in sequence background $\mathbf{a}_{-i}$:
    $$w_{\mathrm{loc}, i}(b; \mathbf{a}_{-i}) = \rho_i\, w_{\mathrm{R3}, i}(b) + \sum_{j \in \mathcal{N}(i)} J_{ij}(b, a_j), \qquad \Delta E_{i: a_i \to b}(\mathbf{s}) = w_{\mathrm{loc}, i}(b; \mathbf{a}_{-i}) - w_{\mathrm{loc}, i}(a_i; \mathbf{a}_{-i}).$$
  - Exact $61^L$ stationary distribution:
    $$\Pi(\mathbf{s}) \propto \left(\prod_{i=1}^{L} \pi_{\mathrm{CF}}(s_i)\right) \exp\!\big(E(\mathbf{s})\big),$$
    satisfying exact single-codon MultiHit detailed balance $\Pi(\mathbf{s})\, \mathcal{Q}(\mathbf{s} \to \mathbf{s}^{(i:c')}) = \Pi(\mathbf{s}^{(i:c')})\, \mathcal{Q}(\mathbf{s}^{(i:c')} \to \mathbf{s})$ across all $60L$ moves to $< 10^{-12}$.

### 2.5 61-State Hobolth–Stone Uniformization Bridge Path-Integral Diagnostic (`Rung 4`)
For each selected distance-stratified tip pair (default up to 16 unique pairs across $(0, 0.15]$, $(0.15, 0.35]$, $(0.35, \infty)$—note these are distance-stratified leaf pairs rather than necessarily sister cherries, evaluated on their pairwise non-gap intersection $L_v$ at `c_tree_r3`):
1. Under the site-independent `Rung 3` proposal $Q_{0, i}$, uniformize each site $i$ with rate $\mu_i = \max(1.05 \max_c (-Q_{0,i}(c,c)), 10^{-6})$ and transition matrix $R_i = I + Q_{0,i}/\mu_i$.
2. Precompute vectors $u_{i, n} = R_i^n e_{y_i}$ for $n = 0, \dots, N_{\max, i} - 1$ ($N_{\max, i} = \min(384, \max(16, \lceil \mu_i T + 12\sqrt{\mu_i T + 1}\rceil + 8))$, supporting $n \in \{0, \dots, 383\}$ jumps and recording `n_cap_hit_site_pairs` whenever the `384` cap binds), exact jump-count posterior $P(N_i = n \mid x_i, y_i, T) \propto \mathrm{Pois}(n; \mu_i T)\, u_{i, n}[x_i]$, and analytical proposal log-probability $\ln P_{0, i}(y_i \mid x_i, T)$.
3. Draw $M$ (`default = 64`; `--bridges 0` / `--n-bridges 0` short-circuits with `status = "not_requested"` and still exports JSON; `< 0` raises an error) independent endpoint-conditioned sitewise bridge histories: for each site $i$, draw $n \sim P(N_i \mid x_i, y_i, T)$, sort $n$ uniform jump times $0 < t_1 < \dots < t_n < T$, and sample intermediate states sequentially from $P(c_k \mid c_{k-1}, y_i) \propto R_i[c_{k-1}, c_k]\, u_{i, n-k}[c_k]$ (filtering virtual self-jumps $c_k = c_{k-1}$).
4. Merge and time-sort all real codon jumps across all $L_v$ sites into a single whole-sequence trajectory $\mathcal{H}_m = \{(t_k, i_k, c_{\mathrm{old},k} \to c_{\mathrm{new},k})\}_{k=1}^{K}$ on $[0, T]$, and evaluate the exact Radon–Nikodym log-weight in **$O(K \cdot \overline{\mathrm{deg}})$** time:
   $$\ln W(\mathcal{H}_m) = \sum_{k:\,\mathrm{aa}(c_{\mathrm{new},k}) \neq \mathrm{aa}(c_{\mathrm{old},k})} \Big[\ln \phi_{\mathrm{cap}}(\Delta E_k) - \ln \phi_{\mathrm{cap}}(\Delta w_{0, k})\Big] - \int_{0}^{T} \sum_{i=1}^{L_v} \Delta\lambda_i(\mathbf{s}(t))\, dt,$$
   where $\Delta\lambda_i(\mathbf{s}) = \alpha_i \omega_{e,i} \sum_{b=0}^{19} Q_{\mathrm{nsyn,AA}}(s_i, b)\,\big[\phi_{\mathrm{cap}}(w_{\mathrm{loc},i}(b) - w_{\mathrm{loc},i}(a_i)) - \phi_{\mathrm{cap}}(w_{0,i}(b) - w_{0,i}(a_i))\big]$ with $Q_{\mathrm{nsyn,AA}}(c, b) = \sum_{c':\mathrm{aa}(c')=b} Q_{\mathrm{nsyn}}(c, c')$.
   - **Performance requirement:** On a synonymous jump at site $s$, ONLY $\Delta\lambda_s$ changes ($O(1)$ update). On a nonsynonymous jump $a_{\mathrm{old}} \to a_{\mathrm{new}}$ at site $s$, update `w_loc[j] += J_{sj}[a_new, :] - J_{sj}[a_old, :]` for $j \in \mathcal{N}(s)$ and recompute $\Delta\lambda$ **only** on $\{s\} \cup \mathcal{N}(s)$ ($O(\mathrm{degree})$ update, ~7 sites instead of $L_v$!).
5. Aggregate across the $M$ bridges via `logsumexp`:
   $$\widehat{\Delta \ln L}_{\mathrm{pair}} = \operatorname{logsumexp}_{m=1}^{M}\!\big(\ln W(\mathcal{H}_m)\big) - \ln M, \qquad \mathrm{ESS} = \frac{1}{\sum_{m=1}^{M} \tilde{w}_m^2}.$$
   **Report v2 rule:** In `hyphaeon_gen_summary_v2`, `Rung4_HyphAeon_SparseJ` sets `tree_total_ll`, `tree_ll_per_codon`, `aic`, and `bic` to `null` (`tree_likelihood_status = "unsupported"`), reports `hobolth_stone_delta_nats` (`c_tree_used = c_tree_r3`) separately from `medoid_meanfield_proxy_c_tree` (`c_tree_r4`), and records `composite_diagnostic_nats = r3_ll + delta_nats` strictly as a non-likelihood diagnostic.

### 2.6 `K=4` Dispersed Medoids + Normative Leaf-Rooted `ACL` Tree Weights (`esm_bridge.hpp` Upgrade)
When `--ref-mode k4_dispersed` is selected:
1. **Deterministic `K=min(4, N)` MaxMin medoids (`select_k_dispersed_medoids`):**
   - Compute each taxon $t$'s missing/gap codon fraction $g_t = \frac{1}{L}\sum_{i=1}^{L} \mathbf{1}[\texttt{enc\_codons}[i, t] \ge 61]$ and keep eligible taxa with $g_t \le 0.15$ ($\ge 85\%$ sense-codon coverage; falling back to all $N$ taxa if fewer than $\min(K, N)$ taxa qualify).
   - Pick medoid $m_0$ minimizing total pairwise distance to eligible taxa (rounded to $10^{-8}$; ties broken by deterministic BLAKE2b sequence hash over `enc_codons`).
   - Iteratively pick $m_1, \dots, m_{K-1}$ maximizing $\min_{j < k} D[t, m_j]$ (rounded to $10^{-8}$; ties broken by deterministic sequence hash).
2. **Normative leaf-referenced Altschul–Carroll–Lipman (`ACL`) covariance weights (`compute_site_acl_tree_weights` in `primitives.py`):**
   - For the subset $S_i \subseteq \{0,\dots,K-1\}$ of medoids valid at site $i$ (`|S_i| >= 2`; if `|S_i| == 1`, assign weight `1.0` to that medoid):
     - Let $D_{\mathrm{sub}} = D[S_i, S_i]$. Select the central anchor leaf $r^* = \arg\min_{a \in \{0,\dots,|S_i|-1\}} \sum_b D_{\mathrm{sub}}[a, b]$ (rounded to $10^{-8}$, breaking ties by deterministic sequence hash over `enc_codons[:, S_i]` when provided or sorted distance row otherwise; because $r^*$ has zero row/column in $V$ prior to ridge regularization, it receives nearly all weight on compact 4-taxon subsets, matching Gate 3's `[0.96875731, ...]`).
     - Form shared path covariance $V_{ab} = \frac{1}{2}\big(D_{\mathrm{sub}}[r^*, a] + D_{\mathrm{sub}}[r^*, b] - D_{\mathrm{sub}}[a, b]\big)$, symmetrize and clamp $V \leftarrow \max\!\big(\frac{1}{2}(V + V^\top), 0\big)$, add ridge $V_{\mathrm{reg}} = V + 0.02 \cdot \max(\overline{\operatorname{diag}(V)}, 10^{-4})\, I$, solve $V_{\mathrm{reg}}\tilde{\mathbf{w}} = \mathbf{1}$ (falling back to `lstsq` if singular), clamp $\max(\tilde{w}_k, 0)$, and normalize $\mathbf{w}_i = \tilde{\mathbf{w}} / \sum_k \tilde{w}_k$.
     - If a column is gapped in all $K$ medoids (`|S_i| == 0`) and `enc_codons` is provided, fall back to the global all-4-medoid weight vector `w_global` (with `per_k_f` initialized to `log_pi_aa` on gapped positions). *(Note: do **not** use the ultrametric formula $\max(0, d_{\max} - D_{ab})$, which belongs to an earlier historical supplement draft and fails Gate 3 by ~0.97.)*
   - Run `ESM-2` strictly in `float32` via 6-strided periodic masked forward passes (`offset in 0..5`, masking `offset, offset+6, ...` simultaneously per pass) on each gap-stripped medoid sequence and compute $\bar{f}_{\mathrm{ESM}, i}(a) = \sum_{k} w_{i, k}\, f^{(k)}_i(a)$.

---

## 3. JSON Contract: `hyphy3_landscape_v1`

`hyphaeon-gen analyze` automatically writes `<out_dir>/landscape.hyphy3.json` (and accepts `--export-hyphy3-json <path.json>`). Two authentic fixtures are pre-generated in `spond/hyphaeon-gen`:
- `<HYPHAEON_GEN_REPO>/examples/tpk1/tpk1_landscape.hyphy3.json` (`866 KB`, `L=243`, `rank=6`, `670` active undirected edges)
- `<HYPHAEON_GEN_REPO>/examples/foxp3/foxp3_landscape.hyphy3.json` (`1.5 MB`, `L=431`, `rank=6`, `1,281` active undirected edges)

Top-level keys of `hyphy3_landscape_v1`:
```json
{
  "schema": "hyphy3_landscape_v1",
  "compatible_site_priors_schema": "hyphy3_site_priors_v1",
  "model_name": "hyphaeon_gen_v4_sparsej",
  "aa_alphabet": "ACDEFGHIKLMNPQRSTVWY",
  "sense_codons": ["TTT", "TTC", "... (61 strings) ..."],
  "gene_id": "TPK1",
  "num_sites": 243,
  "num_taxa": 64,
  "rank": 6,
  "orig_codon_pos_1based": [1, 2, "..."],
  "reference_sequence_aa": "MEHAFT...",
  "calib": {
    "kappa_0": 4.212237146737382,
    "delta_2h": 0.022014396051911134,
    "delta_3h": 0.00382314038863995,
    "c_0": 1.001464119275021,
    "omega_0": 0.3782026935726739,
    "beta_0": 0.8409374999999983,
    "c_tree": 1.0026094538495072,
    "turnover_ratio_val": 0.9026189757935023
  },
  "m_max": 15.0,
  "c_tree_r3": 2.02976,
  "c_tree_r4": 2.18683,
  "pi_pos_3x4_TCAG": [[...], [...], [...]],
  "pi_cf_61": [...],
  "log_potentials": [[... L x 20 (alias of w_r3 for direct Preferences::from_site_priors_json compatibility!) ...]],
  "w_esm": [[... L x 20 ...]],
  "w_r3": [[... L x 20 ...]],
  "rho_i": [... L ...],
  "w_r4_unary": [[... L x 20 ...]],
  "w_eff_medoid": [[... L x 20 ...]],
  "alpha_r3": [... L ...],
  "omega_r3": [... L ...],
  "gamma_prior_weight": [... L ...],
  "eta_evidence_gate": [... L ...],
  "pi_site_20": [[... L x 20 ...]],
  "u_fac_LxRx20": [[[... L x 6 x 20 ...]]],
  "num_active_undir_edges": 670,
  "active_edges": [
    {
      "i": 0,
      "j": 2,
      "codon_i_1based": 1,
      "codon_j_1based": 3,
      "frobenius": 0.41231,
      "esm2_contact": 0.1842,
      "aeon_coevo_z": 1.12,
      "phylo_coevo_z": 0.85,
      "alpha_sym": [0.12, -0.04, 0.31, 0.08, -0.02, 0.19]
    }
  ]
}
```
Notice that `"log_potentials"` is populated directly with `w_r3` (`[L, 20]`, zero-mean per row), so `Preferences::from_site_priors_json` in `include/hyphy/core/preferences.hpp` can accept `"schema": "hyphy3_landscape_v1"` immediately alongside `"hyphy3_site_priors_v1"`!

**`SQUINT` Hierarchical Alignment Slicing Rule (`D11`):**
When `aln.hierarchical_meta != nullptr` (`orig_col_map`), `LandscapePriors::slice_for_alignment(aln)` must:
1. Slice all sitewise arrays (`w_esm`, `w_r3`, `rho_i`, `w_r4_unary`, `w_eff_medoid`, `alpha_r3`, `omega_r3`, `u_fac`) by `orig_col_map`.
2. Build an inverse map `old_col -> new_col` (or `-1` if dropped) and retain active edges `(i, j)` where **both** `i` and `j` survive in the component, remapping their indices to `(new_i, new_j)`.
3. **Frozen-attenuation rule:** Because `rho_i` is produced by a neural MLP over unexported internal node embeddings and coupling-norm summaries, a pure JSON slice **cannot** re-infer partial-degree `rho_i` from `hyphy3_landscape_v1` alone. Retain the stored `rho_i[old_i]` and `w_r4_unary[old_i]` on sites that still have $\ge 1$ surviving active edge in the slice; if **all** incident active edges of site `i` were sliced out (`deg_slice(i) == 0`), set `rho_slice[new_i] = 1.0` and `w_r4_unary_slice[new_i] = w_r3[old_i]` (mirroring `SparseJRung4Head`'s uncoupled mask). Full re-inference of `rho_i` on a sub-alignment requires running `hyphaeon-gen analyze` on that sub-alignment.

---

## 4. Concrete File-by-File C++20 Implementation Plan in `<HYPHY3_REPO>`

1. **`include/hyphy/core/preferences.hpp`**
   - Extend `Preferences::from_site_priors_json` to accept `"hyphy3_landscape_v1"` in addition to `"hyphy3_site_priors_v1"` (selecting `w_r3` by default, or `w_eff_medoid` when `use_medoid_coupled_field = true` with `beta_fixed = 1.0`).
   - Add `struct LandscapePriors` holding `w_esm`, `w_r3`, `rho_i`, `w_r4_unary`, `w_eff_medoid`, `alpha_r3`, `omega_r3`, `gamma_i`, `eta_i`, `rank` (`int`, `6` in Unified Rank-6), `u_fac` (`std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, 20>>` sized `[rank, 20]`), `active_edges`, adjacency lists `nbrs[L]`, `calib`, and `m_max = 15.0`, plus `LandscapePriors::from_json(filepath)` and `slice_for_alignment(aln)`.

2. **`include/hyphy/core/rate_matrix.hpp`**
   - Add `phi_cap(Scalar delta_E, Scalar m_max = 15.0)` and `log_phi_cap(Scalar delta_E, Scalar m_max = 15.0)` matching Section 2.3 bit-for-bit.
   - Add `Edge3NT` (`delta_3h`) support to `ExpCMCodeStructure` and `build_hyphaeon_gen_multihit_qmut(...)` matching Section 2.2 (`Q_mut` normalized to neutral flux `3.0`, decomposed into `Q_syn` and `Q_nsyn`).
   - Add `build_hyphaeon_site_eigen(Q_syn, Q_nsyn, pi_cf, w_i, alpha_i, omega_i, m_max)` (no per-site `avg_rate` division!).

3. **`include/hyphy/core/esm_bridge.hpp`**
   - Add `ref_mode = "k4_dispersed"` implementing `select_k_dispersed_medoids` + `compute_site_acl_tree_weights` so `hyphy3 esm-fel --ref-mode k4_dispersed` works natively even without `HyphAeon-Gen`.

4. **`include/hyphy/core/hyphaeon_gen_bridge.hpp` (New Header)**
   - Modeled directly after `include/hyphy/core/hyphaeon.hpp` and `esm_bridge.hpp`:
     - Environment variables:
       - `$HYPHY3_PYTHON` (fallback: `python3` on `PATH`)
       - `$HYPHAEON_GEN_CHECKPOINT` (optional explicit `.pt` path; otherwise `hyphaeon_gen`'s bundled default or SHA-256-verified Hugging Face Hub cache from `sergeilkp/hyphaeon-gen`)
     - If `opts.landscape_json_path` is provided: loads `LandscapePriors::from_json(opts.landscape_json_path)` directly in C++20 with zero Python subprocess (works in `build-wasm`!).
     - Otherwise (`#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)`): writes materialized in-frame codon FASTA + Newick tree to `TempDir`, spawns `$HYPHY3_PYTHON -m hyphaeon_gen.cli analyze --fasta <tmp.fa> --tree <tmp.nwk> --skip-fel --n-bridges 0 --export-hyphy3-json <tmp.json> --out-dir <tmp_dir>`, checks exit code, and parses `<tmp.json>` into `LandscapePriors`. Clear actionable installation message (`pip install -e /path/to/hyphaeon-gen`) if `hyphaeon_gen` is missing.

5. **`include/hyphy/analyses/epistatic_landscape.hpp` (New Header)**
   - `run_hyphaeon_gen_ladder(...)`: OpenMP-parallelized C++20 evaluation of Rungs `0`, `1 (FEL)`, `2a`, `2b (ExcessFEL)`, `3 (1-param Golden-section/Brent MLE on log c_tree)`, and `4 (Sparse-J + OpenMP 61-state Hobolth-Stone bridge path integral)`.
   - `eval_hobolth_stone_sparsej_openmp(...)`: thread-safe per-cherry deterministic `std::mt19937_64` seeding, uniformization cache `R^n e_y`, and $O(\mathrm{degree})$ incremental `w_loc` & `site_dlam` maintenance (with debug self-check asserting incremental `dlam` matches full $O(L_v)$ recomputation to `< 1e-9`).
   - `verify_61L_detailed_balance(...)`: 40 random single- and multi-hit codon moves asserting max detailed-balance error `< 1e-12`.
   - `extract_epistatic_pairs_with_fitch(...)`: active `Sparse-J` edge table + 20-bit bitmask Fitch parsimony branch co-substitution counts + one-sided Fisher exact p-value.
   - `simulate_coupled_gillespie_tree(...)` & `sample_denovo_stationary_mh(...)` & `score_multimutant_specs(...)`.

6. **`src/apps/hyphy_hyphaeon_gen.cpp` & `src/apps/hyphy3.cpp` & `CMakeLists.txt`**
   - Register `hyphaeon-gen` (alias: `epistasis`) in `hyphy3` main dispatcher (`src/apps/hyphy3.cpp`) and standalone target `hyphy3-hyphaeon-gen` in `CMakeLists.txt`.
   - CLI flags:
     ```text
     hyphy3 hyphaeon-gen --alignment <codon.fa|nex> [--tree <tree.nwk|auto>]
                         [--landscape <precomputed.hyphy3.json>]
                         [--export-landscape <save.hyphy3.json>]
                         [--skip-fel] [--bridges <64>] [--threads <N>]
                         [--mutations <T196A,L204A,T196A:L204A>] [--variants-csv <file.csv>]
                         [--simulate-tree <out.fa>] [--simulate-denovo <out.fa>] [--n-samples <10>]
                         [--output <out.HYPHAEON.json>] [--html <out.html>]
     ```
   - Wire `--landscape <file.hyphy3.json>` / `--hyphaeon-gen` into:
     - `esm-fel`, `esm-busted`, `esm-meme`, `esm-relax`, `esm-contrast-fel` (fixing `beta_0 = 1.0` when using pre-calibrated `w_r3` or `w_eff_medoid`!).
     - `forecast` (`include/hyphy/analyses/forecast.hpp`): add epistatic context term $\sum_{j\in\mathcal{N}(i)} J_{ij}(b, a_j)$ to site transition forecasts from focal ancestor/leaf sequences.
     - `walrus` (`include/hyphy/analyses/characterize.hpp`): optional `--hyphaeon-gen` flag annotating `coevolution_pairs` with `sparsej_frobenius`, `top_compensatory_aa_pairs`, and `hobolth_stone_delta_nats`.

---

## 5. Specific Test Data & Mandatory CTest Acceptance Criteria (`tests/hyphy_hyphaeon_gen_test.cpp`)

Copy the following authentic test files from `<HYPHAEON_GEN_REPO>/examples/` into `<HYPHY3_REPO>/tests/data/hyphaeon_gen/`:
1. `tpk1/tpk1_64mammals.fasta` (`L = 243` codons, `N = 64` mammalian species)
2. `tpk1/tpk1_64mammals.nwk`
3. `tpk1/tpk1_landscape.hyphy3.json` (`866 KB` compact rank-6 `hyphy3_landscape_v1` fixture)
4. `tpk1/tpk1_hyphy3_regression_golden.json` (float64 reference outputs)
5. `foxp3/foxp3_64mammals.fasta` (`L = 431` codons, `N = 64` mammalian species; folded Forkhead + disordered N-terminus)
6. `foxp3/foxp3_64mammals.nwk`
7. `foxp3/foxp3_landscape.hyphy3.json` (`1.5 MB` compact rank-6 `hyphy3_landscape_v1` fixture)
8. `foxp3/foxp3_hyphy3_regression_golden.json` (float64 reference outputs)

Register `hyphy_hyphaeon_gen_test` in `CMakeLists.txt` (`ctest -R hyphy_hyphaeon_gen_test --output-on-failure`) and enforce **all 8 gates below** (pure C++20 offline execution in `< 2 s`, plus optional live Python bridge gate when `$HYPHY3_TEST_PYTHON_BRIDGE=1`):

### Gate 1: `phi_cap` & `log_phi_cap` Unit Vector Parity (`tol = 1e-12`)
Verify against `tpk1_hyphy3_regression_golden.json["phi_cap_unit_vectors"]`:
- `phi_cap(0.0, 15.0) == 1.0`
- `phi_cap(1.0, 15.0) == 1.5817658709985811`
- `phi_cap(-1.0, 15.0) == 0.5818991446870178`
- `phi_cap(200.0, 15.0) == 14.957989648326848` (`<= 15.0`)
- `log_phi_cap(-50.0, 15.0) == -47.335038646992835`
- For all $d \in \{-200, -50, -10, -1, -10^{-7}, 0, 10^{-7}, 1, 5, 15, 50, 200\}$:
  `std::abs((log_phi_cap(d, 15.0) - log_phi_cap(-d, 15.0)) - d) < 1e-13`.

### Gate 2: Empirical `CF3x4` + `1H/2H/3H` MultiHit Neutral Generator Parity (`tol = 1e-9`)
On `tpk1_64mammals.fasta` with `calib` (`kappa_0 = 4.212237146737382`, `delta_2h = 0.022014396051911134`, `delta_3h = 0.00382314038863995`):
- `pi_pos[0]` (`T,C,A,G`) `== [0.1616870801, 0.2403734732, 0.2892466093, 0.3086928374]`
- `Q_syn.row(0).sum() == 0.7740520789` (for `TTT`), `Q_nsyn.row(0).sum() == 2.2729500298`
- Expected neutral flux $\sum_c \pi_{\mathrm{CF}}(c) \sum_{c'\neq c} Q_{\mathrm{mut}}(c, c') == 3.0$ (`tol = 1e-12`)
- Detailed balance $\max_{c,c'} |\pi_{\mathrm{CF}}(c) Q_{\mathrm{mut}}(c,c') - \pi_{\mathrm{CF}}(c') Q_{\mathrm{mut}}(c',c)| < 1e-14$.

### Gate 3: `K=4` Dispersed Medoids & `ACL` Tree Weights Parity (`tol = 1e-7`)
- On `TPK1`: selected medoid indices `== [49, 1, 2, 3]` (`["HLcepBan1", "HLtenEcau2A", "HLtalEur1B", "HLeleMaxInd3A"]`), global ACL weights `== [0.96875731, 0.01023388, 0.01046466, 0.01054415]`.
- On `FOXP3`: selected medoid indices `== [49, 1, 2, 3]` (`["HLdauMad2", "HLblaBrev1", "HLpsaObe1", "eleEdw1"]`), global ACL weights `== [0.96985417, 0.00774375, 0.01031312, 0.01208896]`.

### Gate 4: Zero-Optimization Deterministic Felsenstein Site & Total Log-Likelihood Parity (`tol = 2e-3` exact float64; `5e-3` JSON-rounded)
Evaluating `Rung 3` at fixed `c_tree = 1.0026094538495072` with zero optimization (`D12`: use `2e-3` total / `2e-5` per-site for unrounded in-memory `float64` tensors, and `5e-3` total / `5e-5` per-site when loading 7-decimal rounded `tpk1_landscape.hyphy3.json` / `foxp3_landscape.hyphy3.json`; note the golden files store the 10 leading and 5 trailing site LogLs):
- **`TPK1` (`L = 243`):**
  - Total `Rung 3` Tree LogL `== -12919.9555` (`+- 0.002` exact float64; `+- 0.005` from 7-decimal JSON)
  - First 5 site LogLs `== [-6.79240, -8.97513, -79.22291, -84.98163, -48.12773]`
- **`FOXP3` (`L = 431`):**
  - Total `Rung 3` Tree LogL `== -18997.9421` (`+- 0.002` exact float64; `+- 0.005` from 7-decimal JSON)
  - First 5 site LogLs `== [-6.74988, -12.60242, -27.17347, -44.53661, -39.28803]`

### Gate 5: Fitted Evolutionary Ladder Parity (`tol = 0.05` nats)
- **`TPK1` (`L = 243, N = 64`):**
  - `Rung 0 (2 params)`: `LogL = -14576.99`, `c_tree = 2.294`, `omega_0 = 0.168`
  - `Rung 2a (3 params, converged MLE)`: `LogL = -13013.24`, `c_tree = 2.263`, `beta_0 = 0.705`, `omega_2a = 1.161` *(historical v0.4.0 golden recorded `-13176.97` because SciPy's default Nelder–Mead step on `log(1.0026) = 0.0026` stalled at `maxiter=90`; ensure C++20 optimizer uses a non-degenerate initial simplex/step and converges!)*
  - `Rung 3 (1 param)`: `LogL = -12374.29`, `c_tree = 2.030`, `BIC = 24758.2` (beats 487-param `FEL` `LogL = -13110.85, BIC = 30921.5` and 488-param `ExcessFEL` `BIC = 29232.3`)
- **`FOXP3` (`L = 431, N = 64`):**
  - `Rung 0 (2 params)`: `LogL = -20484.09`, `c_tree = 2.668`, `omega_0 = 0.149`
  - `Rung 2a (3 params, converged MLE)`: `LogL = -20054.47`, `c_tree = 2.668`, `beta_0 = 1.065`, `omega_2a = 0.186` *(historical stalled Nelder–Mead recorded `-20470.10`)*
  - `Rung 3 (1 param)`: `LogL = -18506.56`, `c_tree = 1.763`, `BIC = 37023.3` (beats 863-param `FEL` `LogL = -18835.97, BIC = 46489.2` in both raw LogL and BIC!)

### Gate 6: Unified Rank-6 `Sparse-J` Reconstruction, $61^L$ Detailed Balance, & Multi-Mutant $\Delta\Delta E$ Parity (`tol = 1e-4`)
- **`TPK1`:** `670` active undirected edges (`rank == 6`); top pair `(54, 76)` (`D54-R76`) has `||J||_F == 20.65892`; second pair `(49, 83)` (`A49-Y83`) has `||J||_F == 7.97784`; `e_wt_ref == 1117.40809`; 40-move $61^L$ detailed balance error `< 1e-12` (`~2.27e-13`).
- **`FOXP3`:** `1,281` active undirected edges (`rank == 6`); top pair `(199, 204)` (`C199-C204`) has `||J||_F == 10.83955`; `e_wt_ref == 1217.77760`.
- **Exact double-mutant cycle assertions on `TPK1`:**
  - Coupled active-site salt bridge `D54A:R76A`: `delta_E_rung4 = -13.88978`, `sum_single = -15.32065`, `epistatic_ddE = +1.43087`.
  - Golden table `variant_delta_E_parity` rows in `tpk1_hyphy3_regression_golden.json` (including uncoupled / pruned control pairs `T196A:L204A`, `V119I:A137T`, and `D46A:N219A`, where `epistatic_ddE == 0.0` to `< 1e-12`).

### Gate 7: OpenMP 61-State Hobolth–Stone Coupled Path-Integral Parity
- Incremental $O(\mathrm{degree})$ `dlam` matches full $O(L_v)$ `dlam` recomputation along sampled multi-site bridges to `< 1e-9`.
- When all `alpha_sym` are zeroed and `rho_i` set to `1.0`, `hobolth_stone_delta_nats == 0.0` (`< 1e-12`) and `ESS == M` identically (exact Rung-3 proposal collapse test!).
- On `TPK1` (`M = 64` bridges across 16 stratified cherries): `hobolth_stone_delta_nats` is strictly positive in `[+120.0, +165.0]` nats (reference `+137.9` nats, `mean_ESS > 15`).
- On `FOXP3` (`M = 64` bridges across 16 stratified cherries): `hobolth_stone_delta_nats` is strictly positive in `[+350.0, +430.0]` nats (reference `+385.8` nats, `mean_ESS > 12`).

### Gate 8: Coupled Simulation & `build-wasm` Compile Verification
- Forward 64-taxon coupled Gillespie simulation on `TPK1` finishes in `< 200 ms` in C++20 with `mean_site_jsd < 0.075`.
- Existing `ctest` suite (`hyphy_fel_test`, `hyphy_busted_test`, `hyphy_characterize_test`, `hyphy_forecast_test`, etc.) passes with zero regressions, and `cmake --build build-wasm` compiles cleanly without `#include <spawn.h>` errors when `--landscape <file.hyphy3.json>` is used.
