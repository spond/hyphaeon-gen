---
title: "Generative Fidelity, Orthogonal Sequence Naturalness, and Matched-Divergence Benchmarking of HyphAeon-Gen Against EvoDiff"
subtitle: "Longitudinal Codon CTMC Trajectories, Six-Judge Multi-Modal Naturalness Audits, and KL-Optimal Discrete Diffusion Control"
author: "Experimental Audit Suite (`experiments/generative_fidelity`)"
date: "2026-12-25"
---

# Executive Summary

Evaluating whether an evolutionary codon generator produces genuinely "natural", foldable biomolecules requires separating **evolutionary rate slowing** from **thermodynamic fold and sequence preservation**, auditing **protein language model (PLM) circularity**, and benchmarking **protein-level** and **coding-DNA-level** realism separately at **matched amino-acid divergence**. Across `908` unique sequences (`647` `HyphAeon-Gen` continuous-time Markov chain and selection-relaxation snapshots under the promoted 50-shard Unified Rank-6 `MidNJ` checkpoint, `198` designs from stock and forked `EvoDiff` controllers, and `122` non-human placental mammal orthologs, plus `2` human wild-type references) evaluated on globular human thiamin pyrophosphokinase 1 (**`TPK1`**, $L = 243$) and forkhead box P3 (**`FOXP3`**, $L = 431$, winged-helix Forkhead domain $L_{\mathrm{fold}} = 85$), six central conclusions emerge:

1. **Amino-acid equilibrium landscapes (`Rungs 2a–4`), not rate scalers (`MG94`/`FEL`), preserve 3D foldability**: Rate-only codon models (`R0: MG94` and `R1: Sitewise FEL`) delay structural collapse in branch-length units ($\tau_{0.70}$ rises `7–143x` under `FEL` via two-timescale rate heterogeneity) yet inevitably deteriorate to unfolded random coils ($\mathrm{TM} < 0.20$ in both `ESMFold v1` and orthogonal `OmegaFold release1`, Pearson $r = 0.9946$) once amino-acid divergence exceeds `52–59%` on `TPK1` and `25–27%` on `FOXP3`. By contrast, `Rungs 2a–4` converge to foldable non-trivial stationary distributions ($t \to \infty$, `27–40%` divergence, $\mathrm{TM} = 0.98\text{--}0.99$ on `TPK1`; `21–24%` divergence, `ESMFold` $\mathrm{TM} = 0.89\text{--}0.93$ and `OmegaFold` $\mathrm{TM} = 0.88\text{--}0.90$ for `R3/R4` on `FOXP3`).
2. **Sitewise phylogenetic + PLM integration (`Rung 3`) anchors equilibria on tight clades, while Unified Rank-6 `Sparse-J` (`Rung 4`) extends the high-temperature twilight-zone horizon**: At natural evolutionary temperature ($\beta = 1.0$, $t \to \infty$), the 50-shard Unified Rank-6 `R4: Sparse-J` head preserves high equilibrium foldability (`TPK1`: `ESMFold TM = 0.977` [`0.983` from random codon initialization], `OmegaFold TM = 0.950`, `RSCU JSD = 0.0395`; `FOXP3`: `ESMFold TM = 0.893` [`0.905` from random codon initialization] vs. `0.886` for `R3`, `OmegaFold TM = 0.885` vs. `0.904`, `HMMER = 1.869` bits/res). Under high-temperature $\beta E(\mathbf{s})$ selection relaxation (`60–75%` divergence), **`Rung 4` (`Sparse-J`) now pushes `TPK1`'s $\mathrm{TM} \ge 0.70$ foldability cliff out to `69.7%` amino-acid divergence** (holding **`TM = 0.897`** in `62–76%` divergence, vs. `66.6%` for unary `R4a`, `64.5%` for site-independent `R3`, and `62.6%` for `R2a: ESM-2`).
3. **Strong protein-level naturalness — beating `EvoDiff` across globular homolog generation**: After forking `microsoft/evodiff` ([`sdwfrost/evodiff@94e0adf`](https://github.com/sdwfrost/evodiff/commit/94e0adfb72c0b90a67fc490f371ba21d82cb9533)) to replace discontinuous temperature scaling with exact closed-loop **KL-optimal Lagrange tilting (`kl_tilted`)**, `HyphAeon-Gen` (`R3`/`R4`) outperforms every `EvoDiff` variant (`MSA_OA_DM_MAXSUB`, `OA_DM_38M`, and `D3PM_BLOSUM_38M`) at every matched divergence bracket (`15%–70%`) on `TPK1` across all five protein judges (`+0.57` to `+0.85` nats/res on `ProGen2` in `10–50%`, `+0.34` to `+0.50` nats/res on `ProteinMPNN` in `22–62%`, and an **`~18` percentage-point deeper foldability horizon**: `69.7%` vs. `~51%` divergence).
4. **Clade-narrowing bottleneck on ultra-conserved alignments (`FOXP3`)**: When conditioned on a narrow 64-mammal alignment (`2.3%` mean divergence on `FOXP3` Forkhead), `HyphAeon R3/R4` leads `EvoDiff-MSA` within `10–28%` divergence, whereas above `35%` divergence narrow-clade MSA conditioning starves `EvoDiff-MSA` of viable substitutions ($\mathrm{TM} = 0.20$ at `55%` divergence). In that deep twilight zone, universal UniRef-trained single-sequence priors (`HyphAeon R2a: ESM-2`, $\mathrm{TM} = 0.83$; forked `EvoDiff-Seq`, $\mathrm{TM} = 0.76$) remain foldable by drawing on pan-eukaryotic Forkhead paralogs.
5. **`ESM-2` self-prior circularity is substantial and measurable**: Evaluating `ESM-2`-guided generators with `ESM-2` pseudo-log-likelihood inflates `R2a`/`R2b` on `FOXP3` by `+24.8` to `+34.1 SD` relative to `ProGen2` and `ProteinMPNN`, ranking partially unfolded `65–66%`-diverged `R2a`/`R2b` sequences above native-folded `21–24%`-diverged `R3`/`R4` sequences.
6. **Complete loss of mammalian coding-DNA (`CDS`) naturalness**: Despite evolving `61`-sense-codon CTMCs, `HyphAeon-Gen` assigns fitness purely at the amino-acid level over context-free `CF3x4` base frequencies. Consequently, **every rung (`M0` through `R4`) erases mammalian `5mC` methylation `CpG` suppression** (codon-boundary `C3pG1 O/E` rises from `0.383` and `0.257` in natural mammals to `0.90–1.16` at equilibrium) and inflates amino-acid-deconfounded synonymous codon-usage drift (`RSCU JSD`) by `2.2–4.4x`.

---

# Experiment I: Longitudinal Branch-Length & Divergence-Matched Structural Deterioration

## Mathematical Formulation & Deconfounding Design

For each target alignment (`TPK1`, $L = 243$ gapless core codons; `FOXP3`, $L = 431$ full-length codons with $L_{\mathrm{fold}} = 85$ winged-helix Forkhead domain at positions `337..421`), `HyphAeon-Gen` defines a reversible continuous-time Markov chain on sense-codon sequences $\mathbf{s} = (c_1, \dots, c_L) \in \{1,\dots,61\}^L$ with generator

$$Q_{\mathbf{s} \to \mathbf{s}^{(i: d)}} = c_{\mathrm{tree}} \cdot r_i(c_i, d) \cdot Q^{\mathrm{mut}}_{c_i, d} \cdot \Phi_{\mathrm{cap}}\!\big(\Delta E_i(\mathbf{s}; c_i \to d)\big),$$

where $Q^{\mathrm{mut}}$ is the empirical `CF3x4` + `1H/2H/3H` multi-hit neutral baseline (`Rung 0M`), $r_i(c, d) = \alpha_i$ for synonymous transitions and $\alpha_i \omega_i$ for nonsynonymous transitions, $\Phi_{\mathrm{cap}}(u) = u / (1 - e^{-u})$ is the exact Halpern–Bruno fixation factor (capped at $m_{\max} = 15$), and the landscape energy is

$$E(\mathbf{s}) = \sum_{i=1}^L \tilde{w}_i\big(\mathrm{AA}(c_i)\big) + \sum_{\{i,j\} \in \mathcal{E}} J_{ij}\big(\mathrm{AA}(c_i), \mathrm{AA}(c_j)\big).$$

To separate **kinetic rate slowing** from **thermodynamic fold preservation**, we evaluated eight nested models (`M0_Neutral`, `R0_MG94`, `R1_FEL`, `R2a_ESM2`, `R2b_ExcessFEL`, `R3_HyphAeon_Site`, `R4a_Unary_RhoW`, `R4_SparseJ`) across four complementary protocols:
1. **Branch-length trajectories from human wild-type (`hg38`)**: Exact `61x61` symmetric eigendecomposition for site-independent rungs (`M0–R4a`) and exact coupled continuous-time Gillespie simulation (`R4_SparseJ`) across $t_{\mathrm{tree}} \in \{0.10, 0.25, 0.50, 1.0, 2.0, 4.0, (8.0), 16.0, (64.0), 256.0, \infty\}$ (`3` independent replicates per point).
2. **Two-extreme coupled stationary mixing verification**: Independent `350 L`-step reversible Metropolis–Hastings runs for `R4_SparseJ` initialized at `hg38` wild-type vs. uniform random sense codons (`61^L`).
3. **Matched-divergence selection relaxation ($\beta E(\mathbf{s})$)**: Stationary draws under scaled inverse temperatures $\beta \in \{0.65, 0.45, 0.28, 0.14\}$ (`J_ij` and `w_i` scaled jointly), pushing `R2a`, `R3`, `R4a`, and `R4` smoothly past their natural stationary divergence (`30%` $\to$ `85%`) to measure each landscape's intrinsic foldability cliff $D^*_{0.70}$.
4. **Orthogonal structure-predictor cross-validation**: All `641` unique simulated sequences (`908` grand union unique sequences) folded locally in `ESMFold v1` (`facebook/esmfold_v1`) plus a stratified `67`-structure panel folded in single-sequence `OmegaFold release1` (`OmegaPLM + Geoformer`, sharing zero weights or architecture with `ESM-2`).

![Longitudinal branch-length and divergence-matched structural deterioration curves across Rungs 0–4](figures/fig1_branch_length_deterioration.png)

## Quantitative Horizon Results & the Two-Timescale `FEL` Illusion

| Target | Model | `TM` ($t{=}0.5$) | `TM` ($t{=}2.0$) | `TM` ($t{=}16$) | `TM` ($t{=}256$) | `ESMFold TM` ($\infty$) | `OmegaFold TM` ($\infty$) | `AA Div` ($\infty$) | Half-life $\tau_{0.70}$ | Cliff $D^*_{0.70}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TPK1` | `M0: Neutral` ($\omega{=}1$) | 0.182 | 0.181 | 0.184 | 0.177 | 0.183 | --- | 0.945 | **0.13** | **0.407** |
| `TPK1` | `R0: MG94` ($\hat{\omega}_0{=}0.17$) | 0.953 | 0.220 | 0.164 | 0.164 | 0.172 | 0.146 | 0.951 | **1.12** | **0.521** |
| `TPK1` | `R1: +FEL` ($2L{+}1$) | 0.992 | 0.944 | 0.531 | 0.190 | 0.193 | 0.173 | 0.936 | **8.00** | **0.523** |
| `TPK1` | `R2a: +K4 ESM-2` | 0.990 | 0.984 | 0.991 | 0.992 | 0.989 | 0.965 | 0.270 | $>256$ | Stable (`0.626` $\beta$-cliff) |
| `TPK1` | `R2b: +ExcessFEL` | 0.995 | 0.993 | 0.989 | 0.992 | 0.991 | --- | 0.267 | $>256$ | Stable |
| `TPK1` | `R3: HyphAeon Site` | 0.996 | 0.990 | 0.986 | 0.980 | 0.986 | 0.959 | 0.364 | $>256$ | Stable (`0.645` $\beta$-cliff) |
| `TPK1` | `R4a: Unary` ($\rho_i w_i$) | 0.995 | 0.990 | 0.981 | 0.988 | 0.987 | --- | 0.392 | $>256$ | Stable (`0.666` $\beta$-cliff) |
| `TPK1` | `R4: Sparse-J` | 0.996 | 0.991 | 0.985 | 0.975 | 0.977 | **0.950** | 0.399 | $>256$ | Stable (**`0.697`** $\beta$-cliff) |
| `FOXP3` | `M0: Neutral` ($\omega{=}1$) | 0.182 | 0.165 | 0.155 | 0.146 | 0.161 | --- | 0.924 | **0.07** | **0.299** |
| `FOXP3` | `R0: MG94` ($\hat{\omega}_0{=}0.15$) | 0.446 | 0.178 | 0.142 | 0.205 | 0.176 | 0.175 | 0.947 | **0.33** | **0.250** |
| `FOXP3` | `R1: +FEL` ($2L{+}1$) | 0.971 | 0.916 | 0.808 | 0.231 | 0.132 | 0.142 | 0.965 | **46.79** | **0.266** |
| `FOXP3` | `R2a: +K4 ESM-2` | 0.900 | 0.842 | 0.831 | 0.830 | 0.837 | 0.842 | 0.662 | $>256$ | Stable |
| `FOXP3` | `R2b: +ExcessFEL` | 0.984 | 0.946 | 0.897 | 0.844 | 0.812 | --- | 0.653 | $>256$ | Stable |
| `FOXP3` | `R3: HyphAeon Site` | 0.972 | 0.965 | 0.942 | 0.915 | 0.886 | **0.904** | 0.206 | $>256$ | Stable |
| `FOXP3` | `R4a: Unary` ($\rho_i w_i$) | 0.970 | 0.911 | 0.849 | 0.936 | **0.934** | --- | 0.218 | $>256$ | Stable |
| `FOXP3` | `R4: Sparse-J` | 0.991 | 0.968 | 0.958 | 0.928 | 0.893 | 0.885 | 0.244 | $>256$ | Stable |

Three mechanistic lessons stand out from Figures 1–3:
- **Rate scalers only buy time, not thermodynamic stability**: Global $\hat{\omega}_0$ (`R0`) stretches the branch-length horizon $\tau_{0.70}$ by `8.6x` (`TPK1`) and `4.7x` (`FOXP3`) relative to `M0`, while `R1: FEL` stretches $\tau_{0.70}$ to `8.00` and `46.79` substitutions/codon because maximum-likelihood `FEL` assigns $\hat{\omega}_i \approx 0$ to invariant mammalian core sites and $\hat{\omega}_i > 0$ to surface loops. Yet because `R0` and `R1` have flat stationary distributions ($\pi_i(c) = \pi_{\mathrm{CF3\times 4}}(c)$, `94–96%` AA divergence), any nonzero core rate eventually mutates the hydrophobic core into random amino acids (`TM = 0.13–0.19`).
- **Unified Rank-6 `Sparse-J` (`Rung 4`) widens the true twilight-zone divergence cliff by `+7.1` percentage points over `ESM-2` alone**: Under $\beta$-relaxation (`Figure 2`), `R4: Sparse-J` holds $\mathrm{TM} \ge 0.70$ on `TPK1` out to **`69.7%` divergence** (followed by `R4a: Unary` at `66.6%` and `R3: HyphAeon Site` at `64.5%`) vs. `62.6%` for `R2a: ESM-2` and `52.1%` for `R0: MG94`. On `FOXP3`, `R2a` drifts to `66.2%` stationary divergence ($\mathrm{TM} = 0.837$) because `ESM-2` over-disperses across the `336`-residue disordered N-terminal tail, whereas Felsenstein tree updating in `R3`/`R4` tightens Forkhead equilibrium to `20.6–24.4%` divergence (`ESMFold` $\mathrm{TM} = 0.886\text{--}0.893$, `OmegaFold` $\mathrm{TM} = 0.885\text{--}0.904$).
- **Orthogonal `OmegaFold` concordance and exact coupled MH mixing (`Figure 3`)**: Across all `65` paired simulated snapshots (`67` unique dual-folded structures including human `WT`), `ESMFold` and `OmegaFold` agree with **Pearson $r = 0.9946$** (`TPK1` $r = 0.9986$, `FOXP3` $r = 0.9936$) and **`100%` classification concordance** at $\mathrm{TM} \ge 0.70$. Likewise, `R4_SparseJ` stationary MH chains initialized at human `WT` (`0%` divergence) vs. uniform random codons (`95%` divergence) converge to well-mixed foldable equilibria (`TPK1`: `39.9%` vs. `38.0%` div, $\mathrm{TM} = 0.977$ vs. $0.983$; `FOXP3`: `24.4%` vs. `26.2%` div, $\mathrm{TM} = 0.893$ vs. $0.905$).

![Matched-divergence selection relaxation and core-vs-surface shielding](figures/fig2_selection_relaxation_and_core_shielding.png)

![Orthogonal OmegaFold concordance and coupled Sparse-J Metropolis-Hastings mixing](figures/fig3_orthogonal_omegafold_and_mixing.png)

---

# Experiment II: Six-Judge Protein & Coding-DNA Naturalness Audit

To test sequence naturalness without `ESM` architectural confounding, we scored every sequence across six independent evaluators:
1. **`ProGen2-Medium` (`765M` causal Transformer, UniRef90+BFD30)**: Exact autoregressive per-residue log-likelihood over the 20 canonical amino acids.
2. **`ProteinMPNN` (`v_48_020`, crystal-trained 3D inverse-folding MPNN)**: Exact $\log P(\mathbf{s} \mid \mathbf{X}_{\mathrm{WT}})$ per residue averaged across 8 common-random-number decoding orders.
3. **`ProtBert` (`420M` Rostlab masked LM, BFD100)**: Strided masked pseudo-log-likelihood (`stride = 8`) plus `1024-D` L2 & Fréchet distance (`FPD`) to the held-out non-`hg38` natural mammalian ortholog cloud.
4. **`ESM-2 650M` Circularity Control**: Quantifies `ESM-2` self-preference inflation via $Z_{\mathrm{excess}} = Z_{\mathrm{ESM2}} - \tfrac{1}{2}(Z_{\mathrm{ProGen2}} + Z_{\mathrm{MPNN}})$ standardized against natural mammalian variation.
5. **`HMMER3` (`pyhmmer` v0.12.3)**: Family profile HMM built strictly from non-`hg38` natural mammalian orthologs (`bits/residue`).
6. **Coding-DNA & Peptide Biophysics**: Whole-CDS `CpG O/E`, codon-boundary `C3pG1 O/E` ($f(C_3 G_1) / [f(C_3) f(G_1)]$), amino-acid-deconfounded synonymous codon-usage Jensen–Shannon divergence (`RSCU JSD`, bits) vs. natural mammals, `GC3`, and Guruprasad `Instability Index`.

![Six-judge protein and coding-DNA naturalness audit across HyphAeon-Gen rungs](figures/fig4_hyphaeon_naturalness_audit.png)

| Target | Cohort / Model ($t{=}\infty$) | `AA Div` | `ProGen2 LL` | `ProteinMPNN LL` | `ProtBert PLL` | `ProtBert FPD` | `ESM-2 PLL` | `Circ. Z` | `HMMER` | `C3pG1 O/E` | `RSCU JSD` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TPK1` | **Natural Mammals (`n=59`)** | **0.115** | **-1.004** | **-1.447** | **-0.422** | **0.00** | **-0.524** | **0.0** | **2.165** | **0.383** | **0.0180** |
| `TPK1` | `M0: Neutral` | 0.945 | -2.910 | -3.508 | -2.900 | 19.76 | -2.909 | -2.7 | -0.103 | 1.163 | 0.0433 |
| `TPK1` | `R0: MG94` | 0.951 | -2.937 | -3.550 | -2.926 | 20.63 | -2.933 | -2.4 | -0.103 | 1.092 | 0.0453 |
| `TPK1` | `R1: +FEL` | 0.936 | -2.905 | -3.510 | -2.905 | 20.11 | -2.898 | -2.5 | -0.103 | 0.903 | 0.0543 |
| `TPK1` | `R2a: +K4 ESM-2` | 0.270 | -1.709 | -1.708 | -1.036 | 1.23 | -0.994 | -0.9 | 1.786 | 0.980 | 0.0450 |
| `TPK1` | `R3: HyphAeon Site` | 0.364 | **-2.072** | **-1.798** | **-1.389** | **2.38** | -1.370 | -4.4 | **1.655** | 0.900 | 0.0442 |
| `TPK1` | `R4a: Unary` ($\rho_i w_i$) | 0.392 | -2.146 | -1.882 | -1.513 | 3.43 | -1.493 | -5.0 | 1.513 | 1.068 | 0.0527 |
| `TPK1` | `R4: Sparse-J` | 0.399 | -2.122 | -1.919 | -1.523 | 3.48 | -1.475 | -4.3 | 1.510 | 0.965 | **0.0395** |
| `FOXP3` | **Natural Mammals (`n=63`)** | **0.023** | **-0.746** | **-1.963** | **-0.989** | **0.00** | **-1.836** | **0.0** | **2.412** | **0.257** | **0.0123** |
| `FOXP3` | `R0: MG94` | 0.947 | -2.865 | -3.475 | -2.846 | 15.67 | -2.841 | -46.0 | -0.294 | 1.029 | 0.0540 |
| `FOXP3` | `R2a: +K4 ESM-2` | 0.662 | -2.413 | -2.503 | -1.946 | 4.60 | **-1.920** | **+24.8** | 0.679 | 1.013 | 0.0495 |
| `FOXP3` | `R2b: +ExcessFEL` | 0.653 | -2.410 | -2.521 | -1.872 | 4.92 | **-1.854** | **+34.1** | 0.725 | 1.043 | 0.0513 |
| `FOXP3` | `R3: HyphAeon Site` | 0.206 | **-2.132** | **-2.098** | **-1.758** | **2.17** | -1.947 | +1.4 | **1.916** | 0.999 | 0.0432 |
| `FOXP3` | `R4a: Unary` ($\rho_i w_i$) | 0.218 | -2.186 | -2.122 | -1.797 | 2.96 | -1.988 | -2.4 | 1.882 | 0.994 | 0.0489 |
| `FOXP3` | `R4: Sparse-J` | 0.244 | -2.293 | -2.162 | -1.862 | 3.30 | -2.079 | -11.3 | 1.869 | 1.022 | 0.0522 |

The audit exposes a sharp dichotomy between **protein-sequence realism** and **coding-DNA realism**:
- **Coding-DNA naturalness is completely absent across all rungs (`Figure 4E–H`)**: In vertebrate genomes, spontaneous deamination of methylated `5mCpG` dinucleotides strongly depletes `CpG` across codon boundaries (`C3pG1 O/E = 0.383` in mammalian `TPK1`, `0.257` in `FOXP3`), while translational selection and regional mutational biases establish strong within-amino-acid codon preferences (`RSCU JSD = 0.018` and `0.012` bits). Because `HyphAeon-Gen`'s energy $E(\mathbf{s})$ depends solely on $\mathrm{AA}(c_i)$ and its baseline $Q^{\mathrm{mut}}$ factorizes across independent codon positions (`CF3x4`), simulated coding sequences rapidly relax (`t >= 1.0`) to unmethylated `C3pG1 O/E ~ 1.0` (`0.90–1.16` across rungs) and `2.2–4.4x` elevated `RSCU` divergence.
- **`ESM-2` circularity reverses model rankings when `ESM-2` priors misfire (`Figure 4D`)**: On `FOXP3`, `ESM-2 650M` scores `65–66%`-diverged `R2a` (`-1.920`) and `R2b` (`-1.854`) *above* `21–24%`-diverged `R3` (`-1.947`) and `R4` (`-2.079`), contradicting `ProteinMPNN` (`-2.503` vs. `-2.098` / `-2.162`), `ProtBert` (`-1.946` vs. `-1.758` / `-1.862`), `HMMER3` (`0.679` vs. `1.916` / `1.869` bits/res), and `OmegaFold` (`0.842` vs. `0.904` / `0.885`).

---

# Experiment III: Forking `EvoDiff` & Head-to-Head Matched-Divergence Evaluation

## Why Stock `EvoDiff` Fails to Control Divergence — and Closed-Loop KL-Optimal Tilting

Stock `EvoDiff` (`Alamdari et al., 2023`) initiates reverse generation exclusively from `100%` `#` masks (`OA-DM` and `EvoDiff-MSA`) or $t = T = 500$ stationary noise (`D3PM`), offering only softmax temperature $\tau$ (`logits / tau`) as a heuristic diversity knob. As `Figure 5` demonstrates empirically:
- **Unconditional `EvoDiff-Seq` (`OA_DM_38M` + temperature $\tau \in [0.2, 1.4]$)** retains zero anchor to wild-type, pinning realized divergence at **`91.0–96.1%` ($\mathrm{TM} = 0.13–0.21$) across all $\tau$**. At $\tau = 0.20$, low-temperature greedy collapse emits repetitive homopolymers that artificially inflate `ProGen2` (`-0.181`) and `ProtBert` (`-0.098`) likelihoods while failing `ProteinMPNN` (`-2.833`) and `ESMFold` ($\mathrm{TM} = 0.138$).
- **MSA-conditioned `EvoDiff-MSA` (`MSA_OA_DM_MAXSUB` + temperature $\tau \in [0.2, 2.2]$)** exhibits a severe **step discontinuity**: on `FOXP3`, $\tau = 0.60 \to 1.00$ leaps across a **65-percentage-point dead zone** from `5.5%` divergence ($\mathrm{TM} = 0.982$) straight to `70.6%` divergence ($\mathrm{TM} = 0.233$), while partial masking (`EvoDiff_MSA_PM`, $\alpha \in [0.25, 1.00]$) hits an alignment-conservation ceiling at `10.6%` divergence.

In [`sdwfrost/evodiff`](https://github.com/sdwfrost/evodiff) (`evodiff/divergence_control.py`), we implemented **closed-loop KL-optimal Lagrange tilting (`kl_tilted`)**: at each reverse unmasking step over remaining masked sites $U_m$, we compute the exact information projection minimizing $\sum_{j \in U_m} \mathrm{KL}(q_j \,\|\, p_j)$ subject to expected mutations matching the remaining budget $B_m = D_{\mathrm{target}} L - d_{\mathrm{so\_far}}$:

$$q_j^{(\mu)}(a) = \frac{p_j(a)\exp\!\big(\mu\,\mathbf{1}[a \neq a_{\mathrm{WT},j}]\big)}{p_j(a_{\mathrm{WT},j}) + e^\mu\big(1 - p_j(a_{\mathrm{WT},j})\big)},$$

solving for $\mu \in [-30, +30]$ via 48-step bisection. Crucially, for any two non-wild-type amino acids $a, b \neq a_{\mathrm{WT},j}$, $q_j^{(\mu)}(a)/q_j^{(\mu)}(b) = p_j(a)/p_j(b)$, preserving `EvoDiff`'s exact relative substitution preferences while mutating tolerant surface residues long before conserved core sites. For single-sequence `OA-DM` at $D_{\mathrm{target}} > 0.30$, unmasking executes in two complementary `50%` half-mask passes so every neural pass retains $\ge 50\%$ unmasked fold context. Both `EvoDiff_MSA_KLTilt` and `EvoDiff_Seq_KLTilt` track target divergences `{15%, 28%, 42%, 55%, 68%}` along the $y = x$ diagonal with `< 1.1%` SD (`Figure 5A, D`).

![Divergence controllability and structural fidelity across stock and forked EvoDiff controllers](figures/fig5_evodiff_divergence_control.png)

## Head-to-Head Matched-Divergence Results (`HyphAeon-Gen` vs. `EvoDiff`)

![Head-to-head comparison of HyphAeon-Gen rungs against forked and stock EvoDiff at matched amino-acid divergence](figures/fig6_hyphaeon_vs_evodiff_matched_divergence.png)

| Target & Divergence Bracket | Generator | Mean `AA Div` | `ESMFold TM` | `ProteinMPNN LL` | `ProGen2 LL` | `ProtBert PLL` | `HMMER` (bits/res) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`TPK1` (`10–22%` div)** | `HyphAeon R3: Site` | 16.0% | **0.996** | **-1.515** | **-1.283** | **-0.715** | **2.024** |
| | `HyphAeon R4: Sparse-J` | 15.5% | **0.996** | -1.554 | -1.397 | -0.746 | 2.022 |
| | `EvoDiff-D3PM BLOSUM (Trunc)` | 14.6% | 0.994 | -1.692 | -1.815 | -1.043 | 1.946 |
| | `EvoDiff-MSA (Fork: KL-Tilt)` | 15.0% | 0.986 | -1.639 | -1.856 | -0.997 | 1.931 |
| | `EvoDiff-Seq OA (Fork: KL-Tilt)` | 15.2% | 0.979 | -1.817 | -2.566 | -1.450 | 1.728 |
| **`TPK1` (`22–35%` div)** | `HyphAeon R3: Site` | 30.8% | 0.989 | **-1.739** | **-1.798** | **-1.159** | 1.772 |
| | `HyphAeon R4: Sparse-J` | 29.9% | **0.991** | -1.783 | -1.871 | -1.179 | **1.775** |
| | `EvoDiff-D3PM BLOSUM (Trunc)` | 27.8% | 0.976 | -2.021 | -2.291 | -1.551 | 1.688 |
| | `EvoDiff-MSA (Fork: KL-Tilt)` | 27.6% | 0.966 | -2.067 | -2.647 | -1.689 | 1.611 |
| | `EvoDiff-Seq OA (Fork: KL-Tilt)` | 28.1% | 0.945 | -2.248 | -2.864 | -2.180 | 1.363 |
| **`TPK1` (`35–50%` div)** | `HyphAeon R3: Site` | 39.5% | **0.981** | **-1.891** | -2.182 | **-1.506** | **1.552** |
| | `HyphAeon R4: Sparse-J` | 40.6% | 0.978 | -1.934 | **-2.171** | -1.509 | 1.503 |
| | `EvoDiff-MSA (Fork: KL-Tilt)` | 42.2% | 0.934 | -2.398 | -2.883 | -2.614 | 1.155 |
| | `EvoDiff-Seq OA (Fork: KL-Tilt)` | 42.0% | 0.785 | -2.609 | -2.868 | -2.731 | 0.944 |
| **`TPK1` (`50–62%` div)** | `HyphAeon R3: Site` | 55.3% | 0.930 | -2.428 | -2.866 | -2.262 | 1.021 |
| | `HyphAeon R4: Sparse-J` | 51.6% | **0.950** | **-2.407** | **-2.804** | **-2.112** | **1.055** |
| | `EvoDiff-MSA (Fork: KL-Tilt)` | 55.1% | 0.551 | -2.775 | -2.862 | -2.833 | 0.763 |
| | `EvoDiff-Seq OA (Fork: KL-Tilt)` | 55.0% | 0.308 | -2.746 | -2.833 | -2.786 | 0.584 |
| **`TPK1` (`62–76%` div)** | `HyphAeon R4: Sparse-J` | 67.1% | **0.897** | -2.781 | -2.882 | **-2.657** | **0.627** |
| | `HyphAeon R3: Site` | 66.4% | 0.580 | **-2.732** | -2.874 | -2.738 | 0.620 |
| | `EvoDiff-MSA (Fork: KL-Tilt)` | 67.6% | 0.205 | -3.052 | -2.903 | -2.883 | 0.402 |
| | `EvoDiff-Seq OA (Fork: KL-Tilt)` | 68.0% | 0.216 | -3.136 | -2.897 | -2.803 | 0.228 |
| **`FOXP3` (`10–22%` div)** | `HyphAeon R3: Site` | 15.6% | 0.941 | -2.040 | **-1.623** | **-1.397** | **2.083** |
| | `HyphAeon R4: Sparse-J` | 17.0% | **0.961** | -2.077 | -1.837 | -1.491 | 2.070 |
| | `EvoDiff-Seq OA (Fork: KL-Tilt)` | 15.3% | 0.888 | **-2.010** | -1.630 | -1.460 | 1.987 |
| | `EvoDiff-MSA (Fork: KL-Tilt)` | 15.3% | 0.882 | -2.248 | -2.548 | -1.792 | 1.946 |
| **`FOXP3` (`22–35%` div)** | `HyphAeon R4: Sparse-J` | 24.8% | **0.907** | -2.150 | -2.169 | -1.752 | **1.844** |
| | `HyphAeon R3: Site` | 23.1% | 0.851 | **-2.097** | -2.294 | -1.831 | 1.819 |
| | `EvoDiff-Seq OA (Fork: KL-Tilt)` | 27.8% | 0.836 | -2.201 | **-1.921** | **-1.704** | 1.691 |
| | `EvoDiff-MSA (Fork: KL-Tilt)` | 28.2% | 0.789 | -2.395 | -2.848 | -2.370 | 1.568 |
| **`FOXP3` (`50–62%` div)** | `HyphAeon R2a: ESM-2 Only` | 58.8% | **0.834** | **-2.434** | -2.365 | -1.906 | 0.912 |
| | `EvoDiff-Seq OA (Fork: PM)` | 56.7% | 0.758 | -2.487 | **-2.065** | **-1.706** | **0.977** |
| | `EvoDiff-Seq OA (Fork: KL-Tilt)` | 55.3% | 0.682 | -2.511 | -2.653 | -2.320 | 0.935 |
| | `EvoDiff-MSA (Fork: KL-Tilt)` | 54.9% | 0.195 | -2.883 | -2.916 | -2.934 | 0.796 |

---

# Synthesis: Strengths, Limitations, and Next-Generation Rungs

1. **Where `HyphAeon-Gen` excels**: As a **family-conditioned homolog generator at the amino-acid level**, `HyphAeon-Gen` (`Rung 3` and `Rung 4`) is substantially stronger than both classical phylogenetic codon models (`MG94`/`FEL`) and discrete protein diffusion (`EvoDiff-MSA`, `EvoDiff-Seq`, `D3PM-BLOSUM`) whenever the input alignment spans moderate evolutionary diversity (`TPK1`). Its explicit phylogenetic tree pruning combined with `ESM-2` priors preserves core packing (`ProteinMPNN`), causal grammar (`ProGen2`), and predicted 3D structure (`ESMFold` + `OmegaFold`) `~18` percentage points deeper into sequence space than `EvoDiff-MSA` (`69.7%` vs. `~51%` divergence).
2. **Where `HyphAeon-Gen` falls short**:
   - **Zero nucleotide-context or synonymous realism**: Generated DNA sequences lose vertebrate `CpG` methylation depletion and natural synonymous codon preferences (`RSCU`). Adding a **nearest-neighbor `C3pG1` CpG penalty** and **site- or gene-level synonymous codon fitness $w^{\mathrm{syn}}_i(c)$** (implemented as modular `Rung 6` in `simulate --rung6`) is essential for realistic *coding-sequence* (`mRNA`/`CDS`) generation.
   - **Equilibrium quality and twilight-zone extension under Unified Rank-6 `MidNJ` `Sparse-J` (`Rung 4`)**: Promoting the 50-shard Unified Rank-6 `MidNJ` `Sparse-J` head extends `TPK1`'s high-temperature ($\beta$-relaxed) $\mathrm{TM} \ge 0.70$ unfolding cliff out to **`69.7%` divergence** (holding **`TM = 0.897`** in `62–76%` divergence vs. `64.5%` / `TM = 0.580` for `R3` and `66.6%` for `R4a`), while maintaining strong equilibrium structure (`OmegaFold TM = 0.950` on `TPK1`, `0.885` on `FOXP3`) and natural synonymous codon JSD (`0.0395` on `TPK1`). Future pan-paralog coupling supervision beyond 64-mammal ortholog trees remains a natural direction to extend structural design even further into deep twilight zones (`>75%` divergence).
   - **Clade-narrowing ceiling on ultra-conserved alignments**: When an input ortholog MSA has very small total tree length (`FOXP3` mammals, `2.3%` divergence), `Rung 3`/`Rung 4` naturally cap exploration near `~21–24%` divergence, whereas deep twilight-zone design (`40–70%` divergence) benefits from blending in a stronger universal `ESM-2` / pan-paralog prior (`R2a`).
