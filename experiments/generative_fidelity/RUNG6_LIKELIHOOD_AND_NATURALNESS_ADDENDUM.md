# Rung 6 Addendum: Cross-Rung Sequence Likelihoods, Tree Likelihoods, & Coding-DNA Naturalness

This addendum extends Conclusion #6 of [`REPORT.md`](REPORT.md) by evaluating unified **`Rung 6`** (`src/hyphaeon_gen/rung6.py`, `hyphaeon-gen simulate --rung6`) under the promoted `MidNJ` Unified Rank-6 `Sparse-J` checkpoint (`e156d0c`) across both **per-sequence normalized 61-codon log-likelihoods / pseudo-log-likelihoods (`PLL`)** and **64-mammal phylogenetic tree log-likelihoods**.

---

## 1. Exact Per-Sequence Normalized Log-Likelihoods Across Rungs (`nats/codon`, 80/20 Held-Out Taxa Split)

By the chain rule, any probability model over sense-codon sequences $\mathbf{c} \in \{1,\dots,61\}^L$ with amino-acid translation $\mathbf{a} = \mathrm{AA}(\mathbf{c})$ decomposes into

$$\log P_m(\mathbf{c}) = \log P_m(\mathbf{a}) + \log P_m(\mathbf{c} \mid \mathbf{a}).$$

For site-independent rungs (`R0: CF3x4`, `R2a: ESM-2`, `R3: HyphAeon Site`), $\mathrm{PLL}_m(\mathbf{c}) \equiv \frac{1}{L}\log P_m(\mathbf{c})$ is exact; for coupled `R4: Sparse-J` and `R4 + Rung 6`, $\mathrm{PLL}_m(\mathbf{c}) = \frac{1}{L}\sum_{i=1}^L \log P_m(c_i \mid \mathbf{c}_{-i})$ uses exact 61-state local normalization; and `Rung 6`'s conditional coding-DNA term $\log P_{\mathrm{R6}}(\mathbf{c} \mid \mathbf{a})$ is normalized **without approximation** via an $O(L)$ 1D forward transfer matrix (`compute_rung6_conditional_cds_log_likelihood`). Full values are archived in [`rung6_cross_rung_likelihoods.csv`](data/sequence_naturalness/rung6_cross_rung_likelihoods.csv).

| Target | Sequence Cohort | `R0` (`CF3x4`) | `R2a` (`ESM-2`) | `R3` (`Site`) | `R4` (`Sparse-J`) | **`R4 + Rung 6`** | Exact $\log P_{\mathrm{CF}}(\mathbf{c}\mid\mathbf{a})$ | **Exact $\log P_{\mathrm{R6}}(\mathbf{c}\mid\mathbf{a})$** | `Whole-CpG O/E` | `C3pG1 O/E` | `RSCU JSD` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`TPK1`** ($L=243$) | **Held-Out Natural Mammals** | `-4.0643` | `-1.6649` | `-2.0192` | `-1.8600` | **`-1.3018`** | `-1.1349` | **`-0.5928`** | **`0.395`** | **`0.358`** | **`0.0159`** |
| `TPK1` | `R4 DeNovo` (`CF3x4`) | `-4.0835` | `-3.0052` | `-2.2764` | `-2.2630` | `-3.0110` | `-1.2234` | `-1.6556` | `0.952` | `1.026` | `0.0412` |
| `TPK1` | **`+Rung 6 DeNovo` (`--rung6-cds-only`)** | `-4.0697` | `-2.8995` | `-2.2410` | **`-2.2278`** | `-2.1066` | `-1.2038` | **`-0.8245`** | **`0.446`** | **`0.394`** | **`0.0220`** |
| `TPK1` | **`+Rung 6 DeNovo` (`--rung6`)** | `-4.0700` | `-2.9197` | `-2.2612` | `-2.2395` | **`-1.8328`** | `-1.2056` | **`-0.8385`** | **`0.466`** | **`0.384`** | **`0.0216`** |
| `TPK1` | `R4 Tree Tips` (`CF3x4`) | `-4.0762` | `-1.8190` | `-2.1056` | `-2.0067` | `-1.8926` | `-1.1425` | `-1.0278` | `0.585` | `0.569` | `0.0296` |
| `TPK1` | **`+Rung 6 Tree Tips`** | `-4.0915` | `-1.7557` | `-2.0693` | **`-1.9565`** | **`-1.3781`** | `-1.1652` | **`-0.6163`** | **`0.356`** | **`0.262`** | **`0.0196`** |
| **`FOXP3`** ($L=431$) | **Held-Out Natural Mammals** | `-3.9747` | `-3.4883` | `-2.2949` | `-2.0288` | **`-1.4301`** | `-1.0859` | **`-0.5288`** | **`0.315`** | **`0.287`** | **`0.0130`** |
| `FOXP3` | `R4 DeNovo` (`CF3x4`) | `-3.9743` | `-3.6120` | `-2.8318` | `-2.7991` | `-3.5378` | `-1.1395` | `-1.6374` | `0.965` | `0.985` | `0.0524` |
| `FOXP3` | **`+Rung 6 DeNovo` (`--rung6-cds-only`)** | `-3.9977` | `-3.6666` | `-2.8583` | `-2.8245` | `-2.6614` | `-1.1711` | **`-0.7779`** | **`0.339`** | **`0.283`** | **`0.0122`** |
| `FOXP3` | **`+Rung 6 DeNovo` (`--rung6`)** | `-3.9952` | `-3.6388` | `-2.8330` | `-2.8056` | **`-2.3330`** | `-1.1635` | **`-0.7734`** | **`0.336`** | **`0.277`** | **`0.0132`** |
| `FOXP3` | `R4 Tree Tips` (`CF3x4`) | `-3.9574` | `-3.4890` | `-2.4294` | `-2.2164` | `-2.1174` | `-1.0661` | `-0.9258` | `0.608` | `0.626` | `0.0222` |
| `FOXP3` | **`+Rung 6 Tree Tips`** | `-3.9710` | `-3.4938` | `-2.3732` | **`-2.1272`** | **`-1.4457`** | `-1.0884` | **`-0.4677`** | **`0.258`** | **`0.164`** | **`0.0118`** |

---

## 2. Out-of-Sample Spatial-Block × Taxon Validation & Phylogenetic Tree Log-Likelihoods

1. **Zero protein-likelihood tradeoff, large coding-DNA likelihood gain:**
   - Under protein/amino-acid models (`R0`–`R4`), `+Rung 6` de novo sequences score virtually identically to `R4` (`-2.240` vs. `-2.263` nats/codon on `TPK1`; `-2.806` vs. `-2.799` on `FOXP3`), confirming exact amino-acid marginal preservation.
   - Under `R4 + Rung 6`, `R4` (`CF3x4`) de novo sequences lose **`-415` nats/sequence (`TPK1`)** and **`-1,093` nats/sequence (`FOXP3`, `85`-AA domain / `431`-AA CDS)** relative to held-out natural mammals due to unmethylated `CpG` placement, whereas `+Rung 6` tree tips (`-1.378` / `-1.446`) match real held-out mammals (`-1.302` / `-1.430`).
2. **Doubly-held-out spatial-block × taxon transfer (`0` site-specific `h_syn[i]`):**
   - Holding out 5 contiguous spatial CDS blocks $\times$ 20% unseen taxa and transferring *only* the global gene `F61/DF61` + `4×4` `C3pG1` `j_dinuc` matrix yields **`+7.28` nats/CDS (`65.6%` win rate) on `TPK1`** and **`+77.96` nats/CDS (`100.0%` win rate) on `FOXP3`** over `CF3x4` (`+66.7` nats/taxon across 32 vertebrate genes on 80/20 taxon holdout, `100.0%` win rate).
3. **Why `Rung 6` belongs in `simulate` rather than retrofitting frozen `Rung 3` `analyze`:**
   - Upgrading unpretrained `Rung 0` (`MG94 + CF3x4` $\to$ `MG94 + Rung 6 F61`, 5-fold site CV, same 2 free scalars `c_0, omega_0`) improves `FOXP3` 64-mammal Felsenstein tree LogL by **`+198.54` nats** (`-20,484.09 -> -20,285.55`).
   - By contrast, bolting homogeneous `F61` directly onto `Rung 3` *without retraining `Stage-A`* slightly lowers single-$Q$ tree LogL (`-82.6` nats on `TPK1`, `-36.8` nats on `FOXP3`) because `Rung 3`'s neural `alpha_r3` rate head was calibrated end-to-end under `CF3x4` and mammalian clades exhibit strong lineage `GC3` heterogeneity (`0.44–0.79` on `TPK1`). Keeping `Rung 6` modular in `simulate --rung6` preserves frozen `Rung 0–4` tree-likelihood contracts while restoring full mammalian `CDS` realism.
