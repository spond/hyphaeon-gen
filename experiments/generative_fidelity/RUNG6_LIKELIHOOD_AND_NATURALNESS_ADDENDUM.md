# Rung 6 Addendum: Cross-Rung Sequence Likelihoods, Tree Likelihoods, & Coding-DNA Naturalness

This addendum extends Conclusion #6 of [`REPORT.md`](REPORT.md) by evaluating unified **`Rung 6`** (`src/hyphaeon_gen/rung6.py`, `hyphaeon-gen simulate --rung6`) under the promoted Unified Rank-6 `Sparse-J` checkpoint (`5483fb8`) across both **per-sequence normalized 61-codon log-likelihoods / pseudo-log-likelihoods (`PLL`)** and **64-mammal phylogenetic tree log-likelihoods**.

---

## 1. Exact Per-Sequence Normalized Log-Likelihoods Across Rungs (`nats/codon`, 80/20 Held-Out Taxa Split)

By the chain rule, any probability model over sense-codon sequences $\mathbf{c} \in \{1,\dots,61\}^L$ with amino-acid translation $\mathbf{a} = \mathrm{AA}(\mathbf{c})$ decomposes into

$$\log P_m(\mathbf{c}) = \log P_m(\mathbf{a}) + \log P_m(\mathbf{c} \mid \mathbf{a}).$$

For site-independent rungs (`R0: CF3x4`, `R2a: ESM-2`, `R3: HyphAeon Site`), $\mathrm{PLL}_m(\mathbf{c}) \equiv \frac{1}{L}\log P_m(\mathbf{c})$ is exact; for coupled `R4: Sparse-J` and `R4 + Rung 6`, $\mathrm{PLL}_m(\mathbf{c}) = \frac{1}{L}\sum_{i=1}^L \log P_m(c_i \mid \mathbf{c}_{-i})$ uses exact 61-state local normalization; and `Rung 6`'s conditional coding-DNA term $\log P_{\mathrm{R6}}(\mathbf{c} \mid \mathbf{a})$ is normalized **without approximation** via an $O(L)$ 1D forward transfer matrix (`compute_rung6_conditional_cds_log_likelihood`).

| Target | Sequence Cohort | `R0` (`CF3x4`) | `R2a` (`ESM-2`) | `R3` (`Site`) | `R4` (`Sparse-J`) | **`R4 + Rung 6`** | Exact $\log P_{\mathrm{CF}}(\mathbf{c}\mid\mathbf{a})$ | **Exact $\log P_{\mathrm{R6}}(\mathbf{c}\mid\mathbf{a})$** | `Whole-CpG O/E` | `C3pG1 O/E` | `RSCU JSD` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`TPK1`** ($L=243$) | **Held-Out Natural Mammals** | `-4.0623` | `-1.7042` | `-2.1836` | `-2.0016` | **`-1.4735`** | `-1.1292` | **`-0.6109`** | **`0.426`** | **`0.389`** | **`0.0188`** |
| `TPK1` | `R4 DeNovo` (`CF3x4`) | `-4.0766` | `-2.9194` | `-2.3657` | `-2.3612` | `-3.1200` | `-1.2238` | `-1.6745` | `0.949` | `0.982` | `0.0476` |
| `TPK1` | **`+Rung 6 DeNovo` (`--rung6-cds-only`)** | `-4.0666` | `-2.8704` | `-2.3586` | **`-2.3517`** | `-2.1547` | `-1.2072` | **`-0.8586`** | **`0.453`** | **`0.371`** | **`0.0196`** |
| `TPK1` | **`+Rung 6 DeNovo` (`--rung6`)** | `-4.0638` | `-2.8659` | `-2.3626` | `-2.3563` | **`-1.9826`** | `-1.1983` | **`-0.8631`** | **`0.483`** | **`0.411`** | **`0.0214`** |
| `TPK1` | `R4 Tree Tips` (`CF3x4`) | `-4.0762` | `-1.9455` | `-2.3070` | `-2.1970` | `-2.1023` | `-1.1546` | `-1.0559` | `0.497` | `0.536` | `0.0173` |
| `TPK1` | **`+Rung 6 Tree Tips`** | `-4.0760` | `-1.9131` | `-2.2871` | **`-2.1822`** | **`-1.5956`** | `-1.1615` | **`-0.6059`** | **`0.396`/`0.321`** | **`0.402`/`0.273`** | **`0.0172`** |
| **`FOXP3`** ($L=431$) | **Held-Out Natural Mammals** | `-3.9959` | `-3.5143` | `-2.7391` | `-2.3757` | **`-1.7480`** | `-1.1039` | **`-0.5399`** | **`0.290`** | **`0.256`** | **`0.0120`** |
| `FOXP3` | `R4 DeNovo` (`CF3x4`) | `-3.9715` | `-3.6878` | `-2.9478` | `-2.9360` | `-3.9094` | `-1.1663` | `-1.6513` | `0.988` | `1.008` | `0.0536` |
| `FOXP3` | **`+Rung 6 DeNovo` (`--rung6-cds-only`)** | `-3.9876` | `-3.6967` | `-2.9571` | `-2.9423` | `-3.3879` | `-1.1882` | **`-0.8419`** | **`0.357`** | **`0.329`** | **`0.0121`** |
| `FOXP3` | **`+Rung 6 DeNovo` (`--rung6`)** | `-3.9871` | `-3.6932` | `-2.9555` | `-2.9451` | **`-2.4735`** | `-1.1944` | **`-0.8261`** | **`0.349`** | **`0.300`** | **`0.0123`** |
| `FOXP3` | `R4 Tree Tips` (`CF3x4`) | `-3.9399` | `-3.4971` | `-2.8429` | `-2.5301` | `-2.3883` | `-1.0438` | `-0.8881` | `0.487` | `0.540` | `0.0152` |
| `FOXP3` | **`+Rung 6 Tree Tips`** | `-3.9826` | `-3.5228` | `-2.8168` | **`-2.5004`** | **`-1.7873`** | `-1.0985` | **`-0.4731`** | **`0.290`/`0.289`** | **`0.234`/`0.239`** | **`0.0099`** |

---

## 2. Out-of-Sample Spatial-Block × Taxon Validation & Phylogenetic Tree Log-Likelihoods

1. **Zero protein-likelihood tradeoff, large coding-DNA likelihood gain:**
   - Under protein/amino-acid models (`R0`–`R4`), `+Rung 6` sequences score identically to `R4` (`-2.356` vs. `-2.361` nats/codon on `TPK1`; `-2.945` vs. `-2.936` on `FOXP3`), confirming exact amino-acid marginal preservation.
   - Under `R4 + Rung 6`, `R4` (`CF3x4`) sequences lose **`-276` nats/sequence (`TPK1`)** and **`-619` nats/sequence (`FOXP3`)** due to unmethylated `CpG` placement, whereas `+Rung 6` tree tips (`-1.596` / `-1.787`) match real held-out mammals (`-1.474` / `-1.748`).
2. **Doubly-held-out spatial-block × taxon transfer (`0` site-specific `h_syn[i]`):**
   - Holding out 5 contiguous spatial CDS blocks $\times$ 20% unseen taxa and transferring *only* the global gene `F61/DF61` + `4×4` `C3pG1` `j_dinuc` matrix yields **`+7.28` nats/CDS (`65.6%` win rate) on `TPK1`** and **`+77.96` nats/CDS (`100.0%` win rate) on `FOXP3`** over `CF3x4` (`+66.7` nats/taxon across 32 vertebrate genes on 80/20 taxon holdout, `100.0%` win rate).
3. **Why `Rung 6` belongs in `simulate` rather than retrofitting frozen `Rung 3` `analyze`:**
   - Upgrading unpretrained `Rung 0` (`MG94 + CF3x4` $\to$ `MG94 + Rung 6 F61`, 5-fold site CV, same 2 free scalars `c_0, omega_0`) improves `FOXP3` 64-mammal Felsenstein tree LogL by **`+198.54` nats** (`-20,484.09 -> -20,285.55`).
   - By contrast, bolting homogeneous `F61` directly onto `Rung 3` *without retraining `Stage-A`* slightly lowers single-$Q$ tree LogL (`-82.6` nats on `TPK1`, `-36.8` nats on `FOXP3`) because `Rung 3`'s neural `alpha_r3` rate head was calibrated end-to-end under `CF3x4` and mammalian clades exhibit strong lineage `GC3` heterogeneity (`0.44–0.79` on `TPK1`). Keeping `Rung 6` modular in `simulate --rung6` preserves frozen `Rung 0–4` tree-likelihood contracts while restoring full mammalian `CDS` realism.
