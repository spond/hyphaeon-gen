# Rung 4 `Sparse-J` Candidate Contact Graph (`\mathcal{E}`) Coverage & `100% <8 Å` 3D-Contact Injection Audit

**Script:** `/Users/sergei/Projects/full-sequence/hyphaeon_gen_toga/v4_overnight/m3/m3_audit_graph_coverage.py`  
**Raw Data JSON:** `/Users/sergei/Projects/full-sequence/hyphaeon_gen_paper/data/sparsej_graph_coverage_audit.json`  
**Frozen Checkpoint Audited (Zero Retraining):** `~/hyphaeon_gen_toga/checkpoints_v4_sparsej/hyphaeon_gen_v4_rung4_sparsej_best.pt` (paired with frozen Rung 3 `hyphaeon_gen_v4_rung3_best.pt`)  
**Structures & Alignments:** Authentic 64-species mammalian codon alignments + cached strictly-`float32` `facebook/esmfold_v1` wild-type (`hg38`) PDB structures across the exact `30` unseen `<30%`-ID test proteins (`17` natively folded with `WT pLDDT >= 75`, mean `pLDDT = 86.93`), plus `TPK1` (`L=243`, `WT pLDDT = 92.73`) and `FOXP3` (cached winged-helix Forkhead domain `[336:421]`, `L=85`, `WT pLDDT = 82.07`, and full-length `[0:431]`, `WT pLDDT = 54.93`).

---

## 0. Scientific Integrity & Bit-Exact Parity Gates

All four automated audit assertions passed with zero synthetic placeholders and zero retraining:

1. **Gate 1 — Bit-Exact Edge Feature Reconstruction Parity (`esm2_k4` Cache vs Reconstructed `L × L` Matrices):**
   - `max |C_bar_reconstructed - edge_feat[:, 0]| = 0.00e+00` (`float32` `K=4` medoid ACL-weighted `ESM-2 650M` contact map)
   - `max |z_aeon/5 - edge_feat[:, 3]| = 0.00e+00` (tree-whitened pretrained `HyphAeon` APC `z`-score)
   - `max |z_phylo/5 - edge_feat[:, 4]| = 0.00e+00` (tree-whitened one-hot MSA APC `z`-score)
   - `max |0.5*(mean(sigma_i)+mean(sigma_j)) - edge_feat[:, 5]| = 3.39e-08`
2. **Gate 2 — Exact 61-State Continuous-Time Hobolth–Stone Path-Integral Parity (`n_bridges = 64`):**
   - Vectorized `O(1 + deg)` incremental survival integration vs naive `O(|E|)` full recomputation: `max |diff| = 4.44e-15` nats.
   - Locked benchmark reproduction (`eval_sparsej_all.json`): `TPK1` `+144.892614` vs `+144.892614` nats (`|diff| = 3.50e-07`, `mean ESS = 35.01`); `FOXP3` `+388.875464` vs `+388.875464` nats (`|diff| = 6.85e-07`, `mean ESS = 21.31`).
3. **Gate 3 — Wild-Type PDB Sequence Identity:** `33 / 33` cached `float32` `ESMFold` WT PDBs (`30` unseen test proteins/domains + `TPK1` + `FOXP3` Forkhead + `FOXP3` Full) matched the `hg38` alignment amino-acid sequence at `100.0%` identity (`0` mismatches).
4. **Gate 4 — Locked Mammalian CPD Baseline Reproduction:** Under default `(6, 4, z>=2.0)`, reproduced `423 / 480` (`88.125%`, `p = 5.81e-67`) all-splits pathogenic CPDs and `26 / 28` (`92.857%`, `p = 1.02e-06`) unseen `<30%`-ID test CPDs rescued (`\Delta\Delta E > 0` vs `hg38`).

---

## 1. Check 1 — Structural Contact Recall & Outside-`\mathcal{E}` Residual Co-Substitution Audit

### 1A. Long-Range (`|i - j| >= 5`) 3D Contact Recall Across Candidate Graph Budgets

Evaluated on all long-range (`|i - j| >= 5`) residue pairs inside the cached `float32` `ESMFold` WT structures (`C-beta` uses explicit PDB `CB` coordinates for all 19 non-Glycine residues and `CA` for `GLY`; `heavy` denotes minimum inter-residue heavy-atom distance across all non-hydrogen PDB `ATOM` records):

#### `17` Natively Folded Unseen `<30%`-ID Test Proteins/Domains (`WT pLDDT >= 75`, `6,362` folded residues, mean `pLDDT = 86.93`)

| 3D Contact Threshold | True LR Contacts | `(a) tight (3, 2, z>=2.5)` Pooled (Macro) | `(b) default Sparse-J (6, 4, z>=2.0)` Pooled (Macro) | `default` Active (`\|\|J\|\|_F > 0`) Pooled (Macro) | `(c) wide cache (16, 8, z>=1.5)` Pooled (Macro) | `default` LR Precision | `wide` LR Precision |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C-alpha < 6 Å`** | `3,136` | `49.11%` (`53.98%`) | **`64.73%` (`68.94%`)** | `12.56%` (`13.53%`) | `81.31%` (`84.46%`) | `4.96%` | `2.70%` |
| **`C-alpha < 8 Å`** | `9,782` | `41.03%` (`44.36%`) | **`56.56%` (`61.12%`)** | `12.55%` (`13.88%`) | `74.77%` (`78.15%`) | `13.53%` | `7.75%` |
| **`C-alpha < 10 Å`** | `30,009` | `24.06%` (`24.36%`) | **`36.87%` (`37.92%`)** | `9.11%` (`9.53%`) | `58.54%` (`60.68%`) | `27.06%` | `18.62%` |
| **`C-beta < 8 Å`** | `11,779` | `41.33%` (`43.45%`) | **`56.78%` (`61.31%`)** | `12.73%` (`14.89%`) | `74.39%` (`77.86%`) | `16.36%` | `9.29%` |
| **`Heavy-atom < 5 Å`** | `12,885` | `38.40%` (`38.32%`) | **`52.88%` (`52.74%`)** | `11.94%` (`12.05%`) | `70.01%` (`70.32%`) | `16.66%` | `9.56%` |
| **`Heavy-atom < 8 Å`** | `47,650` | `19.15%` (`20.70%`) | **`30.72%` (`32.89%`)** | `8.01%` (`9.12%`) | `52.82%` (`55.74%`) | `35.80%` | `26.67%` |

#### All `30` Unseen `<30%`-ID Test Proteins/Domains (`10,552` folded residues, mean `pLDDT = 77.30`)

| 3D Contact Threshold | True LR Contacts | `(a) tight (3, 2, z>=2.5)` Pooled (Macro) | `(b) default Sparse-J (6, 4, z>=2.0)` Pooled (Macro) | `default` Active (`\|\|J\|\|_F > 0`) Pooled (Macro) | `(c) wide cache (16, 8, z>=1.5)` Pooled (Macro) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **`C-alpha < 6 Å`** | `3,858` | `49.40%` (`53.22%`) | **`65.19%` (`73.72%`)** | `12.44%` (`13.86%`) | `81.86%` (`86.58%`) |
| **`C-alpha < 8 Å`** | `12,225` | `41.63%` (`48.61%`) | **`57.26%` (`63.94%`)** | `12.73%` (`13.18%`) | `75.61%` (`80.01%`) |
| **`C-alpha < 10 Å`** | `39,199` | `25.16%` (`27.37%`) | **`38.15%` (`41.17%`)** | `9.48%` (`9.89%`) | `59.89%` (`63.54%`) |
| **`C-beta < 8 Å`** | `14,859` | `41.60%` (`46.69%`) | **`56.84%` (`62.56%`)** | `12.65%` (`12.78%`) | `74.40%` (`77.58%`) |
| **`Heavy-atom < 5 Å`** | `16,671` | `38.28%` (`39.65%`) | **`52.58%` (`53.27%`)** | `11.95%` (`11.18%`) | `69.71%` (`69.30%`) |
| **`Heavy-atom < 8 Å`** | `63,143` | `20.21%` (`23.30%`) | **`32.13%` (`36.30%`)** | `8.39%` (`9.36%`) | `54.22%` (`59.07%`) |

#### Case-Study Proteins: `TPK1` & `FOXP3`

| Protein / Domain | `C-alpha < 6 Å` (`tight / default / wide`) | `C-alpha < 8 Å` (`tight / default / wide`) | `C-alpha < 10 Å` (`tight / default / wide`) | `C-beta < 8 Å` (`tight / default / wide`) | `Heavy < 5 Å` (`tight / default / wide`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TPK1 [0:243]`** (`pLDDT=92.73`) | `43.2% / 60.2% / 80.6%` (`n=206`) | `38.4% / 54.7% / 80.8%` (`n=537`) | `26.3% / 41.6% / 67.4%` (`n=1,344`) | `40.8% / 57.2% / 81.1%` (`n=635`) | `40.8% / 58.0% / 80.6%` (`n=655`) |
| **`FOXP3 Forkhead [336:421]`** (`pLDDT=82.07`) | `72.0% / 92.0% / 96.0%` (`n=25`) | `66.7% / 84.7% / 93.1%` (`n=72`) | `37.4% / 52.5% / 72.4%` (`n=257`) | `67.6% / 85.3% / 94.1%` (`n=102`) | `59.2% / 80.0% / 91.7%` (`n=120`) |
| **`FOXP3 Full [0:431]`** (`pLDDT=54.93`) | `61.8% / 76.4% / 83.6%` (`n=55`) | `44.5% / 59.0% / 71.6%` (`n=229`) | `27.5% / 41.0% / 60.6%` (`n=885`) | `41.3% / 53.9% / 66.1%` (`n=310`) | `37.2% / 52.6% / 67.9%` (`n=352`) |

---

### 1B. Exhaustive `\binom{L}{2}` Disjoint Sister-Cherry Co-Substitution Partition

Across all `\binom{L}{2}` long-range (`|i - j| >= 5`) site pairs on the natural 64-species alignments, disjoint phylogenetic sister-species cherries `(X, Y)` were extracted directly from the Newick trees (`579` disjoint cherries across the `30` test genes; `333` across the `17` natively folded test genes; `16` in `TPK1`; `20` in `FOXP3`).

Note on branch-length covariance: even for completely uncoupled distant pairs (`Bucket 3: Outside wide`, `93.7%` of all `\binom{L}{2}` pairs), heterogeneous branch lengths across sister cherries induce a small baseline positive correlation (`p_both / E[p_i p_j] = 1 + CV(branch)^2 ≈ 1.076x` on the 30 test genes, `1.015x` on `TPK1`, `1.045x` on `FOXP3`). Below we report **both** raw site-marginal expectations (`p_indep = E[p_i p_j]`, `raw_excess = obs_both - exp_both`) **and** contact-specific excess above the Bucket-3 background rate / exact Rasch-IPF site×cherry branch-length-conditioned independent expectations (`branch_adj_ratio`, `branch_adj_excess`):

#### All `30` Unseen `<30%`-ID Test Genes (`2,887,023` LR pairs; `52,820,657` valid cherry-pair observations; `522,957` simultaneous co-substitutions)

| Bucket of `\binom{L}{2}` Long-Range Pairs (`\|i-j\| >= 5`) | LR Pairs (`%` of `\binom{L}{2}`) | `obs_both` | `exp_both` (`E[p_i p_j]`) | `p_both` | `p_indep` | Excess Ratio `p_both / p_indep` | Ratio vs Outside-Wide | Raw Excess (`obs - exp`) | Contact Excess Above Outside-Wide | Branch-Adj Ratio (Excess Events) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| **1. Inside default `\mathcal{E}` `(6, 4, z>=2.0)`** | `78,468` (`2.72%`) | `19,512` | `10,182.7` | `0.013325` | `0.006954` | **`1.916x`** | **`1.780x`** | **`+9,329.3`** | **`+8,551.2` (`68.5%`)** | **`1.657x` (`+7,735.1`)** |
| └─ *1a. Active Sparse-J (`\|\|J\|\|_F > 0`)* | `31,673` (`1.10%`) | `19,375` | `9,816.3` | `0.033109` | `0.016774` | **`1.974x`** | **`1.834x`** | **`+9,558.7`** | **`+8,808.6`** | **`1.716x` (`+8,084.9`)** |
| └─ *1b. ReLU-Pruned (`\|\|J\|\|_F == 0`)* | `46,795` (`1.62%`) | `137` | `366.4` | `0.000156` | `0.000417` | `0.374x` | `0.347x` | `-229.4` | `-257.4` | `0.281x` (`-349.8`) |
| **2. Wide-only tail `(16,8,z>=1.5) \setminus (6,4,z>=2.0)`** | `104,089` (`3.61%`) | `20,100` | `15,028.1` | `0.010423` | `0.007793` | **`1.337x`** | **`1.243x`** | **`+5,071.9`** | **`+3,923.6` (`31.5%`)** | **`1.178x` (`+3,041.8`)** |
| **3. Outside wide graph (remaining `\binom{L}{2}`)** | `2,704,466` (`93.68%`) | `483,345` | `449,032.2` | `0.009779` | `0.009085` | `1.076x` | `1.000x` | `+34,312.8` | `+0.0` (`0.0%`) | `0.966x` (`-16,989.8`) |

#### `17` Natively Folded Unseen `<30%`-ID Test Genes (`WT pLDDT >= 75`, `2,018,367` LR pairs)

| Bucket of `\binom{L}{2}` Long-Range Pairs (`\|i-j\| >= 5`) | LR Pairs (`%` of `\binom{L}{2}`) | `obs_both` | `exp_both` (`E[p_i p_j]`) | `p_both` | `p_indep` | Excess Ratio `p_both / p_indep` | Ratio vs Outside-Wide | Raw Excess (`obs - exp`) | Contact Excess Above Outside-Wide | Branch-Adj Ratio (Excess Events) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| **1. Inside default `\mathcal{E}` `(6, 4, z>=2.0)`** | `50,222` (`2.49%`) | `12,733` | `6,548.7` | `0.013295` | `0.006838` | **`1.944x`** | **`1.787x`** | **`+6,184.3`** | **`+5,608.5` (`66.3%`)** | **`1.685x` (`+5,177.9`)** |
| └─ *1a. Active Sparse-J (`\|\|J\|\|_F > 0`)* | `20,190` (`1.00%`) | `12,679` | `6,322.2` | `0.033304` | `0.016607` | **`2.005x`** | **`1.843x`** | **`+6,356.8`** | **`+5,801.0`** | **`1.743x` (`+5,406.2`)** |
| └─ *1b. ReLU-Pruned (`\|\|J\|\|_F == 0`)* | `30,032` (`1.49%`) | `54` | `226.5` | `0.000094` | `0.000393` | `0.238x` | `0.219x` | `-172.5` | `-192.4` | `0.191x` (`-228.4`) |
| **2. Wide-only tail `(16,8) \setminus (6,4)`** | `65,735` (`3.26%`) | `13,561` | `9,845.8` | `0.010872` | `0.007893` | **`1.377x`** | **`1.266x`** | **`+3,715.2`** | **`+2,849.6` (`33.7%`)** | **`1.211x` (`+2,365.6`)** |
| **3. Outside wide graph (remaining `\binom{L}{2}`)** | `1,902,410` (`94.25%`) | `379,228` | `348,583.0` | `0.010722` | `0.009855` | `1.088x` | `1.000x` | `+30,645.0` | `+0.0` (`0.0%`) | `0.971x` (`-11,526.7`) |

#### `TPK1` (`L=243`, `28,441` LR pairs) & `FOXP3` (`L=431`, `90,951` LR pairs)

- **`TPK1`:**
  - **Bucket 1 (`default (6,4)`):** `1,597` pairs (`5.62%`), `obs = 359` vs `exp = 216.4` (`1.659x`, `+142.6` raw excess / `+115.7` branch-adj excess). Remarkably, the `655` **active** edges (`||J||_F > 0`, `2.30%` of `\binom{L}{2}`) account for **`355 / 359` (`98.9%`)** of all observed co-substitutions in Bucket 1 (`1.755x`), whereas the `942` **ReLU-pruned** candidate edges (`||J||_F == 0`) are deeply conserved structural contacts with only `4` co-substitutions (`0.282x`)!
  - **Bucket 2 (`wide-only tail`):** `2,005` pairs (`7.05%`), `obs = 337` vs `exp = 247.2` (`1.363x`, `+89.8` raw / `+61.2` branch-adj excess).
  - **Bucket 3 (`outside wide`):** `24,839` pairs (`87.34%`), `obs = 2,919` vs `exp = 2,874.6` (`1.015x` raw / `0.909x` branch-adj — virtually neutral).
- **`FOXP3`:**
  - **Bucket 1 (`default (6,4)`):** `3,147` pairs (`3.46%`), `obs = 649` vs `exp = 235.9` (`2.751x`, `+413.1` raw / `+367.4` branch-adj excess); the `1,291` **active** edges (`1.42%` of `\binom{L}{2}`) capture **`640 / 649` (`98.6%`)** of Bucket-1 co-substitutions (`2.993x`).
  - **Bucket 2 (`wide-only tail`):** `3,854` pairs (`4.24%`), `obs = 587` vs `exp = 290.9` (`2.018x`, `+296.1` raw / `+239.2` branch-adj excess).
  - **Bucket 3 (`outside wide`):** `83,950` pairs (`92.30%`), `obs = 5,545` vs `exp = 5,304.3` (`1.045x` raw / `0.873x` branch-adj).

---

### 1C. Partition of High-`z` Tree-Whitened APC Co-Evolution Pairs (`z >= 3.0` and `z >= 4.0`)

Why do some high-`z` APC pairs fall outside top-4/top-8 per-site caps? On alignments with highly variable disordered loops or lineage-burst sites, a handful of hub sites can exceed `z >= 3.0` with `>15` partners simultaneously (exhausting their per-site `k_coevo = 4` or `8` quota), whereas on compact globular proteins (`TPK1`) `87%–99%` of `z >= 4.0` pairs are captured inside `default`/`wide`:

| Dataset & Whitened APC Metric | Threshold | Total LR Pairs | Bucket 1: Inside Default `(6,4)` | Bucket 2: Wide-Only Tail `(16,8)\(6,4)` | Bucket 3: Outside Wide `(16,8)` |
| :--- | :---: | ---: | :---: | :---: | :---: |
| **`30` Unseen Test Genes — MSA `phylo_z`** | `z >= 3.0` | `45,238` | `15,223` (`33.7%`, **100% active**) | `5,696` (`12.6%`) | `24,319` (`53.8%`) |
| **`30` Unseen Test Genes — MSA `phylo_z`** | `z >= 4.0` | `27,126` | `12,006` (`44.3%`, **100% active**) | `3,267` (`12.0%`) | `11,853` (`43.7%`) |
| **`30` Unseen Test Genes — HyphAeon `aeon_z`** | `z >= 3.0` | `49,936` | `20,704` (`41.5%`) | `12,015` (`24.1%`) | `17,217` (`34.5%`) |
| **`30` Unseen Test Genes — HyphAeon `aeon_z`** | `z >= 4.0` | `25,671` | `12,106` (`47.2%`) | `6,340` (`24.7%`) | `7,225` (`28.1%`) |
| **`30` Unseen Test Genes — `max(aeon_z, phylo_z)`** | `z >= 3.0` | `80,802` | `26,783` (`33.1%`) | `15,145` (`18.7%`) | `38,874` (`48.1%`) |
| **`30` Unseen Test Genes — `max(aeon_z, phylo_z)`** | `z >= 4.0` | `45,916` | `18,863` (`41.1%`) | `8,584` (`18.7%`) | `18,469` (`40.2%`) |
| **`TPK1` (`L=243`) — MSA `phylo_z`** | `z >= 3.0` / `>= 4.0` | `551` / `325` | `64.8%` / **`86.8%`** | `23.2%` / `11.1%` | `12.0%` / **`2.2%`** |
| **`TPK1` (`L=243`) — HyphAeon `aeon_z`** | `z >= 3.0` / `>= 4.0` | `391` / `161` | `86.7%` / **`93.2%`** | `12.0%` / `6.8%` | `1.3%` / **`0.0%`** |
| **`FOXP3` (`L=431`) — MSA `phylo_z`** | `z >= 3.0` / `>= 4.0` | `1,828` / `1,120` | `41.6%` / **`57.1%`** | `22.4%` / `22.1%` | `36.1%` / `20.9%` |
| **`FOXP3` (`L=431`) — HyphAeon `aeon_z`** | `z >= 3.0` / `>= 4.0` | `1,561` / `745` | `59.5%` / **`73.7%`** | `25.6%` / `21.1%` | `14.9%` / **`5.2%`** |

*(Crucial check from Table 1B: despite those per-site-capped hub pairs remaining in Bucket 3, Bucket 3 as a whole exhibits `0.966x` branch-adjusted co-substitution enrichment — confirming no unmodeled bulk co-substitution excess outside the wide graph.)*

---

## 2. Check 2 — Zero-Retraining Graph-Width Sweep & `100% <8 Å` 3D Contact Injection

### 2A. Exact `edge_feat` Construction for Injected `<8 Å` Contacts

For every true WT `ESMFold` long-range (`|i - j| >= 5`) `C-alpha < 8.0 Å` contact `(i, j)` across the `17` natively folded unseen test proteins (`9,782` contacts total), `TPK1` (`537` contacts), and `FOXP3` (`72` Forkhead / `229` full-length contacts):
- **`5,533 / 9,782` (`56.56%`)** on the 17 test proteins (`294 / 537 = 54.7%` on `TPK1`; `61 / 72 = 84.7%` on `FOXP3` Forkhead) are **already inside `default (6, 4, z>=2.0)`**.
- **`1,781 / 9,782` (`18.21%`)** (`140` on `TPK1`; `6` on `FOXP3` Forkhead) reside in the **`(16, 8)` cache tail** and retain their exact cached 6-element `edge_feat`.
- **`2,468 / 9,782` (`25.23%`)** (`103` on `TPK1`; `5` on `FOXP3` Forkhead) lie **outside the `(16, 8)` cache** and were constructed authentically with:
  1. `f0` (contact strength): tested under **both** (i) WT PDB contact proxy `exp(-max(0.0, d_ca - 6.0) / 2.0) ∈ (0.3679, 1.0]` (`injected_100pct_8A_pdb_proxy`) and (ii) exact `float32` `K=4` medoid `ESM-2` `C_bar[i, j]` (`injected_100pct_8A_exact_cbar`),
  2. `f1 = 0.0` (long-range indicator, `|i - j| >= 5` and `sep >= 5`),
  3. `f2 = log(1 + |core_pos[i] - core_pos[j]|)` (identical to `log(1 + |i - j|)` on all contiguous alignments),
  4. `f3 = clip(z_aeon[i, j], -5.0, 10.0) / 5.0` (bit-exact `0.0`-diff tree-whitened `HyphAeon` APC `z/5`),
  5. `f4 = clip(z_phylo[i, j], -5.0, 10.0) / 5.0` (bit-exact `0.0`-diff tree-whitened MSA APC `z/5`),
  6. `f5 = 0.5 * (mean_a(sigma_esm[i]) + mean_a(sigma_esm[j]))` (bit-exact across-medoid `ESM-2` std).

### 2B. Graph-Width & `100% <8 Å` Injection Results (`n_bridges = 64` Common-Random-Number Hobolth–Stone Bridges)

#### `17` Natively Folded Unseen `<30%`-ID Test Proteins (`WT pLDDT >= 75`)

| Inference-Time Candidate Graph `\mathcal{E}` (Frozen `Sparse-J` Weights) | Cand Undir / Site | Active Undir / Site (`\|\|J\|\|_F > 0`) | ReLU Pruned `%` | Mean `\rho_i` (Coupled) | Disjoint Sister Cherries `\Delta LogL` Total (`per codon`, Median/Gene, Pos Genes) | Sister-Cherry Mean `ESS` (`/64`) | Stratified-16 Cherries `\Delta LogL` Total (`per codon`) | Strat-16 Mean `ESS` (`/64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `tight (3, 2, z>=2.5)`** | `5.48` | `2.17` | `60.9%` | `0.871` | `+1,504.07` (`+0.01055`, med `+40.19`, `17/17`) | `57.43` | `+2,833.05` (`+0.02815`) | `43.87` |
| **2. `default Sparse-J (6, 4, z>=2.0)`** | **`8.54`** | **`3.32`** | **`61.7%`** | **`0.834`** | **`+1,830.66` (`+0.01284`, med `+50.57`, `17/17`)** | **`54.95`** | **`+3,524.93` (`+0.03502`)** | **`38.66`** |
| **3a. `wide_lr_only (local<=2 + 16, 8, z>=1.5)`** | `16.33` | `5.71` | `65.3%` | `0.780` | `+1,910.77` (`+0.01340`, med `+64.97`, `17/17`) | `50.17` | `+4,097.93` (`+0.04071`) | `31.44` |
| **3b. `wide cache (local<=4 + 16, 8, z>=1.5)`** | `19.03` | `6.72` | `65.4%` | `0.757` | `+1,475.71` (`+0.01035`, med `+65.41`, `17/17`) | `47.51` | `+3,754.81` (`+0.03730`) | `27.92` |
| **4a. `default + 100% WT <8 Å CA (PDB proxy)`** | **`9.11`** | **`3.43`** | **`62.8%`** | **`0.832`** | **`+1,846.63` (`+0.01295`, med `+50.51`, `17/17`)** | **`54.66`** | **`+3,574.37` (`+0.03551`)** | **`38.18`** |
| **4b. `default + 100% WT <8 Å CA (exact C_bar)`** | **`9.11`** | **`3.43`** | **`62.8%`** | **`0.832`** | **`+1,846.60` (`+0.01295`, med `+50.50`, `17/17`)** | **`54.66`** | **`+3,573.95` (`+0.03551`)** | **`38.17`** |

#### Case-Study Proteins: `TPK1` (`L=243`) & `FOXP3` (`L=431`)

| Protein & Candidate Graph Regime | Cand / Site | Active / Site | ReLU Pruned `%` | Mean `\rho_i` (Coupled) | Disjoint Sister Cherries `\Delta LogL` (`per codon`, `ESS/64`) | Stratified-16 Cherries `\Delta LogL` (`per codon`, `ESS/64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TPK1` — 1. `tight (3, 2, z>=2.5)`** | `5.49` | `2.19` | `60.1%` | `0.944` | `+55.10` (`+0.01419`, `ESS=56.5`) | `+106.48` (`+0.02753`, `ESS=42.2`) |
| **`TPK1` — 2. `default (6, 4, z>=2.0)`** | **`8.56`** | **`3.32`** | **`61.2%`** | **`0.907`** | **`+74.66` (`+0.01923`, `ESS=52.4`)** | **`+144.89` (`+0.03746`, `ESS=35.0`)** |
| **`TPK1` — 3. `wide cache (16, 8, z>=1.5)`** | `18.78` | `6.49` | `65.4%` | `0.818` | `+109.32` (`+0.02815`, `ESS=38.7`) | `+223.86` (`+0.05788`, `ESS=18.8`) |
| **`TPK1` — 4a. `default + 100% <8 Å (PDB proxy)`** | **`9.56`** | **`3.49`** | **`63.5%`** | **`0.904`** | **`+75.71` (`+0.01950`, `ESS=51.5`)** | **`+149.34` (`+0.03861`, `ESS=34.0`)** |
| **`TPK1` — 4b. `default + 100% <8 Å (exact C_bar)`** | **`9.56`** | **`3.50`** | **`63.4%`** | **`0.904`** | **`+75.71` (`+0.01950`, `ESS=51.5`)** | **`+149.24` (`+0.03858`, `ESS=34.1`)** |
| **`FOXP3` — 1. `tight (3, 2, z>=2.5)`** | `5.94` | `2.50` | `57.8%` | `0.803` | `+116.15` (`+0.01362`, `ESS=56.3`) | `+286.66` (`+0.04216`, `ESS=26.9`) |
| **`FOXP3` — 2. `default (6, 4, z>=2.0)`** | **`9.29`** | **`3.83`** | **`58.8%`** | **`0.762`** | **`+158.63` (`+0.01860`, `ESS=53.4`)** | **`+388.88` (`+0.05720`, `ESS=21.3`)** |
| **`FOXP3` — 3. `wide cache (16, 8, z>=1.5)`** | `20.22` | `7.63` | `62.3%` | `0.694` | `+268.18` (`+0.03145`, `ESS=42.4`) | `+649.09` (`+0.09547`, `ESS=11.5`) |
| **`FOXP3` — 4. `default + 100% <8 Å` (Forkhead `[336:421]`)** | **`9.32`** | **`3.83`** | **`58.9%`** | **`0.762`** | **`+158.63` (`+0.01860`, `ESS=53.4`)** | **`+388.88` (`+0.05720`, `ESS=21.3`)** |
| **`FOXP3` — 4. `default + 100% <8 Å` (Full `[0:431]`, proxy / `C_bar`)** | **`9.51`** | **`3.87`** | **`59.4%`** | **`0.761`** | **`+159.62` / `+159.65` (`ESS=53.3`)** | **`+390.93` / `+391.00` (`ESS=21.3`)** |

**Key Mechanistic Insights from Check 2A/2B:**
1. **Why `100% <8 Å` 3D Contact Injection Moves `\Delta LogL` by `< 0.9%` (`+1,830.66 -> +1,846.63` nats):** Out of the `2,468` `<8 Å` `C-alpha` contacts outside the `(16, 8)` cache across the 17 natively folded proteins, frozen `Sparse-J`'s learned ReLU gate (`gate_e == 0 => ||J_e||_F == 0`) **prunes `84.56%` (`2,087 / 2,468`) directly to exact zero** (even when `f0` is given high WT PDB contact proxy `exp(-max(0, d_ca-6)/2) ∈ (0.37, 1.0]`, and `83.23%` under exact `C_bar`), increasing active degree by only `+0.11` edges/site (`3.32 -> 3.43`). These missed 3D contacts are predominantly invariantly conserved core contacts whose constraint is already absorbed by Rung 3's unary field `w_i(a_i)`.
2. **Why Indiscriminate Zero-Retraining Widening (`wide_cache`, `19.03` cand/site) Degrades `ESS` and Calibration on Ultra-Long Divergent Proteins:** `SiteFieldAttenuationHead` (`\rho_i`) was calibrated during training at `~3.3` active undirected edges/site with local edges restricted to `|i - j| <= 2`. Doubling active edges to `6.72`/site (and including out-of-distribution `is_loc = 1` edges at `|i - j| ∈ {3, 4}` in `wide_cache`) pushes `\rho_i` down from `0.834` to `0.757`, reduces path-integral `ESS` (`54.95 -> 47.51` on sister cherries; `38.66 -> 27.92` on stratified-16 cherries), and triggers degree over-attenuation on `MROH9` (`L=836`: `+599.8 -> +40.9` nats on `wide_cache`, vs `+437.8` on `wide_lr_only` where `|i-j|<=2` is preserved).

---

### 2C. Zero-Retraining Mammalian CPD Epistatic Rescue Sweep (`480` All-Splits & `28` Unseen `<30%`-ID Test CPDs)

| Candidate Graph Regime (Frozen `Sparse-J` Weights) | Unseen `<30%`-ID Test CPDs (`n = 28`) vs `hg38` (`\Delta\Delta E > 0`, Mean, Wilcoxon `p`) | Unseen `<30%`-ID Test CPDs (`n = 28`) vs Distance-Matched Non-Carrier | All Mammalian Pathogenic CPDs (`n = 480`) vs `hg38` (`\Delta\Delta E > 0`, Mean, Wilcoxon `p`) | All CPDs (`n = 476`) vs Distance-Matched Non-Carrier | All CPDs Permuted-Partner Null (`n = 476`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. `tight (3, 2, z>=2.5)`** | `25 / 28` (`89.29%`, `+0.3162`, `p = 1.02e-06`) | `25 / 28` (`89.29%`, `+0.2970`, `p = 1.02e-06`) | `406 / 480` (`84.58%`, `+0.2577`, `p = 3.42e-61`) | `399 / 476` (`83.82%`, `+0.2313`, `p = 3.83e-55`) | `198 / 476` (`mean = -0.0025`, `p = 0.77`) |
| **2. `default Sparse-J (6, 4, z>=2.0)`** | **`26 / 28` (`92.86%`, `+0.5245`, `p = 1.02e-06`)** | **`26 / 28` (`92.86%`, `+0.4890`, `p = 4.10e-07`)** | **`423 / 480` (`88.12%`, `+0.4241`, `p = 5.81e-67`)** | **`411 / 476` (`86.34%`, `+0.3739`, `p = 1.36e-61`)** | `223 / 476` (`mean = -0.0019`, `p = 0.70`) |
| **3a. `wide_lr_only (16, 8, z>=1.5)`** | `27 / 28` (`96.43%`, `+0.8358`, `p = 1.86e-07`) | `26 / 28` (`92.86%`, `+0.7929`, `p = 2.46e-07`) | `435 / 480` (`90.62%`, `+0.6121`, `p = 1.60e-70`) | `416 / 476` (`87.39%`, `+0.5229`, `p = 1.36e-65`) | `232 / 476` (`mean = -0.0035`, `p = 0.76`) |
| **3b. `wide cache (16, 8, z>=1.5)`** | `27 / 28` (`96.43%`, `+0.8506`, `p = 4.10e-07`) | `24 / 28` (`85.71%`, `+0.8162`, `p = 1.02e-06`) | `431 / 480` (`89.79%`, `+0.6501`, `p = 1.31e-70`) | `419 / 476` (`88.03%`, `+0.5479`, `p = 1.16e-64`) | `224 / 476` (`mean = -0.0074`, `p = 0.37`) |

**Paired CPD Transition Accounting (`default (6, 4)` → `wide cache (16, 8)`):**
- **Unseen `<30%`-ID test CPDs (`n = 28`):** `26` rescued in both, **`+1` gained** (`ENST00000649620.1#TTR` `I88M`: `\Delta\Delta E = -0.1376 -> +0.0305`), **`0` lost**, `1` non-positive in both (`26/28 -> 27/28` vs `hg38`, while distance-matched non-carrier rescue is `26/28` in `default` and `wide_lr_only` vs `24/28` in `wide_cache`).
- **All mammalian CPDs (`n = 480`):** `406` rescued in both, `+25` gained, `-17` lost, `32` non-positive in both (`net +8` variants, `88.12% -> 89.79%`).

---

## 3. Bottom-Line Diagnostic Conclusion

The default Rung 4 `Sparse-J` candidate graph (`|i-j|<=2` + top-6 `ESM-2` + top-4 whitened APC co-evo `z>=2.0`, `8.54` candidate / `3.32` active edges/site) captures **`64.7%` of `<6 Å` and `56.6%` of `<8 Å` long-range 3D `C-alpha` contacts** (`56.8%` of `<8 Å` `C-beta`), **`68.5%` of all contact-specific sister-cherry co-substitution excess** above the outside-wide background (`1.916x` raw / `1.657x` branch-adjusted enrichment, with **`99.3%`** of Bucket-1 co-substitutions concentrated in the `3.32` active `||J||_F > 0` edges/site!), and **`26 / 28` (`92.86%`)** unseen `<30%`-ID mammalian CPD rescues (widening to `(16,8)` adds only `+1` unseen CPD, `27/28`). Injecting **100% of all remaining `<8 Å` 3D `C-alpha` contacts** at inference time increases sister-cherry path-integral `\Delta LogL` by only **`+0.87%` (`+1,830.66 -> +1,846.63` nats)** because `84.6%` of the uncaptured `<8 Å` structural contacts are evolutionarily invariant/non-co-evolving pairs that `Sparse-J`'s learned ReLU gate prunes directly to `J_{ij} \equiv 0`.
