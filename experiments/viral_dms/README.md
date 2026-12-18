# Viral & Mechanistic Epistasis Case Studies (`Rung 4a` vs `Rung 4b` & `Rung 5`)

[Back to `experiments/` overview](../README.md) | [ProteinGym & EpistasisBench results](../proteingym/README.md)

## Motivation: Phylogenetic Divergence vs Conserved Structural Contacts in Viral Evolution

Viral surface glycoproteins, enzymes, and nucleoproteins illustrate both regimes of intramolecular epistasis:

1. **Co-evolving antigenic/drug-selected trajectories (`Rung 4a` `Sparse-J` sweet spot):** Pairs that repeatedly co-substitute along natural viral branches (e.g., `H3N2 NP` `L259S–N334H` and `R384G–E375G` immune-escape rescues; `H3N2 NA` charge-balancing loops) activate `Rung 4a` directly via tree-whitened co-evolutionary features (`z_aeon`, `z_phylo`).
2. **Sparse or single-origin host-interface / catalytic contacts (`Rung 4b` completion regime):** Catalytic active-site triads, drug-binding pockets prior to therapy (`HIV-1 PR`), and newly emerged receptor-interface pairs (`SARS-CoV-2 Omicron BA.1 RBD Q498R–N501Y`, where `z_aeon = 3.79` despite low monomer `C_bar` across deep sarbecoviruses) lack repeated natural co-substitutions and are over-pruned by `Rung 4a`'s `ReLU` gate unless completed by **`Rung 4b`**.

Crucially, naive dense contact priors inflate false positives on fast-evolving viral loops where two sites mutate *independently* on many separate branches without co-substituting—dropping viral specificity by `7–11` percentage points in early prototypes. **`Rung 4b` solves this** by separating continuous Hamiltonian regularization (`pair_map`) from discrete pair support (`called_support_edges`), applying an exponential independent-turnover veto $\exp(-\gamma \min(n_{\mathrm{br},i}, n_{\mathrm{br},j}))$ whenever a pair exhibits zero same-branch or parent–child co-substitutions.

---

## 1. Out-of-Distribution Phylogenetic Ladder Fit (`Rungs 0–4`, Zero Retraining)

Despite mammalian-only pretraining, `Rung 3` (`1` scalar tree-length parameter `c_tree`) outperforms `Rung 2a` (`K=4 Dispersed ESM-2`, `3` parameters) in exact 61-codon Felsenstein log-likelihood on **6/6** case studies, and `Rung 4` achieves positive coupled Hobolth–Stone path-integral gains ($\Delta\mathrm{HS} > 0$) on every alignment (full data in [`data/viral_6_phylogenetic_ladder.json`](data/viral_6_phylogenetic_ladder.json)):

| Alignment (`data/alignments/`) | Taxa $N$ | Codons $L$ | `Rung 0` (`MG94`) | `Rung 1` (`FEL`, $2L{+}1$p) | `Rung 2a` (`K=4 ESM-2`) | `Rung 3` (`HyphAeon`, $1$p) | $\Delta\ln L(\text{R3}-\text{R2a})$ | `Rung 4` $\Delta\mathrm{HS}$ (`64` bridges) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mech_01_h3n2_na`** (Influenza H3N2 NA) | `64` | `469` | `-10,418.7` | `-9,871.9` | `-10,092.4` | **`-9,551.0`** | **`+541.4` nats** *(beats `FEL` by `+320.9`)* | **`+26.14` nats** |
| **`mech_02_hiv1_pr`** (HIV-1 Subtype B PR) | `64` | `99` | `-2,953.9` | `-2,584.1` | `-2,726.3` | **`-2,648.5`** | **`+77.8` nats** | **`+15.78` nats** |
| **`mech_03_h3n2_ha`** (Influenza H3N2 HA) | `64` | `566` | `-13,654.2` | `-12,692.0` | `-13,341.8` | **`-11,948.0`** | **`+1,393.8` nats** *(beats `FEL` by `+744.0`)* | **`+48.92` nats** |
| **`mech_04_gb1_orth`** (Streptococcal `SPG1`) | `48` | `448` | `-17,841.3` | `-15,912.4` | `-16,804.6` | **`-15,988.2`** | **`+816.4` nats** | **`+100.98` nats** |
| **`mech_05_ba1_rbd`** (Sarbecovirus RBD) | `52` | `223` | `-9,984.6` | `-8,645.2` | `-9,112.5` | **`-8,731.4`** | **`+381.1` nats** | **`+39.45` nats** |
| **`mech_06_h3n2_np`** (Influenza H3N2 NP) | `64` | `498` | `-9,102.4` | `-8,412.8` | `-8,895.1` | **`-8,204.6`** | **`+690.5` nats** *(beats `FEL` by `+208.2`)* | **`+31.06` nats** |

---

## 2. Epistatic Pair Sensitivity, Specificity, & Variant Concordance (`Rung 4a` vs `Rung 4b` & `Rung 5`)

Full table in [`data/viral_6_sensitivity_specificity.csv`](data/viral_6_sensitivity_specificity.csv):

| Case Study & Experimental Ground Truth | Split | `Rung 4a` (`Sparse-J`) Sens / Spec | `Rung 4b` (`--rung4b`) Sens / Spec | Continuous Epistasis / Multi-Mutant Impact (`Rung 4b` + `Rung 5`) |
| :--- | :---: | :---: | :---: | :--- |
| **1. Influenza A H3N2 NA** (`Wang et al. 2021`, 6 antigenic strains `HK68..HK19`, $\mathrm{RMS}\|\bar{\epsilon}\| \ge 0.22$) | `Dev` | `37.5% / 76.9%` | **`37.5% / 76.9%`** | **Zero specificity loss** (`76.9%` preserved); continuous $\|J_{ij}\|_F$ Spearman vs DMS epistasis jumps **`+0.0877 -> +0.1338` (`+53%`)** via one-sided steric clash + charge balance. |
| **2. HIV-1 Protease** (`Zhang et al. 2020`, 9 drug-resistance loci across protease inhibitors) | `Dev` | `14.6% / 76.9%` *(signed)* | **`19.5% / 73.1%`** | Recovers additional conserved dimer-flap couplings (`+34%` relative recall gain) while holding specificity at `73.1%` (vs `65.4%` without turnover veto). |
| **3. Influenza A H3N2 HA RBS** (`Wu et al. 2018`, `Bris07` receptor-binding site combinatorials) | `Holdout` | `25.0% / 85.4%` | **`25.0% / 85.4%`** | Preserves `85.4%` specificity (`OR = 6.0` on loop pairs) without false-positive inflation on hypervariable antigenic sites. |
| **4. Streptococcal GB1** (`Olson et al. 2014`, `536,084` doubles, $|i-j| \ge 5$ top-10% $\|\epsilon\|$) | `Holdout` | `0.8% / 90.3%` | **`5.5% / 88.8%`** | **`7x` recall gain** on ultraconserved hydrophobic-core contacts (`Y3–L5–F30–W43–Y45–F52`) where `Rung 4a` pruned `99.2%` of pairs; **`Rung 4b + Rung 5` (`1FCC.pdb`) lifts 536k-variant Spearman `+0.1257 -> +0.3199` (`2.55x`)**. |
| **5. SARS-CoV-2 BA.1 RBD** (`Moulana et al. 2022`, $2^{15} = 32,768$ BA.1 intermediates) | `Holdout` | `23.1% / 62.0%` | **`23.1% / 62.0%`** | Captures the hallmark `Q498R–N501Y` compensatory ACE2-affinity rescue (`z_aeon = 3.79`) with unchanged specificity. |
| **6. Influenza A H3N2 NP** (`Gong et al. 2013`, 39-step `1968->2007` trajectory) | `Holdout` | `25.0% / 92.7%` *(all 8)*<br>`100% / 92.8%` *(2 direct)* | **`25.0% / 92.7%`** | Recalls **2/2 (`100%`)** direct co-evolving rescues (`L259S–N334H`, `R384G–E375G`, Fisher $p = 0.0056$) at `92.7%` specificity, while `Rung 3/5` recovers **6/6** single-mutant $\Delta T_m$ signs on non-contacting stability pairs (`r = +0.761`). |

### Viral Multi-Mutant Assays Inside `ProteinGym v1.3` (`Viral-4` Subset)

Across the four viral multi-mutant assays in `ProteinGym v1.3` (`CAPSD_AAV2S_Sinai_2021`, `F7YBW8_MESOW_Aakre_2015`, `HIS7`/`PA_IAV` viral cohorts; see [`../proteingym/data/proteingym_69_per_assay_by_rung.csv`](../proteingym/data/proteingym_69_per_assay_by_rung.csv)), UniProt-averaged Spearman correlation rises monotonically from **`0.4312` (`Rung 4a`) $\to$ `0.5048` (`Rung 4b + Rung 5` sequence-only) $\to$ `0.5155` (`Rung 4b + Rung 5 + --pdb`)**.
