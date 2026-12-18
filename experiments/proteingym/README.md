# `ProteinGym v1.3` Multi-Mutant (`1.84M` Variants) & `EpistasisBench` (`50,812` Doubles) Evaluation

[Back to `experiments/` overview](../README.md) | [Viral & mechanistic case studies](../viral_dms/README.md)

## Study Design & Zero-Leakage Anti-Overfitting Protocol

To evaluate `HyphAeon-Gen` across the full spectrum of protein families without per-family MSA retraining or DMS supervision:

1. **Curated Natural Coding Alignments (`data/alignments/`):** Built in-frame nucleotide `CDS` alignments and `IQ-TREE 2` (`GTR+G`) phylogenies for all **66** distinct protein targets spanning the **69** multi-mutant DMS assays in `ProteinGym v1.3` (`1,840,084` missense variants, mutation depths $k = 1 \dots 44$) via Ensembl Compara `cigar_line` projection (eukaryotes) and UniProt/ENA spliced `CDS` projection (prokaryotes, bacteriophages, and viruses). Every alignment and tree is included in [`data/alignments/`](data/alignments/).
2. **Strict `<30%` Sequence-Identity Family Splits ([`data/splits_manifest_72targets.json`](data/splits_manifest_72targets.json)):**
   - **`Dev-23`** (`23` protein families): used exclusively for architectural selection and hyperparameter locking.
   - **`Holdout-43`** (`43` `<30%`-ID unseen families), further partitioned into **`HoldoutA-21`** and an untouched confirmation split **`ConfirmB-22`** (`22` families).
   - **Sequence-Only (`--rung4b --rung5`)** and **Structure-Assisted (`--rung4b --pdb ... --rung5`)** modes are reported separately throughout.

---

## 1. Decomposing the Contributions of `Rung 4b` and `Rung 5`

Per-assay results for all 69 assays are in [`data/proteingym_69_per_assay_by_rung.csv`](data/proteingym_69_per_assay_by_rung.csv) and per-domain `EpistasisBench` metrics across all 50 `Tsuboyama_2023` folding domains are in [`data/epistasisbench_50_per_domain_by_rung.csv`](data/epistasisbench_50_per_domain_by_rung.csv).

### 1A. Why Both `Rung 4b` and `Rung 5` Are Necessary (`All-69`, `Holdout-43`, `ConfirmB-22`)

| Rung Configuration | `ConfirmB-22` SelBal / `AUROC` / `TC_u` | `Holdout-43` SelBal / UniProt / `AUROC` | `NonViral-65` SelBal | `All-69` SelBal / UniProt / `D2` / `D5+` | `All-69` `EpistasisBench` $\Delta\Delta G_{\mathrm{int}}$ / `AUROC` / `TC_u` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Rung 2a` (`K=4 ESM-2`)** | `0.371` / `0.500` / `—` | `0.354` / `0.498` / `0.500` | `0.369` | `0.3625` / `0.5033` / `0.3015` / `0.2005` | `0.0000` / `0.5000` / `—` |
| **`Rung 3` (`HyphAeon Site`)** | `0.389` / `0.500` / `—` | `0.375` / `0.467` / `0.500` | `0.391` | `0.3825` / `0.4719` / `0.2817` / `0.3401` | `0.0000` / `0.5000` / `—` |
| **`Rung 4a` (`Sparse-J` only)** | `0.388` / `0.488` / `-0.021` | `0.374` / `0.471` / `0.496` | `0.390` | `0.3813` / `0.4763` / `0.2840` / `0.3551` | `-0.0551` / `0.4980` / `-0.0136` |
| **`Rung 4 + Rung 4b` (`--rung4b` only)** | `0.405` / `0.629` / **`+0.093`** | `0.391` / `0.489` / `0.625` | `0.405` | `0.3970` / `0.4933` / `0.2933` / `0.3463` | **`+0.2021` / `0.6328` / `+0.0841`** |
| **`Rung 4a + Rung 5` (`--rung5` only)** | `0.455` / `0.664` / `+0.015` | `0.428` / `0.532` / `0.648` | `0.461` | `0.4518` / `0.5459` / `0.3199` / **`0.3554`** | `+0.2891` / `0.6581` / `+0.0123` |
| **`Rung 4b + Rung 5` (`Seq-Only`)** | **`0.4589` / `0.7127` / `+0.093`** | **`0.4315` / `0.5370` / `0.6811`** | **`0.4648`** | **`0.4549` / `0.5508` / `0.3318` / `0.3521`** | **`+0.3501` / `0.6909` / `+0.0841`** |
| **`Rung 4b + Rung 5 + --pdb`** | **`0.4587` / `0.7239` / `+0.083`** | **`0.4338` / `0.5403` / `0.7000`** | **`0.4661`** | **`0.4563` / `0.5547` / `0.3404` / `0.3526`** | **`+0.3792` / `0.7065` / `+0.0635`** |

1. **`Rung 4b` rescues phylogenetically silent 3D contacts:** On the 50 excised `Tsuboyama_2023` folding domains (`EpistasisBench`), hydrophobic core contacts are nearly invariant across natural orthologs, so `Rung 4a` prunes them (`AUROC = 0.4980`, `TC_u = -0.0136`). Enabling **`Rung 4b` alone** (bidirectional disjoint `ESM-2` couplings + burial-screened one-sided steric clash) lifts `AUROC` by **`+0.135`** (`0.4980 -> 0.6328`) and flips uncensored latent thermodynamic coupling `TC` to **`+0.0841`**.
2. **`Rung 5` resolves the PLM-vs-phylogeny depth crossover and assay censoring:**
   - At `Depth 1–2` on shallow/ultraconserved alignments, ACL inverse-Simpson Empirical-Bayes shrinkage ($N_{\mathrm{eff},i} H_{\mathrm{ACL},i}$) retains `ESM-2`'s fine packing marginals while preserving `Rung 4`'s **`+0.15` advantage over `ESM-2` at `Depth 5+` (`0.352` vs `0.201`)** via gauge-invariant $(2/k)$ contact-unary damping (`R_{5+} = 0.036` variance-composition audit).
   - Applying `proteolysis-floor` censoring ($g(u) = \ln(1 + e^{u+m}) - \ln(1 + e^m)$) separates non-specific lower-bound saturation from `specific_contact_ddE`, lifting `EpistasisBench AUROC` to **`0.6909` (sequence-only) / `0.7065` (`--pdb`; `0.7239` on `ConfirmB-22`)**.
   - Applying `abundance-burial` core-folding weighting prevents ultra-conserved surface signaling loops (`RASK_HUMAN` Switch-I/II) from triggering false cellular-unfolding penalties (`RASK_HUMAN_Weng_2022_abundance`: `+0.305 -> +0.379`), while `--pdb` prosthetic `HETATM` (`CRO`/`GYS`) inclusion lifts fluorescent-protein $\beta$-barrel assays (`GFP_AEQVI`: `+0.633 -> +0.637`, `D7PM05_CLYGR`: `+0.477 -> +0.485`) and homodimer/holo-`ESM-2` + 3-body $K_{ijk}$ lifts `SPG1_STRSG_Olson_2014` **`+0.126 -> +0.320` (`2.55x`)**.

---

## 2. Comparison Against Published Zero-Shot Baselines (`All-69` Multi-Mutant Cohort)

Comparator figures from official `ProteinGym v1.3` multi-mutant benchmark tables (stored in [`data/rung4b_rung5_ablation_summary.json`](data/rung4b_rung5_ablation_summary.json)):

| Zero-Shot Model | Model Family | `All-69` UniProt-Avg $\rho_s$ | `All-69` Selection-Balanced $\rho_s$ | `Depth 2` $\rho_s$ | `Depth 5+` $\rho_s$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `EVmutation` | Per-family Potts DCA | `0.481` | `0.415` | `0.273` | `0.329` |
| `EVE` (ensemble) | Per-family Bayesian VAE | `0.506` | `0.431` | `0.273` | `0.331` |
| `ESM-2 (650M)` | Single-sequence PLM | `0.514` | `0.414` | `0.268` | `0.212` |
| `GEMME` | Evolutionary trace + epistatic tree | `0.532` | `0.455` | `0.276` | `0.351` |
| `TranceptEVE-L` | Autoregressive PLM + family VAE | `0.538` | `0.453` | `0.278` | `0.354` |
| `PoET` | Alignment-prompted transformer | `0.540` | `0.467` | `—` | `—` |
| **`HyphAeon-Gen` (`Rung 4a`)** | Zero-shot codon CTMC (`Sparse-J`) | `0.476` | `0.381` | `0.284` | **`0.355`** |
| **`HyphAeon-Gen` (`Rung 4b + Rung 5`, Seq-Only)** | `+ Conserved-Contact + ACL-EB` | **`0.551`** | **`0.455`** | **`0.332`** | **`0.352`** |
| **`HyphAeon-Gen` (`Rung 4b + Rung 5 + --pdb`)** | `+ Structure / Holo / Prosthetic PDB` | **`0.555`** | **`0.456`** | **`0.340`** | **`0.353`** |

**Statistical certainty (5,000-replicate two-stage protein$\to$assay hierarchical bootstrap vs `Rung 4a`):**
- `Rung 4b + Rung 5 (Seq-Only)`: $\Delta\text{SelBal} = \mathbf{+0.0736}$ (`95% CI: [+0.0449, +0.1066]`, $P(\Delta > 0) = 1.0000$).
- `Rung 4b + Rung 5 (--pdb)`: $\Delta\text{SelBal} = \mathbf{+0.0750}$ (`95% CI: [+0.0475, +0.1069]`, $P(\Delta > 0) = 1.0000$).
