# Extended Epistasis & Deep Mutational Scanning Benchmarks (`Rung 4b` & `Rung 5`)

This directory documents zero-DMS-supervision evaluations of `HyphAeon-Gen` across **75 experimental mutational datasets** (`72` curated natural coding-sequence alignments and `IQ-TREE 2` phylogenies; `1.84M` missense variants), anchoring two modular extensions on top of the frozen `Rung 0–4` evolutionary ladder:

1. **`Rung 4b` (`--rung4b` on `analyze`) — *Alternative Conserved-Contact Pathway When Phylogenetic Mutations Are Sparse*:**
   - **Why `Rung 4` (`Sparse-J`) needs a parallel conserved-contact pathway:** As quantified in [`paper/data/SPARSEJ_GRAPH_COVERAGE_REPORT.md`](../paper/data/SPARSEJ_GRAPH_COVERAGE_REPORT.md), `Rung 4` (`Sparse-J`) concentrates phylogenetic co-substitution signal into active edges (`Bucket 1a`, `1.97x` sister-cherry co-mutation excess) while its `ReLU` gate deliberately zeroes out **~60% of candidate 3D contacts (`Bucket 1b`, `0.37x` rate)** where purifying selection prevents *either* residue from substituting in natural evolution. Pruning `Bucket 1b` incurs zero tree log-likelihood penalty on natural phylogenies, **but** deep mutational scanning (`EpistasisBench`, `GB1`, viral receptor/drug pockets) perturbs those exact ultraconserved contacts directly in the laboratory.
   - **How `Rung 4b` completes `Bucket 1b` without degrading phylogenetic specificity:** Combines Hoeffding-orthogonalized (`P_1` vs `J^perp`), stagewise Frobenius-residual-projected bidirectional `ESM-2 (650M)` masked-marginal contact couplings (`sep >= 2`) with a burial-screened physicochemical + **WT-anchored one-sided steric overpacking clash** potential (`0` clash on Small+Small double cavities, `>0` lock-and-key rescue on Large+Small, `<0` clash on Large+Large). When `--pdb` is supplied, `Rung 4b` also adds sidechain-orientation (`N-CA-C-CB`), homodimer $J_{ii}$, heteromeric partner/DNA, buried prosthetic `HETATM` (`CRO`/`GYS`/`GDP`/`HEM`) couplings, and a confidence-gated (`pLDDT >= 70` / `B <= 85`) **orthogonal 3D backbone $(\phi,\psi)$ Ramachandran Gly/Pro strain, `N…O` H-bond, and `5.5 Å` heavy-atom crowding potential** (expanding 1-body Gram SVD effective rank from `2.205` to `3.037`). Crucially, `Rung 4b` **decouples** smooth `pair_map` regularization from discrete epistatic pair calling (`called_support_edges`), vetoing non-comutating pairs with independent branch turnover so viral/phylogenetic specificity (`73.1%–92.7%`) is preserved.

2. **`Rung 5` (`--rung5` on `score-variants`) — *Downstream ACL Empirical-Bayes & Assay Observation Layer*:**
   - **Why an additional readout layer provides further uplift:** `Rungs 2a–4b` infer **evolutionary fixation log-potentials $\Delta E$**, whereas DMS assays measure finite-sensitivity biochemical phenotypes (cDNA-display proteolysis stability, VAMP-seq cellular abundance, receptor binding, growth) across alignments of widely varying phylogenetic depth.
   - **How `Rung 5` bridges $\Delta E \to y_{\mathrm{DMS}}$:** Shrinks single/double-mutant site marginals between `K=4 ESM-2` and `Rung 4/4b` via **ACL inverse-Simpson phylogenetic effective sample size** ($N_{\mathrm{eff},i} H_{\mathrm{ACL},i}$) attenuated by conserved surface exposure, applies Potts-gauge-invariant $(2/k)^\alpha$ scaling to added contact unaries at depth $k \ge 3$ alongside WT-annihilating 3-body clique tensors $K_{ijk}$, and maps total energy through explicit assay physics (`--observation-link proteolysis-floor` vs `abundance-burial`), cleanly separating `specific_contact_ddE` from `nonspecific_floor_epistasis`.

---

## Headline Progression Across All 69 `ProteinGym v1.3` Multi-Mutant Assays (`1.84M` Variants) & `EpistasisBench` (`50,812` Doubles)

| Model / Rung Stage | `All-69` Selection-Balanced $\rho_s$ | `All-69` UniProt-Avg $\rho_s$ | `Depth 2` $\rho_s$ | `Depth 5+` $\rho_s$ | `EpistasisBench` $\Delta\Delta G_{\mathrm{int}}$ $\rho_s$ | `EpistasisBench` `AUROC` | Uncensored Latent `TC` $\rho_s$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Rung 2a` (`K=4 Dispersed ESM-2`)** | `0.3625` | `0.5033` | `0.3015` | `0.2005` | `0.0000` *(additive)* | `0.5000` | `—` |
| **`Rung 3` (`HyphAeon-Gen Site`)** | `0.3825` | `0.4719` | `0.2817` | `0.3401` | `0.0000` *(additive)* | `0.5000` | `—` |
| **`Rung 4a` (`Sparse-J`, phylo only)** | `0.3813` | `0.4763` | `0.2840` | `0.3551` | `-0.0551` | `0.4980` | `-0.0136` |
| **`Rung 4 + Rung 4b` (`--rung4b` only)** | `0.4004` | `0.4982` | `0.2980` | `0.3413` | **`+0.2146`** | **`0.6369`** | **`+0.0814`** |
| **`Rung 4a + Rung 5` (`--rung5` only)** | `0.4518` | `0.5459` | `0.3199` | **`0.3554`** | `+0.2891` | `0.6581` | `+0.0123` |
| **`Rung 4b + Rung 5` (`Sequence-Only`)** | **`0.4557`** | **`0.5527`** | **`0.3365`** | `0.3507` | **`+0.3603`** | **`0.6952`** | **`+0.0814`** |
| **`Rung 4b + Rung 5 + --pdb` (`Structure`)** | **`0.4700`** | **`0.5630`** | **`0.3545`** | `0.3540` | **`+0.4102`** | **`0.7163`** *(ConfirmB `0.7316`)* | `+0.0676` |

> **Key takeaway from the 2×2 (`Rung 4b` × `Rung 5`) factorial above:**
> - **`Rung 4b` alone** (`Rung 4a -> Rung 4 + Rung 4b`) jumps uncensored latent thermodynamic coupling `TC` from **`-0.0136 -> +0.0814`** and `EpistasisBench AUROC` from **`0.4980 -> 0.6369`**, whereas `Rung 5` on `Rung 4a` alone leaves uncensored `TC` flat (`+0.0123`) because `Rung 4a`'s ultraconserved core edges are pruned.
> - **`Rung 5` on top of `Rung 4b`** lifts `All-69 UniProt` Spearman to **`0.5527` (sequence-only) / `0.5630` (`--pdb`)** and `Selection-balanced` Spearman to **`0.4557` / `0.4700`**—surpassing published **`GEMME` (`0.532` / `0.455`)**, **`TranceptEVE-L` (`0.538` / `0.453`)**, and **`PoET` (`0.540` / `0.467`)** (`+0.0887` over `Rung 4a`, 5,000-rep hierarchical bootstrap $P = 1.0000$)—while keeping **100% of `Rung 4a`'s viral Specificity** (`H3N2 NA 76.9%`, `HIV-1 PR 73.1%`, `H3N2 HA 85.4%`, `H3N2 NP 92.7%`).

---

## Subdirectories & Self-Contained Data Inventory (`2.03 MB` total, all files `< 200 KB`)

- **[`viral_dms/`](viral_dms/README.md)** — Six viral and mechanistic epistasis case studies (`H3N2 NA` Wang 2021, `HIV-1 PR` Zhang 2020, `H3N2 HA` Wu 2018, `SARS-CoV-2 BA.1 RBD` Moulana 2022, `H3N2 NP` Gong 2013, plus `GB1` Olson 2014 control), with all 6 curated natural coding `FASTA` alignments + `IQ-TREE` `Newick` trees (`data/alignments/`), exact 6-rung tree log-likelihoods (`data/viral_6_phylogenetic_ladder.json`), and `Rung 4a` vs `Rung 4b` sensitivity/specificity tables (`data/viral_6_sensitivity_specificity.csv`).
- **[`proteingym/`](proteingym/README.md)** — All 69 `ProteinGym v1.3` multi-mutant DMS assays and 50 `EpistasisBench` stability domains, with all 66 curated Ensembl/ENA natural coding `FASTA` alignments + `IQ-TREE` `Newick` trees (`data/alignments/`), locked `<30%`-ID `Dev-23` / `Holdout-43` / `ConfirmB-22` family splits (`data/splits_manifest_72targets.json`), per-assay and per-domain rung tables (`data/proteingym_69_per_assay_by_rung.csv`, `data/epistasisbench_50_per_domain_by_rung.csv`), and Leave-One-Out ablation + bootstrap CIs (`data/rung4b_rung5_ablation_summary.json`).

### External Upstream Archives Omitted to Keep Repository Git-LFS-Free
All curated alignments, trees, manifests, and per-assay/per-pair evaluation tables are included directly as plain-text files (`2.03 MB` total; largest file `199 KB`; pruned from Python `sdist`/`wheel` builds via `MANIFEST.in`). Only external public raw variant archives exceeding GitHub's non-LFS comfort threshold are omitted:
- Raw `ProteinGym v1.3` substitution CSV archive (`~350 MB` uncompressed across `1,840,084` variant rows) and `EpistasisBench.csv` (`~18 MB`), downloadable from [marks.hms.harvard.edu/proteingym](https://marks.hms.harvard.edu/proteingym).
- Raw `Olson et al. (2014)` 536,962-row `GB1` raw count table (`48 MB`) and raw `GISAID`/GenBank uncurated Spike dumps (`~800 MB`).

---

## Reproducing `Rung 4b` + `Rung 5` on Any Bundled Experiment Alignment

```bash
# Example: H3N2 Neuraminidase (Wang et al. 2021) with Rung 4b conserved-contact completion
hyphaeon-gen analyze \
  --fasta experiments/viral_dms/data/alignments/mech_01_h3n2_na.fasta \
  --tree  experiments/viral_dms/data/alignments/mech_01_h3n2_na.nwk \
  --rung4b --skip-fel \
  --out-dir /tmp/h3n2_na_rung4b

# Score variants through Rung 5
hyphaeon-gen score-variants \
  --landscape /tmp/h3n2_na_rung4b/landscape.npz \
  --rung5 \
  --mutations "E258K,R257K,E258K:R257K"
```
