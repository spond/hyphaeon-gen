# Data Provenance, Primary Accessions, Checkpoints, and Traceability Ledger

Every numerical claim, likelihood, $\mathrm{AUROC}$, Spearman correlation, structural folding rate, figure panel, and table cell reported in *Reviving Phylogenetic Likelihoods to Beat Large Brute-Force Protein Models* (`paper/main.tex`, `paper/supplement.tex`) traces directly to executed scripts and strict RFC-8259 JSON summaries archived in `paper/data/` and `experiments/generative_fidelity/data/`.

---

## 1. Model Checkpoints & Browser Artifacts

| Artifact | Path | Format / Details | SHA-256 / Hosting |
| :--- | :--- | :--- | :--- |
| Primary Rung 3 + Rank-6 `Sparse-J` Checkpoint | `checkpoints/hyphaeon_gen_v4_sparsej.pt` | `1.37M` active trainable parameters (`float32`), PyTorch archive + SHA-256 auto-fetch mirror | `e156d0c4f0f5a6373d10cdde2444d96f1423984cbb89346b8edaa6acaaf29802` (`sergeilkp/hyphaeon-gen`) |
| Browser 650M Rung 3+4 Head | `docs/weights/hyphaeon_r3r4_650m.hgw` | `4.61 MB` `HGW1` compact binary (`168` tensors, `f16` matrices / `f32` scalars) | Verified against `TPK1` (`-12299.24`) in `wasm/src/pipeline.rs` |
| Distilled Browser 150M / 35M Heads | `docs/weights/hyphaeon_r3r4_{150m,35m}.hgw` | Distilled over 160 `TOGA` alignments against the `650M` teacher (`scripts/export_browser_weights_and_onnx.py`) | Bundled in `docs/weights/` + `sergeilkp/hyphaeon-gen` |
| Quantized Single-File Browser `ESM-2` ONNX Graphs | Hosted on HF (`sergeilkp/hyphaeon-gen/onnx/`) | `esm2_t12_35m_int8.onnx` (`34.9 MB`), `esm2_t30_150m_int8.onnx` (`151.6 MB`), `esm2_t33_650m_int8.onnx` (`657.2 MB`) | Fetched on opt-in by `docs/worker.js` and cached in Browser Cache API |
| Browser Showcase Cohort Packs | `docs/packs/*.pack.json` | `tpk1_64mammals.pack.json`, `foxp3_64mammals.pack.json`, `tpk1_unaligned_16mammals.pack.json` | Bundled in `docs/packs/` |

---

## 2. Proteome Splits, Pretraining Audit, and Training Pipeline

- **Sequence-Identity Clustering & Holdout Manifest (`paper/data/toga_v4_splits_manifest.json.gz`):** Partitions **15,053** mammalian `TOGA` alignments into **5,813** `<30%`-sequence-identity clusters (`4,691` training clusters comprising `12,795` genes; `605` validation clusters comprising `1,129` genes; `517` test clusters comprising `1,129` held-out test genes). Note: held-out `TPK1` and `FOXP3` are excluded from all Stage-A/B neural training splits and evaluated using non-human `K=4` medoids (`includes_hg38 = 0`, verified in `paper/scripts/verify_supplementary_provenance.py`); `TPK1` is also `<30%`-disjoint from `HyphAeon` v1 `MEME` pretraining, whereas `FOXP3` was included in frozen `HyphAeon` v1 `MEME` pretraining.
- **Stage 1 (`K=4` Dispersed `ESM-2` + Co-Evolution Features):** `paper/provenance_scripts/m3_v4_step1_k4_esm2.py`, `paper/provenance_scripts/v4_primitives.py`.
- **Stage A (Rung 3 Leave-Clade-Out Felsenstein Site Encoder):** `paper/provenance_scripts/m3_v4_step2a_train_rung3.py`, summary in `paper/data/train_v4_rung3_summary.json`.
- **Stage B (Rank-6 Distilled `Sparse-J` + $\pi$-Gauge Bridge Training):** `paper/provenance_scripts/extract_esm2_contact_teacher.py`, `paper/provenance_scripts/train_rung4_rank6_distill.py`, `paper/provenance_scripts/rank6_distill_primitives.py`, `paper/provenance_scripts/m3_v4_step2b_train_rung4.py`, summaries in `paper/data/train_v4_rung4_rank6_50shard_summary.json` and `paper/data/train_v4_rung4_sparsej_summary.json`.

---

## 3. Claim-to-Artifact Traceability (`paper/data/` & `experiments/generative_fidelity/data/`)

### Bundled Alignment & `HyPhy 3` Fixtures (`examples/`, `paper/data/tpk1/`, `paper/data/foxp3/`)
- `examples/tpk1/`: `tpk1_64mammals.fasta`, `tpk1_64mammals.nwk`, `tpk1_k4_esm2_cache.npz`, `tpk1_landscape.hyphy3.json`.
- `examples/foxp3/`: `foxp3_64mammals.fasta`, `foxp3_64mammals.nwk`, `foxp3_k4_esm2_cache.npz`, `foxp3_landscape.hyphy3.json`.
- `paper/data/esmfold_cache/*.pdb`: 7 cached `TPK1` wild-type and unconditioned de novo `ESMFold` PDB structures used by Figs. 1, 3, and 6 (`0a733cf882a7b6c4.pdb`, `13710cee9f8aacc9.pdb`, `2f55c31bb82dc213.pdb`, `58caa8b77fbb464c.pdb`, `83e9584a12bc8bc0.pdb`, `9e34ed97d43d56b0.pdb`, `f0559a57916fe347.pdb`).
- `paper/data/test4_rung4_second_order.json`: Second-order `Rung 4` and `CPD` epistasis summary ledger used in Fig. 1C.
- Per-rung `TPK1` / `FOXP3` ladders, detailed-balance & path-integral audits: `paper/scripts/run_tpk1_mg94_ladder.py`, `paper/scripts/run_v4_staged_rungs0_2.py`, `paper/scripts/run_exact_path_integral_check.py`, `paper/scripts/run_exact_path_integral_check_pathint.py`, `paper/data/exact_path_integral_check.json`, `paper/data/step_d_sparsej_unified.json`.

### Proteome Generalization, Structure Folding, Clinical & `ProteinGym` Benchmarks
| Benchmark Scope | Data Ledger (`paper/data/`) | Generating / Auditing Scripts |
| :--- | :--- | :--- |
| `100`-gene held-out phylogenetic baselines (`MG94`, `FEL`, `LG`, `WAG`, `CherryML`) & split-clade LLs | `eval_100gene_phylo_baselines.json`, `eval_100gene_eb_controls.json`, `test100_78cluster_rank6_50shard.json` | `paper/provenance_scripts/run_100gene_phylo_baselines_m2.py`, `eval_prod_50shard_phylo_and_cases.py`, `paper/scripts/eval_100gene_eb_controls.py` |
| Unseeded `ESMFold` + orthogonal `OmegaFold` folding & `N`-scaling / Null (`MG94`) falsification | `eval_30gene_esmfold.json`, `eval_30gene_omegafold.json`, `eval_null_and_n_scaling.json`, `foldability_benchmark.json` | `paper/provenance_scripts/m3_eval_30gene_esmfold.py`, `paper/provenance_scripts/m3_eval_null_and_n_scaling.py`, `paper/scripts/summarize_30gene_omegafold.py`, `paper/scripts/run_foldability_benchmark.py` |
| `Sparse-J` co-evolution, candidate-graph coverage, `ClinVar` (`n = 85,955` across `11,181` genes; `5,868` unseen; `1,145` balanced) & `CPD` rescue | `eval_sparsej_all.json`, `sparsej_graph_coverage_audit.json`, `case_studies_rank6_50shard.json`, `rung4_learned_chemistry.json` | `paper/provenance_scripts/m3_eval_sparsej_all.py`, `m3_audit_graph_coverage.py`, `paper/scripts/export_rung4_learned_chemistry.py` |
| `ProteinGym` (`69` multi-mutant assays, `1.84M` variants; `41` non-mammalian) & `EpistasisBench` (`50` domains) | `proteingym69_epistasisbench50_rank6_50shard.json`, `proteingym_literature_comparators.json`, `eval_methodology_sensitivity_controls.json` | `paper/provenance_scripts/eval_prod_50shard_proteingym_epistasisbench.py`, `paper/scripts/eval_methodology_sensitivity_controls.py` |
| Cross-kingdom comparators (`Pinion` `rbcL`/`S9`, `PEINT`/`CherryML` `Pfam`, `PhyloCodon` `GTDB`, `viral-dasm` SARS-CoV-2) | `eval_pinion_head2head.json`, `eval_pinion_finegrained_strata.json`, `eval_peint_and_cherryml_head2head.json`, `eval_phylocodon_head2head.json`, `eval_viral_dasm_head2head.json` | `paper/provenance_scripts/bench3a_eval_pinion_m4.py`, `bench3b_eval_phylocodon_m4.py`, `bench3c_eval_viral_dasm_m4.py`, `run_peint_cherryml_head2head_m2.py`, `paper/scripts/eval_pinion_finegrained_strata.py` |
| Adversarial review Rounds 1–3, baseline & methodology controls + Supplementary provenance invariants | `eval_chemistry_controls.json`, `eval_overlap_controls.json`, `eval_baseline_controls.json`, `eval_methodology_sensitivity_controls.json`, `eval_benchmark_controls.json`, `supplementary_provenance_audit.json` | `paper/scripts/eval_chemistry_and_overlap_controls.py`, `eval_baseline_controls.py`, `eval_methodology_sensitivity_controls.py`, `eval_benchmark_controls.py`, `verify_supplementary_provenance.py`, `verify_v4_primitives.py` |
| Generative Fidelity, Structural Deterioration, Divergence-Matched `EvoDiff`, and `Rung 6` CpG/RSCU | `experiments/generative_fidelity/data/{structural_deterioration,sequence_naturalness,rung6_diagnostics}/*` | `experiments/generative_fidelity/scripts/run_structural_deterioration.py`, `run_sequence_naturalness.py`, `run_evodiff_comparison.py`, `plot_*.py` |

---

## 4. Figure-to-Generator Mapping (All 12 Paper Figures)

All figures are deterministically regenerated via `python3 scripts/reproduce_all_figures.py`:
- **Fig. 1** (`fig0_conceptual_framework.pdf`): `paper/scripts/make_fig0_conceptual_framework.py`
- **Fig. 2** (`fig_tpk1_fitness_costs.pdf`): `paper/scripts/make_fig_tpk1_fitness_costs.py`
- **Fig. 3** (`fig_tpk1_evaluation_tests.pdf`): `paper/scripts/make_fig_tpk1_evaluation_tests.py`
- **Fig. 4** (`fig1_model_hierarchy.pdf`): `paper/scripts/make_fig1_hierarchy.py`
- **Fig. 5** (`fig_rung3_rung4_schematic.pdf`): `paper/scripts/make_fig_rung3_rung4_schematic.py`
- **Fig. 6** (`fig_mechanistic_anatomy.pdf`): `paper/scripts/make_fig_mechanistic_anatomy.py`
- **Fig. 7** (`fig2_corpus_physics_sim.pdf`): `paper/scripts/make_fig2_corpus_sim.py`
- **Fig. 8** (`fig3_variants_clinvar_dms.pdf`): `paper/scripts/make_fig3_variants.py`
- **Fig. 9** (`fig_proteingym_multimutant.pdf`): `paper/scripts/make_fig_proteingym_multimutant.py`
- **Fig. S1** (`fig_fixation_law.pdf`): `paper/scripts/make_fig_fixation_law.py`
- **Fig. S2** (`fig_s_branch_deterioration.pdf`): `experiments/generative_fidelity/scripts/plot_structural_deterioration.py`
- **Fig. S3** (`fig_s_evodiff_matched_div.pdf`): `experiments/generative_fidelity/scripts/plot_sequence_naturalness.py`

---

## 5. External Upstream Data Sources (Not Redistributed in Bulk)

Full proteome-scale training and raw external comparator re-runs rely on public releases cited in the manuscript: **Zoonomia TOGA** mammalian orthogroups, **NCBI ClinVar** (`variant_summary.txt.gz`), **ProteinGym** (`v1.x` substitution benchmarks), **EpistasisBench** (`50` folding domains), **AlphaMissense** (`AlphaMissense_isoforms_aa_substitutions.tsv.gz`), **GTDB** (`r226`), **Pfam**, **EvoDiff** (`OADM` / `D3PM` / `MSA`), **Pinion**, **PhyloCodon**, **PEINT**, and **viral-dasm** (`SARS-CoV-2`).
