# Stage-A / Stage-B Training & Benchmark Provenance Scripts

This directory archives the exact training, teacher-extraction, and multi-benchmark evaluation scripts used to train `checkpoints/hyphaeon_gen_v4_sparsej.pt` and generate the strict RFC-8259 summary JSON archives bundled in `paper/data/`:

- **Stage 1 (`K=4` Dispersed `ESM-2` + Co-Evolution Shards):** `m3_v4_step1_k4_esm2.py`, `v4_primitives.py`
- **Stage A (Rung 3 Leave-Clade-Out Felsenstein Site-Encoder Training):** `m3_v4_step2a_train_rung3.py`
- **Stage B (Rank-6 Distilled `Sparse-J` Path-Integral + $\pi$-Gauge Contact Teacher Training):** `extract_esm2_contact_teacher.py`, `train_rung4_rank6_distill.py`, `rank6_distill_primitives.py`, `m3_v4_step2b_train_rung4.py`
- **Mammalian Proteome, `ClinVar`/`CPD`, Structure & Null Benchmarks (`paper/data/eval_*.json`):** `eval_prod_50shard_phylo_and_cases.py`, `m3_eval_sparsej_all.py`, `run_100gene_phylo_baselines_m2.py`, `m3_eval_30gene_esmfold.py`, `m3_eval_null_and_n_scaling.py`, `m3_audit_graph_coverage.py`, `run_eval_overlap_controls.py`, `m3_v4_eval_all.py`
- **Combinatorial DMS & Pairwise Epistasis (`ProteinGym` 69 Assays & `EpistasisBench` 50 Domains):** `eval_prod_50shard_proteingym_epistasisbench.py`
- **Cross-Kingdom Benchmarks (`Pinion` `rbcL`/`S9`, `PEINT`/`CherryML`, `PhyloCodon`, `SARS-CoV-2 Spike` `DASM`):** `bench3a_eval_pinion_m4.py`, `run_peint_cherryml_head2head_m2.py`, `bench3b_eval_phylocodon_m4.py`, `bench3c_eval_viral_dasm_m4.py`, `shared_m4_v4_helpers.py`

*(Note: Raw external bulk inputs such as the 50-shard `TOGA` alignment corpus, `ClinVar` `variant_summary.txt.gz`, `AlphaMissense_isoforms_aa_substitutions.tsv.gz`, and `DMS_ProteinGym_substitutions.zip` are documented in Data and Code Availability; all resulting summary JSONs and split manifests are bundled directly in `paper/data/`.)*
