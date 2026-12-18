# Generative Fidelity, Orthogonal Naturalness, and Matched-Divergence `EvoDiff` Benchmark

This folder contains a self-contained, reproducible experimental suite evaluating the generative properties of **`HyphAeon-Gen` (`v0.4.0`, `Rungs 0–4`)** across evolutionary branch length and amino-acid divergence, audited by orthogonal structure predictors, protein language models, inverse-folding models, profile HMMs, coding-DNA dinucleotide/codon metrics, and a divergence-controlled fork of **Microsoft `EvoDiff`** ([`https://github.com/sdwfrost/evodiff`](https://github.com/sdwfrost/evodiff), commit [`94e0adf`](https://github.com/sdwfrost/evodiff/commit/94e0adfb72c0b90a67fc490f371ba21d82cb9533)).

For the full scientific narrative, mathematical derivations, tables, and figures, see:
- **[`REPORT.md`](REPORT.md)** — Complete Markdown report (GitHub-renderable with LaTeX equations, tables, and 300-DPI figures).
- **[`REPORT.pdf`](REPORT.pdf)** — Typeset PDF edition of `REPORT.md` (with embedded vector PDF figures).

---

## 1. Summary of Experiments

1. **Experiment I — Longitudinal Branch-Length & Divergence-Matched 3D Structural Deterioration (`scripts/run_structural_deterioration.py`)**:
   - Evolves human wild-type (`hg38`) coding sequences for globular **`TPK1`** ($L = 243$) and multi-domain **`FOXP3`** ($L = 431$, evaluating the $L_{\mathrm{fold}} = 85$ winged-helix Forkhead domain `[337..421]`) across $t_{\mathrm{tree}} \in \{0.10, 0.25, 0.50, 1.0, 2.0, 4.0, (8.0), 16.0, (64.0), 256.0, \infty\}$ under `8` codon models (`M0_Neutral`, `R0_MG94`, `R1_FEL`, `R2a_ESM2`, `R2b_ExcessFEL`, `R3_HyphAeon_Site`, `R4a_Unary_RhoW`, `R4_SparseJ`), plus a $\beta \in \{0.65, 0.45, 0.28, 0.14\}$ selection-relaxation sweep and a two-extreme (`WT` vs. uniform-random codon) coupled Metropolis–Hastings mixing check.
   - Folds `644` unique protein sequences in local **`ESMFold v1`** (`facebook/esmfold_v1`) and a stratified `67`-sequence subset (`65` paired simulated snapshots + `2` wild-type references) in orthogonal **`OmegaFold release1`** (zero shared `ESM` weights; Pearson $r = 0.9933$, `100%` agreement on $\mathrm{TM} \ge 0.70$).
2. **Experiment II — Six-Judge Protein & Coding-DNA Naturalness Audit (`scripts/run_sequence_naturalness.py`)**:
   - Evaluates all `647` simulated coding/protein snapshots alongside `122` non-`hg38` placental mammal orthologs (`59` gapless `TPK1`, `63` gapless `FOXP3` Forkhead) across six orthogonal naturalness judges:
     1. **`ProGen2-Medium`** (`hugohrban/progen2-medium`, `765M` causal autoregressive PLM),
     2. **`ProteinMPNN`** (`v_48_020`, crystal-trained 3D message-passing inverse-folding GNN; 8 common-random-number decoding orders),
     3. **`ProtBert`** (`Rostlab/prot_bert`, `420M` masked LM pseudo-log-likelihood + `1024-D` L2 & Fréchet embedding distance to natural mammals),
     4. **`ESM-2 650M`** (`esm2_t33_650M_UR50D`, explicit self-prior circularity control),
     5. **`HMMER3`** (`pyhmmer`, family profile HMM fit strictly to non-`hg38` mammals),
     6. **Coding-DNA & Biophysical Metrics** (whole-CDS `CpG O/E`, codon-boundary `C3pG1 O/E`, amino-acid-deconfounded `RSCU` Jensen–Shannon divergence, `GC3`, Guruprasad `Instability Index`, and `GRAVY`).
3. **Experiment III — Matched-Divergence Comparison Against Forked `EvoDiff` (`scripts/run_evodiff_comparison.py`)**:
   - Uses [`sdwfrost/evodiff@94e0adf`](https://github.com/sdwfrost/evodiff/commit/94e0adfb72c0b90a67fc490f371ba21d82cb9533) (`evodiff.divergence_control`) to benchmark `HyphAeon-Gen` at matched amino-acid divergence (`10%–95%`) against `198` `EvoDiff` sequences generated across `7` controller arms spanning **`MSA_OA_DM_MAXSUB` (`100M` MSA Transformer)**, **`OA_DM_38M` (single-sequence OA-DM)**, and **`D3PM_BLOSUM_38M` (single-sequence BLOSUM62 D3PM)** under stock temperature sweeps, partial masking, truncated `BLOSUM62` `D3PM` bridges, and closed-loop **KL-optimal Lagrange tilting (`kl_tilted`)**.

---

## 2. Directory Layout & File Sizes (LFS-Free)

Every committed file is `< 1.8 MB` (`~13 MB` total across all datasets, scripts, figures, and reports), so committing this directory will **not** trigger Git LFS or GitHub large-file warnings:

```text
experiments/generative_fidelity/
├── README.md                                              # How the experiments were run & reproduction guide
├── REPORT.md                                              # Detailed scientific report (Markdown + math + figures)
├── REPORT.pdf                                             # Rendered PDF edition of REPORT.md
├── .gitignore                                             # Excludes runtime model/structure caches (cache/, *.pt)
├── scripts/
│   ├── run_structural_deterioration.py                    # Stage-sharded CTMC simulation + ESMFold/OmegaFold runner
│   ├── plot_structural_deterioration.py                   # Renders Figures 1–3 from data/structural_deterioration/
│   ├── run_sequence_naturalness.py                        # Cached 6-judge protein + CDS naturalness evaluator
│   ├── run_evodiff_comparison.py                          # Generates, folds, and scores stock & forked EvoDiff arms
│   └── plot_sequence_naturalness.py                       # Renders Figures 4–6 from data/sequence_naturalness/
├── tests/
│   ├── test_structural_deterioration.py                   # Exact CTMC detailed balance, Kabsch/TM, & horizon tests
│   └── test_sequence_naturalness.py                       # C3pG1 CpG O/E, AA-deconfounded RSCU JSD, & Frechet tests
├── vendor/
│   └── proteinmpnn/
│       ├── LICENSE                                        # MIT license (dauparas/ProteinMPNN)
│       └── protein_mpnn_utils.py                          # Pure-PyTorch ProteinMPNN model & PDB featurizer (64 KB)
├── data/
│   ├── structural_deterioration/
│   │   ├── simulated_trajectories.json                    # 1.7 MB — All 647 simulated AA + CDS sequences & WT refs
│   │   ├── structural_deterioration_summary.json          # 472 KB — Horizon half-lives, relaxation, & concordance
│   │   ├── trajectory_metrics.csv                         # 300 KB — Per-snapshot structural fidelity metrics
│   │   ├── predictor_concordance.csv                      #  12 KB — 67-sequence ESMFold vs. OmegaFold concordance
│   │   └── model_horizon_table.csv                        #   8 KB — Model horizon summary table
│   └── sequence_naturalness/
│       ├── sequence_naturalness_summary.json              # 576 KB — 6-judge naturalness summary across Rungs 0–4
│       ├── naturalness_trajectory_metrics.csv             # 340 KB — Per-snapshot 6-judge protein + CDS metrics
│       ├── stationary_naturalness_table.csv               #   8 KB — Stationary (t=inf) naturalness table
│       ├── evodiff_generated_sequences.json               # 184 KB — All 198 generated EvoDiff sequences & metadata
│       ├── evodiff_vs_hyphaeon_summary.json               #  84 KB — EvoDiff controller & matched-bracket summary
│       ├── evodiff_vs_hyphaeon_per_sequence.csv           # 280 KB — Unified 845-row structural + naturalness table
│       └── wt_backbones/
│           ├── TPK1_wt_esmfold.pdb                        # 152 KB — Full-atom human WT TPK1 reference backbone
│           └── FOXP3_Forkhead_wt_esmfold.pdb              #  56 KB — Full-atom human WT FOXP3 Forkhead backbone
└── figures/
    ├── fig1_branch_length_deterioration.{pdf,png}
    ├── fig2_selection_relaxation_and_core_shielding.{pdf,png}
    ├── fig3_orthogonal_omegafold_and_mixing.{pdf,png}
    ├── fig4_hyphaeon_naturalness_audit.{pdf,png}
    ├── fig5_evodiff_divergence_control.{pdf,png}
    └── fig6_hyphaeon_vs_evodiff_matched_divergence.{pdf,png}
```

---

## 3. Environment Setup

From the root of the `hyphaeon-gen` repository (`python >= 3.10`; originally executed on macOS Apple M5 Max with Python `3.14.10` and PyTorch `mps` acceleration; use `--device cuda` on Linux GPUs or `--device cpu` on CPU):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# 1. Install HyphAeon-Gen with pretrained & test extras
pip install -e ".[pretrained,test]"

# 2. Install structure, naturalness, and analysis dependencies
pip install "transformers>=4.45" accelerate sentencepiece biopython pyhmmer \
            sequence-models blosum scikit-learn matplotlib pandas tqdm

# 3. Install pure-Python OmegaFold (no-deps avoids legacy pinned torch/biopython)
pip install --no-deps git+https://github.com/HeliXonProtein/OmegaFold.git

# 4. Install our divergence-controlled fork of Microsoft EvoDiff (v1.1.2+divctrl)
pip install --no-deps "evodiff @ git+https://github.com/sdwfrost/evodiff.git@94e0adfb72c0b90a67fc490f371ba21d82cb9533"

# 5. Verify baseline HyphAeon-Gen installation & experiment unit tests
hyphaeon-gen smoke-test --device cpu
pytest -q tests experiments/generative_fidelity/tests
```

---

## 4. Reproducing Figures & Tests Instantly (No GPU Required)

All simulated sequences, generated `EvoDiff` designs, and per-sequence structural/naturalness metrics are archived in `data/`. You can run the mathematical invariant tests and regenerate all six vector PDF + 300-DPI PNG figures in `< 2` seconds:

```bash
pytest -q experiments/generative_fidelity/tests
python experiments/generative_fidelity/scripts/plot_structural_deterioration.py
python experiments/generative_fidelity/scripts/plot_sequence_naturalness.py
```

---

## 5. Re-Running All Three Experiments End-to-End

All runner scripts are deterministic (seeded) and write intermediate per-sequence coordinate/embedding caches into `experiments/generative_fidelity/cache/` (gitignored) using `16`-hex `SHA-256` sequence digests so interrupted runs resume cleanly and multi-GPU/MPS shards can run in parallel.

### A. Experiment I — Structural Deterioration Across Branch Length & Selection Relaxation

```bash
EXP=experiments/generative_fidelity/scripts
DEVICE=mps   # or cuda / cpu

# Stage 1: Exact 61-codon CTMC trajectories, coupled Gillespie, MH mixing, & beta-relaxation (~2.5 min)
python $EXP/run_structural_deterioration.py --stage simulate --device $DEVICE

# Stage 2a: Fold all 644 unique sequences in local ESMFold v1 (supports parallel shards, e.g. 0/2 & 1/2)
python $EXP/run_structural_deterioration.py --stage fold-esmfold --device $DEVICE --shard 0/2 &
python $EXP/run_structural_deterioration.py --stage fold-esmfold --device $DEVICE --shard 1/2 &
wait

# Stage 2b: Fold stratified 67-sequence verification panel in orthogonal OmegaFold release1
python $EXP/run_structural_deterioration.py --stage fold-omegafold --device $DEVICE --shard 0/2 &
python $EXP/run_structural_deterioration.py --stage fold-omegafold --device $DEVICE --shard 1/2 &
wait

# Stage 3: Compute Kabsch/TM-align, 8 A long-range contact F1, half-lives, & concordance JSON/CSVs
python $EXP/run_structural_deterioration.py --stage analyze
python $EXP/plot_structural_deterioration.py
```

*(Note: The public ESM Metagenomic Atlas folding endpoint `api.esmatlas.com` is retired; `run_structural_deterioration.py` runs `facebook/esmfold_v1` and `OmegaFold release1` locally with zero external API keys.)*

### B. Experiment II — Six-Judge Protein & Coding-DNA Naturalness Benchmark

*(Automatically downloads `ProteinMPNN` `v_48_020.pt` into `cache/sequence_naturalness/` on first run if not already cached.)*

```bash
python experiments/generative_fidelity/scripts/run_sequence_naturalness.py --device $DEVICE
```

### C. Experiment III — Head-to-Head Matched-Divergence `EvoDiff` Evaluation

*(Requires `sdwfrost/evodiff@94e0adf`; automatically downloads Zenodo checkpoints `oaar-38M`, `d3pm-blosum-38M`, and `msa-oaar-maxsub` into `~/.cache/torch/hub/checkpoints/` on first run.)*

```bash
EXP=experiments/generative_fidelity/scripts

# Generate 198 sequences across 7 stock & forked EvoDiff controller arms (or --family {oa38m,d3pm38m,msa})
python $EXP/run_evodiff_comparison.py --stage generate --family all --device $DEVICE

# Fold all generated EvoDiff sequences in local ESMFold v1 (cached in cache/structural_deterioration/esmfold_npz)
python $EXP/run_evodiff_comparison.py --stage fold --device $DEVICE

# Score all EvoDiff + HyphAeon-Gen + Natural Mammal sequences across all 6 judges & render Figures 4–6
python $EXP/run_evodiff_comparison.py --stage score --device $DEVICE
python $EXP/plot_sequence_naturalness.py
```

### D. Rebuilding `REPORT.pdf` from `REPORT.md`

```bash
cd experiments/generative_fidelity
sed 's/\.png)/\.pdf)/g' REPORT.md | pandoc -f markdown -o REPORT.pdf \
  --pdf-engine=xelatex \
  --toc --number-sections \
  -V geometry:margin=0.75in \
  -V fontsize=10pt \
  -V colorlinks=true \
  -V linkcolor=blue \
  -V urlcolor=blue
```
