#!/usr/bin/env python3
"""Head-to-Head Matched-Divergence Evaluation: HyphAeon-Gen vs. Forked EvoDiff.

Evaluates stock vs. divergence-controlled EvoDiff (`evodiff_fork`) against HyphAeon-Gen
rungs (`R0_MG94`, `R2a_ESM2`, `R3_HyphAeon_Site`, `R4_SparseJ`) and natural mammalian
orthologs on `TPK1` (L=243) and `FOXP3_Forkhead` (L=85 inside full-length L=431 MSA).

Stages (`--stage {generate,fold,score,all}`):
  1. `generate`: Downloads/loads `MSA_OA_DM_MAXSUB` (100M MSA Transformer), `OA_DM_38M`
     (single-sequence OA-DM), and `D3PM_BLOSUM_38M` (single-sequence BLOSUM62 D3PM),
     and generates sequences across 7 controller arms (3 replicates/setting = 198 sequences):
       - `EvoDiff_MSA_Temp`: Stock 100%-mask EvoDiff-MSA + softmax temperature tau in {0.2..2.2}
       - `EvoDiff_MSA_PM`: Forked EvoDiff-MSA + partial masking alpha in {0.25..1.00}
       - `EvoDiff_MSA_KLTilt`: Forked EvoDiff-MSA + exact KL-optimal Lagrange tilting D* in {0.15..0.68}
       - `EvoDiff_Seq_Temp`: Stock 100%-mask EvoDiff-Seq OA-DM + temperature tau in {0.2..1.4}
       - `EvoDiff_Seq_PM`: Forked EvoDiff-Seq OA-DM + entropy-guided partial masking alpha in {0.22..0.82}
       - `EvoDiff_Seq_KLTilt`: Forked EvoDiff-Seq OA-DM + 2-pass context-anchored KL tilting D* in {0.15..0.68}
       - `EvoDiff_D3PM_Trunc`: Forked EvoDiff-Seq D3PM-BLOSUM + truncated forward-BLOSUM62 bridge t* in {80..430}
  2. `fold`: Folds all unique EvoDiff sequences in local `ESMFold v1` on `mps` (supporting `--shard k/K`),
     caching `.npz` backbones in the shared `structural_deterioration/results/cache/esmfold_npz/` store.
  3. `score`: Evaluates all EvoDiff + HyphAeon-Gen + Natural Mammal sequences across all orthogonal
     naturalness & structural judges (`ProGen2-Medium`, `ProteinMPNN`, `ProtBert` PLL + Fréchet/L2
     embedding distance, `pyhmmer` non-hg38 profile HMM, `ESM-2 650M` circularity control, `ESMFold`
     TM-score/RMSD/Contact-F1/pLDDT, and Instability Index) and builds matched-divergence comparisons.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
STRUCT_RESULTS_DIR = EXP_DIR / "data" / "structural_deterioration"
CODE_REPO = EXP_DIR.parent.parent
RESULTS_DIR = EXP_DIR / "data" / "sequence_naturalness"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for p in (CODE_REPO / "src", SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from hyphaeon_gen import prepare_alignment_bundle  # noqa: E402
from hyphaeon_gen.primitives import AA_ORDER, CODON_TO_AA_NP  # noqa: E402

import run_structural_deterioration as rsd  # noqa: E402
import run_sequence_naturalness as rsn  # noqa: E402


EVODIFF_MODEL_LABELS = {
    "EvoDiff_MSA_Temp": "EvoDiff-MSA (Stock Temp Sweep)",
    "EvoDiff_MSA_PM": "EvoDiff-MSA (Fork: Partial Mask)",
    "EvoDiff_MSA_KLTilt": "EvoDiff-MSA (Fork: Exact KL-Tilt)",
    "EvoDiff_Seq_Temp": "EvoDiff-Seq OA-DM (Stock Temp Sweep)",
    "EvoDiff_Seq_PM": "EvoDiff-Seq OA-DM (Fork: Partial Mask)",
    "EvoDiff_Seq_KLTilt": "EvoDiff-Seq OA-DM (Fork: 2-Pass KL-Tilt)",
    "EvoDiff_D3PM_Trunc": "EvoDiff-Seq D3PM-BLOSUM (Fork: Truncated Bridge)",
}


def load_full_protein_msas() -> Dict[str, dict]:
    """Build 64-mammal protein alignments (row 0 = hg38 WT, rows 1..63 = non-hg38 mammals).

    For FOXP3 (L=431, Forkhead at 336:421), crops MSA context to C-terminal structured window
    [200:431] (L_msa=231, preserving Leucine-zipper + linker + full 85-aa Forkhead at 136:221)
    to avoid 3.5x quadratic axial-attention overhead on disordered N-terminal proline repeats.
    """
    specs = [
        ("TPK1", "tpk1", slice(0, 243), slice(0, 243)),
        ("FOXP3_Forkhead", "foxp3", slice(200, 431), slice(136, 221)),
    ]
    out: Dict[str, dict] = {}
    for tid, sub, msa_win, sl_in_win in specs:
        ex_dir = CODE_REPO / "examples" / sub
        b = prepare_alignment_bundle(
            str(ex_dir / f"{sub}_64mammals.fasta"),
            tree_path=str(ex_dir / f"{sub}_64mammals.nwk"),
            gene_id=tid,
        )
        cod = b["enc_codons"][msa_win, :]  # [L_win, 64]
        L_full, N_tax = cod.shape
        wt_full = "".join(AA_ORDER[int(CODON_TO_AA_NP[int(c)])] for c in cod[:, 0])
        ctx_homologs: List[str] = []
        for t_i in range(1, N_tax):
            chars = []
            for site_i in range(L_full):
                c = int(cod[site_i, t_i])
                chars.append(AA_ORDER[int(CODON_TO_AA_NP[c])] if 0 <= c < 61 else "-")
            ctx_homologs.append("".join(chars))
        out[tid] = {
            "target_id": tid,
            "L_full": L_full,
            "eval_slice": sl_in_win,
            "wt_full_seq": wt_full,
            "wt_dom_seq": wt_full[sl_in_win],
            "wt_dom_sha16": rsd.seq_sha16(wt_full[sl_in_win]),
            "ctx_homologs_63": ctx_homologs,
        }
    return out


# =============================================================================
# Stage 1: Generate Sequences Across Stock & Forked EvoDiff Controllers
# =============================================================================


def stage_generate(device: str = "mps", n_reps: int = 3, seed: int = 202604, family: str = "all") -> Path:
    import torch
    from evodiff.pretrained import D3PM_BLOSUM_38M, MSA_OA_DM_MAXSUB, OA_DM_38M
    from evodiff.divergence_control import (
        sample_d3pm_seq_truncated,
        sample_oadm_msa_controlled,
        sample_oadm_seq_controlled,
    )

    out_json = RESULTS_DIR / "evodiff_generated_sequences.json"
    existing_records: List[dict] = []
    if out_json.exists():
        existing_records = json.loads(out_json.read_text(encoding="utf-8")).get("records", [])

    msas = load_full_protein_msas()
    records: List[dict] = []
    t_all = time.time()
    fams_to_run = {"oa38m", "d3pm38m", "msa"} if family == "all" else {family}
    fam_models = {
        "oa38m": {"EvoDiff_Seq_Temp", "EvoDiff_Seq_PM", "EvoDiff_Seq_KLTilt"},
        "d3pm38m": {"EvoDiff_D3PM_Trunc"},
        "msa": {"EvoDiff_MSA_Temp", "EvoDiff_MSA_PM", "EvoDiff_MSA_KLTilt"},
    }
    drop_models = set().union(*(fam_models[f] for f in fams_to_run))
    kept_prev = [r for r in existing_records if r["model_key"] not in drop_models]

    def add_rec(
        tid: str,
        model_key: str,
        ctrl_label: str,
        ctrl_val: float,
        rep: int,
        dom_seq: str,
        extra: dict,
    ) -> None:
        wt_dom = msas[tid]["wt_dom_seq"]
        aa_div = float(sum(a != b for a, b in zip(dom_seq, wt_dom)) / float(len(wt_dom)))
        records.append(
            {
                "target_id": tid,
                "generator_family": "EvoDiff",
                "model_key": model_key,
                "model_label": EVODIFF_MODEL_LABELS[model_key],
                "control_label": ctrl_label,
                "control_value": float(ctrl_val),
                "rep": int(rep),
                "L_eval": len(dom_seq),
                "sha16": rsd.seq_sha16(dom_seq),
                "aa_seq": dom_seq,
                "aa_div_from_wt": aa_div,
                "aa_identity_to_wt": 1.0 - aa_div,
                **extra,
            }
        )

    # -------------------------------------------------------------------------
    # A. Single-sequence OA-DM (38M): Stock Temp vs Partial-Mask vs 2-Pass KL-Tilt
    # -------------------------------------------------------------------------
    if "oa38m" in fams_to_run:
        print("[EvoDiff] Loading OA_DM_38M...", flush=True)
        t0 = time.time()
        oa_model, _, oa_tok, _ = OA_DM_38M()
        oa_model = oa_model.eval().to(device)
        print(f"[EvoDiff] OA_DM_38M ready on {device} in {time.time()-t0:.1f}s", flush=True)

        for tid_idx, (tid, m_info) in enumerate(msas.items()):
            wt_dom = m_info["wt_dom_seq"]
            for c_i, tau in enumerate([0.2, 0.6, 1.0, 1.4]):
                for rep in range(n_reps):
                    s_gen, meta = sample_oadm_seq_controlled(
                        oa_model,
                        oa_tok,
                        wt_dom,
                        mode="temperature",
                        temperature=tau,
                        device=device,
                        seed=seed + 1000 * tid_idx + 50 * c_i + rep,
                    )
                    add_rec(tid, "EvoDiff_Seq_Temp", f"tau_{tau:.2f}", tau, rep, s_gen, meta)

            for c_i, alpha in enumerate([0.22, 0.42, 0.62, 0.82]):
                for rep in range(n_reps):
                    s_gen, meta = sample_oadm_seq_controlled(
                        oa_model,
                        oa_tok,
                        wt_dom,
                        mode="partial_mask",
                        mask_fraction=alpha,
                        mask_strategy="entropy_guided",
                        device=device,
                        seed=seed + 2000 + 1000 * tid_idx + 50 * c_i + rep,
                    )
                    add_rec(tid, "EvoDiff_Seq_PM", f"alpha_{alpha:.2f}", alpha, rep, s_gen, meta)

            for c_i, d_targ in enumerate([0.15, 0.28, 0.42, 0.55, 0.68]):
                for rep in range(n_reps):
                    s_gen, meta = sample_oadm_seq_controlled(
                        oa_model,
                        oa_tok,
                        wt_dom,
                        mode="kl_tilted",
                        target_divergence=d_targ,
                        device=device,
                        seed=seed + 4000 + 1000 * tid_idx + 50 * c_i + rep,
                    )
                    add_rec(tid, "EvoDiff_Seq_KLTilt", f"div_{d_targ:.2f}", d_targ, rep, s_gen, meta)
            print(f"  [OA_DM_38M] Completed {tid} ({len(records)} new records)", flush=True)

        del oa_model
        if device == "mps":
            torch.mps.empty_cache()

    # -------------------------------------------------------------------------
    # B. Single-sequence D3PM-BLOSUM (38M): Truncated Forward-BLOSUM62 Bridge
    # -------------------------------------------------------------------------
    if "d3pm38m" in fams_to_run:
        print("[EvoDiff] Loading D3PM_BLOSUM_38M...", flush=True)
        t0 = time.time()
        d3_model, _, d3_tok, _, _dt, Q_bar, Q_t = D3PM_BLOSUM_38M(return_all=True)
        d3_model = d3_model.eval().to(device)
        print(f"[EvoDiff] D3PM_BLOSUM_38M ready on {device} in {time.time()-t0:.1f}s", flush=True)

        for tid_idx, (tid, m_info) in enumerate(msas.items()):
            wt_dom = m_info["wt_dom_seq"]
            for c_i, t_st in enumerate([80, 160, 250, 340, 430]):
                for rep in range(n_reps):
                    s_gen, meta = sample_d3pm_seq_truncated(
                        d3_model,
                        d3_tok,
                        Q_t,
                        Q_bar,
                        wt_dom,
                        t_start=t_st,
                        device=device,
                        seed=seed + 6000 + 1000 * tid_idx + 50 * c_i + rep,
                    )
                    add_rec(tid, "EvoDiff_D3PM_Trunc", f"t_{t_st}", float(t_st), rep, s_gen, meta)
            print(f"  [D3PM_BLOSUM_38M] Completed {tid} ({len(records)} new records)", flush=True)

        del d3_model
        if device == "mps":
            torch.mps.empty_cache()

    # -------------------------------------------------------------------------
    # C. MSA-Conditioned EvoDiff-MSA (100M MAXSUB): Stock Temp vs PM vs KL-Tilt
    # -------------------------------------------------------------------------
    if "msa" in fams_to_run:
        print("[EvoDiff] Loading MSA_OA_DM_MAXSUB...", flush=True)
        t0 = time.time()
        msa_model, _, msa_tok, _ = MSA_OA_DM_MAXSUB()
        msa_model = msa_model.eval().to(device)
        print(f"[EvoDiff] MSA_OA_DM_MAXSUB ready on {device} in {time.time()-t0:.1f}s", flush=True)

        for tid_idx, (tid, m_info) in enumerate(msas.items()):
            ctx63 = m_info["ctx_homologs_63"]
            wt_full = m_info["wt_full_seq"]
            sl = m_info["eval_slice"]

            for c_i, tau in enumerate([0.2, 0.6, 1.0, 1.35, 1.7, 2.2]):
                for rep in range(n_reps):
                    dom_s, _, meta = sample_oadm_msa_controlled(
                        msa_model,
                        msa_tok,
                        msa_strings_N=ctx63,
                        wt_query_seq=wt_full,
                        eval_slice=sl,
                        mode="temperature",
                        temperature=tau,
                        device=device,
                        seed=seed + 8000 + 1000 * tid_idx + 50 * c_i + rep,
                    )
                    add_rec(tid, "EvoDiff_MSA_Temp", f"tau_{tau:.2f}", tau, rep, dom_s, meta)

            for c_i, alpha in enumerate([0.25, 0.50, 0.75, 1.00]):
                for rep in range(n_reps):
                    dom_s, _, meta = sample_oadm_msa_controlled(
                        msa_model,
                        msa_tok,
                        msa_strings_N=ctx63,
                        wt_query_seq=wt_full,
                        eval_slice=sl,
                        mode="partial_mask",
                        mask_fraction=alpha,
                        device=device,
                        seed=seed + 10000 + 1000 * tid_idx + 50 * c_i + rep,
                    )
                    add_rec(tid, "EvoDiff_MSA_PM", f"alpha_{alpha:.2f}", alpha, rep, dom_s, meta)

            for c_i, d_targ in enumerate([0.15, 0.28, 0.42, 0.55, 0.68]):
                for rep in range(n_reps):
                    dom_s, _, meta = sample_oadm_msa_controlled(
                        msa_model,
                        msa_tok,
                        msa_strings_N=ctx63,
                        wt_query_seq=wt_full,
                        eval_slice=sl,
                        mode="kl_tilted",
                        target_divergence=d_targ,
                        device=device,
                        seed=seed + 12000 + 1000 * tid_idx + 50 * c_i + rep,
                    )
                    add_rec(tid, "EvoDiff_MSA_KLTilt", f"div_{d_targ:.2f}", d_targ, rep, dom_s, meta)
            print(f"  [MSA_OA_DM_MAXSUB] Completed {tid} ({len(records)} new records)", flush=True)

        del msa_model
        if device == "mps":
            torch.mps.empty_cache()

    all_records = kept_prev + records
    uniq = {}
    for r in all_records:
        uniq[r["sha16"]] = {"sha16": r["sha16"], "target_id": r["target_id"], "L": r["L_eval"], "aa_seq": r["aa_seq"]}

    payload = {
        "schema": "evodiff_fork_matched_divergence_v1",
        "elapsed_sec": round(time.time() - t_all, 2),
        "n_records": len(all_records),
        "n_unique_sequences": len(uniq),
        "unique_targets": list(uniq.values()),
        "records": all_records,
    }
    rsd.atomic_write_json(payload, out_json)
    print(
        f"[EvoDiff generate] Wrote {len(records)} records ({len(uniq)} unique) to {out_json} in {payload['elapsed_sec']}s",
        flush=True,
    )
    return out_json


# =============================================================================
# Stage 2: Local ESMFold v1 Folding of Newly Generated EvoDiff Sequences
# =============================================================================


def stage_fold(device: str = "mps", shard: str = "0/1") -> None:
    import torch
    from transformers import EsmForProteinFolding

    gen_doc = json.loads((RESULTS_DIR / "evodiff_generated_sequences.json").read_text(encoding="utf-8"))
    k_idx, k_tot = rsd.parse_shard_spec(shard)
    all_targets = sorted(gen_doc["unique_targets"], key=lambda x: (x["L"], x["sha16"]))
    my_targets = [
        t for i, t in enumerate(all_targets)
        if (i % k_tot == k_idx) and not (rsd.ESMFOLD_CACHE_DIR / f"{t['sha16']}.npz").exists()
    ]
    print(f"[EvoDiff fold {shard}] {len(my_targets)} uncached sequences to fold on {device}", flush=True)
    if not my_targets:
        return

    t0 = time.time()
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=False).eval().to(device)
    print(f"[EvoDiff fold {shard}] Loaded ESMFold v1 in {time.time()-t0:.1f}s", flush=True)

    with torch.no_grad():
        for idx, item in enumerate(my_targets, start=1):
            t_s = time.time()
            pdb_txt = model.infer_pdb(item["aa_seq"])
            ca, plddt = rsd.parse_pdb_ca_and_plddt(pdb_txt)
            rsd.save_fold_npz_atomic(rsd.ESMFOLD_CACHE_DIR, item["sha16"], item["aa_seq"], ca, plddt)
            if idx % 10 == 0 or idx == len(my_targets):
                print(
                    f"[EvoDiff fold {shard}] {idx}/{len(my_targets)} ({item['target_id']} L={item['L']}) "
                    f"last={time.time()-t_s:.2f}s",
                    flush=True,
                )


# =============================================================================
# Stage 3: Unified Naturalness + Structural Scoring & Matched-Divergence Table
# =============================================================================


def stage_score(device: str = "mps") -> Path:
    t0 = time.time()
    traj_doc = json.loads((STRUCT_RESULTS_DIR / "simulated_trajectories.json").read_text(encoding="utf-8"))
    evo_doc = json.loads((RESULTS_DIR / "evodiff_generated_sequences.json").read_text(encoding="utf-8"))
    nat_by_tid, _ = rsn.extract_natural_mammals()

    # Load WT reference structures & core/contact masks
    wt_struct: Dict[str, dict] = {}
    for tid, wmeta in traj_doc["wt_references"].items():
        with np.load(rsd.ESMFOLD_CACHE_DIR / f"{wmeta['wt_sha16']}.npz") as z:
            ca_wt = np.asarray(z["ca"], dtype=np.float64)
            plddt_wt = np.asarray(z["plddt"], dtype=np.float64)
        lr_mask, core_mask = rsd.compute_wt_structural_masks(ca_wt)
        wt_struct[tid] = {"ca_wt": ca_wt, "plddt_wt": plddt_wt, "lr_mask": lr_mask, "core_mask": core_mask}

    # Gather all protein sequences across WT + Natural Mammals + HyphAeon-Gen + EvoDiff
    all_seqs_by_hash: Dict[str, str] = {}
    by_tid_and_hash: Dict[str, Dict[str, str]] = {"TPK1": {}, "FOXP3_Forkhead": {}}

    for tid, wmeta in traj_doc["wt_references"].items():
        all_seqs_by_hash[wmeta["wt_sha16"]] = wmeta["wt_aa_seq"]
        by_tid_and_hash[tid][wmeta["wt_sha16"]] = wmeta["wt_aa_seq"]
    for tid, nlist in nat_by_tid.items():
        for nr in nlist:
            all_seqs_by_hash[nr["sha16"]] = nr["aa_seq"]
            by_tid_and_hash[tid][nr["sha16"]] = nr["aa_seq"]
    for rec in traj_doc["records"]:
        all_seqs_by_hash[rec["sha16"]] = rec["aa_seq"]
        by_tid_and_hash[rec["target_id"]][rec["sha16"]] = rec["aa_seq"]
    for rec in evo_doc["records"]:
        all_seqs_by_hash[rec["sha16"]] = rec["aa_seq"]
        by_tid_and_hash[rec["target_id"]][rec["sha16"]] = rec["aa_seq"]

    mpnn_scores, hmmer_scores, progen2_scores, protbert_pll, protbert_emb, esm2_pll, biophys_cache = (
        rsn.evaluate_cached_protein_judges(
            traj_doc["wt_references"], nat_by_tid, all_seqs_by_hash, by_tid_and_hash, device=device
        )
    )

    nat_mu = {
        tid: np.mean(np.stack([protbert_emb[r["sha16"]] for r in nlist], axis=0), axis=0)
        for tid, nlist in nat_by_tid.items()
    }
    nat_embs = {
        tid: np.stack([protbert_emb[r["sha16"]] for r in nlist], axis=0)
        for tid, nlist in nat_by_tid.items()
    }

    def score_fold_from_cache(tid: str, sha16: str) -> dict:
        npz_p = rsd.ESMFOLD_CACHE_DIR / f"{sha16}.npz"
        with np.load(npz_p) as z:
            ca = np.asarray(z["ca"], dtype=np.float64)
            pl = np.asarray(z["plddt"], dtype=np.float64)
        ws = wt_struct[tid]
        return rsd.compute_tm_and_structural_fidelity(ca, pl, ws["ca_wt"], ws["lr_mask"], ws["core_mask"])

    # Build unified row table covering HyphAeon-Gen (branch-length + beta-relaxation) and EvoDiff
    unified_rows: List[dict] = []

    for rec in traj_doc["records"]:
        if rec["experiment_arm"] not in ("branch_length_wt_root", "selection_relaxation_matched_divergence"):
            continue
        tid = rec["target_id"]
        h = rec["sha16"]
        st = score_fold_from_cache(tid, h)
        unified_rows.append(
            {
                "target_id": tid,
                "generator_family": "HyphAeon-Gen",
                "experiment_arm": rec["experiment_arm"],
                "model_key": rec["model_key"],
                "control_label": rec["horizon_label"],
                "rep": int(rec["rep"]),
                "sha16": h,
                "aa_div_from_wt": float(rec["aa_div_from_wt"]),
                "esmfold_tm": st["tm_score"],
                "esmfold_rmsd": st["ca_rmsd"],
                "contact_f1_8A": st["contact_f1_8A"],
                "esmfold_plddt": st["mean_plddt"],
                "progen2_ll": progen2_scores[h]["progen2_ll"],
                "progen2_perplexity": progen2_scores[h]["progen2_perplexity"],
                "proteinmpnn_ll": mpnn_scores[(tid, h)],
                "protbert_pll": protbert_pll[h],
                "protbert_emb_l2_to_nat": float(np.linalg.norm(protbert_emb[h] - nat_mu[tid])),
                "esm2_650m_pll": esm2_pll[h],
                "hmmer_bits_per_res": hmmer_scores[(tid, h)]["hmmer_bits_per_res"],
                "instability_index": biophys_cache[h]["instability_index"],
                "gravy": biophys_cache[h]["gravy"],
                "max_homopolymer_run": max(len(list(g)) for _, g in itertools.groupby(all_seqs_by_hash[h])),
            }
        )

    evo_by_setting_summary: Dict[str, Any] = {"TPK1": {}, "FOXP3_Forkhead": {}}
    for rec in evo_doc["records"]:
        tid = rec["target_id"]
        h = rec["sha16"]
        st = score_fold_from_cache(tid, h)
        unified_rows.append(
            {
                "target_id": tid,
                "generator_family": "EvoDiff",
                "experiment_arm": "evodiff_divergence_control",
                "model_key": rec["model_key"],
                "control_label": rec["control_label"],
                "rep": int(rec["rep"]),
                "sha16": h,
                "aa_div_from_wt": float(rec["aa_div_from_wt"]),
                "esmfold_tm": st["tm_score"],
                "esmfold_rmsd": st["ca_rmsd"],
                "contact_f1_8A": st["contact_f1_8A"],
                "esmfold_plddt": st["mean_plddt"],
                "progen2_ll": progen2_scores[h]["progen2_ll"],
                "progen2_perplexity": progen2_scores[h]["progen2_perplexity"],
                "proteinmpnn_ll": mpnn_scores[(tid, h)],
                "protbert_pll": protbert_pll[h],
                "protbert_emb_l2_to_nat": float(np.linalg.norm(protbert_emb[h] - nat_mu[tid])),
                "esm2_650m_pll": esm2_pll[h],
                "hmmer_bits_per_res": hmmer_scores[(tid, h)]["hmmer_bits_per_res"],
                "instability_index": biophys_cache[h]["instability_index"],
                "gravy": biophys_cache[h]["gravy"],
                "max_homopolymer_run": max(len(list(g)) for _, g in itertools.groupby(all_seqs_by_hash[h])),
            }
        )

    csv_path = RESULTS_DIR / "evodiff_vs_hyphaeon_per_sequence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(unified_rows[0].keys()))
        w.writeheader()
        w.writerows(unified_rows)

    # Summarize per EvoDiff control setting
    for tid in ("TPK1", "FOXP3_Forkhead"):
        for m_key in EVODIFF_MODEL_LABELS:
            sub_m = [r for r in unified_rows if r["target_id"] == tid and r["model_key"] == m_key]
            ctrl_labels = list(dict.fromkeys(r["control_label"] for r in sub_m))
            pts = []
            for cl in ctrl_labels:
                grp = [r for r in sub_m if r["control_label"] == cl]
                pts.append(
                    {
                        "control_label": cl,
                        "n": len(grp),
                        "aa_div_mean": float(np.mean([g["aa_div_from_wt"] for g in grp])),
                        "aa_div_sd": float(np.std([g["aa_div_from_wt"] for g in grp])),
                        "esmfold_tm_mean": float(np.mean([g["esmfold_tm"] for g in grp])),
                        "progen2_ll_mean": float(np.mean([g["progen2_ll"] for g in grp])),
                        "proteinmpnn_ll_mean": float(np.mean([g["proteinmpnn_ll"] for g in grp])),
                        "protbert_pll_mean": float(np.mean([g["protbert_pll"] for g in grp])),
                        "protbert_emb_l2_mean": float(np.linalg.norm(np.mean([protbert_emb[g["sha16"]] for g in grp], axis=0) - nat_mu[tid])),
                        "hmmer_bits_per_res_mean": float(np.mean([g["hmmer_bits_per_res"] for g in grp])),
                        "esm2_650m_pll_mean": float(np.mean([g["esm2_650m_pll"] for g in grp])),
                        "instability_mean": float(np.mean([g["instability_index"] for g in grp])),
                    }
                )
            evo_by_setting_summary[tid][m_key] = pts

    # Matched-Divergence Bracket Head-to-Head Comparison
    brackets = [
        ("div_10_22_pct", 0.10, 0.22),
        ("div_22_35_pct", 0.22, 0.35),
        ("div_35_50_pct", 0.35, 0.50),
        ("div_50_62_pct", 0.50, 0.62),
        ("div_62_76_pct", 0.62, 0.76),
    ]
    focus_models = [
        "R0_MG94",
        "R2a_ESM2",
        "R3_HyphAeon_Site",
        "R4_SparseJ",
        "EvoDiff_MSA_Temp",
        "EvoDiff_MSA_PM",
        "EvoDiff_MSA_KLTilt",
        "EvoDiff_Seq_PM",
        "EvoDiff_Seq_KLTilt",
        "EvoDiff_D3PM_Trunc",
    ]
    matched_brackets: Dict[str, Any] = {"TPK1": {}, "FOXP3_Forkhead": {}}
    for tid in ("TPK1", "FOXP3_Forkhead"):
        for b_name, lo, hi in brackets:
            b_res = {}
            for mk in focus_models:
                grp = [
                    r for r in unified_rows
                    if r["target_id"] == tid and r["model_key"] == mk and (lo <= r["aa_div_from_wt"] < hi)
                ]
                if not grp:
                    continue
                embs_g = np.stack([protbert_emb[g["sha16"]] for g in grp], axis=0)
                fd = rsn.compute_frechet_embedding_distance(embs_g, nat_embs[tid]) if len(grp) >= 3 else None
                b_res[mk] = {
                    "n": len(grp),
                    "mean_div": float(np.mean([g["aa_div_from_wt"] for g in grp])),
                    "esmfold_tm": float(np.mean([g["esmfold_tm"] for g in grp])),
                    "contact_f1_8A": float(np.mean([g["contact_f1_8A"] for g in grp])),
                    "progen2_ll": float(np.mean([g["progen2_ll"] for g in grp])),
                    "proteinmpnn_ll": float(np.mean([g["proteinmpnn_ll"] for g in grp])),
                    "protbert_pll": float(np.mean([g["protbert_pll"] for g in grp])),
                    "protbert_emb_l2": float(np.mean([g["protbert_emb_l2_to_nat"] for g in grp])),
                    "protbert_frechet": fd,
                    "hmmer_bits_per_res": float(np.mean([g["hmmer_bits_per_res"] for g in grp])),
                    "esm2_650m_pll": float(np.mean([g["esm2_650m_pll"] for g in grp])),
                    "instability_index": float(np.mean([g["instability_index"] for g in grp])),
                }
            matched_brackets[tid][b_name] = b_res

    summary_out = {
        "schema": "evodiff_vs_hyphaeon_naturalness_summary_v1",
        "elapsed_score_sec": round(time.time() - t0, 2),
        "evodiff_by_setting": evo_by_setting_summary,
        "matched_divergence_brackets": matched_brackets,
    }
    out_path = RESULTS_DIR / "evodiff_vs_hyphaeon_summary.json"
    rsd.atomic_write_json(summary_out, out_path)
    print(f"[EvoDiff score] Wrote {out_path} and {csv_path} in {summary_out['elapsed_score_sec']}s", flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["generate", "fold", "score", "all"], default="all")
    ap.add_argument("--family", choices=["oa38m", "d3pm38m", "msa", "all"], default="all")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n-reps", type=int, default=3)
    args = ap.parse_args()

    if args.stage in ("generate", "all"):
        stage_generate(device=args.device, n_reps=args.n_reps, family=args.family)
    if args.stage in ("fold", "all"):
        stage_fold(device=args.device, shard=args.shard)
    if args.stage in ("score", "all"):
        stage_score(device=args.device)


if __name__ == "__main__":
    main()
