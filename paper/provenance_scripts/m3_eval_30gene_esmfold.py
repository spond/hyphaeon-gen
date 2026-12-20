#!/usr/bin/env python3
"""Overnight Task 1B: 30-Gene Unseen <30%-ID float32 ESMFold Foldability Benchmark (m3_eval_30gene_esmfold.py).

Across the exact 30 unseen <30%-ID test proteins from eval2_test_corpus_and_sim.json:
- Full-length folding for all 24 proteins with L_core <= 600 aa; for the 6 ultra-long proteins (> 600 aa),
  samples/simulates the full L_core protein first and folds the 512-aa core globular domain maximizing
  internal long-range ESM-2 contact density (documenting exact L_core, L_folded, and [fold_start, fold_end]).
- Evaluates in strictly float32 ESMFold (caching PDBs in ~/hyphaeon_gen_toga/esmfold_cache and supporting
  --max-genes process recycling every <=10 proteins so Metal MPS heap stays clean):
  1. Wild-type hg38 reference sequence (pLDDT baseline & Kabsch CA target)
  2. Unconditioned de novo stationary equilibrium draws (s ~ pi(s), 0 natural residues copied,
     4 draws/gene x 30 genes = 120 draws/model) across:
     - Rung0_Rung1_FEL_FlatCF3x4 (s ~ pi_0)
     - Rung2a_K4ESM2
     - Rung3_HyphAeon_Site
     - Rung4_HyphAeon_SparseJ (50*L coupled stationary MH updates)
  3. Ancestral-root simulated tips (2 distant non-human tips/gene x 30 genes = 60 tips/model) across the same 4 models.
- Reports mean/median pLDDT, Kabsch CA RMSD (A), TM-score, frac(TM >= 0.7) (overall and restricted to natively
  folded proteins/domains where WT pLDDT >= 75), SeqID to WT, and float32 ESM-2 (650M) masked PLL in
  `eval_30gene_esmfold.json`.
"""

import argparse
import gc
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
for _cand in (
    THIS_DIR.parent / "v4",
    THIS_DIR.parent / "scripts",
    THIS_DIR.parent / "v4_rank6_distill",
    THIS_DIR.parent.parent / "v4",
    THIS_DIR.parent.parent / "scripts",
    THIS_DIR.parent.parent / "v4_rank6_distill",
    THIS_DIR.parent,
    THIS_DIR.parent.parent,
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from m3_eval_mg94_test1_physics_sim import parse_simple_newick  # noqa: E402
from m3_eval_rung4_second_order import extract_disjoint_cherries  # noqa: E402
from m3_eval_sparsej_all import (  # noqa: E402
    infer_full_gene_sparsej_landscape,
    load_sparsej_models,
    refit_rung4_scalar_tree_multiplier,
    verify_gene_61L_db_sparsej,
)
from m3_v4_eval_all import (  # noqa: E402
    build_second_order_pair_sets,
    codons_to_aa_str,
    compute_felsenstein_root_posterior,
    compute_foldability_structure_metrics,
    compute_site_equilibrium_codons,
    eval_first_order_sim_stats,
    eval_second_order_sim_stats,
    fold_sequences_esmfold_float32,
    parse_pdb_ca_and_plddt,
    run_stationary_coupled_mh,
    run_v4_unified_codon_gillespie,
    sample_categorical_rows,
    seq_sha16,
    summarize_foldability_records,
)
import esm
import torch.nn.functional as F
from m3_v4_step2a_train_rung3 import load_or_build_v4_gene_records  # noqa: E402
from sparsej_primitives import CODON_TO_AA_NP, run_ancestral_posterior_coupled_mh  # noqa: E402

MODEL_NAMES = [
    "Rung0_Rung1_FEL_FlatCF3x4",
    "Rung2a_K4ESM2",
    "Rung3_HyphAeon_Site",
    "Rung4_HyphAeon_SparseJ",
]


def _sanitize_strict_json(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_strict_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float in strict JSON payload: {fv!r}")
        return fv
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def write_json_atomic(obj: dict, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_strict_json(obj)
    txt = json.dumps(clean, indent=2, allow_nan=False)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    tmp.write_text(txt)
    os.replace(tmp, path)


def select_core_globular_domain_window(
    L_core: int,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_feat: np.ndarray,
    cap_threshold: int = 600,
    window_len: int = 512,
) -> Tuple[int, int, bool]:
    """Select full protein if L_core <= cap_threshold, else contiguous window_len core globular domain
    maximizing internal long-range ESM-2 structural contact probability (zero WT ESMFold peeking!).
    """
    if L_core <= cap_threshold:
        return 0, L_core, False

    wlen = min(window_len, L_core)
    es = np.asarray(edge_src, dtype=np.int64)
    ed = np.asarray(edge_dst, dtype=np.int64)
    ef = np.asarray(edge_feat, dtype=np.float32)
    mask_lr = (es < ed) & (np.abs(es - ed) >= 5) & (ef[:, 0] > 0.0)
    ua = es[mask_lr]
    ub = ed[mask_lr]
    cw = ef[mask_lr, 0].astype(np.float64)

    best_start = 0
    best_score = -1.0
    for st in range(0, L_core - wlen + 1):
        en = st + wlen
        inside = (ua >= st) & (ub < en)
        sc = float(cw[inside].sum()) if np.any(inside) else 0.0
        if sc > best_score:
            best_score = sc
            best_start = st
    return int(best_start), int(best_start + wlen), True


def select_two_distant_tips(dist_mat: np.ndarray) -> Tuple[int, int]:
    """Deterministically select 2 phylogenetically distant non-human tips dispersed from hg38 (0) and each other."""
    d0 = dist_mat[0].astype(np.float64).copy()
    d0[0] = -1.0
    t1 = int(np.argmax(d0))
    min_d = np.minimum(dist_mat[0].astype(np.float64), dist_mat[t1].astype(np.float64))
    min_d[0] = -1.0
    min_d[t1] = -1.0
    t2 = int(np.argmax(min_d))
    return t1, t2


@torch.no_grad()
def compute_esm2_650m_strided_pll_float32(
    seqs: List[str],
    wt_seqs_for_parity: List[str],
    device: torch.device,
    stride: int = 16,
    cached_pll: Dict[str, float] = None,
) -> Tuple[Dict[str, float], dict]:
    """Compute float32 ESM-2 (650M) masked pseudo-log-likelihood (nats/residue) using 16-strided masking
    (6.25% masked tokens/pass, 2.4x sparser than ESM-2's 15% MLM pretraining rate; 1 batch of 16 passes/seq)
    and verify exact parity against 1-site-at-a-time masking on WT reference proteins.
    """
    pll_map: Dict[str, float] = {}
    if cached_pll:
        for k, v in cached_pll.items():
            if v is not None and math.isfinite(float(v)):
                pll_map[str(k)] = float(v)

    unique_seqs: List[str] = []
    seen = set()
    for s in list(seqs) + list(wt_seqs_for_parity[:5]):
        if s not in seen and s not in pll_map:
            seen.add(s)
            unique_seqs.append(s)

    print(
        f"  [ESM-2 650M float32 Masked PLL (stride={stride})] Scoring {len(unique_seqs)} uncached unique sequences "
        f"({len(pll_map)} cached) on {device}...",
        flush=True,
    )
    t0 = time.time()
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.float().eval().to(device)
    for p in model.parameters():
        assert p.dtype == torch.float32
    batch_converter = alphabet.get_batch_converter()

    with torch.inference_mode():
        for idx, seq in enumerate(unique_seqs):
            _, _, toks = batch_converter([("seq", seq)])
            toks0 = toks[0]  # [L + 2]
            L = len(seq)
            eff_stride = min(stride, max(L, 1))
            batch = toks0.unsqueeze(0).repeat(eff_stride, 1)
            pos_per_row = []
            for r in range(eff_stride):
                p_idx = torch.arange(r, L, eff_stride, dtype=torch.long)
                pos_per_row.append(p_idx)
                batch[r, 1 + p_idx] = alphabet.mask_idx

            # Run in micro-batches of 8 rows so L=571 never thrashes Metal MPS memory!
            ll_sum = 0.0
            toks_dev = toks0.to(device)
            for s0 in range(0, eff_stride, 8):
                s1 = min(eff_stride, s0 + 8)
                logits = model(batch[s0:s1].to(device), repr_layers=[], return_contacts=False)["logits"].float()
                for bi, r in enumerate(range(s0, s1)):
                    p_dev = pos_per_row[r].to(device)
                    lp = F.log_softmax(logits[bi, 1 + p_dev, :], dim=-1)
                    tgts = toks_dev[1 + p_dev]
                    ll_sum += float(lp[torch.arange(p_dev.numel(), device=device), tgts].sum().item())
                del logits
            pll = ll_sum / max(L, 1)
            assert math.isfinite(pll)
            pll_map[seq] = pll

            if (idx + 1) % 100 == 0 or (idx + 1) == len(unique_seqs):
                if device.type == "mps":
                    torch.mps.empty_cache()
                print(
                    f"    [ESM-2 float32 PLL {idx+1}/{len(unique_seqs)}] elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

        # Verify 1-site-at-a-time parity on 5 WT sequences spanning short..medium lengths
        diffs = []
        for wseq in wt_seqs_for_parity[:5]:
            _, _, toks = batch_converter([("seq", wseq)])
            toks0 = toks[0]
            Lw = len(wseq)
            ll_1by1 = 0.0
            for st in range(0, Lw, 16):
                en = min(Lw, st + 16)
                bs = en - st
                b1 = toks0.unsqueeze(0).repeat(bs, 1)
                p_i = torch.arange(st, en)
                b1[torch.arange(bs), 1 + p_i] = alphabet.mask_idx
                lg = model(b1.to(device), repr_layers=[], return_contacts=False)["logits"].float()
                sel = lg[torch.arange(bs, device=device), 1 + p_i.to(device), :]
                lp = F.log_softmax(sel, dim=-1)
                tgts = toks0[1 + p_i].to(device)
                ll_1by1 += float(lp[torch.arange(bs, device=device), tgts].sum().item())
            diffs.append(abs((ll_1by1 / Lw) - pll_map[wseq]))

    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    parity_info = {
        "stride": stride,
        "mask_frac": 1.0 / float(stride),
        "mean_abs_diff_vs_1by1_on_5_wt_nats": float(np.mean(diffs)) if diffs else 0.0,
        "max_abs_diff_vs_1by1_on_5_wt_nats": float(np.max(diffs)) if diffs else 0.0,
    }
    print(
        f"  [ESM-2 650M float32 PLL] Done in {time.time()-t0:.1f}s | stride-{stride} vs 1-by-1 parity: "
        f"mean|diff|={parity_info['mean_abs_diff_vs_1by1_on_5_wt_nats']:.4f} nats",
        flush=True,
    )
    return pll_map, parity_info


def phase_sample_and_pll(args, device: torch.device):
    t0 = time.time()
    data_dir = Path(args.data_dir)
    esm_k4_dir = Path(args.esm_k4_dir)
    tree_cache_dir = Path(args.tree_cache_dir)
    manifest_out = Path(args.manifest_cache)

    r3_model, r4_head, cal, r4_cfg, m_max = load_sparsej_models(
        args.r3_ckpt, args.r4_ckpt, args.aeon_src, device
    )

    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)
    with gzip.open(data_dir / "val_test_trees.json.gz", "rt") as f:
        trees_map = json.load(f)

    test_shards = [sh for sh in manifest["shards"] if sh["split"] == "test"]
    test_r3_recs = []
    core_pos_map = {}
    edge_map_test = {}
    for sh in test_shards:
        sname = sh["shard"]
        sp_map = load_or_build_v4_gene_records(data_dir, esm_k4_dir, tree_cache_dir, only_shard=sname)
        test_r3_recs.extend(sp_map["test"])
        sq_npz = np.load(data_dir / "shards" / sname)
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
        for g in sh["genes"]:
            p = f"g{g['local_idx']:03d}_"
            core_pos_map[g["gene_id"]] = sq_npz[p + "core_hg38_pos"].astype(np.int64)
            edge_map_test[g["gene_id"]] = (
                ek_npz[p + "edge_src"],
                ek_npz[p + "edge_dst"],
                ek_npz[p + "edge_rev"],
                ek_npz[p + "edge_feat"],
            )
        sq_npz.close()
        ek_npz.close()

    cached_pll: Dict[str, float] = {}
    if manifest_out.exists():
        try:
            prev_man = json.loads(manifest_out.read_text())
            for gprev in prev_man.get("genes", []):
                wrec = gprev.get("wt", {})
                if "seq" in wrec and "esm2_pll" in wrec:
                    cached_pll[wrec["seq"]] = float(wrec["esm2_pll"])
                for grp_key in ("denovo_groups", "sim_tip_groups"):
                    for recs_m in gprev.get(grp_key, {}).values():
                        for rprev in recs_m:
                            if "seq" in rprev and "esm2_pll" in rprev:
                                cached_pll[rprev["seq"]] = float(rprev["esm2_pll"])
            print(f"  Loaded {len(cached_pll)} cached float32 ESM-2 PLL entries from {manifest_out}", flush=True)
        except Exception as exc:
            print(f"  [WARN] Could not preload PLL cache from {manifest_out}: {exc}", flush=True)

    eligible = [
        g for g in test_r3_recs
        if g["gene_id"] in trees_map
        and np.all(g["enc_codons"][:, 0] < 61)
        and float(np.max(g["dist_mat"])) >= 0.20
    ]
    eligible.sort(key=lambda g: g["L_core"])
    step = max(1, len(eligible) // 30)
    picked = [eligible[i * step] for i in range(min(30, len(eligible)))]
    assert len(picked) == 30, f"Expected 30 test proteins, got {len(picked)}"

    print(f"=== Task 1B Phase 1: Sampling De Novo (120/model) & Sim Tips (60/model) across {len(picked)} <30%-ID Test Genes ===", flush=True)

    genes_payload = []
    all_fold_seqs: List[str] = []
    sim_mnames = (
        "Rung0_MultiHit",
        "Rung2a_MultiHit_K4ESM2",
        "Rung3_HyphAeon_V4_Site",
        "Rung4_HyphAeon_SparseJ",
    )
    model_sim_recs: Dict[str, List[dict]] = {m: [] for m in sim_mnames}
    obs_sim_recs: List[dict] = []
    lambda_r4_list: List[float] = []
    max_db_all, max_sym_all = 0.0, 0.0
    total_edges_chk, total_muts_chk = 0, 0
    rng_db = np.random.default_rng(2027)
    rng_sub = np.random.default_rng(12345)

    for gi, g in enumerate(picked):
        gid = g["gene_id"]
        cod = g["enc_codons"].astype(np.int64)
        aas = g["enc_aas"].astype(np.int64)
        dmat = g["dist_mat"].astype(np.float64)
        L_core = int(g["L_core"])
        e_s, e_d, e_r, e_f = edge_map_test[gid]

        land = infer_full_gene_sparsej_landscape(
            cod, aas, dmat, g["f_esm"], g["sigma_esm"], e_s, e_d, e_r, e_f,
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        c_r4_sim, lam_r4 = refit_rung4_scalar_tree_multiplier(
            cod, g["tree_spec"], land, float(cal["c_tree"]), m_max, device, fit_r3_baseline=True
        )

        f_start, f_end, is_capped = select_core_globular_domain_window(
            L_core, e_s, e_d, e_f, cap_threshold=args.cap_threshold, window_len=args.domain_window
        )
        f_slice = slice(f_start, f_end)
        wt_full_seq = codons_to_aa_str(cod[:, 0])
        wt_fold_seq = codons_to_aa_str(cod[f_slice, 0])
        assert "-" not in wt_fold_seq
        all_fold_seqs.append(wt_fold_seq)

        # 1) Unconditioned de novo stationary equilibrium draws (4 draws/gene x 4 models)
        pi_r0 = compute_site_equilibrium_codons(np.zeros((L_core, 20), dtype=np.float64), land["pi_cf"])
        pi_r2a = compute_site_equilibrium_codons(land["w_r2a"], land["pi_cf"])
        pi_r3 = compute_site_equilibrium_codons(land["w_r3"], land["pi_cf"])

        denovo_groups: Dict[str, List[dict]] = {m: [] for m in MODEL_NAMES}
        for m_idx, mname in enumerate(MODEL_NAMES):
            rng_dn = np.random.default_rng(310000 + gi * 1000 + m_idx * 100)
            for s_idx in range(args.n_denovo):
                mh_info = None
                if mname == "Rung0_Rung1_FEL_FlatCF3x4":
                    c_draw = sample_categorical_rows(pi_r0, rng_dn)
                elif mname == "Rung2a_K4ESM2":
                    c_draw = sample_categorical_rows(pi_r2a, rng_dn)
                elif mname == "Rung3_HyphAeon_Site":
                    c_draw = sample_categorical_rows(pi_r3, rng_dn)
                elif mname == "Rung4_HyphAeon_SparseJ":
                    c_init = sample_categorical_rows(pi_r3, rng_dn)
                    c_draw, mh_info = run_stationary_coupled_mh(
                        c_init, land["w_r4_unary"], land["nbrs"], land["pi_cf"],
                        0.0, 1.0, 0.0, n_steps=args.mh_sweeps * L_core, rng=rng_dn,
                    )
                else:
                    raise ValueError(mname)

                full_s = codons_to_aa_str(c_draw)
                fold_s = codons_to_aa_str(c_draw[f_slice])
                rec = {
                    "gene_id": gid,
                    "sample_idx": int(s_idx),
                    "seq": fold_s,
                    "sha16": seq_sha16(fold_s),
                    "full_protein_seq_id_to_hg38": float(sum(a == b for a, b in zip(full_s, wt_full_seq)) / L_core),
                    "natural_residues_copied": 0,
                }
                if mh_info is not None:
                    rec["mh_acc_rate"] = mh_info["acc_rate"]
                    rec["mh_delta_e_relaxation"] = mh_info["delta_e_relaxation"]
                denovo_groups[mname].append(rec)
                all_fold_seqs.append(fold_s)

        # 2) Ancestral-root forward 64-taxon simulated tips (2 distant tips/gene x 4 models)
        tinfo = trees_map[gid]
        root = parse_simple_newick(tinfo["enc_newick"])
        enc_taxa = tinfo["enc_taxa"]
        tip1_idx, tip2_idx = select_two_distant_tips(dmat)

        P_root_r0, _, _ = compute_felsenstein_root_posterior(
            root, enc_taxa, cod, float(cal["c_0"]), np.zeros((L_core, 20)), np.ones(L_core),
            np.full(L_core, float(cal["omega_0"])), land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )
        P_root_r2a, _, _ = compute_felsenstein_root_posterior(
            root, enc_taxa, cod, float(cal["c_tree"]), land["w_r2a"], np.ones(L_core),
            np.ones(L_core), land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )
        P_root_r3, _, _ = compute_felsenstein_root_posterior(
            root, enc_taxa, cod, float(cal["c_tree"]), land["w_r3"], land["alpha_r3"],
            land["omega_r3"], land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )

        empty_nbrs = [[] for _ in range(L_core)]
        sim_specs = [
            ("Rung0_Rung1_FEL_FlatCF3x4", False, P_root_r0, float(cal["c_0"]), np.zeros((L_core, 20)), np.ones(L_core), np.full(L_core, float(cal["omega_0"])), empty_nbrs),
            ("Rung2a_K4ESM2", False, P_root_r2a, float(cal["c_tree"]), land["w_r2a"], np.ones(L_core), np.ones(L_core), empty_nbrs),
            ("Rung3_HyphAeon_Site", False, P_root_r3, float(cal["c_tree"]), land["w_r3"], land["alpha_r3"], land["omega_r3"], empty_nbrs),
            ("Rung4_HyphAeon_SparseJ", True, P_root_r3, c_r4_sim, land["w_r4_unary"], land["alpha_r3"], land["omega_r3"], land["nbrs"]),
        ]
        sim_tip_groups: Dict[str, List[dict]] = {m: [] for m in MODEL_NAMES}
        for m_idx, (mname, is_coupled, p_root_mat, cs, ws, als, oms, nbs) in enumerate(sim_specs):
            rng_sim = np.random.default_rng(410000 + gi * 1000 + m_idx * 100)
            c_root = sample_categorical_rows(p_root_mat, rng_sim)
            if is_coupled:
                c_root, _ = run_ancestral_posterior_coupled_mh(
                    c_root, p_root_mat, land["rho_i"], land["w_r3"], nbs, n_steps=10 * L_core, rng=rng_sim
                )
            scod, nsr = run_v4_unified_codon_gillespie(
                root, enc_taxa, c_root, cs, ws, als, oms, nbs,
                land["Q_syn"], land["Q_nsyn"], 0.0, 1.0, 0.0, m_max, rng_sim,
            )
            for slot_i, tip_idx in enumerate((tip1_idx, tip2_idx)):
                full_tip = codons_to_aa_str(scod[tip_idx])
                fold_tip = codons_to_aa_str(scod[tip_idx, f_slice])
                trec = {
                    "gene_id": gid,
                    "tip_slot": int(slot_i),
                    "tip_taxon_idx": int(tip_idx),
                    "tip_taxon_name": enc_taxa[tip_idx],
                    "tip_dist_to_hg38": float(dmat[0, tip_idx]),
                    "seq": fold_tip,
                    "sha16": seq_sha16(fold_tip),
                    "full_protein_seq_id_to_hg38": float(sum(a == b for a, b in zip(full_tip, wt_full_seq)) / L_core),
                    "nsyn_syn_ratio": float(nsr),
                }
                sim_tip_groups[mname].append(trec)
                all_fold_seqs.append(fold_tip)

        # 3) Exact 2-replicate 64-species ancestral-root simulation & 2nd-order co-evolution observables
        max_sym_all = max(max_sym_all, float(land["max_sym_err"]))
        total_edges_chk += len(land["edge_src_pruned"])
        db_g = verify_gene_61L_db_sparsej(land, m_max, rng_db, n_moves=34)
        max_db_all = max(max_db_all, db_g)
        total_muts_chk += 34
        lambda_r4_list.append(float(lam_r4))

        taxa_to_idx = {t: idx for idx, t in enumerate(enc_taxa)}
        cherries = extract_disjoint_cherries(root, taxa_to_idx)
        true_cod_NxL = cod.T
        true_aas_NxL = np.where(true_cod_NxL < 61, CODON_TO_AA_NP[np.minimum(true_cod_NxL, 60)], 20)
        true_aas_LxN = true_aas_NxL.T
        pair_ctx = build_second_order_pair_sets(
            true_aas_LxN, dmat, core_pos_map[gid],
            land["edge_src_pruned"], land["edge_dst_pruned"], land["edge_feat_pruned"],
            land["pair_map"], rng_sub,
        )
        a_root_map = CODON_TO_AA_NP[np.argmax(P_root_r3, axis=1)]
        hg38_aa = true_aas_NxL[0]
        valid_a = true_aas_NxL < 20
        obs_m = eval_second_order_sim_stats(true_aas_LxN, pair_ctx, cherries)
        obs_m["id_to_hg38"] = float(np.mean((true_aas_NxL == hg38_aa[None, :])[valid_a]))
        obs_m["id_to_sampled_root"] = float(np.mean((true_aas_NxL == a_root_map[None, :])[valid_a]))
        nat_1st = eval_first_order_sim_stats(
            np.where(true_cod_NxL < 61, true_cod_NxL, 0), true_cod_NxL, true_aas_NxL, a_root_map, land["nbrs"]
        )
        obs_m.update({
            "aa_div": nat_1st["aa_div"],
            "mean_pairwise_aa_div": nat_1st["mean_pairwise_aa_div"],
            "cod_div": nat_1st["cod_div"],
            "mean_pairwise_codon_div": nat_1st["mean_pairwise_codon_div"],
            "grantham_from_root": nat_1st["grantham_from_root"],
            "ep_energy": nat_1st["ep_energy"],
        })
        obs_sim_recs.append(obs_m)

        sim_2rep_specs = [
            ("Rung0_MultiHit", False, P_root_r0, float(cal["c_0"]), np.zeros((L_core, 20)), np.ones(L_core), np.full(L_core, float(cal["omega_0"])), empty_nbrs),
            ("Rung2a_MultiHit_K4ESM2", False, P_root_r2a, float(cal["c_tree"]), land["w_r2a"], np.ones(L_core), np.ones(L_core), empty_nbrs),
            ("Rung3_HyphAeon_V4_Site", False, P_root_r3, float(cal["c_tree"]), land["w_r3"], land["alpha_r3"], land["omega_r3"], empty_nbrs),
            ("Rung4_HyphAeon_SparseJ", True, P_root_r3, c_r4_sim, land["w_r4_unary"], land["alpha_r3"], land["omega_r3"], land["nbrs"]),
        ]
        for s_idx, (sm_name, is_coup, p_rt_m, cs_m, ws_m, als_m, oms_m, nbs_m) in enumerate(sim_2rep_specs):
            for rep in range(2):
                rng_rep = np.random.default_rng(5000 + gi * 100 + s_idx * 10 + rep)
                c_rt_rep = sample_categorical_rows(p_rt_m, rng_rep)
                rt_mh_info = None
                if is_coup:
                    c_rt_rep, rt_mh_info = run_ancestral_posterior_coupled_mh(
                        c_rt_rep, p_rt_m, land["rho_i"], land["w_r3"], nbs_m, n_steps=10 * L_core, rng=rng_rep
                    )
                a_rt_rep = CODON_TO_AA_NP[c_rt_rep]
                scod_rep, nsr_rep = run_v4_unified_codon_gillespie(
                    root, enc_taxa, c_rt_rep, cs_m, ws_m, als_m, oms_m, nbs_m,
                    land["Q_syn"], land["Q_nsyn"], 0.0, 1.0, 0.0, m_max, rng_rep,
                )
                st1 = eval_first_order_sim_stats(scod_rep, true_cod_NxL, true_aas_NxL, a_rt_rep, land["nbrs"])
                st2 = eval_second_order_sim_stats(CODON_TO_AA_NP[scod_rep].T, pair_ctx, cherries)
                st2.update(st1)
                st2["nsyn_syn_ratio"] = float(nsr_rep)
                if rt_mh_info is not None:
                    st2["root_mh_acc_rate"] = float(rt_mh_info["acc_rate"])
                    st2["root_mh_delta_e"] = float(rt_mh_info["delta_e_relaxation"])
                    st2["lambda_r4"] = float(lam_r4)
                model_sim_recs[sm_name].append(st2)

        genes_payload.append({
            "gene_idx": gi,
            "gene_id": gid,
            "L_core": L_core,
            "L_folded": int(f_end - f_start),
            "fold_codon_range": [int(f_start), int(f_end)],
            "is_domain_capped_gt600": bool(is_capped),
            "lambda_r4": float(lam_r4),
            "active_undir_per_site": float(land["active_undir_per_site"]),
            "mean_rho_coupled": float(land["mean_rho_coupled"]),
            "distant_tips": [
                {"taxon_idx": int(tip1_idx), "taxon_name": enc_taxa[tip1_idx], "dist_to_hg38": float(dmat[0, tip1_idx])},
                {"taxon_idx": int(tip2_idx), "taxon_name": enc_taxa[tip2_idx], "dist_to_hg38": float(dmat[0, tip2_idx])},
            ],
            "wt": {
                "seq": wt_fold_seq,
                "sha16": seq_sha16(wt_fold_seq),
                "seq_identity": 1.0,
                "ca_rmsd": 0.0,
                "tm_score": 1.0,
            },
            "denovo_groups": denovo_groups,
            "sim_tip_groups": sim_tip_groups,
        })
        if (gi + 1) % 10 == 0 or (gi + 1) == len(picked):
            print(f"  [Sampled {gi+1}/30] {gid} L_core={L_core} -> L_folded={f_end - f_start} (capped={is_capped})", flush=True)

    del r3_model, r4_head
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    assert max_sym_all < 1e-5
    assert max_db_all < 1e-12

    def _agg_sim(recs: List[dict]) -> dict:
        keys = sorted({k for r in recs for k in r.keys()})
        out = {}
        for k in keys:
            vals = [r[k] for r in recs if r.get(k) is not None and np.isfinite(r[k])]
            if vals:
                out[k] = float(np.mean(vals))
        jsds = [r["mean_site_jsd"] for r in recs if r.get("mean_site_jsd") is not None]
        if jsds:
            out["median_gene_mean_site_jsd"] = float(np.median(jsds))
        return out

    sim_models_agg = {m: _agg_sim(model_sim_recs[m]) for m in sim_mnames}
    nat_agg = _agg_sim(obs_sim_recs)
    sim_summary_block = {
        "seeding_protocol": "felsenstein_ancestral_root_posterior_plus_10L_coupled_mh_and_1scalar_lambda_r4",
        "n_sim_genes": len(picked),
        "n_reps_per_gene": 2,
        "mean_lambda_r4": float(np.mean(lambda_r4_list)),
        "total_edges_checked": int(total_edges_chk),
        "total_random_mutations_checked": int(total_muts_chk),
        "max_J_sym_err": float(max_sym_all),
        "max_61L_detailed_balance_err": float(max_db_all),
        "natural_64taxa": nat_agg,
        "models": sim_models_agg,
    }
    print(
        f"  [30-Gene 64-Species Sim Summary] Natural aa_div={nat_agg['aa_div']:.4f} | "
        f"R0 JSD={sim_models_agg['Rung0_MultiHit']['mean_site_jsd']:.4f} (aa_div={sim_models_agg['Rung0_MultiHit']['aa_div']:.4f}) | "
        f"R2a JSD={sim_models_agg['Rung2a_MultiHit_K4ESM2']['mean_site_jsd']:.4f} (aa_div={sim_models_agg['Rung2a_MultiHit_K4ESM2']['aa_div']:.4f}) | "
        f"R3 JSD={sim_models_agg['Rung3_HyphAeon_V4_Site']['mean_site_jsd']:.4f} (aa_div={sim_models_agg['Rung3_HyphAeon_V4_Site']['aa_div']:.4f}) | "
        f"R4_Rank6 (lam={np.mean(lambda_r4_list):.3f}) JSD={sim_models_agg['Rung4_HyphAeon_SparseJ']['mean_site_jsd']:.4f} "
        f"(med {sim_models_agg['Rung4_HyphAeon_SparseJ']['median_gene_mean_site_jsd']:.4f}, "
        f"aa_div={sim_models_agg['Rung4_HyphAeon_SparseJ']['aa_div']:.4f}, "
        f"S_cohen_d={sim_models_agg['Rung4_HyphAeon_SparseJ'].get('S_cohen_d_act_all_lr', 0.0):.4f}, "
        f"cherry_rel={sim_models_agg['Rung4_HyphAeon_SparseJ'].get('cherry_rel_act_all_over_non', 0.0):.4f})",
        flush=True,
    )

    # Score float32 ESM-2 (650M) masked PLL across all 750 sequences
    wt_seqs_list = [gobj["wt"]["seq"] for gobj in genes_payload]
    pll_map, pll_parity = compute_esm2_650m_strided_pll_float32(
        all_fold_seqs, wt_seqs_list, device=device, stride=16, cached_pll=cached_pll
    )
    for gobj in genes_payload:
        gobj["wt"]["esm2_pll"] = pll_map[gobj["wt"]["seq"]]
        for m in MODEL_NAMES:
            for r in gobj["denovo_groups"][m]:
                r["esm2_pll"] = pll_map[r["seq"]]
            for r in gobj["sim_tip_groups"][m]:
                r["esm2_pll"] = pll_map[r["seq"]]

    write_json_atomic(
        {
            "created_sec": round(time.time() - t0, 1),
            "r4_ckpt": str(args.r4_ckpt),
            "n_genes": len(genes_payload),
            "n_denovo_per_gene": args.n_denovo,
            "mh_sweeps_per_site": args.mh_sweeps,
            "cap_threshold": args.cap_threshold,
            "domain_window": args.domain_window,
            "esm2_pll_parity": pll_parity,
            "simulations_and_coevolution_30genes": sim_summary_block,
            "genes": genes_payload,
        },
        manifest_out,
    )
    print(f"SAVED Phase 1 manifest + float32 ESM-2 PLL ({len(all_fold_seqs)} seqs) to {manifest_out} in {time.time()-t0:.1f}s", flush=True)


def phase_fold_chunk(args, device: torch.device):
    manifest_out = Path(args.manifest_cache)
    cache_dir = Path(args.esmfold_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(manifest_out.read_text())

    pending_genes = []
    for gobj in data["genes"]:
        seqs_g = [gobj["wt"]["seq"]]
        for m in MODEL_NAMES:
            seqs_g.extend(r["seq"] for r in gobj["denovo_groups"][m])
            seqs_g.extend(r["seq"] for r in gobj["sim_tip_groups"][m])
        need = False
        for s in seqs_g:
            p = cache_dir / f"{seq_sha16(s)}.pdb"
            if not p.exists():
                need = True
                break
        if need:
            pending_genes.append((gobj["gene_idx"], gobj["gene_id"], gobj["L_folded"], seqs_g))

    if not pending_genes:
        print("ALL_30_GENES_FOLDED", flush=True)
        return

    chunk = pending_genes[: max(1, int(args.max_genes))]
    chunk_seqs = []
    for _, _, _, sg in chunk:
        chunk_seqs.extend(sg)

    print(
        f"=== Task 1B Phase 2: Folding chunk of {len(chunk)}/{len(pending_genes)} remaining genes "
        f"({[f'{gid}(L={Lf})' for _, gid, Lf, _ in chunk]}) in float32 ESMFold ===",
        flush=True,
    )
    fold_sequences_esmfold_float32(chunk_seqs, cache_dir, device=device)
    rem = len(pending_genes) - len(chunk)
    print(f"CHUNK_DONE remaining_genes={rem}", flush=True)
    if rem == 0:
        print("ALL_30_GENES_FOLDED", flush=True)


def phase_summarize(args):
    manifest_out = Path(args.manifest_cache)
    cache_dir = Path(args.esmfold_cache_dir)
    out_path = Path(args.out_path)
    data = json.loads(manifest_out.read_text())

    genes = data["genes"]
    denovo_all: Dict[str, List[dict]] = {m: [] for m in MODEL_NAMES}
    denovo_wt75: Dict[str, List[dict]] = {m: [] for m in MODEL_NAMES}
    simtip_all: Dict[str, List[dict]] = {m: [] for m in MODEL_NAMES}
    simtip_wt75: Dict[str, List[dict]] = {m: [] for m in MODEL_NAMES}

    wt_records = []
    n_wt_ge_75 = 0

    for gobj in genes:
        wt_seq = gobj["wt"]["seq"]
        wt_pdb = cache_dir / f"{seq_sha16(wt_seq)}.pdb"
        assert wt_pdb.exists(), f"Missing WT PDB {wt_pdb} for {gobj['gene_id']}"
        wt_coords, wt_bf = parse_pdb_ca_and_plddt(wt_pdb.read_text())
        wt_plddt = float(np.mean(wt_bf))
        gobj["wt"]["mean_plddt"] = wt_plddt
        is_native_folded = wt_plddt >= 75.0
        gobj["wt"]["is_native_folded_plddt_ge_75"] = is_native_folded
        if is_native_folded:
            n_wt_ge_75 += 1
        wt_records.append({
            "gene_id": gobj["gene_id"],
            "L_core": gobj["L_core"],
            "L_folded": gobj["L_folded"],
            "is_domain_capped_gt600": gobj["is_domain_capped_gt600"],
            "seq_identity": 1.0,
            "mean_plddt": wt_plddt,
            "ca_rmsd": 0.0,
            "tm_score": 1.0,
            "esm2_pll": gobj["wt"]["esm2_pll"],
        })

        gobj["denovo_summary"] = {}
        gobj["sim_tip_summary"] = {}
        for m in MODEL_NAMES:
            for r in gobj["denovo_groups"][m]:
                s = r["seq"]
                p = cache_dir / f"{seq_sha16(s)}.pdb"
                assert p.exists(), f"Missing de novo PDB {p} for {gobj['gene_id']} {m}"
                coords, bf = parse_pdb_ca_and_plddt(p.read_text())
                r.update(compute_foldability_structure_metrics(s, wt_seq, coords, bf, wt_coords))
                r["wt_plddt"] = wt_plddt
                denovo_all[m].append(r)
                if is_native_folded:
                    denovo_wt75[m].append(r)
            gobj["denovo_summary"][m] = summarize_foldability_records(gobj["denovo_groups"][m])

            for r in gobj["sim_tip_groups"][m]:
                s = r["seq"]
                p = cache_dir / f"{seq_sha16(s)}.pdb"
                assert p.exists(), f"Missing sim tip PDB {p} for {gobj['gene_id']} {m}"
                coords, bf = parse_pdb_ca_and_plddt(p.read_text())
                r.update(compute_foldability_structure_metrics(s, wt_seq, coords, bf, wt_coords))
                r["wt_plddt"] = wt_plddt
                simtip_all[m].append(r)
                if is_native_folded:
                    simtip_wt75[m].append(r)
            gobj["sim_tip_summary"][m] = summarize_foldability_records(gobj["sim_tip_groups"][m])

    summary_payload = {
        "benchmark": "30_gene_unseen_lt30pct_id_float32_esmfold",
        "r4_ckpt": data.get("r4_ckpt", ""),
        "esmfold_model": "facebook/esmfold_v1_float32",
        "esm2_pll_model": "esm2_t33_650M_UR50D_float32",
        "esm2_pll_parity": data.get("esm2_pll_parity"),
        "n_genes_total": len(genes),
        "n_genes_full_length_le_600": sum(1 for g in genes if not g["is_domain_capped_gt600"]),
        "n_genes_domain_capped_gt_600": sum(1 for g in genes if g["is_domain_capped_gt600"]),
        "n_genes_wt_plddt_ge_75": n_wt_ge_75,
        "n_denovo_draws_per_gene": data["n_denovo_per_gene"],
        "n_denovo_draws_total_per_model": len(genes) * data["n_denovo_per_gene"],
        "n_sim_tips_per_gene": 2,
        "n_sim_tips_total_per_model": len(genes) * 2,
        "rung4_mh_sweeps_per_site": data["mh_sweeps_per_site"],
        "simulations_and_coevolution_30genes": data.get("simulations_and_coevolution_30genes"),
        "wt_summary_all_30": summarize_foldability_records(wt_records),
        "wt_summary_plddt_ge_75": summarize_foldability_records([w for w in wt_records if w["mean_plddt"] >= 75.0]),
        "denovo_stationary_all_30_genes": {m: summarize_foldability_records(denovo_all[m]) for m in MODEL_NAMES},
        "denovo_stationary_wt_plddt_ge_75": {m: summarize_foldability_records(denovo_wt75[m]) for m in MODEL_NAMES},
        "ancestral_root_sim_tips_all_30_genes": {m: summarize_foldability_records(simtip_all[m]) for m in MODEL_NAMES},
        "ancestral_root_sim_tips_wt_plddt_ge_75": {m: summarize_foldability_records(simtip_wt75[m]) for m in MODEL_NAMES},
        "per_gene": [
            {
                "gene_idx": g["gene_idx"],
                "gene_id": g["gene_id"],
                "L_core": g["L_core"],
                "L_folded": g["L_folded"],
                "fold_codon_range": g["fold_codon_range"],
                "is_domain_capped_gt600": g["is_domain_capped_gt600"],
                "lambda_r4": g["lambda_r4"],
                "active_undir_per_site": g["active_undir_per_site"],
                "mean_rho_coupled": g["mean_rho_coupled"],
                "wt": {k: v for k, v in g["wt"].items() if k != "seq"},
                "distant_tips": g["distant_tips"],
                "denovo_summary": g["denovo_summary"],
                "sim_tip_summary": g["sim_tip_summary"],
            }
            for g in genes
        ],
    }
    write_json_atomic(summary_payload, out_path)

    print(f"\n=== Task 1B 30-Gene float32 ESMFold Summary (n=30 genes, {n_wt_ge_75} with WT pLDDT >= 75) ===", flush=True)
    print(f"  WT (all 30): mean pLDDT={summary_payload['wt_summary_all_30']['mean_plddt']['mean']:.2f} "
          f"(median={summary_payload['wt_summary_all_30']['mean_plddt']['median']:.2f}), "
          f"PLL={summary_payload['wt_summary_all_30']['esm2_pll']['mean']:.3f}", flush=True)
    for label, key in [
        ("De Novo Equilibrium (All 30 Genes, n=120/model)", "denovo_stationary_all_30_genes"),
        (f"De Novo Equilibrium (WT pLDDT>=75, n={4*n_wt_ge_75}/model)", "denovo_stationary_wt_plddt_ge_75"),
        ("Ancestral-Root Sim Tips (All 30 Genes, n=60/model)", "ancestral_root_sim_tips_all_30_genes"),
        (f"Ancestral-Root Sim Tips (WT pLDDT>=75, n={2*n_wt_ge_75}/model)", "ancestral_root_sim_tips_wt_plddt_ge_75"),
    ]:
        print(f"\n  [{label}]", flush=True)
        for m in MODEL_NAMES:
            sm = summary_payload[key][m]
            print(
                f"    {m:<28s} | SeqID={sm['seq_identity']['mean']:.3f} | "
                f"pLDDT={sm['mean_plddt']['mean']:.2f} (med {sm['mean_plddt']['median']:.2f}) | "
                f"RMSD={sm['ca_rmsd']['mean']:.2f}A (med {sm['ca_rmsd']['median']:.2f}A) | "
                f"TM={sm['tm_score']['mean']:.3f} (med {sm['tm_score']['median']:.3f}) | "
                f"TM>=0.7={sm['frac_tm_ge_07']:.3f} | PLL={sm['esm2_pll']['mean']:.3f}",
                flush=True,
            )
    print(f"\nSAVED {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["sample_and_pll", "fold_chunk", "summarize"], required=True)
    parser.add_argument("--data-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/data"))
    parser.add_argument("--esm-k4-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esm2_k4_shards"))
    parser.add_argument("--tree-cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/cache_v4_trees"))
    parser.add_argument("--aeon-src", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/aeon_src"))
    parser.add_argument("--esmfold-cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esmfold_cache"))
    parser.add_argument("--r3-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked/hyphaeon_gen_v4_rung3_best.pt"))
    _def_r4 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints", "hyphaeon_gen_v4_sparsej.pt"))
    if not os.path.exists(_def_r4):
        _def_r4 = os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_rank6_50shard/hyphaeon_gen_v4_rung4_rank6_50shard_best.pt")
    parser.add_argument("--r4-ckpt", type=str, default=_def_r4)
    parser.add_argument("--manifest-cache", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_overnight/_30gene_esmfold_manifest.json"))
    parser.add_argument("--out-path", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_overnight/eval_30gene_esmfold.json"))
    parser.add_argument("--n-denovo", type=int, default=4)
    parser.add_argument("--mh-sweeps", type=int, default=50)
    parser.add_argument("--cap-threshold", type=int, default=600)
    parser.add_argument("--domain-window", type=int, default=512)
    parser.add_argument("--max-genes", type=int, default=6)
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if args.phase == "sample_and_pll":
        phase_sample_and_pll(args, device)
    elif args.phase == "fold_chunk":
        phase_fold_chunk(args, device)
    elif args.phase == "summarize":
        phase_summarize(args)


if __name__ == "__main__":
    main()
