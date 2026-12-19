#!/usr/bin/env python3
"""Production 50-Shard Benchmark Suite (Part A):
Unseen TOGA Validation (`val_shard_002.npz`), 100-Gene Test Panel (`78` `<30%`-ID Clusters),
and Mechanistic Case Studies (`TPK1`, `FOXP3`, `HIV-1 RT`).

Evaluates head-to-head `Rank-6 (50-shard)` vs `Rank-4 (50-shard)` across:
  1. Unseen TOGA Validation (`val_shard_002.npz`, 256 mammalian genes completely unseen by teacher calibration,
     plus `val_shard_001.npz` cross-check): LCO path-integral Delta LogL/site, ESS, turnover ratio,
     invariant-site rho_i preservation, and Bucket-1b conserved 3D contact recall.
  2. 100-Gene Test Panel (`78` `<30%`-ID clusters):
     - Static-Medoid R4 (`1p` Tree LogL & Delta BIC vs Rung 3) & Attenuation-Only R4 (`rho_i * w_i`)
     - 64-bridge Hobolth-Stone sister-cherry Delta LogL (`Total`, `Static-Medoid`, `Dynamic`) with 78-cluster
       5,000-rep bootstrap 95% CIs
     - Non-sign-flipped within-cherry `W_cherry` + partner-permuted null with 78-cluster 5,000-rep bootstrap CIs
     - Bucket-1b conserved 3D contact recall, 61^L detailed balance audit (<1e-12), and MPS single-pass latency.
  3. Mechanistic Case Studies (`TPK1` 16 disjoint sisters, `FOXP3` 20 disjoint sisters + 45 ClinVar,
     `HIV-1 RT` N=476 L=335 226 longitudinal patient cherries + PDB 1RTD contact precision +
     `Q151M`/`TAM-1`/`Y181C+E233D` epistatic complexes).

Outputs three strict RFC-8259 JSON files (`allow_nan=False`) into `--out-dir`.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import json
import math
import multiprocessing as mp
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import spearmanr, ttest_1samp, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

THIS_DIR = Path(__file__).resolve().parent
TOGA_ROOT = THIS_DIR.parent
PROJECT_ROOT = TOGA_ROOT.parent

sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR / "local_hyphaeon_repo" / "src"))
for _cand in (
    TOGA_ROOT / "v4_overnight" / "m3",
    TOGA_ROOT / "v4_overnight" / "m2",
    TOGA_ROOT / "v4_overnight",
    TOGA_ROOT / "v4",
    TOGA_ROOT / "aeon_src",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import run_100gene_phylo_baselines_m2 as m2_base  # noqa: E402
from hyphaeon_gen.aeon_backbone import PhyloAxialTransformer  # noqa: E402
from hyphaeon_gen.inference import (  # noqa: E402
    compile_tree_node_to_level_tree,
    parse_newick,
    prepare_alignment_bundle,
    score_mutation_specs,
)
from hyphaeon_gen.primitives import (  # noqa: E402
    AA_ORDER,
    AA_TO_IDX,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    MIN_REL_LOG_FITNESS,
    HyphAeonGenV4Rung3,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    select_k_dispersed_medoids,
)
from hyphaeon_gen.sparsej import SparseJRung4Head  # noqa: E402
from m3_train_rung4_sparsej import eval_path_integral_sparsej_gene  # noqa: E402
from m3_v4_step2b_train_rung4 import sample_gene_bridges_v4_cpu  # noqa: E402
from rank6_distill_primitives import (  # noqa: E402
    SparseJRung4Rank6Head,
    install_numpy_pickle_shim,
    tighten_candidate_graph,
)
from train_rung4_rank6_distill import (  # noqa: E402
    eval_path_integral_rank6_gene,
    prune_record_graph_inplace,
)

# Canonical Stanford HIVdb DRMs in HIV-1 RT 1..335 (matching run_hiv1_rt_deep_catalog.py)
STANFORD_HIVDB_DRMS = [
    (39, "T", "A", "NRTI_acc"),
    (41, "M", "L", "NRTI_TAM1"),
    (43, "K", "E", "NRTI_acc"),
    (44, "E", "D", "NRTI_acc"),
    (62, "A", "V", "NRTI_Q151M"),
    (65, "K", "R", "NRTI_major"),
    (67, "D", "N", "NRTI_TAM2"),
    (69, "T", "D", "NRTI_major"),
    (70, "K", "R", "NRTI_TAM2"),
    (74, "L", "V", "NRTI_major"),
    (75, "V", "I", "NRTI_Q151M"),
    (77, "F", "L", "NRTI_Q151M"),
    (115, "Y", "F", "NRTI_major"),
    (116, "F", "Y", "NRTI_Q151M"),
    (118, "V", "I", "NRTI_acc"),
    (151, "Q", "M", "NRTI_Q151M"),
    (184, "M", "V", "NRTI_major"),
    (210, "L", "W", "NRTI_TAM1"),
    (215, "T", "Y", "NRTI_TAM1"),
    (215, "T", "F", "NRTI_TAM2"),
    (219, "K", "Q", "NRTI_TAM2"),
    (98, "A", "G", "NNRTI_acc"),
    (100, "L", "I", "NNRTI_major"),
    (101, "K", "E", "NNRTI_major"),
    (103, "K", "N", "NNRTI_major"),
    (106, "V", "A", "NNRTI_major"),
    (108, "V", "I", "NNRTI_acc"),
    (138, "E", "A", "NNRTI_major"),
    (179, "V", "D", "NNRTI_acc"),
    (181, "Y", "C", "NNRTI_major"),
    (188, "Y", "L", "NNRTI_major"),
    (190, "G", "A", "NNRTI_major"),
    (225, "P", "H", "NNRTI_major"),
    (227, "F", "L", "NNRTI_major"),
    (230, "M", "L", "NNRTI_major"),
    (238, "K", "T", "NNRTI_acc"),
]


def sanitize_for_strict_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float encountered before JSON serialization: {fv!r}")
        return fv
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def dump_strict_json(payload: Any, out_path: Path) -> None:
    clean = sanitize_for_strict_json(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.parent / f".tmp_{os.getpid()}_{out_path.name}"
    tmp_p.write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_p, out_path)


def build_models_and_manifest(
    rank4_ckpt_path: Path,
    rank6_ckpt_path: Path,
    device: torch.device,
) -> Tuple[HyphAeonGenV4Rung3, SparseJRung4Head, SparseJRung4Rank6Head, dict, dict, dict, float, dict]:
    install_numpy_pickle_shim()
    c4 = torch.load(rank4_ckpt_path, map_location="cpu", weights_only=False)
    c6 = torch.load(rank6_ckpt_path, map_location="cpu", weights_only=False)

    cfg = c6.get("cfg", c4["cfg"])
    cal = dict(c6.get("calib", c4["calib"]))
    m_max = float(c6.get("m_max", c4.get("m_max", 15.0)))
    r4_cfg = c4["r4_cfg"]
    r6_cfg = c6["r4_cfg"]

    aeon = PhyloAxialTransformer(
        num_tokens=cfg["num_tokens"],
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        window_size=cfg["window_size"],
        max_species=cfg["max_species"],
        dropout=0.0,
        max_k=cfg["max_k"],
        num_thresholds=cfg["num_thresholds"],
    )
    for p in aeon.parameters():
        p.requires_grad_(False)
    for layer in aeon.row_layers[3:]:
        for p in layer.parameters():
            p.requires_grad_(True)
    for norm in aeon.row_norms[3:]:
        for p in norm.parameters():
            p.requires_grad_(True)

    r3_model = HyphAeonGenV4Rung3(
        aeon,
        beta_0=cal["beta_0"],
        c_tree=cal["c_tree"],
        kappa_0=cal["kappa_0"],
        delta_2h=cal["delta_2h"],
        delta_3h=cal["delta_3h"],
        m_max=m_max,
    )
    r3_sd = c6.get("r3_state_dict", c4["r3_state_dict"])
    r3_model.load_state_dict(r3_sd, strict=True)

    r4_head_4 = SparseJRung4Head(
        in_dim=int(r4_cfg["in_dim"]),
        node_dim=int(r4_cfg.get("node_dim", 64)),
        edge_feat_dim=int(r4_cfg.get("edge_feat_dim", 6)),
        rank=int(r4_cfg.get("rank", 4)),
        init_gate_bias=float(r4_cfg.get("init_gate_bias", 0.25)),
        rho_hidden=int(r4_cfg.get("rho_hidden", 32)),
        rho_min=float(r4_cfg.get("rho_min", 0.55)),
        rho_max=float(r4_cfg.get("rho_max", 1.05)),
    )
    r4_head_4.load_state_dict(c4["r4_state_dict"], strict=True)

    r4_head_6 = SparseJRung4Rank6Head(
        in_dim=int(r6_cfg["in_dim"]),
        node_dim=int(r6_cfg.get("node_dim", 64)),
        edge_feat_dim=int(r6_cfg.get("edge_feat_dim", 6)),
        rank=int(r6_cfg.get("rank", 6)),
        init_gate_bias=float(r6_cfg.get("init_gate_bias", 0.25)),
        rho_hidden=int(r6_cfg.get("rho_hidden", 32)),
        rho_min=float(r6_cfg.get("rho_min", 0.55)),
        rho_max=float(r6_cfg.get("rho_max", 1.05)),
    )
    r4_head_6.load_state_dict(c6["r4_state_dict"], strict=True)

    # Exact parameter & architecture manifest for Rank-6 vs Rank-4
    n_r3_stored = sum(p.numel() for p in r3_model.parameters())
    n_r3_train = sum(p.numel() for p in r3_model.parameters() if p.requires_grad)
    n_r4_epi = sum(p.numel() for p in r4_head_4.epi_head.parameters())
    n_r4_rho = sum(p.numel() for p in r4_head_4.rho_head.parameters())
    n_r6_epi = sum(p.numel() for p in r4_head_6.epi_head.parameters())
    n_r6_rho = sum(p.numel() for p in r4_head_6.rho_head.parameters())

    arch_manifest = {
        "rank4_50shard": {
            "r4_epi_head_params": n_r4_epi,
            "r4_rho_head_params": n_r4_rho,
            "r4_total_params": n_r4_epi + n_r4_rho,
            "total_stored_parameter_slots": n_r3_stored + n_r4_epi + n_r4_rho,
            "total_active_trained_parameters": n_r3_train + n_r4_epi + n_r4_rho,
        },
        "rank6_50shard": {
            "r4_epi_head_params": n_r6_epi,
            "r4_rho_head_params": n_r6_rho,
            "r4_total_params": n_r6_epi + n_r6_rho,
            "total_stored_parameter_slots": n_r3_stored + n_r6_epi + n_r6_rho,
            "total_active_trained_parameters": n_r3_train + n_r6_epi + n_r6_rho,
            "delta_params_over_rank4": (n_r6_epi + n_r6_rho) - (n_r4_epi + n_r4_rho),
        },
    }

    r3_model = r3_model.eval().to(device)
    r4_head_4 = r4_head_4.eval().to(device)
    r4_head_6 = r4_head_6.eval().to(device)
    return r3_model, r4_head_4, r4_head_6, cal, r4_cfg, r6_cfg, m_max, arch_manifest


@torch.no_grad()
def eval_unseen_toga_val_shard(
    r4_rank4: SparseJRung4Head,
    r4_rank6: SparseJRung4Rank6Head,
    val_shard_pt: Path,
    device: torch.device,
    m_max: float = 15.0,
    M_val: int = 8,
    G_val: int = 8,
) -> dict:
    recs = torch.load(val_shard_pt, map_location="cpu", weights_only=False)
    for r in recs:
        prune_record_graph_inplace(r, k_esm_lr=6, k_coevo_lr=4, coevo_z_min=2.0)

    codon_to_aa_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)
    rng_np = np.random.default_rng(2026)

    stats = {
        k: {
            "tot_d": 0.0,
            "tot_v": 0,
            "gene_deltas": [],
            "ess": [],
            "turn": [],
            "b1b_005": [],
            "b1b_000": [],
            "act_u": [],
            "cand_u": [],
            "cand_zero": [],
            "orig_sp": [],
            "rho_all": [],
            "rho_coup": [],
            "rho_inv": [],
            "max_sym": 0.0,
        }
        for k in ("rank4_50shard", "rank6_50shard")
    }

    for i, rec in enumerate(recs):
        L = max(int(rec["L_core"]), 1)
        br = sample_gene_bridges_v4_cpu(rec, M=M_val, rng=rng_np)
        rng_t4 = torch.Generator(device=device).manual_seed(5000 + i)
        rng_t6 = torch.Generator(device=device).manual_seed(5000 + i)

        o4 = eval_path_integral_sparsej_gene(
            r4_rank4, rec, br, codon_to_aa_t, G=G_val, chunk_cherries=8, device=device, m_max=m_max, rng_torch=rng_t4
        )
        o6 = eval_path_integral_rank6_gene(
            r4_rank6, rec, br, codon_to_aa_t, G=G_val, chunk_cherries=8, device=device, m_max=m_max, rng_torch=rng_t6
        )

        es = rec["edge_src"].to(device).long()
        ed = rec["edge_dst"].to(device).long()
        ef = rec["edge_feat"].to(device).float()
        pi_s = rec["pi_site"].to(device).float()
        pi_s = pi_s / torch.clamp(pi_s.sum(dim=-1, keepdim=True), min=1e-12)
        pur = (pi_s * pi_s).sum(dim=-1)
        inv_sites = pur >= 0.90
        b1b_mask = (es < ed) & (ef[:, 0] >= 0.50) & ((pur[es] * pur[ed]) >= 0.70)
        n_cand_u = int(rec.get("n_cand_undir", es.numel() // 2))
        n_orig_u = max(int(rec.get("n_orig_undir", n_cand_u)), 1)

        for key, out in (("rank4_50shard", o4), ("rank6_50shard", o6)):
            s = stats[key]
            lw = out["log_w"]
            dc = torch.logsumexp(lw, dim=-1) - math.log(M_val)
            d_gene = float(dc.sum().item())
            s["tot_d"] += d_gene
            s["tot_v"] += int(rec["n_valid"])
            s["gene_deltas"].append(d_gene / max(int(rec["n_valid"]), 1))
            wn = torch.softmax(lw, dim=-1)
            ess_c = 1.0 / torch.clamp((wn ** 2).sum(dim=-1), min=1e-12)
            s["ess"].extend(ess_c.cpu().tolist())
            s["turn"].append(float(out["turnover_ratio"].item()))
            fv = out["fro_vec"]
            n_act_u = 0.5 * float((fv > 0.0).sum().item())
            s["act_u"].append(n_act_u / float(L))
            s["cand_u"].append(n_cand_u / float(L))
            s["cand_zero"].append(float((fv == 0.0).float().mean().item()) if fv.numel() > 0 else 1.0)
            s["orig_sp"].append(1.0 - (n_act_u / float(n_orig_u)))
            s["rho_all"].append(float(out["rho_i"].mean().item()))
            deg_v = out["deg_active_i"]
            if bool((deg_v > 0).any()):
                s["rho_coup"].append(float(out["rho_i"][deg_v > 0].mean().item()))
            if bool(inv_sites.any()):
                s["rho_inv"].append(float(out["rho_i"][inv_sites].mean().item()))
            if bool(b1b_mask.any()):
                s["b1b_005"].append(float((fv[b1b_mask] > 0.05).float().mean().item()))
                s["b1b_000"].append(float((fv[b1b_mask] > 0.0).float().mean().item()))
            if out["alpha_e"].numel() > 0:
                s["max_sym"] = max(
                    s["max_sym"],
                    float((out["alpha_e"] - out["alpha_e"][out["edge_rev"]]).abs().max().item()),
                )

    res: Dict[str, Any] = {"shard_file": val_shard_pt.name, "n_genes": len(recs), "M_val": M_val, "G_val": G_val}
    for key in ("rank4_50shard", "rank6_50shard"):
        s = stats[key]
        gd = np.array(s["gene_deltas"], dtype=np.float64)
        res[key] = {
            "val_lco_pi_delta_vs_r3_per_site": round(s["tot_d"] / max(s["tot_v"], 1), 6),
            "val_lco_pi_delta_vs_r3_total_nats": round(s["tot_d"], 3),
            "gene_win_rate_over_r3": round(float(np.mean(gd > 0.0)), 4),
            "n_genes_positive_over_r3": int(np.sum(gd > 0.0)),
            "val_mean_ESS": round(float(np.mean(s["ess"])), 4),
            "val_median_ESS": round(float(np.median(s["ess"])), 4),
            "mean_turnover_ratio": round(float(np.mean(s["turn"])), 5),
            "bucket1b_conserved_contact_active_frac_gt0p05": round(float(np.mean(s["b1b_005"])), 5) if s["b1b_005"] else 0.0,
            "bucket1b_conserved_contact_nonzero_frac": round(float(np.mean(s["b1b_000"])), 5) if s["b1b_000"] else 0.0,
            "cand_undir_edges_per_site": round(float(np.mean(s["cand_u"])), 4),
            "active_undir_edges_per_site": round(float(np.mean(s["act_u"])), 4),
            "cand_zero_edge_frac": round(float(np.mean(s["cand_zero"])), 4),
            "overall_sparsity_vs_v4_orig": round(float(np.mean(s["orig_sp"])), 4),
            "mean_rho_all": round(float(np.mean(s["rho_all"])), 5),
            "mean_rho_coupled": round(float(np.mean(s["rho_coup"])), 5) if s["rho_coup"] else 1.0,
            "mean_rho_on_invariant_sites": round(float(np.mean(s["rho_inv"])), 5) if s["rho_inv"] else 1.0,
            "max_alpha_sym_err": float(s["max_sym"]),
        }
    return res


def verify_61L_detailed_balance(
    w_unary: np.ndarray,
    alpha_r3: np.ndarray,
    omega_r3: np.ndarray,
    nbrs: List[List[Tuple[int, np.ndarray]]],
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    m_max: float,
    seed: int = 2028,
    n_moves: int = 40,
) -> float:
    L = w_unary.shape[0]
    log_pi_cf = np.log(np.maximum(pi_cf, 1e-300))
    rng = np.random.default_rng(seed)

    def full_E(c_seq: np.ndarray) -> float:
        aa = CODON_TO_AA_NP[c_seq]
        e = float(np.sum(w_unary[np.arange(L), aa]))
        for ii in range(L):
            ai = int(aa[ii])
            for jj, Jm in nbrs[ii]:
                e += 0.5 * float(Jm[ai, int(aa[jj])])
        return e

    nsyn_targets = [np.nonzero(Q_nsyn[c] > 0.0)[0] for c in range(61)]
    c_seq = rng.integers(0, 61, size=L)
    e_cur = full_E(c_seq)
    max_err = 0.0
    for _ in range(n_moves):
        pos = int(rng.integers(0, L))
        co = int(c_seq[pos])
        cn = int(rng.choice(nsyn_targets[co]))
        c_alt = c_seq.copy()
        c_alt[pos] = cn
        e_new = full_E(c_alt)
        de = e_new - e_cur
        qf = alpha_r3[pos] * omega_r3[pos] * Q_nsyn[co, cn] * float(phi_cap_np(de, m_max=m_max))
        qb = alpha_r3[pos] * omega_r3[pos] * Q_nsyn[cn, co] * float(phi_cap_np(-de, m_max=m_max))
        err = abs(
            (float(np.sum(log_pi_cf[c_seq])) + e_cur + math.log(max(qf, 1e-300)))
            - (float(np.sum(log_pi_cf[c_alt])) + e_new + math.log(max(qb, 1e-300)))
        )
        max_err = max(max_err, err)
        c_seq = c_alt
        e_cur = e_new
    return max_err


@torch.no_grad()
def infer_dual_rank4_rank6_gene(
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    f_esm: np.ndarray,
    sigma_esm: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_rev: np.ndarray,
    edge_feat: np.ndarray,
    r3_model: HyphAeonGenV4Rung3,
    r4_head_4: SparseJRung4Head,
    r4_head_6: SparseJRung4Rank6Head,
    cal: dict,
    r6_cfg: dict,
    m_max: float,
    device: torch.device,
    ref_idx: int = 0,
) -> dict:
    """Infer shared Rung 3 + BOTH Rank-4 and Rank-6 Rung 4 landscapes in one clean pass, timing each component."""
    cod = enc_codons.astype(np.int64)
    aas = enc_aas.astype(np.int64)
    dmat = dist_mat.astype(np.float64)
    L, N = cod.shape

    es_p, ed_p, er_p, ef_p, n_orig_u, n_cand_u = tighten_candidate_graph(
        L,
        edge_src,
        edge_dst,
        edge_rev,
        edge_feat,
        k_esm_lr=int(r6_cfg.get("k_esm_lr", 6)),
        k_coevo_lr=int(r6_cfg.get("k_coevo_lr", 4)),
        coevo_z_min=float(r6_cfg.get("coevo_z_min", 2.0)),
    )

    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    log_pi_aa = np.log(np.maximum(pi_aa, 1e-12))
    _, Q_syn, Q_nsyn, qmut_db = build_multihit_qmut(
        pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    assert qmut_db < 1e-13

    if device.type == "mps":
        torch.mps.synchronize()
    t_r3_0 = time.perf_counter()
    enc = r3_model.encode_clade(
        cod,
        aas,
        dmat,
        torch.from_numpy(f_esm.astype(np.float32)),
        torch.from_numpy(sigma_esm.astype(np.float32)),
        torch.from_numpy(log_pi_aa.astype(np.float32)),
    )
    pi_site_t = compute_equilibrium_aa_marginal_torch(
        enc["w_site"], torch.from_numpy(pi_cf.astype(np.float32)).to(device), r3_model.codon_to_aa
    )
    if device.type == "mps":
        torch.mps.synchronize()
    r3_ms = (time.perf_counter() - t_r3_0) * 1000.0

    src_t = torch.from_numpy(es_p.astype(np.int64)).to(device)
    dst_t = torch.from_numpy(ed_p.astype(np.int64)).to(device)
    ef_t = torch.from_numpy(ef_p.astype(np.float32)).to(device)

    t4_0 = time.perf_counter()
    h4 = r4_head_4(enc["site_feat"], src_t, dst_t, ef_t, pi_site=pi_site_t)
    if device.type == "mps":
        torch.mps.synchronize()
    h4_ms = (time.perf_counter() - t4_0) * 1000.0

    t6_0 = time.perf_counter()
    h6 = r4_head_6(enc["site_feat"], src_t, dst_t, ef_t, pi_site=pi_site_t, w_site=enc["w_site"])
    if device.type == "mps":
        torch.mps.synchronize()
    h6_ms = (time.perf_counter() - t6_0) * 1000.0

    w_esm = enc["w_esm"].cpu().numpy().astype(np.float64)
    w_r2a = float(cal["beta_0"]) * w_esm
    w_r3 = enc["w_site"].cpu().numpy().astype(np.float64)
    alpha_r3 = enc["alpha_site"].cpu().numpy().astype(np.float64)
    omega_r3 = enc["omega_e"].cpu().numpy().astype(np.float64)
    pi_site_np = pi_site_t.cpu().numpy().astype(np.float64)
    pur_np = np.sum(pi_site_np * pi_site_np, axis=-1)

    med_idxs = select_k_dispersed_medoids(dmat, cod, k=min(4, N))
    ref_raw_aa = aas[:, ref_idx].copy()
    med0_aa = aas[:, med_idxs[0]].copy()
    if np.any(med0_aa >= 20):
        med0_aa[med0_aa >= 20] = np.argmax(pi_site_np[med0_aa >= 20], axis=-1)
    ref_complete_aa = np.where(ref_raw_aa < 20, ref_raw_aa, med0_aa)

    def unpack_head(hout: dict) -> dict:
        al = hout["alpha_e"].cpu().numpy().astype(np.float64)
        uf = hout["u_fac"].cpu().numpy().astype(np.float64)
        rh = hout["rho_i"].cpu().numpy().astype(np.float64)
        deg_act = hout["deg_active_i"].cpu().numpy().astype(np.float64)
        w_u = rh[:, None] * w_r3

        nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
        pair_map: Dict[Tuple[int, int], np.ndarray] = {}
        edge_meta_map: Dict[Tuple[int, int], np.ndarray] = {}
        all_cand_meta_map: Dict[Tuple[int, int], np.ndarray] = {}
        seen = set()
        n_act_u = 0
        j_fros_all, j_fros_act = [], []
        b1b_005, b1b_000 = [], []
        max_sym_err = 0.0

        for ef_i in range(len(es_p)):
            eb_i = int(er_p[ef_i])
            if (ef_i, eb_i) in seen or (eb_i, ef_i) in seen:
                continue
            seen.add((ef_i, eb_i))
            a, b = int(es_p[ef_i]), int(ed_p[ef_i])
            u0, v0 = (a, b) if a < b else (b, a)
            ef_uv = ef_p[ef_i].copy() if a < b else ef_p[eb_i].copy()
            all_cand_meta_map[(u0, v0)] = ef_uv

            J_ab = np.einsum("r,ra,rb->ab", al[ef_i], uf[a], uf[b])
            J_ba = np.einsum("r,rb,ra->ba", al[eb_i], uf[b], uf[a])
            max_sym_err = max(max_sym_err, float(np.max(np.abs(J_ab - J_ba.T))))
            J_sym = 0.5 * (J_ab + J_ba.T)
            fro = float(np.linalg.norm(J_sym))
            j_fros_all.append(fro)

            if float(ef_uv[0]) >= 0.50 and float(pur_np[u0] * pur_np[v0]) >= 0.70:
                b1b_005.append(1.0 if fro > 0.05 else 0.0)
                b1b_000.append(1.0 if fro > 0.0 else 0.0)

            if fro > 0.0:
                n_act_u += 1
                j_fros_act.append(fro)
                nbrs[a].append((b, J_sym))
                nbrs[b].append((a, J_sym.T))
                pair_map[(a, b)] = J_sym
                pair_map[(b, a)] = J_sym.T
                edge_meta_map[(u0, v0)] = ef_uv

        ctx_med_bar = np.zeros((L, 20), dtype=np.float64)
        for m_idx in med_idxs:
            m_aa = aas[:, m_idx].copy()
            if np.any(m_aa >= 20):
                m_aa[m_aa >= 20] = np.argmax(pi_site_np[m_aa >= 20], axis=-1)
            for ii in range(L):
                for jj, Jm in nbrs[ii]:
                    ctx_med_bar[ii] += Jm[:, int(m_aa[jj])] / float(len(med_idxs))
        w_eff_medoid = w_u + ctx_med_bar

        ctx_ref = np.zeros((L, 20), dtype=np.float64)
        for ii in range(L):
            for jj, Jm in nbrs[ii]:
                if ref_raw_aa[jj] < 20:
                    ctx_ref[ii] += Jm[:, int(ref_raw_aa[jj])]
        w_loc_ref_raw = w_u + ctx_ref

        ctx_ref_comp = np.zeros((L, 20), dtype=np.float64)
        for ii in range(L):
            for jj, Jm in nbrs[ii]:
                ctx_ref_comp[ii] += Jm[:, int(ref_complete_aa[jj])]
        w_loc_ref_complete = w_u + ctx_ref_comp

        db_err = verify_61L_detailed_balance(w_u, alpha_r3, omega_r3, nbrs, Q_nsyn, pi_cf, m_max)
        inv_m = pur_np >= 0.90

        return {
            "rho_i": rh,
            "w_r4_unary": w_u,
            "w_eff_medoid": w_eff_medoid,
            "w_loc_ref_raw": w_loc_ref_raw,
            "w_loc_ref_complete": w_loc_ref_complete,
            "nbrs": nbrs,
            "pair_map": pair_map,
            "edge_meta_map": edge_meta_map,
            "all_cand_meta_map": all_cand_meta_map,
            "n_orig_undir_edges": n_orig_u,
            "n_cand_undir_edges": n_cand_u,
            "n_active_undir_edges": n_act_u,
            "cand_undir_per_site": n_cand_u / float(max(L, 1)),
            "active_undir_per_site": n_act_u / float(max(L, 1)),
            "cand_zero_frac": 1.0 - (n_act_u / float(max(n_cand_u, 1))),
            "overall_sparsity_vs_v4_orig": 1.0 - (n_act_u / float(max(n_orig_u, 1))),
            "mean_J_fro_all": float(np.mean(j_fros_all)) if j_fros_all else 0.0,
            "mean_J_fro_active": float(np.mean(j_fros_act)) if j_fros_act else 0.0,
            "mean_rho_all": float(np.mean(rh)),
            "mean_rho_coupled": float(np.mean(rh[deg_act > 0])) if np.any(deg_act > 0) else 1.0,
            "mean_rho_invariant": float(np.mean(rh[inv_m])) if np.any(inv_m) else 1.0,
            "bucket1b_recall_gt0p05": float(np.mean(b1b_005)) if b1b_005 else None,
            "bucket1b_recall_gt0p00": float(np.mean(b1b_000)) if b1b_000 else None,
            "n_bucket1b_cand_edges": len(b1b_005),
            "max_sym_err": max_sym_err,
            "db_61L_err": db_err,
        }

    return {
        "L_core": L,
        "pi_pos": pi_pos,
        "pi_cf": pi_cf,
        "pi_aa": pi_aa,
        "Q_syn": Q_syn,
        "Q_nsyn": Q_nsyn,
        "f_esm": f_esm.astype(np.float64),
        "w_esm": w_esm,
        "w_r2a": w_r2a,
        "w_r3": w_r3,
        "alpha_r3": alpha_r3,
        "omega_r3": omega_r3,
        "pi_site": pi_site_np,
        "ref_raw_aa": ref_raw_aa,
        "ref_complete_aa": ref_complete_aa,
        "r3_ms": r3_ms,
        "h4_ms": h4_ms,
        "h6_ms": h6_ms,
        "rank4": unpack_head(h4),
        "rank6": unpack_head(h6),
    }


def eval_hobolth_stone_and_wcherry_on_cherries(
    cod: np.ndarray,
    cherries: Sequence[Tuple[int, int, float]],
    c_r3: float,
    Q3_b: np.ndarray,
    pi3_b: np.ndarray,
    sq3: np.ndarray,
    isq3: np.ndarray,
    ev3: np.ndarray,
    vc3: np.ndarray,
    w0: np.ndarray,
    w_rho: np.ndarray,
    a0: np.ndarray,
    o0: np.ndarray,
    nbrs: List[List[Tuple[int, np.ndarray]]],
    Q_nsyn: np.ndarray,
    m_max: float,
    n_bridges: int,
    hs_seed: int,
    null_seed: int,
) -> dict:
    """Exact 64-bridge Hobolth-Stone coupled path-integral + genuine non-sign-flipped within-cherry W_cherry null."""
    L = cod.shape[0]
    q_nsyn_aa = Q_nsyn @ CODON_TO_AA_ONEHOT
    rng_hs = np.random.default_rng(hs_seed)
    rng_null = np.random.default_rng(null_seed)

    undir_edges: List[Tuple[int, int, np.ndarray]] = []
    for ii in range(L):
        for jj, Jm in nbrs[ii]:
            if ii < jj:
                undir_edges.append((ii, jj, Jm))

    gene_var_tr: List[Tuple[int, int]] = []
    for ti, tj, _ in cherries:
        cx_c, cy_c = cod[:, ti], cod[:, tj]
        for sv in np.nonzero((cx_c < 61) & (cy_c < 61))[0].tolist():
            ax_c, ay_c = int(CODON_TO_AA_NP[cx_c[sv]]), int(CODON_TO_AA_NP[cy_c[sv]])
            if ax_c != ay_c:
                gene_var_tr.append((ax_c, ay_c))

    delta_r4_tot = 0.0
    var_delta_tot = 0.0
    ess_list: List[float] = []
    w_obs_list: List[float] = []
    w_null_list: List[float] = []
    n_two_var = 0
    r4_var_aa_local_lp: List[float] = []
    r4_var_cod_local_lp: List[float] = []

    for ti, tj, d_pat in cherries:
        T = float(c_r3) * float(d_pat)
        cx_all = cod[:, ti]
        cy_all = cod[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = int(valid.size)
        if Lv == 0:
            continue

        cherry_var_sites = [
            sv for sv in valid.tolist() if int(CODON_TO_AA_NP[cx_all[sv]]) != int(CODON_TO_AA_NP[cy_all[sv]])
        ]
        for ii, jj, Jm in undir_edges:
            cxi, cyi, cxj, cyj = int(cx_all[ii]), int(cy_all[ii]), int(cx_all[jj]), int(cy_all[jj])
            if cxi < 61 and cyi < 61 and cxj < 61 and cyj < 61:
                xi, yi = int(CODON_TO_AA_NP[cxi]), int(CODON_TO_AA_NP[cyi])
                xj, yj = int(CODON_TO_AA_NP[cxj]), int(CODON_TO_AA_NP[cyj])
                if xi != yi and xj != yj:
                    w_obs_list.append(0.5 * float(Jm[xi, xj] + Jm[yi, yj] - Jm[xi, yj] - Jm[yi, xj]))
                    other_v = [sv for sv in cherry_var_sites if sv != ii and sv != jj]
                    if other_v:
                        jp = other_v[int(rng_null.integers(0, len(other_v)))]
                        xjp, yjp = int(CODON_TO_AA_NP[cx_all[jp]]), int(CODON_TO_AA_NP[cy_all[jp]])
                    elif gene_var_tr:
                        n_two_var += 1
                        xjp, yjp = gene_var_tr[int(rng_null.integers(0, len(gene_var_tr)))]
                    else:
                        xjp, yjp = xj, yj
                    w_null_list.append(0.5 * float(Jm[xi, xjp] + Jm[yi, yjp] - Jm[xi, yjp] - Jm[yi, xjp]))

        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w0_v = w0[valid]
        watt_v = w_rho[valid]
        ao_v = a0[valid] * o0[valid]
        cx_v = cx_all[valid].astype(np.int64)
        cy_v = cy_all[valid].astype(np.int64)
        ar_Lv = np.arange(Lv)

        exp_tlam = np.exp(T * ev3[valid])
        u_cx = vc3[valid, cx_v, :]
        u_cy = vc3[valid, cy_v, :]
        p_ab_vec = np.maximum(
            isq3[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq3[valid, cy_v],
            1e-300,
        )
        r3_lp_vec = np.log(p_ab_vec)
        caches = [
            m2_base._hobolth_stone_site_cache_f64(Q3_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi]))
            for vi in range(Lv)
        ]

        aa_init = CODON_TO_AA_NP[cx_v]
        w_loc_init = watt_v.copy()
        for ii in range(Lv):
            for jj, Jm in nbr_v[ii]:
                w_loc_init[ii] += Jm[:, int(aa_init[jj])]
        de0 = w_loc_init - w_loc_init[ar_Lv, aa_init][:, None]
        dw00 = w0_v - w0_v[ar_Lv, aa_init][:, None]
        dlam_init = ao_v * np.sum(
            q_nsyn_aa[cx_v] * (phi_cap_np(de0, m_max=m_max) - phi_cap_np(dw00, m_max=m_max)),
            axis=-1,
        )
        lw_mat = np.zeros((n_bridges, Lv), dtype=np.float64)

        for m in range(n_bridges):
            jmps = []
            for vi, ca in enumerate(caches):
                n = int(rng_hs.choice(ca["ns"], p=ca["pn"]))
                if n == 0:
                    continue
                ts = np.sort(rng_hs.uniform(0.0, T, size=n))
                c_prev = ca["cx"]
                for sm in range(1, n):
                    wv = ca["R"][c_prev, :] * ca["u_vecs"][n - sm]
                    ws = float(wv.sum())
                    if ws <= 0.0:
                        wv = ca["R"][c_prev, :].copy()
                        ws = float(wv.sum())
                    c_nxt = int(rng_hs.choice(61, p=wv / ws))
                    if c_nxt != c_prev:
                        jmps.append((float(ts[sm - 1]), vi, c_prev, c_nxt))
                    c_prev = c_nxt
                if ca["cy"] != c_prev:
                    jmps.append((float(ts[n - 1]), vi, c_prev, ca["cy"]))
            jmps.sort(key=lambda z: z[0])

            c_cur = cx_v.copy()
            aa_cur = aa_init.copy()
            w_loc = w_loc_init.copy()
            dlam_vec = dlam_init.copy()
            lw_site = np.zeros(Lv, dtype=np.float64)
            t_prev = 0.0
            for tc, si, co, cn in jmps:
                if tc > t_prev:
                    lw_site -= (tc - t_prev) * dlam_vec
                    t_prev = tc
                ao, an = int(CODON_TO_AA_NP[co]), int(CODON_TO_AA_NP[cn])
                c_cur[si] = cn
                if ao != an:
                    de_j = float(w_loc[si, an] - w_loc[si, ao])
                    dw0_j = float(w0_v[si, an] - w0_v[si, ao])
                    lw_site[si] += float(log_phi_cap_np(de_j, m_max=m_max)) - float(log_phi_cap_np(dw0_j, m_max=m_max))
                    aa_cur[si] = an
                    for jj, Jm in nbr_v[si]:
                        w_loc[jj] += Jm[an, :] - Jm[ao, :]
                    aff = np.array([si] + [jj for jj, _ in nbr_v[si]], dtype=np.int64)
                    aa_aff = aa_cur[aff]
                    de_aff = w_loc[aff] - w_loc[aff, aa_aff][:, None]
                    dw0_aff = w0_v[aff] - w0_v[aff, aa_aff][:, None]
                    dlam_vec[aff] = ao_v[aff] * np.sum(
                        q_nsyn_aa[c_cur[aff]] * (phi_cap_np(de_aff, m_max=m_max) - phi_cap_np(dw0_aff, m_max=m_max)),
                        axis=-1,
                    )
                else:
                    de_si = w_loc[si] - w_loc[si, an]
                    dw0_si = w0_v[si] - w0_v[si, an]
                    dlam_vec[si] = ao_v[si] * float(
                        np.dot(q_nsyn_aa[cn], phi_cap_np(de_si, m_max=m_max) - phi_cap_np(dw0_si, m_max=m_max))
                    )
            if T > t_prev:
                lw_site -= (T - t_prev) * dlam_vec
            lw_mat[m] = lw_site

        lws_tot = lw_mat.sum(axis=1)
        lse = float(scipy_logsumexp(lws_tot))
        d_ch = float(lse - math.log(float(n_bridges)))
        delta_r4_tot += d_ch
        wn = np.exp(lws_tot - lse)
        ess_list.append(float(1.0 / np.sum(wn * wn)))
        var_delta_tot += float(np.sum((wn - (1.0 / float(n_bridges))) ** 2))

        site_marg_delta = scipy_logsumexp(lw_mat, axis=0) - math.log(float(n_bridges))
        r4_site_lp = r3_lp_vec + site_marg_delta
        vc_m = cx_v != cy_v
        va_m = CODON_TO_AA_NP[cx_v] != CODON_TO_AA_NP[cy_v]
        if np.any(vc_m):
            r4_var_cod_local_lp.extend(r4_site_lp[vc_m].tolist())
        if np.any(va_m):
            r4_var_aa_local_lp.extend(r4_site_lp[va_m].tolist())

    return {
        "r4_total_delta_nats": delta_r4_tot,
        "r4_total_delta_se_nats": math.sqrt(max(var_delta_tot, 0.0)),
        "mean_ESS": float(np.mean(ess_list)) if ess_list else float(n_bridges),
        "median_ESS": float(np.median(ess_list)) if ess_list else float(n_bridges),
        "w_obs": w_obs_list,
        "w_null_within_cherry": w_null_list,
        "n_two_var_cherry_events": n_two_var,
        "r4_var_cod_local_lp_mean": float(np.mean(r4_var_cod_local_lp)) if r4_var_cod_local_lp else 0.0,
        "r4_var_aa_local_lp_mean": float(np.mean(r4_var_aa_local_lp)) if r4_var_aa_local_lp else 0.0,
    }


def _test100_dual_worker(job: dict) -> dict:
    bidx = int(job["bundle_idx"])
    gid = str(job["gene_id"])
    cid = int(job["cluster_id"])
    cod = job["enc_codons"].astype(np.int64)
    dmat = job["dist_mat"].astype(np.float64)
    cal = job["cal"]
    m_max = float(job["m_max"])
    lam_r3 = float(job["lam_r3"])
    n_bridges = int(job["n_bridges"])

    L, N = cod.shape
    n_obs = int(np.sum(cod < 61))

    pi_pos, pi_cf, _ = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    _, Qs_full, Qn_full, _ = build_multihit_qmut(
        pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    leaf_liks = m2_base.prepare_nj_leaf_liks_f64(cod)
    cherries = m2_base.extract_sister_cherries_from_nj(ch_map, N, dmat)

    w0 = job["w_r3"].astype(np.float64)
    a0 = job["alpha_r3"].astype(np.float64)
    o0 = job["omega_r3"].astype(np.float64)

    Q3_b, pi3_b, _ = m2_base.build_site_ctmc_batch_f64(Qs_full, Qn_full, pi_cf, w0, a0, o0, m_max=m_max)
    sq3, isq3, ev3, vc3 = m2_base.eigh_site_batch_f64(Q3_b, pi3_b)
    ch_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi3_b, sq3, isq3, ev3, vc3, lam_r3, cod, cherries)

    per_head_out = {}
    for hkey in ("rank4", "rank6"):
        hd = job[hkey]
        w_rho = hd["w_r4_unary"].astype(np.float64)
        w_med = hd["w_eff_medoid"].astype(np.float64)
        nbrs = hd["nbrs"]

        # Static-Medoid R4
        Q_med, pi_med, _ = m2_base.build_site_ctmc_batch_f64(Qs_full, Qn_full, pi_cf, w_med, a0, o0, m_max=m_max)
        sq_m, isq_m, ev_m, vc_m = m2_base.eigh_site_batch_f64(Q_med, pi_med)
        tot_med_at_r3 = float(
            m2_base.felsenstein_heterog_from_eigh_f64(pi_med, sq_m, isq_m, ev_m, vc_m, lam_r3, leaf_liks, tree_spec).sum()
        )
        ch_med_at_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi_med, sq_m, isq_m, ev_m, vc_m, lam_r3, cod, cherries)
        res_lam_med = minimize_scalar(
            lambda lc: -float(
                m2_base.felsenstein_heterog_from_eigh_f64(
                    pi_med, sq_m, isq_m, ev_m, vc_m, math.exp(float(lc)), leaf_liks, tree_spec
                ).sum()
            ),
            bounds=(math.log(0.05), math.log(15.0)),
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 40},
        )
        lam_med = math.exp(float(res_lam_med.x))
        tot_med_mle = float(
            m2_base.felsenstein_heterog_from_eigh_f64(pi_med, sq_m, isq_m, ev_m, vc_m, lam_med, leaf_liks, tree_spec).sum()
        )
        ch_med_mle = m2_base.eval_sister_cherries_site_indep_f64(pi_med, sq_m, isq_m, ev_m, vc_m, lam_med, cod, cherries)

        # Attenuation-Only R4 (rho_i * w_i)
        Q_rho, pi_rho, _ = m2_base.build_site_ctmc_batch_f64(Qs_full, Qn_full, pi_cf, w_rho, a0, o0, m_max=m_max)
        sq_r, isq_r, ev_r, vc_r = m2_base.eigh_site_batch_f64(Q_rho, pi_rho)
        tot_rho_at_r3 = float(
            m2_base.felsenstein_heterog_from_eigh_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, lam_r3, leaf_liks, tree_spec).sum()
        )
        ch_rho_at_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, lam_r3, cod, cherries)
        res_lam_rho = minimize_scalar(
            lambda lc: -float(
                m2_base.felsenstein_heterog_from_eigh_f64(
                    pi_rho, sq_r, isq_r, ev_r, vc_r, math.exp(float(lc)), leaf_liks, tree_spec
                ).sum()
            ),
            bounds=(math.log(0.05), math.log(15.0)),
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 40},
        )
        lam_rho = math.exp(float(res_lam_rho.x))
        tot_rho_mle = float(
            m2_base.felsenstein_heterog_from_eigh_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, lam_rho, leaf_liks, tree_spec).sum()
        )
        ch_rho_mle = m2_base.eval_sister_cherries_site_indep_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, lam_rho, cod, cherries)

        # 64-bridge Hobolth-Stone + non-sign-flipped within-cherry W_cherry
        hs_res = eval_hobolth_stone_and_wcherry_on_cherries(
            cod, cherries, lam_r3, Q3_b, pi3_b, sq3, isq3, ev3, vc3,
            w0, w_rho, a0, o0, nbrs, Qn_full, m_max,
            n_bridges=n_bridges, hs_seed=20270 + bidx, null_seed=70270 + bidx,
        )
        delta_med_ch = float(ch_med_at_r3["cond_ll_total"] - ch_r3["cond_ll_total"])
        delta_rho_ch = float(ch_rho_at_r3["cond_ll_total"] - ch_r3["cond_ll_total"])

        per_head_out[hkey] = {
            "static_medoid_r4": {
                "mle_1param": {
                    **m2_base._info_criteria(tot_med_mle, 1, n_obs, L),
                    "lambda": lam_med,
                    "tree_total_ll": tot_med_mle,
                    "sister_cherry": ch_med_mle,
                },
                "fixed_lam_r3": {
                    **m2_base._info_criteria(tot_med_at_r3, 1, n_obs, L),
                    "lambda": lam_r3,
                    "tree_total_ll": tot_med_at_r3,
                    "sister_cherry": ch_med_at_r3,
                },
            },
            "attenuation_only_r4": {
                "mle_1param": {
                    **m2_base._info_criteria(tot_rho_mle, 1, n_obs, L),
                    "lambda": lam_rho,
                    "tree_total_ll": tot_rho_mle,
                    "sister_cherry": ch_rho_mle,
                },
                "fixed_lam_r3": {
                    **m2_base._info_criteria(tot_rho_at_r3, 1, n_obs, L),
                    "lambda": lam_r3,
                    "tree_total_ll": tot_rho_at_r3,
                    "sister_cherry": ch_rho_at_r3,
                },
            },
            "r4_cherries": {
                "n_cherry_pairs": int(ch_r3["n_pairs"]),
                "n_var_aa_pairs": int(ch_r3["n_var_aa_pairs"]),
                "r4_total_delta_nats": hs_res["r4_total_delta_nats"],
                "static_medoid_delta_nats": delta_med_ch,
                "attenuation_only_delta_nats": delta_rho_ch,
                "dynamic_over_medoid_nats": hs_res["r4_total_delta_nats"] - delta_med_ch,
                "mean_ESS": hs_res["mean_ESS"],
                "w_obs": hs_res["w_obs"],
                "w_null_within_cherry": hs_res["w_null_within_cherry"],
                "n_two_var_cherry_events": hs_res["n_two_var_cherry_events"],
            },
        }

    return {
        "bundle_idx": bidx,
        "gene_id": gid,
        "cluster_id": cid,
        "L_core": L,
        "n_obs": n_obs,
        "r3_cherries": ch_r3,
        "rank4": per_head_out["rank4"],
        "rank6": per_head_out["rank6"],
    }


def cluster_bootstrap_ratio_and_mean(
    cluster_ids_ordered: List[int],
    num_by_cluster: np.ndarray,
    den_by_cluster: np.ndarray,
    n_genes_by_cluster: np.ndarray,
    total_target_genes: int = 100,
    n_boot: int = 5000,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """5,000-replicate whole-cluster bootstrap matching `eval_review_round1_controls.py` bit-for-bit."""
    C = len(cluster_ids_ordered)
    valid_c = den_by_cluster > 0
    per_c_mean = np.where(valid_c, num_by_cluster / np.maximum(den_by_cluster, 1e-30), 0.0)

    obs_pooled = float(np.sum(num_by_cluster) / max(float(np.sum(den_by_cluster)), 1e-30))
    obs_cmean = float(np.mean(per_c_mean[valid_c])) if np.any(valid_c) else 0.0
    obs_total = float(np.sum(num_by_cluster))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, C, size=(n_boot, C))
    num_b = np.sum(num_by_cluster[draws], axis=1)
    den_b = np.sum(den_by_cluster[draws], axis=1)
    ng_b = np.sum(n_genes_by_cluster[draws], axis=1)

    pooled_b = num_b / np.maximum(den_b, 1e-30)
    scaled_tot_b = num_b * (float(total_target_genes) / np.maximum(ng_b, 1.0))

    cmean_b = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        vc = valid_c[draws[b]]
        cmean_b[b] = float(np.mean(per_c_mean[draws[b]][vc])) if np.any(vc) else 0.0

    nz_c = per_c_mean[valid_c]
    nz_c_nonz = nz_c[np.abs(nz_c) > 1e-15]
    wil_p = float(wilcoxon(nz_c_nonz).pvalue) if nz_c_nonz.size >= 5 else None
    tt_p = float(ttest_1samp(nz_c, 0.0).pvalue) if nz_c.size >= 5 else None

    return {
        "n_clusters": int(C),
        "n_active_clusters": int(np.sum(valid_c)),
        "n_boot": int(n_boot),
        "pooled_per_obs": obs_pooled,
        "pooled_per_obs_ci95": [float(np.percentile(pooled_b, 2.5)), float(np.percentile(pooled_b, 97.5))],
        "cluster_mean_per_obs": obs_cmean,
        "cluster_mean_per_obs_ci95": [float(np.percentile(cmean_b, 2.5)), float(np.percentile(cmean_b, 97.5))],
        "total_nats": obs_total,
        "total_nats_cluster_scaled_ci95": [
            float(np.percentile(scaled_tot_b, 2.5)),
            float(np.percentile(scaled_tot_b, 97.5)),
        ],
        "n_clusters_positive": int(np.sum(nz_c > 0.0)),
        "cluster_level_wilcoxon_two_sided_p": wil_p,
        "cluster_level_ttest_two_sided_p": tt_p,
    }


def evaluate_100gene_test_panel(
    r3_model: HyphAeonGenV4Rung3,
    r4_head_4: SparseJRung4Head,
    r4_head_6: SparseJRung4Rank6Head,
    cal: dict,
    r6_cfg: dict,
    m_max: float,
    device: torch.device,
    n_bridges: int = 64,
    n_workers: int = 8,
    n_boot: int = 5000,
) -> dict:
    t0 = time.perf_counter()
    bundle100_p = TOGA_ROOT / "v4_overnight" / "m2" / "toga_test100_bundle.npz"
    meta100_p = TOGA_ROOT / "v4_overnight" / "m2" / "toga_test100_meta.json"
    b100_p = TOGA_ROOT / "results_v4_overnight" / "eval_100gene_phylo_baselines.json"
    splits_p = TOGA_ROOT / "splits_30pct.json"

    meta100 = json.loads(meta100_p.read_text(encoding="utf-8"))
    b100 = json.loads(b100_p.read_text(encoding="utf-8"))
    gene_to_cluster = {str(k): int(v) for k, v in json.loads(splits_p.read_text(encoding="utf-8"))["gene_to_cluster"].items()}
    lam_r3_map = {
        str(g["gene_id"]): float(g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["params"]["lambda"])
        for g in b100["per_gene"]
    }
    r3_by_gid = {str(g["gene_id"]): g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"] for g in b100["per_gene"]}

    npz = np.load(bundle100_p)
    jobs: List[dict] = []
    neural_stats = {"rank4": [], "rank6": []}
    r3_ms_list, h4_ms_list, h6_ms_list = [], [], []

    # Warmup MPS on g000
    g_w = meta100["genes"][0]
    pw = f"g{int(g_w['bundle_idx']):03d}_"
    _ = infer_dual_rank4_rank6_gene(
        npz[pw + "enc_codons"], npz[pw + "enc_aas"], npz[pw + "dist_mat"],
        npz[pw + "f_esm"], npz[pw + "sigma_esm"],
        npz[pw + "edge_src"], npz[pw + "edge_dst"], npz[pw + "edge_rev"], npz[pw + "edge_feat"],
        r3_model, r4_head_4, r4_head_6, cal, r6_cfg, m_max, device,
    )

    print(f"Precomputing Rung 3 + Rank-4/Rank-6 landscapes across all 100 test genes ({device})...", flush=True)
    for g in meta100["genes"]:
        bidx = int(g["bundle_idx"])
        gid = str(g["gene_id"])
        cid = int(gene_to_cluster[gid])
        p = f"g{bidx:03d}_"
        cod = npz[p + "enc_codons"].astype(np.int64)
        aas = npz[p + "enc_aas"].astype(np.int64)
        dmat = npz[p + "dist_mat"].astype(np.float64)
        dual = infer_dual_rank4_rank6_gene(
            cod, aas, dmat,
            npz[p + "f_esm"], npz[p + "sigma_esm"],
            npz[p + "edge_src"], npz[p + "edge_dst"], npz[p + "edge_rev"], npz[p + "edge_feat"],
            r3_model, r4_head_4, r4_head_6, cal, r6_cfg, m_max, device,
        )
        r3_ms_list.append(dual["r3_ms"])
        h4_ms_list.append(dual["h4_ms"])
        h6_ms_list.append(dual["h6_ms"])

        for hk in ("rank4", "rank6"):
            hd = dual[hk]
            neural_stats[hk].append({
                "gene_id": gid,
                "L_core": dual["L_core"],
                "n_active_undir_edges": hd["n_active_undir_edges"],
                "active_undir_per_site": hd["active_undir_per_site"],
                "cand_undir_per_site": hd["cand_undir_per_site"],
                "cand_zero_frac": hd["cand_zero_frac"],
                "overall_sparsity_vs_v4_orig": hd["overall_sparsity_vs_v4_orig"],
                "mean_J_fro_active": hd["mean_J_fro_active"],
                "mean_rho_all": hd["mean_rho_all"],
                "mean_rho_coupled": hd["mean_rho_coupled"],
                "mean_rho_invariant": hd["mean_rho_invariant"],
                "bucket1b_recall_gt0p05": hd["bucket1b_recall_gt0p05"],
                "bucket1b_recall_gt0p00": hd["bucket1b_recall_gt0p00"],
                "n_bucket1b_cand_edges": hd["n_bucket1b_cand_edges"],
                "max_sym_err": hd["max_sym_err"],
                "db_61L_err": hd["db_61L_err"],
            })

        jobs.append({
            "bundle_idx": bidx,
            "gene_id": gid,
            "cluster_id": cid,
            "enc_codons": cod.astype(np.uint8),
            "dist_mat": dmat,
            "cal": cal,
            "m_max": m_max,
            "lam_r3": lam_r3_map[gid],
            "n_bridges": n_bridges,
            "w_r3": dual["w_r3"],
            "alpha_r3": dual["alpha_r3"],
            "omega_r3": dual["omega_r3"],
            "rank4": {
                "w_r4_unary": dual["rank4"]["w_r4_unary"],
                "w_eff_medoid": dual["rank4"]["w_eff_medoid"],
                "nbrs": dual["rank4"]["nbrs"],
            },
            "rank6": {
                "w_r4_unary": dual["rank6"]["w_r4_unary"],
                "w_eff_medoid": dual["rank6"]["w_eff_medoid"],
                "nbrs": dual["rank6"]["nbrs"],
            },
        })
    npz.close()

    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"Running float64 Static-Medoid R4 + {n_bridges}-bridge Hobolth-Stone + W_cherry across 100 test genes ({n_workers} CPU workers)...", flush=True)
    jobs_sorted = sorted(jobs, key=lambda x: -int(x["enc_codons"].shape[0]))
    t_pool0 = time.perf_counter()
    results: List[dict] = []
    with mp.Pool(processes=n_workers) as pool:
        for idx_done, res in enumerate(pool.imap_unordered(_test100_dual_worker, jobs_sorted, chunksize=1), 1):
            results.append(res)
            if idx_done <= 3 or idx_done % 20 == 0 or idx_done == len(jobs_sorted):
                print(
                    f"  [{idx_done:3d}/100 | {time.perf_counter()-t_pool0:5.1f}s] {res['gene_id']:<24s} "
                    f"R4_dHS={res['rank4']['r4_cherries']['r4_total_delta_nats']:+.2f} "
                    f"R6_dHS={res['rank6']['r4_cherries']['r4_total_delta_nats']:+.2f}",
                    flush=True,
                )
    results.sort(key=lambda r: r["bundle_idx"])

    cluster_ids_ordered = sorted({int(r["cluster_id"]) for r in results})
    cid_to_pos = {cid: idx for idx, cid in enumerate(cluster_ids_ordered)}
    C = len(cluster_ids_ordered)
    assert C == 78, f"Expected 78 <30%-ID clusters in 100-gene test panel, got {C}"

    n_genes_c = np.zeros(C, dtype=np.float64)
    n_ch_obs_c = np.zeros(C, dtype=np.float64)
    for r in results:
        ci = cid_to_pos[int(r["cluster_id"])]
        n_genes_c[ci] += 1.0
        n_ch_obs_c[ci] += float(r["r3_cherries"]["n_pairs"])

    tot_L_100 = sum(int(r["L_core"]) for r in results)
    r3_ref_agg = b100["aggregate_models"]["7_Rung3_HyphAeon_v4_Site_ZS"]

    summary_by_head: Dict[str, Any] = {}
    tot_c_by_head: Dict[str, np.ndarray] = {}
    dyn_c_by_head: Dict[str, np.ndarray] = {}

    for hkey, hlabel in (("rank4", "rank4_50shard"), ("rank6", "rank6_50shard")):
        ns = neural_stats[hkey]
        b1b_5 = [x["bucket1b_recall_gt0p05"] for x in ns if x["bucket1b_recall_gt0p05"] is not None]
        b1b_0 = [x["bucket1b_recall_gt0p00"] for x in ns if x["bucket1b_recall_gt0p00"] is not None]

        def _agg_static(block_key: str, mode_key: str) -> dict:
            recs = [r[hkey][block_key][mode_key] for r in results]
            tot_ll = sum(float(x["tree_total_ll"]) for x in recs)
            tot_bic = sum(float(x["bic"]) for x in recs)
            tot_aicc = sum(float(x["aicc"]) for x in recs)
            chs = [x["sister_cherry"] for x in recs]
            n_all = sum(int(c["n_pairs"]) for c in chs)
            n_va = sum(int(c["n_var_aa_pairs"]) for c in chs)
            beats_r3_ll = sum(
                1 for r in results
                if float(r[hkey][block_key][mode_key]["tree_total_ll"]) > float(r3_by_gid[r["gene_id"]]["tree_total_ll"])
            )
            beats_r3_bic = sum(
                1 for r in results
                if float(r[hkey][block_key][mode_key]["bic"]) < float(r3_by_gid[r["gene_id"]]["bic"])
            )
            return {
                "free_params_per_gene": 1.0,
                "total_tree_ll": tot_ll,
                "corpus_tree_ll_per_codon": tot_ll / tot_L_100,
                "total_bic": tot_bic,
                "total_aicc": tot_aicc,
                "delta_tree_ll_minus_r3": tot_ll - float(r3_ref_agg["total_tree_ll"]),
                "delta_bic_minus_r3": tot_bic - float(r3_ref_agg["total_bic"]),
                "wins_over_r3_tree_ll_of_100": beats_r3_ll,
                "wins_over_r3_bic_of_100": beats_r3_bic,
                "sister_cherry_all_cond_ll_per_codon": sum(float(c["cond_ll_total"]) for c in chs) / n_all,
                "sister_cherry_all_cond_ll_total": sum(float(c["cond_ll_total"]) for c in chs),
                "sister_cherry_var_aa_cond_ll_per_codon": sum(float(c["var_aa_cond_ll_total"]) for c in chs) / n_va,
            }

        r4_tot_c = np.zeros(C, dtype=np.float64)
        r4_med_c = np.zeros(C, dtype=np.float64)
        r4_dyn_c = np.zeros(C, dtype=np.float64)
        n_w_ev_c = np.zeros(C, dtype=np.float64)
        w_obs_sum_c = np.zeros(C, dtype=np.float64)
        w_nul_sum_c = np.zeros(C, dtype=np.float64)
        w_dif_sum_c = np.zeros(C, dtype=np.float64)
        all_w_obs: List[float] = []
        all_w_nul: List[float] = []
        tot_two_var = 0
        gene_deltas = []
        gene_ess = []

        for r in results:
            ci = cid_to_pos[int(r["cluster_id"])]
            rc = r[hkey]["r4_cherries"]
            d_tot = float(rc["r4_total_delta_nats"])
            d_med = float(rc["static_medoid_delta_nats"])
            d_dyn = float(rc["dynamic_over_medoid_nats"])
            gene_deltas.append(d_tot)
            gene_ess.append(float(rc["mean_ESS"]))
            r4_tot_c[ci] += d_tot
            r4_med_c[ci] += d_med
            r4_dyn_c[ci] += d_dyn
            wo = np.asarray(rc["w_obs"], dtype=np.float64)
            wn = np.asarray(rc["w_null_within_cherry"], dtype=np.float64)
            n_w_ev_c[ci] += float(wo.size)
            w_obs_sum_c[ci] += float(np.sum(wo))
            w_nul_sum_c[ci] += float(np.sum(wn))
            w_dif_sum_c[ci] += float(np.sum(wo - wn))
            all_w_obs.extend(rc["w_obs"])
            all_w_nul.extend(rc["w_null_within_cherry"])
            tot_two_var += int(rc["n_two_var_cherry_events"])

        tot_c_by_head[hkey] = r4_tot_c
        dyn_c_by_head[hkey] = r4_dyn_c
        gd_arr = np.asarray(gene_deltas, dtype=np.float64)
        nz_gd = gd_arr[np.abs(gd_arr) > 1e-12]
        w_obs_arr = np.asarray(all_w_obs, dtype=np.float64)
        w_nul_arr = np.asarray(all_w_nul, dtype=np.float64)
        w_dif_arr = w_obs_arr - w_nul_arr

        summary_by_head[hlabel] = {
            "graph_and_conservation_summary": {
                "mean_cand_undir_per_site": float(np.mean([x["cand_undir_per_site"] for x in ns])),
                "mean_active_undir_per_site": float(np.mean([x["active_undir_per_site"] for x in ns])),
                "mean_cand_zero_frac": float(np.mean([x["cand_zero_frac"] for x in ns])),
                "mean_overall_sparsity_vs_v4_orig": float(np.mean([x["overall_sparsity_vs_v4_orig"] for x in ns])),
                "mean_J_fro_active": float(np.mean([x["mean_J_fro_active"] for x in ns])),
                "mean_rho_all": float(np.mean([x["mean_rho_all"] for x in ns])),
                "mean_rho_coupled": float(np.mean([x["mean_rho_coupled"] for x in ns])),
                "mean_rho_on_invariant_sites": float(np.mean([x["mean_rho_invariant"] for x in ns])),
                "bucket1b_conserved_contact_active_frac_gt0p05": float(np.mean(b1b_5)) if b1b_5 else 0.0,
                "bucket1b_conserved_contact_nonzero_frac": float(np.mean(b1b_0)) if b1b_0 else 0.0,
                "n_genes_with_bucket1b_contacts": len(b1b_5),
                "total_bucket1b_cand_edges": sum(int(x["n_bucket1b_cand_edges"]) for x in ns),
                "max_alpha_sym_err": float(np.max([x["max_sym_err"] for x in ns])),
                "max_61L_detailed_balance_err": float(np.max([x["db_61L_err"] for x in ns])),
            },
            "static_medoid_r4_1param_mle": _agg_static("static_medoid_r4", "mle_1param"),
            "static_medoid_r4_at_lam_r3": _agg_static("static_medoid_r4", "fixed_lam_r3"),
            "attenuation_only_r4_1param_mle": _agg_static("attenuation_only_r4", "mle_1param"),
            "attenuation_only_r4_at_lam_r3": _agg_static("attenuation_only_r4", "fixed_lam_r3"),
            "hobolth_stone_64bridge_gene_summary": {
                "total_delta_nats_over_rung3": float(np.sum(gd_arr)),
                "mean_delta_nats_per_gene": float(np.mean(gd_arr)),
                "median_delta_nats_per_gene": float(np.median(gd_arr)),
                "n_genes_positive_over_rung3": int(np.sum(gd_arr > 0.0)),
                "gene_win_rate_over_rung3": float(np.mean(gd_arr > 0.0)),
                "mean_ESS_of_64": float(np.mean(gene_ess)),
                "gene_wilcoxon_two_sided_p": float(wilcoxon(nz_gd).pvalue) if nz_gd.size >= 10 else None,
                "gene_ttest_two_sided_p": float(ttest_1samp(gd_arr, 0.0).pvalue),
            },
            "sister_cherry_bridge_cluster_bootstrap_78": {
                "n_cherry_pair_codons": int(np.sum(n_ch_obs_c)),
                "r4_total_over_r3": cluster_bootstrap_ratio_and_mean(
                    cluster_ids_ordered, r4_tot_c, n_ch_obs_c, n_genes_c, total_target_genes=100, n_boot=n_boot, seed=20261220
                ),
                "static_medoid_over_r3": cluster_bootstrap_ratio_and_mean(
                    cluster_ids_ordered, r4_med_c, n_ch_obs_c, n_genes_c, total_target_genes=100, n_boot=n_boot, seed=20261221
                ),
                "dynamic_over_static_medoid": cluster_bootstrap_ratio_and_mean(
                    cluster_ids_ordered, r4_dyn_c, n_ch_obs_c, n_genes_c, total_target_genes=100, n_boot=n_boot, seed=20261222
                ),
            },
            "W_cherry_non_sign_flipped_audit": {
                "n_events": int(w_obs_arr.size),
                "n_two_var_fallback_events": tot_two_var,
                "observed_pooled_mean_nats": float(np.mean(w_obs_arr)) if w_obs_arr.size else 0.0,
                "observed_pooled_median_nats": float(np.median(w_obs_arr)) if w_obs_arr.size else 0.0,
                "observed_frac_positive": float(np.mean(w_obs_arr > 0.0)) if w_obs_arr.size else 0.0,
                "within_cherry_null_pooled_mean_nats": float(np.mean(w_nul_arr)) if w_nul_arr.size else 0.0,
                "within_cherry_null_frac_positive": float(np.mean(w_nul_arr > 0.0)) if w_nul_arr.size else 0.0,
                "paired_diff_observed_minus_null_mean_nats": float(np.mean(w_dif_arr)) if w_dif_arr.size else 0.0,
                "observed_cluster_bootstrap_78": cluster_bootstrap_ratio_and_mean(
                    cluster_ids_ordered, w_obs_sum_c, n_w_ev_c, n_genes_c, total_target_genes=100, n_boot=n_boot, seed=20261223
                ),
                "within_cherry_null_cluster_bootstrap_78": cluster_bootstrap_ratio_and_mean(
                    cluster_ids_ordered, w_nul_sum_c, n_w_ev_c, n_genes_c, total_target_genes=100, n_boot=n_boot, seed=20261224
                ),
                "observed_minus_null_cluster_bootstrap_78": cluster_bootstrap_ratio_and_mean(
                    cluster_ids_ordered, w_dif_sum_c, n_w_ev_c, n_genes_c, total_target_genes=100, n_boot=n_boot, seed=20261225
                ),
            },
        }

    head2head_boot = {
        "hobolth_stone_total_rank6_minus_rank4_cluster_bootstrap_78": cluster_bootstrap_ratio_and_mean(
            cluster_ids_ordered, tot_c_by_head["rank6"] - tot_c_by_head["rank4"], n_ch_obs_c, n_genes_c,
            total_target_genes=100, n_boot=n_boot, seed=20261226,
        ),
        "hobolth_stone_dynamic_rank6_minus_rank4_cluster_bootstrap_78": cluster_bootstrap_ratio_and_mean(
            cluster_ids_ordered, dyn_c_by_head["rank6"] - dyn_c_by_head["rank4"], n_ch_obs_c, n_genes_c,
            total_target_genes=100, n_boot=n_boot, seed=20261227,
        ),
    }

    r34_4_ms = [a + b for a, b in zip(r3_ms_list, h4_ms_list)]
    r34_6_ms = [a + b for a, b in zip(r3_ms_list, h6_ms_list)]
    latency_100gene = {
        "device": str(device),
        "rung3_encode_ms": {"median": float(np.median(r3_ms_list)), "mean": float(np.mean(r3_ms_list))},
        "rank4_head_only_ms": {"median": float(np.median(h4_ms_list)), "mean": float(np.mean(h4_ms_list))},
        "rank6_head_only_ms": {"median": float(np.median(h6_ms_list)), "mean": float(np.mean(h6_ms_list))},
        "full_single_pass_rung3_plus_rank4_ms": {"median": float(np.median(r34_4_ms)), "mean": float(np.mean(r34_4_ms))},
        "full_single_pass_rung3_plus_rank6_ms": {"median": float(np.median(r34_6_ms)), "mean": float(np.mean(r34_6_ms))},
    }

    return {
        "schema": "hyphaeon_rank6_50shard_test100_78cluster_v1",
        "n_genes": 100,
        "n_clusters": C,
        "total_codons_L": tot_L_100,
        "n_bridges": n_bridges,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rung3_reference": {
            "total_tree_ll": float(r3_ref_agg["total_tree_ll"]),
            "corpus_tree_ll_per_codon": float(r3_ref_agg["corpus_tree_ll_per_codon"]),
            "total_bic": float(r3_ref_agg["total_bic"]),
            "sister_cherry_aggregate": r3_ref_agg["sister_cherry_aggregate"],
        },
        "single_pass_inference_latency_100gene": latency_100gene,
        "rank4_50shard": summary_by_head["rank4_50shard"],
        "rank6_50shard": summary_by_head["rank6_50shard"],
        "head2head_rank6_minus_rank4_78cluster_bootstrap": head2head_boot,
    }


def extract_disjoint_newick_sister_cherries(
    enc_newick: str,
    enc_taxa: Sequence[str],
    dist_mat: np.ndarray,
) -> List[Tuple[int, int, float]]:
    root = parse_newick(enc_newick)
    t2i = {t: idx for idx, t in enumerate(enc_taxa)}
    cherries: List[Tuple[int, int, float]] = []

    def _walk(node):
        leaf_ch = [ch for ch in node.children if (not ch.children) and (ch.name in t2i)]
        if len(node.children) == 2 and len(leaf_ch) == 2:
            ti, tj = int(t2i[leaf_ch[0].name]), int(t2i[leaf_ch[1].name])
            cherries.append((ti, tj, max(float(dist_mat[ti, tj]), 1e-5)))
            return
        for ch in node.children:
            _walk(ch)

    _walk(root)
    return cherries


def evaluate_tpk1_and_foxp3(
    r3_model: HyphAeonGenV4Rung3,
    r4_head_4: SparseJRung4Head,
    r4_head_6: SparseJRung4Rank6Head,
    cal: dict,
    r6_cfg: dict,
    m_max: float,
    device: torch.device,
    n_bridges: int = 64,
) -> dict:
    paper_data_dir = PROJECT_ROOT / "hyphaeon-gen" / "paper" / "data"
    eval_sj = json.loads((TOGA_ROOT / "results_v4_overnight" / "eval_sparsej_all.json").read_text(encoding="utf-8"))

    out_cases: Dict[str, Any] = {}
    for prefix in ("tpk1", "foxp3"):
        gdir = paper_data_dir / prefix
        b = np.load(gdir / f"{prefix}_bundle.npz")
        ek = np.load(gdir / f"{prefix}_v4_k4_edges.npz")
        meta = json.loads((gdir / f"{prefix}_meta.json").read_text(encoding="utf-8"))

        cod = b["enc_codons"].astype(np.int64)
        aas = b["enc_aas"].astype(np.int64)
        dmat = b["dist_mat"].astype(np.float64)
        L, N = cod.shape
        n_obs = int(np.sum(cod < 61))

        dual = infer_dual_rank4_rank6_gene(
            cod, aas, dmat, ek["f_esm"], ek["sigma_esm"],
            ek["edge_src"], ek["edge_dst"], ek["edge_rev"], ek["edge_feat"],
            r3_model, r4_head_4, r4_head_6, cal, r6_cfg, m_max, device,
        )

        sis_cherries = extract_disjoint_newick_sister_cherries(meta["enc_newick"], meta["enc_taxa"], dmat)
        root_node = parse_newick(meta["enc_newick"])
        root_node.length = 0.0
        tree_spec = compile_tree_node_to_level_tree(root_node, list(meta["enc_taxa"]))
        leaf_liks = m2_base.prepare_nj_leaf_liks_f64(cod)

        tl_ref = eval_sj["part1_tpk1_foxp3"][prefix]["tree_log_likelihood"]
        c_r3 = float(tl_ref["c_tree_r3"])

        Q3_b, pi3_b, _ = m2_base.build_site_ctmc_batch_f64(
            dual["Q_syn"], dual["Q_nsyn"], dual["pi_cf"], dual["w_r3"], dual["alpha_r3"], dual["omega_r3"], m_max=m_max
        )
        sq3, isq3, ev3, vc3 = m2_base.eigh_site_batch_f64(Q3_b, pi3_b)
        tot_r3_newick = float(
            m2_base.felsenstein_heterog_from_eigh_f64(pi3_b, sq3, isq3, ev3, vc3, c_r3, leaf_liks, tree_spec).sum()
        )
        bic_r3_newick = 1.0 * math.log(n_obs) - 2.0 * tot_r3_newick
        ch_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi3_b, sq3, isq3, ev3, vc3, c_r3, cod, sis_cherries)

        clinvar_rows = meta.get("clinvar", [])
        pg_rows = meta.get("proteingym", [])
        x0_aa = CODON_TO_AA_NP[np.where(cod[:, 0] < 61, cod[:, 0], 0)]

        def score_variants_on_field(field_2d: np.ndarray) -> dict:
            def mut_de(ci: int, alt_i: int) -> float:
                return float(field_2d[ci, alt_i] - field_2d[ci, int(x0_aa[ci])])

            res_v: Dict[str, Any] = {}
            if clinvar_rows:
                y_cv = np.array([int(r["label"]) for r in clinvar_rows], dtype=np.int32)
                s_cv = np.array([-mut_de(int(r["core_idx"]), int(r["alt_idx"])) for r in clinvar_rows], dtype=np.float64)
                res_v["clinvar_n"] = int(len(y_cv))
                res_v["clinvar_n_pathogenic"] = int(np.sum(y_cv == 1))
                res_v["clinvar_n_benign"] = int(np.sum(y_cv == 0))
                res_v["clinvar_auroc"] = float(roc_auc_score(y_cv, s_cv))
                res_v["clinvar_auprc"] = float(average_precision_score(y_cv, s_cv))
                am_sub = [(int(r["label"]), float(r["am_score"]), float(sc)) for r, sc in zip(clinvar_rows, s_cv) if r.get("am_score") is not None]
                if am_sub:
                    ya = np.array([a[0] for a in am_sub], dtype=np.int32)
                    sa = np.array([a[1] for a in am_sub], dtype=np.float64)
                    sm = np.array([a[2] for a in am_sub], dtype=np.float64)
                    res_v["am_matched_n"] = int(len(ya))
                    res_v["am_auroc_on_matched"] = float(roc_auc_score(ya, sa))
                    res_v["model_auroc_on_matched"] = float(roc_auc_score(ya, sm))
            if pg_rows:
                y_pg = np.array([float(r["dms_score"]) for r in pg_rows], dtype=np.float64)
                s_pg = np.array([mut_de(int(r["core_idx"]), int(r["alt_idx"])) for r in pg_rows], dtype=np.float64)
                res_v["dms_n"] = int(len(y_pg))
                res_v["dms_spearman"] = float(spearmanr(s_pg, y_pg).correlation)
            return res_v

        per_head_case = {}
        for hkey, hlabel in (("rank4", "rank4_50shard"), ("rank6", "rank6_50shard")):
            hd = dual[hkey]
            Q_med, pi_med, _ = m2_base.build_site_ctmc_batch_f64(
                dual["Q_syn"], dual["Q_nsyn"], dual["pi_cf"], hd["w_eff_medoid"], dual["alpha_r3"], dual["omega_r3"], m_max=m_max
            )
            sq_m, isq_m, ev_m, vc_m = m2_base.eigh_site_batch_f64(Q_med, pi_med)
            tot_med_at_r3 = float(
                m2_base.felsenstein_heterog_from_eigh_f64(pi_med, sq_m, isq_m, ev_m, vc_m, c_r3, leaf_liks, tree_spec).sum()
            )
            res_c_med = minimize_scalar(
                lambda lc: -float(
                    m2_base.felsenstein_heterog_from_eigh_f64(
                        pi_med, sq_m, isq_m, ev_m, vc_m, math.exp(float(lc)), leaf_liks, tree_spec
                    ).sum()
                ),
                bounds=(math.log(0.05), math.log(15.0)),
                method="bounded",
                options={"xatol": 1e-4, "maxiter": 45},
            )
            c_med_mle = math.exp(float(res_c_med.x))
            tot_med_mle = float(
                m2_base.felsenstein_heterog_from_eigh_f64(pi_med, sq_m, isq_m, ev_m, vc_m, c_med_mle, leaf_liks, tree_spec).sum()
            )
            bic_med_mle = 1.0 * math.log(n_obs) - 2.0 * tot_med_mle
            ch_med_at_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi_med, sq_m, isq_m, ev_m, vc_m, c_r3, cod, sis_cherries)

            Q_rho, pi_rho, _ = m2_base.build_site_ctmc_batch_f64(
                dual["Q_syn"], dual["Q_nsyn"], dual["pi_cf"], hd["w_r4_unary"], dual["alpha_r3"], dual["omega_r3"], m_max=m_max
            )
            sq_r, isq_r, ev_r, vc_r = m2_base.eigh_site_batch_f64(Q_rho, pi_rho)
            ch_rho_at_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, c_r3, cod, sis_cherries)

            hs_sis = eval_hobolth_stone_and_wcherry_on_cherries(
                cod, sis_cherries, c_r3, Q3_b, pi3_b, sq3, isq3, ev3, vc3,
                dual["w_r3"], hd["w_r4_unary"], dual["alpha_r3"], dual["omega_r3"],
                hd["nbrs"], dual["Q_nsyn"], m_max, n_bridges=n_bridges, hs_seed=2027, null_seed=92027,
            )
            d_tot = hs_sis["r4_total_delta_nats"]
            d_med = float(ch_med_at_r3["cond_ll_total"] - ch_r3["cond_ll_total"])
            d_rho = float(ch_rho_at_r3["cond_ll_total"] - ch_r3["cond_ll_total"])
            wo = np.asarray(hs_sis["w_obs"], dtype=np.float64)
            wn = np.asarray(hs_sis["w_null_within_cherry"], dtype=np.float64)
            nz_o = wo[np.abs(wo) > 1e-12]
            nz_n = wn[np.abs(wn) > 1e-12]

            per_head_case[hlabel] = {
                "n_active_undir_edges": hd["n_active_undir_edges"],
                "active_undir_per_site": hd["active_undir_per_site"],
                "cand_undir_per_site": hd["cand_undir_per_site"],
                "bucket1b_conserved_contact_active_frac_gt0p05": hd["bucket1b_recall_gt0p05"],
                "bucket1b_conserved_contact_nonzero_frac": hd["bucket1b_recall_gt0p00"],
                "mean_rho_all": hd["mean_rho_all"],
                "mean_rho_coupled": hd["mean_rho_coupled"],
                "mean_rho_invariant": hd["mean_rho_invariant"],
                "db_61L_max_err": hd["db_61L_err"],
                "static_medoid_r4_newick_1p_mle": {
                    "c_tree_mle": c_med_mle,
                    "tree_total_ll": tot_med_mle,
                    "tree_ll_per_codon": tot_med_mle / L,
                    "bic": bic_med_mle,
                    "delta_tree_ll_minus_r3": tot_med_mle - tot_r3_newick,
                    "delta_bic_minus_r3": bic_med_mle - bic_r3_newick,
                    "tree_total_ll_at_c_r3": tot_med_at_r3,
                },
                "disjoint_sister_cherries_64bridge": {
                    "n_cherries": len(sis_cherries),
                    "n_pair_codons": int(ch_r3["n_pairs"]),
                    "n_var_aa_pairs": int(ch_r3["n_var_aa_pairs"]),
                    "total_delta_nats_over_r3": d_tot,
                    "total_delta_per_pair_codon": d_tot / max(int(ch_r3["n_pairs"]), 1),
                    "static_medoid_delta_nats_at_c_r3": d_med,
                    "attenuation_only_delta_nats_at_c_r3": d_rho,
                    "dynamic_epistasis_over_medoid_nats": d_tot - d_med,
                    "mean_ESS_of_64": hs_sis["mean_ESS"],
                    "r4_cond_ll_per_codon": (float(ch_r3["cond_ll_total"]) + d_tot) / max(int(ch_r3["n_pairs"]), 1),
                    "r4_var_aa_local_lp_mean": hs_sis["r4_var_aa_local_lp_mean"],
                    "W_cherry_non_sign_flipped": {
                        "n_events": int(wo.size),
                        "observed_mean_nats": float(np.mean(wo)) if wo.size else 0.0,
                        "observed_median_nats": float(np.median(wo)) if wo.size else 0.0,
                        "observed_frac_positive": float(np.mean(wo > 0.0)) if wo.size else 0.0,
                        "observed_wilcoxon_p": float(wilcoxon(nz_o).pvalue) if nz_o.size >= 5 else None,
                        "within_cherry_null_mean_nats": float(np.mean(wn)) if wn.size else 0.0,
                        "within_cherry_null_wilcoxon_p": float(wilcoxon(nz_n).pvalue) if nz_n.size >= 5 else None,
                    },
                },
                "variant_scoring": score_variants_on_field(hd["w_loc_ref_raw"]),
            }

        out_cases[prefix] = {
            "gene_id": meta["gene_id"],
            "L_core": L,
            "N_taxa": N,
            "n_non_gap_codons": n_obs,
            "n_disjoint_sister_cherries": len(sis_cherries),
            "rung3_newick_1p_reference": {
                "c_tree_r3": c_r3,
                "tree_total_ll": tot_r3_newick,
                "tree_ll_per_codon": tot_r3_newick / L,
                "bic": bic_r3_newick,
                "sister_cherries": ch_r3,
            },
            "rung2a_variant_scoring": score_variants_on_field(dual["w_r2a"]),
            "rung3_variant_scoring": score_variants_on_field(dual["w_r3"]),
            "rank4_50shard": per_head_case["rank4_50shard"],
            "rank6_50shard": per_head_case["rank6_50shard"],
        }
        print(
            f"  [{prefix.upper()}] ({len(sis_cherries)} sisters) | "
            f"R4_dHS={out_cases[prefix]['rank4_50shard']['disjoint_sister_cherries_64bridge']['total_delta_nats_over_r3']:+.2f} "
            f"-> R6_dHS={out_cases[prefix]['rank6_50shard']['disjoint_sister_cherries_64bridge']['total_delta_nats_over_r3']:+.2f} | "
            f"B1b: R4={out_cases[prefix]['rank4_50shard']['bucket1b_conserved_contact_active_frac_gt0p05']} "
            f"-> R6={out_cases[prefix]['rank6_50shard']['bucket1b_conserved_contact_active_frac_gt0p05']}",
            flush=True,
        )
    return out_cases


def parse_1rtd_dimer_ca_distances(pdb_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    ca_A = np.zeros((335, 3), dtype=np.float64)
    seen_A = set()
    ca_B: Dict[int, np.ndarray] = {}
    for ln in pdb_path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
            ch = ln[21]
            resseq = int(ln[22:26])
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
            if ch == "A" and 1 <= resseq <= 335 and resseq not in seen_A:
                seen_A.add(resseq)
                ca_A[resseq - 1] = xyz
            elif ch == "B" and 1 <= resseq <= 430 and resseq not in ca_B:
                ca_B[resseq] = xyz
    assert len(seen_A) == 335
    diff = ca_A[:, None, :] - ca_A[None, :, :]
    dist_p66 = np.sqrt(np.sum(diff * diff, axis=-1))
    dist_dimer = dist_p66.copy()
    for i in range(335):
        for j in range(335):
            d_ij = dist_p66[i, j]
            if (j + 1) in ca_B:
                d_ij = min(d_ij, float(np.linalg.norm(ca_A[i] - ca_B[j + 1])))
            if (i + 1) in ca_B:
                d_ij = min(d_ij, float(np.linalg.norm(ca_B[i + 1] - ca_A[j])))
            dist_dimer[i, j] = d_ij
    return dist_p66, dist_dimer


def evaluate_hiv1_rt(
    r3_model: HyphAeonGenV4Rung3,
    r4_head_4: SparseJRung4Head,
    r4_head_6: SparseJRung4Rank6Head,
    cal: dict,
    r6_cfg: dict,
    m_max: float,
    device: torch.device,
    n_bridges: int = 64,
) -> dict:
    tut_dir = PROJECT_ROOT / "hyphaeon-gen" / "examples" / "hiv1_rt_tutorial"
    fa_path = str(tut_dir / "HIV1_RT.fasta")
    nwk_path = str(tut_dir / "HIV1_RT_hyphy_mg94.nwk")
    k4_cache = tut_dir / "cli_out" / "k4_esm2_cache.npz"
    pdb_path = tut_dir / "1RTD.pdb"
    ref_cat = json.loads((tut_dir / "hiv1_rt_full_catalog.json").read_text(encoding="utf-8"))

    b_tmp = prepare_alignment_bundle(fa_path, tree_path=nwk_path, gene_id="HIV1_RT")
    cov_per_tax = (b_tmp["enc_codons"] < 61).sum(axis=0)
    naive_ranked = sorted(
        [(int(cov_per_tax[i]), b_tmp["taxa"][i], i) for i in range(len(b_tmp["taxa"])) if b_tmp["taxa"][i].startswith("N")],
        reverse=True,
    )
    best_naive_name = naive_ranked[0][1]
    bundle = prepare_alignment_bundle(fa_path, tree_path=nwk_path, gene_id="HIV1_RT", ref_taxon=best_naive_name)

    cod = bundle["enc_codons"].astype(np.int64)
    aas = bundle["enc_aas"].astype(np.int64)
    dmat = bundle["dist_mat"].astype(np.float64)
    taxa = bundle["taxa"]
    tree_spec = bundle["tree_spec"]
    L, N = cod.shape
    n_obs = int(np.sum(cod < 61))
    assert L == 335 and N == 476, (L, N)

    k4_npz = np.load(k4_cache)
    dual = infer_dual_rank4_rank6_gene(
        cod, aas, dmat,
        k4_npz["f_esm"], k4_npz["sigma_esm"],
        k4_npz["edge_src"], k4_npz["edge_dst"], k4_npz["edge_rev"], k4_npz["edge_feat"],
        r3_model, r4_head_4, r4_head_6, cal, r6_cfg, m_max, device,
        ref_idx=int(bundle["ref_taxon_idx"]),
    )

    # Extract 226 chronological Naive -> Treated longitudinal sister cherries
    cherries_nt: List[Tuple[int, int, float]] = []
    name_to_idx = {t: i for i, t in enumerate(taxa)}

    def collect_cherries(node):
        leaves = [ch for ch in node.children if not ch.children]
        internals = [ch for ch in node.children if ch.children]
        if len(node.children) == 2 and len(leaves) == 2:
            a, b = leaves[0], leaves[1]
            if b.name.startswith("N") and a.name.startswith("T"):
                a, b = b, a
            cherries_nt.append((name_to_idx[a.name], name_to_idx[b.name], float(a.length + b.length)))
        for ch in internals:
            collect_cherries(ch)

    collect_cherries(bundle["tree_root"])
    assert len(cherries_nt) == 226, len(cherries_nt)

    cons_aa_idx = np.zeros(L, dtype=np.int64)
    for i in range(L):
        obs_a = aas[i, aas[i] < 20]
        cons_aa_idx[i] = int(np.argmax(np.bincount(obs_a, minlength=20)))
    cons_aa_str = "".join(AA_ORDER[int(a)] for a in cons_aa_idx)
    treat_mask = np.array([t.startswith("T") for t in taxa], dtype=bool)
    dist_p66, dist_dimer = parse_1rtd_dimer_ca_distances(pdb_path)

    c_r3 = float(ref_cat["tree_ladder_hyphy_ml_tree"]["Rung3_HyphAeon_Site"]["c_tree"])
    leaf_liks = m2_base.prepare_nj_leaf_liks_f64(cod)
    Q3_b, pi3_b, _ = m2_base.build_site_ctmc_batch_f64(
        dual["Q_syn"], dual["Q_nsyn"], dual["pi_cf"], dual["w_r3"], dual["alpha_r3"], dual["omega_r3"], m_max=m_max
    )
    sq3, isq3, ev3, vc3 = m2_base.eigh_site_batch_f64(Q3_b, pi3_b)
    tot_r3_ll = float(
        m2_base.felsenstein_heterog_from_eigh_f64(pi3_b, sq3, isq3, ev3, vc3, c_r3, leaf_liks, tree_spec).sum()
    )
    bic_r3 = 1.0 * math.log(n_obs) - 2.0 * tot_r3_ll
    ch_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi3_b, sq3, isq3, ev3, vc3, c_r3, cod, cherries_nt)

    demo_specs = [
        "F77L", "Q151M", "F77L+Q151M",
        "A62V", "V75I", "F116Y", "A62V+V75I+F77L+F116Y+Q151M",
        "R72K", "L74I", "R72K+L74I",
        "T39A", "M41L", "T39A+M41L",
        "L210W", "T215Y", "M41L+L210W+T215Y",
        "D67N", "K70R", "K219Q", "D67N+K70R+K219Q",
        "K103N", "Y181C", "E233D", "Y181C+E233D", "M184V",
    ]

    per_head_hiv: Dict[str, Any] = {}
    for hkey, hlabel in (("rank4", "rank4_50shard"), ("rank6", "rank6_50shard")):
        hd = dual[hkey]

        # 1) Static-Medoid R4 on 476-tip HyPhy ML tree + 226 patient cherries
        Q_med, pi_med, _ = m2_base.build_site_ctmc_batch_f64(
            dual["Q_syn"], dual["Q_nsyn"], dual["pi_cf"], hd["w_eff_medoid"], dual["alpha_r3"], dual["omega_r3"], m_max=m_max
        )
        sq_m, isq_m, ev_m, vc_m = m2_base.eigh_site_batch_f64(Q_med, pi_med)
        tot_med_at_r3 = float(
            m2_base.felsenstein_heterog_from_eigh_f64(pi_med, sq_m, isq_m, ev_m, vc_m, c_r3, leaf_liks, tree_spec).sum()
        )
        res_c_med = minimize_scalar(
            lambda lc: -float(
                m2_base.felsenstein_heterog_from_eigh_f64(
                    pi_med, sq_m, isq_m, ev_m, vc_m, math.exp(float(lc)), leaf_liks, tree_spec
                ).sum()
            ),
            bounds=(math.log(0.1), math.log(12.0)),
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 40},
        )
        c_med_mle = math.exp(float(res_c_med.x))
        tot_med_mle = float(
            m2_base.felsenstein_heterog_from_eigh_f64(pi_med, sq_m, isq_m, ev_m, vc_m, c_med_mle, leaf_liks, tree_spec).sum()
        )
        bic_med_mle = 1.0 * math.log(n_obs) - 2.0 * tot_med_mle
        ch_med_at_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi_med, sq_m, isq_m, ev_m, vc_m, c_r3, cod, cherries_nt)

        Q_rho, pi_rho, _ = m2_base.build_site_ctmc_batch_f64(
            dual["Q_syn"], dual["Q_nsyn"], dual["pi_cf"], hd["w_r4_unary"], dual["alpha_r3"], dual["omega_r3"], m_max=m_max
        )
        sq_r, isq_r, ev_r, vc_r = m2_base.eigh_site_batch_f64(Q_rho, pi_rho)
        ch_rho_at_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, c_r3, cod, cherries_nt)

        hs_226 = eval_hobolth_stone_and_wcherry_on_cherries(
            cod, cherries_nt, c_r3, Q3_b, pi3_b, sq3, isq3, ev3, vc3,
            dual["w_r3"], hd["w_r4_unary"], dual["alpha_r3"], dual["omega_r3"],
            hd["nbrs"], dual["Q_nsyn"], m_max, n_bridges=n_bridges, hs_seed=2027, null_seed=999,
        )
        d_tot = hs_226["r4_total_delta_nats"]
        d_med = float(ch_med_at_r3["cond_ll_total"] - ch_r3["cond_ll_total"])
        d_rho = float(ch_rho_at_r3["cond_ll_total"] - ch_r3["cond_ll_total"])
        wo = np.asarray(hs_226["w_obs"], dtype=np.float64)
        wn = np.asarray(hs_226["w_null_within_cherry"], dtype=np.float64)
        nz_o = wo[np.abs(wo) > 1e-12]
        nz_n = wn[np.abs(wn) > 1e-12]

        # 2) PDB 1RTD 3D crystal contact audit
        cand_lr, act_lr, pruned_lr = [], [], []
        for (i, j), em in sorted(hd["all_cand_meta_map"].items()):
            sep = j - i
            if sep < 5:
                continue
            is_act = (i, j) in hd["pair_map"]
            jfro = float(np.linalg.norm(hd["pair_map"][(i, j)])) if is_act else 0.0
            rec_e = {
                "pos_i": i + 1,
                "pos_j": j + 1,
                "pair": f"{cons_aa_str[i]}{i+1}-{cons_aa_str[j]}{j+1}",
                "seq_sep": sep,
                "is_active": is_act,
                "J_frobenius": round(jfro, 4),
                "ca_dist_p66_A": round(float(dist_p66[i, j]), 2),
                "ca_dist_p66_or_dimer_A": round(float(dist_dimer[i, j]), 2),
                "esm2_contact_prob": round(float(em[0]), 4),
            }
            cand_lr.append(rec_e)
            if is_act:
                act_lr.append(rec_e)
            else:
                pruned_lr.append(rec_e)

        act_esm = [r for r in act_lr if r["esm2_contact_prob"] >= 0.15]
        pruned_esm = [r for r in pruned_lr if r["esm2_contact_prob"] >= 0.15]
        crystal_audit = {
            "n_total_active_undir_edges": hd["n_active_undir_edges"],
            "n_total_cand_undir_edges": hd["n_cand_undir_edges"],
            "active_undir_per_site": round(hd["active_undir_per_site"], 4),
            "bucket1b_conserved_contact_active_frac_gt0p05": hd["bucket1b_recall_gt0p05"],
            "bucket1b_conserved_contact_nonzero_frac": hd["bucket1b_recall_gt0p00"],
            "n_candidate_lr_edges": len(cand_lr),
            "n_active_lr_edges": len(act_lr),
            "n_pruned_lr_edges": len(pruned_lr),
            "active_lr_frac_ca_lt_8A": round(float(np.mean([r["ca_dist_p66_or_dimer_A"] < 8.0 for r in act_lr])), 4) if act_lr else 0.0,
            "active_lr_frac_ca_lt_10A": round(float(np.mean([r["ca_dist_p66_or_dimer_A"] < 10.0 for r in act_lr])), 4) if act_lr else 0.0,
            "active_lr_frac_ca_lt_12A": round(float(np.mean([r["ca_dist_p66_or_dimer_A"] < 12.0 for r in act_lr])), 4) if act_lr else 0.0,
            "active_esm_ge_0p15_n": len(act_esm),
            "active_esm_ge_0p15_frac_lt_8A": round(float(np.mean([r["ca_dist_p66_or_dimer_A"] < 8.0 for r in act_esm])), 4) if act_esm else 0.0,
            "active_esm_ge_0p15_frac_lt_10A": round(float(np.mean([r["ca_dist_p66_or_dimer_A"] < 10.0 for r in act_esm])), 4) if act_esm else 0.0,
            "pruned_esm_ge_0p15_n": len(pruned_esm),
            "pruned_esm_ge_0p15_frac_lt_8A": round(float(np.mean([r["ca_dist_p66_or_dimer_A"] < 8.0 for r in pruned_esm])), 4) if pruned_esm else 0.0,
        }

        # 3) Multi-mutant drug-resistance epistatic complexes on HXB2 consensus WT
        land_wt = {
            "L_core": L,
            "w_r3": dual["w_r3"],
            "w_r4_unary": hd["w_r4_unary"],
            "nbrs": hd["nbrs"],
            "pair_map": hd["pair_map"],
            "edge_meta_map": hd["edge_meta_map"],
            "ref_complete_aa": cons_aa_idx.copy(),
            "ref_imputed_mask": np.zeros(L, dtype=bool),
            "ref_taxon_name": "HXB2_consensus_WT",
        }
        complex_scores = score_mutation_specs(bundle["orig_codon_pos_1based"], land_wt, demo_specs, allow_imputed_ref=True)

        # 4) Treated-carrier background rescue across Stanford HIVdb DRMs
        drm_rescues = []
        for pos1, wt_ch, mut_ch, cls_tag in STANFORD_HIVDB_DRMS:
            i0 = pos1 - 1
            wt_i, mut_i = AA_TO_IDX[wt_ch], AA_TO_IDX[mut_ch]
            carriers = np.nonzero(treat_mask & (aas[i0] == mut_i))[0]
            if carriers.size == 0 or len(hd["nbrs"][i0]) == 0:
                continue
            de_wt_c = sum(float(Jm[mut_i, int(cons_aa_idx[nb])] - Jm[wt_i, int(cons_aa_idx[nb])]) for nb, Jm in hd["nbrs"][i0])
            resc = []
            for t_idx in carriers.tolist():
                de_car = 0.0
                for nb, Jm in hd["nbrs"][i0]:
                    a_nb = int(aas[nb, t_idx]) if aas[nb, t_idx] < 20 else int(cons_aa_idx[nb])
                    de_car += float(Jm[mut_i, a_nb] - Jm[wt_i, a_nb])
                resc.append(de_car - de_wt_c)
            r_arr = np.asarray(resc, dtype=np.float64)
            drm_rescues.append({
                "mutation": f"{wt_ch}{pos1}{mut_ch}",
                "class": cls_tag,
                "n_treated_carriers": int(carriers.size),
                "n_active_r4_neighbors": len(hd["nbrs"][i0]),
                "mean_rescue_nats": round(float(np.mean(r_arr)), 4),
                "max_rescue_nats": round(float(np.max(r_arr)), 4),
                "frac_positive_rescue": round(float(np.mean(r_arr > 0.0)), 4),
            })
        drm_rescues.sort(key=lambda r: r["mean_rescue_nats"], reverse=True)

        per_head_hiv[hlabel] = {
            "crystal_1rtd_contact_audit": crystal_audit,
            "static_medoid_r4_hyphy_tree_1p_mle": {
                "c_tree_mle": c_med_mle,
                "tree_total_ll": tot_med_mle,
                "tree_ll_per_codon": tot_med_mle / L,
                "bic": bic_med_mle,
                "delta_tree_ll_minus_r3": tot_med_mle - tot_r3_ll,
                "delta_bic_minus_r3": bic_med_mle - bic_r3,
                "tree_total_ll_at_c_r3": tot_med_at_r3,
            },
            "longitudinal_226_patient_cherries_64bridge": {
                "n_cherries": len(cherries_nt),
                "n_pair_codons": int(ch_r3["n_pairs"]),
                "n_var_aa_pairs": int(ch_r3["n_var_aa_pairs"]),
                "total_delta_nats_over_r3": d_tot,
                "static_medoid_delta_nats_at_c_r3": d_med,
                "attenuation_only_delta_nats_at_c_r3": d_rho,
                "dynamic_epistasis_over_medoid_nats": d_tot - d_med,
                "mean_ESS_of_64": hs_226["mean_ESS"],
                "W_cherry_non_sign_flipped": {
                    "n_events": int(wo.size),
                    "observed_mean_nats": float(np.mean(wo)) if wo.size else 0.0,
                    "observed_frac_positive": float(np.mean(wo > 0.0)) if wo.size else 0.0,
                    "observed_wilcoxon_p": float(wilcoxon(nz_o).pvalue) if nz_o.size >= 5 else None,
                    "within_cherry_null_mean_nats": float(np.mean(wn)) if wn.size else 0.0,
                    "within_cherry_null_wilcoxon_p": float(wilcoxon(nz_n).pvalue) if nz_n.size >= 5 else None,
                },
            },
            "epistatic_drug_resistance_complexes": complex_scores,
            "treated_carrier_background_rescue_top15": drm_rescues[:15],
            "mean_treated_carrier_rescue_across_drms": round(float(np.mean([r["mean_rescue_nats"] for r in drm_rescues])), 4) if drm_rescues else 0.0,
        }

    print(
        f"  [HIV-1 RT] (N={N}, L={L}) | Active edges: R4={per_head_hiv['rank4_50shard']['crystal_1rtd_contact_audit']['n_total_active_undir_edges']} "
        f"-> R6={per_head_hiv['rank6_50shard']['crystal_1rtd_contact_audit']['n_total_active_undir_edges']} | "
        f"1RTD <8A (c>=0.15): R4={per_head_hiv['rank4_50shard']['crystal_1rtd_contact_audit']['active_esm_ge_0p15_frac_lt_8A']} "
        f"-> R6={per_head_hiv['rank6_50shard']['crystal_1rtd_contact_audit']['active_esm_ge_0p15_frac_lt_8A']}",
        flush=True,
    )
    return {
        "gene_id": "HIV1_RT",
        "N_taxa": N,
        "L_codons": L,
        "n_non_gap_codons": n_obs,
        "n_longitudinal_patient_cherries": len(cherries_nt),
        "rung3_hyphy_tree_1p_reference": {
            "c_tree_r3": c_r3,
            "tree_total_ll": tot_r3_ll,
            "tree_ll_per_codon": tot_r3_ll / L,
            "bic": bic_r3,
            "patient_cherries": ch_r3,
        },
        "rank4_50shard": per_head_hiv["rank4_50shard"],
        "rank6_50shard": per_head_hiv["rank6_50shard"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank4-ckpt", type=str, default=str(THIS_DIR / "local_ckpts" / "hyphaeon_gen_v4_rung4_sparsej_best.pt"))
    ap.add_argument("--rank6-ckpt", type=str, required=True)
    ap.add_argument("--val-shard-002-pt", type=str, default=str(THIS_DIR / "local_stageb_full" / "v4_stageb_val_shard_002.npz.pt"))
    ap.add_argument("--val-shard-001-pt", type=str, default=str(THIS_DIR / "local_stageb_full" / "v4_stageb_val_shard_001.npz.pt"))
    ap.add_argument("--out-dir", type=str, default=str(THIS_DIR / "prod_50shard"))
    ap.add_argument("--n-bridges", type=int, default=64)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--skip-test100", action="store_true")
    ap.add_argument("--device", type=str, default="")
    args = ap.parse_args()

    dev = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading Rank-4 & Rank-6 Checkpoints on {dev} ===", flush=True)
    r3_model, r4_head_4, r4_head_6, cal, _, r6_cfg, m_max, arch_manifest = build_models_and_manifest(
        Path(args.rank4_ckpt), Path(args.rank6_ckpt), dev
    )

    # 1) Unseen TOGA Validation (`val_shard_002.npz`)
    print("\n=== [1/3] Evaluating Unseen TOGA Validation (`val_shard_002.npz`, 256 Unseen Mammalian Genes) ===", flush=True)
    val002_res = eval_unseen_toga_val_shard(r4_head_4, r4_head_6, Path(args.val_shard_002_pt), dev, m_max=m_max)
    val_payload: Dict[str, Any] = {
        "schema": "hyphaeon_rank6_50shard_unseen_toga_val_v1",
        "rank4_ckpt": str(Path(args.rank4_ckpt).resolve()),
        "rank6_ckpt": str(Path(args.rank6_ckpt).resolve()),
        "architecture_parameter_manifest": arch_manifest,
        "unseen_val_shard_002": val002_res,
    }
    if Path(args.val_shard_001_pt).exists():
        val_payload["val_shard_001_crosscheck"] = eval_unseen_toga_val_shard(
            r4_head_4, r4_head_6, Path(args.val_shard_001_pt), dev, m_max=m_max
        )
    dump_strict_json(val_payload, out_dir / "toga_unseen_val_shard_002.json")
    print("  val_shard_002 Rank-4:", json.dumps(val002_res["rank4_50shard"]), flush=True)
    print("  val_shard_002 Rank-6:", json.dumps(val002_res["rank6_50shard"]), flush=True)

    # 2) Case Studies: TPK1, FOXP3, HIV-1 RT
    print("\n=== [2/3] Evaluating TPK1 (16 sisters), FOXP3 (20 sisters + 45 ClinVar), and HIV-1 RT (N=476, L=335) ===", flush=True)
    tf_cases = evaluate_tpk1_and_foxp3(
        r3_model, r4_head_4, r4_head_6, cal, r6_cfg, m_max, dev, n_bridges=args.n_bridges
    )
    hiv_case = evaluate_hiv1_rt(
        r3_model, r4_head_4, r4_head_6, cal, r6_cfg, m_max, dev, n_bridges=args.n_bridges
    )
    cases_payload = {
        "schema": "hyphaeon_rank6_50shard_case_studies_v1",
        "rank4_ckpt": str(Path(args.rank4_ckpt).resolve()),
        "rank6_ckpt": str(Path(args.rank6_ckpt).resolve()),
        "architecture_parameter_manifest": arch_manifest,
        "tpk1": tf_cases["tpk1"],
        "foxp3": tf_cases["foxp3"],
        "hiv1_rt": hiv_case,
    }
    dump_strict_json(cases_payload, out_dir / "case_studies_tpk1_foxp3_hiv1rt.json")

    # 3) 100-Gene Test Panel (`78` `<30%`-ID clusters)
    if not args.skip_test100:
        print(f"\n=== [3/3] Evaluating 100-Gene Test Panel (78 <30%-ID Clusters, {args.n_bridges} Bridges) ===", flush=True)
        test100_payload = evaluate_100gene_test_panel(
            r3_model, r4_head_4, r4_head_6, cal, r6_cfg, m_max, dev,
            n_bridges=args.n_bridges, n_workers=args.n_workers, n_boot=args.n_boot,
        )
        test100_payload["rank4_ckpt"] = str(Path(args.rank4_ckpt).resolve())
        test100_payload["rank6_ckpt"] = str(Path(args.rank6_ckpt).resolve())
        test100_payload["architecture_parameter_manifest"] = arch_manifest
        dump_strict_json(test100_payload, out_dir / "test100_78cluster_phylo_and_wcherry.json")
        print("  SAVED 100-gene test panel JSON ->", out_dir / "test100_78cluster_phylo_and_wcherry.json", flush=True)


if __name__ == "__main__":
    main()
