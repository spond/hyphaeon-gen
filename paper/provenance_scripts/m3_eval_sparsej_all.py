#!/usr/bin/env python3
"""Overnight Task 1A Evaluation Suite: Full Locked Benchmarks for Rung 4 Sparse-J (m3_eval_sparsej_all.py).

Evaluates Rung 4 Sparse-J (Pure-Pairwise Sparse Potts + Site-Field Attenuation rho_i, ZERO Global Cliff) across:
1. TPK1 (L=243) & FOXP3 (L=431) complete ladder:
   - Exact NJ & Newick tree LogL (Rung 0 -> Rung 2a -> Rung 3)
   - Exact 61-state MultiHit Hobolth-Stone coupled path-integral LogL for Rung 4 Sparse-J
   - 1-scalar tree multiplier refit (lambda_r4) + Ancestral-root 64-taxon Gillespie simulations
   - Unconditioned de novo stationary equilibrium sampling (s ~ pi_theta(s), 0 natural residues copied)
     + float32 ESMFold 3D foldability & float32 ESM-2 (650M) masked PLL on TPK1 & FOXP3 Forkhead
   - Pure-Delta-E ClinVar & DMS variant scores
2. Held-out <30%-ID test corpus (1,129 genes) LCO path-integral + 30-gene ancestral-root simulations
   (1st-order JSD/AA-div/Grantham + 2nd-order APC S_ij, 400-dim C_ij, sister cherries + 61^L DB check)
3. Unsupervised ClinVar GRCh38 (85,955 missense variants, pure -Delta E) + 480 / 28 unseen mammalian CPD rescue
4. Human ProteinGym v1.3 (66 DMS assays, pure +Delta E single-mutant, multi-mutant, and contact epistasis)

Saves complete results to `eval_sparsej_all.json`.
"""

import argparse
import csv
import gc
import gzip
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import spearmanr

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
for _cand in (
    THIS_DIR.parent / "v4",
    THIS_DIR.parent / "scripts",
    THIS_DIR.parent.parent / "v4",
    THIS_DIR.parent.parent / "scripts",
    THIS_DIR.parent,
    THIS_DIR.parent.parent,
    Path(os.path.expanduser("~/hyphaeon_gen_toga/v4_overnight")),
    Path(os.path.expanduser("~/hyphaeon_gen_toga/v4")),
    Path(os.path.expanduser("~/hyphaeon_gen_toga/scripts")),
    Path(os.path.expanduser("~/hyphaeon_gen_toga")),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from m3_eval_mg94_test1_physics_sim import parse_simple_newick  # noqa: E402
from m3_eval_rung4_second_order import extract_disjoint_cherries, summarize_delta_array  # noqa: E402
from m3_train_rung4_sparsej import (  # noqa: E402
    eval_path_integral_sparsej_gene,
    prune_record_graph_inplace,
)
from m3_v4_eval_all import (  # noqa: E402
    AA3_TO_1,
    P_MISSENSE_RE,
    _hobolth_stone_site_cache,
    _match_target_to_hg38,
    _parse_mutants,
    auprc_score,
    auroc_score,
    build_second_order_pair_sets,
    codons_to_aa_str,
    compute_esm2_650m_pll_float32,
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
    write_json_atomic,
)
from m3_v4_step2a_train_rung3 import (  # noqa: E402
    attach_gene_qmut_matrices,
    eval_rung0_felsenstein_full64,
    eval_rung2a_felsenstein,
    evaluate_rung3_split,
    load_or_build_v4_gene_records,
)
from m3_v4_step2b_train_rung4 import (  # noqa: E402
    build_gene_rung4_stageb_record,
    sample_gene_bridges_v4_cpu,
)
from sparsej_primitives import (  # noqa: E402
    AA_ORDER,
    AA_TO_IDX,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    HyphAeonGenV4Rung3,
    SparseJRung4Head,
    build_leaf_liks,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
    felsenstein_tree_lls_torch,
    install_numpy_pickle_shim,
    load_pretrained_aeon,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    run_ancestral_posterior_coupled_mh,
    select_k_dispersed_medoids,
    tighten_candidate_graph,
)


def load_sparsej_models(
    r3_ckpt_path: str,
    r4_ckpt_path: str,
    aeon_src: str,
    device: torch.device,
) -> Tuple[HyphAeonGenV4Rung3, SparseJRung4Head, dict, dict, float]:
    install_numpy_pickle_shim()
    r3_ck = torch.load(r3_ckpt_path, map_location="cpu", weights_only=False)
    r4_ck = torch.load(r4_ckpt_path, map_location="cpu", weights_only=False)

    cal = dict(r4_ck.get("calib", r3_ck["calib"]))
    cfg = r4_ck.get("cfg", r3_ck["cfg"])
    m_max = float(r4_ck.get("m_max", r3_ck.get("m_max", 15.0)))
    r4_cfg = r4_ck["r4_cfg"]

    aeon, _ = load_pretrained_aeon(aeon_src, cfg=cfg, wt_path=None, unfreeze_top_layers=False)
    r3_model = HyphAeonGenV4Rung3(
        aeon,
        beta_0=cal["beta_0"],
        c_tree=cal["c_tree"],
        kappa_0=cal["kappa_0"],
        delta_2h=cal["delta_2h"],
        delta_3h=cal["delta_3h"],
        m_max=m_max,
    ).to(device)
    r3_sd = r4_ck.get("r3_state_dict", r3_ck["state_dict"])
    r3_model.load_state_dict({k: v.to(device) for k, v in r3_sd.items()}, strict=True)
    r3_model.eval()

    variant = str(r4_cfg.get("variant", ""))
    rank = int(r4_cfg.get("rank", 4))
    if "rank6" in variant or rank >= 6:
        for _r6_dir in (
            Path(__file__).resolve().parent.parent / "v4_rank6_distill",
            Path(__file__).resolve().parent.parent.parent / "v4_rank6_distill",
            Path(os.path.expanduser("~/hyphaeon_gen_toga/v4_rank6_distill")),
        ):
            if _r6_dir.is_dir() and str(_r6_dir) not in sys.path:
                sys.path.insert(0, str(_r6_dir))
                break
        from rank6_distill_primitives import SparseJRung4Rank6Head as _R6Head
        r4_head = _R6Head(
            in_dim=r4_cfg["in_dim"],
            node_dim=r4_cfg.get("node_dim", 64),
            edge_feat_dim=r4_cfg.get("edge_feat_dim", 6),
            rank=rank,
            init_gate_bias=r4_cfg.get("init_gate_bias", 0.25),
            rho_hidden=r4_cfg.get("rho_hidden", 32),
            rho_min=r4_cfg.get("rho_min", 0.55),
            rho_max=r4_cfg.get("rho_max", 1.05),
        ).to(device)
    else:
        r4_head = SparseJRung4Head(
            in_dim=r4_cfg["in_dim"],
            node_dim=r4_cfg.get("node_dim", 64),
            edge_feat_dim=r4_cfg.get("edge_feat_dim", 6),
            rank=rank,
            init_gate_bias=r4_cfg.get("init_gate_bias", 0.25),
            rho_hidden=r4_cfg.get("rho_hidden", 32),
            rho_min=r4_cfg.get("rho_min", 0.55),
            rho_max=r4_cfg.get("rho_max", 1.05),
        ).to(device)
    r4_head.load_state_dict({k: v.to(device) for k, v in r4_ck["r4_state_dict"].items()}, strict=True)
    r4_head.eval()
    return r3_model, r4_head, cal, r4_cfg, m_max


@torch.no_grad()
def infer_full_gene_sparsej_landscape(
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
    r4_head: SparseJRung4Head,
    cal: dict,
    r4_cfg: dict,
    m_max: float,
    device: torch.device,
) -> dict:
    """Infer full-alignment Rung 2a, Rung 3, and Pure-Pairwise Rung 4 Sparse-J energy landscape."""
    cod = enc_codons.astype(np.int64)
    aas = enc_aas.astype(np.int64)
    dmat = dist_mat.astype(np.float64)
    L, _ = cod.shape

    es_p, ed_p, er_p, ef_p, n_orig_u, n_cand_u = tighten_candidate_graph(
        L,
        edge_src,
        edge_dst,
        edge_rev,
        edge_feat,
        k_esm_lr=int(r4_cfg.get("k_esm_lr", 6)),
        k_coevo_lr=int(r4_cfg.get("k_coevo_lr", 4)),
        coevo_z_min=float(r4_cfg.get("coevo_z_min", 2.0)),
    )

    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    log_pi_aa = np.log(np.maximum(pi_aa, 1e-12))
    _, Q_syn, Q_nsyn, qmut_db = build_multihit_qmut(
        pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    assert qmut_db < 1e-14

    f_esm_t = torch.from_numpy(f_esm.astype(np.float32))
    sig_t = torch.from_numpy(sigma_esm.astype(np.float32))
    lpaa_t = torch.from_numpy(log_pi_aa.astype(np.float32))

    enc = r3_model.encode_clade(cod, aas, dmat, f_esm_t, sig_t, lpaa_t)
    w_esm = enc["w_esm"].cpu().numpy().astype(np.float64)
    w_r2a = float(cal["beta_0"]) * w_esm
    w_r3 = enc["w_site"].cpu().numpy().astype(np.float64)
    alpha_r3 = enc["alpha_site"].cpu().numpy().astype(np.float64)
    omega_r3 = enc["omega_e"].cpu().numpy().astype(np.float64)
    beta_i = enc["beta_i"].cpu().numpy().astype(np.float64)
    eta_i = enc["eta_i"].cpu().numpy().astype(np.float64)

    pi_site_t = compute_equilibrium_aa_marginal_torch(
        enc["w_site"], torch.from_numpy(pi_cf.astype(np.float32)).to(device), r3_model.codon_to_aa
    )
    src_t = torch.from_numpy(es_p.astype(np.int64)).to(device)
    dst_t = torch.from_numpy(ed_p.astype(np.int64)).to(device)
    ef_t = torch.from_numpy(ef_p.astype(np.float32)).to(device)

    try:
        hout = r4_head(enc["site_feat"], src_t, dst_t, ef_t, pi_site=pi_site_t, w_site=enc["w_site"])
    except TypeError:
        hout = r4_head(enc["site_feat"], src_t, dst_t, ef_t, pi_site=pi_site_t)
    alpha_e = hout["alpha_e"].cpu().numpy().astype(np.float64)
    u_fac = hout["u_fac"].cpu().numpy().astype(np.float64)
    rho_i = hout["rho_i"].cpu().numpy().astype(np.float64)
    deg_act = hout["deg_active_i"].cpu().numpy().astype(np.float64)
    pi_site_np = pi_site_t.cpu().numpy().astype(np.float64)

    w_r4_unary = rho_i[:, None] * w_r3  # [L, 20]: attenuated unary field

    nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
    pair_map: Dict[Tuple[int, int], np.ndarray] = {}
    max_sym_err = 0.0
    n_active_undir = 0
    j_fros_all, j_fros_act = [], []

    seen = set()
    for ef_i in range(len(es_p)):
        eb_i = int(er_p[ef_i])
        if (ef_i, eb_i) in seen or (eb_i, ef_i) in seen:
            continue
        seen.add((ef_i, eb_i))
        a, b = int(es_p[ef_i]), int(ed_p[ef_i])
        J_ab = np.einsum("r,ra,rb->ab", alpha_e[ef_i], u_fac[a], u_fac[b])
        J_ba = np.einsum("r,rb,ra->ba", alpha_e[eb_i], u_fac[b], u_fac[a])
        max_sym_err = max(max_sym_err, float(np.max(np.abs(J_ab - J_ba.T))))
        J_sym = 0.5 * (J_ab + J_ba.T)
        fro = float(np.linalg.norm(J_sym))
        j_fros_all.append(fro)
        if fro > 0.0:
            n_active_undir += 1
            j_fros_act.append(fro)
            nbrs[a].append((b, J_sym))
            nbrs[b].append((a, J_sym.T))
            pair_map[(a, b)] = J_sym
            pair_map[(b, a)] = J_sym.T

    # K=4 dispersed medoid average pairwise context field for permutation-invariant 1-scalar lambda_r4 refit
    med_idxs = select_k_dispersed_medoids(dmat, cod, k=4)
    ctx_med_bar = np.zeros((L, 20), dtype=np.float64)
    for m_idx in med_idxs:
        m_aa = aas[:, m_idx].copy()
        if np.any(m_aa >= 20):
            m_aa[m_aa >= 20] = np.argmax(pi_site_np[m_aa >= 20], axis=-1)
        for ii in range(L):
            for jj, Jm in nbrs[ii]:
                ctx_med_bar[ii] += Jm[:, int(m_aa[jj])] / float(len(med_idxs))
    w_eff_medoid = w_r4_unary + ctx_med_bar

    hg38_raw_aa = aas[:, 0].copy()
    med0_aa = aas[:, med_idxs[0]].copy()
    if np.any(med0_aa >= 20):
        med0_aa[med0_aa >= 20] = np.argmax(pi_site_np[med0_aa >= 20], axis=-1)
    hg38_complete_aa = np.where(hg38_raw_aa < 20, hg38_raw_aa, med0_aa)

    ctx_hg38 = np.zeros((L, 20), dtype=np.float64)
    for ii in range(L):
        for jj, Jm in nbrs[ii]:
            if hg38_raw_aa[jj] < 20:
                ctx_hg38[ii] += Jm[:, int(hg38_raw_aa[jj])]
    w_loc_hg38 = w_r4_unary + ctx_hg38

    e_wt_hg38 = float(np.sum(w_r4_unary[np.arange(L), hg38_complete_aa])) + sum(
        0.5 * float(Jm[int(hg38_complete_aa[ii]), int(hg38_complete_aa[jj])])
        for ii in range(L) for jj, Jm in nbrs[ii]
    )

    return {
        "L_core": L,
        "pi_pos": pi_pos,
        "pi_cf": pi_cf,
        "pi_aa": pi_aa,
        "log_pi_aa": log_pi_aa,
        "Q_syn": Q_syn,
        "Q_nsyn": Q_nsyn,
        "f_esm": f_esm.astype(np.float64),
        "w_esm": w_esm,
        "w_r2a": w_r2a,
        "w_r3": w_r3,
        "rho_i": rho_i,
        "w_r4_unary": w_r4_unary,
        "w_eff_medoid": w_eff_medoid,
        "alpha_r3": alpha_r3,
        "omega_r3": omega_r3,
        "beta_i": beta_i,
        "eta_i": eta_i,
        "pi_site": pi_site_np,
        "edge_src_pruned": es_p,
        "edge_dst_pruned": ed_p,
        "edge_rev_pruned": er_p,
        "edge_feat_pruned": ef_p,
        "nbrs": nbrs,
        "pair_map": pair_map,
        "n_orig_undir_edges": n_orig_u,
        "n_undir_edges": n_cand_u,
        "n_active_undir_edges": n_active_undir,
        "cand_undir_per_site": n_cand_u / float(max(L, 1)),
        "active_undir_per_site": n_active_undir / float(max(L, 1)),
        "active_partners_per_site": 2.0 * n_active_undir / float(max(L, 1)),
        "sparse_zero_frac": 1.0 - (n_active_undir / float(max(n_cand_u, 1))),
        "overall_sparsity_vs_v4_orig": 1.0 - (n_active_undir / float(max(n_orig_u, 1))),
        "mean_J_fro": float(np.mean(j_fros_all)) if j_fros_all else 0.0,
        "mean_J_fro_active": float(np.mean(j_fros_act)) if j_fros_act else 0.0,
        "mean_rho_all": float(np.mean(rho_i)),
        "mean_rho_coupled": float(np.mean(rho_i[deg_act > 0])) if np.any(deg_act > 0) else 1.0,
        "max_sym_err": max_sym_err,
        "hg38_raw_aa": hg38_raw_aa,
        "hg38_complete_aa": hg38_complete_aa,
        "ctx_hg38": ctx_hg38,
        "w_loc_hg38": w_loc_hg38,
        "e_wt_hg38": e_wt_hg38,
    }


def refit_rung4_scalar_tree_multiplier(
    cod: np.ndarray,
    tspec: dict,
    land: dict,
    c_r3_ref: float,
    m_max: float,
    device: torch.device,
    fit_r3_baseline: bool = True,
) -> Tuple[float, float]:
    """Refit the 1 scalar tree multiplier lambda_r4 via exact 64-taxon pseudolikelihood Felsenstein MLE.

    Returns (c_r4, lambda_r4 = c_r4 / c_r3_ref).
    When fit_r3_baseline=True (on 30-gene corpus where Rung 3 uses fixed global c_tree), computes the exact
    1-scalar rate ratio c_r4_mle / c_r3_mle and scales c_r3_ref so only the Rung-4-vs-Rung-3 exit-rate shift is adjusted.
    """
    N = cod.shape[1]
    c2a_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)
    leaf_all = build_leaf_liks(torch.from_numpy(cod), [np.ones(N, dtype=bool)], torch.float32, device)
    Qs_t = torch.from_numpy(land["Q_syn"].astype(np.float32)).to(device)
    Qn_t = torch.from_numpy(land["Q_nsyn"].astype(np.float32)).to(device)
    picf_t = torch.from_numpy(land["pi_cf"].astype(np.float32)).to(device)
    a_t = torch.from_numpy(land["alpha_r3"].astype(np.float32)).to(device)
    o_t = torch.from_numpy(land["omega_r3"].astype(np.float32)).to(device)
    w_eff_t = torch.from_numpy(land["w_eff_medoid"].astype(np.float32)).to(device)

    def nll_for(w_t: torch.Tensor, lc: float) -> float:
        with torch.no_grad():
            ll = felsenstein_tree_lls_torch(
                Qs_t, Qn_t, picf_t, w_t, a_t, o_t, c2a_t, leaf_all, math.exp(float(lc)), tspec, m_max=m_max
            )[0].sum().item()
            return -float(ll)

    res4 = minimize_scalar(
        lambda lc: nll_for(w_eff_t, lc),
        bounds=(math.log(0.1), math.log(10.0)),
        method="bounded",
        options={"xatol": 1e-3},
    )
    c4_mle = math.exp(float(res4.x))

    if not fit_r3_baseline:
        lam = c4_mle / max(c_r3_ref, 1e-8)
        return c4_mle, lam

    w3_t = torch.from_numpy(land["w_r3"].astype(np.float32)).to(device)
    res3 = minimize_scalar(
        lambda lc: nll_for(w3_t, lc),
        bounds=(math.log(0.1), math.log(10.0)),
        method="bounded",
        options={"xatol": 1e-3},
    )
    c3_mle = math.exp(float(res3.x))
    lam = float(np.clip(c4_mle / max(c3_mle, 1e-8), 0.5, 2.0))
    return float(lam * c_r3_ref), lam


def verify_gene_61L_db_sparsej(land: dict, m_max: float, rng: np.random.Generator, n_moves: int = 34) -> float:
    """Verify exact 61^L MultiHit detailed balance (<1e-12) under Rung 4 Sparse-J (rho_i * w_i + J_ij)."""
    L = land["L_core"]
    w_u = land["w_r4_unary"]
    a_v = land["alpha_r3"]
    o_v = land["omega_r3"]
    nbrs = land["nbrs"]
    Q_nsyn = land["Q_nsyn"]
    log_pi_cf = np.log(np.maximum(land["pi_cf"], 1e-300))

    def full_E(c_seq: np.ndarray) -> float:
        aa = CODON_TO_AA_NP[c_seq]
        e = float(np.sum(w_u[np.arange(L), aa]))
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
        qf = a_v[pos] * o_v[pos] * Q_nsyn[co, cn] * float(phi_cap_np(de, m_max=m_max))
        qb = a_v[pos] * o_v[pos] * Q_nsyn[cn, co] * float(phi_cap_np(-de, m_max=m_max))
        err = abs(
            (float(np.sum(log_pi_cf[c_seq])) + e_cur + math.log(max(qf, 1e-300)))
            - (float(np.sum(log_pi_cf[c_alt])) + e_new + math.log(max(qb, 1e-300)))
        )
        max_err = max(max_err, err)
        c_seq = c_alt
        e_cur = e_new
    return max_err


def _eval_hobolth_stone_sparsej_cherries(
    land: dict,
    enc_codons: np.ndarray,
    dist_mat: np.ndarray,
    c_tree: float,
    m_max: float,
    n_bridges: int = 64,
) -> dict:
    """Exact 61-state MultiHit Hobolth-Stone coupled path-integral across 16 stratified cherries for Sparse-J."""
    L, N = enc_codons.shape
    iu, ju = np.triu_indices(N, k=1)
    dists = dist_mat[iu, ju]
    rng_p = np.random.default_rng(42)
    cherries = []
    for pool, need in (
        (np.nonzero(dists <= 0.15)[0], 5),
        (np.nonzero((dists > 0.15) & (dists <= 0.35))[0], 6),
        (np.nonzero(dists > 0.35)[0], 5),
    ):
        if pool.size > 0:
            for p in rng_p.choice(pool, size=min(need, pool.size), replace=False).tolist():
                cherries.append((float(c_tree * max(dists[p], 1e-5)), int(iu[p]), int(ju[p])))

    w0 = land["w_r3"]          # Rung 3 proposal unary field
    w_att = land["w_r4_unary"] # Sparse-J attenuated unary field rho_i * w_r3
    a0 = land["alpha_r3"]
    o0 = land["omega_r3"]
    Q_syn = land["Q_syn"]
    Q_nsyn = land["Q_nsyn"]
    q_nsyn_aa = Q_nsyn @ CODON_TO_AA_ONEHOT
    nbrs = land["nbrs"]

    w_c = w0[:, CODON_TO_AA_NP]
    pi_b = land["pi_cf"][None, :] * np.exp(w_c - np.max(w_c, axis=-1, keepdims=True))
    pi_b /= pi_b.sum(axis=-1, keepdims=True)
    delta_c = w_c[:, None, :] - w_c[:, :, None]
    Q0_b = a0[:, None, None] * (Q_syn[None, :, :] + o0[:, None, None] * Q_nsyn[None, :, :] * phi_cap_np(delta_c, m_max=m_max))
    idx61 = np.arange(61)
    Q0_b[:, idx61, idx61] = -Q0_b.sum(axis=-1)
    sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
    isq_pi = 1.0 / sq_pi
    S0_b = 0.5 * ((sq_pi[:, :, None] * Q0_b * isq_pi[:, None, :]) + (sq_pi[:, :, None] * Q0_b * isq_pi[:, None, :]).transpose(0, 2, 1))
    evals0_b, evecs0_b = np.linalg.eigh(S0_b)
    evals0_b = np.minimum(evals0_b, 0.0)

    rng_hs = np.random.default_rng(2027)
    ll_r3_cond = 0.0
    ll_r3_stat = 0.0
    delta_pi_tot = 0.0
    n_pairs_obs = 0
    ess_list = []

    for T, ti, tj in cherries:
        cx_all = enc_codons[:, ti]
        cy_all = enc_codons[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = len(valid)
        if Lv == 0:
            continue
        n_pairs_obs += Lv
        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w0_v, watt_v, a_v, o_v = w0[valid], w_att[valid], a0[valid], o0[valid]
        ao_v = a_v * o_v
        cx_v, cy_v = cx_all[valid].astype(np.int64), cy_all[valid].astype(np.int64)
        ll_r3_stat += float(np.sum(np.log(np.maximum(pi_b[valid, cx_v], 1e-300))))

        exp_tlam = np.exp(T * evals0_b[valid])
        u_cx = evecs0_b[valid, cx_v, :]
        u_cy = evecs0_b[valid, cy_v, :]
        p_ab_vec = isq_pi[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq_pi[valid, cy_v]
        caches = [_hobolth_stone_site_cache(Q0_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi])) for vi in range(Lv)]
        ll_r3_cond += sum(c["log_p_ab"] for c in caches)

        def calc_wloc_and_dlam(c_cur, aa_cur):
            w_loc = watt_v.copy()
            for ii in range(Lv):
                for jj, Jm in nbr_v[ii]:
                    w_loc[ii] += Jm[:, int(aa_cur[jj])]
            de = w_loc - w_loc[np.arange(Lv), aa_cur][:, None]
            dw0 = w0_v - w0_v[np.arange(Lv), aa_cur][:, None]
            q_aa = q_nsyn_aa[c_cur]
            dl = float(np.sum(ao_v * np.sum(q_aa * (phi_cap_np(de, m_max=m_max) - phi_cap_np(dw0, m_max=m_max)), axis=-1)))
            return w_loc, dl

        lws = np.zeros(n_bridges, dtype=np.float64)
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
            aa_cur = CODON_TO_AA_NP[c_cur]
            w_loc, dlam = calc_wloc_and_dlam(c_cur, aa_cur)
            lw, t_prev = 0.0, 0.0
            for tc, si, co, cn in jmps:
                if tc > t_prev:
                    lw -= (tc - t_prev) * dlam
                t_prev = tc
                ao, an = int(CODON_TO_AA_NP[co]), int(CODON_TO_AA_NP[cn])
                c_cur[si] = cn
                if ao != an:
                    de_j = float(w_loc[si, an] - w_loc[si, ao])
                    dw0_j = float(w0_v[si, an] - w0_v[si, ao])
                    lw += float(log_phi_cap_np(de_j, m_max=m_max)) - float(log_phi_cap_np(dw0_j, m_max=m_max))
                    aa_cur[si] = an
                w_loc, dlam = calc_wloc_and_dlam(c_cur, aa_cur)
            if T > t_prev:
                lw -= (T - t_prev) * dlam
            lws[m] = lw

        d_est = float(scipy_logsumexp(lws) - math.log(n_bridges))
        delta_pi_tot += d_est
        wn = np.exp(lws - scipy_logsumexp(lws))
        ess_list.append(float(1.0 / np.sum(wn * wn)))

    return {
        "n_bridges": n_bridges,
        "n_cherry_codon_obs": n_pairs_obs,
        "r3_cherry_cond_ll_per_codon": ll_r3_cond / max(n_pairs_obs, 1),
        "r3_cherry_joint_ll_per_codon": (ll_r3_stat + ll_r3_cond) / max(n_pairs_obs, 1),
        "r4_hobolth_stone_delta_total_nats": delta_pi_tot,
        "r4_hobolth_stone_delta_per_codon": delta_pi_tot / max(n_pairs_obs, 1),
        "r4_cherry_cond_ll_per_codon": (ll_r3_cond + delta_pi_tot) / max(n_pairs_obs, 1),
        "r4_cherry_joint_ll_per_codon": (ll_r3_stat + ll_r3_cond + delta_pi_tot) / max(n_pairs_obs, 1),
        "mean_ESS": float(np.mean(ess_list)) if ess_list else float(n_bridges),
    }


def _score_case_study_variants_sparsej(land: dict, enc_codons: np.ndarray, clinvar_rows: list, pg_rows: list) -> dict:
    x0_aa = CODON_TO_AA_NP[np.where(enc_codons[:, 0] < 61, enc_codons[:, 0], 0)]
    w_loc_wt = land["w_loc_hg38"]

    def eval_single_scores(field_2d: np.ndarray) -> dict:
        def mut_de(ci: int, alt_i: int) -> float:
            wt_i = int(x0_aa[ci])
            return float(field_2d[ci, alt_i] - field_2d[ci, wt_i])

        y_cv = np.array([r["label"] for r in clinvar_rows], dtype=np.int32)
        s_cv = np.array([-mut_de(int(r["core_idx"]), int(r["alt_idx"])) for r in clinvar_rows], dtype=np.float64)
        am_sub = [(r["label"], r["am_score"], sc) for r, sc in zip(clinvar_rows, s_cv) if r.get("am_score") is not None]

        y_pg = np.array([r["dms_score"] for r in pg_rows], dtype=np.float64)
        s_pg = np.array([mut_de(int(r["core_idx"]), int(r["alt_idx"])) for r in pg_rows], dtype=np.float64)
        dms_rho = float(spearmanr(s_pg, y_pg).statistic) if len(y_pg) >= 3 and np.std(s_pg) > 1e-12 else None

        res = {
            "clinvar_n": len(y_cv),
            "clinvar_auroc": auroc_score(y_cv, s_cv) if len(y_cv) >= 2 else None,
            "clinvar_auprc": auprc_score(y_cv, s_cv) if len(y_cv) >= 2 else None,
            "dms_n": len(y_pg),
            "dms_spearman": dms_rho,
        }
        if am_sub:
            ya = np.array([a[0] for a in am_sub], dtype=np.int32)
            sa = np.array([a[1] for a in am_sub], dtype=np.float64)
            sm = np.array([a[2] for a in am_sub], dtype=np.float64)
            res["am_matched_n"] = len(am_sub)
            res["am_auroc_on_matched"] = auroc_score(ya, sa)
            res["model_auroc_on_matched"] = auroc_score(ya, sm)
        return res

    return {
        "ESM2_K4_Dispersed_ZS": eval_single_scores(land["f_esm"]),
        "Rung2a_MultiHit_K4ESM2_PureDE": eval_single_scores(land["w_r2a"]),
        "Rung3_HyphAeon_V4_PureDE": eval_single_scores(land["w_r3"]),
        "Rung4_HyphAeon_SparseJ_PureDE": eval_single_scores(w_loc_wt),
    }


def evaluate_denovo_foldability_sparsej(
    case_bundles: Dict[str, dict],
    esmfold_cache_dir: Path,
    device: torch.device,
    n_denovo: int = 8,
    mh_sweeps_per_site: int = 50,
    seed_base: int = 202700,
    skip_esmfold: bool = False,
) -> dict:
    print("\n=== Unconditioned De Novo Stationary Equilibrium (Sparse-J) + ESMFold 3D Foldability ===", flush=True)
    t0 = time.time()
    region_specs = [
        ("tpk1", "tpk1", slice(0, 243)),
        ("foxp3_forkhead", "foxp3", slice(336, 421)),
    ]
    denovo_models = [
        "Rung0_MultiHit",
        "Rung2a_MultiHit_K4ESM2",
        "Rung3_HyphAeon_V4_Site",
        "Rung4_HyphAeon_SparseJ",
    ]

    sampled_regions: Dict[str, dict] = {}
    all_fold_seqs: List[str] = []

    for reg_idx, (reg_key, pref, fold_slice) in enumerate(region_specs):
        b = case_bundles[pref]
        land = b["land"]
        cod_nat = b["cod"]
        L_full = land["L_core"]

        wt_full_seq = codons_to_aa_str(cod_nat[:, 0])
        wt_fold_seq = codons_to_aa_str(cod_nat[fold_slice, 0])
        assert "-" not in wt_fold_seq
        all_fold_seqs.append(wt_fold_seq)

        pi_r0 = compute_site_equilibrium_codons(np.zeros((L_full, 20), dtype=np.float64), land["pi_cf"])
        pi_r2a = compute_site_equilibrium_codons(land["w_r2a"], land["pi_cf"])
        pi_r3 = compute_site_equilibrium_codons(land["w_r3"], land["pi_cf"])

        groups: Dict[str, List[dict]] = {m: [] for m in denovo_models}
        for m_idx, mname in enumerate(denovo_models):
            rng = np.random.default_rng(seed_base + reg_idx * 1000 + m_idx * 100)
            for s_idx in range(n_denovo):
                mh_info = None
                if mname == "Rung0_MultiHit":
                    c_draw = sample_categorical_rows(pi_r0, rng)
                elif mname == "Rung2a_MultiHit_K4ESM2":
                    c_draw = sample_categorical_rows(pi_r2a, rng)
                elif mname == "Rung3_HyphAeon_V4_Site":
                    c_draw = sample_categorical_rows(pi_r3, rng)
                elif mname == "Rung4_HyphAeon_SparseJ":
                    c_init_r3 = sample_categorical_rows(pi_r3, rng)
                    c_draw, mh_info = run_stationary_coupled_mh(
                        c_init_r3,
                        land["w_r4_unary"],
                        land["nbrs"],
                        land["pi_cf"],
                        0.0,
                        1.0,
                        0.0,
                        n_steps=mh_sweeps_per_site * L_full,
                        rng=rng,
                    )
                else:
                    raise ValueError(mname)

                full_aa_seq = codons_to_aa_str(c_draw)
                fold_aa_seq = codons_to_aa_str(c_draw[fold_slice])
                full_seq_id = float(sum(a == b for a, b in zip(full_aa_seq, wt_full_seq)) / len(wt_full_seq))
                rec = {
                    "sample_idx": int(s_idx),
                    "seq": fold_aa_seq,
                    "sha16": seq_sha16(fold_aa_seq),
                    "full_protein_seq_id_to_hg38": full_seq_id,
                    "natural_residues_copied": 0,
                }
                if mh_info is not None:
                    rec["mh_steps"] = mh_info["n_steps"]
                    rec["mh_acc_rate"] = mh_info["acc_rate"]
                    rec["mh_e_init"] = mh_info["e_init"]
                    rec["mh_e_final"] = mh_info["e_final"]
                    rec["mh_delta_e_relaxation"] = mh_info["delta_e_relaxation"]
                groups[mname].append(rec)
                all_fold_seqs.append(fold_aa_seq)

        sampled_regions[reg_key] = {
            "region": reg_key,
            "gene_prefix": pref,
            "L_full": L_full,
            "L_folded": len(wt_fold_seq),
            "fold_codon_range": [int(fold_slice.start or 0), int(fold_slice.stop or L_full)],
            "wt": {
                "seq": wt_fold_seq,
                "sha16": seq_sha16(wt_fold_seq),
                "seq_identity": 1.0,
                "ca_rmsd": 0.0,
                "tm_score": 1.0,
            },
            "groups": groups,
        }

    pll_map = compute_esm2_650m_pll_float32(all_fold_seqs, device=device, batch_size=64)
    if not skip_esmfold:
        pdb_map = fold_sequences_esmfold_float32(all_fold_seqs, esmfold_cache_dir, device=device)
    else:
        pdb_map = {}

    for reg_key, reg_obj in sampled_regions.items():
        wt_seq = reg_obj["wt"]["seq"]
        reg_obj["wt"]["esm2_pll"] = pll_map[wt_seq]
        wt_coords = None
        if wt_seq in pdb_map:
            wt_coords, wt_bf = pdb_map[wt_seq]
            reg_obj["wt"]["mean_plddt"] = float(np.mean(wt_bf))

        summary: Dict[str, dict] = {}
        for mname in denovo_models:
            for rec in reg_obj["groups"][mname]:
                s = rec["seq"]
                rec["esm2_pll"] = pll_map[s]
                if not skip_esmfold:
                    coords, bf = pdb_map[s]
                    rec.update(compute_foldability_structure_metrics(s, wt_seq, coords, bf, wt_coords))
                else:
                    rec["seq_identity"] = float(sum(a == b for a, b in zip(s, wt_seq)) / len(wt_seq))
            summary[mname] = summarize_foldability_records(reg_obj["groups"][mname])
        reg_obj["summary"] = summary

        if not skip_esmfold:
            print(
                f"  [DeNovo {reg_key.upper()} (L={reg_obj['L_folded']}, WT pLDDT={reg_obj['wt']['mean_plddt']:.1f}, "
                f"WT PLL={reg_obj['wt']['esm2_pll']:.3f})]",
                flush=True,
            )
            for mname in denovo_models:
                sm = summary[mname]
                print(
                    f"    {mname:<26s} | SeqID={sm['seq_identity']['mean']:.3f} | "
                    f"pLDDT={sm['mean_plddt']['mean']:.2f} | RMSD={sm['ca_rmsd']['mean']:.2f}A | "
                    f"TM={sm['tm_score']['mean']:.3f} | TM>=0.7={sm['frac_tm_ge_07']:.2f} | PLL={sm['esm2_pll']['mean']:.3f}",
                    flush=True,
                )

    return {
        "protocol": "unconditioned_denovo_stationary_equilibrium_zero_natural_copied",
        "n_denovo_per_model": int(n_denovo),
        "rung4_mh_sweeps_per_site": int(mh_sweeps_per_site),
        "esmfold_model": "facebook/esmfold_v1_float32",
        "esm2_pll_model": "esm2_t33_650M_UR50D_float32",
        "elapsed_sec": round(time.time() - t0, 1),
        "regions": sampled_regions,
    }


def evaluate_part1_tpk1_foxp3_sparsej(
    case_dir: Path,
    esm_k4_dir: Path,
    esmfold_cache_dir: Path,
    r3_model: HyphAeonGenV4Rung3,
    r4_head: SparseJRung4Head,
    cal: dict,
    r4_cfg: dict,
    m_max: float,
    device: torch.device,
    n_hs_bridges: int = 64,
    n_sim_reps: int = 5,
    n_denovo: int = 8,
    mh_sweeps_per_site: int = 50,
    skip_esmfold: bool = False,
) -> dict:
    print("\n=== Task 1A Part 1: TPK1 (L=243) & FOXP3 (L=431) Complete Ladder (Sparse-J) ===", flush=True)
    t0 = time.time()
    c2a_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)
    results: dict = {}
    case_bundles: Dict[str, dict] = {}
    rng_sub = np.random.default_rng(12345)

    for pref in ("tpk1", "foxp3"):
        gt0 = time.time()
        npz = np.load(case_dir / pref / f"{pref}_bundle.npz")
        meta = json.loads((case_dir / pref / f"{pref}_meta.json").read_text())
        cod = npz["enc_codons"].astype(np.int64)
        aas = npz["enc_aas"].astype(np.int64)
        dmat = npz["dist_mat"].astype(np.float64)
        core_pos = npz["core_hg38_pos"].astype(np.int64)
        L, N = cod.shape

        ek = np.load(esm_k4_dir / f"esm2_k4_{meta['shard']}")
        p = f"g{meta['local_idx']:03d}_"
        f_esm = ek[p + "f_esm"].astype(np.float32)
        sig_esm = ek[p + "sigma_esm"].astype(np.float32)
        e_src, e_dst, e_rev, e_feat = ek[p + "edge_src"], ek[p + "edge_dst"], ek[p + "edge_rev"], ek[p + "edge_feat"]
        ek.close()

        land = infer_full_gene_sparsej_landscape(
            cod, aas, dmat, f_esm, sig_esm, e_src, e_dst, e_rev, e_feat,
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        case_bundles[pref] = {"land": land, "cod": cod, "meta": meta}

        root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
        tspec = compile_level_tree(root_id, ch_map, N, n_nodes)
        leaf_all = build_leaf_liks(torch.from_numpy(cod), [np.ones(N, dtype=bool)], torch.float32, device)
        Qs_t = torch.from_numpy(land["Q_syn"].astype(np.float32)).to(device)
        Qn_t = torch.from_numpy(land["Q_nsyn"].astype(np.float32)).to(device)
        picf_t = torch.from_numpy(land["pi_cf"].astype(np.float32)).to(device)
        ones_L = torch.ones(L, dtype=torch.float32, device=device)
        zeros_w = torch.zeros((L, 20), dtype=torch.float32, device=device)

        def tree_ll_for(w_t, a_t, o_t, ct: float) -> float:
            with torch.no_grad():
                return float(felsenstein_tree_lls_torch(Qs_t, Qn_t, picf_t, w_t, a_t, o_t, c2a_t, leaf_all, ct, tspec, m_max=m_max)[0].sum().item())

        ll_r0_0p = tree_ll_for(zeros_w, ones_L, torch.full((L,), float(cal["omega_0"]), device=device), float(cal["c_0"]))
        res_r0 = minimize(
            lambda x: -tree_ll_for(zeros_w, ones_L, torch.full((L,), math.exp(float(x[1])), device=device), math.exp(float(x[0]))),
            x0=[math.log(cal["c_0"]), math.log(cal["omega_0"])], method="Nelder-Mead", options={"maxiter": 45},
        )
        c_r0, om_r0 = math.exp(float(res_r0.x[0])), math.exp(float(res_r0.x[1]))
        ll_r0_2p = -float(res_r0.fun)

        w_r2a_t = torch.from_numpy(land["w_r2a"].astype(np.float32)).to(device)
        ll_r2a_0p = tree_ll_for(w_r2a_t, ones_L, ones_L, float(cal["c_tree"]))
        res_r2a = minimize_scalar(
            lambda lc: -tree_ll_for(w_r2a_t, ones_L, ones_L, math.exp(float(lc))),
            bounds=(math.log(0.1), math.log(10.0)), method="bounded", options={"xatol": 1e-3},
        )
        c_r2a, ll_r2a_1p = math.exp(float(res_r2a.x)), -float(res_r2a.fun)

        w_r3_t = torch.from_numpy(land["w_r3"].astype(np.float32)).to(device)
        a_r3_t = torch.from_numpy(land["alpha_r3"].astype(np.float32)).to(device)
        o_r3_t = torch.from_numpy(land["omega_r3"].astype(np.float32)).to(device)
        ll_r3_0p = tree_ll_for(w_r3_t, a_r3_t, o_r3_t, float(cal["c_tree"]))
        res_r3 = minimize_scalar(
            lambda lc: -tree_ll_for(w_r3_t, a_r3_t, o_r3_t, math.exp(float(lc))),
            bounds=(math.log(0.1), math.log(10.0)), method="bounded", options={"xatol": 1e-3},
        )
        c_r3, ll_r3_1p = math.exp(float(res_r3.x)), -float(res_r3.fun)

        # Refit 1 scalar tree multiplier lambda_r4 for Rung 4 Sparse-J
        c_r4, lambda_r4 = refit_rung4_scalar_tree_multiplier(cod, tspec, land, c_r3, m_max, device, fit_r3_baseline=False)

        db_err = verify_gene_61L_db_sparsej(land, m_max, np.random.default_rng(2027), n_moves=200)
        assert db_err < 1e-12
        hs_pi = _eval_hobolth_stone_sparsej_cherries(land, cod, dmat, c_tree=c_r3, m_max=m_max, n_bridges=n_hs_bridges)

        tree_root = parse_simple_newick(meta["enc_newick"])
        enc_taxa = meta["enc_taxa"]
        taxa_to_idx = {t: idx for idx, t in enumerate(enc_taxa)}
        cherries = extract_disjoint_cherries(tree_root, taxa_to_idx)
        true_cod_NxL = cod.T
        true_aas_NxL = np.where(true_cod_NxL < 61, CODON_TO_AA_NP[np.minimum(true_cod_NxL, 60)], 20)
        true_aas_LxN = true_aas_NxL.T
        empty_nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]

        P_root_r0, _, lls_nwk_r0 = compute_felsenstein_root_posterior(
            tree_root, enc_taxa, cod, c_r0, np.zeros((L, 20)), np.ones(L), np.full(L, om_r0),
            land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )
        P_root_r2a, _, lls_nwk_r2a = compute_felsenstein_root_posterior(
            tree_root, enc_taxa, cod, c_r2a, land["w_r2a"], np.ones(L), np.ones(L),
            land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )
        P_root_r3, _, lls_nwk_r3 = compute_felsenstein_root_posterior(
            tree_root, enc_taxa, cod, c_r3, land["w_r3"], land["alpha_r3"], land["omega_r3"],
            land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )

        pair_ctx = build_second_order_pair_sets(
            true_aas_LxN, dmat, core_pos,
            land["edge_src_pruned"], land["edge_dst_pruned"], land["edge_feat_pruned"],
            land["pair_map"], rng_sub,
        )

        a_root_map = CODON_TO_AA_NP[np.argmax(P_root_r3, axis=1)]
        hg38_aa = true_aas_NxL[0]
        valid_a = true_aas_NxL < 20
        nat_st1 = eval_first_order_sim_stats(
            np.where(true_cod_NxL < 61, true_cod_NxL, 0), true_cod_NxL, true_aas_NxL, a_root_map, land["nbrs"]
        )
        nat_st2 = eval_second_order_sim_stats(true_aas_LxN, pair_ctx, cherries)
        nat_summary = dict(nat_st2)
        nat_summary.update({
            "id_to_hg38": float(np.mean((true_aas_NxL == hg38_aa[None, :])[valid_a])),
            "id_to_sampled_root": float(np.mean((true_aas_NxL == a_root_map[None, :])[valid_a])),
            "aa_div": nat_st1["aa_div"],
            "cod_div": nat_st1["cod_div"],
            "grantham_from_root": nat_st1["grantham_from_root"],
            "ep_energy": nat_st1["ep_energy"],
        })

        sim_specs = [
            ("Rung0_MultiHit", False, P_root_r0, c_r0, np.zeros((L, 20)), np.ones(L), np.full(L, om_r0), empty_nbrs),
            ("Rung2a_MultiHit_K4ESM2", False, P_root_r2a, c_r2a, land["w_r2a"], np.ones(L), np.ones(L), empty_nbrs),
            ("Rung3_HyphAeon_V4_Site", False, P_root_r3, c_r3, land["w_r3"], land["alpha_r3"], land["omega_r3"], empty_nbrs),
            ("Rung4_HyphAeon_SparseJ", True, P_root_r3, c_r4, land["w_r4_unary"], land["alpha_r3"], land["omega_r3"], land["nbrs"]),
        ]
        sim_out: dict = {
            "seeding_protocol": "felsenstein_ancestral_root_posterior_plus_10L_coupled_mh_and_1scalar_lambda_r4",
            "c_tree_r3": c_r3,
            "c_tree_r4": c_r4,
            "lambda_r4": lambda_r4,
            "natural_64taxa": nat_summary,
        }
        for s_idx, (sname, is_coupled, p_root_mat, cs, ws, als, oms, nbs) in enumerate(sim_specs):
            reps = []
            for rep in range(n_sim_reps):
                rng_rep = np.random.default_rng(7700 + s_idx * 100 + rep)
                c_root_rep = sample_categorical_rows(p_root_mat, rng_rep)
                root_mh_info = None
                if is_coupled:
                    c_root_rep, root_mh_info = run_ancestral_posterior_coupled_mh(
                        c_root_rep, p_root_mat, land["rho_i"], land["w_r3"], nbs, n_steps=10 * L, rng=rng_rep
                    )
                a_root_rep = CODON_TO_AA_NP[c_root_rep]
                scod, nsr = run_v4_unified_codon_gillespie(
                    tree_root, enc_taxa, c_root_rep, cs, ws, als, oms, nbs,
                    land["Q_syn"], land["Q_nsyn"], 0.0, 1.0, 0.0, m_max, rng_rep,
                )
                st1 = eval_first_order_sim_stats(scod, true_cod_NxL, true_aas_NxL, a_root_rep, land["nbrs"])
                st2 = eval_second_order_sim_stats(CODON_TO_AA_NP[scod].T, pair_ctx, cherries)
                st = dict(st2)
                st.update(st1)
                st["nsyn_syn_ratio"] = nsr
                if root_mh_info is not None:
                    st["root_mh_acc_rate"] = root_mh_info["acc_rate"]
                    st["root_mh_delta_e"] = root_mh_info["delta_e_relaxation"]
                reps.append(st)
            keys = sorted({k for r in reps for k in r.keys()})
            sim_out[sname] = {
                k: float(np.mean([r[k] for r in reps if r.get(k) is not None and np.isfinite(r[k])]))
                for k in keys
                if any(r.get(k) is not None and np.isfinite(r[k]) for r in reps)
            }

        var_out = _score_case_study_variants_sparsej(land, cod, meta["clinvar"], meta["proteingym"])
        results[pref] = {
            "gene_id": meta["gene_id"],
            "L_core": L,
            "elapsed_sec": round(time.time() - gt0, 1),
            "tree_log_likelihood": {
                "Rung0_0param": ll_r0_0p,
                "Rung0_2param": ll_r0_2p,
                "Rung2a_0param": ll_r2a_0p,
                "Rung2a_1param": ll_r2a_1p,
                "Rung3_0param": ll_r3_0p,
                "Rung3_1param": ll_r3_1p,
                "Rung0_newick_2param": float(lls_nwk_r0.sum()),
                "Rung2a_newick_1param": float(lls_nwk_r2a.sum()),
                "Rung3_newick_1param": float(lls_nwk_r3.sum()),
                "c_tree_r3": c_r3,
                "c_tree_r4": c_r4,
                "lambda_r4": lambda_r4,
            },
            "rung4_hobolth_stone_path_integral": hs_pi,
            "rung4_parameters": {
                "n_orig_undir_edges": land["n_orig_undir_edges"],
                "n_cand_undir_edges": land["n_undir_edges"],
                "n_active_undir_edges": land["n_active_undir_edges"],
                "cand_undir_per_site": land["cand_undir_per_site"],
                "active_undir_per_site": land["active_undir_per_site"],
                "active_partners_per_site": land["active_partners_per_site"],
                "cand_sparse_zero_frac": land["sparse_zero_frac"],
                "overall_sparsity_vs_v4_orig": land["overall_sparsity_vs_v4_orig"],
                "mean_J_fro_cand": land["mean_J_fro"],
                "mean_J_fro_active": land["mean_J_fro_active"],
                "mean_rho_all": land["mean_rho_all"],
                "mean_rho_coupled": land["mean_rho_coupled"],
                "max_sym_err": land["max_sym_err"],
                "max_61L_detailed_balance_err": db_err,
            },
            "simulation_64taxa": sim_out,
            "pure_delta_E_variants": var_out,
        }
        print(
            f"  [{pref.upper()}] active_u={land['n_active_undir_edges']}/{land['n_undir_edges']} "
            f"({land['active_undir_per_site']:.2f} u/site, {land['overall_sparsity_vs_v4_orig']*100:.1f}% sp) | "
            f"rho_c={land['mean_rho_coupled']:.3f} lam_r4={lambda_r4:.3f} | "
            f"R4_HS_dPI={hs_pi['r4_hobolth_stone_delta_total_nats']:+.2f} | "
            f"Sim aa_div: nat={nat_summary['aa_div']:.4f} R3={sim_out['Rung3_HyphAeon_V4_Site']['aa_div']:.4f} "
            f"R4={sim_out['Rung4_HyphAeon_SparseJ']['aa_div']:.4f} | "
            f"JSD: R3={sim_out['Rung3_HyphAeon_V4_Site']['mean_site_jsd']:.4f} "
            f"R4={sim_out['Rung4_HyphAeon_SparseJ']['mean_site_jsd']:.4f}",
            flush=True,
        )

    denovo_out = evaluate_denovo_foldability_sparsej(
        case_bundles,
        esmfold_cache_dir=esmfold_cache_dir,
        device=device,
        n_denovo=n_denovo,
        mh_sweeps_per_site=mh_sweeps_per_site,
        skip_esmfold=skip_esmfold,
    )
    results["denovo_equilibrium_foldability"] = denovo_out
    results["tpk1"]["denovo_equilibrium_foldability"] = denovo_out["regions"]["tpk1"]
    results["foxp3"]["denovo_equilibrium_foldability"] = denovo_out["regions"]["foxp3_forkhead"]
    results["total_elapsed_sec"] = round(time.time() - t0, 1)
    return results


@torch.no_grad()
def evaluate_part2_test_corpus_and_sim_sparsej(
    data_dir: Path,
    esm_k4_dir: Path,
    tree_cache_dir: Path,
    r3_model: HyphAeonGenV4Rung3,
    r4_head: SparseJRung4Head,
    cal: dict,
    r4_cfg: dict,
    m_max: float,
    device: torch.device,
    n_sim_genes: int = 30,
) -> dict:
    print("\n=== Task 1A Part 2: Held-Out <30%-ID Test Corpus (1,129 genes) + 30-Gene Forward Sim & Co-Evo ===", flush=True)
    t0 = time.time()
    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)

    test_shards = [sh for sh in manifest["shards"] if sh["split"] == "test"]
    test_r3_recs = []
    for sh in test_shards:
        sp_map = load_or_build_v4_gene_records(data_dir, esm_k4_dir, tree_cache_dir, only_shard=sh["shard"])
        test_r3_recs.extend(sp_map["test"])

    attach_gene_qmut_matrices(test_r3_recs, cal["kappa_0"], cal["delta_2h"], cal["delta_3h"])
    r0_f64 = eval_rung0_felsenstein_full64(
        test_r3_recs, cal["kappa_0"], cal["delta_2h"], cal["delta_3h"], cal["c_0"], cal["omega_0"]
    )
    r2a_res = eval_rung2a_felsenstein(test_r3_recs, cal["beta_0"], cal["c_tree"], device, lco_only=False)
    r3_res = evaluate_rung3_split(r3_model, test_r3_recs, device, eval_full64=True)

    c2a_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)
    M_test, G_test = 12, 10
    rng_np = np.random.default_rng(2027)
    rng_t = torch.Generator(device=device)
    rng_t.manual_seed(2027)

    tot_pi_delta, tot_pi_valid = 0.0, 0
    ess_list, fro_all_list, fro_act_list = [], [], []
    cand_u_list, act_u_list, cand_z_list, orig_z_list = [], [], [], []
    rho_all_list, rho_c_list, turn_list = [], [], []
    max_sym_test = 0.0

    core_pos_map: Dict[str, np.ndarray] = {}
    edge_map_test: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for sh in test_shards:
        sname = sh["shard"]
        sq_npz = np.load(data_dir / "shards" / sname)
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
        for g in sh["genes"]:
            p = f"g{g['local_idx']:03d}_"
            gid = g["gene_id"]
            core_pos_map[gid] = sq_npz[p + "core_hg38_pos"].astype(np.int64)
            e_s, e_d, e_r, e_f = ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"]
            edge_map_test[gid] = (e_s, e_d, e_r, e_f)
            rec4 = build_gene_rung4_stageb_record(
                gid, "test", sq_npz[p + "enc_codons"], sq_npz[p + "enc_aas"], sq_npz[p + "dist_mat"],
                ek_npz[p + "f_esm"], ek_npz[p + "sigma_esm"], e_s, e_d, e_r, e_f, r3_model, device,
            )
            prune_record_graph_inplace(
                rec4,
                k_esm_lr=int(r4_cfg.get("k_esm_lr", 6)),
                k_coevo_lr=int(r4_cfg.get("k_coevo_lr", 4)),
                coevo_z_min=float(r4_cfg.get("coevo_z_min", 2.0)),
            )
            L_g = max(int(rec4["L_core"]), 1)
            br = sample_gene_bridges_v4_cpu(rec4, M=M_test, rng=rng_np)
            out4 = eval_path_integral_sparsej_gene(
                r4_head, rec4, br, c2a_t, G=G_test, chunk_cherries=8, device=device, m_max=m_max, rng_torch=rng_t
            )
            lw = out4["log_w"]
            dc = torch.logsumexp(lw, dim=-1) - math.log(M_test)
            tot_pi_delta += float(dc.sum().item())
            tot_pi_valid += int(rec4["n_valid"])
            wn = torch.softmax(lw, dim=-1)
            ess_list.extend((1.0 / torch.clamp((wn ** 2).sum(dim=-1), min=1e-12)).cpu().tolist())

            rho_v = out4["rho_i"]
            deg_v = out4["deg_active_i"]
            rho_all_list.append(float(rho_v.mean().item()))
            if bool((deg_v > 0).any()):
                rho_c_list.append(float(rho_v[deg_v > 0].mean().item()))
            turn_list.append(float(out4["turnover_ratio"].item()))

            ae = out4["alpha_e"]
            fv = out4["fro_vec"]
            cand_u_list.append(rec4["n_cand_undir"] / float(L_g))
            if ae.numel() > 0:
                n_act_u = 0.5 * float((fv > 0.0).sum().item())
                act_u_list.append(n_act_u / float(L_g))
                fro_all_list.append(float(out4["fro_mean"].item()))
                if n_act_u > 0:
                    fro_act_list.append(float(fv[fv > 0.0].mean().item()))
                cand_z_list.append(float((fv == 0.0).float().mean().item()))
                orig_z_list.append(1.0 - (n_act_u / float(max(rec4["n_orig_undir"], 1))))
                max_sym_test = max(max_sym_test, float((ae - ae[out4["edge_rev"]]).abs().max().item()))
        sq_npz.close()
        ek_npz.close()
        if device.type == "mps":
            gc.collect()
            torch.mps.empty_cache()

    r4_lco_pi = {
        "n_test_genes": len(test_r3_recs),
        "M_test": M_test,
        "G_test": G_test,
        "test_lco_pi_delta_vs_r3_per_site": tot_pi_delta / max(tot_pi_valid, 1),
        "test_lco_pi_delta_vs_r3_total_nats": tot_pi_delta,
        "mean_ESS": float(np.mean(ess_list)) if ess_list else float(M_test),
        "median_ESS": float(np.median(ess_list)) if ess_list else float(M_test),
        "cand_undir_edges_per_site": float(np.mean(cand_u_list)),
        "active_undir_edges_per_site": float(np.mean(act_u_list)),
        "active_partners_per_site": 2.0 * float(np.mean(act_u_list)),
        "cand_zero_edge_frac": float(np.mean(cand_z_list)),
        "overall_sparsity_vs_v4_orig": float(np.mean(orig_z_list)),
        "mean_J_fro_cand": float(np.mean(fro_all_list)) if fro_all_list else 0.0,
        "mean_J_fro_active": float(np.mean(fro_act_list)) if fro_act_list else 0.0,
        "mean_rho_all": float(np.mean(rho_all_list)),
        "mean_rho_coupled": float(np.mean(rho_c_list)) if rho_c_list else 1.0,
        "mean_turnover_ratio_r4_over_r3": float(np.mean(turn_list)),
        "max_alpha_sym_err": max_sym_test,
    }
    print(
        f"  [Test 1,129 Genes] R4_SparseJ LCO_dPI/site={r4_lco_pi['test_lco_pi_delta_vs_r3_per_site']:+.5f} "
        f"(tot={tot_pi_delta:+.1f} nats, ESS={r4_lco_pi['mean_ESS']:.2f}/{M_test}) | "
        f"act_u/site={r4_lco_pi['active_undir_edges_per_site']:.2f}/{r4_lco_pi['cand_undir_edges_per_site']:.2f} "
        f"({r4_lco_pi['overall_sparsity_vs_v4_orig']*100:.1f}% sp) | rho_c={r4_lco_pi['mean_rho_coupled']:.3f} "
        f"turn={r4_lco_pi['mean_turnover_ratio_r4_over_r3']:.3f}",
        flush=True,
    )

    with gzip.open(data_dir / "val_test_trees.json.gz", "rt") as f:
        trees_map = json.load(f)

    eligible = [
        g for g in test_r3_recs
        if g["gene_id"] in trees_map
        and np.all(g["enc_codons"][:, 0] < 61)
        and float(np.max(g["dist_mat"])) >= 0.20
    ]
    eligible.sort(key=lambda g: g["L_core"])
    step = max(1, len(eligible) // n_sim_genes)
    picked = [eligible[i * step] for i in range(min(n_sim_genes, len(eligible)))]
    print(f"  Simulating 64-taxon evolution & second-order co-evolution on {len(picked)} test genes...", flush=True)

    mnames = (
        "Rung0_MultiHit",
        "Rung2a_MultiHit_K4ESM2",
        "Rung3_HyphAeon_V4_Site",
        "Rung4_HyphAeon_SparseJ",
    )
    model_sim_recs: Dict[str, List[dict]] = {m: [] for m in mnames}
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
        L = g["L_core"]
        core_pos = core_pos_map[gid]
        e_s, e_d, e_r, e_f = edge_map_test[gid]

        land = infer_full_gene_sparsej_landscape(
            cod, aas, dmat, g["f_esm"], g["sigma_esm"], e_s, e_d, e_r, e_f,
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        max_sym_all = max(max_sym_all, land["max_sym_err"])
        total_edges_chk += len(land["edge_src_pruned"])
        db_g = verify_gene_61L_db_sparsej(land, m_max, rng_db, n_moves=34)
        max_db_all = max(max_db_all, db_g)
        total_muts_chk += 34

        c_r4_sim, lam_r4 = refit_rung4_scalar_tree_multiplier(
            cod, g["tree_spec"], land, float(cal["c_tree"]), m_max, device, fit_r3_baseline=True
        )
        lambda_r4_list.append(lam_r4)

        tinfo = trees_map[gid]
        root = parse_simple_newick(tinfo["enc_newick"])
        enc_taxa = tinfo["enc_taxa"]
        taxa_to_idx = {t: idx for idx, t in enumerate(enc_taxa)}
        cherries = extract_disjoint_cherries(root, taxa_to_idx)

        true_cod_NxL = cod.T
        true_aas_NxL = np.where(true_cod_NxL < 61, CODON_TO_AA_NP[np.minimum(true_cod_NxL, 60)], 20)
        true_aas_LxN = true_aas_NxL.T

        P_root_r0, _, _ = compute_felsenstein_root_posterior(
            root, enc_taxa, cod, float(cal["c_0"]), np.zeros((L, 20)), np.ones(L),
            np.full(L, float(cal["omega_0"])), land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )
        P_root_r2a, _, _ = compute_felsenstein_root_posterior(
            root, enc_taxa, cod, float(cal["c_tree"]), land["w_r2a"], np.ones(L),
            np.ones(L), land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )
        P_root_r3, _, _ = compute_felsenstein_root_posterior(
            root, enc_taxa, cod, float(cal["c_tree"]), land["w_r3"], land["alpha_r3"],
            land["omega_r3"], land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )

        pair_ctx = build_second_order_pair_sets(
            true_aas_LxN, dmat, core_pos,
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

        empty_nbrs = [[] for _ in range(L)]
        specs = [
            ("Rung0_MultiHit", False, P_root_r0, float(cal["c_0"]), np.zeros((L, 20)), np.ones(L), np.full(L, float(cal["omega_0"])), empty_nbrs),
            ("Rung2a_MultiHit_K4ESM2", False, P_root_r2a, float(cal["c_tree"]), land["w_r2a"], np.ones(L), np.ones(L), empty_nbrs),
            ("Rung3_HyphAeon_V4_Site", False, P_root_r3, float(cal["c_tree"]), land["w_r3"], land["alpha_r3"], land["omega_r3"], empty_nbrs),
            ("Rung4_HyphAeon_SparseJ", True, P_root_r3, c_r4_sim, land["w_r4_unary"], land["alpha_r3"], land["omega_r3"], land["nbrs"]),
        ]
        for s_idx, (mname, is_coupled, p_root_mat, cs, ws, als, oms, nbs) in enumerate(specs):
            for rep in range(2):
                rng_rep = np.random.default_rng(5000 + gi * 100 + s_idx * 10 + rep)
                c_root_rep = sample_categorical_rows(p_root_mat, rng_rep)
                root_mh_info = None
                if is_coupled:
                    c_root_rep, root_mh_info = run_ancestral_posterior_coupled_mh(
                        c_root_rep, p_root_mat, land["rho_i"], land["w_r3"], nbs, n_steps=10 * L, rng=rng_rep
                    )
                a_root_rep = CODON_TO_AA_NP[c_root_rep]
                scod, nsr = run_v4_unified_codon_gillespie(
                    root, enc_taxa, c_root_rep, cs, ws, als, oms, nbs,
                    land["Q_syn"], land["Q_nsyn"], 0.0, 1.0, 0.0, m_max, rng_rep,
                )
                st1 = eval_first_order_sim_stats(scod, true_cod_NxL, true_aas_NxL, a_root_rep, land["nbrs"])
                st2 = eval_second_order_sim_stats(CODON_TO_AA_NP[scod].T, pair_ctx, cherries)
                st2.update(st1)
                st2["nsyn_syn_ratio"] = nsr
                if root_mh_info is not None:
                    st2["root_mh_acc_rate"] = root_mh_info["acc_rate"]
                    st2["root_mh_delta_e"] = root_mh_info["delta_e_relaxation"]
                    st2["lambda_r4"] = lam_r4
                model_sim_recs[mname].append(st2)

        if (gi + 1) % 10 == 0 or (gi + 1) == len(picked):
            print(f"    [30-Gene Sim] {gi+1}/{len(picked)} done | max_sym={max_sym_all:.2e}, max_db={max_db_all:.2e}", flush=True)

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

    sim_models = {m: _agg_sim(model_sim_recs[m]) for m in mnames}
    print(
        f"  [30-Gene Sim Summary] Natural aa_div={_agg_sim(obs_sim_recs)['aa_div']:.4f} | "
        f"R3: aa_div={sim_models['Rung3_HyphAeon_V4_Site']['aa_div']:.4f}, JSD={sim_models['Rung3_HyphAeon_V4_Site']['mean_site_jsd']:.4f} | "
        f"R4_SparseJ (mean lam={np.mean(lambda_r4_list):.3f}): aa_div={sim_models['Rung4_HyphAeon_SparseJ']['aa_div']:.4f}, "
        f"JSD={sim_models['Rung4_HyphAeon_SparseJ']['mean_site_jsd']:.4f}, "
        f"S_cohen_d={sim_models['Rung4_HyphAeon_SparseJ'].get('S_cohen_d_act_all_lr', 0):.4f}, "
        f"cherry_rel={sim_models['Rung4_HyphAeon_SparseJ'].get('cherry_rel_act_all_over_non', 0):.4f}",
        flush=True,
    )

    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_test_genes": len(test_r3_recs),
        "felsenstein_ladder": {
            "Rung0_MultiHit_full64_ll": r0_f64,
            "Rung2a_MultiHit_K4ESM2": r2a_res,
            "Rung3_HyphAeon_V4_Site": r3_res,
        },
        "rung4_leave_clade_out_path_integral": r4_lco_pi,
        "simulations_and_coevolution_30genes": {
            "seeding_protocol": "felsenstein_ancestral_root_posterior_plus_10L_coupled_mh_and_1scalar_lambda_r4",
            "n_sim_genes": len(picked),
            "mean_lambda_r4": float(np.mean(lambda_r4_list)),
            "total_edges_checked": total_edges_chk,
            "total_random_mutations_checked": total_muts_chk,
            "max_J_sym_err": max_sym_all,
            "max_61L_detailed_balance_err": max_db_all,
            "natural_64taxa": _agg_sim(obs_sim_recs),
            "models": sim_models,
        },
    }


@torch.no_grad()
def evaluate_part3_clinvar_and_cpd_sparsej(
    data_dir: Path,
    esm_k4_dir: Path,
    clinvar_path: Path,
    am_path: Path,
    r3_model: HyphAeonGenV4Rung3,
    r4_head: SparseJRung4Head,
    cal: dict,
    r4_cfg: dict,
    m_max: float,
    device: torch.device,
) -> dict:
    print("\n=== Task 1A Part 3: Unsupervised ClinVar GRCh38 (Pure Delta E) + Mammalian CPD Rescue ===", flush=True)
    t0 = time.time()
    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)

    by_symbol: Dict[str, List[dict]] = defaultdict(list)
    by_gid: Dict[str, dict] = {}
    for sh in manifest["shards"]:
        sname, sp = sh["shard"], sh["split"]
        sq_npz = np.load(data_dir / "shards" / sname)
        for g in sh["genes"]:
            gid = g["gene_id"]
            if "#" not in gid:
                continue
            enst, sym = gid.split("#", 1)
            cpos = sq_npz[f"g{g['local_idx']:03d}_core_hg38_pos"].astype(np.int64)
            pos_map = {int(p): ci for ci, p in enumerate(cpos)}
            rec = {
                "gene_id": gid, "enst_base": enst.split(".")[0], "symbol": sym,
                "split": sp, "shard": sname, "local_idx": g["local_idx"], "L_core": g["L_core"],
                "hg38_full_aa": g["hg38_full_aa"], "core_pos": cpos, "pos_to_core": pos_map,
            }
            by_symbol[sym].append(rec)
            by_gid[gid] = rec
        sq_npz.close()

    matched_by_gene: Dict[str, Dict[Tuple[int, int], Tuple[int, str, str]]] = defaultdict(dict)
    with gzip.open(clinvar_path, "rt", errors="replace") as f:
        hdr = f.readline().lstrip("#").rstrip("\n").split("\t")
        col = {k: i for i, k in enumerate(hdr)}
        i_type, i_name, i_sym, i_sig, i_asm, i_rev = (
            col["Type"], col["Name"], col["GeneSymbol"], col["ClinicalSignificance"], col["Assembly"], col["ReviewStatus"]
        )
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= i_rev or parts[i_asm] != "GRCh38" or parts[i_type] != "single nucleotide variant":
                continue
            sym = parts[i_sym]
            if sym not in by_symbol:
                continue
            rev = parts[i_rev]
            if "criteria provided," not in rev or "conflicting" in rev.lower():
                continue
            sig = parts[i_sig]
            if sig in ("Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"):
                lbl = 1
            elif sig in ("Benign", "Likely benign", "Benign/Likely benign"):
                lbl = 0
            else:
                continue
            m = P_MISSENSE_RE.search(parts[i_name])
            if m is None:
                continue
            r3_s, pos_s, a3_s = m.groups()
            r1, a1 = AA3_TO_1.get(r3_s), AA3_TO_1.get(a3_s)
            if r1 is None or a1 is None or r1 == a1:
                continue
            pos0 = int(pos_s) - 1
            if pos0 < 0:
                continue
            for rec in by_symbol[sym]:
                seq = rec["hg38_full_aa"]
                if pos0 < len(seq) and seq[pos0] == r1 and pos0 in rec["pos_to_core"]:
                    ci = rec["pos_to_core"][pos0]
                    ai = AA_TO_IDX[a1]
                    key = (ci, ai)
                    vstr = f"{r1}{pos0+1}{a1}"
                    prev = matched_by_gene[rec["gene_id"]].get(key)
                    if prev is None:
                        matched_by_gene[rec["gene_id"]][key] = (lbl, vstr, r1)
                    elif prev[0] != lbl:
                        matched_by_gene[rec["gene_id"]][key] = (-1, vstr, r1)
                    break

    clean_by_gene: Dict[str, List[Tuple[int, int, int, int, str]]] = {}
    needed_enst_base: Dict[str, set] = defaultdict(set)
    for gid, d in matched_by_gene.items():
        lst = []
        rec = by_gid[gid]
        for (ci, ai), (lbl, vstr, r1) in d.items():
            if lbl in (0, 1):
                lst.append((ci, AA_TO_IDX[r1], ai, lbl, vstr))
                needed_enst_base[rec["enst_base"]].add(vstr)
        if lst:
            clean_by_gene[gid] = lst

    am_scores: Dict[Tuple[str, str], float] = {}
    if am_path.exists():
        with gzip.open(am_path, "rt") as f:
            for line in f:
                if line.startswith("#") or line.startswith("transcript_id"):
                    continue
                tid, pvar, am_s, _ = line.rstrip("\n").split("\t")
                tbase = tid.split(".")[0]
                vset = needed_enst_base.get(tbase)
                if vset is not None and pvar in vset:
                    am_scores[(tbase, pvar)] = float(am_s)

    by_shard: Dict[str, List[dict]] = defaultdict(list)
    for gid in clean_by_gene:
        by_shard[by_gid[gid]["shard"]].append(by_gid[gid])

    clinvar_rows = []
    cpd_rows = []
    rng_perm = np.random.default_rng(42)
    n_genes_scored = 0

    for sname, grecs in sorted(by_shard.items()):
        sq_npz = np.load(data_dir / "shards" / sname)
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
        for rec in grecs:
            gid = rec["gene_id"]
            p = f"g{rec['local_idx']:03d}_"
            cod = sq_npz[p + "enc_codons"].astype(np.int64)
            aas = sq_npz[p + "enc_aas"].astype(np.int64)
            dmat = sq_npz[p + "dist_mat"].astype(np.float64)
            L, n_taxa = aas.shape

            land = infer_full_gene_sparsej_landscape(
                cod, aas, dmat,
                ek_npz[p + "f_esm"], ek_npz[p + "sigma_esm"],
                ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"],
                r3_model, r4_head, cal, r4_cfg, m_max, device,
            )
            n_genes_scored += 1
            if device.type == "mps" and n_genes_scored % 16 == 0:
                torch.mps.empty_cache()

            x0_np = aas[:, 0]
            f_esm_np = land["f_esm"]
            w_r2a = land["w_r2a"]
            w_r3 = land["w_r3"]
            w_loc_hg38 = land["w_loc_hg38"]
            tbase = rec["enst_base"]

            nbrs_pad: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
            for ii in range(L):
                for jj, Jm in land["nbrs"][ii]:
                    Jp = np.zeros((20, 21), dtype=np.float64)
                    Jp[:, :20] = Jm
                    nbrs_pad[ii].append((jj, Jp))

            enc_perm = aas.copy()
            for jj in range(L):
                enc_perm[jj, 1:] = enc_perm[jj, 1 + rng_perm.permutation(n_taxa - 1)]

            for ci, ri, ai, lbl, vstr in clean_by_gene[gid]:
                if int(x0_np[ci]) != ri:
                    continue
                s_esm_k4 = -(f_esm_np[ci, ai] - f_esm_np[ci, ri])
                s_r2a = -(w_r2a[ci, ai] - w_r2a[ci, ri])
                s_r3 = -(w_r3[ci, ai] - w_r3[ci, ri])
                s_r4_sparsej = -float(w_loc_hg38[ci, ai] - w_loc_hg38[ci, ri])
                am = am_scores.get((tbase, vstr), float("nan"))
                clinvar_rows.append((rec["split"], gid, lbl, am, s_esm_k4, s_r2a, s_r3, s_r4_sparsej))

                t_car = np.nonzero(aas[ci, 1:] == ai)[0] + 1
                if t_car.size > 0:
                    t_ref = np.nonzero(aas[ci, 1:] == ri)[0] + 1
                    delta_epi = np.zeros(n_taxa, dtype=np.float64)
                    delta_perm = np.zeros(n_taxa, dtype=np.float64)
                    chg_vs_hg = np.zeros(t_car.size, dtype=np.int32)
                    for jj, Jp in nbrs_pad[ci]:
                        dvec = Jp[ai, :] - Jp[ri, :]
                        delta_epi += dvec[aas[jj, :]]
                        delta_perm += dvec[enc_perm[jj, :]]
                        chg_vs_hg += ((aas[jj, t_car] != aas[jj, 0]) & (aas[jj, t_car] < 20)).astype(np.int32)
                    epi_hg = float(delta_epi[0])
                    epi_car = float(np.mean(delta_epi[t_car]))
                    if t_ref.size > 0:
                        d_car = dmat[0, t_car]
                        d_ref = dmat[0, t_ref]
                        midx = np.argmin(np.abs(d_ref[None, :] - d_car[:, None]), axis=1)
                        t_mat = t_ref[midx]
                        resc_mat = float(np.mean(delta_epi[t_car] - delta_epi[t_mat]))
                        resc_prm = float(np.mean(delta_perm[t_car] - delta_perm[t_mat]))
                    else:
                        resc_mat, resc_prm = None, None
                    cpd_rows.append({
                        "split": rec["split"],
                        "gene_id": gid,
                        "variant": vstr,
                        "lbl": int(lbl),
                        "n_carriers": int(t_car.size),
                        "has_changed_active_nbr": bool(np.any(chg_vs_hg >= 1)),
                        "rescue_vs_hg38": epi_car - epi_hg,
                        "rescue_matched": resc_mat,
                        "rescue_perm_null": resc_prm,
                    })

        sq_npz.close()
        ek_npz.close()
        if device.type == "mps":
            gc.collect()
            torch.mps.empty_cache()

    def _sum_clinvar(sub, req_am: bool = False) -> dict:
        if req_am:
            sub = [r for r in sub if not np.isnan(r[3])]
        if not sub:
            return {"n_variants": 0}
        y = np.array([r[2] for r in sub], dtype=np.int32)
        gids = [r[1] for r in sub]
        by_g = defaultdict(list)
        for idx_r, gid in enumerate(gids):
            by_g[gid].append(idx_r)
        elig_g = [gid for gid, idxs in by_g.items() if y[idxs].sum() >= 3 and (len(idxs) - y[idxs].sum()) >= 3]

        names = [
            "AlphaMissense",
            "ESM2_650M_K4_ZS",
            "Rung2a_V4_PureDE",
            "Rung3_V4_PureDE",
            "Rung4_SparseJ_PureDE",
        ]
        c_idxs = [3, 4, 5, 6, 7]
        out = {
            "n_variants": len(y),
            "n_pathogenic": int(y.sum()),
            "n_benign": int((1 - y).sum()),
            "n_gene_balanced_genes": len(elig_g),
            "models": {},
        }
        for mname, ci in zip(names, c_idxs):
            sc = np.array([r[ci] for r in sub], dtype=np.float64)
            v = ~np.isnan(sc)
            if v.sum() == 0:
                continue
            g_aucs = [auroc_score(y[by_g[g]], sc[by_g[g]]) for g in elig_g] if v.all() else []
            out["models"][mname] = {
                "n_scored": int(v.sum()),
                "auroc": auroc_score(y[v], sc[v]),
                "auprc": auprc_score(y[v], sc[v]),
                "mean_per_gene_auroc": float(np.mean(g_aucs)) if g_aucs else None,
            }
        return out

    def _sum_cpd(rows: List[dict]) -> dict:
        path = [r for r in rows if r["lbl"] == 1]
        ben = [r for r in rows if r["lbl"] == 0]

        def _grp(sub):
            ms = [r for r in sub if r["rescue_matched"] is not None]
            return {
                "n_variants": len(sub),
                "vs_hg38": summarize_delta_array(np.array([r["rescue_vs_hg38"] for r in sub], dtype=np.float64)),
                "matched_non_carrier": summarize_delta_array(np.array([r["rescue_matched"] for r in ms], dtype=np.float64)),
                "permuted_partner_null": summarize_delta_array(np.array([r["rescue_perm_null"] for r in ms], dtype=np.float64)),
            }

        return {
            "n_total_mammal_observed": len(rows),
            "pathogenic_cpd": _grp(path),
            "pathogenic_cpd_changed_active_nbr": _grp([r for r in path if r["has_changed_active_nbr"]]),
            "benign_control": _grp(ben),
        }

    res = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_genes_scored": n_genes_scored,
        "clinvar_pure_delta_E": {
            "test_split_lt30pct_all": _sum_clinvar([r for r in clinvar_rows if r[0] == "test"], False),
            "test_split_lt30pct_am_matched": _sum_clinvar([r for r in clinvar_rows if r[0] == "test"], True),
            "val_plus_test_all": _sum_clinvar([r for r in clinvar_rows if r[0] in ("val", "test")], False),
            "val_plus_test_am_matched": _sum_clinvar([r for r in clinvar_rows if r[0] in ("val", "test")], True),
            "all_genes_zero_clinvar_supervision_all": _sum_clinvar(clinvar_rows, False),
            "all_genes_zero_clinvar_supervision_am_matched": _sum_clinvar(clinvar_rows, True),
        },
        "cpd_epistatic_rescue": {
            "all_splits": _sum_cpd(cpd_rows),
            "test_split_lt30pct": _sum_cpd([r for r in cpd_rows if r["split"] == "test"]),
        },
    }
    test_m = res["clinvar_pure_delta_E"]["test_split_lt30pct_all"].get("models", {})
    all_m = res["clinvar_pure_delta_E"]["all_genes_zero_clinvar_supervision_all"].get("models", {})
    cpd_all = res["cpd_epistatic_rescue"]["all_splits"]["pathogenic_cpd"]["vs_hg38"]
    cpd_tst = res["cpd_epistatic_rescue"]["test_split_lt30pct"]["pathogenic_cpd"]["vs_hg38"]
    print(
        f"  [ClinVar <30% Test (n=5,868)] R2a={test_m.get('Rung2a_V4_PureDE', {}).get('auroc', 0):.4f} | "
        f"R3={test_m.get('Rung3_V4_PureDE', {}).get('auroc', 0):.4f} | "
        f"R4_SparseJ={test_m.get('Rung4_SparseJ_PureDE', {}).get('auroc', 0):.4f} "
        f"(AUPRC={test_m.get('Rung4_SparseJ_PureDE', {}).get('auprc', 0):.4f})",
        flush=True,
    )
    print(
        f"  [ClinVar All (n={len(clinvar_rows)})] R3={all_m.get('Rung3_V4_PureDE', {}).get('auroc', 0):.4f} | "
        f"R4_SparseJ={all_m.get('Rung4_SparseJ_PureDE', {}).get('auroc', 0):.4f} | "
        f"CPD Rescue: all={cpd_all['n_pos']}/{cpd_all['n']} ({cpd_all['frac_pos_all']*100:.1f}%, p={cpd_all['wilcoxon_two_sided_p']:.2e}), "
        f"test={cpd_tst['n_pos']}/{cpd_tst['n']} ({cpd_tst['frac_pos_all']*100:.1f}%, p={cpd_tst['wilcoxon_two_sided_p']:.2e})",
        flush=True,
    )
    return res


@torch.no_grad()
def evaluate_part4_proteingym_sparsej(
    data_dir: Path,
    esm_k4_dir: Path,
    pg_ref_path: Path,
    pg_dir: Path,
    r3_model: HyphAeonGenV4Rung3,
    r4_head: SparseJRung4Head,
    cal: dict,
    r4_cfg: dict,
    m_max: float,
    device: torch.device,
) -> dict:
    print("\n=== Task 1A Part 4: Human ProteinGym v1.3 (66 Assays, Pure Delta E, Sparse-J) ===", flush=True)
    t0 = time.time()
    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)

    all_genes = []
    by_sym: Dict[str, List[dict]] = defaultdict(list)
    by_kmer: Dict[str, List[dict]] = defaultdict(list)
    for sh in manifest["shards"]:
        sname, sp = sh["shard"], sh["split"]
        sq_npz = np.load(data_dir / "shards" / sname)
        for g in sh["genes"]:
            gid = g["gene_id"]
            sym = gid.split("#", 1)[1] if "#" in gid else gid
            cpos = sq_npz[f"g{g['local_idx']:03d}_core_hg38_pos"].astype(np.int64)
            pos_map = {int(p): ci for ci, p in enumerate(cpos)}
            seq = g["hg38_full_aa"]
            rec = {"gene_id": gid, "symbol": sym, "split": sp, "shard": sname, "local_idx": g["local_idx"], "L_core": g["L_core"], "hg38_full_aa": seq, "pos_to_core": pos_map}
            all_genes.append(rec)
            by_sym[sym].append(rec)
            if len(seq) >= 24:
                by_kmer[seq[:24]].append(rec)
                by_kmer[seq[len(seq) // 2 : len(seq) // 2 + 24]].append(rec)
        sq_npz.close()

    pg_files = {p.name: p for p in pg_dir.rglob("*.csv")}
    matched_assays = []
    with open(pg_ref_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["taxon"] != "Human":
                continue
            fname = row["DMS_filename"]
            if fname not in pg_files:
                continue
            tseq = row["target_seq"].strip()
            uid_prefix = row["UniProt_ID"].split("_")[0]
            cand_genes = list(by_sym.get(uid_prefix, []))
            for kpos in (0, max(0, len(tseq) // 2 - 12), max(0, len(tseq) // 3)):
                if kpos + 24 <= len(tseq):
                    cand_genes.extend(by_kmer.get(tseq[kpos : kpos + 24], []))
            if not cand_genes:
                cand_genes = [g for g in all_genes if abs(len(g["hg38_full_aa"]) - len(tseq)) <= 120]
            seen_gids = set()
            for rec in cand_genes:
                if rec["gene_id"] in seen_gids:
                    continue
                seen_gids.add(rec["gene_id"])
                mp = _match_target_to_hg38(tseq, rec["hg38_full_aa"])
                if mp is not None:
                    matched_assays.append((row, pg_files[fname], rec, mp))
                    break

    unique_recs = {rec["gene_id"]: rec for _, _, rec, _ in matched_assays}
    landscapes = {}
    for gid, rec in unique_recs.items():
        sq_npz = np.load(data_dir / "shards" / rec["shard"])
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{rec['shard']}")
        p = f"g{rec['local_idx']:03d}_"
        landscapes[gid] = infer_full_gene_sparsej_landscape(
            sq_npz[p + "enc_codons"], sq_npz[p + "enc_aas"], sq_npz[p + "dist_mat"],
            ek_npz[p + "f_esm"], ek_npz[p + "sigma_esm"],
            ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"],
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        sq_npz.close()
        ek_npz.close()
        if device.type == "mps":
            torch.mps.empty_cache()

    assay_results = []
    for row, csv_path, rec, tmap in matched_assays:
        gid = rec["gene_id"]
        land = landscapes[gid]
        pos_to_core, hg_seq = rec["pos_to_core"], rec["hg38_full_aa"]
        x0 = land["hg38_raw_aa"]
        f_esm, w_r2a, w_r3, w_loc_wt = land["f_esm"], land["w_r2a"], land["w_r3"], land["w_loc_hg38"]
        pmap = land["pair_map"]

        dms_d1, esm_d1, r2a_d1, r3_d1, r4_d1 = [], [], [], [], []
        dms_dm, esm_dm, r2a_dm, r3_dm, r4_add_dm, r4_dm = [], [], [], [], [], []
        single_dms_lookup = {}
        doubles_raw = []

        with open(csv_path, newline="") as f:
            for mrow in csv.DictReader(f):
                muts = _parse_mutants(mrow["mutant"])
                if not muts or not mrow["DMS_score"]:
                    continue
                dms_s = float(mrow["DMS_score"])
                mapped_core = []
                ok = True
                for tpos, wt, alt in muts:
                    if tpos not in tmap:
                        ok = False
                        break
                    hpos = tmap[tpos]
                    if hpos >= len(hg_seq) or hg_seq[hpos] != wt or hpos not in pos_to_core or int(x0[pos_to_core[hpos]]) != AA_TO_IDX[wt]:
                        ok = False
                        break
                    mapped_core.append((pos_to_core[hpos], AA_TO_IDX[wt], AA_TO_IDX[alt]))
                if not ok:
                    continue

                s_esm = sum(float(f_esm[ci, ai] - f_esm[ci, wi]) for ci, wi, ai in mapped_core)
                s_r2a = sum(float(w_r2a[ci, ai] - w_r2a[ci, wi]) for ci, wi, ai in mapped_core)
                s_r3 = sum(float(w_r3[ci, ai] - w_r3[ci, wi]) for ci, wi, ai in mapped_core)
                de_add = sum(float(w_loc_wt[ci, ai] - w_loc_wt[ci, wi]) for ci, wi, ai in mapped_core)
                dd_j = 0.0
                if len(mapped_core) >= 2:
                    for p1 in range(len(mapped_core)):
                        ci, wi, ai = mapped_core[p1]
                        for p2 in range(p1 + 1, len(mapped_core)):
                            cj, wj, aj = mapped_core[p2]
                            J_ij = pmap.get((ci, cj))
                            if J_ij is not None:
                                dd_j += float(J_ij[ai, aj] - J_ij[wi, aj] - J_ij[ai, wj] + J_ij[wi, wj])
                de_full = de_add + dd_j

                if len(mapped_core) == 1:
                    dms_d1.append(dms_s)
                    esm_d1.append(s_esm)
                    r2a_d1.append(s_r2a)
                    r3_d1.append(s_r3)
                    r4_d1.append(de_full)
                    ci, _, ai = mapped_core[0]
                    single_dms_lookup[(ci, ai)] = dms_s
                else:
                    dms_dm.append(dms_s)
                    esm_dm.append(s_esm)
                    r2a_dm.append(s_r2a)
                    r3_dm.append(s_r3)
                    r4_add_dm.append(de_add)
                    r4_dm.append(de_full)
                    if len(mapped_core) == 2:
                        doubles_raw.append((mapped_core[0], mapped_core[1], dms_s, dd_j))

        if len(dms_d1) < 20 and len(dms_dm) < 20:
            continue
        entry = {"DMS_id": row["DMS_id"], "gene_id": gid, "split": rec["split"], "n_d1": len(dms_d1), "n_dmulti": len(dms_dm)}
        if len(dms_d1) >= 20:
            entry["d1"] = {
                "ESM2_650M_K4": float(spearmanr(dms_d1, esm_d1).statistic),
                "Rung2a_V4_PureDE": float(spearmanr(dms_d1, r2a_d1).statistic),
                "Rung3_V4_PureDE": float(spearmanr(dms_d1, r3_d1).statistic),
                "Rung4_SparseJ_PureDE": float(spearmanr(dms_d1, r4_d1).statistic),
            }
        if len(dms_dm) >= 20:
            entry["dmulti"] = {
                "ESM2_650M_K4": float(spearmanr(dms_dm, esm_dm).statistic),
                "Rung2a_V4_PureDE": float(spearmanr(dms_dm, r2a_dm).statistic),
                "Rung3_V4_PureDE": float(spearmanr(dms_dm, r3_dm).statistic),
                "Rung4_SparseJ_Additive_PureDE": float(spearmanr(dms_dm, r4_add_dm).statistic),
                "Rung4_SparseJ_PureDE": float(spearmanr(dms_dm, r4_dm).statistic),
            }
            epi_exp_c, epi_pred_c = [], []
            for (ci, _, ai), (cj, _, aj), d_ab, dd_j in doubles_raw:
                if abs(dd_j) > 0.0 and (ci, ai) in single_dms_lookup and (cj, aj) in single_dms_lookup:
                    epi_exp_c.append(d_ab - single_dms_lookup[(ci, ai)] - single_dms_lookup[(cj, aj)])
                    epi_pred_c.append(dd_j)
            if len(epi_exp_c) >= 20:
                entry["pairwise_epistasis_contact"] = {
                    "n_coupled_doubles": len(epi_exp_c),
                    "spearman_ddJ_vs_dms_epi": float(spearmanr(epi_exp_c, epi_pred_c).statistic),
                }
        assay_results.append(entry)

    def _agg_pg(sub: List[dict]) -> dict:
        d1s = [a["d1"] for a in sub if "d1" in a]
        dms = [a["dmulti"] for a in sub if "dmulti" in a]
        ep_c = [a["pairwise_epistasis_contact"] for a in sub if "pairwise_epistasis_contact" in a]
        out = {"n_assays_d1": len(d1s), "n_assays_dmulti": len(dms), "n_assays_contact_epi": len(ep_c)}
        if d1s:
            out["mean_d1_spearman"] = {k: float(np.mean([x[k] for x in d1s])) for k in d1s[0]}
        if dms:
            out["mean_dmulti_spearman"] = {k: float(np.mean([x[k] for x in dms])) for k in dms[0]}
        if ep_c:
            out["mean_contact_epi_spearman"] = float(np.mean([x["spearman_ddJ_vs_dms_epi"] for x in ep_c]))
        return out

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_matched_assays": len(assay_results),
        "overall": _agg_pg(assay_results),
        "unseen_val_test": _agg_pg([a for a in assay_results if a["split"] in ("val", "test")]),
        "unseen_test_lt30pct": _agg_pg([a for a in assay_results if a["split"] == "test"]),
    }
    ov = summary["overall"].get("mean_d1_spearman", {})
    print(
        f"  [ProteinGym ({len(assay_results)} assays)] d1: ESM2_K4={ov.get('ESM2_650M_K4', 0):.4f} | "
        f"R3={ov.get('Rung3_V4_PureDE', 0):.4f} | R4_SparseJ={ov.get('Rung4_SparseJ_PureDE', 0):.4f} | "
        f"contact_epi={summary['overall'].get('mean_contact_epi_spearman')}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/data"))
    parser.add_argument("--esm-k4-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esm2_k4_shards"))
    parser.add_argument("--tree-cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/cache_v4_trees"))
    parser.add_argument("--aeon-src", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/aeon_src"))
    parser.add_argument("--case-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/v4/case_data"))
    parser.add_argument("--esmfold-cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esmfold_cache"))
    parser.add_argument("--r3-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked/hyphaeon_gen_v4_rung3_best.pt"))
    parser.add_argument("--r4-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_sparsej/hyphaeon_gen_v4_rung4_sparsej_best.pt"))
    parser.add_argument("--clinvar", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/variant_summary.txt.gz"))
    parser.add_argument("--alphamissense", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/AlphaMissense_isoforms_aa_substitutions.tsv.gz"))
    parser.add_argument("--pg-ref", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/DMS_substitutions.csv"))
    parser.add_argument("--pg-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/proteingym"))
    parser.add_argument("--out-path", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_overnight/eval_sparsej_all.json"))
    parser.add_argument("--n-denovo", type=int, default=8)
    parser.add_argument("--mh-sweeps", type=int, default=50)
    parser.add_argument("--skip-esmfold", action="store_true")
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()

    r3_model, r4_head, cal, r4_cfg, m_max = load_sparsej_models(args.r3_ckpt, args.r4_ckpt, args.aeon_src, device)

    res1 = evaluate_part1_tpk1_foxp3_sparsej(
        Path(args.case_dir), Path(args.esm_k4_dir), Path(args.esmfold_cache_dir),
        r3_model, r4_head, cal, r4_cfg, m_max, device,
        n_denovo=args.n_denovo, mh_sweeps_per_site=args.mh_sweeps, skip_esmfold=args.skip_esmfold,
    )
    res2 = evaluate_part2_test_corpus_and_sim_sparsej(
        Path(args.data_dir), Path(args.esm_k4_dir), Path(args.tree_cache_dir),
        r3_model, r4_head, cal, r4_cfg, m_max, device,
    )
    res3 = evaluate_part3_clinvar_and_cpd_sparsej(
        Path(args.data_dir), Path(args.esm_k4_dir), Path(args.clinvar), Path(args.alphamissense),
        r3_model, r4_head, cal, r4_cfg, m_max, device,
    )
    res4 = evaluate_part4_proteingym_sparsej(
        Path(args.data_dir), Path(args.esm_k4_dir), Path(args.pg_ref), Path(args.pg_dir),
        r3_model, r4_head, cal, r4_cfg, m_max, device,
    )

    out_payload = {
        "total_eval_elapsed_sec": round(time.time() - t0, 1),
        "r4_ckpt": args.r4_ckpt,
        "calib": cal,
        "r4_cfg": r4_cfg,
        "part1_tpk1_foxp3": res1,
        "part2_test_corpus_and_sim": res2,
        "part3_clinvar_and_cpd": res3,
        "part4_proteingym": res4,
    }
    # Enforce strict RFC-8259 JSON (no NaN / Infinity)
    json.dumps(out_payload, allow_nan=False)
    write_json_atomic(out_payload, Path(args.out_path))
    print(f"\nSAVED complete Rung 4 Sparse-J evaluation suite to {args.out_path} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
