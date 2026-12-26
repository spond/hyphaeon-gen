#!/usr/bin/env python3
"""Benchmark 3B (workstation): Head-to-Head vs. PhyloCodon (Froehlich et al., bioRxiv 2026.12.06.771670v1).

Strict zero-leakage held-out bacterial tip prediction across 50 test genes in 3 GTDB r226 splits:
  - Enterobacteriaceae (in-family clade holdout, 18 genes)
  - Bacillaceae (out-of-family holdout, ~0.33 subs/site to nearest training relative, 17 genes)
  - Streptomycetaceae (out-of-family ~70%-GC holdout, ~0.52 subs/site to nearest training relative, 15 genes)

All homolog alignments, K=4 dispersed float32 ESM-2 priors, contact/coevo graphs, ML rate scalings,
and HyphAeon-Gen v4 (Rung 3 & Rung 4) inferences are computed STRICTLY on training homologs ONLY
(focal strain completely masked as ones(L, 61); 0.0% test leakage).

Evaluates across Rung 0 (MG94+MultiHit 5p ML), Rung 1 (+FEL), Rung 2a (+K4 Dispersed ESM-2),
Rung 3 (HyphAeon-Gen v4 Site, Zero-Shot Mammals -> Bacteria), and Rung 4 (HyphAeon-Gen v4 + Sparse J_ij
ICM & Collapsed-Gibbs tip refinement) in BOTH:
  (A) AA-conditioned reverse-translation regime P(c_focal | a_focal, Y_train, T) (direct PhyloCodon task)
  (B) Unconditioned generative 61-codon / 20-AA tip prediction P(c_focal | Y_train, T) (focal AA hidden!),
      highlighting nonsynonymous AA accuracy & log-likelihood at variable AA columns where MG94/FEL have
      flat AA preferences while Rung 2a/3/4 leverage 3D structure and pairwise epistasis J_ij.
"""

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from shared_m4_v4_helpers import (  # noqa: E402
    infer_v4_landscape,
    load_v4_models_offline,
)
from v4_primitives import (  # noqa: E402
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    HAMMING_NT_NP,
    NSYN_MASK_ALL,
    SYN_MASK_ALL,
    TI_COUNT_NP,
    UnifiedRung4Head,
    build_multihit_qmut,
    compute_empirical_cf3x4,
    phi_cap_np,
)

AA_TO_CODONS_V4: List[np.ndarray] = [np.nonzero(CODON_TO_AA_NP == a)[0] for a in range(20)]


def build_f61_multihit_qmut(
    pi_emp61: np.ndarray,
    kappa: float,
    delta_2h: float = 0.02,
    delta_3h: float = 0.002,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build exact reversible 61x61 1H+2H+3H neutral mutation matrix targeting empirical F61 frequencies pi_emp61."""
    pi_c = np.asarray(pi_emp61, dtype=np.float64)
    pi_c = pi_c / pi_c.sum()
    h_weights = np.array([0.0, 1.0, max(0.0, float(delta_2h)), max(0.0, float(delta_3h))], dtype=np.float64)
    kap_pows = np.array([1.0, float(kappa), float(kappa) ** 2, float(kappa) ** 3], dtype=np.float64)
    Q_mut = h_weights[HAMMING_NT_NP] * kap_pows[TI_COUNT_NP] * pi_c[None, :]
    np.fill_diagonal(Q_mut, 0.0)
    mean_rate = float(np.sum(pi_c * Q_mut.sum(axis=1)))
    Q_mut *= 3.0 / max(mean_rate, 1e-15)
    Q_syn = Q_mut * SYN_MASK_ALL
    Q_nsyn = Q_mut * NSYN_MASK_ALL
    flux = pi_c[:, None] * Q_mut
    db_err = float(np.max(np.abs(flux - flux.T)))
    assert db_err < 1e-14, f"F61 MultiHit DB error: {db_err}"
    return Q_mut, Q_syn, Q_nsyn, db_err


def build_site_eigen_system_f64(
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_base: np.ndarray,
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_vec: np.ndarray,
    m_max: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (pi_b [L,61], sq_pi [L,61], isq_pi [L,61], evals [L,61], evecs [L,61,61], exit_rate [L])."""
    L = w_site.shape[0]
    w_c = w_site.astype(np.float64)[:, CODON_TO_AA_NP]  # [L, 61]
    w_shift = np.clip(w_c - np.max(w_c, axis=-1, keepdims=True), -70.0, 0.0)
    pi_b = pi_base.astype(np.float64)[None, :] * np.exp(w_shift)
    pi_b /= np.sum(pi_b, axis=-1, keepdims=True)

    delta = w_shift[:, None, :] - w_shift[:, :, None]  # w_to - w_from
    phi = phi_cap_np(delta, m_max=m_max)
    Q_off = alpha_vec.astype(np.float64)[:, None, None] * (
        Q_syn.astype(np.float64)[None, :, :]
        + omega_vec.astype(np.float64)[:, None, None] * Q_nsyn.astype(np.float64)[None, :, :] * phi
    )
    exit_cod = Q_off.sum(axis=-1)  # [L, 61]
    exit_rate = np.sum(pi_b * exit_cod, axis=-1)  # [L] expected equilibrium codon turnover rate
    Q_b = Q_off.copy()
    idx61 = np.arange(61)
    Q_b[:, idx61, idx61] = -exit_cod

    sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
    isq_pi = 1.0 / sq_pi
    S = sq_pi[:, :, None] * Q_b * isq_pi[:, None, :]
    S = 0.5 * (S + S.transpose(0, 2, 1))
    evals, evecs = np.linalg.eigh(S)
    evals = np.minimum(evals, 0.0)
    return pi_b, sq_pi, isq_pi, evals, evecs, exit_rate


def felsenstein_train_ll_and_focal_posterior(
    root_node: dict,
    leaf_likes_train: Dict[str, np.ndarray],
    focal_acc: str,
    pi_b: np.ndarray,
    sq_pi: np.ndarray,
    isq_pi: np.ndarray,
    evals: np.ndarray,
    evecs: np.ndarray,
    scale: float,
    need_focal_post: bool = True,
) -> Tuple[float, np.ndarray, Optional[np.ndarray], float]:
    """Exact site-heterogeneous [L, 61, 61] Felsenstein pruning on `root_node` holding out `focal_acc`
    completely (L_focal = ones(L, 61)).

    Returns:
      - total_train_ll (float)
      - site_train_lls ([L] float64)
      - uncond_post ([L, 61] float64: exact P(c_focal,i = c | Y_train,i, T), or None)
      - focal_blen_scaled (float: effective branch length scale * blen_focal leading to focal tip)
    """
    L = pi_b.shape[0]
    node_bot: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    focal_blen = [0.0]

    def prop_bottom_up(L_ch: np.ndarray, blen_raw: float) -> np.ndarray:
        t = max(float(blen_raw) * float(scale), 1e-7)
        v = sq_pi * L_ch  # [L, 61]
        proj = np.einsum("lbk,lb->lk", evecs, v) * np.exp(t * evals)
        msg = isq_pi * np.einsum("lak,lk->la", evecs, proj)
        return np.maximum(msg, 1e-300)

    def prop_top_down(comb_parent: np.ndarray, blen_raw: float) -> np.ndarray:
        t = max(float(blen_raw) * float(scale), 1e-7)
        v_up = isq_pi * comb_parent
        proj_up = np.einsum("lak,la->lk", evecs, v_up) * np.exp(t * evals)
        down = sq_pi * np.einsum("lbk,lk->lb", evecs, proj_up)
        return np.maximum(down, 1e-300)

    def bottom(node: dict) -> Tuple[np.ndarray, np.ndarray]:
        nid = id(node)
        if node["leaf_acc"] is not None:
            if node["leaf_acc"] == focal_acc:
                focal_blen[0] = float(node["blen"]) * float(scale)
                lik = np.ones((L, 61), dtype=np.float64)
            else:
                lik = leaf_likes_train[node["leaf_acc"]]
            node_bot[nid] = (lik, np.zeros(L, dtype=np.float64))
            return node_bot[nid]

        lsc = np.zeros(L, dtype=np.float64)
        prod = np.ones((L, 61), dtype=np.float64)
        for ch in node["children"]:
            L_ch, lsc_ch = bottom(ch)
            msg = prop_bottom_up(L_ch, ch["blen"])
            prod *= msg
            lsc += lsc_ch
            mx = np.max(prod, axis=1, keepdims=True)
            mx = np.maximum(mx, 1e-300)
            prod = prod / mx
            lsc += np.log(mx[:, 0])
        node_bot[nid] = (prod, lsc)
        return node_bot[nid]

    L_root, lsc_root = bottom(root_node)
    root_z = np.sum(L_root * pi_b, axis=1)
    site_train_lls = np.log(np.maximum(root_z, 1e-300)) + lsc_root
    tot_train_ll = float(np.sum(site_train_lls))

    if not need_focal_post:
        return tot_train_ll, site_train_lls, None, focal_blen[0]

    focal_raw = [None]

    def top(node: dict, up_vec: np.ndarray) -> bool:
        """Return True iff subtree contains focal_acc (prune non-focal branches immediately!)."""
        if node["leaf_acc"] is not None:
            if node["leaf_acc"] == focal_acc:
                focal_raw[0] = up_vec
                return True
            return False

        # Find which child contains focal_acc so we only propagate down the path to focal_acc!
        def has_focal(u: dict) -> bool:
            if u["leaf_acc"] is not None:
                return u["leaf_acc"] == focal_acc
            return any(has_focal(c) for c in u["children"])

        ch_list = node["children"]
        target_idx = -1
        for idx_c, ch in enumerate(ch_list):
            if has_focal(ch):
                target_idx = idx_c
                break
        if target_idx < 0:
            return False

        comb = up_vec.copy()
        for j_c, ch in enumerate(ch_list):
            if j_c == target_idx:
                continue
            L_sib, _ = node_bot[id(ch)]
            comb *= prop_bottom_up(L_sib, ch["blen"])
            mx = np.max(comb, axis=1, keepdims=True)
            comb /= np.maximum(mx, 1e-300)

        down = prop_top_down(comb, ch_list[target_idx]["blen"])
        down /= np.maximum(np.max(down, axis=1, keepdims=True), 1e-300)
        return top(ch_list[target_idx], down)

    found = top(root_node, pi_b.copy())
    assert found and focal_raw[0] is not None
    raw = np.maximum(focal_raw[0], 1e-300)
    uncond_post = raw / np.sum(raw, axis=1, keepdims=True)
    return tot_train_ll, site_train_lls, uncond_post, focal_blen[0]


def fit_sitewise_fel_on_subtree(
    root_node: dict,
    leaf_likes_train: Dict[str, np.ndarray],
    focal_acc: str,
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_base: np.ndarray,
    c_scale: float,
    init_omega: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast pattern-deduplicated per-site FEL MLE (alpha_i, omega_i) strictly on training homologs (0 focal leakage)."""
    L = next(iter(leaf_likes_train.values())).shape[0]
    strains = sorted(leaf_likes_train.keys())
    # Deduplicate identical training column patterns across sites
    pat_mat = np.stack([np.argmax(leaf_likes_train[s], axis=1) + 64 * (np.sum(leaf_likes_train[s], axis=1) > 1.5).astype(np.int64) for s in strains], axis=1)
    uniq_pats, inv_idx = np.unique(pat_mat, axis=0, return_inverse=True)
    U = len(uniq_pats)
    rep_sites = np.array([int(np.nonzero(inv_idx == u)[0][0]) for u in range(U)], dtype=np.int64)
    sub_likes = {s: leaf_likes_train[s][rep_sites] for s in strains}

    # Vectorized grid over (alpha, omega) -> instant global initialization + coordinate polish!
    a_grid = np.array([0.05, 0.15, 0.35, 0.7, 1.0, 1.6, 2.8, 5.0], dtype=np.float64)
    o_grid = np.array([0.005, 0.02, 0.06, 0.15, 0.35, 0.7, 1.0, 1.8, 3.5], dtype=np.float64)
    best_ll = np.full(U, -1e30, dtype=np.float64)
    best_a = np.ones(U, dtype=np.float64)
    best_o = np.full(U, init_omega, dtype=np.float64)
    zero_w = np.zeros((U, 20), dtype=np.float64)

    zero_w1 = np.zeros((1, 20), dtype=np.float64)
    one1 = np.ones(1, dtype=np.float64)

    for ov in o_grid:
        pi1, sq1, isq1, ev1, evec1, _ = build_site_eigen_system_f64(Q_syn, Q_nsyn, pi_base, zero_w1, one1, np.array([ov]))
        pi_b = np.broadcast_to(pi1, (U, 61))
        sq_pi = np.broadcast_to(sq1, (U, 61))
        isq_pi = np.broadcast_to(isq1, (U, 61))
        evecs = np.broadcast_to(evec1, (U, 61, 61))
        for av in a_grid:
            evals = np.broadcast_to(av * ev1, (U, 61))
            _, s_lls, _, _ = felsenstein_train_ll_and_focal_posterior(
                root_node, sub_likes, focal_acc, pi_b, sq_pi, isq_pi, evals, evecs, c_scale, need_focal_post=False
            )
            imp = s_lls > best_ll
            best_ll = np.where(imp, s_lls, best_ll)
            best_a = np.where(imp, av, best_a)
            best_o = np.where(imp, ov, best_o)

    # Fine local multiplicative coordinate polish around grid optimum
    for mult in (1.35, 1.15):
        pi_c, sq_c, isq_c, ev_c, evec_c, _ = build_site_eigen_system_f64(Q_syn, Q_nsyn, pi_base, zero_w, np.ones(U), best_o)
        for factor in (1.0 / mult, mult):
            cand_a = np.clip(best_a * factor, 1e-3, 20.0)
            _, s_lls, _, _ = felsenstein_train_ll_and_focal_posterior(
                root_node, sub_likes, focal_acc, pi_c, sq_c, isq_c, ev_c * cand_a[:, None], evec_c, c_scale, need_focal_post=False
            )
            imp = s_lls > best_ll
            best_ll = np.where(imp, s_lls, best_ll)
            best_a = np.where(imp, cand_a, best_a)
        for factor in (1.0 / mult, mult):
            cand_o = np.clip(best_o * factor, 1e-4, 20.0)
            pi_b, sq_pi, isq_pi, evals, evecs, _ = build_site_eigen_system_f64(Q_syn, Q_nsyn, pi_base, zero_w, best_a, cand_o)
            _, s_lls, _, _ = felsenstein_train_ll_and_focal_posterior(
                root_node, sub_likes, focal_acc, pi_b, sq_pi, isq_pi, evals, evecs, c_scale, need_focal_post=False
            )
            imp = s_lls > best_ll
            best_ll = np.where(imp, s_lls, best_ll)
            best_o = np.where(imp, cand_o, best_o)

    return best_a[inv_idx], best_o[inv_idx]


def refine_tip_rung4_icm_and_gibbs(
    uncond_post_r3: np.ndarray,
    land: dict,
    exit_rate_r3: np.ndarray,
    t_focal_scaled: float,
    w_r3_override: Optional[np.ndarray] = None,
    n_icm_sweeps: int = 8,
    n_gibbs_burnin: int = 40,
    n_gibbs_samples: int = 160,
    seed: int = 2027,
) -> Tuple[np.ndarray, np.ndarray]:
    """Refine held-out tip 61-codon posterior using Rung 4 sparse pi-centered J_ij (+ Global Stability Cliff)
    via BOTH deterministic ICM coordinate ascent and Collapsed/Blocked Gibbs marginal estimation.

    Short-branch attenuation weight kappa_branch_i = 1 - exp(-exit_rate_i * t_focal_scaled) guarantees exact
    delta-function limit as t_focal -> 0 and full Boltzmann stationary coupling exp(E(s)) as t_focal -> inf.
    """
    L = uncond_post_r3.shape[0]
    log_p3 = np.log(np.maximum(uncond_post_r3, 1e-300))  # [L, 61]
    nbrs = land["nbrs"]
    w_r3 = w_r3_override if w_r3_override is not None else land.get("w_r4_unary", land["w_r3"])
    kg, sg, u_th = land["kappa_glob"], land["sigma_glob"], land["u_thresh"]

    # Symmetrized branch-attenuated coupling factor sqrt(1 - exp(-R_i t_focal)) * sqrt(1 - exp(-R_j t_focal))
    att = np.sqrt(np.clip(-np.expm1(-np.maximum(exit_rate_r3 * max(t_focal_scaled, 1e-6), 0.0)), 0.0, 1.0))  # [L]
    att_nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
    for i in range(L):
        for j, Jm in nbrs[i]:
            w_ij = float(att[i] * att[j])
            if w_ij > 1e-8:
                att_nbrs[i].append((j, w_ij * Jm))

    # Conditional codon distributions within each AA under Rung 3 tip posterior:
    # Since J_ij depends ONLY on amino acids a(c), P_R4(c_i | a(c_i)=a, c_{-i}) == P_R3(c_i | a(c_i)=a)!
    # Collapsing over codons within each AA reduces state space from 61^L to 20^L with ZERO approximation!
    p3_aa = uncond_post_r3 @ CODON_TO_AA_ONEHOT  # [L, 20]
    p3_aa = np.maximum(p3_aa, 1e-300)
    p3_aa /= np.sum(p3_aa, axis=1, keepdims=True)
    log_p3_aa = np.log(p3_aa)  # [L, 20]

    cond_cod_given_aa = np.zeros((L, 20, 61), dtype=np.float64)
    for a in range(20):
        c_idxs = AA_TO_CODONS_V4[a]
        sub = uncond_post_r3[:, c_idxs]
        s_sum = np.sum(sub, axis=1, keepdims=True)
        norm_sub = np.where(s_sum > 1e-290, sub / np.maximum(s_sum, 1e-300), 1.0 / float(len(c_idxs)))
        cond_cod_given_aa[:, a, c_idxs] = norm_sub

    # 1. Deterministic ICM in collapsed 20-AA space -> reconstruct exact MAP codon per site
    aa_icm = np.argmax(log_p3_aa, axis=1).astype(np.int64)
    ctx_icm = np.zeros((L, 20), dtype=np.float64)
    u2 = 0.0
    for i in range(L):
        for j, Jm in att_nbrs[i]:
            col = Jm[:, int(aa_icm[j])]
            ctx_icm[i] += col
            u2 += 0.5 * float(col[int(aa_icm[i])])
    u_cur = float(np.sum(w_r3[np.arange(L), aa_icm])) + u2

    for _ in range(n_icm_sweeps):
        changed = 0
        for i in range(L):
            a_old = int(aa_icm[i])
            dj = ctx_icm[i] - ctx_icm[i, a_old]  # [20]
            if kg > 0.0:
                du = (w_r3[i] - w_r3[i, a_old]) + dj
                e_old = float(UnifiedRung4Head.apply_stability_cliff_np(u_cur, u_th, float(L), kg, sg))
                cliff_pen = (UnifiedRung4Head.apply_stability_cliff_np(u_cur + du, u_th, float(L), kg, sg) - e_old) - du
                scores = log_p3_aa[i] + dj + float(att[i] ** 2) * cliff_pen
            else:
                scores = log_p3_aa[i] + dj
            a_new = int(np.argmax(scores))
            if a_new != a_old:
                changed += 1
                du_step = float((w_r3[i, a_new] - w_r3[i, a_old]) + (ctx_icm[i, a_new] - ctx_icm[i, a_old]))
                aa_icm[i] = a_new
                u_cur += du_step
                for j, Jm in att_nbrs[i]:
                    ctx_icm[j] += Jm[a_new, :] - Jm[a_old, :]
        if changed == 0:
            break

    icm_pred_cod = np.array([int(np.argmax(cond_cod_given_aa[i, int(aa_icm[i])])) for i in range(L)], dtype=np.int64)

    # 2. Collapsed Blocked-Gibbs Rao-Blackwellized marginal estimation in 20-AA space!
    # Rao-Blackwellization averages the conditional probability vector P(a_i | a_{-i}) at every visited state
    # instead of 1-hot draws -> 10x lower Monte Carlo variance and smooth strictly positive log-likelihoods!
    rng = np.random.default_rng(seed)
    aa_cur = aa_icm.copy()
    ctx_g = ctx_icm.copy()
    u_g = u_cur
    rb_aa_acc = np.zeros((L, 20), dtype=np.float64)

    tot_sweeps = n_gibbs_burnin + n_gibbs_samples
    for sw in range(tot_sweeps):
        perm = rng.permutation(L)
        u_rands = rng.random(L)
        for idx_p in range(L):
            i = int(perm[idx_p])
            a_old = int(aa_cur[i])
            dj = ctx_g[i] - ctx_g[i, a_old]
            if kg > 0.0:
                du = (w_r3[i] - w_r3[i, a_old]) + dj
                e_old = float(UnifiedRung4Head.apply_stability_cliff_np(u_g, u_th, float(L), kg, sg))
                cliff_pen = (UnifiedRung4Head.apply_stability_cliff_np(u_g + du, u_th, float(L), kg, sg) - e_old) - du
                logits = log_p3_aa[i] + dj + float(att[i] ** 2) * cliff_pen
            else:
                logits = log_p3_aa[i] + dj
            logits_s = logits - np.max(logits)
            probs = np.exp(logits_s)
            probs /= np.sum(probs)
            if sw >= n_gibbs_burnin:
                rb_aa_acc[i] += probs
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            a_new = int(np.searchsorted(cdf, u_rands[idx_p]))
            if a_new != a_old:
                du_step = float((w_r3[i, a_new] - w_r3[i, a_old]) + (ctx_g[i, a_new] - ctx_g[i, a_old]))
                aa_cur[i] = a_new
                u_g += du_step
                for j, Jm in att_nbrs[i]:
                    ctx_g[j] += Jm[a_new, :] - Jm[a_old, :]

    p4_aa = rb_aa_acc / float(max(n_gibbs_samples, 1))
    p4_aa /= np.sum(p4_aa, axis=1, keepdims=True)
    # Exact uncollapsing back to 61 codons: P_R4(c_i) = P_R4(aa(c_i)) * P_R3(c_i | aa(c_i))
    uncond_post_r4 = np.einsum("la,lac->lc", p4_aa, cond_cod_given_aa)
    uncond_post_r4 /= np.sum(uncond_post_r4, axis=1, keepdims=True)
    return icm_pred_cod, uncond_post_r4


def evaluate_tip_predictions(
    uncond_post: np.ndarray,
    true_cods: np.ndarray,
    true_aas: np.ndarray,
    syn_mask: np.ndarray,
    hom_aas_LxN: np.ndarray,
    hom_cods_LxN: np.ndarray,
    var_aa_mask: np.ndarray,
    div_cons_aa_mask: np.ndarray,
    icm_override_uncond_cod: Optional[np.ndarray] = None,
) -> dict:
    """Compute all AA-conditioned (PhyloCodon task) & unconditioned (61-codon / 20-AA generative task) metrics."""
    L = len(true_cods)

    # 1. AA-conditioned codon posterior P(c | a_true, Y_train, T)
    aa_cond_post = np.zeros((L, 61), dtype=np.float64)
    for i in range(L):
        c_idxs = AA_TO_CODONS_V4[int(true_aas[i])]
        sub = uncond_post[i, c_idxs]
        s = float(np.sum(sub))
        aa_cond_post[i, c_idxs] = (sub / s) if s > 1e-290 else (1.0 / float(len(c_idxs)))

    pred_aacond = np.argmax(aa_cond_post, axis=1)
    aacond_all_acc = float(np.mean(pred_aacond == true_cods))
    aacond_syn_acc = float(np.mean((pred_aacond == true_cods)[syn_mask])) if np.any(syn_mask) else aacond_all_acc
    aacond_ll_per_codon = float(np.mean(np.log(np.maximum(aa_cond_post[np.arange(L), true_cods], 1e-300))))

    # PhyloCodon Fig. 5a confidence correlation: 1 - H(p)/ln(K) vs homolog synonymous conservation
    syn_confs, mod_confs = [], []
    for i in range(L):
        c_idxs = AA_TO_CODONS_V4[int(true_aas[i])]
        if len(c_idxs) <= 1:
            continue
        c_set = set(c_idxs.tolist())
        hom_same = Counter(int(c) for c in hom_cods_LxN[i] if int(c) in c_set)
        tot_h = sum(hom_same.values())
        if tot_h >= 5:
            K = len(c_idxs)
            ph = np.array([hom_same.get(int(ci), 0) / tot_h for ci in c_idxs], dtype=np.float64)
            ph = ph[ph > 0]
            cons_val = 1.0 - (-float(np.sum(ph * np.log(ph)))) / math.log(K)
            pm = aa_cond_post[i, c_idxs]
            pm_nz = pm[pm > 1e-12]
            m_conf = 1.0 - (-float(np.sum(pm_nz * np.log(pm_nz)))) / math.log(K)
            syn_confs.append(cons_val)
            mod_confs.append(m_conf)
    r_conf = (
        float(np.corrcoef(syn_confs, mod_confs)[0, 1])
        if len(syn_confs) >= 15 and np.std(syn_confs) > 1e-6 and np.std(mod_confs) > 1e-6
        else None
    )

    # 2. Unconditioned generative 61-codon & 20-AA tip prediction (focal AA completely hidden!)
    uncond_aa_post = uncond_post @ CODON_TO_AA_ONEHOT  # [L, 20]
    uncond_aa_post /= np.sum(uncond_aa_post, axis=1, keepdims=True)
    pred_uncond_cod = icm_override_uncond_cod if icm_override_uncond_cod is not None else np.argmax(uncond_post, axis=1)
    pred_uncond_aa = CODON_TO_AA_NP[icm_override_uncond_cod] if icm_override_uncond_cod is not None else np.argmax(uncond_aa_post, axis=1)

    uncond_cod_acc = float(np.mean(pred_uncond_cod == true_cods))
    uncond_aa_acc = float(np.mean(pred_uncond_aa == true_aas))
    uncond_ll_per_codon = float(np.mean(np.log(np.maximum(uncond_post[np.arange(L), true_cods], 1e-300))))
    uncond_aa_ll_per_site = float(np.mean(np.log(np.maximum(uncond_aa_post[np.arange(L), true_aas], 1e-300))))

    n_var_aa = int(np.sum(var_aa_mask))
    var_aa_acc = float(np.mean((pred_uncond_aa == true_aas)[var_aa_mask])) if n_var_aa > 0 else None
    var_aa_ll = float(np.mean(np.log(np.maximum(uncond_aa_post[var_aa_mask, true_aas[var_aa_mask]], 1e-300)))) if n_var_aa > 0 else None
    var_cod_ll = float(np.mean(np.log(np.maximum(uncond_post[var_aa_mask, true_cods[var_aa_mask]], 1e-300)))) if n_var_aa > 0 else None

    n_div_aa = int(np.sum(div_cons_aa_mask))
    div_aa_acc = float(np.mean((pred_uncond_aa == true_aas)[div_cons_aa_mask])) if n_div_aa > 0 else None
    div_aa_ll = float(np.mean(np.log(np.maximum(uncond_aa_post[div_cons_aa_mask, true_aas[div_cons_aa_mask]], 1e-300)))) if n_div_aa > 0 else None

    return {
        "aacond_overall_codon_acc": aacond_all_acc,
        "aacond_syn_codon_acc": aacond_syn_acc,
        "aacond_tip_ll_per_codon": aacond_ll_per_codon,
        "r_conf_vs_syn_cons": r_conf,
        "uncond_overall_codon_acc": uncond_cod_acc,
        "uncond_overall_aa_acc": uncond_aa_acc,
        "uncond_tip_ll_per_codon": uncond_ll_per_codon,
        "uncond_tip_aa_ll_per_site": uncond_aa_ll_per_site,
        "n_var_aa_cols": n_var_aa,
        "var_aa_nonsyn_acc": var_aa_acc,
        "var_aa_ll_per_site": var_aa_ll,
        "var_aa_codon_ll_per_codon": var_cod_ll,
        "n_diverged_from_hom_cons_aa_cols": n_div_aa,
        "diverged_from_hom_cons_aa_acc": div_aa_acc,
        "diverged_from_hom_cons_aa_ll": div_aa_ll,
    }


def aggregate_gene_metrics(gene_rows: List[dict], model_names: List[str]) -> dict:
    """Aggregate both gene-averaged and codon-weighted metrics across a list of evaluated genes."""
    if not gene_rows:
        return {"n_genes": 0}
    out = {
        "n_genes": len(gene_rows),
        "total_codons": int(sum(g["n_codons"] for g in gene_rows)),
        "total_var_aa_cols": int(sum(g["n_var_aa_cols"] for g in gene_rows)),
        "total_diverged_aa_cols": int(sum(g["n_diverged_aa_cols"] for g in gene_rows)),
        "mean_max_train_codon_id": float(np.mean([g["max_train_codon_id"] for g in gene_rows])),
        "mean_max_train_aa_id": float(np.mean([g["max_train_aa_id"] for g in gene_rows])),
        "models": {},
    }
    for m in model_names:
        m_list = [g["models"][m] for g in gene_rows if m in g["models"]]
        if not m_list:
            continue
        cod_weights = np.array([g["n_codons"] for g in gene_rows], dtype=np.float64)
        var_weights = np.array([g["n_var_aa_cols"] for g in gene_rows], dtype=np.float64)
        div_weights = np.array([g["n_diverged_aa_cols"] for g in gene_rows], dtype=np.float64)

        def w_avg(key: str, w_arr: np.ndarray) -> Optional[float]:
            vals = [(x[key], w) for x, w in zip(m_list, w_arr) if x.get(key) is not None and w > 0]
            if not vals:
                return None
            return float(sum(v * w for v, w in vals) / sum(w for _, w in vals))

        def g_avg(key: str) -> Optional[float]:
            vals = [x[key] for x in m_list if x.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        out["models"][m] = {
            "aacond_overall_codon_acc_gene_mean": g_avg("aacond_overall_codon_acc"),
            "aacond_overall_codon_acc_codon_weighted": w_avg("aacond_overall_codon_acc", cod_weights),
            "aacond_syn_codon_acc_gene_mean": g_avg("aacond_syn_codon_acc"),
            "aacond_tip_ll_per_codon": w_avg("aacond_tip_ll_per_codon", cod_weights),
            "mean_r_conf_vs_syn_cons": g_avg("r_conf_vs_syn_cons"),
            "uncond_overall_codon_acc": w_avg("uncond_overall_codon_acc", cod_weights),
            "uncond_overall_aa_acc": w_avg("uncond_overall_aa_acc", cod_weights),
            "uncond_tip_ll_per_codon": w_avg("uncond_tip_ll_per_codon", cod_weights),
            "var_aa_nonsyn_acc_site_weighted": w_avg("var_aa_nonsyn_acc", var_weights),
            "var_aa_nonsyn_acc_gene_mean": g_avg("var_aa_nonsyn_acc"),
            "var_aa_ll_per_site": w_avg("var_aa_ll_per_site", var_weights),
            "var_aa_codon_ll_per_codon": w_avg("var_aa_codon_ll_per_codon", var_weights),
            "diverged_from_hom_cons_aa_acc": w_avg("diverged_from_hom_cons_aa_acc", div_weights),
            "diverged_from_hom_cons_aa_ll": w_avg("diverged_from_hom_cons_aa_ll", div_weights),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--r3-ckpt", type=str, required=True)
    parser.add_argument("--r4-ckpt", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    t_all = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Benchmark 3B: PhyloCodon Head-to-Head] Running on {device}...", flush=True)

    r3_model, r4_head, cal, m_max = load_v4_models_offline(args.r3_ckpt, args.r4_ckpt, device)
    z = np.load(args.bundle, allow_pickle=False)
    meta = json.loads(bytes(z["meta_json_bytes"]).decode("utf-8"))

    model_order = [
        "Homolog_Consensus_Baseline",
        "Rung0_MG94_MultiHit_CF3x4_5p",
        "Rung1_FEL_CF3x4",
        "Rung2a_K4_ESM2_CF3x4",
        "Rung3_HyphAeonGen_v4_Site_ZS_CF3x4",
        "Rung4_HyphAeonGen_v4_BranchCTMC_ZS_CF3x4",
        "Rung4_HyphAeonGen_v4_Gibbs_ZS_CF3x4",
        "Rung4_HyphAeonGen_v4_ICM_ZS_CF3x4",
        "Rung0_MG94_MultiHit_F61_5p",
        "Rung1_FEL_F61",
        "Rung2a_K4_ESM2_F61",
        "Rung3_HyphAeonGen_v4_Site_ZS_F61",
        "Rung4_HyphAeonGen_v4_BranchCTMC_ZS_F61",
        "Rung4_HyphAeonGen_v4_Gibbs_ZS_F61",
        "Rung4_HyphAeonGen_v4_ICM_ZS_F61",
    ]

    all_evaluated_genes: List[dict] = []
    by_split_genes: Dict[str, List[dict]] = {"Enterobacteriaceae": [], "Bacillaceae": [], "Streptomycetaceae": []}

    for gmeta in meta["genes"]:
        g_idx = int(gmeta["global_idx"])
        p = f"g{g_idx:03d}_"
        split_name = gmeta["split"]
        focal_acc = gmeta["strain"]
        train_strains = gmeta["train_strains"]
        root_node = gmeta["root_sub"]

        cod_tr = z[p + "enc_codons_train"].astype(np.int64)  # [L, N_tr]
        aa_tr = z[p + "enc_aas_train"].astype(np.int64)
        dmat_nt_tr = z[p + "dist_nt_train"].astype(np.float64)
        true_cods = z[p + "true_cods_v4"].astype(np.int64)
        true_aas = z[p + "true_aas_v4"].astype(np.int64)
        syn_mask = z[p + "syn_mask"].astype(bool)
        f_esm = z[p + "f_esm"].astype(np.float32)
        sig_esm = z[p + "sigma_esm"].astype(np.float32)
        e_src = z[p + "edge_src"]
        e_dst = z[p + "edge_dst"]
        e_rev = z[p + "edge_rev"]
        e_feat = z[p + "edge_feat"]
        L, N_tr = cod_tr.shape

        # Build training leaf likelihood dictionary (0 focal leakage)
        leaf_likes_tr: Dict[str, np.ndarray] = {}
        hom_counts61 = np.full(61, 0.5, dtype=np.float64)
        for ti, st_acc in enumerate(train_strains):
            col_c = cod_tr[:, ti]
            ll = np.ones((L, 61), dtype=np.float64)
            valid = col_c < 61
            ll[valid] = 0.0
            ll[np.nonzero(valid)[0], col_c[valid]] = 1.0
            leaf_likes_tr[st_acc] = ll
            np.add.at(hom_counts61, col_c[valid], 1.0)
        pi_emp61 = hom_counts61 / np.sum(hom_counts61)

        # Variable AA columns in training homologs & diverged-from-homolog-consensus AA columns
        var_aa_mask = np.zeros(L, dtype=bool)
        hom_cons_aa = np.zeros(L, dtype=np.int64)
        hom_cons_post = np.zeros((L, 61), dtype=np.float64)
        for i in range(L):
            va = aa_tr[i, aa_tr[i] < 20]
            if va.size >= 2 and np.unique(va).size >= 2:
                var_aa_mask[i] = True
            if va.size > 0:
                hom_cons_aa[i] = int(Counter(va.tolist()).most_common(1)[0][0])
            else:
                hom_cons_aa[i] = int(np.argmax(pi_emp61 @ CODON_TO_AA_ONEHOT))
            vc = cod_tr[i, cod_tr[i] < 61]
            cnt_c = np.bincount(vc, minlength=61).astype(np.float64) + 0.05 * pi_emp61
            hom_cons_post[i] = cnt_c / np.sum(cnt_c)
        div_cons_aa_mask = true_aas != hom_cons_aa

        # Zero-Shot Cross-Kingdom HyphAeon-Gen v4 inference STRICTLY on training homologs!
        land = infer_v4_landscape(
            cod_tr, aa_tr, dmat_nt_tr, f_esm, sig_esm, e_src, e_dst, e_rev, e_feat,
            r3_model, r4_head, cal, m_max, device,
        )

        gene_models_out: Dict[str, dict] = {}
        gene_models_out["Homolog_Consensus_Baseline"] = evaluate_tip_predictions(
            hom_cons_post, true_cods, true_aas, syn_mask, aa_tr, cod_tr, var_aa_mask, div_cons_aa_mask
        )

        # Evaluate full hierarchy under BOTH locked CF3x4 neutral base AND homolog-empirical F61 neutral base!
        for base_tag, pi_base in [("CF3x4", land["pi_cf"]), ("F61", pi_emp61)]:
            def make_qmut(kp, d2, d3):
                if base_tag == "CF3x4":
                    return build_multihit_qmut(land["pi_pos"], pi_base, kp, delta_2h=d2, delta_3h=d3)
                return build_f61_multihit_qmut(pi_base, kp, delta_2h=d2, delta_3h=d3)

            # 1) Rung 0: MG94 + MultiHit (5p ML strictly on training homologs!)
            zero_w = np.zeros((L, 20), dtype=np.float64)
            ones_L = np.ones(L, dtype=np.float64)

            def r0_nll(th):
                kp = math.exp(float(np.clip(th[0], -1.0, 2.8)))
                d2 = math.exp(float(np.clip(th[1], -9.0, -0.7)))
                d3 = math.exp(float(np.clip(th[2], -11.0, -1.2)))
                sc = math.exp(float(np.clip(th[3], -2.5, 4.0)))
                om = math.exp(float(np.clip(th[4], -4.5, 1.5)))
                _, Qs, Qn, _ = make_qmut(kp, d2, d3)
                # Single-site eigendecomp broadcast across L sites for 50x faster Rung-0 fit!
                pi1, sq1, isq1, ev1, evec1, _ = build_site_eigen_system_f64(Qs, Qn, pi_base, np.zeros((1, 20)), np.ones(1), np.array([om]), m_max=m_max)
                ll_tr, _, _, _ = felsenstein_train_ll_and_focal_posterior(
                    root_node,
                    leaf_likes_tr,
                    focal_acc,
                    np.broadcast_to(pi1, (L, 61)),
                    np.broadcast_to(sq1, (L, 61)),
                    np.broadcast_to(isq1, (L, 61)),
                    np.broadcast_to(ev1, (L, 61)),
                    np.broadcast_to(evec1, (L, 61, 61)),
                    sc,
                    need_focal_post=False,
                )
                return -ll_tr

            x0_r0 = [math.log(3.0), math.log(0.02), math.log(0.002), math.log(max(gmeta["s_nt_scale"], 1.5)), math.log(0.15)]
            simp0 = np.repeat(np.asarray(x0_r0, dtype=np.float64)[None, :], 6, axis=0)
            for ks in range(5):
                simp0[ks + 1, ks] += 0.35
            res0 = minimize(
                r0_nll,
                x0=x0_r0,
                method="Nelder-Mead",
                options={"initial_simplex": simp0, "maxiter": 90, "xatol": 2e-3, "fatol": 2e-2},
            )
            kp0 = math.exp(float(np.clip(res0.x[0], -1.0, 2.8)))
            d20 = math.exp(float(np.clip(res0.x[1], -9.0, -0.7)))
            d30 = math.exp(float(np.clip(res0.x[2], -11.0, -1.2)))
            sc0 = math.exp(float(np.clip(res0.x[3], -2.5, 4.0)))
            om0 = math.exp(float(np.clip(res0.x[4], -4.5, 1.5)))
            _, Q_syn_b, Q_nsyn_b, _ = make_qmut(kp0, d20, d30)

            pi_r0, sq_r0, isq_r0, ev_r0, evec_r0, _ = build_site_eigen_system_f64(
                Q_syn_b, Q_nsyn_b, pi_base, zero_w, ones_L, np.full(L, om0), m_max=m_max
            )
            ll_tr0, _, post_r0, _ = felsenstein_train_ll_and_focal_posterior(
                root_node, leaf_likes_tr, focal_acc, pi_r0, sq_r0, isq_r0, ev_r0, evec_r0, sc0, need_focal_post=True
            )
            gene_models_out[f"Rung0_MG94_MultiHit_{base_tag}_5p"] = evaluate_tip_predictions(
                post_r0, true_cods, true_aas, syn_mask, aa_tr, cod_tr, var_aa_mask, div_cons_aa_mask
            )

            # 2) Rung 1: +FEL (per-site rates strictly on training homologs!)
            a_fel, om_fel = fit_sitewise_fel_on_subtree(
                root_node, leaf_likes_tr, focal_acc, Q_syn_b, Q_nsyn_b, pi_base, sc0, om0
            )
            pi_r1, sq_r1, isq_r1, ev_r1, evec_r1, _ = build_site_eigen_system_f64(
                Q_syn_b, Q_nsyn_b, pi_base, zero_w, a_fel, om_fel, m_max=m_max
            )
            _, _, post_r1, _ = felsenstein_train_ll_and_focal_posterior(
                root_node, leaf_likes_tr, focal_acc, pi_r1, sq_r1, isq_r1, ev_r1, evec_r1, sc0, need_focal_post=True
            )
            gene_models_out[f"Rung1_FEL_{base_tag}"] = evaluate_tip_predictions(
                post_r1, true_cods, true_aas, syn_mask, aa_tr, cod_tr, var_aa_mask, div_cons_aa_mask
            )

            # 3) Rung 2a: +K4 Dispersed ESM-2 (optimize beta_0, c_scale, omega_e strictly on training homologs!)
            pi_aa_base = np.bincount(CODON_TO_AA_NP, weights=pi_base, minlength=20).astype(np.float64)
            w_esm_base = land["f_esm"] - np.log(np.maximum(pi_aa_base, 1e-12))[None, :]
            w_esm_base -= np.mean(w_esm_base, axis=1, keepdims=True)

            best_ll2a = ll_tr0
            b0_2a, sc_2a, oe_2a = 0.0, sc0, om0
            for b0_g in (0.25, 0.50, 0.75, 1.05):
                for oe_g in (om0, min(om0 * 1.6, 3.0), min(om0 * 2.6, 4.0), 1.0):
                    pi2, sq2, isq2, ev2, evec2, _ = build_site_eigen_system_f64(
                        Q_syn_b, Q_nsyn_b, pi_base, b0_g * w_esm_base, ones_L, np.full(L, oe_g), m_max=m_max
                    )
                    for cm in (0.75, 0.92, 1.0, 1.12, 1.30):
                        sc_g = float(np.clip(sc0 * cm, math.exp(-2.5), math.exp(4.0)))
                        ll_g, _, _, _ = felsenstein_train_ll_and_focal_posterior(
                            root_node, leaf_likes_tr, focal_acc, pi2, sq2, isq2, ev2, evec2, sc_g, need_focal_post=False
                        )
                        if ll_g > best_ll2a:
                            best_ll2a, b0_2a, sc_2a, oe_2a = ll_g, b0_g, sc_g, oe_g

            for step_b, step_f in ((0.12, 1.16), (0.05, 1.06)):
                for cand_b in (max(0.0, b0_2a - step_b), min(3.0, b0_2a + step_b)):
                    pi2, sq2, isq2, ev2, evec2, _ = build_site_eigen_system_f64(
                        Q_syn_b, Q_nsyn_b, pi_base, cand_b * w_esm_base, ones_L, np.full(L, oe_2a), m_max=m_max
                    )
                    ll_c, _, _, _ = felsenstein_train_ll_and_focal_posterior(
                        root_node, leaf_likes_tr, focal_acc, pi2, sq2, isq2, ev2, evec2, sc_2a, need_focal_post=False
                    )
                    if ll_c > best_ll2a:
                        best_ll2a, b0_2a = ll_c, cand_b
                for cand_oe in (max(0.01, oe_2a / step_f), min(7.0, oe_2a * step_f)):
                    pi2, sq2, isq2, ev2, evec2, _ = build_site_eigen_system_f64(
                        Q_syn_b, Q_nsyn_b, pi_base, b0_2a * w_esm_base, ones_L, np.full(L, cand_oe), m_max=m_max
                    )
                    ll_c, _, _, _ = felsenstein_train_ll_and_focal_posterior(
                        root_node, leaf_likes_tr, focal_acc, pi2, sq2, isq2, ev2, evec2, sc_2a, need_focal_post=False
                    )
                    if ll_c > best_ll2a:
                        best_ll2a, oe_2a = ll_c, cand_oe
                pi2, sq2, isq2, ev2, evec2, _ = build_site_eigen_system_f64(
                    Q_syn_b, Q_nsyn_b, pi_base, b0_2a * w_esm_base, ones_L, np.full(L, oe_2a), m_max=m_max
                )
                for cand_sc in (max(math.exp(-2.5), sc_2a / step_f), min(math.exp(4.0), sc_2a * step_f)):
                    ll_c, _, _, _ = felsenstein_train_ll_and_focal_posterior(
                        root_node, leaf_likes_tr, focal_acc, pi2, sq2, isq2, ev2, evec2, cand_sc, need_focal_post=False
                    )
                    if ll_c > best_ll2a:
                        best_ll2a, sc_2a = ll_c, cand_sc

            pi_r2a, sq_r2a, isq_r2a, ev_r2a, evec_r2a, _ = build_site_eigen_system_f64(
                Q_syn_b, Q_nsyn_b, pi_base, b0_2a * w_esm_base, ones_L, np.full(L, oe_2a), m_max=m_max
            )
            _, _, post_r2a, _ = felsenstein_train_ll_and_focal_posterior(
                root_node, leaf_likes_tr, focal_acc, pi_r2a, sq_r2a, isq_r2a, ev_r2a, evec_r2a, sc_2a, need_focal_post=True
            )
            gene_models_out[f"Rung2a_K4_ESM2_{base_tag}"] = evaluate_tip_predictions(
                post_r2a, true_cods, true_aas, syn_mask, aa_tr, cod_tr, var_aa_mask, div_cons_aa_mask
            )

            # 4) Rung 3: HyphAeon-Gen v4 (Site, Zero-Shot Mammals -> Bacteria; 1 scalar tree scale on train_ll!)
            if base_tag == "CF3x4":
                Qs_r3, Qn_r3 = land["Q_syn"], land["Q_nsyn"]
                w_r3_use = land["w_r3"]
            else:
                _, Qs_r3, Qn_r3, _ = build_f61_multihit_qmut(pi_emp61, cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"])
                # Recompute w_r3 cleanly relative to log(pi_aa_emp) using locked beta_i * w_esm_base + eta_i * dh_r3
                w_r3_use = land["beta_i"][:, None] * w_esm_base + land["eta_i"][:, None] * land["dh_r3"]

            pi_r3, sq_r3, isq_r3, ev_r3, evec_r3, exit_r3 = build_site_eigen_system_f64(
                Qs_r3, Qn_r3, pi_base, w_r3_use, land["alpha_r3"], land["omega_r3"], m_max=m_max
            )
            res_sc3 = minimize_scalar(
                lambda lsc: -felsenstein_train_ll_and_focal_posterior(
                    root_node, leaf_likes_tr, focal_acc, pi_r3, sq_r3, isq_r3, ev_r3, evec_r3, math.exp(float(lsc)), need_focal_post=False
                )[0],
                bounds=(-2.5, 4.0),
                method="bounded",
                options={"xatol": 2e-3},
            )
            sc_r3 = math.exp(float(res_sc3.x))
            _, _, post_r3, t_focal_r3 = felsenstein_train_ll_and_focal_posterior(
                root_node, leaf_likes_tr, focal_acc, pi_r3, sq_r3, isq_r3, ev_r3, evec_r3, sc_r3, need_focal_post=True
            )
            gene_models_out[f"Rung3_HyphAeonGen_v4_Site_ZS_{base_tag}"] = evaluate_tip_predictions(
                post_r3, true_cods, true_aas, syn_mask, aa_tr, cod_tr, var_aa_mask, div_cons_aa_mask
            )

            # 5) Rung 4: HyphAeon-Gen v4 (+Sparse J_ij BranchCTMC, Collapsed-Gibbs, & ICM tip refinement!)
            p3_aa_tip = post_r3 @ CODON_TO_AA_ONEHOT
            p3_aa_tip /= np.maximum(np.sum(p3_aa_tip, axis=1, keepdims=True), 1e-300)
            eta_vec = land["eta_i"]
            w_loc_ctmc = w_r3_use.copy()
            for ii in range(L):
                for jj, Jm in land["nbrs"][ii]:
                    w_loc_ctmc[ii] += float(eta_vec[ii] * eta_vec[jj]) * (Jm @ p3_aa_tip[jj])
            pi_r4c, sq_r4c, isq_r4c, ev_r4c, evec_r4c, _ = build_site_eigen_system_f64(
                Qs_r3, Qn_r3, pi_base, w_loc_ctmc, land["alpha_r3"], land["omega_r3"], m_max=m_max
            )
            _, _, post_r4_ctmc, _ = felsenstein_train_ll_and_focal_posterior(
                root_node, leaf_likes_tr, focal_acc, pi_r4c, sq_r4c, isq_r4c, ev_r4c, evec_r4c, sc_r3, need_focal_post=True
            )
            gene_models_out[f"Rung4_HyphAeonGen_v4_BranchCTMC_ZS_{base_tag}"] = evaluate_tip_predictions(
                post_r4_ctmc, true_cods, true_aas, syn_mask, aa_tr, cod_tr, var_aa_mask, div_cons_aa_mask
            )

            icm_cod_r4, post_r4_gibbs = refine_tip_rung4_icm_and_gibbs(
                post_r3, land, exit_r3, t_focal_r3, w_r3_override=w_r3_use, seed=2027 + g_idx
            )
            gene_models_out[f"Rung4_HyphAeonGen_v4_Gibbs_ZS_{base_tag}"] = evaluate_tip_predictions(
                post_r4_gibbs, true_cods, true_aas, syn_mask, aa_tr, cod_tr, var_aa_mask, div_cons_aa_mask
            )
            gene_models_out[f"Rung4_HyphAeonGen_v4_ICM_ZS_{base_tag}"] = evaluate_tip_predictions(
                post_r4_gibbs, true_cods, true_aas, syn_mask, aa_tr, cod_tr, var_aa_mask, div_cons_aa_mask,
                icm_override_uncond_cod=icm_cod_r4,
            )

        g_rec = {
            "global_idx": g_idx,
            "split": split_name,
            "strain": focal_acc,
            "n_codons": L,
            "n_homologs": N_tr,
            "n_var_aa_cols": int(np.sum(var_aa_mask)),
            "n_diverged_aa_cols": int(np.sum(div_cons_aa_mask)),
            "max_train_codon_id": gmeta["max_train_codon_id"],
            "max_train_aa_id": gmeta["max_train_aa_id"],
            "ref_step3_mg94_hky": gmeta["ref_step3_mg94_hky"],
            "models": gene_models_out,
        }
        all_evaluated_genes.append(g_rec)
        by_split_genes[split_name].append(g_rec)

        if (g_idx + 1) % 10 == 0 or (g_idx + 1) == len(meta["genes"]):
            r0_v = gene_models_out["Rung0_MG94_MultiHit_CF3x4_5p"]
            r3_v = gene_models_out["Rung3_HyphAeonGen_v4_Site_ZS_CF3x4"]
            r4_v = gene_models_out["Rung4_HyphAeonGen_v4_Gibbs_ZS_CF3x4"]
            print(
                f"  [{g_idx+1:2d}/{len(meta['genes'])} {split_name:18s}] VarAA_Acc: R0={r0_v['var_aa_nonsyn_acc'] or 0:.3f} -> "
                f"R3={r3_v['var_aa_nonsyn_acc'] or 0:.3f} -> R4={r4_v['var_aa_nonsyn_acc'] or 0:.3f} | "
                f"AACond_F61_R3={gene_models_out['Rung3_HyphAeonGen_v4_Site_ZS_F61']['aacond_overall_codon_acc']:.3f}",
                flush=True,
            )

    # Aggregate summaries overall, per split, and per max_train_codon_id bin (<40%, 40-60%, >=60%)
    overall_summary = aggregate_gene_metrics(all_evaluated_genes, model_order)
    split_summaries = {sp: aggregate_gene_metrics(by_split_genes[sp], model_order) for sp in ["Enterobacteriaceae", "Bacillaceae", "Streptomycetaceae"]}

    id_bins_defs = [
        ("<40%", lambda cid: cid < 0.40),
        ("40-60%", lambda cid: 0.40 <= cid < 0.60),
        (">=60%", lambda cid: cid >= 0.60),
    ]
    overall_by_codon_id_bin = {
        blabel: aggregate_gene_metrics([g for g in all_evaluated_genes if bfn(g["max_train_codon_id"])], model_order)
        for blabel, bfn in id_bins_defs
    }
    split_by_codon_id_bin = {
        sp: {
            blabel: aggregate_gene_metrics([g for g in by_split_genes[sp] if bfn(g["max_train_codon_id"])], model_order)
            for blabel, bfn in id_bins_defs
        }
        for sp in ["Enterobacteriaceae", "Bacillaceae", "Streptomycetaceae"]
    }

    phylocodon_published_context = {
        "preprint": "Froehlich, Engel, Kelvin, & Koeppl (2026), 'PhyloCodon learns evolutionary constraints on synonymous codon choice', bioRxiv 2026.12.06.771670v1",
        "model_parameters": 2_200_000_000,
        "training_corpus": "Unaligned CDSs across 82,349 bacterial strains (requires ground-truth focal AA sequence as input; cannot predict nonsynonymous amino acids or evaluate tree log-likelihoods)",
        "hyphaeon_gen_v4_parameters": 2_407_165,
        "hyphaeon_gen_v4_training_corpus": "100% mammalian TOGA alignments (0 bacterial training genomes; true zero-shot cross-kingdom transfer)",
        "phylocodon_reported_benchmarks": {
            "conservation_stratified_codon_accuracy_range": [0.584, 0.845],
            "paired_gain_over_first_order_markov_closest_clade_pp": 7.5,
            "paired_gain_over_first_order_markov_distant_clade_0p55_0p63_subs_pp": 2.8,
        },
        "alignment_free_whole_proteome_baselines": meta["alignment_free_split_summaries"],
        "step3_mg94_hky_reference_summaries": meta["ref_mg94_summaries"],
    }

    out_payload = {
        "benchmark": "3B_head_to_head_vs_phylocodon_2026_12_06_771670v1",
        "device": str(device),
        "elapsed_sec": round(time.time() - t_all, 2),
        "zero_leakage_protocol": "Focal nucleotide and amino-acid sequences strictly masked (L_focal = ones(L, 61)) during all K=4 ESM-2, ML, Rung 3 encode_clade, and Rung 4 J_ij inferences",
        "phylocodon_published_and_alignment_free_context": phylocodon_published_context,
        "overall_50_genes_summary": overall_summary,
        "by_split_summary": split_summaries,
        "overall_by_codon_identity_bin": overall_by_codon_id_bin,
        "by_split_and_codon_identity_bin": split_by_codon_id_bin,
        "per_gene_results": all_evaluated_genes,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.parent / f".tmp_{os.getpid()}_{out_p.name}"
    tmp_p.write_text(json.dumps(out_payload, indent=2) + "\n")
    os.replace(tmp_p, out_p)

    print(f"\n[Benchmark 3B] SAVED {out_p} in {out_payload['elapsed_sec']}s!", flush=True)
    print("\n--- OVERALL 50-GENE SUMMARY ---")
    for m in model_order:
        ms = overall_summary["models"][m]
        print(
            f"  {m:40s} | AACond_All={100*(ms['aacond_overall_codon_acc_gene_mean'] or 0):5.2f}% "
            f"Syn={100*(ms['aacond_syn_codon_acc_gene_mean'] or 0):5.2f}% "
            f"| VarAA_Acc={100*(ms['var_aa_nonsyn_acc_site_weighted'] or 0):5.2f}% "
            f"DivAA_Acc={100*(ms['diverged_from_hom_cons_aa_acc'] or 0):5.2f}% "
            f"| Uncond_LL/cod={ms['uncond_tip_ll_per_codon']:7.4f}"
        )


if __name__ == "__main__":
    main()
