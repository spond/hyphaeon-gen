#!/usr/bin/env python3
"""Task 2A (workstation): Classical & Neural Phylogenetic Baselines on 100 Stratified Unseen <30%-ID TOGA Test Genes.

Evaluates all 8 models with exact float64 Felsenstein pruning on the canonical Saitou-Nei NJ tree
and exact sister-species cherry conditional log-likelihood decomposition (All / Var-Codon / Var-AA):
  1. Rung 0: MG94+MultiHit               (5 free ML params/gene: lambda, omega, kappa, delta_2H, delta_3H)
  2. MG94+MultiHit+Gamma4                (6 free ML params/gene: + 4-cat discrete Yang 1994 Gamma alpha_Gamma)
  3. Rung 1: MG94+MultiHit+FEL           (2L + 5 free ML params/gene: per-site (alpha_i, beta_i) + LRT p<0.05)
  4. Rung 2a: +K4 ESM-2                  (6 free ML params/gene: lambda, omega_0, beta_0, kappa, delta_2H, delta_3H)
  5. Rung 2a + Gamma4                    (7 free ML params/gene: K=4 ESM-2 + 4-cat discrete Gamma alpha_Gamma)
  6. Rung 2b: +K4 ESM-2 + ExcessFEL      (2L + 6 free ML params/gene: per-site excess (alpha_i, omega_i) + LRT p<0.05)
  7. Rung 3: HyphAeon-Gen v4 (Site, ZS)  (1 free tree-scale scalar lambda/gene; also records 0-param LogL)
  8. Rung 4: HyphAeon-Gen v4 (Path-Int)  (64-bridge Hobolth-Stone coupled cherry LogL gain over Rung 3 across sister cherries)
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS per worker before importing numpy/scipy/torch so Pool(20) scales linearly on 24 cores
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import math
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import eigh as scipy_eigh
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammainc, gammaincinv, logsumexp as scipy_logsumexp
from scipy.stats import chi2, ttest_1samp, wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from v4_primitives import (  # noqa: E402
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    HyphAeonGenV4Rung3,
    UnifiedRung4Head,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
    install_numpy_pickle_shim,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    select_k_dispersed_medoids,
)

MODEL_ORDER = [
    "1_Rung0_MG94_MultiHit",
    "2_MG94_MultiHit_Gamma4",
    "3_Rung1_MG94_MultiHit_FEL",
    "4_Rung2a_K4_ESM2",
    "5_Rung2a_K4_ESM2_Gamma4",
    "6_Rung2b_K4_ESM2_ExcessFEL",
    "7_Rung3_HyphAeon_v4_Site_ZS",
    "8_Rung4_HyphAeon_v4_Coupled_PI",
]


def _torch_load_compat(path: str):
    import torch
    install_numpy_pickle_shim()
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def discrete_gamma4_rates(alpha: float) -> np.ndarray:
    """Yang (1994) 4-category discrete Gamma category means normalized to unit mean."""
    a = float(np.clip(alpha, 0.05, 200.0))
    if a >= 150.0:
        return np.ones(4, dtype=np.float64)
    probs = np.array([0.25, 0.50, 0.75], dtype=np.float64)
    qs = gammaincinv(a, probs) / a
    cum = np.zeros(5, dtype=np.float64)
    cum[1:4] = gammainc(a + 1.0, qs * a)
    cum[4] = 1.0
    means = np.diff(cum) * 4.0
    means = np.maximum(means, 1e-8)
    return means / float(means.mean())


def safe_eigh_f64_batch(S_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Guaranteed-convergent float64 symmetric eigendecomposition for [S, 61, 61] or [61, 61]."""
    if S_b.ndim == 2:
        mat = 0.5 * (S_b + S_b.T)
        try:
            ev, vc = np.linalg.eigh(mat)
        except np.linalg.LinAlgError:
            try:
                ev, vc = scipy_eigh(mat, driver="evr", check_finite=False)
            except Exception:
                ev, vc = scipy_eigh(mat, driver="ev", check_finite=False)
        return np.minimum(ev, 0.0), vc

    try:
        ev, vc = np.linalg.eigh(S_b)
        return np.minimum(ev, 0.0), vc
    except np.linalg.LinAlgError:
        S_n = S_b.shape[0]
        ev_out = np.empty((S_n, 61), dtype=np.float64)
        vc_out = np.empty((S_n, 61, 61), dtype=np.float64)
        for idx in range(S_n):
            ev_out[idx], vc_out[idx] = safe_eigh_f64_batch(S_b[idx])
        return ev_out, vc_out


def build_site_ctmc_batch_f64(
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    w_aa_Lx20: np.ndarray,
    alpha_vec: np.ndarray,
    omega_vec: np.ndarray,
    m_max: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Construct exact reversible [L, 61, 61] codon CTMCs and stationary [L, 61] pi_b in float64."""
    L = w_aa_Lx20.shape[0]
    w_c = w_aa_Lx20[:, CODON_TO_AA_NP]  # [L, 61]
    w_shift = np.clip(w_c - np.max(w_c, axis=1, keepdims=True), -70.0, 0.0)
    pi_b = pi_cf[None, :] * np.exp(w_shift)
    pi_b /= pi_b.sum(axis=1, keepdims=True)

    delta_c = w_shift[:, None, :] - w_shift[:, :, None]  # w_to - w_from
    phi_mat = phi_cap_np(delta_c, m_max=m_max)
    Q_b = alpha_vec[:, None, None] * (
        Q_syn[None, :, :] + omega_vec[:, None, None] * Q_nsyn[None, :, :] * phi_mat
    )
    idx61 = np.arange(61)
    Q_b[:, idx61, idx61] = 0.0
    Q_b[:, idx61, idx61] = -Q_b.sum(axis=2)

    # Check detailed balance on up to 8 spread sites
    chk_idx = np.unique(np.linspace(0, L - 1, min(L, 8), dtype=int))
    flux = pi_b[chk_idx, :, None] * Q_b[chk_idx]
    db_err = float(np.max(np.abs(flux - np.swapaxes(flux, 1, 2))))
    assert db_err < 1e-12, f"Codon CTMC detailed balance violation: {db_err}"
    return Q_b, pi_b, db_err


def prepare_nj_leaf_liks_f64(enc_codons: np.ndarray) -> np.ndarray:
    """Return [N, L, 61] float64 leaf likelihoods (1 at observed codon, all 1s on gaps >=61)."""
    L, N = enc_codons.shape
    leaf_liks = np.ones((N, L, 61), dtype=np.float64)
    for u in range(N):
        col = enc_codons[:, u]
        valid = col < 61
        if np.any(valid):
            leaf_liks[u, valid, :] = 0.0
            leaf_liks[u, valid, col[valid]] = 1.0
    return leaf_liks


def felsenstein_homog_f64(
    Q_single: np.ndarray,
    pi_single: np.ndarray,
    c_tree: float,
    leaf_liks: np.ndarray,
    tree_spec: dict,
    rate_cats: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact float64 Felsenstein site log-likelihoods [L] for a site-homogeneous 61x61 Q (optional K rate categories)."""
    rates = np.ones(1, dtype=np.float64) if rate_cats is None else np.asarray(rate_cats, dtype=np.float64)
    K = len(rates)
    N, L, _ = leaf_liks.shape
    n_nodes = tree_spec["n_nodes"]
    root_id = tree_spec["root_id"]

    sq_pi = np.sqrt(np.maximum(pi_single, 1e-300))
    isq_pi = 1.0 / sq_pi
    S = sq_pi[:, None] * Q_single * isq_pi[None, :]
    evals, evecs = safe_eigh_f64_batch(S)
    left = evecs * isq_pi[:, None]   # [61, 61]
    right_T = (evecs * sq_pi[:, None]).T  # [61, 61]

    liks: List[Optional[np.ndarray]] = [None] * n_nodes
    lscs: List[Optional[np.ndarray]] = [None] * n_nodes
    for u in range(N):
        liks[u] = np.broadcast_to(leaf_liks[u][None, :, :], (K, L, 61))
        lscs[u] = np.zeros((K, L), dtype=np.float64)

    for nodes_h, chL, chR, tL_np, tR_np in tree_spec["levels"]:
        for idx_m, u in enumerate(nodes_h):
            cL, cR = int(chL[idx_m]), int(chR[idx_m])
            tL, tR = float(tL_np[idx_m]) * c_tree, float(tR_np[idx_m]) * c_tree

            # Left and right messages for all K categories
            expL = np.exp((rates[:, None] * tL) * evals[None, :])  # [K, 61]
            PL = np.maximum((left[None, :, :] * expL[:, None, :]) @ right_T[None, :, :], 0.0)  # [K, 61, 61]
            expR = np.exp((rates[:, None] * tR) * evals[None, :])
            PR = np.maximum((left[None, :, :] * expR[:, None, :]) @ right_T[None, :, :], 0.0)

            msgL = np.matmul(liks[cL], np.swapaxes(PL, 1, 2))  # [K, L, 61]
            msgR = np.matmul(liks[cR], np.swapaxes(PR, 1, 2))
            acc = np.maximum(msgL * msgR, 1e-300)
            mx = np.maximum(np.max(acc, axis=-1, keepdims=True), 1e-300)
            liks[u] = acc / mx
            lscs[u] = lscs[cL] + lscs[cR] + np.log(mx[..., 0])

    root_lik = liks[root_id]  # [K, L, 61]
    rp = np.maximum(np.sum(root_lik * pi_single[None, None, :], axis=-1), 1e-300)  # [K, L]
    cat_lls = np.log(rp) + lscs[root_id]  # [K, L]
    if K == 1:
        return cat_lls[0]
    return scipy_logsumexp(cat_lls, axis=0) - math.log(float(K))


def eigh_site_batch_f64(Q_b: np.ndarray, pi_b: np.ndarray):
    """Precompute symmetric eigendecomposition of [L, 61, 61] reversible generators in float64."""
    sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
    isq_pi = 1.0 / sq_pi
    S_b = sq_pi[:, :, None] * Q_b * isq_pi[:, None, :]
    S_b = 0.5 * (S_b + np.swapaxes(S_b, 1, 2))
    evals, evecs = safe_eigh_f64_batch(S_b)
    return sq_pi, isq_pi, evals, evecs


def felsenstein_heterog_from_eigh_f64(
    pi_b: np.ndarray,
    sq_pi: np.ndarray,
    isq_pi: np.ndarray,
    evals: np.ndarray,
    evecs: np.ndarray,
    c_tree: float,
    leaf_liks: np.ndarray,
    tree_spec: dict,
    rate_cats: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact zero-4D level-batched float64 Felsenstein pruning [L] for site-heterogeneous [L, 61, 61] generators."""
    rates = np.ones(1, dtype=np.float64) if rate_cats is None else np.asarray(rate_cats, dtype=np.float64)
    K = len(rates)
    N, L, _ = leaf_liks.shape
    n_nodes = tree_spec["n_nodes"]
    root_id = tree_spec["root_id"]
    U_T = np.swapaxes(evecs, 1, 2)  # [L, 61, 61]

    liks: List[Optional[np.ndarray]] = [None] * n_nodes
    lscs: List[Optional[np.ndarray]] = [None] * n_nodes
    for u in range(N):
        liks[u] = np.broadcast_to(leaf_liks[u][None, :, :], (K, L, 61))
        lscs[u] = np.zeros((K, L), dtype=np.float64)

    for nodes_h, chL, chR, tL_np, tR_np in tree_spec["levels"]:
        M_h = len(nodes_h)
        E_h = 2 * M_h
        c_all = np.concatenate([chL, chR])
        t_all = np.concatenate([tL_np, tR_np]) * float(c_tree)  # [E_h]
        t_ek = (t_all[:, None] * rates[None, :]).reshape(E_h * K)  # [E_h * K]

        lik_ch = np.stack([liks[int(c)] for c in c_all], axis=0)  # [E_h, K, L, 61]
        v_ch = lik_ch * sq_pi[None, None, :, :]                   # [E_h, K, L, 61]
        V_mat = np.transpose(v_ch, (2, 3, 0, 1)).reshape(L, 61, E_h * K)
        Vt = np.matmul(U_T, V_mat)                                # [L, 61, E_h * K]
        exp_tl = np.exp(evals[:, :, None] * t_ek[None, None, :])  # [L, 61, E_h * K]
        back = np.matmul(evecs, Vt * exp_tl).reshape(L, 61, E_h, K)
        msg = np.maximum(isq_pi[None, None, :, :] * np.transpose(back, (2, 3, 0, 1)), 1e-300)  # [E_h, K, L, 61]

        msgL, msgR = msg[:M_h], msg[M_h:]
        acc = np.maximum(msgL * msgR, 1e-300)
        mx = np.maximum(np.max(acc, axis=-1, keepdims=True), 1e-300)
        lik_p = acc / mx
        lsc_L = np.stack([lscs[int(c)] for c in chL], axis=0)
        lsc_R = np.stack([lscs[int(c)] for c in chR], axis=0)
        lsc_p = lsc_L + lsc_R + np.log(mx[..., 0])
        for idx_m, u in enumerate(nodes_h):
            liks[int(u)] = lik_p[idx_m]
            lscs[int(u)] = lsc_p[idx_m]

    root_lik = liks[root_id]  # [K, L, 61]
    rp = np.maximum(np.sum(root_lik * pi_b[None, :, :], axis=-1), 1e-300)  # [K, L]
    cat_lls = np.log(rp) + lscs[root_id]
    if K == 1:
        return cat_lls[0]
    return scipy_logsumexp(cat_lls, axis=0) - math.log(float(K))


def fit_single_site_fel_profile_f64(
    Q_syn: np.ndarray,
    Q_nsyn_weighted: np.ndarray,
    pi_site: np.ndarray,
    sq_pi_site: np.ndarray,
    isq_pi_site: np.ndarray,
    c_tree_base: float,
    leaf_lik_site_Nx61: np.ndarray,
    tree_spec: dict,
    omega_init: float,
    ll_floor_1_omega: float,
) -> Tuple[float, float, float, float]:
    """Exact float64 profile-MLE of (alpha_i, omega_i) at a single site via cached eigendecomposition per omega_i.

    Returns (alpha_hat, omega_hat, ll_alt, pval_lrt_vs_omega1).
    """
    N = leaf_lik_site_Nx61.shape[0]
    n_nodes = tree_spec["n_nodes"]
    root_id = tree_spec["root_id"]
    levels = tree_spec["levels"]

    # Check if site has <=1 observed non-gap leaf or is completely invariant
    obs_cods = []
    for u in range(N):
        row = leaf_lik_site_Nx61[u]
        if np.sum(row) < 1.5:
            obs_cods.append(int(np.argmax(row)))
    if len(obs_cods) <= 1:
        return 1.0, 1.0, 0.0, 1.0

    def build_eigh_for_omega(om: float):
        Q_m = Q_syn + om * Q_nsyn_weighted
        np.fill_diagonal(Q_m, 0.0)
        np.fill_diagonal(Q_m, -Q_m.sum(axis=1))
        S_m = sq_pi_site[:, None] * Q_m * isq_pi_site[None, :]
        ev, vc = safe_eigh_f64_batch(S_m)
        return ev, vc, vc.T

    def eval_alpha_given_eigh(alpha_val: float, ev: np.ndarray, vc: np.ndarray, vc_T: np.ndarray) -> float:
        scale = float(alpha_val) * float(c_tree_base)
        liks = [None] * n_nodes
        lscs = np.zeros(n_nodes, dtype=np.float64)
        for u in range(N):
            liks[u] = leaf_lik_site_Nx61[u]
        for nodes_h, chL, chR, tL_np, tR_np in levels:
            M_h = len(nodes_h)
            c_all = np.concatenate([chL, chR])
            t_all = np.concatenate([tL_np, tR_np]) * scale  # [2*M_h]
            v_ch = np.stack([liks[int(c)] for c in c_all], axis=0) * sq_pi_site[None, :]  # [2*M_h, 61]
            vt = v_ch @ vc                                    # [2*M_h, 61]
            dec = vt * np.exp(t_all[:, None] * ev[None, :])   # [2*M_h, 61]
            msg = np.maximum((dec @ vc_T) * isq_pi_site[None, :], 1e-300)
            acc = np.maximum(msg[:M_h] * msg[M_h:], 1e-300)
            mx = np.maximum(np.max(acc, axis=1, keepdims=True), 1e-300)
            lik_p = acc / mx
            lsc_p = lscs[chL] + lscs[chR] + np.log(mx[:, 0])
            for idx_m, u in enumerate(nodes_h):
                ui = int(u)
                liks[ui] = lik_p[idx_m]
                lscs[ui] = lsc_p[idx_m]
        rp = max(float(np.dot(liks[root_id], pi_site)), 1e-300)
        return math.log(rp) + float(lscs[root_id])

    def profile_best_alpha(om: float) -> Tuple[float, float]:
        ev, vc, vc_T = build_eigh_for_omega(om)
        # Coarse 5-point bracket + bounded Brent polish (zero extra eigh calls!)
        grid_la = (-10.0, -4.0, -1.5, 0.0, 1.5, 3.5)
        best_la = 0.0
        best_ll = -1e300
        for la in grid_la:
            v = eval_alpha_given_eigh(math.exp(la), ev, vc, vc_T)
            if v > best_ll:
                best_ll = v
                best_la = la
        lo = max(-10.0, best_la - 2.5)
        hi = min(4.0, best_la + 2.5)
        res = minimize_scalar(
            lambda la: -eval_alpha_given_eigh(math.exp(float(la)), ev, vc, vc_T),
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-3, "maxiter": 28},
        )
        la_opt = float(res.x)
        ll_opt = -float(res.fun)
        if best_ll > ll_opt:
            return math.exp(best_la), best_ll
        return math.exp(la_opt), ll_opt

    # 1) Null H0: omega_i == 1.0, alpha_i > 0 free
    a_null, ll_null = profile_best_alpha(1.0)

    # If all observed codons are identical, alpha -> 0 achieves exact stationary log pi(c_obs) for any omega!
    if len(set(obs_cods)) == 1:
        ll_inv = eval_alpha_given_eigh(math.exp(-10.0), *build_eigh_for_omega(1.0))
        if ll_inv >= max(ll_null, ll_floor_1_omega) - 1e-9:
            return math.exp(-10.0), 1.0, max(ll_inv, ll_null, ll_floor_1_omega), 1.0

    # 2) Alt H1: (alpha_i > 0, omega_i > 0) free via multi-bracket profile optimization over log(omega_i)
    lo_init = float(np.clip(math.log(max(omega_init, 1e-3)), -8.0, 4.0))
    cand_lom = sorted(set([-8.0, -4.0, -1.8, -0.7, 0.0, 0.8, 2.2, lo_init]))
    best_lom = 0.0
    best_a = a_null
    best_ll = ll_null

    # Also guarantee >= baseline (alpha=1.0, omega=omega_init)
    ev_b, vc_b, vcT_b = build_eigh_for_omega(omega_init)
    ll_at_base = eval_alpha_given_eigh(1.0, ev_b, vc_b, vcT_b)
    if ll_at_base > best_ll:
        best_ll = ll_at_base
        best_a = 1.0
        best_lom = lo_init

    for lom in cand_lom:
        a_c, ll_c = profile_best_alpha(math.exp(lom))
        if ll_c > best_ll:
            best_ll = ll_c
            best_a = a_c
            best_lom = lom

    lo_w = max(-8.0, best_lom - 2.2)
    hi_w = min(4.0, best_lom + 2.2)
    res_w = minimize_scalar(
        lambda lom: -profile_best_alpha(math.exp(float(lom)))[1],
        bounds=(lo_w, hi_w),
        method="bounded",
        options={"xatol": 2e-3, "maxiter": 18},
    )
    lom_polish = float(res_w.x)
    a_p, ll_p = profile_best_alpha(math.exp(lom_polish))
    if ll_p > best_ll:
        best_ll = ll_p
        best_a = a_p
        best_lom = lom_polish

    om_hat = math.exp(best_lom)
    lrt = max(0.0, 2.0 * (best_ll - ll_null))
    pval = float(chi2.sf(lrt, 1))
    return float(best_a), float(om_hat), float(best_ll), pval


def extract_sister_cherries_from_nj(
    children_map: Dict[int, List[Tuple[int, float]]],
    n_leaves: int,
    dist_mat: np.ndarray,
) -> List[Tuple[int, int, float]]:
    """Extract all true disjoint sister-species leaf cherries (c0 < c1, patristic_dist) from canonical NJ tree."""
    cherries: List[Tuple[int, int, float]] = []
    for _u, chs in children_map.items():
        if len(chs) == 2 and chs[0][0] < n_leaves and chs[1][0] < n_leaves:
            c0, bl0 = int(chs[0][0]), float(chs[0][1])
            c1, bl1 = int(chs[1][0]), float(chs[1][1])
            if c0 > c1:
                c0, c1 = c1, c0
            d_pat = max(bl0 + bl1, float(dist_mat[c0, c1]), 1e-6)
            cherries.append((c0, c1, d_pat))
    cherries.sort(key=lambda t: (t[0], t[1]))
    return cherries


def eval_sister_cherries_site_indep_f64(
    pi_b: np.ndarray,
    sq_pi: np.ndarray,
    isq_pi: np.ndarray,
    evals: np.ndarray,
    evecs: np.ndarray,
    c_tree: float,
    enc_codons: np.ndarray,
    cherries: List[Tuple[int, int, float]],
    rate_cats: Optional[np.ndarray] = None,
) -> dict:
    """Exact sister-cherry All / Var-Codon / Var-AA conditional & joint log-likelihood decomposition in float64."""
    rates = np.ones(1, dtype=np.float64) if rate_cats is None else np.asarray(rate_cats, dtype=np.float64)
    K = len(rates)

    stat_sum, cond_sum = 0.0, 0.0
    n_all = 0
    var_cod_sum, n_var_cod = 0.0, 0
    var_aa_sum, n_var_aa = 0.0, 0

    for ti, tj, d_pat in cherries:
        T = float(c_tree) * d_pat
        cx = enc_codons[:, ti]
        cy = enc_codons[:, tj]
        valid = np.nonzero((cx < 61) & (cy < 61))[0]
        if valid.size == 0:
            continue
        cx_v = cx[valid]
        cy_v = cy[valid]
        lpi = np.log(np.maximum(pi_b[valid, cx_v], 1e-300))

        u_cx = evecs[valid, cx_v, :]  # [Lv, 61]
        u_cy = evecs[valid, cy_v, :]  # [Lv, 61]
        uv = u_cx * u_cy              # [Lv, 61]
        ratio = isq_pi[valid, cx_v] * sq_pi[valid, cy_v]  # [Lv]

        if K == 1:
            p_ab = ratio * np.sum(uv * np.exp((T * rates[0]) * evals[valid]), axis=-1)
        else:
            p_ab = np.zeros(valid.size, dtype=np.float64)
            for rk in rates:
                p_ab += (1.0 / float(K)) * ratio * np.sum(uv * np.exp((T * float(rk)) * evals[valid]), axis=-1)
        ltr = np.log(np.maximum(p_ab, 1e-300))

        n_all += int(valid.size)
        stat_sum += float(np.sum(lpi))
        cond_sum += float(np.sum(ltr))

        dc = cx_v != cy_v
        if np.any(dc):
            n_var_cod += int(np.sum(dc))
            var_cod_sum += float(np.sum(ltr[dc]))

        da = CODON_TO_AA_NP[cx_v] != CODON_TO_AA_NP[cy_v]
        if np.any(da):
            n_var_aa += int(np.sum(da))
            var_aa_sum += float(np.sum(ltr[da]))

    return {
        "n_cherries": len(cherries),
        "n_pairs": n_all,
        "joint_ll_total": stat_sum + cond_sum,
        "cond_ll_total": cond_sum,
        "joint_ll_per_codon": (stat_sum + cond_sum) / max(n_all, 1),
        "stationary_ll_per_codon": stat_sum / max(n_all, 1),
        "cond_ll_per_codon": cond_sum / max(n_all, 1),
        "n_var_codon_pairs": n_var_cod,
        "var_codon_cond_ll_total": var_cod_sum,
        "var_codon_cond_ll": var_cod_sum / max(n_var_cod, 1) if n_var_cod > 0 else None,
        "n_var_aa_pairs": n_var_aa,
        "var_aa_cond_ll_total": var_aa_sum,
        "var_aa_cond_ll": var_aa_sum / max(n_var_aa, 1) if n_var_aa > 0 else None,
    }


def _hobolth_stone_site_cache_f64(Q0_site: np.ndarray, p_ab_exact: float, T: float, cx: int, cy: int) -> dict:
    """Exact uniformized Hobolth-Stone endpoint-conditioned CTMC site bridge cache."""
    diag = -np.diag(Q0_site)
    mu = max(float(np.max(diag)) * 1.05, 1e-6)
    R = np.maximum(np.eye(61, dtype=np.float64) + Q0_site / mu, 0.0)
    R /= np.sum(R, axis=1, keepdims=True)
    p_ab = float(max(p_ab_exact, 1e-300))
    muT = mu * T
    lmuT = math.log(max(muT, 1e-300))
    n_min_cap = max(32, int(math.ceil(muT + 14.0 * math.sqrt(muT + 1.0))))

    u_vecs = []
    u_v = np.zeros(61, dtype=np.float64)
    u_v[cy] = 1.0
    u_vecs.append(u_v.copy())
    lterms, part = [], 0.0
    for n in range(max(n_min_cap + 64, 512)):
        if n > 0:
            u_v = R @ u_v
            u_vecs.append(u_v.copy())
        lp = -muT if n == 0 else (-muT + n * lmuT - math.lgamma(n + 1))
        ua = float(u_v[cx])
        if ua > 1e-300:
            lt = lp + math.log(ua)
            lterms.append((n, lt))
            part += math.exp(lt)
        if n >= n_min_cap and abs(p_ab - part) <= 1e-12 * max(p_ab, 1e-15):
            break
    if not lterms:
        lterms = [(0, 0.0)]
    ns = np.array([k for k, _ in lterms], dtype=np.int64)
    lts = np.array([v for _, v in lterms], dtype=np.float64)
    lts -= scipy_logsumexp(lts)
    pn = np.exp(lts)
    pn /= pn.sum()
    return {"T": float(T), "cx": int(cx), "cy": int(cy), "log_p_ab": math.log(p_ab), "ns": ns, "pn": pn, "R": R, "u_vecs": u_vecs}


def eval_rung4_hobolth_stone_sister_cherries_f64(
    Q0_b: np.ndarray,
    pi_b: np.ndarray,
    sq_pi: np.ndarray,
    isq_pi: np.ndarray,
    evals0_b: np.ndarray,
    evecs0_b: np.ndarray,
    w0: np.ndarray,
    a0: np.ndarray,
    o0: np.ndarray,
    Q_nsyn: np.ndarray,
    nbrs: List[List[Tuple[int, np.ndarray]]],
    kappa_glob: float,
    sigma_glob: float,
    delta_margin: float,
    med_aa: np.ndarray,
    enc_codons: np.ndarray,
    cherries: List[Tuple[int, int, float]],
    c_tree: float,
    m_max: float = 15.0,
    n_bridges: int = 64,
    seed: int = 2027,
    w_r4_unary: Optional[np.ndarray] = None,
) -> dict:
    """Exact 64-bridge MultiHit Hobolth-Stone coupled path-integral across all sister-species cherries."""
    q_nsyn_aa = Q_nsyn @ CODON_TO_AA_ONEHOT  # [61, 20]
    kg, sg, dm = float(kappa_glob), float(sigma_glob), float(delta_margin)
    rng_hs = np.random.default_rng(seed)

    stat_sum = 0.0
    r3_cond_sum = 0.0
    r4_joint_iwae_delta_sum = 0.0
    r4_marg_all_sum = 0.0
    r4_marg_var_cod_sum = 0.0
    r4_marg_var_aa_sum = 0.0
    n_all, n_var_cod, n_var_aa = 0, 0, 0
    ess_list: List[float] = []
    verified_inc = False

    for ti, tj, d_pat in cherries:
        T = float(c_tree) * d_pat
        cx_all = enc_codons[:, ti]
        cy_all = enc_codons[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = int(valid.size)
        if Lv == 0:
            continue

        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w_v = w0[valid]
        w4_v = (w_r4_unary if w_r4_unary is not None else w0)[valid]
        ao_v = a0[valid] * o0[valid]
        med_v = med_aa[valid]
        cx_v = cx_all[valid].astype(np.int64)
        cy_v = cy_all[valid].astype(np.int64)
        ar_Lv = np.arange(Lv)

        stat_sum += float(np.sum(np.log(np.maximum(pi_b[valid, cx_v], 1e-300))))
        exp_tlam = np.exp(T * evals0_b[valid])
        u_cx = evecs0_b[valid, cx_v, :]
        u_cy = evecs0_b[valid, cy_v, :]
        p_ab_vec = isq_pi[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq_pi[valid, cy_v]
        caches = [_hobolth_stone_site_cache_f64(Q0_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi])) for vi in range(Lv)]
        r3_lp_vec = np.array([c["log_p_ab"] for c in caches], dtype=np.float64)
        r3_cond_sum += float(np.sum(r3_lp_vec))

        u_med_v = float(np.sum(w4_v[ar_Lv, med_v])) + sum(
            0.5 * float(Jm[int(med_v[ii]), int(med_v[jj])]) for ii in range(Lv) for jj, Jm in nbr_v[ii]
        )
        u_th_v = u_med_v - float(Lv) * dm

        # Precompute baseline w_loc_init, u_init, dlam_init at t=0 (c_cur = cx_v)
        aa_init = CODON_TO_AA_NP[cx_v]
        w_loc_init = w4_v.copy()
        u2_init = 0.0
        for ii in range(Lv):
            for jj, Jm in nbr_v[ii]:
                col = Jm[:, int(aa_init[jj])]
                w_loc_init[ii] += col
                u2_init += 0.5 * float(col[int(aa_init[ii])])
        u_init = float(np.sum(w4_v[ar_Lv, aa_init])) + u2_init

        def full_dlam_vec(c_arr: np.ndarray, aa_arr: np.ndarray, w_l: np.ndarray, u_val: float) -> np.ndarray:
            du = w_l - w_l[ar_Lv, aa_arr][:, None]
            if kg > 0.0:
                ec = float(UnifiedRung4Head.apply_stability_cliff_np(u_val, u_th_v, float(Lv), kg, sg))
                de = UnifiedRung4Head.apply_stability_cliff_np(u_val + du, u_th_v, float(Lv), kg, sg) - ec
            else:
                de = du
            dw0 = w_v - w_v[ar_Lv, aa_arr][:, None]
            return ao_v * np.sum(q_nsyn_aa[c_arr] * (phi_cap_np(de, m_max=m_max) - phi_cap_np(dw0, m_max=m_max)), axis=-1)

        dlam_init = full_dlam_vec(cx_v, aa_init, w_loc_init, u_init)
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
            u_c = u_init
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
                    du_j = float(w_loc[si, an] - w_loc[si, ao])
                    if kg > 0.0:
                        e_old = float(UnifiedRung4Head.apply_stability_cliff_np(u_c, u_th_v, float(Lv), kg, sg))
                        e_new = float(UnifiedRung4Head.apply_stability_cliff_np(u_c + du_j, u_th_v, float(Lv), kg, sg))
                        de_j = e_new - e_old
                    else:
                        de_j = du_j
                    lw_site[si] += float(log_phi_cap_np(de_j, m_max=m_max)) - float(log_phi_cap_np(w_v[si, an] - w_v[si, ao], m_max=m_max))
                    aa_cur[si] = an
                    u_c += du_j
                    for jj, Jm in nbr_v[si]:
                        w_loc[jj] += Jm[an, :] - Jm[ao, :]
                    if kg > 0.0:
                        dlam_vec = full_dlam_vec(c_cur, aa_cur, w_loc, u_c)
                    else:
                        aff = np.array([si] + [jj for jj, _ in nbr_v[si]], dtype=np.int64)
                        aa_aff = aa_cur[aff]
                        de_aff = w_loc[aff] - w_loc[aff, aa_aff][:, None]
                        dw0_aff = w_v[aff] - w_v[aff, aa_aff][:, None]
                        dlam_vec[aff] = ao_v[aff] * np.sum(
                            q_nsyn_aa[c_cur[aff]] * (phi_cap_np(de_aff, m_max=m_max) - phi_cap_np(dw0_aff, m_max=m_max)),
                            axis=-1,
                        )
                else:
                    if kg > 0.0:
                        dlam_vec = full_dlam_vec(c_cur, aa_cur, w_loc, u_c)
                    else:
                        de_si = w_loc[si] - w_loc[si, an]
                        dw0_si = w_v[si] - w_v[si, an]
                        dlam_vec[si] = ao_v[si] * float(np.dot(
                            q_nsyn_aa[cn], phi_cap_np(de_si, m_max=m_max) - phi_cap_np(dw0_si, m_max=m_max)
                        ))
            if T > t_prev:
                lw_site -= (T - t_prev) * dlam_vec

            if not verified_inc and len(jmps) > 0:
                # Verify incremental state u_c & dlam_vec match full recomputation to <1e-9
                u_chk = float(np.sum(w4_v[ar_Lv, aa_cur])) + sum(
                    0.5 * float(Jm[int(aa_cur[ii]), int(aa_cur[jj])]) for ii in range(Lv) for jj, Jm in nbr_v[ii]
                )
                dl_chk = full_dlam_vec(c_cur, aa_cur, w_loc, u_chk)
                assert abs(u_c - u_chk) < 1e-8 and float(np.max(np.abs(dlam_vec - dl_chk))) < 1e-8
                verified_inc = True

            lw_mat[m] = lw_site

        lws_tot = lw_mat.sum(axis=1)  # [M]
        d_joint_cherry = float(scipy_logsumexp(lws_tot) - math.log(float(n_bridges)))
        r4_joint_iwae_delta_sum += d_joint_cherry
        wn = np.exp(lws_tot - scipy_logsumexp(lws_tot))
        ess_list.append(float(1.0 / np.sum(wn * wn)))

        # Exact normalized per-site marginal log-ratio integrated over the 64 coupled background bridges
        site_marg_delta = scipy_logsumexp(lw_mat, axis=0) - math.log(float(n_bridges))  # [Lv]
        r4_site_lp = r3_lp_vec + site_marg_delta

        n_all += Lv
        r4_marg_all_sum += float(np.sum(r4_site_lp))
        dc = cx_v != cy_v
        if np.any(dc):
            n_var_cod += int(np.sum(dc))
            r4_marg_var_cod_sum += float(np.sum(r4_site_lp[dc]))
        da = CODON_TO_AA_NP[cx_v] != CODON_TO_AA_NP[cy_v]
        if np.any(da):
            n_var_aa += int(np.sum(da))
            r4_marg_var_aa_sum += float(np.sum(r4_site_lp[da]))

    r4_cond_total = r3_cond_sum + r4_joint_iwae_delta_sum
    return {
        "n_bridges": n_bridges,
        "n_cherries": len(cherries),
        "n_pairs": n_all,
        "r3_cond_ll_total": r3_cond_sum,
        "hobolth_stone_delta_total_nats": r4_joint_iwae_delta_sum,
        "hobolth_stone_delta_per_codon": r4_joint_iwae_delta_sum / max(n_all, 1),
        "joint_ll_total": stat_sum + r4_cond_total,
        "cond_ll_total": r4_cond_total,
        "joint_ll_per_codon": (stat_sum + r4_cond_total) / max(n_all, 1),
        "stationary_ll_per_codon": stat_sum / max(n_all, 1),
        "cond_ll_per_codon": r4_cond_total / max(n_all, 1),
        "marginal_site_cond_ll_per_codon": r4_marg_all_sum / max(n_all, 1),
        "n_var_codon_pairs": n_var_cod,
        "var_codon_cond_ll_total": r4_marg_var_cod_sum,
        "var_codon_cond_ll": r4_marg_var_cod_sum / max(n_var_cod, 1) if n_var_cod > 0 else None,
        "n_var_aa_pairs": n_var_aa,
        "var_aa_cond_ll_total": r4_marg_var_aa_sum,
        "var_aa_cond_ll": r4_marg_var_aa_sum / max(n_var_aa, 1) if n_var_aa > 0 else None,
        "mean_ESS": float(np.mean(ess_list)) if ess_list else float(n_bridges),
    }


def verify_61L_detailed_balance_f64(
    w_r3: np.ndarray,
    a_r3: np.ndarray,
    o_r3: np.ndarray,
    nbrs: List[List[Tuple[int, np.ndarray]]],
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    kappa_glob: float,
    sigma_glob: float,
    u_thresh: float,
    m_max: float,
    seed: int = 2026,
    n_moves: int = 25,
) -> float:
    """Verify exact 61^L detailed balance under Unified Rung 4 on random 1H/2H/3H codon moves."""
    L = w_r3.shape[0]
    rng = np.random.default_rng(seed)
    log_pi_cf = np.log(np.maximum(pi_cf, 1e-300))

    def full_E(c_seq: np.ndarray) -> float:
        aa = CODON_TO_AA_NP[c_seq]
        u = float(np.sum(w_r3[np.arange(L), aa]))
        for ii in range(L):
            ai = int(aa[ii])
            for jj, Jm in nbrs[ii]:
                u += 0.5 * float(Jm[ai, int(aa[jj])])
        return float(UnifiedRung4Head.apply_stability_cliff_np(u, u_thresh, float(L), kappa_glob, sigma_glob))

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
        qf = a_r3[pos] * o_r3[pos] * Q_nsyn[co, cn] * float(phi_cap_np(de, m_max=m_max))
        qb = a_r3[pos] * o_r3[pos] * Q_nsyn[cn, co] * float(phi_cap_np(-de, m_max=m_max))
        # Compare exact full-sequence log-ratio using full_E(c_alt) - full_E(c_seq) without adding -5000 background sum to both sides
        err = abs(
            (float(log_pi_cf[co]) + math.log(max(qf, 1e-300)))
            - (float(log_pi_cf[cn]) + (e_new - e_cur) + math.log(max(qb, 1e-300)))
        )
        max_err = max(max_err, err)
        c_seq = c_alt
        e_cur = e_new
    return max_err


def _info_criteria(tot_ll: float, k_params: int, n_obs_codons: int, L_sites: int) -> dict:
    aic = 2.0 * k_params - 2.0 * tot_ll
    denom = max(n_obs_codons - k_params - 1, 1)
    aicc = aic + (2.0 * k_params * (k_params + 1)) / float(denom)
    bic = float(k_params) * math.log(max(n_obs_codons, 1)) - 2.0 * tot_ll
    bic_by_L = float(k_params) * math.log(max(L_sites, 1)) - 2.0 * tot_ll
    return {
        "n_params": int(k_params),
        "aic": float(aic),
        "aicc": float(aicc),
        "bic": float(bic),
        "bic_by_L": float(bic_by_L),
    }


def eval_one_gene_worker(job: dict) -> dict:
    """Evaluate all 8 models in exact float64 on a single unseen <30%-ID test gene."""
    t_gene0 = time.perf_counter()
    gid = job["gene_id"]
    enc_codons = job["enc_codons"].astype(np.int64)
    dist_mat = job["dist_mat"].astype(np.float64)
    w_esm = job["w_esm"].astype(np.float64)
    w_r3 = job["w_r3"].astype(np.float64)
    alpha_r3 = job["alpha_r3"].astype(np.float64)
    omega_r3 = job["omega_r3"].astype(np.float64)
    nbrs = job["nbrs"]
    cal = job["cal"]
    m_max = float(job["m_max"])

    L, N = enc_codons.shape
    n_obs = int(np.sum(enc_codons < 61))
    pi_pos, pi_cf, _ = compute_empirical_cf3x4(enc_codons, pseudocount=1e-3)

    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dist_mat, enc_codons=enc_codons)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    leaf_liks = prepare_nj_leaf_liks_f64(enc_codons)
    cherries = extract_sister_cherries_from_nj(ch_map, N, dist_mat)

    zero_w = np.zeros((1, 20), dtype=np.float64)
    ones_1 = np.ones(1, dtype=np.float64)
    ones_L = np.ones(L, dtype=np.float64)
    models_out: Dict[str, dict] = {}

    # -----------------------------------------------------------------------
    # Model 1: Rung 0: MG94+MultiHit (5 free ML params: lambda, omega, kappa, delta_2H, delta_3H)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()

    def _unpack_r0(th):
        lam = math.exp(float(np.clip(th[0], -4.0, 3.5)))
        om = math.exp(float(np.clip(th[1], -6.0, 2.5)))
        kp = math.exp(float(np.clip(th[2], -2.0, 3.5)))
        d2 = math.exp(float(np.clip(th[3], -12.0, 0.0)))
        d3 = math.exp(float(np.clip(th[4], -14.0, -0.5)))
        return lam, om, kp, d2, d3

    def r0_nll(th):
        lam, om, kp, d2, d3 = _unpack_r0(th)
        _, Qs, Qn, _ = build_multihit_qmut(pi_pos, pi_cf, kp, delta_2h=d2, delta_3h=d3)
        Q0 = Qs + om * Qn
        np.fill_diagonal(Q0, 0.0)
        np.fill_diagonal(Q0, -Q0.sum(axis=1))
        return -float(felsenstein_homog_f64(Q0, pi_cf, lam, leaf_liks, tree_spec).sum())

    x0_r0 = np.array([0.0, math.log(0.18), math.log(3.8), math.log(0.022), math.log(0.0035)], dtype=np.float64)
    res0_nm1 = minimize(r0_nll, x0_r0, method="Nelder-Mead", options={"maxiter": 260, "xatol": 1e-3, "fatol": 1e-2})
    res0 = minimize(r0_nll, res0_nm1.x, method="Powell", options={"maxiter": 140, "xtol": 1e-3, "ftol": 1e-3})
    if res0_nm1.fun < res0.fun:
        res0 = res0_nm1
    lam_0, om_0, kp_0, d2_0, d3_0 = _unpack_r0(res0.x)
    _, Qs_0, Qn_0, db_0 = build_multihit_qmut(pi_pos, pi_cf, kp_0, delta_2h=d2_0, delta_3h=d3_0)
    assert db_0 < 1e-13
    Q0_b, pi0_b, _ = build_site_ctmc_batch_f64(Qs_0, Qn_0, pi_cf, zero_w, ones_1, np.array([om_0]), m_max=m_max)
    lls_m1 = felsenstein_homog_f64(Q0_b[0], pi_cf, lam_0, leaf_liks, tree_spec)
    Q0_L = np.broadcast_to(Q0_b[0][None, :, :], (L, 61, 61))
    pi0_L = np.broadcast_to(pi_cf[None, :], (L, 61))
    sq0_1, isq0_1, ev0_1, vc0_1 = eigh_site_batch_f64(Q0_b, pi0_b)
    ch_m1 = eval_sister_cherries_site_indep_f64(
        pi0_L,
        np.broadcast_to(sq0_1, (L, 61)),
        np.broadcast_to(isq0_1, (L, 61)),
        np.broadcast_to(ev0_1, (L, 61)),
        np.broadcast_to(vc0_1, (L, 61, 61)),
        lam_0, enc_codons, cherries,
    )
    dt_m1 = time.perf_counter() - t0
    tot_m1 = float(lls_m1.sum())
    models_out["1_Rung0_MG94_MultiHit"] = {
        **_info_criteria(tot_m1, 5, n_obs, L),
        "tree_total_ll": tot_m1,
        "tree_ll_per_codon": tot_m1 / L,
        "sister_cherry": ch_m1,
        "params": {"lambda": lam_0, "omega": om_0, "kappa": kp_0, "delta_2h": d2_0, "delta_3h": d3_0},
        "runtime_sec": dt_m1,
    }

    # -----------------------------------------------------------------------
    # Model 2: MG94+MultiHit+Gamma4 (6 free ML params: + alpha_Gamma)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()

    def _unpack_m2(th):
        lam, om, kp, d2, d3 = _unpack_r0(th[:5])
        ag = math.exp(float(np.clip(th[5], math.log(0.06), math.log(150.0))))
        return lam, om, kp, d2, d3, ag

    def m2_nll(th):
        lam, om, kp, d2, d3, ag = _unpack_m2(th)
        _, Qs, Qn, _ = build_multihit_qmut(pi_pos, pi_cf, kp, delta_2h=d2, delta_3h=d3)
        Q_g = Qs + om * Qn
        np.fill_diagonal(Q_g, 0.0)
        np.fill_diagonal(Q_g, -Q_g.sum(axis=1))
        rc = discrete_gamma4_rates(ag)
        return -float(felsenstein_homog_f64(Q_g, pi_cf, lam, leaf_liks, tree_spec, rate_cats=rc).sum())

    best_ag_init = math.log(1.0)
    best_m2_init_nll = -tot_m1
    for ag_try in (0.20, 0.45, 0.90, 2.0, 6.0, 50.0):
        cand_x = np.append(res0.x, math.log(ag_try))
        val = m2_nll(cand_x)
        if val < best_m2_init_nll:
            best_m2_init_nll = val
            best_ag_init = math.log(ag_try)

    x0_m2 = np.append(res0.x, best_ag_init)
    res_m2 = minimize(m2_nll, x0_m2, method="Nelder-Mead", options={"maxiter": 280, "xatol": 1e-3, "fatol": 1e-2})
    res_m2_pw = minimize(m2_nll, res_m2.x, method="Powell", options={"maxiter": 120, "xtol": 1e-3, "ftol": 1e-3})
    if res_m2_pw.fun < res_m2.fun:
        res_m2 = res_m2_pw
    lam_g0, om_g0, kp_g0, d2_g0, d3_g0, ag_0 = _unpack_m2(res_m2.x)
    rc_m2 = discrete_gamma4_rates(ag_0)
    _, Qs_g0, Qn_g0, _ = build_multihit_qmut(pi_pos, pi_cf, kp_g0, delta_2h=d2_g0, delta_3h=d3_g0)
    Qg0_b, pig0_b, _ = build_site_ctmc_batch_f64(Qs_g0, Qn_g0, pi_cf, zero_w, ones_1, np.array([om_g0]), m_max=m_max)
    lls_m2 = felsenstein_homog_f64(Qg0_b[0], pi_cf, lam_g0, leaf_liks, tree_spec, rate_cats=rc_m2)
    tot_m2 = float(lls_m2.sum())
    if tot_m2 < tot_m1:
        # Degenerate alpha_Gamma -> infinity recovers Model 1
        lam_g0, om_g0, kp_g0, d2_g0, d3_g0, ag_0 = lam_0, om_0, kp_0, d2_0, d3_0, 150.0
        rc_m2 = np.ones(4, dtype=np.float64)
        Qg0_b, pig0_b = Q0_b, pi0_b
        lls_m2 = lls_m1.copy()
        tot_m2 = tot_m1

    sqg0_1, isqg0_1, evg0_1, vcg0_1 = eigh_site_batch_f64(Qg0_b, pig0_b)
    ch_m2 = eval_sister_cherries_site_indep_f64(
        pi0_L,
        np.broadcast_to(sqg0_1, (L, 61)),
        np.broadcast_to(isqg0_1, (L, 61)),
        np.broadcast_to(evg0_1, (L, 61)),
        np.broadcast_to(vcg0_1, (L, 61, 61)),
        lam_g0, enc_codons, cherries, rate_cats=rc_m2,
    )
    dt_m2 = time.perf_counter() - t0
    models_out["2_MG94_MultiHit_Gamma4"] = {
        **_info_criteria(tot_m2, 6, n_obs, L),
        "tree_total_ll": tot_m2,
        "tree_ll_per_codon": tot_m2 / L,
        "sister_cherry": ch_m2,
        "params": {"lambda": lam_g0, "omega": om_g0, "kappa": kp_g0, "delta_2h": d2_g0, "delta_3h": d3_g0, "alpha_gamma": ag_0},
        "runtime_sec": dt_m2,
    }

    # -----------------------------------------------------------------------
    # Model 3: Rung 1: MG94+MultiHit+FEL (2L + 5 free ML params)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    alphas_fel = np.ones(L, dtype=np.float64)
    omegas_fel = np.full(L, om_0, dtype=np.float64)
    lls_m3 = np.zeros(L, dtype=np.float64)
    pvals_fel = np.ones(L, dtype=np.float64)
    sq_cf = np.sqrt(np.maximum(pi_cf, 1e-300))
    isq_cf = 1.0 / sq_cf

    for i in range(L):
        a_i, om_i, ll_i, pv_i = fit_single_site_fel_profile_f64(
            Qs_0, Qn_0, pi_cf, sq_cf, isq_cf, lam_0, leaf_liks[:, i, :], tree_spec, om_0, float(lls_m1[i])
        )
        alphas_fel[i] = a_i
        omegas_fel[i] = om_i
        lls_m3[i] = ll_i
        pvals_fel[i] = pv_i

    betas_fel = alphas_fel * omegas_fel
    n_pur_fel = int(np.sum((pvals_fel < 0.05) & (betas_fel < alphas_fel)))
    n_div_fel = int(np.sum((pvals_fel < 0.05) & (betas_fel > alphas_fel)))
    Q3_b, pi3_b, _ = build_site_ctmc_batch_f64(
        Qs_0, Qn_0, pi_cf, np.zeros((L, 20), dtype=np.float64), alphas_fel, omegas_fel, m_max=m_max
    )
    sq3, isq3, ev3, vc3 = eigh_site_batch_f64(Q3_b, pi3_b)
    ch_m3 = eval_sister_cherries_site_indep_f64(pi3_b, sq3, isq3, ev3, vc3, lam_0, enc_codons, cherries)
    dt_m3 = time.perf_counter() - t0
    tot_m3 = float(lls_m3.sum())
    models_out["3_Rung1_MG94_MultiHit_FEL"] = {
        **_info_criteria(tot_m3, 2 * L + 5, n_obs, L),
        "tree_total_ll": tot_m3,
        "tree_ll_per_codon": tot_m3 / L,
        "sister_cherry": ch_m3,
        "fel_counts": {
            "n_purifying_p05": n_pur_fel,
            "n_diversifying_p05": n_div_fel,
            "frac_purifying_p05": n_pur_fel / L,
            "frac_diversifying_p05": n_div_fel / L,
            "median_omega": float(np.median(omegas_fel)),
        },
        "runtime_sec": dt_m3,
    }

    # -----------------------------------------------------------------------
    # Model 4: Rung 2a: +K4 ESM-2 (6 free ML params: lambda, omega_0, beta_0, kappa, delta_2H, delta_3H)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()

    def _unpack_m4(th):
        lam = math.exp(float(np.clip(th[0], -4.0, 3.5)))
        om = math.exp(float(np.clip(th[1], -5.0, 2.5)))
        b0 = float(np.clip(th[2], 0.0, 4.0))
        kp = math.exp(float(np.clip(th[3], -2.0, 3.5)))
        d2 = math.exp(float(np.clip(th[4], -12.0, 0.0)))
        d3 = math.exp(float(np.clip(th[5], -14.0, -0.5)))
        return lam, om, b0, kp, d2, d3

    # Stage 4a: Fast 3-param warm-start (lambda, omega_0, beta_0) with Rung-0 mutation params (kp_0, d2_0, d3_0)
    def m4_warm_nll(th3):
        lam = math.exp(float(np.clip(th3[0], -4.0, 3.5)))
        om = math.exp(float(np.clip(th3[1], -5.0, 2.5)))
        b0 = float(np.clip(th3[2], 0.0, 4.0))
        Qb, pib, _ = build_site_ctmc_batch_f64(Qs_0, Qn_0, pi_cf, b0 * w_esm, ones_L, np.full(L, om), m_max=m_max)
        sq, isq, ev, vc = eigh_site_batch_f64(Qb, pib)
        return -float(felsenstein_heterog_from_eigh_f64(pib, sq, isq, ev, vc, lam, leaf_liks, tree_spec).sum())

    res4_w = minimize(
        m4_warm_nll,
        np.array([math.log(lam_0), math.log(max(om_0, 0.35)), float(cal["beta_0"])], dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 75, "xatol": 2e-3, "fatol": 2e-2},
    )

    # Stage 4b: Full 6-param joint polish (lambda, omega_0, beta_0, kappa, delta_2H, delta_3H)
    def m4_full_nll(th6):
        lam, om, b0, kp, d2, d3 = _unpack_m4(th6)
        _, Qs, Qn, _ = build_multihit_qmut(pi_pos, pi_cf, kp, delta_2h=d2, delta_3h=d3)
        Qb, pib, _ = build_site_ctmc_batch_f64(Qs, Qn, pi_cf, b0 * w_esm, ones_L, np.full(L, om), m_max=m_max)
        sq, isq, ev, vc = eigh_site_batch_f64(Qb, pib)
        return -float(felsenstein_heterog_from_eigh_f64(pib, sq, isq, ev, vc, lam, leaf_liks, tree_spec).sum())

    x0_m4 = np.array([res4_w.x[0], res4_w.x[1], np.clip(res4_w.x[2], 0.0, 4.0), math.log(kp_0), math.log(d2_0), math.log(d3_0)], dtype=np.float64)
    res_m4 = minimize(m4_full_nll, x0_m4, method="Nelder-Mead", options={"maxiter": 110, "xatol": 2e-3, "fatol": 2e-2})
    if -float(res_m4.fun) < tot_m1:
        # Fallback check at beta_0 = 0 (strictly nests Model 1)
        x_nest = np.array([math.log(lam_0), math.log(om_0), 0.0, math.log(kp_0), math.log(d2_0), math.log(d3_0)], dtype=np.float64)
        res_m4 = minimize(m4_full_nll, x_nest, method="Nelder-Mead", options={"maxiter": 80})

    lam_2a, om_2a, b0_2a, kp_2a, d2_2a, d3_2a = _unpack_m4(res_m4.x)
    _, Qs_2a, Qn_2a, _ = build_multihit_qmut(pi_pos, pi_cf, kp_2a, delta_2h=d2_2a, delta_3h=d3_2a)
    Q4_b, pi4_b, _ = build_site_ctmc_batch_f64(Qs_2a, Qn_2a, pi_cf, b0_2a * w_esm, ones_L, np.full(L, om_2a), m_max=m_max)
    sq4, isq4, ev4, vc4 = eigh_site_batch_f64(Q4_b, pi4_b)
    lls_m4 = felsenstein_heterog_from_eigh_f64(pi4_b, sq4, isq4, ev4, vc4, lam_2a, leaf_liks, tree_spec)
    ch_m4 = eval_sister_cherries_site_indep_f64(pi4_b, sq4, isq4, ev4, vc4, lam_2a, enc_codons, cherries)
    dt_m4 = time.perf_counter() - t0
    tot_m4 = float(lls_m4.sum())
    models_out["4_Rung2a_K4_ESM2"] = {
        **_info_criteria(tot_m4, 6, n_obs, L),
        "tree_total_ll": tot_m4,
        "tree_ll_per_codon": tot_m4 / L,
        "sister_cherry": ch_m4,
        "params": {"lambda": lam_2a, "omega_0": om_2a, "beta_0": b0_2a, "kappa": kp_2a, "delta_2h": d2_2a, "delta_3h": d3_2a},
        "runtime_sec": dt_m4,
    }

    # -----------------------------------------------------------------------
    # Model 5: Rung 2a + Gamma4 (7 free ML params: + alpha_Gamma)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()

    def _unpack_m5(th7):
        lam, om, b0, kp, d2, d3 = _unpack_m4(th7[:6])
        ag = math.exp(float(np.clip(th7[6], math.log(0.06), math.log(150.0))))
        return lam, om, b0, kp, d2, d3, ag

    # Fast initial grid over alpha_Gamma reusing Model 4's cached eigendecomposition!
    best_ag5_init = math.log(1.2)
    best_m5_init_ll = tot_m4
    for ag_try in (0.25, 0.5, 1.0, 2.0, 5.0, 50.0):
        rc_try = discrete_gamma4_rates(ag_try)
        ll_try = float(felsenstein_heterog_from_eigh_f64(pi4_b, sq4, isq4, ev4, vc4, lam_2a, leaf_liks, tree_spec, rate_cats=rc_try).sum())
        if ll_try > best_m5_init_ll:
            best_m5_init_ll = ll_try
            best_ag5_init = math.log(ag_try)

    # First optimize (lambda, omega_0, beta_0, alpha_Gamma) with (kp_2a, d2_2a, d3_2a), then full 7-param polish
    def m5_sub_nll(th4):
        lam = math.exp(float(np.clip(th4[0], -4.0, 3.5)))
        om = math.exp(float(np.clip(th4[1], -5.0, 2.5)))
        b0 = float(np.clip(th4[2], 0.0, 4.0))
        ag = math.exp(float(np.clip(th4[3], math.log(0.06), math.log(150.0))))
        rc = discrete_gamma4_rates(ag)
        Qb, pib, _ = build_site_ctmc_batch_f64(Qs_2a, Qn_2a, pi_cf, b0 * w_esm, ones_L, np.full(L, om), m_max=m_max)
        sq, isq, ev, vc = eigh_site_batch_f64(Qb, pib)
        return -float(felsenstein_heterog_from_eigh_f64(pib, sq, isq, ev, vc, lam, leaf_liks, tree_spec, rate_cats=rc).sum())

    res5_s = minimize(
        m5_sub_nll,
        np.array([math.log(lam_2a), math.log(om_2a), b0_2a, best_ag5_init], dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 65, "xatol": 2e-3, "fatol": 2e-2},
    )

    def m5_full_nll(th7):
        lam, om, b0, kp, d2, d3, ag = _unpack_m5(th7)
        rc = discrete_gamma4_rates(ag)
        _, Qs, Qn, _ = build_multihit_qmut(pi_pos, pi_cf, kp, delta_2h=d2, delta_3h=d3)
        Qb, pib, _ = build_site_ctmc_batch_f64(Qs, Qn, pi_cf, b0 * w_esm, ones_L, np.full(L, om), m_max=m_max)
        sq, isq, ev, vc = eigh_site_batch_f64(Qb, pib)
        return -float(felsenstein_heterog_from_eigh_f64(pib, sq, isq, ev, vc, lam, leaf_liks, tree_spec, rate_cats=rc).sum())

    x0_m5 = np.array([res5_s.x[0], res5_s.x[1], np.clip(res5_s.x[2], 0.0, 4.0), math.log(kp_2a), math.log(d2_2a), math.log(d3_2a), res5_s.x[3]], dtype=np.float64)
    res_m5 = minimize(m5_full_nll, x0_m5, method="Nelder-Mead", options={"maxiter": 85, "xatol": 2e-3, "fatol": 2e-2})

    # Ensure strict nesting >= max(Model 4, Model 2)
    if -float(res_m5.fun) < tot_m2:
        x_from_m2 = np.array([math.log(lam_g0), math.log(om_g0), 0.0, math.log(kp_g0), math.log(d2_g0), math.log(d3_g0), math.log(ag_0)], dtype=np.float64)
        res_m5_alt = minimize(m5_full_nll, x_from_m2, method="Nelder-Mead", options={"maxiter": 65})
        if res_m5_alt.fun < res_m5.fun:
            res_m5 = res_m5_alt

    lam_5, om_5, b0_5, kp_5, d2_5, d3_5, ag_5 = _unpack_m5(res_m5.x)
    rc_m5 = discrete_gamma4_rates(ag_5)
    _, Qs_5, Qn_5, _ = build_multihit_qmut(pi_pos, pi_cf, kp_5, delta_2h=d2_5, delta_3h=d3_5)
    Q5_b, pi5_b, _ = build_site_ctmc_batch_f64(Qs_5, Qn_5, pi_cf, b0_5 * w_esm, ones_L, np.full(L, om_5), m_max=m_max)
    sq5, isq5, ev5, vc5 = eigh_site_batch_f64(Q5_b, pi5_b)
    lls_m5 = felsenstein_heterog_from_eigh_f64(pi5_b, sq5, isq5, ev5, vc5, lam_5, leaf_liks, tree_spec, rate_cats=rc_m5)
    tot_m5 = float(lls_m5.sum())
    if tot_m5 < tot_m4:
        lam_5, om_5, b0_5, kp_5, d2_5, d3_5, ag_5 = lam_2a, om_2a, b0_2a, kp_2a, d2_2a, d3_2a, 150.0
        rc_m5 = np.ones(4, dtype=np.float64)
        Q5_b, pi5_b, sq5, isq5, ev5, vc5 = Q4_b, pi4_b, sq4, isq4, ev4, vc4
        lls_m5 = lls_m4.copy()
        tot_m5 = tot_m4

    ch_m5 = eval_sister_cherries_site_indep_f64(pi5_b, sq5, isq5, ev5, vc5, lam_5, enc_codons, cherries, rate_cats=rc_m5)
    dt_m5 = time.perf_counter() - t0
    models_out["5_Rung2a_K4_ESM2_Gamma4"] = {
        **_info_criteria(tot_m5, 7, n_obs, L),
        "tree_total_ll": tot_m5,
        "tree_ll_per_codon": tot_m5 / L,
        "sister_cherry": ch_m5,
        "params": {"lambda": lam_5, "omega_0": om_5, "beta_0": b0_5, "kappa": kp_5, "delta_2h": d2_5, "delta_3h": d3_5, "alpha_gamma": ag_5},
        "runtime_sec": dt_m5,
    }

    # -----------------------------------------------------------------------
    # Model 6: Rung 2b: +K4 ESM-2 + ExcessFEL (2L + 6 free ML params)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    alphas_2b = np.ones(L, dtype=np.float64)
    omegas_2b = np.full(L, om_2a, dtype=np.float64)
    lls_m6 = np.zeros(L, dtype=np.float64)
    pvals_2b = np.ones(L, dtype=np.float64)

    w_c_2a = (b0_2a * w_esm)[:, CODON_TO_AA_NP]
    w_sh_2a = np.clip(w_c_2a - np.max(w_c_2a, axis=1, keepdims=True), -70.0, 0.0)
    for i in range(L):
        delta_ci = w_sh_2a[i][None, :] - w_sh_2a[i][:, None]
        Qn_phi_i = Qn_2a * phi_cap_np(delta_ci, m_max=m_max)
        a_i, om_i, ll_i, pv_i = fit_single_site_fel_profile_f64(
            Qs_2a, Qn_phi_i, pi4_b[i], sq4[i], isq4[i], lam_2a, leaf_liks[:, i, :], tree_spec, om_2a, float(lls_m4[i])
        )
        alphas_2b[i] = a_i
        omegas_2b[i] = om_i
        lls_m6[i] = ll_i
        pvals_2b[i] = pv_i

    n_pur_2b = int(np.sum((pvals_2b < 0.05) & (omegas_2b < 1.0)))
    n_div_2b = int(np.sum((pvals_2b < 0.05) & (omegas_2b > 1.0)))
    Q6_b, pi6_b, _ = build_site_ctmc_batch_f64(Qs_2a, Qn_2a, pi_cf, b0_2a * w_esm, alphas_2b, omegas_2b, m_max=m_max)
    sq6, isq6, ev6, vc6 = eigh_site_batch_f64(Q6_b, pi6_b)
    ch_m6 = eval_sister_cherries_site_indep_f64(pi6_b, sq6, isq6, ev6, vc6, lam_2a, enc_codons, cherries)
    dt_m6 = time.perf_counter() - t0
    tot_m6 = float(lls_m6.sum())
    models_out["6_Rung2b_K4_ESM2_ExcessFEL"] = {
        **_info_criteria(tot_m6, 2 * L + 6, n_obs, L),
        "tree_total_ll": tot_m6,
        "tree_ll_per_codon": tot_m6 / L,
        "sister_cherry": ch_m6,
        "excess_fel_counts": {
            "n_residual_purifying_p05": n_pur_2b,
            "n_residual_diversifying_p05": n_div_2b,
            "frac_residual_purifying_p05": n_pur_2b / L,
            "frac_residual_diversifying_p05": n_div_2b / L,
            "purifying_reduction_vs_fel_pct": 100.0 * (1.0 - n_pur_2b / max(n_pur_fel, 1)) if n_pur_fel > 0 else 0.0,
            "median_omega_excess": float(np.median(omegas_2b)),
        },
        "runtime_sec": dt_m6,
    }

    # -----------------------------------------------------------------------
    # Model 7: Rung 3: HyphAeon-Gen v4 (Site, Zero-Shot; 1 free tree-scale scalar lambda)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    _, Qs_cal, Qn_cal, db_cal = build_multihit_qmut(
        pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    assert db_cal < 1e-13
    Q7_b, pi7_b, _ = build_site_ctmc_batch_f64(Qs_cal, Qn_cal, pi_cf, w_r3, alpha_r3, omega_r3, m_max=m_max)
    sq7, isq7, ev7, vc7 = eigh_site_batch_f64(Q7_b, pi7_b)

    ll_r3_0param = float(felsenstein_heterog_from_eigh_f64(pi7_b, sq7, isq7, ev7, vc7, float(cal["c_tree"]), leaf_liks, tree_spec).sum())
    res_r3 = minimize_scalar(
        lambda lc: -float(felsenstein_heterog_from_eigh_f64(pi7_b, sq7, isq7, ev7, vc7, math.exp(float(lc)), leaf_liks, tree_spec).sum()),
        bounds=(math.log(0.05), math.log(15.0)),
        method="bounded",
        options={"xatol": 1e-4, "maxiter": 40},
    )
    lam_r3 = math.exp(float(res_r3.x))
    lls_m7 = felsenstein_heterog_from_eigh_f64(pi7_b, sq7, isq7, ev7, vc7, lam_r3, leaf_liks, tree_spec)
    tot_m7 = float(lls_m7.sum())
    if ll_r3_0param > tot_m7:
        lam_r3 = float(cal["c_tree"])
        lls_m7 = felsenstein_heterog_from_eigh_f64(pi7_b, sq7, isq7, ev7, vc7, lam_r3, leaf_liks, tree_spec)
        tot_m7 = float(lls_m7.sum())

    ch_m7 = eval_sister_cherries_site_indep_f64(pi7_b, sq7, isq7, ev7, vc7, lam_r3, enc_codons, cherries)
    dt_m7 = (time.perf_counter() - t0) + float(job["r3_infer_sec"])
    models_out["7_Rung3_HyphAeon_v4_Site_ZS"] = {
        **_info_criteria(tot_m7, 1, n_obs, L),
        "tree_total_ll": tot_m7,
        "tree_ll_per_codon": tot_m7 / L,
        "tree_total_ll_0param": ll_r3_0param,
        "tree_ll_per_codon_0param": ll_r3_0param / L,
        "sister_cherry": ch_m7,
        "params": {
            "lambda": lam_r3,
            "mean_beta_i": float(job["mean_beta_i"]),
            "mean_eta_i": float(job["mean_eta_i"]),
            "mean_omega_e": float(np.mean(omega_r3)),
        },
        "runtime_sec": dt_m7,
    }

    # -----------------------------------------------------------------------
    # Model 8: Rung 4: HyphAeon-Gen v4 (Coupled Path-Integral, 64 Hobolth-Stone bridges)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    w_r4_u = job.get("w_r4_unary", w_r3)
    db_61L = verify_61L_detailed_balance_f64(
        w_r4_u, alpha_r3, omega_r3, nbrs, Qn_cal, pi_cf,
        float(job["kappa_glob"]), float(job["sigma_glob"]), float(job["u_thresh"]),
        m_max=m_max, seed=2026 + int(job["bundle_idx"]), n_moves=25,
    )
    assert db_61L < 1e-12, f"61^L detailed balance violation on {gid}: {db_61L}"

    ch_m8 = eval_rung4_hobolth_stone_sister_cherries_f64(
        Q7_b, pi7_b, sq7, isq7, ev7, vc7,
        w_r3, alpha_r3, omega_r3, Qn_cal, nbrs,
        float(job["kappa_glob"]), float(job["sigma_glob"]), float(job["delta_margin"]),
        job["medoid_aa"], enc_codons, cherries, c_tree=lam_r3, m_max=m_max,
        n_bridges=int(job["n_bridges"]), seed=20270 + int(job["bundle_idx"]),
        w_r4_unary=w_r4_u,
    )
    dt_m8 = (time.perf_counter() - t0) + float(job["r4_infer_sec"])
    tot_m8_composite = tot_m7 + float(ch_m8["hobolth_stone_delta_total_nats"])
    models_out["8_Rung4_HyphAeon_v4_Coupled_PI"] = {
        **_info_criteria(tot_m8_composite, 1, n_obs, L),
        "tree_total_ll": tot_m8_composite,
        "tree_ll_per_codon": tot_m8_composite / L,
        "tree_ll_note": "Rung3_exact_tree_ll + disjoint_sister_cherries_64bridge_hobolth_stone_delta_ll",
        "hobolth_stone_delta_total_nats": float(ch_m8["hobolth_stone_delta_total_nats"]),
        "hobolth_stone_delta_per_cherry_codon": float(ch_m8["hobolth_stone_delta_per_codon"]),
        "mean_ESS": float(ch_m8["mean_ESS"]),
        "max_61L_detailed_balance_err": db_61L,
        "n_active_undir_edges": int(job["n_active_undir_edges"]),
        "mean_J_fro": float(job["mean_J_fro"]),
        "sister_cherry": ch_m8,
        "runtime_sec": dt_m8,
    }

    # Sanity nesting assertions
    assert tot_m2 >= tot_m1 - 1e-6, f"{gid}: M2 < M1 ({tot_m2} vs {tot_m1})"
    assert tot_m3 >= tot_m1 - 1e-6, f"{gid}: FEL < M1 ({tot_m3} vs {tot_m1})"
    assert tot_m4 >= tot_m1 - 1e-4, f"{gid}: Rung 2a < M1 ({tot_m4} vs {tot_m1})"
    assert tot_m5 >= tot_m4 - 1e-6, f"{gid}: Rung 2a+G4 < Rung 2a ({tot_m5} vs {tot_m4})"
    assert tot_m6 >= tot_m4 - 1e-6, f"{gid}: Rung 2b < Rung 2a ({tot_m6} vs {tot_m4})"

    return {
        "bundle_idx": int(job["bundle_idx"]),
        "gene_id": gid,
        "stratum": job["stratum"],
        "length_bin": job["length_bin"],
        "divergence_bin": job["divergence_bin"],
        "L_core": L,
        "n_taxa": N,
        "n_obs_codons": n_obs,
        "mean_pairwise_dist": float(job["mean_pairwise_dist"]),
        "n_sister_cherries": len(cherries),
        "elapsed_worker_sec": time.perf_counter() - t_gene0,
        "models": models_out,
    }


def precompute_neural_jobs(
    bundle_npz_path: Path,
    meta_json_path: Path,
    aeon_src: Path,
    r3_ckpt_path: Path,
    r4_ckpt_path: Path,
    n_bridges: int,
    limit: int = 0,
) -> Tuple[List[dict], dict, float, dict]:
    """Run frozen HyphAeon-Gen v4 Rung 3 and Rung 4 forward passes once on MPS/CPU and build pure-NumPy worker jobs."""
    import torch
    torch.set_num_threads(4)
    if str(aeon_src) not in sys.path:
        sys.path.insert(0, str(aeon_src))
    import model as aeon_model  # noqa: E402

    r3_ck = _torch_load_compat(str(r3_ckpt_path))
    r4_ck = _torch_load_compat(str(r4_ckpt_path))
    cal = r4_ck.get("calib", r3_ck["calib"])
    cfg = r4_ck.get("cfg", r3_ck["cfg"])
    m_max = float(r4_ck.get("m_max", r3_ck.get("m_max", 15.0)))
    r4_cfg = r4_ck["r4_cfg"]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    aeon = aeon_model.PhyloAxialTransformer(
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
        from rank6_distill_primitives import SparseJRung4Rank6Head
        r4_head = SparseJRung4Rank6Head(
            in_dim=r4_cfg["in_dim"],
            node_dim=r4_cfg.get("node_dim", 64),
            edge_feat_dim=r4_cfg["edge_feat_dim"],
            rank=rank,
            init_gate_bias=float(r4_cfg.get("init_gate_bias", 0.25)),
            rho_hidden=int(r4_cfg.get("rho_hidden", 32)),
            rho_min=float(r4_cfg.get("rho_min", 0.55)),
            rho_max=float(r4_cfg.get("rho_max", 1.05)),
        ).to(device)
    elif "sparsej" in variant:
        from sparsej_primitives import SparseJRung4Head
        r4_head = SparseJRung4Head(
            in_dim=r4_cfg["in_dim"],
            node_dim=r4_cfg.get("node_dim", 64),
            edge_feat_dim=r4_cfg["edge_feat_dim"],
            rank=rank,
            init_gate_bias=float(r4_cfg.get("init_gate_bias", 0.25)),
            rho_hidden=int(r4_cfg.get("rho_hidden", 32)),
            rho_min=float(r4_cfg.get("rho_min", 0.55)),
            rho_max=float(r4_cfg.get("rho_max", 1.05)),
        ).to(device)
    else:
        r4_head = UnifiedRung4Head(
            in_dim=r4_cfg["in_dim"],
            node_dim=r4_cfg.get("node_dim", 64),
            edge_feat_dim=r4_cfg["edge_feat_dim"],
            rank=rank,
        ).to(device)
    r4_head.load_state_dict({k: v.to(device) for k, v in r4_ck["r4_state_dict"].items()}, strict=True)
    r4_head.eval()
    is_sparsej = hasattr(r4_head, "rho_head")
    if is_sparsej:
        from sparsej_primitives import tighten_candidate_graph

    meta = json.loads(meta_json_path.read_text())
    npz = np.load(bundle_npz_path)
    genes = meta["genes"][:limit] if limit > 0 else meta["genes"]
    jobs: List[dict] = []

    print(f"[Neural Pre-Stage] Inferring HyphAeon-Gen v4 Rung 3 & Rung 4 on {len(genes)} genes ({device})...", flush=True)
    t_pre0 = time.perf_counter()
    with torch.no_grad():
        for g in genes:
            bidx = int(g["bundle_idx"])
            p = f"g{bidx:03d}_"
            cod = npz[p + "enc_codons"].astype(np.int64)
            aas = npz[p + "enc_aas"].astype(np.int64)
            dmat = npz[p + "dist_mat"].astype(np.float64)
            f_esm = npz[p + "f_esm"].astype(np.float32)
            sig_esm = npz[p + "sigma_esm"].astype(np.float32)
            e_src = npz[p + "edge_src"].astype(np.int64)
            e_dst = npz[p + "edge_dst"].astype(np.int64)
            e_rev = npz[p + "edge_rev"].astype(np.int64)
            e_feat = npz[p + "edge_feat"].astype(np.float32)
            L = cod.shape[0]

            _, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
            log_pi_aa = np.log(np.maximum(pi_aa, 1e-12)).astype(np.float32)

            tr3_0 = time.perf_counter()
            enc = r3_model.encode_clade(
                cod, aas, dmat,
                torch.from_numpy(f_esm),
                torch.from_numpy(sig_esm),
                torch.from_numpy(log_pi_aa),
            )
            if device.type == "mps" and hasattr(torch, "mps"):
                torch.mps.synchronize()
            r3_sec = time.perf_counter() - tr3_0

            tr4_0 = time.perf_counter()
            pi_site_t = compute_equilibrium_aa_marginal_torch(
                enc["w_site"], torch.from_numpy(pi_cf.astype(np.float32)).to(device), r3_model.codon_to_aa
            )
            if is_sparsej:
                e_src, e_dst, e_rev, e_feat_p, _, _ = tighten_candidate_graph(
                    L, e_src, e_dst, e_rev, e_feat, k_esm_lr=6, k_coevo_lr=4, coevo_z_min=2.0
                )
                e_src = e_src.astype(np.int64)
                e_dst = e_dst.astype(np.int64)
                e_rev = e_rev.astype(np.int64)
                e_feat = e_feat_p.astype(np.float32)
                if "rank6" in variant or rank >= 6:
                    hout = r4_head(
                        enc["site_feat"], torch.from_numpy(e_src).to(device),
                        torch.from_numpy(e_dst).to(device), torch.from_numpy(e_feat).to(device),
                        pi_site=pi_site_t, w_site=enc["w_site"],
                    )
                else:
                    hout = r4_head(
                        enc["site_feat"], torch.from_numpy(e_src).to(device),
                        torch.from_numpy(e_dst).to(device), torch.from_numpy(e_feat).to(device),
                        pi_site=pi_site_t,
                    )
                alpha_e_t = hout["alpha_e"]
                u_fac_t = hout["u_fac"]
                rho_np = hout["rho_i"].cpu().numpy().astype(np.float64)
                kg, sg, dm = 0.0, 1.0, 0.0
            else:
                alpha_e_t, u_fac_t, _ = r4_head.epi_head.compute_alpha_u(
                    enc["site_feat"],
                    torch.from_numpy(e_src).to(device),
                    torch.from_numpy(e_dst).to(device),
                    torch.from_numpy(e_feat).to(device),
                    pi_site=pi_site_t,
                )
                kg_t, sg_t, dm_t = r4_head.glob_head(enc["site_feat"])
                rho_np = np.ones(L, dtype=np.float64)
                kg = float(kg_t.item())
                sg = float(sg_t.item())
                dm = float(dm_t.item())
            if device.type == "mps" and hasattr(torch, "mps"):
                torch.mps.synchronize()
            r4_sec = r3_sec + (time.perf_counter() - tr4_0)

            w_esm_np = enc["w_esm"].cpu().numpy().astype(np.float64)
            w_r3_np = enc["w_site"].cpu().numpy().astype(np.float64)
            w_r4_unary_np = rho_np[:, None] * w_r3_np
            alpha_r3_np = enc["alpha_site"].cpu().numpy().astype(np.float64)
            omega_r3_np = enc["omega_e"].cpu().numpy().astype(np.float64)
            beta_i_np = enc["beta_i"].cpu().numpy().astype(np.float64)
            eta_i_np = enc["eta_i"].cpu().numpy().astype(np.float64)
            pi_site_np = pi_site_t.cpu().numpy().astype(np.float64)
            alpha_e = alpha_e_t.cpu().numpy().astype(np.float64)
            u_fac = u_fac_t.cpu().numpy().astype(np.float64)

            nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
            seen = set()
            n_active = 0
            j_fros = []
            for ef_i in range(len(e_src)):
                eb_i = int(e_rev[ef_i])
                if (ef_i, eb_i) in seen or (eb_i, ef_i) in seen:
                    continue
                seen.add((ef_i, eb_i))
                a_idx, b_idx = int(e_src[ef_i]), int(e_dst[ef_i])
                J_ab = np.einsum("r,ra,rb->ab", alpha_e[ef_i], u_fac[a_idx], u_fac[b_idx])
                J_ba = np.einsum("r,rb,ra->ba", alpha_e[eb_i], u_fac[b_idx], u_fac[a_idx])
                J_sym = 0.5 * (J_ab + J_ba.T)
                fro = float(np.linalg.norm(J_sym))
                j_fros.append(fro)
                if fro > 0.0:
                    n_active += 1
                    nbrs[a_idx].append((b_idx, J_sym))
                    nbrs[b_idx].append((a_idx, J_sym.T))

            m0 = select_k_dispersed_medoids(dmat, cod, k=1)[0]
            med_aa = aas[:, m0].astype(np.int64).copy()
            if np.any(med_aa >= 20):
                med_aa[med_aa >= 20] = np.argmax(pi_site_np[med_aa >= 20], axis=-1)
            u_med = float(np.sum(w_r4_unary_np[np.arange(L), med_aa])) + sum(
                0.5 * float(Jm[int(med_aa[ii]), int(med_aa[jj])]) for ii in range(L) for jj, Jm in nbrs[ii]
            )
            u_th = u_med - float(L) * dm

            jobs.append({
                "bundle_idx": bidx,
                "gene_id": g["gene_id"],
                "stratum": g["stratum"],
                "length_bin": g["length_bin"],
                "divergence_bin": g["divergence_bin"],
                "mean_pairwise_dist": g["mean_pairwise_dist"],
                "enc_codons": cod.astype(np.uint8),
                "dist_mat": dmat.astype(np.float64),
                "w_esm": w_esm_np,
                "w_r3": w_r3_np,
                "w_r4_unary": w_r4_unary_np,
                "alpha_r3": alpha_r3_np,
                "omega_r3": omega_r3_np,
                "mean_beta_i": float(np.mean(beta_i_np)),
                "mean_eta_i": float(np.mean(eta_i_np)),
                "nbrs": nbrs,
                "n_active_undir_edges": n_active,
                "mean_J_fro": float(np.mean(j_fros)) if j_fros else 0.0,
                "kappa_glob": kg,
                "sigma_glob": sg,
                "delta_margin": dm,
                "medoid_aa": med_aa,
                "u_thresh": u_th,
                "cal": cal,
                "m_max": m_max,
                "n_bridges": n_bridges,
                "r3_infer_sec": r3_sec,
                "r4_infer_sec": r4_sec,
            })
    npz.close()
    print(f"[Neural Pre-Stage] Completed {len(jobs)} genes in {time.perf_counter() - t_pre0:.2f}s", flush=True)
    return jobs, cal, m_max, meta


def aggregate_results(per_gene: List[dict], meta: dict, cal: dict, m_max: float, n_workers: int, total_wall_sec: float) -> dict:
    per_gene.sort(key=lambda r: r["bundle_idx"])
    n_g = len(per_gene)
    tot_L = sum(int(g["L_core"]) for g in per_gene)
    tot_obs = sum(int(g["n_obs_codons"]) for g in per_gene)

    agg_models: Dict[str, dict] = {}
    for m in MODEL_ORDER:
        tot_ll = sum(float(g["models"][m]["tree_total_ll"]) for g in per_gene)
        tot_k = sum(int(g["models"][m]["n_params"]) for g in per_gene)
        tot_bic = sum(float(g["models"][m]["bic"]) for g in per_gene)
        tot_bic_L = sum(float(g["models"][m]["bic_by_L"]) for g in per_gene)
        tot_aicc = sum(float(g["models"][m]["aicc"]) for g in per_gene)
        tot_aic = sum(float(g["models"][m]["aic"]) for g in per_gene)
        runtimes = [float(g["models"][m]["runtime_sec"]) for g in per_gene]

        ch_list = [g["models"][m]["sister_cherry"] for g in per_gene]
        n_ch_all = sum(int(c["n_pairs"]) for c in ch_list)
        ch_cond_tot = sum(float(c["cond_ll_total"]) for c in ch_list)
        ch_joint_tot = sum(float(c["joint_ll_total"]) for c in ch_list)
        n_vc = sum(int(c["n_var_codon_pairs"]) for c in ch_list)
        vc_tot = sum(float(c["var_codon_cond_ll_total"]) for c in ch_list)
        n_va = sum(int(c["n_var_aa_pairs"]) for c in ch_list)
        va_tot = sum(float(c["var_aa_cond_ll_total"]) for c in ch_list)

        entry = {
            "n_genes": n_g,
            "total_codons_L": tot_L,
            "total_obs_codons": tot_obs,
            "total_free_params_across_genes": tot_k,
            "mean_free_params_per_gene": tot_k / max(n_g, 1),
            "total_tree_ll": tot_ll,
            "corpus_tree_ll_per_codon": tot_ll / max(tot_L, 1),
            "mean_gene_tree_ll_per_codon": float(np.mean([g["models"][m]["tree_ll_per_codon"] for g in per_gene])),
            "total_aic": tot_aic,
            "total_aicc": tot_aicc,
            "total_bic": tot_bic,
            "total_bic_by_L": tot_bic_L,
            "mean_bic_per_gene": tot_bic / max(n_g, 1),
            "mean_aicc_per_gene": tot_aicc / max(n_g, 1),
            "sister_cherry_aggregate": {
                "total_cherries": sum(int(c["n_cherries"]) for c in ch_list),
                "total_codon_pairs": n_ch_all,
                "joint_ll_per_codon": ch_joint_tot / max(n_ch_all, 1),
                "all_cond_ll_per_codon": ch_cond_tot / max(n_ch_all, 1),
                "total_var_codon_pairs": n_vc,
                "var_codon_cond_ll": vc_tot / max(n_vc, 1),
                "total_var_aa_pairs": n_va,
                "var_aa_cond_ll": va_tot / max(n_va, 1),
            },
            "mean_runtime_sec_per_gene": float(np.mean(runtimes)),
            "median_runtime_sec_per_gene": float(np.median(runtimes)),
            "total_cpu_gpu_sec": float(np.sum(runtimes)),
        }
        if m == "3_Rung1_MG94_MultiHit_FEL":
            pur = sum(int(g["models"][m]["fel_counts"]["n_purifying_p05"]) for g in per_gene)
            div = sum(int(g["models"][m]["fel_counts"]["n_diversifying_p05"]) for g in per_gene)
            entry["fel_corpus_summary"] = {
                "total_purifying_sites_p05": pur,
                "total_diversifying_sites_p05": div,
                "frac_purifying_sites_p05": pur / max(tot_L, 1),
                "frac_diversifying_sites_p05": div / max(tot_L, 1),
            }
        elif m == "6_Rung2b_K4_ESM2_ExcessFEL":
            pur_1 = sum(int(g["models"]["3_Rung1_MG94_MultiHit_FEL"]["fel_counts"]["n_purifying_p05"]) for g in per_gene)
            div_1 = sum(int(g["models"]["3_Rung1_MG94_MultiHit_FEL"]["fel_counts"]["n_diversifying_p05"]) for g in per_gene)
            pur_2b = sum(int(g["models"][m]["excess_fel_counts"]["n_residual_purifying_p05"]) for g in per_gene)
            div_2b = sum(int(g["models"][m]["excess_fel_counts"]["n_residual_diversifying_p05"]) for g in per_gene)
            entry["excess_fel_corpus_summary"] = {
                "total_residual_purifying_sites_p05": pur_2b,
                "total_residual_diversifying_sites_p05": div_2b,
                "frac_residual_purifying_sites_p05": pur_2b / max(tot_L, 1),
                "frac_residual_diversifying_sites_p05": div_2b / max(tot_L, 1),
                "purifying_signal_absorbed_by_k4_esm2_pct": 100.0 * (1.0 - pur_2b / max(pur_1, 1)),
                "baseline_fel_purifying_sites_p05": pur_1,
                "baseline_fel_diversifying_sites_p05": div_1,
            }
        elif m == "7_Rung3_HyphAeon_v4_Site_ZS":
            tot_0p = sum(float(g["models"][m]["tree_total_ll_0param"]) for g in per_gene)
            entry["total_tree_ll_0param"] = tot_0p
            entry["corpus_tree_ll_per_codon_0param"] = tot_0p / max(tot_L, 1)
        elif m == "8_Rung4_HyphAeon_v4_Coupled_PI":
            deltas = np.array([float(g["models"][m]["hobolth_stone_delta_total_nats"]) for g in per_gene], dtype=np.float64)
            nz = deltas[np.abs(deltas) > 1e-12]
            wil_p = float(wilcoxon(nz).pvalue) if nz.size >= 10 else None
            t_stat, t_p = ttest_1samp(deltas, 0.0) if deltas.size >= 2 else (0.0, 1.0)
            entry["hobolth_stone_corpus_summary"] = {
                "total_delta_nats_over_rung3": float(np.sum(deltas)),
                "mean_delta_nats_per_gene": float(np.mean(deltas)),
                "median_delta_nats_per_gene": float(np.median(deltas)),
                "gene_win_rate_over_rung3": float(np.mean(deltas > 0.0)),
                "n_genes_positive_gain": int(np.sum(deltas > 0.0)),
                "mean_ESS_of_64": float(np.mean([g["models"][m]["mean_ESS"] for g in per_gene])),
                "max_61L_detailed_balance_err": float(np.max([g["models"][m]["max_61L_detailed_balance_err"] for g in per_gene])),
                "wilcoxon_two_sided_p": wil_p,
                "ttest_stat": float(t_stat),
                "ttest_two_sided_p": float(t_p),
            }
        agg_models[m] = entry

    # Win-rate tables (BIC, AICc, Tree LogL among low-parameter generative models k<=7, and Sister-Cherry Cond LL / Var-AA Cond LL)
    low_param_site_models = [
        "1_Rung0_MG94_MultiHit",
        "2_MG94_MultiHit_Gamma4",
        "4_Rung2a_K4_ESM2",
        "5_Rung2a_K4_ESM2_Gamma4",
        "7_Rung3_HyphAeon_v4_Site_ZS",
    ]
    site_tree_models = MODEL_ORDER[:7]  # exact 64-leaf Felsenstein tree LogL models

    win_counts = {
        "bic_all_7_exact_tree_models": {m: 0 for m in site_tree_models},
        "aicc_all_7_exact_tree_models": {m: 0 for m in site_tree_models},
        "tree_ll_low_param_models_k_le_7": {m: 0 for m in low_param_site_models},
        "sister_cherry_all_cond_ll_all_8_models": {m: 0 for m in MODEL_ORDER},
        "sister_cherry_var_aa_cond_ll_low_param_plus_r3_r4": {
            m: 0 for m in low_param_site_models + ["8_Rung4_HyphAeon_v4_Coupled_PI"]
        },
        "r3_beats_r2a_gamma4_tree_ll": 0,
        "r3_beats_all_classical_on_bic": 0,
        "r4_beats_r3_sister_cherry_cond_ll": 0,
    }

    for g in per_gene:
        gm = g["models"]
        best_bic = min(site_tree_models, key=lambda m: gm[m]["bic"])
        win_counts["bic_all_7_exact_tree_models"][best_bic] += 1

        best_aicc = min(site_tree_models, key=lambda m: gm[m]["aicc"])
        win_counts["aicc_all_7_exact_tree_models"][best_aicc] += 1

        best_low_ll = max(low_param_site_models, key=lambda m: gm[m]["tree_total_ll"])
        win_counts["tree_ll_low_param_models_k_le_7"][best_low_ll] += 1

        best_ch = max(MODEL_ORDER, key=lambda m: gm[m]["sister_cherry"]["cond_ll_per_codon"])
        win_counts["sister_cherry_all_cond_ll_all_8_models"][best_ch] += 1

        cands_va = [
            m for m in (low_param_site_models + ["8_Rung4_HyphAeon_v4_Coupled_PI"])
            if gm[m]["sister_cherry"]["var_aa_cond_ll"] is not None
        ]
        if cands_va:
            best_va = max(cands_va, key=lambda m: gm[m]["sister_cherry"]["var_aa_cond_ll"])
            win_counts["sister_cherry_var_aa_cond_ll_low_param_plus_r3_r4"][best_va] += 1

        if gm["7_Rung3_HyphAeon_v4_Site_ZS"]["tree_total_ll"] > gm["5_Rung2a_K4_ESM2_Gamma4"]["tree_total_ll"]:
            win_counts["r3_beats_r2a_gamma4_tree_ll"] += 1
        if best_bic == "7_Rung3_HyphAeon_v4_Site_ZS":
            win_counts["r3_beats_all_classical_on_bic"] += 1
        if gm["8_Rung4_HyphAeon_v4_Coupled_PI"]["sister_cherry"]["cond_ll_per_codon"] > gm["7_Rung3_HyphAeon_v4_Site_ZS"]["sister_cherry"]["cond_ll_per_codon"]:
            win_counts["r4_beats_r3_sister_cherry_cond_ll"] += 1

    # Stratification breakdown (by length_bin and divergence_bin)
    strata_summary: Dict[str, dict] = {}
    for field in ("length_bin", "divergence_bin", "stratum"):
        groups: Dict[str, List[dict]] = {}
        for g in per_gene:
            groups.setdefault(g[field], []).append(g)
        strata_summary[field] = {}
        for k_val, glist in sorted(groups.items()):
            s_L = sum(int(x["L_core"]) for x in glist)
            strata_summary[field][k_val] = {
                "n_genes": len(glist),
                "total_codons_L": s_L,
                "tree_ll_per_codon": {
                    m: sum(float(x["models"][m]["tree_total_ll"]) for x in glist) / max(s_L, 1)
                    for m in MODEL_ORDER
                },
            }

    return {
        "benchmark": "Task_2A_100_Unseen_30pct_ID_TOGA_Mammalian_Phylogenetic_Baselines",
        "node": "Apple-Silicon-workstation (24 cores, 128 GB RAM)",
        "n_workers": n_workers,
        "total_wall_clock_sec": round(total_wall_sec, 2),
        "seed": meta["seed"],
        "n_genes": n_g,
        "total_codons_L": tot_L,
        "total_obs_codons": tot_obs,
        "stratum_counts": meta["stratum_counts"],
        "locked_v4_calibration": cal,
        "m_max": m_max,
        "aggregate_models": agg_models,
        "win_counts": win_counts,
        "stratified_tree_ll_per_codon": strata_summary,
        "per_gene": per_gene,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default=os.path.expanduser("~/hyphaeon_overnight"))
    parser.add_argument("--out-json", type=str, default=os.path.expanduser("~/hyphaeon_overnight/results/eval_100gene_phylo_baselines.json"))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--n-bridges", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    t_start = time.perf_counter()
    wdir = Path(args.work_dir)
    import pickle
    cache_pkl = wdir / "toga_test100_neural_jobs.pkl"
    if args.limit == 0 and cache_pkl.exists():
        with open(cache_pkl, "rb") as f:
            cached = pickle.load(f)
        if cached.get("n_bridges") == args.n_bridges and len(cached.get("jobs", [])) == 100:
            jobs, cal, m_max, meta = cached["jobs"], cached["cal"], cached["m_max"], cached["meta"]
            print(f"[Neural Pre-Stage] Loaded cached 100 neural jobs from {cache_pkl}", flush=True)
        else:
            jobs, cal, m_max, meta = precompute_neural_jobs(
                bundle_npz_path=wdir / "toga_test100_bundle.npz",
                meta_json_path=wdir / "toga_test100_meta.json",
                aeon_src=wdir / "aeon_src",
                r3_ckpt_path=wdir / "v4_locked" / "hyphaeon_gen_v4_rung3_best.pt",
                r4_ckpt_path=wdir / "v4_locked" / "hyphaeon_gen_v4_rung4_best.pt",
                n_bridges=args.n_bridges,
                limit=args.limit,
            )
    else:
        jobs, cal, m_max, meta = precompute_neural_jobs(
            bundle_npz_path=wdir / "toga_test100_bundle.npz",
            meta_json_path=wdir / "toga_test100_meta.json",
            aeon_src=wdir / "aeon_src",
            r3_ckpt_path=wdir / "v4_locked" / "hyphaeon_gen_v4_rung3_best.pt",
            r4_ckpt_path=wdir / "v4_locked" / "hyphaeon_gen_v4_rung4_best.pt",
            n_bridges=args.n_bridges,
            limit=args.limit,
        )
        if args.limit == 0:
            with open(cache_pkl, "wb") as f:
                pickle.dump({"n_bridges": args.n_bridges, "jobs": jobs, "cal": cal, "m_max": m_max, "meta": meta}, f)

    n_workers = min(args.workers, len(jobs))
    cache_gene_dir = wdir / "results" / "per_gene_100_cache"
    cache_gene_dir.mkdir(parents=True, exist_ok=True)
    per_gene: List[dict] = []
    pending_jobs: List[dict] = []
    for jb in jobs:
        gp = cache_gene_dir / f"g{int(jb['bundle_idx']):03d}.json"
        if args.limit == 0 and gp.exists():
            per_gene.append(json.loads(gp.read_text()))
        else:
            pending_jobs.append(jb)

    # LPT scheduling: dispatch longest alignments first so 20 workers finish together with zero tail stragglers
    jobs_run = sorted(pending_jobs, key=lambda j: -int(j["enc_codons"].shape[0])) if n_workers > 1 else pending_jobs
    n_jobs = len(jobs)
    n_done_cached = len(per_gene)
    print(
        f"[Pool] Evaluating 8 models across {len(jobs_run)} pending genes ({n_done_cached} cached / {n_jobs} total) "
        f"on {n_workers} M2 Ultra CPU cores (float64)...",
        flush=True,
    )
    t_pool0 = time.perf_counter()

    if len(jobs_run) == 0:
        pass
    elif n_workers <= 1:
        for idx_loc, jb in enumerate(jobs_run, 1):
            idx = n_done_cached + idx_loc
            res = eval_one_gene_worker(jb)
            per_gene.append(res)
            if args.limit == 0:
                gp = cache_gene_dir / f"g{int(res['bundle_idx']):03d}.json"
                tmp_gp = cache_gene_dir / f".tmp_{os.getpid()}_{gp.name}"
                tmp_gp.write_text(json.dumps(res))
                os.replace(tmp_gp, gp)
            gm = res["models"]
            print(
                f"  [{idx:3d}/{n_jobs}] {res['gene_id']} (L={res['L_core']}) | "
                f"R0={gm['1_Rung0_MG94_MultiHit']['tree_ll_per_codon']:.4f} "
                f"R0+G4={gm['2_MG94_MultiHit_Gamma4']['tree_ll_per_codon']:.4f} "
                f"FEL={gm['3_Rung1_MG94_MultiHit_FEL']['tree_ll_per_codon']:.4f} "
                f"R2a={gm['4_Rung2a_K4_ESM2']['tree_ll_per_codon']:.4f} "
                f"R2a+G4={gm['5_Rung2a_K4_ESM2_Gamma4']['tree_ll_per_codon']:.4f} "
                f"R2b={gm['6_Rung2b_K4_ESM2_ExcessFEL']['tree_ll_per_codon']:.4f} "
                f"R3={gm['7_Rung3_HyphAeon_v4_Site_ZS']['tree_ll_per_codon']:.4f} "
                f"R4_dHS={gm['8_Rung4_HyphAeon_v4_Coupled_PI']['hobolth_stone_delta_total_nats']:+.2f} "
                f"| {res['elapsed_worker_sec']:.1f}s",
                flush=True,
            )
    else:
        with multiprocessing.Pool(processes=min(n_workers, len(jobs_run))) as pool:
            for idx_loc, res in enumerate(pool.imap_unordered(eval_one_gene_worker, jobs_run, chunksize=1), 1):
                idx = n_done_cached + idx_loc
                per_gene.append(res)
                if args.limit == 0:
                    gp = cache_gene_dir / f"g{int(res['bundle_idx']):03d}.json"
                    tmp_gp = cache_gene_dir / f".tmp_{os.getpid()}_{gp.name}"
                    tmp_gp.write_text(json.dumps(res))
                    os.replace(tmp_gp, gp)
                if idx <= 5 or idx % 10 == 0 or idx == n_jobs:
                    gm = res["models"]
                    print(
                        f"  [{idx:3d}/{n_jobs} | {time.perf_counter()-t_pool0:6.1f}s] {res['gene_id']:<26s} L={res['L_core']:4d} | "
                        f"R0={gm['1_Rung0_MG94_MultiHit']['tree_ll_per_codon']:.4f} "
                        f"R0+G4={gm['2_MG94_MultiHit_Gamma4']['tree_ll_per_codon']:.4f} "
                        f"R2a+G4={gm['5_Rung2a_K4_ESM2_Gamma4']['tree_ll_per_codon']:.4f} "
                        f"R3={gm['7_Rung3_HyphAeon_v4_Site_ZS']['tree_ll_per_codon']:.4f} "
                        f"R4_dHS={gm['8_Rung4_HyphAeon_v4_Coupled_PI']['hobolth_stone_delta_total_nats']:+.2f} "
                        f"(worker {res['elapsed_worker_sec']:.1f}s)",
                        flush=True,
                    )

    total_wall = time.perf_counter() - t_start
    summary = aggregate_results(per_gene, meta, cal, m_max, n_workers, total_wall)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.parent / f".tmp_{os.getpid()}_{out_path.name}"
    tmp_p.write_text(json.dumps(summary, indent=2))
    os.replace(tmp_p, out_path)

    print("\n================ 100-GENE PHYLOGENETIC BASELINES SUMMARY ================", flush=True)
    for m in MODEL_ORDER:
        am = summary["aggregate_models"][m]
        ch = am["sister_cherry_aggregate"]
        print(
            f"  {m:<32s} | k/g={am['mean_free_params_per_gene']:6.1f} | "
            f"TreeLL={am['total_tree_ll']:11.1f} ({am['corpus_tree_ll_per_codon']:.4f}/cod) | "
            f"BIC={am['total_bic']:11.1f} | AICc={am['total_aicc']:11.1f} | "
            f"ChCond={ch['all_cond_ll_per_codon']:.4f} VarAA={ch['var_aa_cond_ll']:.4f} | "
            f"{am['mean_runtime_sec_per_gene']:.2f}s/g",
            flush=True,
        )
    print(f"Win counts: {json.dumps(summary['win_counts'], indent=2)}", flush=True)
    print(f"SAVED {out_path} in {total_wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
