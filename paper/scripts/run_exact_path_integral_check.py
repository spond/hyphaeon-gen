#!/usr/bin/env python3
"""Exact Rung-3/StageB-bridged CTMC path-integral diagnostic on TPK1 and FOXP3.

Verifies:
1. Exact zero-weight identity at coupling scale gamma = 0.0.
2. Exact numerical agreement against a 3,721 x 3,721 sparse matrix exponential
   on a coupled 2-site system (TPK1 Gln26,Gly129 -> Leu26,Ala129 at sites 26 and 129).
3. Effective Sample Size (ESS) and exact coupled conditional branch log-likelihood
   across coupling scales gamma in {0.0, 0.25, 0.5, 0.75, 1.0} vs midpoint
   pseudolikelihood on the 16 stratified cherries of TPK1 (L=243) and FOXP3 (L=431).
"""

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
from scipy.linalg import expm
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.special import logsumexp

PAPER_SCRIPTS = Path(__file__).resolve().parent
DATA_ROOT = PAPER_SCRIPTS.parent / "data"
sys.path.insert(0, str(PAPER_SCRIPTS))

from _paper_contracts import dump_strict_json  # noqa: E402
from run_mg94_rungs3_4 import ASSETS, build_mg94_from_fields, load_mg94_model  # noqa: E402
from run_tpk1_mg94_ladder import (  # noqa: E402
    CODON_TO_AA_IDX,
    NSYN_MASK,
    SYN_MASK,
    compute_branch_probs_batch,
    hb_phi_np,
    sample_codon_cherries,
)

SYN_NBRS = [np.nonzero(SYN_MASK[c])[0] for c in range(61)]
NSYN_NBRS = [np.nonzero(NSYN_MASK[c])[0] for c in range(61)]
NSYN_AA = [CODON_TO_AA_IDX[NSYN_NBRS[c]] for c in range(61)]


def build_uniformization_site_data(Q0_site: np.ndarray, T: float, cx: int, cy: int) -> dict:
    """Precompute exact Hobolth-Stone uniformization cache for one (site, branch)."""
    diag = -np.diag(Q0_site)
    mu = max(float(np.max(diag)) * 1.05, 1e-6)
    R = np.eye(61, dtype=np.float64) + Q0_site / mu
    R = np.maximum(R, 0.0)
    R /= np.sum(R, axis=1, keepdims=True)

    P_exact = expm(T * Q0_site)
    p_ab = float(max(P_exact[cx, cy], 1e-300))

    muT = mu * T
    log_muT = math.log(max(muT, 1e-300))
    n_min_cap = max(32, int(math.ceil(muT + 14.0 * math.sqrt(muT + 1.0))))
    n_hard_cap = max(n_min_cap + 64, 512)

    u_vecs = []
    u = np.zeros(61, dtype=np.float64)
    u[cy] = 1.0
    u_vecs.append(u.copy())

    log_terms = []
    partial_p = 0.0
    for n in range(n_hard_cap):
        if n > 0:
            u = R @ u
            u_vecs.append(u.copy())
        if n == 0:
            log_pois = -muT
        else:
            log_pois = -muT + n * log_muT - math.lgamma(n + 1)
        u_a = float(u[cx])
        if u_a > 1e-300:
            lt = log_pois + math.log(u_a)
            log_terms.append((n, lt))
            partial_p += math.exp(lt)
        if n >= n_min_cap and abs(p_ab - partial_p) <= 1e-12 * max(p_ab, 1e-15):
            break

    if not log_terms:
        raise RuntimeError(f"Hobolth-Stone empty support for cx={cx}, cy={cy}, T={T}, p_ab={p_ab}")

    ns = np.array([k for k, _ in log_terms], dtype=np.int64)
    lts = np.array([v for _, v in log_terms], dtype=np.float64)
    lts -= logsumexp(lts)
    probs_n = np.exp(lts)
    probs_n /= np.sum(probs_n)

    return {
        "T": float(T),
        "cx": int(cx),
        "cy": int(cy),
        "log_p_ab": math.log(p_ab),
        "ns": ns,
        "probs_n": probs_n,
        "R": R,
        "u_vecs": u_vecs,
    }


def sample_site_bridge(cache: dict, site_idx: int, rng: np.random.Generator) -> List[Tuple[float, int, int, int]]:
    """Draw one exact endpoint-conditioned trajectory of real jumps for a single site."""
    n = int(rng.choice(cache["ns"], p=cache["probs_n"]))
    if n == 0:
        return []
    T = cache["T"]
    cx = cache["cx"]
    cy = cache["cy"]
    R = cache["R"]
    u_vecs = cache["u_vecs"]
    times = np.sort(rng.uniform(0.0, T, size=n))
    jumps: List[Tuple[float, int, int, int]] = []
    c_prev = cx
    for m in range(1, n):
        w = R[c_prev, :] * u_vecs[n - m]
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            # Extremely rare numerical guard: re-weight safely on allowed transitions
            w = R[c_prev, :].copy()
            w_sum = float(np.sum(w))
        c_next = int(rng.choice(61, p=w / w_sum))
        if c_next != c_prev:
            jumps.append((float(times[m - 1]), site_idx, c_prev, c_next))
        c_prev = c_next
    if cy != c_prev:
        jumps.append((float(times[n - 1]), site_idx, c_prev, cy))
    return jumps


def compute_site_rates_lookup(Q_syn: np.ndarray, Q_nsyn: np.ndarray):
    syn_q = [Q_syn[c, SYN_NBRS[c]] for c in range(61)]
    nsyn_q = [Q_nsyn[c, NSYN_NBRS[c]] for c in range(61)]
    return syn_q, nsyn_q


def eval_bridge_log_weight(
    jumps_sorted: List[Tuple[float, int, int, int]],
    T: float,
    c_start: np.ndarray,
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_e_vec: np.ndarray,
    nbr_idx: List[List[int]],
    nbr_j: List[List[np.ndarray]],
    syn_q: List[np.ndarray],
    nsyn_q: List[np.ndarray],
    lam_0: np.ndarray,
    gamma: float,
) -> float:
    """Compute exact log Radon-Nikodym weight log(dP_gamma / dP_0) along a full sequence trajectory."""
    L = len(c_start)
    c_seq = c_start.copy()
    aa_seq = CODON_TO_AA_IDX[c_seq]

    def site_exit_nsyn_and_tot(i: int, c_i: int, w_loc_i: np.ndarray) -> float:
        a_i = int(CODON_TO_AA_IDX[c_i])
        r_s = alpha_vec[i] * float(np.sum(syn_q[c_i]))
        delta = w_loc_i[NSYN_AA[c_i]] - w_loc_i[a_i]
        r_n = alpha_vec[i] * omega_e_vec[i] * float(np.sum(nsyn_q[c_i] * hb_phi_np(delta)))
        return r_s + r_n

    w_loc = w_site.copy()
    if gamma != 0.0:
        for i in range(L):
            for j, J_ij in zip(nbr_idx[i], nbr_j[i]):
                w_loc[i] += (gamma * J_ij[:, aa_seq[j]])

    lam_g = np.array([site_exit_nsyn_and_tot(i, int(c_seq[i]), w_loc[i]) for i in range(L)], dtype=np.float64)
    delta_lam = float(np.sum(lam_g - lam_0))

    log_w = 0.0
    t_prev = 0.0
    for t_cur, site_i, c_old, c_new in jumps_sorted:
        dt = t_cur - t_prev
        if dt > 0.0:
            log_w -= dt * delta_lam
        t_prev = t_cur

        a_old = int(CODON_TO_AA_IDX[c_old])
        a_new = int(CODON_TO_AA_IDX[c_new])
        c_seq[site_i] = c_new

        if a_old == a_new:
            # Synonymous jump: jump rate Q_gamma == Q_0, and neighbor potentials do not change.
            # Update site_i's outgoing rate (same AA, different codon -> different local exit rate).
            lam_old_i = lam_g[site_i]
            lam_new_i = site_exit_nsyn_and_tot(site_i, c_new, w_loc[site_i])
            lam_g[site_i] = lam_new_i
            lam_new_0_i = site_exit_nsyn_and_tot(site_i, c_new, w_site[site_i])
            delta_lam += (lam_new_i - lam_old_i) - (lam_new_0_i - lam_0[site_i])
            lam_0[site_i] = lam_new_0_i
        else:
            # Nonsynonymous jump: exact Halpern-Bruno jump log-ratio + neighbor potential updates
            phi_g = float(hb_phi_np(w_loc[site_i, a_new] - w_loc[site_i, a_old]))
            phi_0 = float(hb_phi_np(w_site[site_i, a_new] - w_site[site_i, a_old]))
            log_w += math.log(max(phi_g, 1e-300)) - math.log(max(phi_0, 1e-300))

            aa_seq[site_i] = a_new

            lam_old_i = lam_g[site_i]
            lam_new_i = site_exit_nsyn_and_tot(site_i, c_new, w_loc[site_i])
            lam_g[site_i] = lam_new_i
            lam_new_0_i = site_exit_nsyn_and_tot(site_i, c_new, w_site[site_i])
            delta_lam += (lam_new_i - lam_old_i) - (lam_new_0_i - lam_0[site_i])
            lam_0[site_i] = lam_new_0_i

            if gamma != 0.0:
                for j, J_ij in zip(nbr_idx[site_i], nbr_j[site_i]):
                    w_loc[j] += gamma * (J_ij[a_new, :] - J_ij[a_old, :])
                    lam_old_j = lam_g[j]
                    lam_new_j = site_exit_nsyn_and_tot(j, int(c_seq[j]), w_loc[j])
                    lam_g[j] = lam_new_j
                    delta_lam += lam_new_j - lam_old_j

    dt_tail = T - t_prev
    if dt_tail > 0.0:
        log_w -= dt_tail * delta_lam
    return log_w


def verify_two_site_exact_expm(
    w_pair: np.ndarray,
    alpha_pair: np.ndarray,
    omega_pair: np.ndarray,
    J01: np.ndarray,
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    T: float = 0.5,
    n_bridges: int = 4000,
) -> dict:
    """Verify path-integral estimator against exact 3,721 x 3,721 matrix exponential."""
    rows, cols, vals = [], [], []
    diag_vals = np.zeros(3721, dtype=np.float64)
    syn_ii, syn_jj = np.nonzero(SYN_MASK)
    nsyn_ii, nsyn_jj = np.nonzero(NSYN_MASK)

    for c0 in range(61):
        a0 = int(CODON_TO_AA_IDX[c0])
        for c1 in range(61):
            a1 = int(CODON_TO_AA_IDX[c1])
            s_idx = c0 * 61 + c1
            row_sum = 0.0

            # Site 0 jumps given fixed site 1
            w0 = w_pair[0] + J01[:, a1]
            for co, cn in zip(syn_ii.tolist(), syn_jj.tolist()):
                if co == c0:
                    r = float(alpha_pair[0] * Q_syn[co, cn])
                    rows.append(s_idx); cols.append(cn * 61 + c1); vals.append(r); row_sum += r
            for co, cn in zip(nsyn_ii.tolist(), nsyn_jj.tolist()):
                if co == c0:
                    an = int(CODON_TO_AA_IDX[cn])
                    r = float(alpha_pair[0] * omega_pair[0] * Q_nsyn[co, cn] * hb_phi_np(w0[an] - w0[a0]))
                    rows.append(s_idx); cols.append(cn * 61 + c1); vals.append(r); row_sum += r

            # Site 1 jumps given fixed site 0 (J_10 = J_01.T -> J_01[a0, :])
            w1 = w_pair[1] + J01[a0, :]
            for co, cn in zip(syn_ii.tolist(), syn_jj.tolist()):
                if co == c1:
                    r = float(alpha_pair[1] * Q_syn[co, cn])
                    rows.append(s_idx); cols.append(c0 * 61 + cn); vals.append(r); row_sum += r
            for co, cn in zip(nsyn_ii.tolist(), nsyn_jj.tolist()):
                if co == c1:
                    an = int(CODON_TO_AA_IDX[cn])
                    r = float(alpha_pair[1] * omega_pair[1] * Q_nsyn[co, cn] * hb_phi_np(w1[an] - w1[a1]))
                    rows.append(s_idx); cols.append(c0 * 61 + cn); vals.append(r); row_sum += r

            diag_vals[s_idx] = -row_sum

    all_r = np.concatenate([np.array(rows), np.arange(3721)])
    all_c = np.concatenate([np.array(cols), np.arange(3721)])
    all_v = np.concatenate([np.array(vals), diag_vals])
    Q_pair = coo_matrix((all_v, (all_r, all_c)), shape=(3721, 3721)).tocsr()

    from run_tpk1_mg94_ladder import SENSE_CODONS  # noqa: E402
    c_map = {c: i for i, c in enumerate(SENSE_CODONS)}
    # (Gln26, Gly129) -> (Leu26, Ala129): CAG, GGC -> CTG, GCC
    x0, x1 = c_map["CAG"], c_map["GGC"]
    y0, y1 = c_map["CTG"], c_map["GCC"]
    s_start = x0 * 61 + x1
    s_end = y0 * 61 + y1

    e_start = np.zeros(3721, dtype=np.float64)
    e_start[s_start] = 1.0
    probs_end = expm_multiply(T * Q_pair.T, e_start)
    p_exact = float(probs_end[s_end])
    log_p_exact = math.log(p_exact)

    # Proposal Q_0 (J=0) and path-integral estimate
    Q0_b, _ = build_mg94_from_fields(Q_syn, Q_nsyn, pi_cf, w_pair, alpha_pair, omega_pair)
    c0_exact = expm(T * Q0_b[0])[x0, y0]
    c1_exact = expm(T * Q0_b[1])[x1, y1]
    log_p0 = math.log(c0_exact * c1_exact)

    caches = [build_uniformization_site_data(Q0_b[0], T, x0, y0), build_uniformization_site_data(Q0_b[1], T, x1, y1)]
    syn_q, nsyn_q = compute_site_rates_lookup(Q_syn, Q_nsyn)
    nbr_idx = [[1], [0]]
    nbr_j = [[J01], [J01.T]]
    c_start = np.array([x0, x1], dtype=np.int64)
    lam_0_base = np.array([-Q0_b[0, x0, x0], -Q0_b[1, x1, x1]], dtype=np.float64)

    rng = np.random.default_rng(2026)
    log_ws = np.zeros(n_bridges, dtype=np.float64)
    log_ws_g0 = np.zeros(n_bridges, dtype=np.float64)
    for m in range(n_bridges):
        j0 = sample_site_bridge(caches[0], 0, rng)
        j1 = sample_site_bridge(caches[1], 1, rng)
        jumps = sorted(j0 + j1, key=lambda x: x[0])
        log_ws[m] = eval_bridge_log_weight(
            jumps, T, c_start, w_pair, alpha_pair, omega_pair, nbr_idx, nbr_j, syn_q, nsyn_q, lam_0_base.copy(), gamma=1.0
        )
        log_ws_g0[m] = eval_bridge_log_weight(
            jumps, T, c_start, w_pair, alpha_pair, omega_pair, nbr_idx, nbr_j, syn_q, nsyn_q, lam_0_base.copy(), gamma=0.0
        )

    max_g0_err = float(np.max(np.abs(log_ws_g0)))
    assert max_g0_err < 1e-12, f"gamma=0 identity failed: {max_g0_err}"

    log_ratio_est = float(logsumexp(log_ws) - math.log(n_bridges))
    log_p_pi = log_p0 + log_ratio_est
    w_norm = np.exp(log_ws - logsumexp(log_ws))
    ess = float(1.0 / np.sum(w_norm ** 2))
    # Delta-method MC standard error of log(mean(W)) = std(W / mean(W)) / sqrt(M)
    rel_w = w_norm * n_bridges
    mc_se = float(np.std(rel_w, ddof=1) / math.sqrt(n_bridges))
    diff = abs(log_p_pi - log_p_exact)

    print(
        f"[2-Site 3,721x3,721 Check] T={T} (Gln26,Gly129->Leu26,Ala129) | "
        f"logP0={log_p0:.5f} logP_exact={log_p_exact:.5f} (delta={log_p_exact-log_p0:+.5f}) | "
        f"logP_PI={log_p_pi:.5f}+-{mc_se:.5f} | abs_err={diff:.2e} | "
        f"ESS={ess:.1f}/{n_bridges} | g0_err={max_g0_err:.2e}",
        flush=True,
    )
    assert diff < max(0.02, 4.0 * mc_se), f"Path integral mismatch: exact={log_p_exact}, pi={log_p_pi}, se={mc_se}"
    return {
        "T": T,
        "transition": "CAG,GGC -> CTG,GCC (sites 25, 128 in TPK1)",
        "log_p0_uncoupled": log_p0,
        "log_p_exact_3721": log_p_exact,
        "true_coupling_gain": log_p_exact - log_p0,
        "log_p_path_integral": log_p_pi,
        "mc_se": mc_se,
        "abs_error": diff,
        "n_bridges": n_bridges,
        "ess": ess,
        "max_gamma0_err": max_g0_err,
    }


def evaluate_gene_cherries_pi(
    prefix: str,
    gen3,
    gen4,
    pi_cf3,
    pi_aa_cf3,
    Q_syn3,
    Q_nsyn3,
    pi_cf4,
    Q_syn4,
    Q_nsyn4,
    device: torch.device,
    n_bridges: int = 64,
    gammas: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> Tuple[dict, dict]:
    """Evaluate exact bridge path integral across the 16 stratified cherries for a benchmark gene."""
    gdir = DATA_ROOT / prefix
    npz = np.load(gdir / f"{prefix}_bundle.npz")
    meta = json.loads((gdir / f"{prefix}_meta.json").read_text())
    r34_json = json.loads((gdir / f"{prefix}_mg94_rungs3_4.json").read_text())
    c_tree = float(r34_json["rungs"]["Rung3_MG94_HyphAeon_SiteOnly"]["c_tree"])

    enc_codons = npz["enc_codons"].astype(np.int64)
    enc_aas = npz["enc_aas"].astype(np.int64)
    dist_mat = npz["dist_mat"].astype(np.float64)
    mds_coords = npz["mds_coords"].astype(np.float32)
    f_esm = npz["f_esm"].astype(np.float64)
    L = enc_codons.shape[0]

    gene_t = {
        "L_core": L,
        "enc_codons": torch.from_numpy(enc_codons).unsqueeze(-1).to(device),
        "enc_aas": torch.from_numpy(enc_aas).unsqueeze(-1).to(device),
        "dist_mat": torch.from_numpy(dist_mat.astype(np.float32)).to(device),
        "mds_coords": torch.from_numpy(mds_coords).to(device),
        "f_esm": torch.from_numpy(f_esm.astype(np.float32)).to(device),
        "edge_src": torch.from_numpy(npz["coevo_edge_src"].astype(np.int64)).to(device),
        "edge_dst": torch.from_numpy(npz["coevo_edge_dst"].astype(np.int64)).to(device),
        "edge_rev": torch.from_numpy(npz["coevo_edge_rev"].astype(np.int64)).to(device),
        "edge_feat": torch.from_numpy(npz["coevo_edge_feat"].astype(np.float32)).to(device),
    }

    with torch.inference_mode():
        _, dh3, log_a3, log_o3 = gen3.encode_sites(gene_t)
        w3 = (gen3.beta_0 * (gene_t["f_esm"] - gen3.log_pi_aa_cf.unsqueeze(0)) + dh3).cpu().numpy().astype(np.float64)
        a3 = torch.exp(log_a3).cpu().numpy().astype(np.float64)
        o3 = (gen3.omega_e0 * torch.exp(log_o3)).cpu().numpy().astype(np.float64)

        feat4, dh4, log_a4, log_o4 = gen4.encode_sites(gene_t)
        w4_t = gen4.beta_0 * (gene_t["f_esm"] - gen4.log_pi_aa_cf.unsqueeze(0)) + dh4
        pi4_t = torch.softmax(gen4.log_pi_aa_cf.unsqueeze(0) + w4_t, dim=-1)
        alpha_e_t, u4_t, _ = gen4.epi_head.compute_alpha_u(
            feat4, gene_t["edge_src"], gene_t["edge_dst"], gene_t["edge_feat"], pi_site=pi4_t
        )
        w4 = w4_t.cpu().numpy().astype(np.float64)
        a4 = torch.exp(log_a4).cpu().numpy().astype(np.float64)
        o4 = (gen4.omega_e0 * torch.exp(log_o4)).cpu().numpy().astype(np.float64)
        alpha_e_np = alpha_e_t.cpu().numpy().astype(np.float64)
        u4_np = u4_t.cpu().numpy().astype(np.float64)

    e_src = npz["coevo_edge_src"]
    e_dst = npz["coevo_edge_dst"]
    n_undir = len(e_src) // 2
    nbr_idx: List[List[int]] = [[] for _ in range(L)]
    nbr_j: List[List[np.ndarray]] = [[] for _ in range(L)]
    j25_128 = None
    for k in range(n_undir):
        ef, eb = 2 * k, 2 * k + 1
        a, b = int(e_src[ef]), int(e_dst[ef])
        J_ab = np.einsum("r,ra,rb->ab", alpha_e_np[ef], u4_np[a], u4_np[b])
        J_ba = np.einsum("r,rb,ra->ba", alpha_e_np[eb], u4_np[b], u4_np[a])
        if float(np.linalg.norm(J_ab)) > 0.0:
            J_sym = 0.5 * (J_ab + J_ba.T)
            nbr_idx[a].append(b)
            nbr_j[a].append(J_sym)
            nbr_idx[b].append(a)
            nbr_j[b].append(J_sym.T)
            if (a, b) == (25, 128):
                j25_128 = J_sym
            elif (b, a) == (25, 128):
                j25_128 = J_sym.T

    two_site_check = None
    if prefix == "tpk1" and j25_128 is not None:
        two_site_check = verify_two_site_exact_expm(
            w4[[25, 128]], a4[[25, 128]], o4[[25, 128]], j25_128, Q_syn4, Q_nsyn4, pi_cf4, T=0.5, n_bridges=4000
        )

    Q3_b, pi3_b = build_mg94_from_fields(Q_syn3, Q_nsyn3, pi_cf3, w3, a3, o3)
    Q4_j0_b, pi4_j0_b = build_mg94_from_fields(Q_syn4, Q_nsyn4, pi_cf4, w4, a4, o4)
    syn_q4, nsyn_q4 = compute_site_rates_lookup(Q_syn4, Q_nsyn4)

    cherries = sample_codon_cherries(enc_codons, dist_mat)
    rng = np.random.default_rng(777)
    cherry_results = []
    max_g0_err_all = 0.0

    for ci_idx, (d_raw, ti, tj) in enumerate(cherries):
        T = float(c_tree * d_raw)
        stratum = "shallow" if d_raw <= 0.15 else ("medium" if d_raw <= 0.35 else "deep")
        cx_full = enc_codons[:, ti]
        cy_full = enc_codons[:, tj]
        valid = np.nonzero((cx_full < 61) & (cy_full < 61))[0]
        Lv = len(valid)
        g2v = {int(g): v for v, g in enumerate(valid.tolist())}

        cx = cx_full[valid]
        cy = cy_full[valid]
        ax = CODON_TO_AA_IDX[cx]
        ay = CODON_TO_AA_IDX[cy]
        n_diff_cod = int(np.sum(cx != cy))
        n_diff_aa = int(np.sum(ax != ay))

        w4_v = w4[valid]
        a4_v = a4[valid]
        o4_v = o4[valid]
        Q4_v = Q4_j0_b[valid]
        Q3_v = Q3_b[valid]

        # Build induced subgraph over valid sites
        nbr_idx_v: List[List[int]] = [[] for _ in range(Lv)]
        nbr_j_v: List[List[np.ndarray]] = [[] for _ in range(Lv)]
        for v_idx, g_orig in enumerate(valid.tolist()):
            for nb_orig, J_mat in zip(nbr_idx[g_orig], nbr_j[g_orig]):
                if nb_orig in g2v:
                    nbr_idx_v[v_idx].append(g2v[nb_orig])
                    nbr_j_v[v_idx].append(J_mat)

        # Rung 3 exact conditional LL for these valid sites
        P3_v = compute_branch_probs_batch(Q3_v, pi3_b[valid], np.array([T]))[:, 0, :, :]
        ll_r3_cond = float(np.sum(np.log(np.maximum(P3_v[np.arange(Lv), cx, cy], 1e-300))))

        # StageB_J0 proposal caches + exact uncoupled LL
        caches = []
        ll_j0_cond = 0.0
        for vi in range(Lv):
            ca = build_uniformization_site_data(Q4_v[vi], T, int(cx[vi]), int(cy[vi]))
            caches.append(ca)
            ll_j0_cond += ca["log_p_ab"]

        lam_0_init = np.array([-Q4_v[vi, cx[vi], cx[vi]] for vi in range(Lv)], dtype=np.float64)

        # Sample M shared trajectory bridges from proposal Q0 (StageB_J0)
        bridges = []
        for _ in range(n_bridges):
            jumps_m = []
            for vi in range(Lv):
                jumps_m.extend(sample_site_bridge(caches[vi], vi, rng))
            jumps_m.sort(key=lambda x: x[0])
            bridges.append(jumps_m)

        gamma_stats = {}
        for gam in gammas:
            # 1) Exact path-integral conditional LL
            lws = np.zeros(n_bridges, dtype=np.float64)
            for m, j_list in enumerate(bridges):
                lws[m] = eval_bridge_log_weight(
                    j_list, T, cx, w4_v, a4_v, o4_v, nbr_idx_v, nbr_j_v, syn_q4, nsyn_q4, lam_0_init.copy(), gamma=gam
                )
            if gam == 0.0:
                max_g0_err_all = max(max_g0_err_all, float(np.max(np.abs(lws))))
            log_ratio = float(logsumexp(lws) - math.log(n_bridges))
            ll_pi = ll_j0_cond + log_ratio
            wn = np.exp(lws - logsumexp(lws))
            ess = float(1.0 / np.sum(wn ** 2))
            mc_se = float(np.std(wn * n_bridges, ddof=1) / math.sqrt(n_bridges))

            # 2) Midpoint pseudolikelihood conditional LL at same gamma
            w_pl = w4_v.copy()
            if gam != 0.0:
                for vi in range(Lv):
                    for vj, J_mat in zip(nbr_idx_v[vi], nbr_j_v[vi]):
                        w_pl[vi] += 0.5 * gam * (J_mat[:, ax[vj]] + J_mat[:, ay[vj]])
            Q_pl, pi_pl = build_mg94_from_fields(Q_syn4, Q_nsyn4, pi_cf4, w_pl, a4_v, o4_v)
            P_pl = compute_branch_probs_batch(Q_pl, pi_pl, np.array([T]))[:, 0, :, :]
            ll_pl = float(np.sum(np.log(np.maximum(P_pl[np.arange(Lv), cx, cy], 1e-300))))

            gamma_stats[f"{gam:.2f}"] = {
                "ll_pi_cond": ll_pi,
                "delta_pi_vs_j0": ll_pi - ll_j0_cond,
                "delta_pi_vs_r3": ll_pi - ll_r3_cond,
                "mc_se": mc_se,
                "ess": ess,
                "ll_pl_cond": ll_pl,
                "delta_pl_vs_j0": ll_pl - ll_j0_cond,
                "delta_pl_vs_r3": ll_pl - ll_r3_cond,
            }

        cherry_results.append({
            "cherry_idx": ci_idx,
            "stratum": stratum,
            "d_raw": float(d_raw),
            "T_scaled": T,
            "n_valid_sites": Lv,
            "n_diff_codons": n_diff_cod,
            "n_diff_aa": n_diff_aa,
            "ll_r3_cond": ll_r3_cond,
            "ll_j0_cond": ll_j0_cond,
            "gammas": gamma_stats,
        })
        if (ci_idx + 1) % 4 == 0 or (ci_idx + 1) == len(cherries):
            g1 = gamma_stats["1.00"]
            gh = gamma_stats["0.50"]
            print(
                f"  [{prefix.upper()} cherry {ci_idx+1:2d}/{len(cherries)} {stratum:7s} T={T:.3f} dAA={n_diff_aa:2d}] "
                f"PI d(0.5)={gh['delta_pi_vs_j0']:+.2f} ESS={gh['ess']:.1f} | "
                f"PI d(1.0)={g1['delta_pi_vs_j0']:+.2f} ESS={g1['ess']:.1f} | "
                f"PL d(1.0)={g1['delta_pl_vs_j0']:+.2f}",
                flush=True,
            )

    assert max_g0_err_all < 1e-12, f"gamma=0 identity error {max_g0_err_all}"

    # Aggregate across all and by stratum
    def agg(sub: List[dict]) -> dict:
        if not sub:
            return {"n_cherries": 0}
        tot_sites = sum(c["n_valid_sites"] for c in sub)
        tot_r3 = sum(c["ll_r3_cond"] for c in sub)
        tot_j0 = sum(c["ll_j0_cond"] for c in sub)
        out_g = {}
        for gam in gammas:
            gk = f"{gam:.2f}"
            tot_pi = sum(c["gammas"][gk]["ll_pi_cond"] for c in sub)
            tot_pl = sum(c["gammas"][gk]["ll_pl_cond"] for c in sub)
            ess_vals = [c["gammas"][gk]["ess"] for c in sub]
            se_tot = math.sqrt(sum(c["gammas"][gk]["mc_se"] ** 2 for c in sub))
            out_g[gk] = {
                "total_pi_cond_ll": tot_pi,
                "pi_cond_ll_per_site": tot_pi / tot_sites,
                "delta_pi_vs_j0": tot_pi - tot_j0,
                "delta_pi_vs_r3": tot_pi - tot_r3,
                "total_mc_se": se_tot,
                "median_ess": float(np.median(ess_vals)),
                "mean_ess": float(np.mean(ess_vals)),
                "min_ess": float(np.min(ess_vals)),
                "frac_ess_ge_10": float(np.mean(np.array(ess_vals) >= 10.0)),
                "total_pl_cond_ll": tot_pl,
                "delta_pl_vs_j0": tot_pl - tot_j0,
                "delta_pl_vs_r3": tot_pl - tot_r3,
            }
        return {
            "n_cherries": len(sub),
            "total_valid_sites": tot_sites,
            "total_diff_aa": sum(c["n_diff_aa"] for c in sub),
            "total_r3_cond_ll": tot_r3,
            "total_j0_cond_ll": tot_j0,
            "gammas": out_g,
        }

    summary = {
        "gene": prefix,
        "gene_id": meta["gene_id"],
        "L_core": L,
        "c_tree": c_tree,
        "n_bridges_per_cherry": n_bridges,
        "max_gamma0_err": max_g0_err_all,
        "all_cherries": agg(cherry_results),
        "by_stratum": {st: agg([c for c in cherry_results if c["stratum"] == st]) for st in ("shallow", "medium", "deep")},
        "per_cherry": cherry_results,
    }
    return summary, two_site_check


def main():
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    gen3, _, _, pi_cf3, pi_aa_cf3, Q_syn3, Q_nsyn3 = load_mg94_model(ASSETS / "hyphaeon_gen_mg94_site_best.pt", device)
    gen4, _, _, pi_cf4, _, Q_syn4, Q_nsyn4 = load_mg94_model(ASSETS / "hyphaeon_gen_mg94_best.pt", device)

    print("=== Running TPK1 & FOXP3 Exact CTMC Path-Integral Check ===", flush=True)
    tpk1_res, two_site = evaluate_gene_cherries_pi(
        "tpk1", gen3, gen4, pi_cf3, pi_aa_cf3, Q_syn3, Q_nsyn3, pi_cf4, Q_syn4, Q_nsyn4, device, n_bridges=64
    )
    foxp3_res, _ = evaluate_gene_cherries_pi(
        "foxp3", gen3, gen4, pi_cf3, pi_aa_cf3, Q_syn3, Q_nsyn3, pi_cf4, Q_syn4, Q_nsyn4, device, n_bridges=64
    )

    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "two_site_3721_verification": two_site,
        "tpk1": tpk1_res,
        "foxp3": foxp3_res,
    }
    out_path = DATA_ROOT / "exact_path_integral_check.json"
    dump_strict_json(out, out_path)
    print(f"\nSAVED {out_path} in {out['elapsed_sec']}s", flush=True)

    for gname in ("tpk1", "foxp3"):
        s = out[gname]["all_cherries"]
        print(f"\n=== {gname.upper()} (16 cherries, {s['total_valid_sites']} sites, {s['total_diff_aa']} AA diffs) ===")
        for gk, v in s["gammas"].items():
            print(
                f"  gamma={gk}: PI d_vs_J0={v['delta_pi_vs_j0']:+7.2f} (+-{v['total_mc_se']:.2f}) "
                f"d_vs_R3={v['delta_pi_vs_r3']:+7.2f} | med_ESS={v['median_ess']:5.1f} (min {v['min_ess']:4.1f}, >=10: {v['frac_ess_ge_10']*100:4.0f}%) | "
                f"PL d_vs_J0={v['delta_pl_vs_j0']:+7.2f}"
            )


if __name__ == "__main__":
    main()
