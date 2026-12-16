#!/usr/bin/env python3
"""Fit and evaluate the nested MG94 codon model ladder (Rungs 0, 1, 2a, 2b) on held-out TPK1."""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2, rankdata, spearmanr, wasserstein_distance

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from _paper_contracts import (  # noqa: E402
    auroc_score_strict,
    average_precision_tie_aware,
    dump_strict_json,
    sample_stratified_unique_tip_pairs,
)
from hyphaeon_gen.inference import parse_newick as _strict_parse_newick  # noqa: E402

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ORDER)}
SENSE_CODONS = [
    "TTT", "TTC", "TTA", "TTG", "TCT", "TCC", "TCA", "TCG", "TAT", "TAC", "TGT", "TGC", "TGG",
    "CTT", "CTC", "CTA", "CTG", "CCT", "CCC", "CCA", "CCG", "CAT", "CAC", "CAA", "CAG",
    "CGT", "CGC", "CGA", "CGG",
    "ATT", "ATC", "ATA", "ATG", "ACT", "ACC", "ACA", "ACG", "AAT", "AAC", "AAA", "AAG",
    "AGT", "AGC", "AGA", "AGG",
    "GTT", "GTC", "GTA", "GTG", "GCT", "GCC", "GCA", "GCG", "GAT", "GAC", "GAA", "GAG",
    "GGT", "GGC", "GGA", "GGG",
]
CODON_TO_AA = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TGT": "C", "TGC": "C", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
CODON_TO_AA_IDX = np.array([AA_TO_IDX[CODON_TO_AA[c]] for c in SENSE_CODONS], dtype=np.int64)
NUC_MAP = {"T": 0, "C": 1, "A": 2, "G": 3}

# Unordered nucleotide pairs: 0:TC, 1:TA, 2:TG, 3:CA, 4:CG, 5:AG (AG=1.0 ref)
NUC_PAIR_IDX = {
    (0, 1): 0, (1, 0): 0,
    (0, 2): 1, (2, 0): 1,
    (0, 3): 2, (3, 0): 2,
    (1, 2): 3, (2, 1): 3,
    (1, 3): 4, (3, 1): 4,
    (2, 3): 5, (3, 2): 5,
}

# Grantham (1974) physico-chemical distance helpers (composition c, polarity p, volume v)
GRANTHAM_CPV = {
    "A": (0.00, 8.1, 31), "C": (2.75, 5.5, 55), "D": (1.38, 13.0, 54), "E": (0.92, 12.3, 83),
    "F": (0.00, 5.2, 132), "G": (0.74, 9.0, 3), "H": (0.58, 10.4, 96), "I": (0.00, 5.2, 111),
    "K": (0.33, 11.3, 119), "L": (0.00, 4.9, 111), "M": (0.00, 5.7, 105), "N": (1.33, 11.6, 56),
    "P": (0.39, 8.0, 32.5), "Q": (0.89, 10.5, 85), "R": (0.65, 10.5, 124), "S": (1.42, 9.2, 32),
    "T": (0.71, 8.6, 61), "V": (0.00, 5.9, 84), "W": (0.13, 5.4, 170), "Y": (0.20, 6.2, 136),
}
GRANTHAM_MAT = np.zeros((20, 20), dtype=np.float64)
for _i, _a in enumerate(AA_ORDER):
    _ca, _pa, _va = GRANTHAM_CPV[_a]
    for _j, _b in enumerate(AA_ORDER):
        if _i == _j:
            continue
        _cb, _pb, _vb = GRANTHAM_CPV[_b]
        GRANTHAM_MAT[_i, _j] = math.sqrt(1.833 * (_ca - _cb) ** 2 + 0.1018 * (_pa - _pb) ** 2 + 0.000399 * (_va - _vb) ** 2)


def build_codon_topology():
    sn_mask = np.zeros((61, 61), dtype=bool)
    syn_mask = np.zeros((61, 61), dtype=bool)
    nsyn_mask = np.zeros((61, 61), dtype=bool)
    tgt_pos = np.zeros((61, 61), dtype=np.int64)
    tgt_nuc = np.zeros((61, 61), dtype=np.int64)
    pair_idx = np.zeros((61, 61), dtype=np.int64)
    for i, ci in enumerate(SENSE_CODONS):
        for j, cj in enumerate(SENSE_CODONS):
            diffs = [k for k in range(3) if ci[k] != cj[k]]
            if len(diffs) == 1:
                k = diffs[0]
                ni, nj = NUC_MAP[ci[k]], NUC_MAP[cj[k]]
                sn_mask[i, j] = True
                tgt_pos[i, j] = k
                tgt_nuc[i, j] = nj
                pair_idx[i, j] = NUC_PAIR_IDX[(ni, nj)]
                if CODON_TO_AA_IDX[i] == CODON_TO_AA_IDX[j]:
                    syn_mask[i, j] = True
                else:
                    nsyn_mask[i, j] = True
    return sn_mask, syn_mask, nsyn_mask, tgt_pos, tgt_nuc, pair_idx


SN_MASK, SYN_MASK, NSYN_MASK, TGT_POS, TGT_NUC, PAIR_IDX = build_codon_topology()


def estimate_cf3x4(enc_codons: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.zeros((3, 4), dtype=np.float64) + 1e-3
    valid = enc_codons[enc_codons < 61]
    for c_idx in valid.tolist():
        c_str = SENSE_CODONS[c_idx]
        for k in range(3):
            counts[k, NUC_MAP[c_str[k]]] += 1.0
    pi_pos = counts / counts.sum(axis=1, keepdims=True)
    pi_cf = np.array(
        [pi_pos[0, NUC_MAP[c[0]]] * pi_pos[1, NUC_MAP[c[1]]] * pi_pos[2, NUC_MAP[c[2]]] for c in SENSE_CODONS],
        dtype=np.float64,
    )
    pi_cf /= pi_cf.sum()
    pi_aa = np.bincount(CODON_TO_AA_IDX, weights=pi_cf, minlength=20)
    return pi_pos, pi_cf, pi_aa


def hb_phi_np(delta: np.ndarray) -> np.ndarray:
    d = np.asarray(delta, dtype=np.float64)
    small = np.abs(d) < 1e-4
    pos = d >= 1e-4
    d_pos = np.where(pos, d, 1.0)
    d_neg = np.where(~small & ~pos, d, -1.0)
    taylor = 1.0 + 0.5 * d + (d * d) / 12.0 - (d ** 4) / 720.0
    val_pos = d_pos / (-np.expm1(-d_pos))
    val_neg = (-d_neg) * np.exp(d_neg) / (-np.expm1(d_neg))
    return np.where(small, taylor, np.where(pos, val_pos, val_neg))


def make_mutation_base(theta5: np.ndarray, pi_pos: np.ndarray, pi_cf: np.ndarray) -> np.ndarray:
    """Build baseline MG94+GTRxCF3x4 single-nucleotide rate matrix normalized to 3.0 neutral subst/codon."""
    theta6 = np.append(theta5, 1.0)
    Q_mut = np.zeros((61, 61), dtype=np.float64)
    ii, jj = np.nonzero(SN_MASK)
    Q_mut[ii, jj] = theta6[PAIR_IDX[ii, jj]] * pi_pos[TGT_POS[ii, jj], TGT_NUC[ii, jj]]
    mean_rate = float(np.sum(pi_cf * Q_mut.sum(axis=1)))
    Q_mut *= 3.0 / max(mean_rate, 1e-12)
    return Q_mut


def build_site_codon_ctmc(
    Q_mut: np.ndarray,
    pi_cf: np.ndarray,
    pi_aa_cf: np.ndarray,
    f_esm_site: np.ndarray,
    beta_0: float,
    alpha: float,
    omega_e: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact reversible [61, 61] codon generator Q and stationary distribution pi."""
    if abs(beta_0) > 1e-12:
        w_aa = beta_0 * (f_esm_site - np.log(np.maximum(pi_aa_cf, 1e-12)))
        w_c = w_aa[CODON_TO_AA_IDX]
        w_c = w_c - np.max(w_c)
        pi_site = pi_cf * np.exp(w_c)
        pi_site /= pi_site.sum()
        delta_c = w_c[None, :] - w_c[:, None]
        phi_mat = hb_phi_np(delta_c)
    else:
        pi_site = pi_cf.copy()
        phi_mat = np.ones((61, 61), dtype=np.float64)

    Q = np.zeros((61, 61), dtype=np.float64)
    Q[SYN_MASK] = alpha * Q_mut[SYN_MASK]
    Q[NSYN_MASK] = alpha * omega_e * Q_mut[NSYN_MASK] * phi_mat[NSYN_MASK]
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q, pi_site


def verify_codon_invariants(Q: np.ndarray, pi: np.ndarray):
    row_err = float(np.max(np.abs(Q.sum(axis=1))))
    flux = pi[:, None] * Q
    db_err = float(np.max(np.abs(flux - flux.T)))
    assert row_err < 1e-10, f"Row sum err {row_err}"
    assert db_err < 1e-10, f"Detailed balance err {db_err}"


class TreeNode:
    __slots__ = ("nid", "name", "length", "children")

    def __init__(self, nid: int, name: str = "", length: float = 0.0):
        self.nid = nid
        self.name = name
        self.length = length
        self.children: List["TreeNode"] = []


def parse_newick(newick: str, *, require_branch_lengths: bool = True) -> Tuple[TreeNode, List[TreeNode]]:
    """Parse Newick string strictly and iteratively using `hyphaeon_gen.inference.parse_newick` (P03/C09)."""
    strict_root = _strict_parse_newick(newick, require_branch_lengths=require_branch_lengths)

    # Convert iteratively into nid-indexed TreeNode objects and postorder list without recursion
    pre_nodes = []
    stack = [(strict_root, None)]
    converted: List[TreeNode] = []
    parent_idx: List[Optional[int]] = []
    while stack:
        src, p_idx = stack.pop()
        my_idx = len(converted)
        nd = TreeNode(my_idx, name=src.name, length=max(0.0, float(src.length)))
        converted.append(nd)
        parent_idx.append(p_idx)
        pre_nodes.append(my_idx)
        for ch in reversed(src.children):
            stack.append((ch, my_idx))

    for idx_n in range(1, len(converted)):
        p_i = parent_idx[idx_n]
        if p_i is not None:
            converted[p_i].children.append(converted[idx_n])

    postorder = [converted[i] for i in reversed(pre_nodes)]
    return converted[0], postorder


def compute_site_eigh(Q_batch: np.ndarray, pi_batch: np.ndarray):
    """Eigendecompose reversible [S, 61, 61] generators once."""
    sq_pi = np.sqrt(np.maximum(pi_batch, 1e-30))
    inv_sq = 1.0 / sq_pi
    A = sq_pi[:, :, None] * Q_batch * inv_sq[:, None, :]
    A = 0.5 * (A + np.swapaxes(A, 1, 2))
    evals, evecs = np.linalg.eigh(A)
    evals = np.minimum(evals, 0.0)
    left = evecs * inv_sq[:, :, None]   # [S, 61, 61]
    right = evecs * sq_pi[:, :, None]   # [S, 61, 61]
    return evals, left, right


def branch_prob_from_eigh(evals: np.ndarray, left: np.ndarray, right: np.ndarray, t: float) -> np.ndarray:
    """Compute exact P(t) [S, 61, 61] from cached eigendecomposition."""
    exp_d = np.exp(evals * t)
    P = np.einsum("sik,sk,sjk->sij", left, exp_d, right)
    P = np.maximum(P, 1e-15)
    P /= P.sum(axis=-1, keepdims=True)
    return P


def compute_branch_probs_batch(Q_batch: np.ndarray, pi_batch: np.ndarray, branch_lengths: np.ndarray) -> np.ndarray:
    """Exact matrix exponential for reversible [S, 61, 61] generators across B branches -> [S, B, 61, 61]."""
    evals, left, right = compute_site_eigh(Q_batch, pi_batch)
    exp_d = np.exp(evals[:, None, :] * branch_lengths[None, :, None])
    P = np.einsum("sik,sbk,sjk->sbij", left, exp_d, right)
    P = np.maximum(P, 1e-15)
    P /= P.sum(axis=-1, keepdims=True)
    return P


def prepare_tree_arrays(postorder: List[TreeNode], enc_taxa: List[str], enc_codons: np.ndarray):
    name_to_idx = {nm: idx for idx, nm in enumerate(enc_taxa)}
    L = enc_codons.shape[0]
    edges: List[Tuple[int, float]] = []
    leaf_lik = {}
    children_map: Dict[int, List[Tuple[int, int]]] = {}
    for nd in postorder:
        children_map[nd.nid] = []
        for ch in nd.children:
            eid = len(edges)
            edges.append((ch.nid, ch.length))
            children_map[nd.nid].append((ch.nid, eid))
        if not nd.children:
            t_idx = name_to_idx[nd.name]
            mat = np.zeros((L, 61), dtype=np.float64)
            col = enc_codons[:, t_idx]
            valid = col < 61
            mat[valid, col[valid]] = 1.0
            mat[~valid, :] = 1.0
            leaf_lik[nd.nid] = mat
    branch_lengths = np.array([bl for _, bl in edges], dtype=np.float64)
    return postorder, leaf_lik, children_map, branch_lengths


def felsenstein_site_lls(
    Q_batch: np.ndarray,
    pi_batch: np.ndarray,
    c_tree: float,
    postorder: List[TreeNode],
    leaf_lik: Dict[int, np.ndarray],
    children_map: Dict[int, List[Tuple[int, int]]],
    branch_lengths: np.ndarray,
    site_slice: slice = None,
) -> np.ndarray:
    """Exact BLAS-vectorized Felsenstein pruning log-likelihood per site."""
    evals, left, right = compute_site_eigh(Q_batch, pi_batch)
    n_sites = leaf_lik[next(iter(leaf_lik))].shape[0] if site_slice is None else len(range(*site_slice.indices(leaf_lik[next(iter(leaf_lik))].shape[0])))
    liks: Dict[int, np.ndarray] = {}
    log_scales = np.zeros(n_sites, dtype=np.float64)

    if Q_batch.shape[0] == 1:
        exp_d = np.exp(evals[0, None, :] * (c_tree * branch_lengths[:, None]))  # [B, 61]
        P_all = (left[0][None, :, :] * exp_d[:, None, :]) @ right[0].T         # [B, 61, 61]
        P_all = np.maximum(P_all, 1e-15)
        P_all /= P_all.sum(axis=-1, keepdims=True)
        for nd in postorder:
            if not nd.children:
                ll = leaf_lik[nd.nid]
                liks[nd.nid] = ll[site_slice] if site_slice is not None else ll
            else:
                acc = np.ones((n_sites, 61), dtype=np.float64)
                for ch_id, eid in children_map[nd.nid]:
                    msg = liks[ch_id] @ P_all[eid].T
                    acc *= msg
                    del liks[ch_id]
                mx = np.maximum(np.max(acc, axis=1, keepdims=True), 1e-300)
                acc /= mx
                log_scales += np.log(mx[:, 0])
                liks[nd.nid] = acc
        root_sum = np.sum(pi_batch[0][None, :] * liks[postorder[-1].nid], axis=1)
        return log_scales + np.log(np.maximum(root_sum, 1e-300))

    right_t = np.swapaxes(right, 1, 2)
    for nd in postorder:
        if not nd.children:
            ll = leaf_lik[nd.nid]
            liks[nd.nid] = ll[site_slice] if site_slice is not None else ll
        else:
            acc = np.ones((n_sites, 61), dtype=np.float64)
            for ch_id, eid in children_map[nd.nid]:
                exp_d = np.exp(evals * (c_tree * branch_lengths[eid]))
                Pb = (left * exp_d[:, None, :]) @ right_t
                Pb = np.maximum(Pb, 1e-15)
                Pb /= Pb.sum(axis=-1, keepdims=True)
                msg = np.matmul(Pb, liks[ch_id][..., None])[..., 0]
                acc *= msg
                del liks[ch_id]
            mx = np.maximum(np.max(acc, axis=1, keepdims=True), 1e-300)
            acc /= mx
            log_scales += np.log(mx[:, 0])
            liks[nd.nid] = acc
    root_sum = np.sum(pi_batch * liks[postorder[-1].nid], axis=1)
    return log_scales + np.log(np.maximum(root_sum, 1e-300))


def sample_codon_cherries(enc_codons: np.ndarray, dist_mat: np.ndarray, n_cherries: int = 16):
    """Deterministically sample unique distance-stratified tip pairs without duplication (R02/S02)."""
    if n_cherries <= 0:
        return []
    if n_cherries == 16:
        strata = ((0.0, 0.15, 5), (0.15, 0.35, 6), (0.35, float("inf"), 5))
    else:
        q1 = max(1, n_cherries // 3)
        q3 = max(1, n_cherries // 3)
        q2 = max(1, n_cherries - q1 - q3)
        strata = ((0.0, 0.15, q1), (0.15, 0.35, q2), (0.35, float("inf"), q3))
    picked, _ = sample_stratified_unique_tip_pairs(enc_codons, dist_mat, strata=strata)
    return picked


def cherry_codon_decomposition(Q_batch: np.ndarray, pi_batch: np.ndarray, c_tree: float, enc_codons: np.ndarray, dist_mat: np.ndarray) -> dict:
    cherries, sel_meta = sample_stratified_unique_tip_pairs(enc_codons, dist_mat)
    if not cherries:
        return {
            "selection_rule": sel_meta["selection_rule"],
            "direction_protocol": "single_directed_ti_to_tj",
            "n_unique_taxon_pairs": 0,
            "n_site_pair_obs": 0,
            "n_pairs": 0,
            "joint_ll_per_codon": None,
            "stationary_ll_per_codon": None,
            "cond_ll_per_codon": None,
            "var_codon_cond_ll": None,
            "n_var_codon_pairs": 0,
            "var_aa_cond_ll": None,
            "n_var_aa_pairs": 0,
        }
    ts = np.array([c_tree * p[0] for p in cherries], dtype=np.float64)
    P_all = compute_branch_probs_batch(Q_batch, pi_batch, ts)  # [L, M, 61, 61]
    joint, stat, cond = [], [], []
    var_cod_cond, var_aa_cond = [], []
    for m, (_, ti, tj) in enumerate(cherries):
        cx = enc_codons[:, ti]
        cy = enc_codons[:, tj]
        valid = (cx < 61) & (cy < 61)
        idx = np.nonzero(valid)[0]
        lpi = np.log(np.maximum(pi_batch[idx, cx[idx]], 1e-12))
        ltr = np.log(np.maximum(P_all[idx, m, cx[idx], cy[idx]], 1e-12))
        joint.extend((lpi + ltr).tolist())
        stat.extend(lpi.tolist())
        cond.extend(ltr.tolist())
        dc = cx[idx] != cy[idx]
        if np.any(dc):
            var_cod_cond.extend(ltr[dc].tolist())
        da = CODON_TO_AA_IDX[cx[idx]] != CODON_TO_AA_IDX[cy[idx]]
        if np.any(da):
            var_aa_cond.extend(ltr[da].tolist())
    return {
        "selection_rule": sel_meta["selection_rule"],
        "direction_protocol": "single_directed_ti_to_tj",
        "n_unique_taxon_pairs": len(cherries),
        "n_site_pair_obs": len(joint),
        "n_pairs": len(joint),
        "joint_ll_per_codon": float(np.mean(joint)) if joint else None,
        "stationary_ll_per_codon": float(np.mean(stat)) if stat else None,
        "cond_ll_per_codon": float(np.mean(cond)) if cond else None,
        "var_codon_cond_ll": float(np.mean(var_cod_cond)) if var_cod_cond else None,
        "n_var_codon_pairs": len(var_cod_cond),
        "var_aa_cond_ll": float(np.mean(var_aa_cond)) if var_aa_cond else None,
        "n_var_aa_pairs": len(var_aa_cond),
    }


def simulate_branch_codon_gillespie(c_init: np.ndarray, t_branch: float, Q_batch: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, int, int]:
    L = len(c_init)
    c = c_init.copy()
    n_syn, n_nsyn = 0, 0
    if t_branch <= 1e-9:
        return c, n_syn, n_nsyn
    diag_rates = np.array([-Q_batch[i, c[i], c[i]] for i in range(L)], dtype=np.float64)
    R_tot = float(diag_rates.sum())
    t_cur = 0.0
    while R_tot > 1e-12:
        dt = float(rng.exponential(1.0 / R_tot))
        if t_cur + dt > t_branch:
            break
        t_cur += dt
        i = int(rng.choice(L, p=diag_rates / R_tot))
        r_i = np.maximum(Q_batch[i, c[i]], 0.0).copy()
        r_i[c[i]] = 0.0
        s_i = float(r_i.sum())
        if s_i <= 0.0:
            continue
        c_new = int(rng.choice(61, p=r_i / s_i))
        if CODON_TO_AA_IDX[c_new] == CODON_TO_AA_IDX[c[i]]:
            n_syn += 1
        else:
            n_nsyn += 1
        c[i] = c_new
        diag_rates[i] = -Q_batch[i, c_new, c_new]
        R_tot = float(diag_rates.sum())
    return c, n_syn, n_nsyn


def evaluate_codon_simulation(root: TreeNode, enc_taxa: List[str], true_codons: np.ndarray, c_tree: float, Q_batch: np.ndarray, n_reps: int = 5) -> dict:
    true_cod = true_codons.T  # [64, L]
    true_aas = np.where(true_cod < 61, CODON_TO_AA_IDX[np.minimum(true_cod, 60)], 20)
    L = true_codons.shape[0]
    root_cod = np.where(true_cod[0] < 61, true_cod[0], 0)
    root_aa = CODON_TO_AA_IDX[root_cod]

    def aa_stats(aa_mat: np.ndarray):
        eps = 1e-4
        neffs = []
        divs = []
        granthams = []
        for i in range(L):
            col = aa_mat[:, i]
            col = col[col < 20]
            if len(col) < 2:
                continue
            cnt = np.bincount(col, minlength=20).astype(np.float64)
            p = cnt / cnt.sum()
            nz = p[p > 0]
            neffs.append(float(np.exp(-np.sum(nz * np.log(nz)))))
            m = len(col)
            divs.append(float(1.0 - np.sum(cnt * (cnt - 1)) / (m * (m - 1))))
            dcol = col[col != root_aa[i]]
            if len(dcol) > 0:
                granthams.append(float(np.mean(GRANTHAM_MAT[root_aa[i], dcol])))
        valid_m = aa_mat < 20
        id_hg = float(np.mean((aa_mat == root_aa[None, :])[valid_m]))
        return id_hg, float(np.mean(divs)), np.array(neffs), float(np.mean(granthams)) if granthams else 0.0

    def cod_div(cod_mat: np.ndarray) -> float:
        divs = []
        for i in range(L):
            col = cod_mat[:, i]
            col = col[col < 61]
            if len(col) < 2:
                continue
            cnt = np.bincount(col, minlength=61).astype(np.float64)
            m = len(col)
            divs.append(float(1.0 - np.sum(cnt * (cnt - 1)) / (m * (m - 1))))
        return float(np.mean(divs))

    true_id, true_aa_div, true_neff, true_gran = aa_stats(true_aas)
    true_cod_div = cod_div(true_cod)

    jsds, neff_w1s, ids, aa_divs, cod_divs, grans, ns_ratios = [], [], [], [], [], [], []
    eps = 1e-4
    for rep in range(n_reps):
        rng = np.random.default_rng(7700 + rep)
        leaves: Dict[str, np.ndarray] = {}
        syn_tot, nsyn_tot = [0], [0]

        def dfs_sim(nd: TreeNode, c_anc: np.ndarray):
            if not nd.children:
                leaves[nd.name] = c_anc
                return
            for ch in nd.children:
                c_ch, ns, nns = simulate_branch_codon_gillespie(c_anc, c_tree * ch.length, Q_batch, rng)
                syn_tot[0] += ns
                nsyn_tot[0] += nns
                dfs_sim(ch, c_ch)

        dfs_sim(root, root_cod)
        sim_cod = np.stack([leaves[t] for t in enc_taxa], axis=0)
        sim_aa = CODON_TO_AA_IDX[sim_cod]
        s_id, s_aadiv, s_neff, s_gran = aa_stats(sim_aa)
        jsd_list = []
        for i in range(L):
            tc = true_aas[:, i]
            tc = tc[tc < 20]
            pt = np.bincount(tc, minlength=20).astype(np.float64) + eps
            pt /= pt.sum()
            ps = np.bincount(sim_aa[:, i], minlength=20).astype(np.float64) + eps
            ps /= ps.sum()
            m = 0.5 * (pt + ps)
            jsd_list.append(float(0.5 * np.sum(pt * np.log(pt / m)) + 0.5 * np.sum(ps * np.log(ps / m))))
        jsds.append(float(np.mean(jsd_list)))
        neff_w1s.append(float(wasserstein_distance(true_neff, s_neff)))
        ids.append(s_id)
        aa_divs.append(s_aadiv)
        cod_divs.append(cod_div(sim_cod))
        grans.append(s_gran)
        ns_ratios.append(float(nsyn_tot[0] / max(syn_tot[0], 1)))

    return {
        "true_ref": {
            "id_to_hg38": true_id,
            "mean_pairwise_aa_div": true_aa_div,
            "mean_pairwise_codon_div": true_cod_div,
            "mean_neff": float(np.mean(true_neff)),
            "mean_grantham_from_hg38": true_gran,
        },
        "mean_site_jsd": float(np.mean(jsds)),
        "neff_wasserstein": float(np.mean(neff_w1s)),
        "mean_id_to_hg38": float(np.mean(ids)),
        "mean_pairwise_aa_div": float(np.mean(aa_divs)),
        "mean_pairwise_codon_div": float(np.mean(cod_divs)),
        "mean_grantham_from_hg38": float(np.mean(grans)),
        "sim_nsyn_to_syn_changes_ratio": float(np.mean(ns_ratios)),
    }


def auroc_score(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    return auroc_score_strict(y_true, y_score)


def auprc_score(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    return average_precision_tie_aware(y_true, y_score)


def score_variants(u_aa: np.ndarray, enc_codons: np.ndarray, clinvar_rows: list, pg_rows: list) -> dict:
    x0_aa = CODON_TO_AA_IDX[np.where(enc_codons[:, 0] < 61, enc_codons[:, 0], 0)]
    y_cv = np.array([r["label"] for r in clinvar_rows], dtype=np.int32)
    s_cv = np.array([-(u_aa[r["core_idx"], r["alt_idx"]] - u_aa[r["core_idx"], x0_aa[r["core_idx"]]]) for r in clinvar_rows], dtype=np.float64)
    am_sub = [(r["label"], r["am_score"], sc) for r, sc in zip(clinvar_rows, s_cv) if r["am_score"] is not None]
    y_pg = np.array([r["dms_score"] for r in pg_rows], dtype=np.float64)
    s_pg = np.array([u_aa[r["core_idx"], r["alt_idx"]] - u_aa[r["core_idx"], x0_aa[r["core_idx"]]] for r in pg_rows], dtype=np.float64)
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


def main():
    default_dir = str(Path(__file__).resolve().parent.parent / "data" / "tpk1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--gene-dir", type=str, default=default_dir)
    parser.add_argument("--prefix", type=str, default="tpk1")
    args = parser.parse_args()

    t0 = time.time()
    data_dir = Path(args.gene_dir)
    npz = np.load(data_dir / f"{args.prefix}_bundle.npz")
    with open(data_dir / f"{args.prefix}_meta.json") as f:
        meta = json.load(f)

    enc_codons = npz["enc_codons"].astype(np.int64)
    f_esm = npz["f_esm"].astype(np.float64)
    dist_mat = npz["dist_mat"].astype(np.float64)
    L = enc_codons.shape[0]
    pi_pos, pi_cf, pi_aa_cf = estimate_cf3x4(enc_codons)
    root, postorder = parse_newick(meta["enc_newick"])
    _, leaf_lik, children_map, branch_lengths = prepare_tree_arrays(postorder, meta["enc_taxa"], enc_codons)

    # Compute ESM-2 effective amino-acid entropy per site
    p_esm = np.exp(f_esm)
    p_esm /= p_esm.sum(axis=1, keepdims=True)
    esm_neff = np.exp(-np.sum(p_esm * np.log(np.maximum(p_esm, 1e-12)), axis=1))

    # --- RUNG 0: MG94 + GTRxCF3x4 Homogeneous ---
    def r0_nll(params):
        theta5 = np.exp(params[:5])
        c_tree = math.exp(params[5])
        omega = math.exp(params[6])
        Q_mut = make_mutation_base(theta5, pi_pos, pi_cf)
        Q0, pi0 = build_site_codon_ctmc(Q_mut, pi_cf, pi_aa_cf, f_esm[0], 0.0, 1.0, omega)
        lls = felsenstein_site_lls(Q0[None, :, :], pi0[None, :], c_tree, postorder, leaf_lik, children_map, branch_lengths)
        return -float(lls.sum())

    res0 = minimize(r0_nll, np.array([math.log(0.3), math.log(0.25), math.log(0.25), math.log(0.25), math.log(0.3), 0.0, math.log(0.2)]), method="BFGS")
    theta5_0 = np.exp(res0.x[:5])
    c_tree_0 = math.exp(res0.x[5])
    omega_0 = math.exp(res0.x[6])
    Q_mut_0 = make_mutation_base(theta5_0, pi_pos, pi_cf)
    Q0, pi0 = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[0], 0.0, 1.0, omega_0)
    verify_codon_invariants(Q0, pi0)
    Q0_b = np.repeat(Q0[None, :, :], L, axis=0)
    pi0_b = np.repeat(pi0[None, :], L, axis=0)
    lls0 = felsenstein_site_lls(Q0_b, pi0_b, c_tree_0, postorder, leaf_lik, children_map, branch_lengths)
    print(f"[Rung 0 MG94] ll={lls0.sum():.3f} ({lls0.mean():.4f}/site) | c_tree={c_tree_0:.3f} omega={omega_0:.4f} | {time.time()-t0:.1f}s", flush=True)

    # --- RUNG 1: MG94 + FEL (per-site alpha_i, beta_i) ---
    alphas1 = np.ones(L)
    betas1 = np.full(L, omega_0)
    pvals1 = np.ones(L)
    lls1 = np.zeros(L)
    for i in range(L):
        sl = slice(i, i + 1)
        def nll_null_i(p_arr):
            r = math.exp(p_arr[0])
            Qi, pii = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[i], 0.0, r, 1.0)
            return -float(felsenstein_site_lls(Qi[None], pii[None], c_tree_0, postorder, leaf_lik, children_map, branch_lengths, sl)[0])
        rn = minimize(nll_null_i, [0.0], method="Nelder-Mead", options={"maxiter": 40, "xatol": 1e-3, "fatol": 1e-3})
        ll_null = -float(rn.fun)

        def nll_alt_i(p_arr):
            a = math.exp(np.clip(p_arr[0], -8, 4))
            om = math.exp(np.clip(p_arr[1], -8, 4))
            Qi, pii = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[i], 0.0, a, om)
            return -float(felsenstein_site_lls(Qi[None], pii[None], c_tree_0, postorder, leaf_lik, children_map, branch_lengths, sl)[0])
        ra = minimize(nll_alt_i, [rn.x[0], math.log(max(omega_0, 0.05))], method="Nelder-Mead", options={"maxiter": 65, "xatol": 1e-3, "fatol": 1e-3})
        ll_alt = -float(ra.fun)
        alphas1[i] = math.exp(np.clip(ra.x[0], -8, 4))
        om_hat = math.exp(np.clip(ra.x[1], -8, 4))
        betas1[i] = alphas1[i] * om_hat
        lls1[i] = ll_alt
        lrt = max(0.0, 2.0 * (ll_alt - ll_null))
        pvals1[i] = float(chi2.sf(lrt, 1))
        if (i + 1) % 60 == 0:
            print(f"  [Rung 1 FEL] {i+1}/{L} sites ({time.time()-t0:.1f}s)", flush=True)
    Q1_b = np.zeros((L, 61, 61))
    pi1_b = np.zeros((L, 61))
    for i in range(L):
        Q1_b[i], pi1_b[i] = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[i], 0.0, alphas1[i], betas1[i] / max(alphas1[i], 1e-8))
    omegas1 = betas1 / np.maximum(alphas1, 1e-8)
    print(f"[Rung 1 MG94+FEL] ll={lls1.sum():.3f} ({lls1.mean():.4f}/site) | med_omega={np.median(omegas1):.4f} | purif(p<0.05)={int(np.sum((pvals1<0.05)&(omegas1<1)))} div={int(np.sum((pvals1<0.05)&(omegas1>1)))} | {time.time()-t0:.1f}s", flush=True)

    # --- RUNG 2a: MG94 + Frozen ESM-2 (Tier 1 Halpern-Bruno, +1 param beta_0) ---
    def r2a_nll(params):
        beta_0 = max(0.0, params[0])
        c_tree = math.exp(params[1])
        omega_e = math.exp(params[2])
        Qb = np.zeros((L, 61, 61))
        pib = np.zeros((L, 61))
        for i in range(L):
            Qb[i], pib[i] = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[i], beta_0, 1.0, omega_e)
        return -float(felsenstein_site_lls(Qb, pib, c_tree, postorder, leaf_lik, children_map, branch_lengths).sum())

    res2a = minimize(r2a_nll, np.array([0.8, math.log(c_tree_0), math.log(max(omega_0, 0.2))]), method="Nelder-Mead", options={"maxiter": 80})
    beta_2a = max(0.0, float(res2a.x[0]))
    c_tree_2a = math.exp(float(res2a.x[1]))
    omega_e_2a = math.exp(float(res2a.x[2]))
    Q2a_b = np.zeros((L, 61, 61))
    pi2a_b = np.zeros((L, 61))
    for i in range(L):
        Q2a_b[i], pi2a_b[i] = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[i], beta_2a, 1.0, omega_e_2a)
    verify_codon_invariants(Q2a_b[0], pi2a_b[0])
    lls2a = felsenstein_site_lls(Q2a_b, pi2a_b, c_tree_2a, postorder, leaf_lik, children_map, branch_lengths)
    print(f"[Rung 2a MG94+ESM2] ll={lls2a.sum():.3f} ({lls2a.mean():.4f}/site) | beta_0={beta_2a:.4f} c_tree={c_tree_2a:.3f} omega_e={omega_e_2a:.4f} | {time.time()-t0:.1f}s", flush=True)

    # --- RUNG 2b: MG94 + Frozen ESM-2 + Excess FEL (alpha_i, omega_e,i) ---
    alphas2b = np.ones(L)
    omega_es2b = np.full(L, omega_e_2a)
    pvals2b = np.ones(L)
    lls2b = np.zeros(L)
    for i in range(L):
        sl = slice(i, i + 1)
        def nll_null2b(p_arr):
            a = math.exp(np.clip(p_arr[0], -8, 4))
            Qi, pii = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[i], beta_2a, a, 1.0)
            return -float(felsenstein_site_lls(Qi[None], pii[None], c_tree_2a, postorder, leaf_lik, children_map, branch_lengths, sl)[0])
        rn = minimize(nll_null2b, [0.0], method="Nelder-Mead", options={"maxiter": 40, "xatol": 1e-3, "fatol": 1e-3})
        ll_null = -float(rn.fun)

        def nll_alt2b(p_arr):
            a = math.exp(np.clip(p_arr[0], -8, 4))
            ome = math.exp(np.clip(p_arr[1], -8, 4))
            Qi, pii = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[i], beta_2a, a, ome)
            return -float(felsenstein_site_lls(Qi[None], pii[None], c_tree_2a, postorder, leaf_lik, children_map, branch_lengths, sl)[0])
        ra = minimize(nll_alt2b, [rn.x[0], math.log(max(omega_e_2a, 0.2))], method="Nelder-Mead", options={"maxiter": 65, "xatol": 1e-3, "fatol": 1e-3})
        ll_alt = -float(ra.fun)
        alphas2b[i] = math.exp(np.clip(ra.x[0], -8, 4))
        omega_es2b[i] = math.exp(np.clip(ra.x[1], -8, 4))
        lls2b[i] = ll_alt
        pvals2b[i] = float(chi2.sf(max(0.0, 2.0 * (ll_alt - ll_null)), 1))
        if (i + 1) % 60 == 0:
            print(f"  [Rung 2b ExcessFEL] {i+1}/{L} sites ({time.time()-t0:.1f}s)", flush=True)
    Q2b_b = np.zeros((L, 61, 61))
    pi2b_b = np.zeros((L, 61))
    for i in range(L):
        Q2b_b[i], pi2b_b[i] = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[i], beta_2a, alphas2b[i], omega_es2b[i])
    print(f"[Rung 2b MG94+ESM2+ExcessFEL] ll={lls2b.sum():.3f} ({lls2b.mean():.4f}/site) | med_omega_e={np.median(omega_es2b):.4f} | excess_purif={int(np.sum((pvals2b<0.05)&(omega_es2b<1)))} excess_div={int(np.sum((pvals2b<0.05)&(omega_es2b>1)))} | {time.time()-t0:.1f}s", flush=True)

    # Compile full multi-metric evaluation across Rungs 0, 1, 2a, 2b
    rungs = [
        ("Rung0_MG94", 7, c_tree_0, Q0_b, pi0_b, lls0, np.zeros((L, 20)), omegas1 * 0 + omega_0, pvals1 * 0 + 1.0),
        ("Rung1_MG94_FEL", 7 + 2 * L, c_tree_0, Q1_b, pi1_b, lls1, np.zeros((L, 20)), omegas1, pvals1),
        ("Rung2a_MG94_ESM2", 8, c_tree_2a, Q2a_b, pi2a_b, lls2a, beta_2a * f_esm, np.full(L, omega_e_2a), pvals1 * 0 + 1.0),
        ("Rung2b_MG94_ESM2_ExcessFEL", 8 + 2 * L, c_tree_2a, Q2b_b, pi2b_b, lls2b, beta_2a * f_esm, omega_es2b, pvals2b),
    ]
    out = {"gene_id": meta["gene_id"], "L_core": L, "elapsed_sec": round(time.time() - t0, 1), "rungs": {}, "esm2_zeroshot": score_variants(f_esm, enc_codons, meta["clinvar"], meta["proteingym"])}
    dist_mat = npz["dist_mat"].astype(np.float64)
    for name, k_par, ct, Qb, pib, site_ll, u_aa, om_vec, pv_vec in rungs:
        tot_ll = float(site_ll.sum())
        n_obs = L * 64
        aic = 2 * k_par - 2 * tot_ll
        bic = k_par * math.log(n_obs) - 2 * tot_ll
        cherry = cherry_codon_decomposition(Qb, pib, ct, enc_codons, dist_mat)
        sim = evaluate_codon_simulation(root, meta["enc_taxa"], enc_codons, ct, Qb, n_reps=5)
        var_sc = score_variants(u_aa, enc_codons, meta["clinvar"], meta["proteingym"])
        out["rungs"][name] = {
            "n_params": k_par,
            "tree_total_ll": tot_ll,
            "tree_ll_per_codon": float(site_ll.mean()),
            "aic": aic,
            "bic": bic,
            "cherry_decomp": cherry,
            "simulation_64taxa": sim,
            "biology": {
                "median_omega": float(np.median(om_vec)),
                "iqr_omega": [float(np.percentile(om_vec, 25)), float(np.percentile(om_vec, 75))],
                "n_sig_purifying_p05": int(np.sum((pv_vec < 0.05) & (om_vec < 1.0))),
                "n_sig_diversifying_p05": int(np.sum((pv_vec < 0.05) & (om_vec > 1.0))),
                "spearman_omega_vs_esm_neff": float(spearmanr(om_vec, esm_neff).statistic) if np.std(om_vec) > 1e-8 else None,
            },
            "variant_prediction": var_sc,
            "site_lls": [round(float(v), 5) for v in site_ll],
            "site_omegas": [round(float(v), 5) for v in om_vec],
            "site_pvals": [round(float(v), 6) for v in pv_vec],
        }
    out["rungs"]["Rung0_MG94"]["theta5_rel_AG"] = [round(float(x), 4) for x in theta5_0]
    out["rungs"]["Rung2a_MG94_ESM2"]["beta_0"] = beta_2a
    out["rungs"]["Rung2a_MG94_ESM2"]["omega_e"] = omega_e_2a

    out_path = data_dir / f"{args.prefix}_mg94_rungs0_2.json"
    dump_strict_json(out, out_path)
    print(f"SAVED {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
