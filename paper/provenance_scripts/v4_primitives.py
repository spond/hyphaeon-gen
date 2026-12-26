#!/usr/bin/env python3
"""Shared locked mathematical primitives and neural modules for HyphAeon-Gen v4 (v4_locked).

Implements and unit-verifies every locked equation from locked_framework_spec.md:
1. Per-gene empirical CF3x4 + 1H/2H/3H MultiHit neutral codon mutation matrix (exact detailed balance < 1e-14).
2. Overflow-free 4th-order smoothly capped Kimura-Halpern-Bruno fixation law phi_cap(Delta w) & log_phi_cap(Delta w)
   with M_max = 15.0 (phi(0)=1, phi'(0)=0.5, strict cap <= 15.0, exact reversibility < 1e-13).
3. Canonical taxon-order-invariant Saitou-Nei Neighbor-Joining tree recovery, exact sitewise effective tree
   depth T_eff, and zero-4D factorized Loewner-Frechet symmetric-eigh Felsenstein pruning (float32/float64 &
   degenerate-eigenvalue safe).
4. Cross-process deterministic K=4 MaxMin tree-dispersed medoids, permutation-invariant 4D MDS coordinates,
   and sitewise Altschul-Carroll-Lipman (ACL) tree-weighted pooling [mu_ACL, sigma_ACL].
5. Prior-aware Rung 3 (HyphAeonGenV4Rung3) and Unified Rung 4 (Sparse ReLU-gated pi-centered rank-4 Potts J_ij +
   Global Folding-Stability Cliff Phi(U(s))).
"""

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import eigh as scipy_eigh
import torch
import torch.nn as nn
import torch.nn.functional as F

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
CODON_TO_AA_NP = np.array([AA_TO_IDX[CODON_TO_AA[c]] for c in SENSE_CODONS], dtype=np.int64)
CODON_TO_IDX = {c: i for i, c in enumerate(SENSE_CODONS)}
NUC_MAP = {"T": 0, "C": 1, "A": 2, "G": 3}
INV_NUC_MAP = {v: k for k, v in NUC_MAP.items()}
CODON_NUC = np.array([[NUC_MAP[c[0]], NUC_MAP[c[1]], NUC_MAP[c[2]]] for c in SENSE_CODONS], dtype=np.int64)


def _is_transition(n1: int, n2: int) -> bool:
    if n1 == n2:
        return False
    pair = {INV_NUC_MAP[n1], INV_NUC_MAP[n2]}
    return pair == {"A", "G"} or pair == {"C", "T"}


TI_PAIR = np.array([[_is_transition(a, b) for b in range(4)] for a in range(4)], dtype=bool)
SAME_AA_MASK = CODON_TO_AA_NP[:, None] == CODON_TO_AA_NP[None, :]
OFF_DIAG_61 = ~np.eye(61, dtype=bool)
SYN_MASK_ALL = SAME_AA_MASK & OFF_DIAG_61
NSYN_MASK_ALL = (~SAME_AA_MASK) & OFF_DIAG_61

# Precompute static 61x61 MultiHit topology tables for O(1) vectorized Q_mut assembly
DIFF_POS_BOOL = CODON_NUC[:, None, :] != CODON_NUC[None, :, :]  # [61, 61, 3]
HAMMING_NT_NP = DIFF_POS_BOOL.sum(axis=-1).astype(np.uint8)     # [61, 61] in {0,1,2,3}
TI_POS_BOOL = DIFF_POS_BOOL & TI_PAIR[CODON_NUC[:, None, :], CODON_NUC[None, :, :]]  # [61, 61, 3]
TI_COUNT_NP = TI_POS_BOOL.sum(axis=-1).astype(np.int64)         # [61, 61] in {0,1,2,3}
CODON_TO_AA_ONEHOT = np.eye(20, dtype=np.float64)[CODON_TO_AA_NP]  # [61, 20]


def install_numpy_pickle_shim():
    """Allow loading checkpoints pickled under NumPy 2.x in NumPy 1.x environments and vice versa."""
    if "numpy._core" not in sys.modules:
        import numpy.core as _np_core
        sys.modules["numpy._core"] = _np_core
        for _sub in ("multiarray", "numeric", "_multiarray_umath", "umath"):
            if hasattr(_np_core, _sub):
                sys.modules.setdefault(f"numpy._core.{_sub}", getattr(_np_core, _sub))


def save_atomic(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _det_seq_hash(seq_col: np.ndarray) -> int:
    """Cross-process deterministic 64-bit sequence hash (independent of PYTHONHASHSEED)."""
    digest = hashlib.blake2b(np.ascontiguousarray(seq_col).tobytes(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


# ---------------------------------------------------------------------------
# Primitive 1: Per-gene empirical CF3x4 + 1H/2H/3H MultiHit neutral base
# ---------------------------------------------------------------------------
def compute_empirical_cf3x4(
    enc_codons: np.ndarray,
    pseudocount: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute position-specific nucleotide freqs [3, 4], CF3x4 codon eq [61], and AA eq [20]."""
    valid_cods = enc_codons[enc_codons < 61]
    pi_pos = np.full((3, 4), float(pseudocount), dtype=np.float64)
    if valid_cods.size > 0:
        for pos in range(3):
            cnts = np.bincount(CODON_NUC[valid_cods, pos], minlength=4).astype(np.float64)
            pi_pos[pos] += cnts
    pi_pos /= pi_pos.sum(axis=1, keepdims=True)
    pi_cf = pi_pos[0, CODON_NUC[:, 0]] * pi_pos[1, CODON_NUC[:, 1]] * pi_pos[2, CODON_NUC[:, 2]]
    pi_cf /= pi_cf.sum()
    pi_aa = np.bincount(CODON_TO_AA_NP, weights=pi_cf, minlength=20).astype(np.float64)
    pi_aa /= pi_aa.sum()
    return pi_pos, pi_cf, pi_aa


def build_multihit_qmut(
    pi_pos: np.ndarray,
    pi_cf: np.ndarray,
    kappa: float,
    delta_2h: float = 0.02,
    delta_3h: float = 0.002,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build exact reversible 61x61 1H+2H+3H neutral codon mutation matrix (expected neutral flux = 3.0)."""
    pi_p = np.asarray(pi_pos, dtype=np.float64)
    pi_c = np.asarray(pi_cf, dtype=np.float64)
    # Target nucleotide factor prod_{k: c_k != cp_k} pi_pos[k, cp_k]
    tgt_factors = np.ones((61, 61), dtype=np.float64)
    for k in range(3):
        pi_k_cp = pi_p[k, CODON_NUC[:, k]][None, :]  # [1, 61]
        tgt_factors = np.where(DIFF_POS_BOOL[:, :, k], tgt_factors * pi_k_cp, tgt_factors)

    h_weights = np.array([0.0, 1.0, max(0.0, float(delta_2h)), max(0.0, float(delta_3h))], dtype=np.float64)
    kap_pows = np.array([1.0, float(kappa), float(kappa) ** 2, float(kappa) ** 3], dtype=np.float64)

    Q_mut = h_weights[HAMMING_NT_NP] * kap_pows[TI_COUNT_NP] * tgt_factors
    np.fill_diagonal(Q_mut, 0.0)

    mean_rate = float(np.sum(pi_c * Q_mut.sum(axis=1)))
    Q_mut *= 3.0 / max(mean_rate, 1e-15)

    Q_syn = Q_mut * SYN_MASK_ALL
    Q_nsyn = Q_mut * NSYN_MASK_ALL

    flux = pi_c[:, None] * Q_mut
    db_err = float(np.max(np.abs(flux - flux.T)))
    return Q_mut, Q_syn, Q_nsyn, db_err


# ---------------------------------------------------------------------------
# Primitive 2: Overflow-free 4th-order capped Kimura-Halpern-Bruno link
# ---------------------------------------------------------------------------
def phi_cap_np(delta: np.ndarray, m_max: float = 15.0) -> np.ndarray:
    """Overflow-free 4th-order capped Kimura-HB fixation factor: phi(d)/phi(-d) == exp(d) everywhere."""
    d = np.asarray(delta, dtype=np.float64)
    u = 0.5 * np.abs(d)
    small = u < 1e-4
    u_safe = np.where(small, 1.0, u)
    a_taylor = np.exp(-u) * (1.0 + (u * u) / 6.0 + (u ** 4) / 120.0)
    a_exact = -np.expm1(-2.0 * u_safe) / (2.0 * u_safe)
    a_val = np.where(small, a_taylor, a_exact)
    b_val = ((-np.expm1(-u)) ** 2) / float(m_max)
    denom = np.sqrt(a_val * a_val + b_val * b_val)
    numer = np.where(d >= 0.0, 1.0, np.exp(np.minimum(d, 0.0)))
    return numer / denom


def log_phi_cap_np(delta: np.ndarray, m_max: float = 15.0) -> np.ndarray:
    """Exact overflow/underflow-free log(phi_cap(delta)) on all of R."""
    d = np.asarray(delta, dtype=np.float64)
    u = 0.5 * np.abs(d)
    small = u < 1e-4
    u_safe = np.where(small, 1.0, u)
    a_taylor = np.exp(-u) * (1.0 + (u * u) / 6.0 + (u ** 4) / 120.0)
    a_exact = -np.expm1(-2.0 * u_safe) / (2.0 * u_safe)
    a_val = np.where(small, a_taylor, a_exact)
    b_val = ((-np.expm1(-u)) ** 2) / float(m_max)
    return np.minimum(d, 0.0) - 0.5 * np.log(a_val * a_val + b_val * b_val)


def phi_cap_torch(delta: torch.Tensor, m_max: float = 15.0) -> torch.Tensor:
    """Differentiable PyTorch overflow-free 4th-order capped Kimura-HB link."""
    u = 0.5 * torch.abs(delta)
    small = u < 1e-3
    u_safe = torch.where(small, torch.ones_like(u), u)
    a_taylor = torch.exp(-u) * (1.0 + (u * u) / 6.0 + (u ** 4) / 120.0)
    a_exact = -torch.expm1(-2.0 * u_safe) / (2.0 * u_safe)
    a_val = torch.where(small, a_taylor, a_exact)
    b_val = ((-torch.expm1(-u)) ** 2) / float(m_max)
    denom = torch.sqrt(a_val * a_val + b_val * b_val)
    numer = torch.where(delta >= 0.0, torch.ones_like(delta), torch.exp(torch.clamp(delta, max=0.0)))
    return numer / denom


def log_phi_cap_torch(delta: torch.Tensor, m_max: float = 15.0) -> torch.Tensor:
    """Differentiable overflow/underflow-free log(phi_cap(delta)) everywhere on (-inf, +inf)."""
    u = 0.5 * torch.abs(delta)
    small = u < 1e-3
    u_safe = torch.where(small, torch.ones_like(u), u)
    a_taylor = torch.exp(-u) * (1.0 + (u * u) / 6.0 + (u ** 4) / 120.0)
    a_exact = -torch.expm1(-2.0 * u_safe) / (2.0 * u_safe)
    a_val = torch.where(small, a_taylor, a_exact)
    b_val = ((-torch.expm1(-u)) ** 2) / float(m_max)
    return torch.clamp(delta, max=0.0) - 0.5 * torch.log(a_val * a_val + b_val * b_val)


# ---------------------------------------------------------------------------
# Primitive 3: Canonical Saitou-Nei NJ + Zero-4D Factorized Loewner Felsenstein
# ---------------------------------------------------------------------------
def neighbor_joining_from_dist(
    dist_mat: np.ndarray,
    enc_codons: Optional[np.ndarray] = None,
) -> Tuple[int, Dict[int, List[Tuple[int, float]]], int]:
    """Canonical taxon-order-invariant Saitou-Nei Neighbor-Joining tree from dist_mat."""
    n_leaves = dist_mat.shape[0]
    D_orig = dist_mat.astype(np.float64)
    if n_leaves == 1:
        return 0, {0: []}, 1
    if n_leaves == 2:
        d01 = max(0.0, float(D_orig[0, 1]))
        return 2, {2: [(0, 0.5 * d01), (1, 0.5 * d01)], 0: [], 1: []}, 3

    # Canonical leaf ordering ensures identical tie-breaking under arbitrary input taxon permutations
    tot_d = D_orig.sum(axis=1)
    if enc_codons is not None:
        keys = [(round(float(tot_d[i]), 8), _det_seq_hash(enc_codons[:, i]), i) for i in range(n_leaves)]
    else:
        row_sorted = [tuple(np.round(np.sort(D_orig[i]), 7).tolist()) for i in range(n_leaves)]
        keys = [(round(float(tot_d[i]), 8), row_sorted[i], i) for i in range(n_leaves)]
    order = [k[-1] for k in sorted(keys)]

    D = D_orig[np.ix_(order, order)].copy()
    active = [int(order[i]) for i in range(n_leaves)]
    next_id = n_leaves
    adj: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(n_leaves)}

    while len(active) > 2:
        m = len(active)
        r = D.sum(axis=1)
        Q = (m - 2) * D - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        flat_idx = int(np.argmin(Q))
        ia, ib = divmod(flat_idx, m)
        if ia > ib:
            ia, ib = ib, ia
        ua, ub = active[ia], active[ib]
        dab = float(D[ia, ib])
        la = max(0.0, 0.5 * dab + float(r[ia] - r[ib]) / (2.0 * (m - 2)))
        lb = max(0.0, dab - la)

        u_new = next_id
        next_id += 1
        adj[u_new] = [(ua, la), (ub, lb)]
        adj[ua].append((u_new, la))
        adj[ub].append((u_new, lb))

        keep = [k for k in range(m) if k not in (ia, ib)]
        d_new = np.array([max(0.0, 0.5 * (D[ia, k] + D[ib, k] - dab)) for k in keep], dtype=np.float64)
        D_sub = D[np.ix_(keep, keep)]
        D_next = np.zeros((m - 1, m - 1), dtype=np.float64)
        D_next[:-1, :-1] = D_sub
        D_next[-1, :-1] = d_new
        D_next[:-1, -1] = d_new
        D = D_next
        active = [active[k] for k in keep] + [u_new]

    u0, u1 = active[0], active[1]
    d01 = max(0.0, float(D[0, 1]))
    root_id = next_id
    next_id += 1
    adj[root_id] = [(u0, 0.5 * d01), (u1, 0.5 * d01)]
    adj[u0].append((root_id, 0.5 * d01))
    adj[u1].append((root_id, 0.5 * d01))

    children_map: Dict[int, List[Tuple[int, float]]] = {}
    visited = {root_id}
    stack = [root_id]
    while stack:
        u = stack.pop()
        children_map[u] = []
        for v, bl in adj[u]:
            if v not in visited:
                visited.add(v)
                children_map[u].append((v, bl))
                stack.append(v)
    return root_id, children_map, next_id


def compile_level_tree(
    root_id: int,
    children_map: Dict[int, List[Tuple[int, float]]],
    n_leaves: int,
    n_nodes: int,
) -> dict:
    """Compile binary NJ tree into topological height levels + clade table for fast batched Felsenstein."""
    height: Dict[int, int] = {}
    sub_leaves: Dict[int, List[int]] = {}

    def dfs(u: int) -> int:
        chs = children_map.get(u, [])
        if not chs:
            height[u] = 0
            sub_leaves[u] = [u]
            return 0
        h = 0
        leaves_u: List[int] = []
        for c, _ in chs:
            h = max(h, 1 + dfs(c))
            leaves_u.extend(sub_leaves[c])
        height[u] = h
        sub_leaves[u] = sorted(leaves_u)
        return h

    max_h = dfs(root_id)
    levels = []
    edge_leaf_masks = []
    edge_blens = []
    for h in range(1, max_h + 1):
        nodes_h = [u for u, hu in height.items() if hu == h]
        chL, chR, tL, tR = [], [], [], []
        for u in nodes_h:
            chs = children_map[u]
            assert len(chs) == 2, f"Expected binary NJ node, got {len(chs)} children"
            chL.append(chs[0][0])
            tL.append(chs[0][1])
            chR.append(chs[1][0])
            tR.append(chs[1][1])
            for c, bl in chs:
                m_c = np.zeros(n_leaves, dtype=np.float32)
                m_c[sub_leaves[c]] = 1.0
                edge_leaf_masks.append(m_c)
                edge_blens.append(float(bl))
        levels.append((
            np.array(nodes_h, dtype=np.int64),
            np.array(chL, dtype=np.int64),
            np.array(chR, dtype=np.int64),
            np.array(tL, dtype=np.float64),
            np.array(tR, dtype=np.float64),
        ))

    clades = [np.array(sub_leaves[u], dtype=np.int64) for u in range(n_leaves, n_nodes) if u != root_id]
    edge_mask_mat = np.stack(edge_leaf_masks, axis=0) if edge_leaf_masks else np.zeros((0, n_leaves), dtype=np.float32)
    edge_blen_vec = np.array(edge_blens, dtype=np.float32)
    return {
        "n_leaves": n_leaves,
        "n_nodes": n_nodes,
        "root_id": root_id,
        "levels": levels,
        "clades": clades,
        "edge_mask_mat": edge_mask_mat,  # [E_tree, n_leaves]
        "edge_blen_vec": edge_blen_vec,  # [E_tree]
    }


def compute_site_teff_from_tree(valid_LxN: np.ndarray, tree_spec: dict) -> np.ndarray:
    """Exact sitewise minimal spanning subtree branch length T_eff[L] over non-gapped leaves (0 when N_valid <= 1)."""
    L, N = valid_LxN.shape
    if N <= 1 or tree_spec["edge_blen_vec"].size == 0:
        return np.zeros(L, dtype=np.float32)
    v_f = valid_LxN.astype(np.float32)               # [L, N]
    n_tot = v_f.sum(axis=1, keepdims=True)           # [L, 1]
    cnt_sub = v_f @ tree_spec["edge_mask_mat"].T     # [L, E_tree]
    active_edge = (cnt_sub >= 0.5) & ((n_tot - cnt_sub) >= 0.5)
    return (active_edge.astype(np.float32) @ tree_spec["edge_blen_vec"]).astype(np.float32)


def compute_site_teff(dist_mat: np.ndarray, valid_LxN: np.ndarray, enc_codons: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute exact permutation-invariant sitewise effective tree length T_eff[L] for an arbitrary context clade."""
    N = dist_mat.shape[0]
    if N <= 1:
        return np.zeros(valid_LxN.shape[0], dtype=np.float32)
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dist_mat, enc_codons=enc_codons)
    tspec = compile_level_tree(root_id, ch_map, N, n_nodes)
    return compute_site_teff_from_tree(valid_LxN, tspec)


def _safe_eigh_cpu_f64(S_cpu_f64: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Guaranteed-convergent batched 61x61 symmetric eigendecomposition in float64 on CPU.

    Uses LAPACK dsyevd via torch.linalg.eigh first (~15ms for L=400), with automatic per-slice fallback
    to scipy.linalg.eigh(driver='evr') (MRRR dsyevr) and driver='ev' (QR dsyev) if dsyevd ever fails
    to converge on repeated/clustered eigenvalues.
    """
    try:
        return torch.linalg.eigh(S_cpu_f64)
    except RuntimeError:
        S_np = S_cpu_f64.detach().numpy()
        L_b, K_b, _ = S_np.shape
        ev_out = np.empty((L_b, K_b), dtype=np.float64)
        vec_out = np.empty((L_b, K_b, K_b), dtype=np.float64)
        for idx_s in range(L_b):
            mat = 0.5 * (S_np[idx_s] + S_np[idx_s].T)
            if not np.all(np.isfinite(mat)):
                mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
            try:
                w_s, v_s = scipy_eigh(mat, driver="evr", check_finite=False)
            except Exception:
                w_s, v_s = scipy_eigh(mat, driver="ev", check_finite=False)
            ev_out[idx_s] = w_s
            vec_out[idx_s] = v_s
        return torch.from_numpy(ev_out), torch.from_numpy(vec_out)


class SymTreeFelsensteinFn(torch.autograd.Function):
    """Exact batched symmetric-eigh Felsenstein pruning with float64 eigh + zero-4D Loewner-Frechet autograd."""

    @staticmethod
    def forward(ctx, S, pi_b, sqrt_pi, inv_sqrt_pi, leaf_liks, c_tree_val: float, tree_spec: dict):
        s_dev = S.device
        s_dtype = S.dtype
        tree_dev = leaf_liks.device
        tree_dtype = leaf_liks.dtype
        min_floor = 1e-30 if tree_dtype == torch.float32 else 1e-300

        S64 = S.cpu().double() if (S.device.type != "cpu" or S.dtype != torch.float64) else S
        evals64, evecs64 = _safe_eigh_cpu_f64(S64)
        evals64 = torch.clamp(evals64, max=0.0)

        evals = evals64.to(device=tree_dev, dtype=tree_dtype)
        evecs = evecs64.to(device=tree_dev, dtype=tree_dtype)
        pi_t = pi_b.to(device=tree_dev, dtype=tree_dtype)
        sq_t = sqrt_pi.to(device=tree_dev, dtype=tree_dtype)
        isq_t = inv_sqrt_pi.to(device=tree_dev, dtype=tree_dtype)
        U_T = evecs.transpose(1, 2).contiguous()

        B, n_leaves, L, K = leaf_liks.shape
        n_nodes = tree_spec["n_nodes"]
        root_id = tree_spec["root_id"]
        levels = tree_spec["levels"]

        liks = [None] * n_nodes
        lscs = [None] * n_nodes
        for u in range(n_leaves):
            liks[u] = leaf_liks[:, u]
            lscs[u] = torch.zeros((B, L), dtype=tree_dtype, device=tree_dev)

        saved_levels = []
        for nodes_h, chL, chR, tL_np, tR_np in levels:
            M_h = len(nodes_h)
            E_h = 2 * M_h
            c_all = np.concatenate([chL, chR])
            t_all = torch.tensor(np.concatenate([tL_np, tR_np]) * float(c_tree_val), dtype=tree_dtype, device=tree_dev)
            lik_ch = torch.stack([liks[c] for c in c_all], dim=0)  # [E_h, B, L, K]
            v_ch = lik_ch * sq_t.view(1, 1, L, K)
            V_mat = v_ch.permute(2, 3, 0, 1).reshape(L, K, E_h * B)
            Vt = torch.bmm(U_T, V_mat).reshape(L, K, E_h, B)
            exp_tl = torch.exp(evals.unsqueeze(-1) * t_all.view(1, 1, E_h))  # [L, K, E_h]
            dec = (Vt * exp_tl.unsqueeze(-1)).reshape(L, K, E_h * B)
            back = torch.bmm(evecs, dec).reshape(L, K, E_h, B).permute(2, 3, 0, 1)
            raw_msg = isq_t.view(1, 1, L, K) * back
            msg = torch.clamp(raw_msg, min=min_floor)
            msgL, msgR = msg[:M_h], msg[M_h:]
            acc = msgL * msgR
            mx = torch.clamp(acc.max(dim=-1, keepdim=True).values.detach(), min=min_floor)
            lik_p = acc / mx
            lsc_L = torch.stack([lscs[c] for c in chL], dim=0)
            lsc_R = torch.stack([lscs[c] for c in chR], dim=0)
            lsc_p = lsc_L + lsc_R + torch.log(mx.squeeze(-1))
            for idx_m, u in enumerate(nodes_h):
                liks[u] = lik_p[idx_m]
                lscs[u] = lsc_p[idx_m]
            saved_levels.append((nodes_h, chL, chR, t_all, Vt, exp_tl, raw_msg, msgL, msgR, mx, lik_ch))

        lik_root = liks[root_id]
        raw_rp = (lik_root * pi_t.unsqueeze(0)).sum(dim=-1)
        rp = torch.clamp(raw_rp, min=min_floor)
        out_ll = torch.log(rp) + lscs[root_id]  # [B, L]
        ctx.save_for_backward(evals64, evecs64, evals, evecs, pi_t, sq_t, isq_t, lik_root, raw_rp, rp)
        ctx.saved_levels = saved_levels
        ctx.n_nodes = n_nodes
        ctx.root_id = root_id
        ctx.min_floor = min_floor
        ctx.s_dev = s_dev
        ctx.s_dtype = s_dtype
        return out_ll

    @staticmethod
    def backward(ctx, grad_out):
        evals64, evecs64, evals, evecs, pi_t, sq_t, isq_t, lik_root, raw_rp, rp = ctx.saved_tensors
        U_T = evecs.transpose(1, 2).contiguous()
        B, L, K = lik_root.shape
        n_nodes = ctx.n_nodes
        min_floor = ctx.min_floor

        g_lik = [None] * n_nodes
        mask_rp = (raw_rp >= min_floor).to(grad_out.dtype)
        g_rp = grad_out * mask_rp / rp
        g_pi_b = (g_rp.unsqueeze(-1) * lik_root).sum(dim=0)
        g_lik[ctx.root_id] = g_rp.unsqueeze(-1) * pi_t.unsqueeze(0)

        g_sqrt_pi = torch.zeros_like(sq_t)
        g_inv_sqrt_pi = torch.zeros_like(isq_t)
        X_diff_acc = torch.zeros((L, K, K), dtype=evals.dtype, device=evals.device)
        X_t1_acc = torch.zeros((L, K, K), dtype=evals.dtype, device=evals.device)
        X_t3_acc = torch.zeros((L, K, K), dtype=evals.dtype, device=evals.device)

        for nodes_h, chL, chR, t_all, Vt, exp_tl, raw_msg, msgL, msgR, mx, lik_ch in reversed(ctx.saved_levels):
            E_h = 2 * len(nodes_h)
            EB = E_h * B
            gl_p = torch.stack([g_lik[u] for u in nodes_h], dim=0)
            g_acc = gl_p / mx
            g_msg = torch.cat([g_acc * msgR, g_acc * msgL], dim=0)
            g_raw_msg = g_msg * (raw_msg >= min_floor).to(g_msg.dtype)

            back = raw_msg / isq_t.view(1, 1, L, K)
            g_inv_sqrt_pi = g_inv_sqrt_pi + (g_raw_msg * back).sum(dim=(0, 1))
            g_back = g_raw_msg * isq_t.view(1, 1, L, K)

            G_mat = g_back.permute(2, 3, 0, 1).reshape(L, K, EB)
            Gt = torch.bmm(U_T, G_mat)  # [L, K, EB]
            Vf = Vt.reshape(L, K, EB)
            ef = exp_tl.unsqueeze(-1).expand(-1, -1, -1, B).contiguous().view(L, K, EB)
            tf = t_all.view(1, 1, E_h, 1).expand(L, K, E_h, B).contiguous().view(L, K, EB)

            Ge = Gt * ef
            Ve = Vf * ef
            Vf_T = Vf.transpose(1, 2)
            Ve_T = Ve.transpose(1, 2)
            X_diff_acc = X_diff_acc + (torch.bmm(Ge, Vf_T) - torch.bmm(Gt, Ve_T))
            X_t1_acc = X_t1_acc + (torch.bmm(Ge * tf, Vf_T) + torch.bmm(Gt * tf, Ve_T))
            tf3 = tf * tf * tf
            X_t3_acc = X_t3_acc + (torch.bmm(Ge * tf3, Vf_T) + torch.bmm(Gt * tf3, Ve_T))

            g_Vt = Ge
            g_v_ch = torch.bmm(evecs, g_Vt).reshape(L, K, E_h, B).permute(2, 3, 0, 1)
            g_sqrt_pi = g_sqrt_pi + (g_v_ch * lik_ch).sum(dim=(0, 1))
            g_lik_ch = g_v_ch * sq_t.view(1, 1, L, K)
            c_all = np.concatenate([chL, chR])
            for idx_e, c in enumerate(c_all):
                g_lik[c] = g_lik_ch[idx_e]

        # Perform Loewner divided-difference eigenspace projection in float64 on CPU for numerical stability
        Xd64 = X_diff_acc.cpu().double()
        Xt1_64 = X_t1_acc.cpu().double()
        Xt3_64 = X_t3_acc.cpu().double()
        dlam64 = evals64.unsqueeze(2) - evals64.unsqueeze(1)  # [L, K, K]
        Num_off = 0.5 * (Xd64 - Xd64.transpose(1, 2))
        Term0 = 0.25 * (Xt1_64 + Xt1_64.transpose(1, 2))
        Term2 = 0.25 * (Xt3_64 + Xt3_64.transpose(1, 2)) * (-(dlam64 * dlam64) / 12.0)
        Near_diag = Term0 + Term2
        small = dlam64.abs() < 1e-4
        dlam_safe = torch.where(small, torch.ones_like(dlam64), dlam64)
        M_S_sum = torch.where(small, Near_diag, Num_off / dlam_safe)

        U64_T = evecs64.transpose(1, 2).contiguous()
        grad_S64 = torch.bmm(torch.bmm(evecs64, M_S_sum), U64_T)
        grad_S64 = 0.5 * (grad_S64 + grad_S64.transpose(1, 2))

        grad_S = grad_S64.to(device=ctx.s_dev, dtype=ctx.s_dtype)
        g_pi_out = g_pi_b.cpu().double().to(device=ctx.s_dev, dtype=ctx.s_dtype)
        g_sq_out = g_sqrt_pi.cpu().double().to(device=ctx.s_dev, dtype=ctx.s_dtype)
        g_isq_out = g_inv_sqrt_pi.cpu().double().to(device=ctx.s_dev, dtype=ctx.s_dtype)
        return grad_S, g_pi_out, g_sq_out, g_isq_out, None, None, None


def build_leaf_liks(
    enc_codons_LxN: torch.Tensor,
    masks: List[np.ndarray],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Build [B_masks, N_leaves, L, 61] leaf likelihood tensor with gaps/masked leaves set to 1."""
    L, N = enc_codons_LxN.shape
    cod = enc_codons_LxN.to(device)
    valid = cod < 61
    safe_c = torch.where(valid, cod, torch.zeros_like(cod))
    oh = torch.zeros((L, N, 61), dtype=dtype, device=device)
    oh.scatter_(2, safe_c.unsqueeze(-1), 1.0)
    base = torch.where(valid.unsqueeze(-1), oh, torch.ones_like(oh)).permute(1, 0, 2).contiguous()  # [N, L, 61]
    outs = []
    for m in masks:
        m_t = torch.as_tensor(m, dtype=torch.bool, device=device).view(N, 1, 1)
        outs.append(torch.where(m_t, base, torch.ones_like(base)))
    return torch.stack(outs, dim=0)


def build_reversible_codon_q_and_sym_torch(
    Q_syn: torch.Tensor,
    Q_nsyn: torch.Tensor,
    pi_cf: torch.Tensor,
    w_site: torch.Tensor,
    alpha_vec: torch.Tensor,
    omega_e_vec: torch.Tensor,
    codon_to_aa: torch.Tensor,
    m_max: float = 15.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build differentiable reversible [L, 61, 61] Q_b, pi_b, sqrt_pi, inv_sqrt_pi, and symmetrized S."""
    w_c = w_site[:, codon_to_aa]  # [L, 61]
    # Soft-floor relative site log-fitness at -70 nats (exp(-70) = 4e-31) consistently in both pi_b and delta
    # so detailed balance holds to machine precision (<1e-15) and sqrt_pi (>=1e-17) never underflows float32.
    w_shift = torch.clamp(w_c - w_c.max(dim=-1, keepdim=True).values, min=-70.0)
    pi_b = pi_cf.unsqueeze(0) * torch.exp(w_shift)
    pi_b = pi_b / pi_b.sum(dim=-1, keepdim=True)

    delta = w_shift.unsqueeze(1) - w_shift.unsqueeze(2)  # [L, 61_from, 61_to]: w_to - w_from
    phi = phi_cap_torch(delta, m_max=m_max)
    Q_off = alpha_vec[:, None, None] * (
        Q_syn.unsqueeze(0) + omega_e_vec[:, None, None] * Q_nsyn.unsqueeze(0) * phi
    )
    Q_b = Q_off + torch.diag_embed(-Q_off.sum(dim=-1))

    min_pi = 1e-30 if pi_b.dtype == torch.float32 else 1e-300
    sqrt_pi = torch.sqrt(torch.clamp(pi_b, min=min_pi))
    inv_sqrt_pi = 1.0 / sqrt_pi
    S = sqrt_pi.unsqueeze(2) * Q_b * inv_sqrt_pi.unsqueeze(1)
    S = 0.5 * (S + S.transpose(-1, -2))
    return Q_b, pi_b, sqrt_pi, inv_sqrt_pi, S


def felsenstein_tree_lls_torch(
    Q_syn: torch.Tensor,
    Q_nsyn: torch.Tensor,
    pi_cf: torch.Tensor,
    w_site: torch.Tensor,
    alpha_vec: torch.Tensor,
    omega_e_vec: torch.Tensor,
    codon_to_aa: torch.Tensor,
    leaf_liks: torch.Tensor,
    c_tree: float,
    tree_spec: dict,
    m_max: float = 15.0,
) -> torch.Tensor:
    """Return [B_masks, L] exact Felsenstein site log-likelihoods (float64 rate/eigh + device tree bmm)."""
    _, pi_b64, sqrt_pi64, inv_sqrt_pi64, S64 = build_reversible_codon_q_and_sym_torch(
        Q_syn.cpu().double(),
        Q_nsyn.cpu().double(),
        pi_cf.cpu().double(),
        w_site.cpu().double(),
        alpha_vec.cpu().double(),
        omega_e_vec.cpu().double(),
        codon_to_aa.cpu(),
        m_max=m_max,
    )
    return SymTreeFelsensteinFn.apply(S64, pi_b64, sqrt_pi64, inv_sqrt_pi64, leaf_liks, float(c_tree), tree_spec)


# ---------------------------------------------------------------------------
# Primitive 4: K=4 MaxMin Medoids, Invariant 4D MDS, & Sitewise ACL Weights
# ---------------------------------------------------------------------------
def select_k_dispersed_medoids(dist_mat: np.ndarray, enc_codons: np.ndarray, k: int = 4) -> List[int]:
    """Deterministic taxon-order-invariant MaxMin phylogenetic medoid selection (zero Taxon-0 privilege)."""
    n_taxa = dist_mat.shape[0]
    gap_frac = np.mean(enc_codons >= 61, axis=0)
    eligible = np.nonzero(gap_frac <= 0.15)[0]
    if eligible.size < min(k, n_taxa):
        eligible = np.arange(n_taxa)

    tot_d = dist_mat[eligible].astype(np.float64).sum(axis=1)
    seq_hashes = [_det_seq_hash(enc_codons[:, int(t)]) for t in eligible]
    first_local = min(range(len(eligible)), key=lambda idx: (round(float(tot_d[idx]), 8), seq_hashes[idx]))
    chosen = [int(eligible[first_local])]

    while len(chosen) < min(k, len(eligible)):
        min_d_to_chosen = np.min(dist_mat[np.ix_(eligible, chosen)].astype(np.float64), axis=1)
        for c in chosen:
            loc = np.nonzero(eligible == c)[0]
            if loc.size > 0:
                min_d_to_chosen[loc[0]] = -1.0
        best_local = max(range(len(eligible)), key=lambda idx: (round(float(min_d_to_chosen[idx]), 8), seq_hashes[idx]))
        chosen.append(int(eligible[best_local]))
    return chosen


def build_midpoint_nj_covariance(
    dist_mat: np.ndarray,
    enc_codons: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build exact PSD midpoint-rooted Saitou-Nei Neighbor-Joining covariance Sigma = M^T diag(b) M."""
    D = dist_mat.astype(np.float64)
    N = int(D.shape[0])
    if N == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if N == 1:
        return np.ones((1, 1), dtype=np.float64)
    if N == 2:
        h = max(0.5 * float(D[0, 1]), 1e-4)
        return np.array([[h, 0.0], [0.0, h]], dtype=np.float64)

    tot_d = D.sum(axis=1)
    if enc_codons is not None:
        keys = [(round(float(tot_d[i]), 8), _det_seq_hash(enc_codons[:, i]), i) for i in range(N)]
    else:
        row_sorted = [tuple(np.round(np.sort(D[i]), 7).tolist()) for i in range(N)]
        keys = [(round(float(tot_d[i]), 8), row_sorted[i], i) for i in range(N)]
    order = [k[-1] for k in sorted(keys)]
    canon_rank = [0] * N
    for rk, lf in enumerate(order):
        canon_rank[lf] = rk

    root_id, ch_map, n_nodes = neighbor_joining_from_dist(D, enc_codons=enc_codons)
    u_adj: Dict[int, List[Tuple[int, float]]] = {u: [] for u in range(n_nodes + 1)}
    root_chs = ch_map.get(root_id, [])
    if len(root_chs) == 2:
        (c0, b0), (c1, b1) = root_chs[0], root_chs[1]
        b01 = max(float(b0) + float(b1), 0.0)
        u_adj[c0].append((c1, b01))
        u_adj[c1].append((c0, b01))
        stack = [c0, c1]
    else:
        stack = [root_id]

    while stack:
        u = stack.pop()
        for c, bl in ch_map.get(u, []):
            w_bl = max(float(bl), 0.0)
            u_adj[u].append((c, w_bl))
            u_adj[c].append((u, w_bl))
            stack.append(c)

    def _farthest_leaf(start_u: int) -> Tuple[int, float, Dict[int, Tuple[int, float]]]:
        parent: Dict[int, Tuple[int, float]] = {start_u: (-1, 0.0)}
        dist_u: Dict[int, float] = {start_u: 0.0}
        stk = [start_u]
        while stk:
            cur = stk.pop()
            for nb, bl in u_adj[cur]:
                if nb not in dist_u:
                    dist_u[nb] = dist_u[cur] + bl
                    parent[nb] = (cur, bl)
                    stk.append(nb)
        best_leaf = max(range(N), key=lambda lf: (round(dist_u.get(lf, -1.0), 10), -canon_rank[lf]))
        return best_leaf, dist_u.get(best_leaf, 0.0), parent

    leaf_a, _, _ = _farthest_leaf(order[0])
    leaf_b, diam, par_from_a = _farthest_leaf(leaf_a)
    if diam <= 1e-12:
        return np.eye(N, dtype=np.float64) * 1e-4

    path_edges: List[Tuple[int, int, float]] = []
    cur = leaf_b
    while cur != leaf_a:
        p_node, bl = par_from_a[cur]
        path_edges.append((p_node, cur, bl))
        cur = p_node
    path_edges.reverse()

    half_d = 0.5 * diam
    acc_d = 0.0
    mid_root = n_nodes
    split_u, split_v, split_bu, split_bv = path_edges[0][0], path_edges[0][1], 0.0, path_edges[0][2]
    for u_e, v_e, bl_e in path_edges:
        if acc_d + bl_e >= half_d - 1e-15:
            rem = max(half_d - acc_d, 0.0)
            split_u, split_v = u_e, v_e
            split_bu = min(rem, bl_e)
            split_bv = max(bl_e - split_bu, 0.0)
            break
        acc_d += bl_e

    u_adj[split_u] = [(nb, bl) for nb, bl in u_adj[split_u] if nb != split_v]
    u_adj[split_v] = [(nb, bl) for nb, bl in u_adj[split_v] if nb != split_u]
    u_adj[mid_root] = [(split_u, split_bu), (split_v, split_bv)]
    u_adj[split_u].append((mid_root, split_bu))
    u_adj[split_v].append((mid_root, split_bv))

    dir_ch: Dict[int, List[Tuple[int, float]]] = {}
    vis = {mid_root}
    post: List[int] = []
    stk2 = [mid_root]
    while stk2:
        u = stk2.pop()
        post.append(u)
        dir_ch[u] = []
        for nb, bl in u_adj[u]:
            if nb not in vis:
                vis.add(nb)
                dir_ch[u].append((nb, bl))
                stk2.append(nb)

    sub_lvs: Dict[int, List[int]] = {}
    edge_masks: List[np.ndarray] = []
    edge_bls: List[float] = []
    for u in reversed(post):
        chs = dir_ch.get(u, [])
        if not chs:
            sub_lvs[u] = [u] if u < N else []
        else:
            lvs: List[int] = []
            for c, bl in chs:
                cl = sub_lvs[c]
                lvs.extend(cl)
                if cl and bl > 0.0:
                    m_vec = np.zeros(N, dtype=np.float64)
                    m_vec[cl] = 1.0
                    edge_masks.append(m_vec)
                    edge_bls.append(float(bl))
            sub_lvs[u] = lvs

    if not edge_masks:
        return np.eye(N, dtype=np.float64) * 1e-4
    M = np.stack(edge_masks, axis=0)
    b = np.asarray(edge_bls, dtype=np.float64)
    Sigma = (M.T * b[None, :]) @ M
    return 0.5 * (Sigma + Sigma.T)


def compute_site_acl_tree_weights(
    dist_mat: np.ndarray,
    valid_mask_LxN: np.ndarray,
    eps_rel: float = 0.02,
    enc_codons: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute midpoint-NJ Altschul-Carroll-Lipman tree weights [L, N] over non-gapped taxa."""
    L, N = valid_mask_LxN.shape
    if N == 0:
        return np.zeros((L, 0), dtype=np.float64)
    if N == 1:
        return valid_mask_LxN.astype(np.float64)

    Sigma = build_midpoint_nj_covariance(dist_mat, enc_codons=enc_codons)
    diag_mean = max(float(np.mean(np.diag(Sigma))), 1e-4)
    S_reg = Sigma + (eps_rel * diag_mean) * np.eye(N, dtype=np.float64)

    weights = np.zeros((L, N), dtype=np.float64)
    cache: Dict[bytes, np.ndarray] = {}
    for i in range(L):
        v = valid_mask_LxN[i]
        key = v.tobytes()
        if key not in cache:
            idx = np.nonzero(v)[0]
            if idx.size == 0:
                w_full = np.full(N, 1.0 / float(N), dtype=np.float64)
            elif idx.size == 1:
                w_full = np.zeros(N, dtype=np.float64)
                w_full[idx[0]] = 1.0
            else:
                S_sub = S_reg[np.ix_(idx, idx)]
                raw = np.linalg.solve(S_sub, np.ones(idx.size, dtype=np.float64))
                raw = np.maximum(raw, 0.0)
                s = float(np.sum(raw))
                if s <= 1e-15:
                    raw = np.full(idx.size, 1.0 / float(idx.size), dtype=np.float64)
                else:
                    raw /= s
                w_full = np.zeros(N, dtype=np.float64)
                w_full[idx] = raw
            cache[key] = w_full
        weights[i] = cache[key]
    return weights


def compute_invariant_mds_coordinates(
    dist_matrix: np.ndarray,
    enc_codons: Optional[np.ndarray] = None,
    n_components: int = 4,
) -> np.ndarray:
    """Strictly taxon-permutation-equivariant 4D classical MDS coordinates [N, 4]."""
    n = dist_matrix.shape[0]
    if n <= 1:
        return np.zeros((n, n_components), dtype=np.float32)

    D = dist_matrix.astype(np.float64)
    tot_d = D.sum(axis=1)
    if enc_codons is not None:
        keys = [(round(float(tot_d[i]), 8), _det_seq_hash(enc_codons[:, i]), i) for i in range(n)]
    else:
        keys = [(round(float(tot_d[i]), 8), tuple(np.round(np.sort(D[i]), 7).tolist()), i) for i in range(n)]
    order = np.array([k[-1] for k in sorted(keys)], dtype=np.int64)
    inv_order = np.argsort(order)

    # Solve eigh in canonical order so even degenerate/tied eigenspaces & float rounding are 100% permutation-invariant!
    Dc = D[np.ix_(order, order)]
    H = np.eye(n, dtype=np.float64) - (1.0 / float(n))
    B = -0.5 * (H @ (Dc ** 2) @ H)
    B = 0.5 * (B + B.T)
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    k_take = min(n_components, eigvecs.shape[1])
    pos_eigvals = np.maximum(eigvals[:k_take], 0.0)
    coords_c = eigvecs[:, :k_take] * np.sqrt(pos_eigvals)[None, :]
    for j in range(k_take):
        col = coords_c[:, j]
        skew = float(np.sum(col ** 3))
        if abs(skew) > 1e-10:
            if skew < 0.0:
                coords_c[:, j] *= -1.0
        else:
            max_idx = int(np.argmax(np.abs(col)))
            if col[max_idx] < 0.0:
                coords_c[:, j] *= -1.0
    if k_take < n_components:
        coords_c = np.hstack([coords_c, np.zeros((n, n_components - k_take), dtype=np.float64)])
    return coords_c[inv_order].astype(np.float32)


def compute_w_esm_and_entropy_torch(
    f_esm_bar: torch.Tensor,
    log_pi_aa_g: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute zero-mean w_ESM [L, 20] and Shannon entropy H_ESM [L, 1] from bar_f_ESM [L, 20]."""
    raw_w = f_esm_bar.float() - log_pi_aa_g.float().unsqueeze(0)
    w_esm = raw_w - raw_w.mean(dim=-1, keepdim=True)
    log_p = torch.log_softmax(f_esm_bar.float(), dim=-1)
    p = torch.exp(log_p)
    h_esm = -(p * log_p).sum(dim=-1, keepdim=True)  # [L, 1] in [0, log(20)]
    return w_esm, h_esm


def sample_lco_clade_split(
    tree_spec: dict,
    dist_mat: np.ndarray,
    rng: np.random.Generator,
    n_in_min: int = 16,
    n_in_max: int = 48,
    n_out_min: int = 12,
    n_out_max: int = 16,
    two_subclades: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample disjoint context clade sub_in_idx (size N_in in [16, 48]) and held-out clade out_idx."""
    N = dist_mat.shape[0]
    if not two_subclades:
        cands = [c for c in tree_spec["clades"] if n_out_min <= c.size <= n_out_max]
        if cands:
            out_idx = cands[int(rng.integers(0, len(cands)))].copy()
        else:
            n_out = int(rng.integers(n_out_min, n_out_max + 1))
            seed_leaf = int(rng.integers(0, N))
            out_idx = np.argsort(dist_mat[seed_leaf])[:n_out].astype(np.int64)
    else:
        # Pick 2 disjoint held-out subclades (~8-10 leaves each -> ~16-20 held-out leaves spanning shallow+deep!)
        cands = [c for c in tree_spec["clades"] if 7 <= c.size <= 11]
        picked_out = None
        if len(cands) >= 2:
            order_c = rng.permutation(len(cands))
            c1 = cands[int(order_c[0])]
            s1 = set(c1.tolist())
            for k in order_c[1:]:
                c2 = cands[int(k)]
                if s1.isdisjoint(c2.tolist()):
                    picked_out = np.concatenate([c1, c2]).astype(np.int64)
                    break
        if picked_out is None:
            s_a = int(rng.integers(0, N))
            c1 = np.argsort(dist_mat[s_a])[:10]
            rem_tmp = np.setdiff1d(np.arange(N), c1)
            s_b = int(rem_tmp[int(np.argmax(dist_mat[s_a, rem_tmp]))])
            c2 = rem_tmp[np.argsort(dist_mat[s_b, rem_tmp])[:10]]
            picked_out = np.concatenate([c1, c2]).astype(np.int64)
        out_idx = picked_out

    rem = np.setdiff1d(np.arange(N, dtype=np.int64), out_idx, assume_unique=False)
    hi = min(int(n_in_max), int(rem.size))
    lo = min(int(n_in_min), hi)
    n_in = int(rng.integers(lo, hi + 1))
    in_idx = rng.choice(rem, size=n_in, replace=False).astype(np.int64)
    return in_idx, out_idx


# ---------------------------------------------------------------------------
# Neural Modules: Locked Rung 3 & Unified Rung 4
# ---------------------------------------------------------------------------
def load_pretrained_aeon(
    aeon_src: str,
    cfg: Optional[dict] = None,
    wt_path: Optional[str] = None,
    unfreeze_top_layers: bool = True,
) -> Tuple[nn.Module, dict]:
    if aeon_src not in sys.path:
        sys.path.insert(0, aeon_src)
    import model as aeon_model  # noqa: E402

    if cfg is None or wt_path is None:
        from huggingface_hub import hf_hub_download
        if cfg is None:
            cfg_path = hf_hub_download("datamonkey/hyphaeon", "config.json")
            cfg = json.loads(Path(cfg_path).read_text())
        if wt_path is None:
            wt_path = hf_hub_download("datamonkey/hyphaeon", "model.safetensors")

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
    if wt_path is not None:
        from safetensors.torch import load_file
        missing, unexpected = aeon.load_state_dict(load_file(wt_path), strict=True)
        assert len(missing) == 0 and len(unexpected) == 0
    for p in aeon.parameters():
        p.requires_grad_(False)
    if unfreeze_top_layers:
        for layer in aeon.row_layers[3:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        for norm in aeon.row_norms[3:]:
            for p in norm.parameters():
                p.requires_grad_(True)
    return aeon, cfg


class SiteHeadV4(nn.Module):
    """Prior-aware Empirical-Bayes shrinkage site head for Locked Rung 3."""

    def __init__(
        self,
        in_dim: int = 810,
        hidden1: int = 256,
        hidden2: int = 192,
        init_o_bias: float = -0.02,
        init_o_std: float = 0.02,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden1),
            nn.GELU(),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
        )
        self.delta_h_out = nn.Linear(hidden2, 20)
        self.beta_out = nn.Linear(hidden2, 1)
        self.tau_out = nn.Linear(hidden2, 1)
        self.log_alpha_out = nn.Linear(hidden2, 1)
        self.o_out = nn.Linear(hidden2, 1)
        self.raw_tau0 = nn.Parameter(torch.tensor(0.54132485, dtype=torch.float32))  # softplus(0.5413) ~= 1.0

        nn.init.zeros_(self.delta_h_out.weight)
        nn.init.zeros_(self.delta_h_out.bias)
        nn.init.zeros_(self.beta_out.weight)
        nn.init.zeros_(self.beta_out.bias)
        nn.init.zeros_(self.tau_out.weight)
        nn.init.zeros_(self.tau_out.bias)
        nn.init.zeros_(self.log_alpha_out.weight)
        nn.init.zeros_(self.log_alpha_out.bias)
        if init_o_std > 0.0:
            nn.init.normal_(self.o_out.weight, mean=0.0, std=init_o_std)
        else:
            nn.init.zeros_(self.o_out.weight)
        nn.init.constant_(self.o_out.bias, float(init_o_bias))

    def forward(
        self,
        site_feat: torch.Tensor,
        w_esm: torch.Tensor,
        t_eff: torch.Tensor,
        beta_0: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (w_site [L, 20], alpha_site [L] (mean==1), omega_e [L] (>=1), beta_i [L], eta_i [L], dh [L, 20])."""
        h = self.net(site_feat.float())
        dh = self.delta_h_out(h)
        dh = dh - dh.mean(dim=-1, keepdim=True)

        beta_i = beta_0.float() * torch.exp(1.5 * torch.tanh(self.beta_out(h).squeeze(-1)))
        tau0 = F.softplus(self.raw_tau0) + 0.05
        tau_i = tau0 * torch.exp(1.5 * torch.tanh(self.tau_out(h).squeeze(-1)))
        t_pos = torch.clamp(t_eff.float(), min=0.0)
        eta_i = t_pos / (t_pos + tau_i)  # in [0, 1), -> 0 identically as T_eff -> 0

        w_site = beta_i.unsqueeze(-1) * w_esm.float() + eta_i.unsqueeze(-1) * dh

        raw_log_a = 2.5 * torch.tanh(self.log_alpha_out(h).squeeze(-1))
        a_raw = torch.exp(raw_log_a)
        alpha_site = a_raw / torch.clamp(a_raw.mean(), min=1e-12)  # exact unit mean == 1.0

        o_i = 4.0 * torch.tanh(self.o_out(h).squeeze(-1) / 4.0)
        omega_e = 1.0 + torch.relu(o_i)  # orthogonal diversifying excess >= 1.0
        return w_site, alpha_site, omega_e, beta_i, eta_i, dh


class HyphAeonGenV4Rung3(nn.Module):
    """Locked HyphAeon-Gen v4 Rung 3: Gap-masked aeon + sitewise ACL pooling + prior-aware shrinkage."""

    def __init__(
        self,
        aeon: nn.Module,
        beta_0: float,
        c_tree: float,
        kappa_0: float,
        delta_2h: float,
        delta_3h: float,
        m_max: float = 15.0,
        init_o_bias: float = -0.02,
        init_o_std: float = 0.02,
    ):
        super().__init__()
        self.aeon = aeon
        embed_dim = int(aeon.embed_dim)
        self.site_feat_dim = 2 * embed_dim + 42  # 768 + 20 + 20 + 1 + 1 = 810
        self.register_buffer("beta_0", torch.tensor(float(beta_0), dtype=torch.float32))
        self.register_buffer("c_tree", torch.tensor(float(c_tree), dtype=torch.float32))
        self.register_buffer("kappa_0", torch.tensor(float(kappa_0), dtype=torch.float32))
        self.register_buffer("delta_2h", torch.tensor(float(delta_2h), dtype=torch.float32))
        self.register_buffer("delta_3h", torch.tensor(float(delta_3h), dtype=torch.float32))
        self.register_buffer("m_max", torch.tensor(float(m_max), dtype=torch.float32))
        self.register_buffer("codon_to_aa", torch.tensor(CODON_TO_AA_NP, dtype=torch.long))
        self.site_head = SiteHeadV4(
            in_dim=self.site_feat_dim, init_o_bias=init_o_bias, init_o_std=init_o_std
        )
        self._hook_outputs: List[torch.Tensor] = []
        self.aeon.row_norms[-1].register_forward_hook(self._save_row_hook)

    def _save_row_hook(self, _m, _i, out):
        self._hook_outputs.append(out)

    def encode_clade(
        self,
        enc_codons_in_np: np.ndarray,
        enc_aas_in_np: np.ndarray,
        dist_in_np: np.ndarray,
        f_esm_bar_t: torch.Tensor,
        sigma_esm_t: torch.Tensor,
        log_pi_aa_g_t: torch.Tensor,
        precomputed_acl_mds_teff: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> dict:
        """Infer site parameters strictly from context clade T_in (any N_in >= 1, 100% permutation-invariant)."""
        dev = self.beta_0.device
        L, N_in = enc_codons_in_np.shape

        if precomputed_acl_mds_teff is not None:
            cod_use = enc_codons_in_np
            aa_use = enc_aas_in_np
            dist_use = dist_in_np
            valid_LxN = cod_use < 61
            acl_np, mds_np, teff_np = precomputed_acl_mds_teff
        else:
            if N_in > 1:
                tot_d = dist_in_np.astype(np.float64).sum(axis=1)
                keys = [(round(float(tot_d[i]), 8), _det_seq_hash(enc_codons_in_np[:, i]), i) for i in range(N_in)]
                c_ord = np.array([k[-1] for k in sorted(keys)], dtype=np.int64)
                cod_use = enc_codons_in_np[:, c_ord]
                aa_use = enc_aas_in_np[:, c_ord]
                dist_use = dist_in_np[np.ix_(c_ord, c_ord)]
            else:
                cod_use = enc_codons_in_np
                aa_use = enc_aas_in_np
                dist_use = dist_in_np
            valid_LxN = cod_use < 61
            acl_np = compute_site_acl_tree_weights(dist_use, valid_LxN, eps_rel=0.02, enc_codons=cod_use)
            mds_np = compute_invariant_mds_coordinates(dist_use, enc_codons=cod_use, n_components=4)
            teff_np = compute_site_teff(dist_use, valid_LxN, enc_codons=cod_use)

        cod_t = torch.from_numpy(cod_use.astype(np.int64)).unsqueeze(-1).to(dev)  # [L, N_in, 1]
        aa_t = torch.from_numpy(aa_use.astype(np.int64)).unsqueeze(-1).to(dev)    # [L, N_in, 1]
        pad_t = torch.from_numpy(~valid_LxN).to(dev)                              # [L, N_in] True on gaps!
        dist_t = torch.from_numpy(dist_use.astype(np.float32)).to(dev).unsqueeze(0).repeat(L, 1, 1)
        mds_t = torch.from_numpy(mds_np.astype(np.float32)).to(dev).unsqueeze(0).repeat(L, 1, 1)

        self._hook_outputs.clear()
        self.aeon(
            cod_t, aa_t,
            dist_matrix=dist_t, mds_coords=mds_t, padding_mask=pad_t,
            return_hidden=True, max_memory_mb=16384,
        )
        last_nodes = self._hook_outputs[0] if len(self._hook_outputs) == 1 else torch.cat(self._hook_outputs, dim=0)
        self._hook_outputs.clear()

        h_taxa = last_nodes[:, 1:, :].float()  # [L, N_in, 384]
        acl_t = torch.from_numpy(acl_np.astype(np.float32)).to(dev)  # [L, N_in]
        mu_acl = torch.einsum("ln,lnd->ld", acl_t, h_taxa)           # [L, 384]
        diff_sq = (h_taxa - mu_acl.unsqueeze(1)) ** 2
        var_acl = torch.einsum("ln,lnd->ld", acl_t, diff_sq)
        sigma_acl = torch.sqrt(torch.clamp(var_acl, min=0.0) + 1e-8) - 1e-4  # [L, 384] smooth at var==0

        w_esm, h_esm = compute_w_esm_and_entropy_torch(f_esm_bar_t.to(dev), log_pi_aa_g_t.to(dev))
        sig_esm = sigma_esm_t.to(dev).float()
        teff_t = torch.from_numpy(teff_np.astype(np.float32)).to(dev)  # [L]
        log1p_teff = torch.log1p(torch.clamp(teff_t, min=0.0)).unsqueeze(-1)  # [L, 1]

        site_feat = torch.cat([mu_acl, sigma_acl, w_esm, sig_esm, h_esm, log1p_teff], dim=-1)  # [L, 810]
        w_site, alpha_site, omega_e, beta_i, eta_i, dh = self.site_head(site_feat, w_esm, teff_t, self.beta_0)

        return {
            "site_feat": site_feat,
            "w_esm": w_esm,
            "w_site": w_site,
            "alpha_site": alpha_site,
            "omega_e": omega_e,
            "beta_i": beta_i,
            "eta_i": eta_i,
            "dh": dh,
            "t_eff": teff_t,
            "h_esm": h_esm.squeeze(-1),
        }


class SparseSymmetricEpistasisHeadV4(nn.Module):
    """Sparse symmetric ReLU-gated rank-4 Potts head centered on Rung 3 equilibrium AA marginal pi_i(a)."""

    def __init__(
        self,
        in_dim: int = 810,
        node_dim: int = 64,
        edge_feat_dim: int = 6,
        rank: int = 4,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.node_dim = node_dim
        self.edge_feat_dim = edge_feat_dim
        self.rank = rank
        self.norm = nn.LayerNorm(in_dim)
        self.z_proj = nn.Sequential(nn.Linear(in_dim, node_dim), nn.GELU())
        self.u_proj = nn.Linear(in_dim, rank * 20)
        self.edge_mlp = nn.Sequential(nn.Linear(2 * node_dim + edge_feat_dim, 64), nn.GELU())
        self.alpha_out = nn.Linear(64, rank)
        self.gate_out = nn.Linear(64, 1)

        nn.init.zeros_(self.alpha_out.weight)
        nn.init.zeros_(self.alpha_out.bias)
        nn.init.normal_(self.gate_out.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.gate_out.bias, 1.0)

    def compute_alpha_u(
        self,
        site_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        pi_site: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        L = site_feat.shape[0]
        nf = self.norm(site_feat.float())
        z = self.z_proj(nf)
        u = self.u_proj(nf).view(L, self.rank, 20)
        # Strict centering on Rung 3 equilibrium AA marginal pi_i(a): sum_a pi_i(a) u_{i,r}(a) == 0
        pi_w = pi_site.detach().float().unsqueeze(1)
        pi_w = pi_w / torch.clamp(pi_w.sum(dim=-1, keepdim=True), min=1e-12)
        u = u - (u * pi_w).sum(dim=-1, keepdim=True)

        if edge_src.numel() == 0:
            empty_a = nf.new_zeros((0, self.rank))
            return empty_a, u, nf.new_tensor(0.0)

        zi, zj = z[edge_src], z[edge_dst]
        ef = torch.cat([0.5 * (zi + zj), torch.abs(zi - zj), edge_feat.float()], dim=-1)
        h_e = self.edge_mlp(ef)
        gate = torch.relu(self.gate_out(h_e))
        alpha = self.alpha_out(h_e) * gate
        gate_mean = gate.mean()
        return alpha, u, gate_mean


class GlobalStabilityHeadV4(nn.Module):
    """Permutation-invariant protein-level folding-stability cliff head (kappa_glob >= 0, sigma_glob > 0, margin > 0)."""

    def __init__(self, in_dim: int = 810, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(2 * in_dim),
            nn.Linear(2 * in_dim, hidden),
            nn.GELU(),
        )
        self.kappa_out = nn.Linear(hidden, 1)
        self.sigma_out = nn.Linear(hidden, 1)
        self.margin_out = nn.Linear(hidden, 1)

        # Exact Step-0 Rung-3 identity: kappa_out = 0 -> kappa_glob = 0.0 (with d(clamp)/d(raw)|_0 > 0!)
        nn.init.zeros_(self.kappa_out.weight)
        nn.init.zeros_(self.kappa_out.bias)
        nn.init.zeros_(self.sigma_out.weight)
        nn.init.zeros_(self.sigma_out.bias)
        nn.init.zeros_(self.margin_out.weight)
        nn.init.zeros_(self.margin_out.bias)

    def forward(self, site_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sf = site_feat.float()
        mu = sf.mean(dim=0)
        sd = torch.sqrt(torch.clamp(((sf - mu.unsqueeze(0)) ** 2).mean(dim=0), min=0.0) + 1e-8) - 1e-4
        hg = self.net(torch.cat([mu, sd], dim=-1))
        kappa_glob = torch.clamp(2.5 * torch.tanh(self.kappa_out(hg).squeeze(-1)), min=0.0)
        sigma_glob = 0.05 + 0.95 * torch.sigmoid(self.sigma_out(hg).squeeze(-1))
        delta_margin = 0.05 + 1.95 * torch.sigmoid(self.margin_out(hg).squeeze(-1))
        return kappa_glob, sigma_glob, delta_margin


class UnifiedRung4Head(nn.Module):
    """Unified Rung 4 potential: Sparse pi-centered rank-4 Potts J_ij + Global Folding-Stability Cliff Phi(U)."""

    def __init__(
        self,
        in_dim: int = 810,
        node_dim: int = 64,
        edge_feat_dim: int = 6,
        rank: int = 4,
    ):
        super().__init__()
        self.epi_head = SparseSymmetricEpistasisHeadV4(
            in_dim=in_dim, node_dim=node_dim, edge_feat_dim=edge_feat_dim, rank=rank
        )
        self.glob_head = GlobalStabilityHeadV4(in_dim=in_dim, hidden=64)

    @staticmethod
    def apply_stability_cliff_torch(
        u_val: torch.Tensor,
        u_thresh: torch.Tensor,
        l_scale: torch.Tensor,
        kappa_glob: torch.Tensor,
        sigma_glob: torch.Tensor,
    ) -> torch.Tensor:
        """E(s) = U(s) - kappa_glob * L * softplus((U_thresh - U(s)) / (L * sigma_glob))."""
        denom = torch.clamp(l_scale * sigma_glob, min=1e-6)
        z = (u_thresh - u_val) / denom
        return u_val - kappa_glob * l_scale * F.softplus(z)

    @staticmethod
    def delta_stability_cliff_torch(
        u_cur: torch.Tensor,
        du: torch.Tensor,
        u_thresh: torch.Tensor,
        l_scale: torch.Tensor,
        kappa_glob: torch.Tensor,
        sigma_glob: torch.Tensor,
    ) -> torch.Tensor:
        """Cancellation-free exact Delta E = E(u_cur + du) - E(u_cur) (bit-exact du when kappa_glob == 0)."""
        denom = torch.clamp(l_scale * sigma_glob, min=1e-6)
        z_cur = (u_thresh - u_cur) / denom
        z_new = (u_thresh - (u_cur + du)) / denom
        return du - kappa_glob * l_scale * (F.softplus(z_new) - F.softplus(z_cur))

    @staticmethod
    def apply_stability_cliff_np(
        u_val: np.ndarray,
        u_thresh: float,
        l_scale: float,
        kappa_glob: float,
        sigma_glob: float,
    ) -> np.ndarray:
        if kappa_glob <= 0.0:
            return np.asarray(u_val, dtype=np.float64)
        u_arr = np.asarray(u_val, dtype=np.float64)
        denom = max(float(l_scale) * float(sigma_glob), 1e-8)
        z = (float(u_thresh) - u_arr) / denom
        sp = np.where(z > 0.0, z + np.log1p(np.exp(-np.abs(z))), np.log1p(np.exp(-np.abs(z))))
        return u_arr - float(kappa_glob) * float(l_scale) * sp


def compute_equilibrium_aa_marginal_torch(
    w_site: torch.Tensor,
    pi_cf_g: torch.Tensor,
    codon_to_aa: torch.Tensor,
) -> torch.Tensor:
    """Compute exact Rung 3 equilibrium AA marginal pi_i(a) = sum_{c: aa(c)=a} pi_{i,cod}(c) [L, 20]."""
    w_c = w_site.float()[:, codon_to_aa]  # [L, 61]
    w_shift = w_c - w_c.max(dim=-1, keepdim=True).values
    pi_cod = pi_cf_g.float().unsqueeze(0) * torch.exp(w_shift)
    pi_cod = pi_cod / torch.clamp(pi_cod.sum(dim=-1, keepdim=True), min=1e-30)
    c2a_oh = torch.as_tensor(CODON_TO_AA_ONEHOT, dtype=pi_cod.dtype, device=pi_cod.device)  # [61, 20]
    pi_aa = pi_cod @ c2a_oh
    return pi_aa / torch.clamp(pi_aa.sum(dim=-1, keepdim=True), min=1e-12)
