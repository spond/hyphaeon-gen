#!/usr/bin/env python3
"""Comprehensive Empirical Verification & Review Control Suite (Steven Weaver White-Glove Audit):
  1. CR1: Sequence-Weighting Fairness & EB-Dirichlet Recalibration across 4 weighting schemes:
     - `leaf_ref_acl` (package central-leaf-referenced formula, disclosing N_eff)
     - `midpoint_nj_acl` (true midpoint-rooted Neighbor-Joining tree covariance Sigma = M^T diag(b) M + 2% ridge)
     - `henikoff` (Henikoff & Henikoff 1994 position-based weights)
     - `uniform` (equal weights over observed taxa)
     Calibrates EB-Dirichlet (2p & 5p) strictly on 64 training alignments (validated on 64 validation alignments)
     for each weighting scheme, and evaluates Full-Tree LogL / BIC / AICc / Sister Cherries + strictly split-first
     context-only `LCO_strict` across Test-100 (78 <30%-ID clusters) with 5,000-rep cluster bootstrap 95% CIs.
  2. CR4: Strictly Split-First Context-Only `LCO_strict` on Test-100 (78 clusters) for Rung 4 (`Sparse-J`) and
     `Static-Medoid R4` (0/100 target-clade medoid overlap; context-only F3x4, K=4 ESM-2 marginals & contacts,
     Aeon/MSA APC co-evolution graph, Rung 3, and Rung 4), evaluated both via exact Felsenstein `log P(Y_out | Y_in)`
     for `Static-Medoid R4` and 64-bridge Hobolth-Stone coupled path integrals on held-out clade sister cherries.
  3. CR2, CR7, MJ9, MJ16, MJ19, MJ24: Complete ProteinGym69 (1,840,084 variants) & EpistasisBench50 (50,812 doubles)
     controls:
     - Adds `rung3_blind_acl_eb` (Rung 3 + Blind ACL-EB with J_ij = 0) and `rank6_blind_midpoint_nj_acl_eb`
     - Exact pairwise sequence identity against all 15,053 TOGA (`train`/`val`/`test`) and `HyphAeon v1` pretraining
       proteins, evaluating `strict_toga_trainval_disjoint_lt30`, `strict_toga_and_hyphaeon_v1_disjoint_lt30`,
       and `non_mammalian` cohorts alongside `all_69`, `dev_22`, and `holdout_47` (`holdout_a_24` + `confirm_b_23`)
     - Matched 9-group depth trajectory (`k = 1, 2, 3, 4, 5+`) alongside full `[67, 67, 10, 10, 9]` group counts
     - Consistent 5,000-rep hierarchical Selection-Balanced, UniProt-Selection (67-group), and Pure-UniProt (66-target)
       bootstraps for both damped and undamped `Blind ACL-EB` and `Rung 3 + Blind ACL-EB`
     - EpistasisBench50 direct ESM-2 contact baseline (`rung4b_ref`), Tsuboyama-31 vs Non-Tsuboyama-19, and
       conditional vs unconditional contact-retention rates.
  4. CR3, CR4, CR6: 1,129-Alignment (`517`-Cluster) LCO Decomposition with 5,000-rep `517`-Cluster Bootstraps,
     `HyphAeon v1`-Disjoint Stratifications (`LCO-1129`, `30-Gene` Foldability, `ClinVar`), and 100% Carrier-Free
     (`K=4 ESM-2` + Contacts + Co-evo) Gene-Cluster-Bootstrapped Mammalian CPD Audit (`476` all / `28` unseen).
  5. MJ8: Exact 3,721 x 3,721 Matrix-Exponential vs 4,096-Bridge Verification on Promoted Rank-6 Checkpoint
     (`0bee3f8...`, `TPK1` `Lys169-Glu230` & `Gln26-Ala129`).
  6. MJ1, MJ18: Cross-Kingdom Pinion `435`-Clade `S9` & `257`-Clade `rbcL` Paired `R4 - R3` Bootstraps +
     `SARS-CoV-2 Spike` Pure `Delta E` vs `log_selection` Audit.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import concurrent.futures
import csv
import ctypes
import gzip
import hashlib
import importlib
import io
import json
import math
import multiprocessing as mp
import pickle
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import spearmanr, ttest_1samp, wilcoxon

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = (
    PAPER_DIR.parent
    if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir()
    else (PAPER_DIR.parent / "hyphaeon-gen")
)
ROOT = REPO_ROOT.parent

for _p in (SCRIPTS_DIR, REPO_ROOT / "src"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _paper_contracts import dump_strict_json, load_strict_json, preflight_require_paths  # noqa: E402
from hyphaeon_gen.aeon_backbone import PhyloAxialTransformer  # noqa: E402
from hyphaeon_gen.esm2_priors import (  # noqa: E402
    apc_correct_torch,
    extract_k4_esm2_and_graph,
    infer_medoids_esm2_fp32,
    load_esm2_650m_context,
    phylo_coevo_matrix,
    whiten_mat,
    zscore_long_range,
)
from hyphaeon_gen.inference import load_hyphaeon_gen, prepare_alignment_bundle  # noqa: E402
from hyphaeon_gen.primitives import (  # noqa: E402
    AA_ORDER,
    AA_TO_IDX,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    HyphAeonGenV4Rung3,
    NSYN_MASK_ALL,
    SYN_MASK_ALL,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_invariant_mds_coordinates,
    compute_site_acl_tree_weights,
    compute_site_teff,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    sample_lco_clade_split,
    select_k_dispersed_medoids,
)
from hyphaeon_gen.sparsej import SparseJRung4Head  # noqa: E402
from run_tpk1_mg94_ladder import (  # noqa: E402
    CODON_TO_AA_IDX,
    auprc_score,
    auroc_score,
)

m2_base = None
infer_full_gene_sparsej_landscape = None
build_gene_rung4_stageb_record = None
sample_gene_bridges_v4_cpu = None
eval_path_integral_sparsej_gene = None
prune_record_graph_inplace = None
SparseJRung4Rank6Head = None
install_numpy_pickle_shim = None


def _ensure_external_helpers(toga_root: Path) -> None:
    global m2_base, infer_full_gene_sparsej_landscape
    global build_gene_rung4_stageb_record, sample_gene_bridges_v4_cpu
    global eval_path_integral_sparsej_gene, prune_record_graph_inplace
    global SparseJRung4Rank6Head, install_numpy_pickle_shim
    if m2_base is not None:
        return
    for _cand in (
        toga_root / "aeon_src",
        toga_root / "v4_overnight" / "m2",
        toga_root / "v4_overnight" / "m3",
        toga_root / "v4_overnight",
        toga_root / "v4",
        toga_root / "v4_rank6_distill",
        toga_root / "scripts",
        toga_root,
    ):
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
    m2_base = importlib.import_module("run_100gene_phylo_baselines_m2")
    infer_full_gene_sparsej_landscape = importlib.import_module(
        "m3_eval_sparsej_all"
    ).infer_full_gene_sparsej_landscape
    s2b = importlib.import_module("m3_v4_step2b_train_rung4")
    build_gene_rung4_stageb_record = s2b.build_gene_rung4_stageb_record
    sample_gene_bridges_v4_cpu = s2b.sample_gene_bridges_v4_cpu
    tr4 = importlib.import_module("m3_train_rung4_sparsej")
    eval_path_integral_sparsej_gene = tr4.eval_path_integral_sparsej_gene
    prune_record_graph_inplace = tr4.prune_record_graph_inplace
    r6p = importlib.import_module("rank6_distill_primitives")
    SparseJRung4Rank6Head = r6p.SparseJRung4Rank6Head
    install_numpy_pickle_shim = r6p.install_numpy_pickle_shim


# =============================================================================
# Pure-NumPy / SciPy Correlation & AUROC Helpers (Zero sklearn dependency)
# =============================================================================
def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    r = float(spearmanr(x, y).correlation)
    return 0.0 if (not math.isfinite(r)) else r


def safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(labels) < 4:
        return 0.5
    v = auroc_score(np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64))
    if v is None or not math.isfinite(float(v)):
        return 0.5
    return float(v)


# =============================================================================
# Sequence-Weighting Schemes (CR1): Leaf-Ref ACL, Midpoint-NJ ACL, Henikoff, Uniform
# =============================================================================
def build_midpoint_nj_covariance(
    dist_mat: np.ndarray,
    enc_codons: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build exact PSD midpoint-rooted Neighbor-Joining phylogenetic covariance Sigma [N, N].

    Sigma_{ab} = d_tree(mid_root, MRCA(a, b)) = sum_e b_e M_{e,a} M_{e,b} >= 0,
    with Sigma_{aa} = d_tree(mid_root, a) > 0 for every leaf on any non-degenerate tree.
    """
    N = int(dist_mat.shape[0])
    if N == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if N == 1:
        return np.ones((1, 1), dtype=np.float64)
    if N == 2:
        h = max(0.5 * float(dist_mat[0, 1]), 1e-4)
        return np.array([[h, 0.0], [0.0, h]], dtype=np.float64)

    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dist_mat.astype(np.float64), enc_codons=enc_codons)
    # Build unrooted undirected tree by merging root_id's two outgoing branches
    u_adj: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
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

    # Exact tree diameter between leaves [0..N-1] via two iterative DFS passes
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
        best_leaf = max(range(N), key=lambda lf: (round(dist_u.get(lf, -1.0), 10), -lf))
        return best_leaf, dist_u.get(best_leaf, 0.0), parent

    leaf_a, _, _ = _farthest_leaf(0)
    leaf_b, diam, par_from_a = _farthest_leaf(leaf_a)

    if diam <= 1e-12:
        return np.eye(N, dtype=np.float64) * 1e-4

    # Reconstruct path leaf_a -> ... -> leaf_b and locate exact midpoint at 0.5 * diam
    path_edges: List[Tuple[int, int, float]] = []
    cur = leaf_b
    while cur != leaf_a:
        p_node, bl = par_from_a[cur]
        path_edges.append((p_node, cur, bl))
        cur = p_node
    path_edges.reverse()

    half_d = 0.5 * diam
    acc_d = 0.0
    mid_root = n_nodes + 1
    split_u, split_v, split_bu, split_bv = path_edges[0][0], path_edges[0][1], 0.0, path_edges[0][2]
    for u_e, v_e, bl_e in path_edges:
        if acc_d + bl_e >= half_d - 1e-15:
            rem = max(half_d - acc_d, 0.0)
            split_u, split_v = u_e, v_e
            split_bu = min(rem, bl_e)
            split_bv = max(bl_e - split_bu, 0.0)
            break
        acc_d += bl_e

    # Insert mid_root on undirected edge (split_u, split_v)
    u_adj[split_u] = [(nb, bl) for nb, bl in u_adj[split_u] if nb != split_v]
    u_adj[split_v] = [(nb, bl) for nb, bl in u_adj[split_v] if nb != split_u]
    u_adj[mid_root] = [(split_u, split_bu), (split_v, split_bv)]
    u_adj[split_u].append((mid_root, split_bu))
    u_adj[split_v].append((mid_root, split_bv))

    # Root directed tree at mid_root and accumulate Sigma = M^T diag(b) M
    dir_ch: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    vis = {mid_root}
    post: List[int] = []
    stk2 = [mid_root]
    while stk2:
        u = stk2.pop()
        post.append(u)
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
    M = np.stack(edge_masks, axis=0)  # [E, N]
    b = np.asarray(edge_bls, dtype=np.float64)  # [E]
    Sigma = (M.T * b[None, :]) @ M
    Sigma = 0.5 * (Sigma + Sigma.T)
    return Sigma


def compute_midpoint_nj_acl_weights(
    dist_mat: np.ndarray,
    valid_mask_LxN: np.ndarray,
    eps_rel: float = 0.02,
    enc_codons: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute midpoint-rooted Neighbor-Joining ACL tree weights [L, N] over non-gapped taxa."""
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


def compute_henikoff_site_weights(
    enc_aas: np.ndarray,
    valid_mask_LxN: np.ndarray,
) -> np.ndarray:
    """Compute Henikoff & Henikoff (1994) position-based sequence weights restricted to observed taxa per site."""
    L, N = valid_mask_LxN.shape
    if N == 0:
        return np.zeros((L, 0), dtype=np.float64)
    w_seq = np.zeros(N, dtype=np.float64)
    for i in range(L):
        obs_t = np.nonzero(valid_mask_LxN[i] & (enc_aas[i] < 20))[0]
        if obs_t.size == 0:
            continue
        col = enc_aas[i, obs_t]
        cnts = np.bincount(col, minlength=20)
        r_i = float(np.sum(cnts > 0))
        w_seq[obs_t] += 1.0 / (r_i * cnts[col].astype(np.float64))
    if float(np.sum(w_seq)) <= 1e-15:
        w_seq = np.ones(N, dtype=np.float64)
    w_seq /= float(np.sum(w_seq))

    out = valid_mask_LxN.astype(np.float64) * w_seq[None, :]
    rs = out.sum(axis=1, keepdims=True)
    ok = rs[:, 0] > 1e-15
    out[ok] /= rs[ok]
    if np.any(~ok):
        cnt = np.maximum(valid_mask_LxN[~ok].sum(axis=1, keepdims=True), 1.0)
        out[~ok] = valid_mask_LxN[~ok].astype(np.float64) / cnt
    return out


def compute_uniform_site_weights(valid_mask_LxN: np.ndarray) -> np.ndarray:
    L, N = valid_mask_LxN.shape
    if N == 0:
        return np.zeros((L, 0), dtype=np.float64)
    out = valid_mask_LxN.astype(np.float64)
    rs = out.sum(axis=1, keepdims=True)
    ok = rs[:, 0] > 1e-15
    out[ok] /= rs[ok]
    if np.any(~ok):
        out[~ok] = 1.0 / float(N)
    return out


def compute_scheme_weights(
    scheme: str,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    valid_LxN: np.ndarray,
) -> np.ndarray:
    if scheme == "leaf_ref_acl":
        return compute_site_acl_tree_weights(dist_mat, valid_LxN, eps_rel=0.02, enc_codons=enc_codons)
    if scheme == "midpoint_nj_acl":
        return compute_midpoint_nj_acl_weights(dist_mat, valid_LxN, eps_rel=0.02, enc_codons=enc_codons)
    if scheme == "henikoff":
        return compute_henikoff_site_weights(enc_aas, valid_LxN)
    if scheme == "uniform":
        return compute_uniform_site_weights(valid_LxN)
    raise ValueError(f"Unknown weighting scheme: {scheme}")


def compute_w_esm_np(f_esm: np.ndarray, pi_aa: np.ndarray) -> np.ndarray:
    log_pi = np.log(np.maximum(pi_aa.astype(np.float64), 1e-12))
    raw = f_esm.astype(np.float64) - log_pi[None, :]
    return raw - raw.mean(axis=-1, keepdims=True)


def precompute_eb_site_stats_scheme(
    scheme: str,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    f_esm: np.ndarray,
    pi_aa: np.ndarray,
    beta_0: float,
) -> Dict[str, Any]:
    L, N = enc_codons.shape
    valid_LxN = enc_codons < 61
    if N > 0:
        w_mat = compute_scheme_weights(scheme, enc_codons, enc_aas, dist_mat.astype(np.float64), valid_LxN)
        teff = compute_site_teff(dist_mat.astype(np.float64), valid_LxN, enc_codons=enc_codons).astype(np.float64)
    else:
        w_mat = np.zeros((L, 0), dtype=np.float64)
        teff = np.zeros(L, dtype=np.float64)

    p_emp = np.zeros((L, 20), dtype=np.float64)
    for a_idx in range(20):
        mask_a = (enc_aas == a_idx) & valid_LxN
        if np.any(mask_a):
            p_emp[:, a_idx] = np.sum(w_mat * mask_a, axis=1)
    row_s = p_emp.sum(axis=1, keepdims=True)
    has_obs = row_s[:, 0] > 1e-12
    p_emp[has_obs] /= row_s[has_obs]

    # Weight diagnostics: sitewise N_eff and polymorphic site Shannon entropy
    site_neff = 1.0 / np.maximum(np.sum(w_mat * w_mat, axis=1), 1e-12)
    poly_ents: List[float] = []
    for i in range(L):
        obs_col = enc_aas[i, valid_LxN[i] & (enc_aas[i] < 20)]
        if np.unique(obs_col).size >= 2:
            pi_row = p_emp[i][p_emp[i] > 1e-15]
            poly_ents.append(float(-np.sum(pi_row * np.log(pi_row))))

    w_esm = compute_w_esm_np(f_esm, pi_aa)
    log_p0 = np.log(np.maximum(pi_aa, 1e-12))[None, :] + float(beta_0) * w_esm
    log_p0 -= np.max(log_p0, axis=1, keepdims=True)
    p0 = np.exp(log_p0)
    p0 /= p0.sum(axis=1, keepdims=True)
    if np.any(~has_obs):
        p_emp[~has_obs] = p0[~has_obs]
        teff[~has_obs] = 0.0

    return {
        "w_esm": w_esm,
        "p0": p0,
        "p_acl": p_emp,
        "teff": np.maximum(teff, 0.0),
        "log_pi_aa": np.log(np.maximum(pi_aa, 1e-12)),
        "mean_site_neff": float(np.mean(site_neff[has_obs])) if np.any(has_obs) else 1.0,
        "mean_polymorphic_entropy": float(np.mean(poly_ents)) if poly_ents else 0.0,
        "n_polymorphic_sites": len(poly_ents),
    }


def build_eb_w_site(
    stats: Dict[str, Any],
    beta_prior: float,
    gamma_eb: float,
    tau_eb: float,
    alpha_eb: float,
    additive_reviewer_form: bool = False,
) -> np.ndarray:
    T = stats["teff"][:, None]
    eta = T / (T + float(tau_eb))
    n_weighted = T * stats["p_acl"]
    if additive_reviewer_form:
        post_num = np.maximum(n_weighted + float(alpha_eb) * stats["p0"], 1e-30)
        term = np.log(post_num) - stats["log_pi_aa"][None, :]
        term -= term.mean(axis=1, keepdims=True)
        w = float(beta_prior) * stats["w_esm"] + eta * float(gamma_eb) * term
    else:
        p_post = np.maximum(n_weighted + float(alpha_eb) * stats["p0"], 1e-30) / np.maximum(
            T + float(alpha_eb), 1e-30
        )
        log_odds_post = np.log(p_post) - stats["log_pi_aa"][None, :]
        log_odds_post -= log_odds_post.mean(axis=1, keepdims=True)
        dh_eb = float(gamma_eb) * log_odds_post - float(beta_prior) * stats["w_esm"]
        w = float(beta_prior) * stats["w_esm"] + eta * dh_eb
    return w - w.mean(axis=1, keepdims=True)


def eval_lco_cond_ll_f64(
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_vec: np.ndarray,
    c_tree: float,
    Qs: np.ndarray,
    Qn: np.ndarray,
    pi_cf: np.ndarray,
    leaf_liks_sub: np.ndarray,
    leaf_liks_in: np.ndarray,
    tree_spec: Dict[str, Any],
    m_max: float = 15.0,
) -> float:
    Q_b, pi_b, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, w_site, alpha_vec, omega_vec, m_max=m_max)
    sq, isq, ev, vc = m2_base.eigh_site_batch_f64(Q_b, pi_b)
    ll_sub = float(
        m2_base.felsenstein_heterog_from_eigh_f64(pi_b, sq, isq, ev, vc, c_tree, leaf_liks_sub, tree_spec).sum()
    )
    ll_in = float(
        m2_base.felsenstein_heterog_from_eigh_f64(pi_b, sq, isq, ev, vc, c_tree, leaf_liks_in, tree_spec).sum()
    )
    return ll_sub - ll_in


_CAL_G: Dict[str, Any] = {}


def _init_calib_worker(toga_root_str: str, pkl_path: str) -> None:
    torch.set_num_threads(1)
    _ensure_external_helpers(Path(toga_root_str))
    with open(pkl_path, "rb") as fh:
        train_recs, val_recs = pickle.load(fh)
    for recs in (train_recs, val_recs):
        for r in recs:
            base_ll = m2_base.prepare_nj_leaf_liks_f64(r.pop("cod_u8").astype(np.int64))
            r["ll_in"] = np.where(r.pop("in_m")[:, None, None], base_ll, 1.0)
            r["ll_sub"] = np.where(r.pop("sub_m")[:, None, None], base_ll, 1.0)
    _CAL_G["train"] = train_recs
    _CAL_G["val"] = val_recs


def _score_calib_worker(args_tup) -> Tuple[float, int]:
    split_key, rec_idx, scheme, beta_p, gamma_e, tau_e, alpha_e, om_e, add_form, c0, m_max = args_tup
    r = _CAL_G[split_key][int(rec_idx)]
    st = r["stats_by_scheme"][scheme]
    L = st["w_esm"].shape[0]
    w_eb = build_eb_w_site(st, beta_p, gamma_e, tau_e, alpha_e, additive_reviewer_form=add_form)
    ll = eval_lco_cond_ll_f64(
        w_eb,
        np.ones(L, dtype=np.float64),
        np.full(L, float(om_e), dtype=np.float64),
        c0,
        r["Qs"],
        r["Qn"],
        r["pi_cf"],
        r["ll_sub"],
        r["ll_in"],
        r["tree_spec"],
        m_max=m_max,
    )
    return ll, int(r["n_out"])


def load_and_calibrate_eb_all_schemes(
    data_dir: Path,
    esm_k4_dir: Path,
    cal: Dict[str, Any],
    m_max: float,
    n_workers: int,
) -> Dict[str, Any]:
    """Load 64 train + 64 val genes directly from TOGA shards and calibrate EB-2p & EB-5p for all 4 weight schemes."""
    t0 = time.perf_counter()
    schemes = ("leaf_ref_acl", "midpoint_nj_acl", "henikoff", "uniform")
    with gzip.open(data_dir / "manifest.json.gz", "rt", encoding="utf-8") as fh:
        man = json.load(fh)

    tr_sh = next(sh for sh in man["shards"] if sh["split"] == "train" and sh["shard"] == "train_shard_000.npz")
    va_sh = next(sh for sh in man["shards"] if sh["split"] == "val" and sh["shard"] == "val_shard_000.npz")

    def _build_recs(sh_obj: dict, limit: int = 64) -> List[dict]:
        sname = sh_obj["shard"]
        sq = np.load(data_dir / "shards" / sname)
        ek = np.load(esm_k4_dir / f"esm2_k4_{sname}")
        out = []
        for g in sh_obj["genes"][:limit]:
            gid = str(g["gene_id"])
            p = f"g{g['local_idx']:03d}_"
            cod = sq[p + "enc_codons"].astype(np.int64)
            aas = sq[p + "enc_aas"].astype(np.int64)
            dmat = sq[p + "dist_mat"].astype(np.float64)
            f_esm = ek[p + "f_esm"].astype(np.float32)
            L, N = cod.shape
            root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
            tspec = compile_level_tree(root_id, ch_map, N, n_nodes)
            seed = int(hashlib.md5(gid.encode("utf-8")).hexdigest()[:8], 16)
            in_idx, out_idx = sample_lco_clade_split(
                tspec, dmat, np.random.default_rng(seed), n_in_min=36, n_in_max=36, n_out_min=12, n_out_max=16
            )
            cod_in = cod[:, in_idx]
            aas_in = aas[:, in_idx]
            dmat_in = dmat[np.ix_(in_idx, in_idx)]
            pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod_in, pseudocount=1e-3)
            _, Qs, Qn, _ = build_multihit_qmut(
                pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
            )
            in_m = np.zeros(N, dtype=bool)
            in_m[in_idx] = True
            sub_m = in_m.copy()
            sub_m[out_idx] = True
            n_out = max(1, int(np.sum(cod[:, out_idx] < 61)))
            stats_by_scheme = {
                sc: precompute_eb_site_stats_scheme(sc, cod_in, aas_in, dmat_in, f_esm, pi_aa, float(cal["beta_0"]))
                for sc in schemes
            }
            out.append(
                {
                    "gene_id": gid,
                    "L": L,
                    "n_out": n_out,
                    "Qs": Qs,
                    "Qn": Qn,
                    "pi_cf": pi_cf,
                    "tree_spec": tspec,
                    "cod_u8": cod.astype(np.uint8),
                    "in_m": in_m,
                    "sub_m": sub_m,
                    "stats_by_scheme": stats_by_scheme,
                }
            )
        sq.close()
        ek.close()
        return out

    train_recs = _build_recs(tr_sh, 64)
    val_recs = _build_recs(va_sh, 64)
    print(f"  [CR1] Built 64 train + 64 val calibration records ({time.perf_counter()-t0:.1f}s)", flush=True)
    b0 = float(cal["beta_0"])
    c0 = float(cal["c_tree"])

    calib_out: Dict[str, Any] = {}
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tf_pkl:
        tmp_pkl_p = tf_pkl.name
        pickle.dump((train_recs, val_recs), tf_pkl, protocol=pickle.HIGHEST_PROTOCOL)

    ctx = mp.get_context("spawn")
    try:
      with ctx.Pool(
        processes=min(n_workers, 24),
        initializer=_init_calib_worker,
        initargs=(str(data_dir.parent), tmp_pkl_p),
      ) as pool:

        def score_split(
            split_key: str,
            n_recs: int,
            sc: str,
            bp: float,
            gm: float,
            tau: float,
            al: float,
            om: float,
            add_f: bool,
        ) -> float:
            pairs = pool.map(
                _score_calib_worker,
                [(split_key, i_r, sc, bp, gm, tau, al, om, add_f, c0, m_max) for i_r in range(n_recs)],
            )
            return sum(p[0] for p in pairs) / max(sum(p[1] for p in pairs), 1)

        r2a_tr = score_split("train", len(train_recs), "midpoint_nj_acl", b0, 0.0, 1.0, 1.0, 1.0, False)
        r2a_va = score_split("val", len(val_recs), "midpoint_nj_acl", b0, 0.0, 1.0, 1.0, 1.0, False)
        calib_out["rung2a_train64_lco_ll"] = r2a_tr
        calib_out["rung2a_val64_lco_ll"] = r2a_va

        # Grid + Nelder-Mead per scheme so NO scheme inherits another scheme's degenerate initialization
        grid_taus = [0.03, 0.50, 5.0]
        grid_alphas = [0.5, 2.5, 10.0]

        for sc in schemes:
            best_2p_conj_grid = (-1e30, 0.50, 2.5)
            best_2p_add_grid = (-1e30, 2.50, 1.0)
            for gt in grid_taus:
                for ga in grid_alphas:
                    v_c = score_split("train", len(train_recs), sc, b0, 1.0, gt, ga, 1.0, False)
                    if v_c > best_2p_conj_grid[0]:
                        best_2p_conj_grid = (v_c, gt, ga)
                    v_a = score_split("train", len(train_recs), sc, b0, 1.0, gt, ga, 1.0, True)
                    if v_a > best_2p_add_grid[0]:
                        best_2p_add_grid = (v_a, gt, ga)

            res_c = minimize(
                lambda x: -score_split(
                    "train",
                    len(train_recs),
                    sc,
                    b0,
                    1.0,
                    math.exp(float(np.clip(x[0], -4.0, 4.0))),
                    math.exp(float(np.clip(x[1], -3.0, 4.5))),
                    1.0,
                    False,
                ),
                np.array([math.log(best_2p_conj_grid[1]), math.log(best_2p_conj_grid[2])], dtype=np.float64),
                method="Nelder-Mead",
                options={"maxiter": 10, "xatol": 2e-2, "fatol": 1.5e-4},
            )
            tau_c = math.exp(float(np.clip(res_c.x[0], -4.0, 4.0)))
            alp_c = math.exp(float(np.clip(res_c.x[1], -3.0, 4.5)))
            val_c = score_split("val", len(val_recs), sc, b0, 1.0, tau_c, alp_c, 1.0, False)

            res_a = minimize(
                lambda x: -score_split(
                    "train",
                    len(train_recs),
                    sc,
                    b0,
                    1.0,
                    math.exp(float(np.clip(x[0], -4.0, 4.5))),
                    math.exp(float(np.clip(x[1], -3.0, 5.0))),
                    1.0,
                    True,
                ),
                np.array([math.log(best_2p_add_grid[1]), math.log(best_2p_add_grid[2])], dtype=np.float64),
                method="Nelder-Mead",
                options={"maxiter": 10, "xatol": 2e-2, "fatol": 1.5e-4},
            )
            tau_a = math.exp(float(np.clip(res_a.x[0], -4.0, 4.5)))
            alp_a = math.exp(float(np.clip(res_a.x[1], -3.0, 5.0)))
            val_a = score_split("val", len(val_recs), sc, b0, 1.0, tau_a, alp_a, 1.0, True)

            x0_5 = np.array([math.log(0.40), math.log(0.85), math.log(tau_c), math.log(alp_c), math.log(1.0)], dtype=np.float64)
            res_5 = minimize(
                lambda x: -score_split(
                    "train",
                    len(train_recs),
                    sc,
                    math.exp(float(np.clip(x[0], -2.8, 1.5))),
                    math.exp(float(np.clip(x[1], -2.0, 1.5))),
                    math.exp(float(np.clip(x[2], -4.0, 4.0))),
                    math.exp(float(np.clip(x[3], -3.0, 4.5))),
                    math.exp(float(np.clip(x[4], -1.5, 1.0))),
                    False,
                ),
                x0_5,
                method="Nelder-Mead",
                options={"maxiter": 12, "xatol": 2e-2, "fatol": 1.5e-4},
            )
            bp5, gm5, tau5, al5, om5 = [
                math.exp(float(np.clip(res_5.x[0], -2.8, 1.5))),
                math.exp(float(np.clip(res_5.x[1], -2.0, 1.5))),
                math.exp(float(np.clip(res_5.x[2], -4.0, 4.0))),
                math.exp(float(np.clip(res_5.x[3], -3.0, 4.5))),
                math.exp(float(np.clip(res_5.x[4], -1.5, 1.0))),
            ]
            val_5 = score_split("val", len(val_recs), sc, bp5, gm5, tau5, al5, om5, False)

            eb2_best = (
                {
                    "beta_prior": b0,
                    "gamma_eb": 1.0,
                    "tau_eb": tau_c,
                    "alpha_eb": alp_c,
                    "omega_eb": 1.0,
                    "additive_reviewer_form": False,
                    "train64_lco_ll": -float(res_c.fun),
                    "val64_lco_ll": val_c,
                }
                if val_c >= val_a
                else {
                    "beta_prior": b0,
                    "gamma_eb": 1.0,
                    "tau_eb": tau_a,
                    "alpha_eb": alp_a,
                    "omega_eb": 1.0,
                    "additive_reviewer_form": True,
                    "train64_lco_ll": -float(res_a.fun),
                    "val64_lco_ll": val_a,
                }
            )
            print(f"  [CR1] Scheme {sc}: eb2_val={eb2_best['val64_lco_ll']:.4f}, eb5_val={val_5:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
            calib_out[sc] = {
                "eb_2p_best": eb2_best,
                "eb_2p_conjugate_val64_ll": val_c,
                "eb_2p_additive_val64_ll": val_a,
                "eb_5p": {
                    "beta_prior": bp5,
                    "gamma_eb": gm5,
                    "tau_eb": tau5,
                    "alpha_eb": al5,
                    "omega_eb": om5,
                    "additive_reviewer_form": False,
                    "train64_lco_ll": -float(res_5.fun),
                    "val64_lco_ll": val_5,
                },
            }
            print(
                f"  [EB Calib {sc:16s}] val64: EB-2p={eb2_best['val64_lco_ll']:.5f} (tau={eb2_best['tau_eb']:.3f}, alpha={eb2_best['alpha_eb']:.3f}) | "
                f"EB-5p={val_5:.5f} (beta={bp5:.3f}, gamma={gm5:.3f}, tau={tau5:.3f}, alpha={al5:.3f}, om={om5:.3f})",
                flush=True,
            )
    finally:
        try:
            os.unlink(tmp_pkl_p)
        except OSError:
            pass

    calib_out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return calib_out


def _init_m2_only(toga_root_str: str) -> None:
    torch.set_num_threads(1)
    _ensure_external_helpers(Path(toga_root_str))


# =============================================================================
# Block 1 & Block 2 Worker: Test-100 Weighting Fairness + Rung 4 LCO_strict
# =============================================================================
def _test100_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    _ensure_external_helpers(Path(job["toga_root"]))
    bidx = int(job["bundle_idx"])
    gid = str(job["gene_id"])
    cid = int(job["cluster_id"])
    cod = job["enc_codons"].astype(np.int64)
    aas = job["enc_aas"].astype(np.int64)
    dmat = job["dist_mat"].astype(np.float64)
    f_esm_full = job["f_esm_full"].astype(np.float32)
    cal = job["cal"]
    m_max = float(job["m_max"])
    eb_calib = job["eb_calib"]

    L, N = cod.shape
    n_obs = int(np.sum(cod < 61))
    ones_L = np.ones(L, dtype=np.float64)

    pi_pos_full, pi_cf_full, pi_aa_full = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    _, Qs_full, Qn_full, _ = build_multihit_qmut(
        pi_pos_full, pi_cf_full, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    leaf_liks = m2_base.prepare_nj_leaf_liks_f64(cod)
    cherries_all = m2_base.extract_sister_cherries_from_nj(ch_map, N, dmat)

    in_idx = job["in_idx"]
    out_idx = job["out_idx"]
    out_set = set(int(x) for x in out_idx.tolist())
    in_m = np.zeros(N, dtype=bool)
    in_m[in_idx] = True
    sub_m = in_m.copy()
    sub_m[out_idx] = True
    ll_in = np.where(in_m[:, None, None], leaf_liks, 1.0)
    ll_sub = np.where(sub_m[:, None, None], leaf_liks, 1.0)
    n_out_obs = max(1, int(np.sum(cod[:, out_idx] < 61)))

    cod_in = cod[:, in_idx]
    aas_in = aas[:, in_idx]
    dmat_in = dmat[np.ix_(in_idx, in_idx)]
    pi_pos_in, pi_cf_in, pi_aa_in = compute_empirical_cf3x4(cod_in, pseudocount=1e-3)
    _, Qs_in, Qn_in, _ = build_multihit_qmut(
        pi_pos_in, pi_cf_in, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    c_cal = float(cal["c_tree"])

    # 1) Full-tree + LCO_strict across all 4 weighting schemes
    schemes = ("leaf_ref_acl", "midpoint_nj_acl", "henikoff", "uniform")
    scheme_res: Dict[str, Any] = {}
    for sc in schemes:
        st_full = precompute_eb_site_stats_scheme(sc, cod, aas, dmat, f_esm_full, pi_aa_full, float(cal["beta_0"]))
        st_in = precompute_eb_site_stats_scheme(
            sc, cod_in, aas_in, dmat_in, job["f_esm_in"], pi_aa_in, float(cal["beta_0"])
        )
        c2 = eb_calib[sc]["eb_2p_best"]
        c5 = eb_calib[sc]["eb_5p"]

        w2_full = build_eb_w_site(
            st_full, c2["beta_prior"], c2["gamma_eb"], c2["tau_eb"], c2["alpha_eb"], c2["additive_reviewer_form"]
        )
        w5_full = build_eb_w_site(st_full, c5["beta_prior"], c5["gamma_eb"], c5["tau_eb"], c5["alpha_eb"], False)

        # 1-scalar lambda MLE on full tree for EB-2p and EB-5p
        Q2, pi2, _ = m2_base.build_site_ctmc_batch_f64(Qs_full, Qn_full, pi_cf_full, w2_full, ones_L, ones_L, m_max=m_max)
        sq2, isq2, ev2, vc2 = m2_base.eigh_site_batch_f64(Q2, pi2)
        r_l2 = minimize_scalar(
            lambda lc: -float(
                m2_base.felsenstein_heterog_from_eigh_f64(pi2, sq2, isq2, ev2, vc2, math.exp(float(lc)), leaf_liks, tree_spec).sum()
            ),
            bounds=(math.log(0.05), math.log(15.0)),
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 40},
        )
        lam2 = math.exp(float(r_l2.x))
        ll2 = -float(r_l2.fun)
        ch2 = m2_base.eval_sister_cherries_site_indep_f64(pi2, sq2, isq2, ev2, vc2, lam2, cod, cherries_all)
        ic2 = m2_base._info_criteria(ll2, 1, n_obs, L)

        om5_full = np.full(L, float(c5["omega_eb"]), dtype=np.float64)
        Q5, pi5, _ = m2_base.build_site_ctmc_batch_f64(Qs_full, Qn_full, pi_cf_full, w5_full, ones_L, om5_full, m_max=m_max)
        sq5, isq5, ev5, vc5 = m2_base.eigh_site_batch_f64(Q5, pi5)
        r_l5 = minimize_scalar(
            lambda lc: -float(
                m2_base.felsenstein_heterog_from_eigh_f64(pi5, sq5, isq5, ev5, vc5, math.exp(float(lc)), leaf_liks, tree_spec).sum()
            ),
            bounds=(math.log(0.05), math.log(15.0)),
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 40},
        )
        lam5 = math.exp(float(r_l5.x))
        ll5 = -float(r_l5.fun)
        ch5 = m2_base.eval_sister_cherries_site_indep_f64(pi5, sq5, isq5, ev5, vc5, lam5, cod, cherries_all)
        ic5 = m2_base._info_criteria(ll5, 1, n_obs, L)

        # Strictly split-first context-only LCO_strict
        w2_in = build_eb_w_site(
            st_in, c2["beta_prior"], c2["gamma_eb"], c2["tau_eb"], c2["alpha_eb"], c2["additive_reviewer_form"]
        )
        w5_in = build_eb_w_site(st_in, c5["beta_prior"], c5["gamma_eb"], c5["tau_eb"], c5["alpha_eb"], False)
        lco2 = eval_lco_cond_ll_f64(w2_in, ones_L, ones_L, c_cal, Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max)
        lco5 = eval_lco_cond_ll_f64(w5_in, ones_L, om5_full, c_cal, Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max)

        scheme_res[sc] = {
            "mean_site_neff_full64": st_full["mean_site_neff"],
            "mean_site_neff_ctx36": st_in["mean_site_neff"],
            "mean_poly_entropy_full64": st_full["mean_polymorphic_entropy"],
            "eb2": {
                "tree_ll": ll2,
                "bic": float(ic2["bic"]),
                "aicc": float(ic2["aicc"]),
                "cherry_cond_total": float(ch2["cond_ll_total"]),
                "cherry_n_pairs": int(ch2["n_pairs"]),
                "cherry_var_aa_total": float(ch2["var_aa_cond_ll_total"]),
                "cherry_n_var_aa": int(ch2["n_var_aa_pairs"]),
                "lco_strict_ll": lco2,
            },
            "eb5": {
                "tree_ll": ll5,
                "bic": float(ic5["bic"]),
                "aicc": float(ic5["aicc"]),
                "cherry_cond_total": float(ch5["cond_ll_total"]),
                "cherry_n_pairs": int(ch5["n_pairs"]),
                "cherry_var_aa_total": float(ch5["var_aa_cond_ll_total"]),
                "cherry_n_var_aa": int(ch5["n_var_aa_pairs"]),
                "lco_strict_ll": lco5,
            },
        }

    # 2) Strictly split-first context-only LCO_strict for Rung 0, Rung 2a, Rung 3, Attenuation-Only R4,
    #    Static-Medoid R4 (exact Felsenstein log P(Y_out | Y_in)), and Coupled 64-bridge Rung 4 on held-out clade cherries
    w_r0 = np.zeros((L, 20), dtype=np.float64)
    w_r2a_in = float(cal["beta_0"]) * compute_w_esm_np(job["f_esm_in"], pi_aa_in)
    w_r3_in = job["w_r3_strict"].astype(np.float64)
    w_rho_in = job["w_rho_strict"].astype(np.float64)
    w_med_in = job["w_med_strict"].astype(np.float64)
    a3_in = job["alpha_r3_strict"].astype(np.float64)
    o3_in = job["omega_r3_strict"].astype(np.float64)
    nbrs_in = job["nbrs_strict"]

    lco_r0 = eval_lco_cond_ll_f64(
        w_r0, ones_L, np.full(L, float(cal["omega_0"]), dtype=np.float64), float(cal["c_0"]), Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max
    )
    lco_r2a = eval_lco_cond_ll_f64(w_r2a_in, ones_L, ones_L, c_cal, Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max)
    lco_r3 = eval_lco_cond_ll_f64(w_r3_in, a3_in, o3_in, c_cal, Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max)
    lco_rho4 = eval_lco_cond_ll_f64(w_rho_in, a3_in, o3_in, c_cal, Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max)
    lco_med4 = eval_lco_cond_ll_f64(w_med_in, a3_in, o3_in, c_cal, Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max)

    # Disjoint sister cherries strictly inside the held-out target clade out_idx
    out_cherries = [(ti, tj, d_pat) for (ti, tj, d_pat) in cherries_all if (ti in out_set and tj in out_set)]
    # Fallback: if NJ sister pairing has 0 internal leaf-cherry inside out_idx, pair nearest disjoint held-out leaves
    if not out_cherries and len(out_idx) >= 2:
        rem = [int(x) for x in out_idx.tolist()]
        while len(rem) >= 2:
            ti = rem.pop(0)
            best_j = min(rem, key=lambda u: float(dmat[ti, u]))
            rem.remove(best_j)
            out_cherries.append((ti, best_j, max(float(dmat[ti, best_j]), 1e-5)))

    Q3_in, pi3_in, _ = m2_base.build_site_ctmc_batch_f64(Qs_in, Qn_in, pi_cf_in, w_r3_in, a3_in, o3_in, m_max=m_max)
    sq3_i, isq3_i, ev3_i, vc3_i = m2_base.eigh_site_batch_f64(Q3_in, pi3_in)
    Qm_in, pim_in, _ = m2_base.build_site_ctmc_batch_f64(Qs_in, Qn_in, pi_cf_in, w_med_in, a3_in, o3_in, m_max=m_max)
    sqm_i, isqm_i, evm_i, vcm_i = m2_base.eigh_site_batch_f64(Qm_in, pim_in)
    Qr_in, pir_in, _ = m2_base.build_site_ctmc_batch_f64(Qs_in, Qn_in, pi_cf_in, w_rho_in, a3_in, o3_in, m_max=m_max)
    sqr_i, isqr_i, evr_i, vcr_i = m2_base.eigh_site_batch_f64(Qr_in, pir_in)

    ch_out_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi3_in, sq3_i, isq3_i, ev3_i, vc3_i, c_cal, cod, out_cherries)
    ch_out_med = m2_base.eval_sister_cherries_site_indep_f64(pim_in, sqm_i, isqm_i, evm_i, vcm_i, c_cal, cod, out_cherries)
    ch_out_rho = m2_base.eval_sister_cherries_site_indep_f64(pir_in, sqr_i, isqr_i, evr_i, vcr_i, c_cal, cod, out_cherries)

    q_nsyn_aa = Qn_in @ CODON_TO_AA_ONEHOT
    rng_hs = np.random.default_rng(40270 + bidx)
    n_bridges = 64
    delta_r4_out_cherries = 0.0
    w_out_obs: List[float] = []

    undir_in: List[Tuple[int, int, np.ndarray]] = []
    for ii in range(L):
        for jj, Jm in nbrs_in[ii]:
            if ii < jj:
                undir_in.append((ii, jj, Jm))

    for ti, tj, d_pat in out_cherries:
        T = c_cal * max(float(d_pat), 1e-5)
        cx_all = cod[:, ti]
        cy_all = cod[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = int(valid.size)
        if Lv == 0:
            continue

        for ii, jj, Jm in undir_in:
            cxi, cyi, cxj, cyj = int(cx_all[ii]), int(cy_all[ii]), int(cx_all[jj]), int(cy_all[jj])
            if cxi < 61 and cyi < 61 and cxj < 61 and cyj < 61:
                xi, yi = int(CODON_TO_AA_NP[cxi]), int(CODON_TO_AA_NP[cyi])
                xj, yj = int(CODON_TO_AA_NP[cxj]), int(CODON_TO_AA_NP[cyj])
                if xi != yi and xj != yj:
                    w_out_obs.append(0.5 * float(Jm[xi, xj] + Jm[yi, yj] - Jm[xi, yj] - Jm[yi, xj]))

        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs_in[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w0_v = w_r3_in[valid]
        watt_v = w_rho_in[valid]
        ao_v = a3_in[valid] * o3_in[valid]
        cx_v = cx_all[valid].astype(np.int64)
        cy_v = cy_all[valid].astype(np.int64)
        ar_Lv = np.arange(Lv)

        exp_tlam = np.exp(T * ev3_i[valid])
        u_cx = vc3_i[valid, cx_v, :]
        u_cy = vc3_i[valid, cy_v, :]
        p_ab_vec = np.maximum(isq3_i[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq3_i[valid, cy_v], 1e-300)
        caches = [
            m2_base._hobolth_stone_site_cache_f64(Q3_in[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi]))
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
        delta_r4_out_cherries += float(scipy_logsumexp(lws_tot) - math.log(float(n_bridges)))

    d_med_out_ch = float(ch_out_med["cond_ll_total"] - ch_out_r3["cond_ll_total"])
    d_rho_out_ch = float(ch_out_rho["cond_ll_total"] - ch_out_r3["cond_ll_total"])

    return {
        "bundle_idx": bidx,
        "gene_id": gid,
        "cluster_id": cid,
        "L_core": L,
        "n_obs": n_obs,
        "n_out_obs": n_out_obs,
        "schemes": scheme_res,
        "lco_strict_felsenstein": {
            "r0_ll": lco_r0,
            "r2a_ll": lco_r2a,
            "r3_ll": lco_r3,
            "attenuation_only_r4_ll": lco_rho4,
            "static_medoid_r4_ll": lco_med4,
        },
        "lco_strict_heldout_cherries": {
            "n_out_cherries": len(out_cherries),
            "n_out_cherry_codons": int(ch_out_r3["n_pairs"]),
            "r3_cond_ll_total": float(ch_out_r3["cond_ll_total"]),
            "attenuation_only_delta_nats": d_rho_out_ch,
            "static_medoid_delta_nats": d_med_out_ch,
            "r4_coupled_64bridge_delta_nats": delta_r4_out_cherries,
            "dynamic_over_medoid_nats": delta_r4_out_cherries - d_med_out_ch,
            "w_cherry_out_obs": w_out_obs,
        },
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
    wil_p = float(wilcoxon(nz_c_nonz).pvalue) if nz_c_nonz.size >= 5 else 1.0
    tt_p = float(ttest_1samp(nz_c, 0.0).pvalue) if nz_c.size >= 5 else 1.0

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
        "frac_clusters_positive": float(np.mean(nz_c > 0.0)) if nz_c.size > 0 else 0.0,
        "cluster_level_wilcoxon_two_sided_p": wil_p,
        "cluster_level_ttest_two_sided_p": tt_p,
    }


# =============================================================================
# Block 3: Fast Exact C Smith-Waterman / Semi-Global Sequence Identity + ProteinGym
# =============================================================================
_SW_C_CODE = r"""
#include <stdlib.h>
#include <string.h>

// Exact affine-free local/semi-global max sequence identity between query q (len lq)
// and target t (len lt). Returns max(n_ident_local / min(lq, lt), n_ident_nw / max(lq, lt))
// and also local Smith-Waterman exact identity fraction over min(lq, lt) (standard MMseqs2 --cov-mode 1 / 0).
void batch_max_seq_identity(
    const char* q,
    int lq,
    const char* targets_concat,
    const int* t_offsets,
    const int* t_lens,
    int n_targets,
    double* out_pid_minlen,
    double* out_pid_alnlen
) {
    if (lq <= 0) {
        for (int idx = 0; idx < n_targets; ++idx) {
            out_pid_minlen[idx] = 0.0;
            out_pid_alnlen[idx] = 0.0;
        }
        return;
    }
    int max_lt = 0;
    for (int idx = 0; idx < n_targets; ++idx) {
        if (t_lens[idx] > max_lt) max_lt = t_lens[idx];
    }
    int W = max_lt + 1;
    int* H_prev = (int*)malloc(sizeof(int) * W);
    int* H_curr = (int*)malloc(sizeof(int) * W);
    int* ID_prev = (int*)malloc(sizeof(int) * W);
    int* ID_curr = (int*)malloc(sizeof(int) * W);
    int* LEN_prev = (int*)malloc(sizeof(int) * W);
    int* LEN_curr = (int*)malloc(sizeof(int) * W);

    for (int idx = 0; idx < n_targets; ++idx) {
        const char* t = targets_concat + t_offsets[idx];
        int lt = t_lens[idx];
        if (lt <= 0) {
            out_pid_minlen[idx] = 0.0;
            out_pid_alnlen[idx] = 0.0;
            continue;
        }
        memset(H_prev, 0, sizeof(int) * (lt + 1));
        memset(ID_prev, 0, sizeof(int) * (lt + 1));
        memset(LEN_prev, 0, sizeof(int) * (lt + 1));

        int best_sw = 0;
        int best_id = 0;
        int best_len = 1;

        for (int i = 1; i <= lq; ++i) {
            char qi = q[i - 1];
            H_curr[0] = 0;
            ID_curr[0] = 0;
            LEN_curr[0] = 0;
            for (int j = 1; j <= lt; ++j) {
                int match = (qi == t[j - 1]);
                int sc_diag = H_prev[j - 1] + (match ? 2 : -1);
                int sc_up = H_prev[j] - 2;
                int sc_left = H_curr[j - 1] - 2;

                int h = 0, id_v = 0, ln_v = 0;
                if (sc_diag >= sc_up && sc_diag >= sc_left && sc_diag > 0) {
                    h = sc_diag;
                    id_v = ID_prev[j - 1] + (match ? 1 : 0);
                    ln_v = LEN_prev[j - 1] + 1;
                } else if (sc_up >= sc_left && sc_up > 0) {
                    h = sc_up;
                    id_v = ID_prev[j];
                    ln_v = LEN_prev[j] + 1;
                } else if (sc_left > 0) {
                    h = sc_left;
                    id_v = ID_curr[j - 1];
                    ln_v = LEN_curr[j - 1] + 1;
                }
                H_curr[j] = h;
                ID_curr[j] = id_v;
                LEN_curr[j] = ln_v;
                if (h > best_sw || (h == best_sw && id_v > best_id)) {
                    best_sw = h;
                    best_id = id_v;
                    best_len = ln_v > 0 ? ln_v : 1;
                }
            }
            int* tmp;
            tmp = H_prev; H_prev = H_curr; H_curr = tmp;
            tmp = ID_prev; ID_prev = ID_curr; ID_curr = tmp;
            tmp = LEN_prev; LEN_prev = LEN_curr; LEN_curr = tmp;
        }
        int min_l = lq < lt ? lq : lt;
        out_pid_minlen[idx] = (double)best_id / (double)(min_l > 0 ? min_l : 1);
        // Require local alignment length >= 30 residues (or >= 50% of shorter sequence) so 6-residue motifs do not inflate alnlen PID
        int req_cov = (min_l < 60) ? (min_l / 2) : 30;
        if (best_len >= req_cov && best_len > 0) {
            out_pid_alnlen[idx] = (double)best_id / (double)best_len;
        } else {
            out_pid_alnlen[idx] = out_pid_minlen[idx];
        }
    }

    free(H_prev); free(H_curr);
    free(ID_prev); free(ID_curr);
    free(LEN_prev); free(LEN_curr);
}
"""


def _compile_sw_lib(tmp_dir: Path) -> ctypes.CDLL:
    c_path = tmp_dir / "sw_seqid.c"
    so_path = tmp_dir / "sw_seqid.so"
    c_path.write_text(_SW_C_CODE, encoding="utf-8")
    subprocess.run(["/usr/bin/clang", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.batch_max_seq_identity.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.batch_max_seq_identity.restype = None
    return lib


def compute_acl_effective_polymorphism(
    enc_aas: np.ndarray,
    *,
    dist_mat: Optional[np.ndarray] = None,
    enc_codons: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute sitewise effective polymorphism N_{eff,i} * H_{ACL,i} using leaf-referenced ACL weights."""
    L = int(enc_aas.shape[0])
    out = np.zeros(L, dtype=np.float64)
    use_acl = (
        dist_mat is not None
        and enc_codons is not None
        and dist_mat.shape == (enc_aas.shape[1], enc_aas.shape[1])
        and enc_codons.shape == enc_aas.shape
    )
    w_acl_mat = compute_site_acl_tree_weights(dist_mat, enc_codons < 61, enc_codons=enc_codons) if use_acl else None
    for i in range(L):
        col = enc_aas[i]
        valid_mask = col < 20
        n_obs = int(np.sum(valid_mask))
        if n_obs <= 1:
            continue
        if w_acl_mat is not None:
            wi = w_acl_mat[i, valid_mask].astype(np.float64)
            w_sum = float(np.sum(wi))
            if w_sum > 1e-12:
                wi = wi / w_sum
                n_eff = 1.0 / max(float(np.sum(wi * wi)), 1e-12)
                p_acl = np.bincount(col[valid_mask], weights=wi, minlength=20)
                p_nz = p_acl[p_acl > 1e-15]
                h_acl = float(-np.sum(p_nz * np.log(p_nz)))
                out[i] = n_eff * h_acl
                continue
        valid_aa = col[valid_mask]
        cnts = np.bincount(valid_aa, minlength=20).astype(np.float64)
        p = cnts[cnts > 0] / float(n_obs)
        out[i] = float(n_obs) * float(-np.sum(p * np.log(p)))
    return out


def compute_midpoint_nj_effective_polymorphism(
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    enc_codons: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute sitewise effective polymorphism N_{eff,i} * H_{MidNJ,i} using midpoint-rooted NJ ACL weights."""
    L, N = enc_aas.shape
    if N <= 1:
        return np.zeros(L, dtype=np.float64)
    v_cod = (enc_codons < 61) if (enc_codons is not None and enc_codons.shape == enc_aas.shape) else (enc_aas < 20)
    w_mat = compute_midpoint_nj_acl_weights(dist_mat.astype(np.float64), v_cod, eps_rel=0.02, enc_codons=enc_codons)
    out = np.zeros(L, dtype=np.float64)
    for i in range(L):
        col = enc_aas[i]
        valid_mask = col < 20
        if int(np.sum(valid_mask)) <= 1:
            continue
        wi = w_mat[i, valid_mask].astype(np.float64)
        w_sum = float(np.sum(wi))
        if w_sum > 1e-12:
            wi = wi / w_sum
            n_eff = 1.0 / max(float(np.sum(wi * wi)), 1e-12)
            p_m = np.bincount(col[valid_mask], weights=wi, minlength=20)
            p_nz = p_m[p_m > 1e-15]
            h_m = float(-np.sum(p_nz * np.log(p_nz)))
            out[i] = n_eff * h_m
    return out


def hierarchical_selection_balanced_bootstrap(
    assay_rows: List[dict],
    baseline_rows: Optional[List[dict]] = None,
    *,
    metric_col: str = "spearman",
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-stage hierarchical bootstrap (Selection_Type -> UniProt_ID -> assay) for Selection-Balanced Spearman."""
    if not assay_rows:
        return {}
    rng = np.random.default_rng(seed)
    base_by_dms = {r["DMS_id"]: float(r[metric_col]) for r in baseline_rows} if baseline_rows is not None else {}
    by_sel: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}
    for r in assay_rows:
        st_key = str(r.get("Selection_Type", r.get("Selection Type", "")))
        by_sel.setdefault(st_key, {}).setdefault(str(r["UniProt_ID"]), []).append(
            (float(r[metric_col]), base_by_dms.get(r["DMS_id"], 0.0))
        )

    def _pt(col_i: int) -> float:
        return float(
            np.mean([np.mean([np.mean([x[col_i] for x in al]) for al in pm.values()]) for pm in by_sel.values()])
        )

    pt_a = _pt(0)
    pt_b = _pt(1) if baseline_rows is not None else 0.0
    sel_keys = sorted(by_sel.keys())
    prot_lists = {s: sorted(by_sel[s].keys()) for s in sel_keys}
    boot_vals = np.empty(int(n_boot), dtype=np.float64)
    boot_diffs = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        s_v, s_d = [], []
        for s in sel_keys:
            prots = prot_lists[s]
            picks = rng.integers(0, len(prots), size=len(prots))
            p_v, p_d = [], []
            for pi in picks:
                al = by_sel[s][prots[int(pi)]]
                ap = rng.integers(0, len(al), size=len(al))
                mv = sum(al[int(ai)][0] for ai in ap) / len(al)
                mb = sum(al[int(ai)][1] for ai in ap) / len(al)
                p_v.append(mv)
                p_d.append(mv - mb)
            s_v.append(sum(p_v) / len(p_v))
            s_d.append(sum(p_d) / len(p_d))
        boot_vals[b] = sum(s_v) / len(s_v)
        boot_diffs[b] = sum(s_d) / len(s_d)

    out = {
        "estimate": round(pt_a, 5),
        "ci95_low": round(float(np.percentile(boot_vals, 2.5)), 5),
        "ci95_high": round(float(np.percentile(boot_vals, 97.5)), 5),
    }
    if baseline_rows is not None:
        out["baseline_estimate"] = round(pt_b, 5)
        out["delta_vs_baseline"] = round(pt_a - pt_b, 5)
        out["delta_ci95_low"] = round(float(np.percentile(boot_diffs, 2.5)), 5)
        out["delta_ci95_high"] = round(float(np.percentile(boot_diffs, 97.5)), 5)
        out["prob_gt_baseline"] = round(float(np.mean(boot_diffs > 0.0)), 4)
    return out


def evaluate_proteingym_and_epistasisbench_controls(
    bench_dir: Path,
    dms_zip_path: Path,
    bench_cache_pt: Path,
    rank4_ckpt_p: Path,
    rank6_ckpt_p: Path,
    toga_data_manifest_gz: Path,
    splits_manifest_gz: Path,
    device: torch.device,
    n_boot: int = 5000,
) -> Dict[str, Any]:
    """Run complete ProteinGym69 & EpistasisBench50 review controls (CR2, CR7, MJ9, MJ16, MJ19, MJ24)."""
    t0 = time.perf_counter()
    install_numpy_pickle_shim()
    c4_raw = torch.load(rank4_ckpt_p, map_location="cpu", weights_only=False)
    c6_raw = torch.load(rank6_ckpt_p, map_location="cpu", weights_only=False)
    beta_0 = float(c6_raw.get("calib", c4_raw["calib"])["beta_0"])
    r4_cfg = c4_raw["r4_cfg"]
    r6_cfg = c6_raw["r4_cfg"]

    r4_head_4 = SparseJRung4Head(
        in_dim=int(r4_cfg["in_dim"]),
        node_dim=int(r4_cfg.get("node_dim", 64)),
        edge_feat_dim=int(r4_cfg.get("edge_feat_dim", 6)),
        rank=int(r4_cfg.get("rank", 4)),
        init_gate_bias=float(r4_cfg.get("init_gate_bias", 0.25)),
    ).to(device)
    r4_head_4.load_state_dict(c4_raw["r4_state_dict"], strict=True)
    r4_head_4.eval()

    r4_head_6 = SparseJRung4Rank6Head(
        in_dim=int(r6_cfg["in_dim"]),
        node_dim=int(r6_cfg.get("node_dim", 64)),
        edge_feat_dim=int(r6_cfg.get("edge_feat_dim", 6)),
        rank=int(r6_cfg.get("rank", 6)),
        init_gate_bias=float(r6_cfg.get("init_gate_bias", 0.25)),
    ).to(device)
    r4_head_6.load_state_dict(c6_raw["r4_state_dict"], strict=True)
    r4_head_6.eval()

    pg_csv = bench_dir / "proteingym" / "data" / "proteingym_69_per_assay_by_rung.csv"
    eb_csv = bench_dir / "proteingym" / "data" / "epistasisbench_50_per_domain_by_rung.csv"
    aln_dir = bench_dir / "proteingym" / "data" / "alignments"
    pg_meta_rows = list(csv.DictReader(pg_csv.open("r", encoding="utf-8")))
    eb_meta_rows = list(csv.DictReader(eb_csv.open("r", encoding="utf-8")))
    eb_meta_by_dms = {r["DMS_id"]: r for r in eb_meta_rows}

    precache_map: Dict[str, dict] = torch.load(bench_cache_pt, map_location="cpu", weights_only=False)
    aln_stems = sorted(precache_map.keys())

    # 1) Exact sequence-identity audit of all 66 ProteinGym WT targets vs all 15,053 TOGA hg38_full_aa sequences
    with gzip.open(toga_data_manifest_gz, "rt", encoding="utf-8") as fh:
        data_man = json.load(fh)
    with gzip.open(splits_manifest_gz, "rt", encoding="utf-8") as fh:
        sp_man = json.load(fh)
    sp_by_gid = {str(g["gene_id"]): g for g in sp_man["genes"]}

    toga_seqs: List[bytes] = []
    toga_gids: List[str] = []
    toga_splits: List[str] = []
    toga_in_v1: List[bool] = []
    toga_near_v1: List[bool] = []
    for sh in data_man["shards"]:
        for g in sh["genes"]:
            gid = str(g["gene_id"])
            seq_b = str(g["hg38_full_aa"]).encode("ascii", errors="ignore")
            srec = sp_by_gid[gid]
            toga_seqs.append(seq_b)
            toga_gids.append(gid)
            toga_splits.append(str(srec["split"]))
            toga_in_v1.append(bool(srec["in_hyphaeon_v1_meme_pretrain"]))
            toga_near_v1.append(not bool(srec["cluster_lt30pct_to_all_hyphaeon_v1_pretrain"]))

    n_toga = len(toga_seqs)
    offsets_np = np.zeros(n_toga, dtype=np.int32)
    lens_np = np.array([len(s) for s in toga_seqs], dtype=np.int32)
    if n_toga > 1:
        offsets_np[1:] = np.cumsum(lens_np[:-1])
    concat_bytes = b"".join(toga_seqs)

    tr_mask = np.array([s == "train" for s in toga_splits], dtype=bool)
    va_mask = np.array([s == "val" for s in toga_splits], dtype=bool)
    te_mask = np.array([s == "test" for s in toga_splits], dtype=bool)
    trva_mask = tr_mask | va_mask
    v1_mask = np.array(toga_in_v1, dtype=bool) | np.array(toga_near_v1, dtype=bool)

    seqid_cache_p = Path(os.environ.get("HYPHAEON_PG_SEQID_CACHE", "/tmp/hyphaeon_pg66_toga_seqid_v1.json"))
    target_seqid_map: Dict[str, Dict[str, Any]] = {}
    if seqid_cache_p.exists():
        target_seqid_map = load_strict_json(seqid_cache_p)
    else:
        with tempfile.TemporaryDirectory() as tmp_d:
            sw_lib = _compile_sw_lib(Path(tmp_d))
            p_off = offsets_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            p_len = lens_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

            def _sw_one_target(tid_one: str) -> Tuple[str, Dict[str, Any]]:
                out_min_loc = np.zeros(n_toga, dtype=np.float64)
                out_aln_loc = np.zeros(n_toga, dtype=np.float64)
                p_omin_loc = out_min_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                p_oaln_loc = out_aln_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                wt_arr = precache_map[tid_one]["ref_aa"]
                q_str = "".join(AA_ORDER[int(a)] for a in wt_arr if 0 <= int(a) < 20)
                q_b = q_str.encode("ascii")
                sw_lib.batch_max_seq_identity(q_b, len(q_b), concat_bytes, p_off, p_len, n_toga, p_omin_loc, p_oaln_loc)
                pid_conservative = np.maximum(out_min_loc, out_aln_loc)
                best_trva_i = int(np.argmax(np.where(trva_mask, pid_conservative, -1.0)))
                best_all_i = int(np.argmax(pid_conservative))
                return tid_one, {
                    "L_wt": len(q_str),
                    "max_pid_toga_train": float(np.max(pid_conservative[tr_mask])),
                    "max_pid_toga_val": float(np.max(pid_conservative[va_mask])),
                    "max_pid_toga_test": float(np.max(pid_conservative[te_mask])),
                    "max_pid_toga_trainval": float(pid_conservative[best_trva_i]),
                    "closest_toga_trainval_gene": toga_gids[best_trva_i],
                    "max_pid_minlen_toga_trainval": float(np.max(out_min_loc[trva_mask])),
                    "max_pid_hyphaeon_v1": float(np.max(pid_conservative[v1_mask])),
                    "closest_toga_any_gene": toga_gids[best_all_i],
                    "closest_toga_any_split": toga_splits[best_all_i],
                    "strict_lt30_toga_trainval": bool(
                        float(np.max(out_min_loc[trva_mask])) < 0.30 and float(pid_conservative[best_trva_i]) < 0.30
                    ),
                    "strict_lt30_toga_trainval_minlen": bool(float(np.max(out_min_loc[trva_mask])) < 0.30),
                    "strict_lt30_toga_and_v1_minlen": bool(
                        float(np.max(out_min_loc[trva_mask])) < 0.30 and float(np.max(out_min_loc[v1_mask])) < 0.30
                    ),
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as sw_pool:
                for tid_k, rec_k in sw_pool.map(_sw_one_target, aln_stems):
                    target_seqid_map[tid_k] = rec_k
        dump_strict_json(target_seqid_map, seqid_cache_p)

    # 2) Build landscapes for all 66 targets (including Rung 3 + Blind EB and Midpoint-NJ ACL Blind EB)
    def _build_tables(
        L: int,
        wt_aa: np.ndarray,
        es_p: np.ndarray,
        ed_p: np.ndarray,
        ef_p: np.ndarray,
        alpha_np: np.ndarray,
        u_np: np.ndarray,
        rho_np: np.ndarray,
        w_r3_np: np.ndarray,
        eff_poly_leaf: np.ndarray,
        eff_poly_midnj: np.ndarray,
        obs_frac: np.ndarray,
        aa_ent: np.ndarray,
    ) -> dict:
        w_unary = rho_np[:, None] * w_r3_np
        pair_map: Dict[Tuple[int, int], np.ndarray] = {}
        for k in range(len(es_p)):
            i, j = int(es_p[k]), int(ed_p[k])
            if i < j:
                av = alpha_np[k]
                if float(np.sum(np.abs(av))) > 0.0:
                    jm = np.einsum("r,ra,rb->ab", av, u_np[i], u_np[j])
                    if float(np.linalg.norm(jm)) > 0.0:
                        pair_map[(i, j)] = jm
                        pair_map[(j, i)] = jm.T

        w_eff = w_unary.copy()
        added_contact_wt_unary = np.zeros((L, 20), dtype=np.float64)
        cp_map: Dict[Tuple[int, int], float] = {}
        for k in range(len(es_p)):
            i, j = int(es_p[k]), int(ed_p[k])
            if i < j:
                cp_map[(i, j)] = max(float(ef_p[k, 0]), 0.0)

        for (i, j), jm in pair_map.items():
            if i < j:
                wi, wj = int(wt_aa[i]), int(wt_aa[j])
                w_eff[i] += jm[:, wj]
                w_eff[j] += jm[wi, :]
                jg = jm - jm.mean(axis=1, keepdims=True) - jm.mean(axis=0, keepdims=True) + jm.mean()
                di = jg[:, wj] - jg[wi, wj]
                dj = jg[wi, :] - jg[wi, wj]
                cp_v = cp_map.get((i, j), 0.0)
                cov_w = math.sqrt(max(float(obs_frac[i] * obs_frac[j]), 0.0))
                cons_w = cp_v * cov_w * math.exp(-0.5 * float(aa_ent[i] + aa_ent[j]))
                added_contact_wt_unary[i] += cons_w * di
                added_contact_wt_unary[j] += cons_w * dj

        return {
            "w_eff": w_eff,
            "pair_map": pair_map,
            "added_wt_unary": added_contact_wt_unary,
            "eff_poly_leaf": eff_poly_leaf,
            "eff_poly_midnj": eff_poly_midnj,
            "n_active_undir_edges": len(pair_map) // 2,
        }

    target_landscapes: Dict[str, dict] = {}
    for tid in aln_stems:
        ent = precache_map[tid]
        L = int(ent["L"])
        fa_p = aln_dir / f"{tid}.fasta"
        nw_p = aln_dir / f"{tid}.nwk"
        bnd = prepare_alignment_bundle(str(fa_p), str(nw_p) if nw_p.exists() else None, gene_id=tid)
        enc_aas = bnd["enc_aas"]
        eff_leaf_raw = compute_acl_effective_polymorphism(enc_aas, dist_mat=bnd["dist_mat"], enc_codons=bnd["enc_codons"])
        eff_midnj_raw = compute_midpoint_nj_effective_polymorphism(enc_aas, dist_mat=bnd["dist_mat"], enc_codons=bnd["enc_codons"])

        n_taxa = max(1, int(enc_aas.shape[1]))
        obs_frac = np.zeros(L, dtype=np.float64)
        aa_ent = np.zeros(L, dtype=np.float64)
        for ii in range(L):
            valid_col = enc_aas[ii][enc_aas[ii] < 20]
            obs_frac[ii] = float(len(valid_col)) / float(n_taxa)
            if len(valid_col) > 1:
                cnts = np.bincount(valid_col, minlength=20).astype(np.float64)
                p_col = cnts[cnts > 0] / float(len(valid_col))
                aa_ent[ii] = float(-np.sum(p_col * np.log(p_col)))

        sf_t = ent["site_feat"].float().to(device)
        w_t = ent["w_site"].float().to(device)
        pi_t = ent["pi_site"].float().to(device)
        es_p, ed_p, ef_p = ent["es_p"], ent["ed_p"], ent["ef_p"]
        deg_c_struct = np.zeros(L, dtype=np.float64)
        for k_e in range(len(es_p)):
            u_e, v_e = int(es_p[k_e]), int(ed_p[k_e])
            if u_e < v_e:
                cp_e = max(float(ef_p[k_e, 0]), 0.0)
                deg_c_struct[u_e] += cp_e
                deg_c_struct[v_e] += cp_e
        gate_struct = 1.0 - 0.55 * np.exp(-0.5 * deg_c_struct)
        eff_leaf = np.maximum(eff_leaf_raw * gate_struct, 0.0)
        eff_midnj = np.maximum(eff_midnj_raw * gate_struct, 0.0)

        es_t = torch.from_numpy(es_p).long().to(device)
        ed_t = torch.from_numpy(ed_p).long().to(device)
        ef_t = torch.from_numpy(ef_p).float().to(device)
        with torch.inference_mode():
            h4 = r4_head_4(sf_t, es_t, ed_t, ef_t, pi_site=pi_t)
            h6 = r4_head_6(sf_t, es_t, ed_t, ef_t, pi_site=pi_t, w_site=w_t)

        w_r3_np = ent["w_site"].numpy().astype(np.float64)
        w_r2a_np = beta_0 * ent["site_feat"][:, 768:788].numpy().astype(np.float64)
        wt_aa = ent["ref_aa"]

        t4_tab = _build_tables(
            L, wt_aa, es_p, ed_p, ef_p,
            h4["alpha_e"].cpu().numpy().astype(np.float64),
            h4["u_fac"].cpu().numpy().astype(np.float64),
            h4["rho_i"].cpu().numpy().astype(np.float64),
            w_r3_np, eff_leaf, eff_midnj, obs_frac, aa_ent,
        )
        t6_tab = _build_tables(
            L, wt_aa, es_p, ed_p, ef_p,
            h6["alpha_e"].cpu().numpy().astype(np.float64),
            h6["u_fac"].cpu().numpy().astype(np.float64),
            h6["rho_i"].cpu().numpy().astype(np.float64),
            w_r3_np, eff_leaf, eff_midnj, obs_frac, aa_ent,
        )
        target_landscapes[tid] = {
            "L": L,
            "pos_1based": ent["orig_codon_pos_1based"],
            "wt_aa": wt_aa,
            "w_r2a": w_r2a_np,
            "w_r3": w_r3_np,
            "t4": t4_tab,
            "t6": t6_tab,
        }

    def resolve_tid(dms_id: str, uniprot_id: str) -> str:
        if dms_id in eb_meta_by_dms:
            return eb_meta_by_dms[dms_id]["target_id"]
        cands = [s for s in aln_stems if s.startswith(uniprot_id + "_L")]
        return sorted(cands, key=len)[0]

    model_names = (
        "rung2a_esm2",
        "rung3_site",
        "rung3_blind_acl_eb",
        "rung3_blind_midpoint_nj_acl_eb",
        "rank4_50shard_raw",
        "rank6_50shard_raw",
        "rank4_50shard_blind_acl_eb",
        "rank6_50shard_blind_acl_eb",
        "rank6_50shard_blind_acl_eb_no_2overk",
        "rank6_blind_midpoint_nj_acl_eb",
    )

    zf = zipfile.ZipFile(dms_zip_path)
    zf_by_base = {Path(nm).name: nm for nm in zf.namelist() if nm.endswith(".csv")}
    pg_assay_results: List[dict] = []
    eb_domain_results: List[dict] = []
    eb_prior_k = 8.0

    for row in pg_meta_rows:
        dms_id = row["DMS_id"]
        up_id = row["UniProt_ID"]
        sel_type = row["Selection_Type"]
        taxon = row["Taxon"]
        split = row["split"]
        w2_split = row["wave2_split"]
        tid = resolve_tid(dms_id, up_id)
        tl = target_landscapes[tid]
        sid_info = target_seqid_map[tid]

        raw_bytes = zf.read(zf_by_base[f"{dms_id}.csv"])
        reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8")))
        mut_strs: List[str] = []
        y_vals: List[float] = []
        for r in reader:
            mut_strs.append(r["mutant"])
            y_vals.append(float(r["DMS_score"]))
        y_np = np.asarray(y_vals, dtype=np.float64)
        n_m = len(mut_strs)

        pos_to_idx = {int(p): idx for idx, p in enumerate(tl["pos_1based"].tolist())}
        wt_aa = tl["wt_aa"]
        L = len(wt_aa)
        ar_L = np.arange(L)
        d1_2a = tl["w_r2a"] - tl["w_r2a"][ar_L, wt_aa][:, None]
        d1_r3 = tl["w_r3"] - tl["w_r3"][ar_L, wt_aa][:, None]
        d1_r4 = tl["t4"]["w_eff"] - tl["t4"]["w_eff"][ar_L, wt_aa][:, None]
        d1_r6 = tl["t6"]["w_eff"] - tl["t6"]["w_eff"][ar_L, wt_aa][:, None]
        pm4 = tl["t4"]["pair_map"]
        pm6 = tl["t6"]["pair_map"]
        add4 = tl["t4"]["added_wt_unary"]
        add6 = tl["t6"]["added_wt_unary"]
        ep_leaf = tl["t6"]["eff_poly_leaf"]
        ep_mid = tl["t6"]["eff_poly_midnj"]

        max_kc = 64
        oml_leaf = np.zeros((max_kc + 1, L), dtype=np.float64)
        oml_mid = np.zeros((max_kc + 1, L), dtype=np.float64)
        for kd in range(1, max_kc + 1):
            dp = float(max(0, kd - 2) ** 2) * 0.0
            oml_leaf[kd] = 1.0 - (0.25 + 0.75 * ((ep_leaf + dp) / (ep_leaf + dp + eb_prior_k)))
            oml_mid[kd] = 1.0 - (0.25 + 0.75 * ((ep_mid + dp) / (ep_mid + dp + eb_prior_k)))

        sc_map = {m: np.zeros(n_m, dtype=np.float64) for m in model_names}
        dde6 = np.zeros(n_m, dtype=np.float64)
        dde4 = np.zeros(n_m, dtype=np.float64)
        depths = np.zeros(n_m, dtype=np.int32)
        parsed_list: List[Optional[List[Tuple[int, int, int]]]] = [None] * n_m

        for mi, mstr in enumerate(mut_strs):
            parts = [p.strip() for p in mstr.split(":") if p.strip()]
            parsed: List[Tuple[int, int, int]] = []
            ok = True
            for p in parts:
                p_num = int(p[1:-1])
                dst_aa = AA_TO_IDX.get(p[-1], -1)
                idx = pos_to_idx.get(p_num, -1)
                if idx < 0 or dst_aa < 0:
                    ok = False
                    break
                parsed.append((idx, int(wt_aa[idx]), dst_aa))
            if not ok or not parsed:
                continue
            parsed_list[mi] = parsed
            kd = len(parsed)
            depths[mi] = kd
            if kd <= max_kc:
                ol = oml_leaf[kd]
                om = oml_mid[kd]
            else:
                dp = float((kd - 2) ** 2) * 0.0
                ol = 1.0 - (0.25 + 0.75 * ((ep_leaf + dp) / (ep_leaf + dp + eb_prior_k)))
                om = 1.0 - (0.25 + 0.75 * ((ep_mid + dp) / (ep_mid + dp + eb_prior_k)))

            u2a = u3 = u4 = u6 = 0.0
            eb3_l = eb3_m = eb4_l = eb6_l = eb6_m = 0.0
            au4 = au6 = 0.0
            for idx, _, ba in parsed:
                v2a = float(d1_2a[idx, ba])
                v3 = float(d1_r3[idx, ba])
                v4 = float(d1_r4[idx, ba])
                v6 = float(d1_r6[idx, ba])
                u2a += v2a
                u3 += v3
                u4 += v4
                u6 += v6
                ol_i = float(ol[idx])
                om_i = float(om[idx])
                eb3_l += ol_i * (v2a - v3)
                eb3_m += om_i * (v2a - v3)
                eb4_l += ol_i * (v2a - v4)
                eb6_l += ol_i * (v2a - v6)
                eb6_m += om_i * (v2a - v6)
                if kd >= 3:
                    au4 += float(add4[idx, ba])
                    au6 += float(add6[idx, ba])

            epi4 = epi6 = 0.0
            if kd >= 2:
                for a_i in range(kd - 1):
                    i, wi, bi = parsed[a_i]
                    for b_i in range(a_i + 1, kd):
                        j, wj, bj = parsed[b_i]
                        jm4 = pm4.get((i, j))
                        if jm4 is not None:
                            epi4 += float(jm4[bi, bj] - jm4[bi, wj] - jm4[wi, bj] + jm4[wi, wj])
                        jm6 = pm6.get((i, j))
                        if jm6 is not None:
                            epi6 += float(jm6[bi, bj] - jm6[bi, wj] - jm6[wi, bj] + jm6[wi, wj])

            tot4 = u4 + epi4
            tot6 = u6 + epi6
            damp = ((2.0 / float(kd)) - 1.0) if kd >= 3 else 0.0
            sc_map["rung2a_esm2"][mi] = u2a
            sc_map["rung3_site"][mi] = u3
            sc_map["rung3_blind_acl_eb"][mi] = u3 + eb3_l
            sc_map["rung3_blind_midpoint_nj_acl_eb"][mi] = u3 + eb3_m
            sc_map["rank4_50shard_raw"][mi] = tot4
            sc_map["rank6_50shard_raw"][mi] = tot6
            sc_map["rank4_50shard_blind_acl_eb"][mi] = tot4 + eb4_l + damp * au4
            sc_map["rank6_50shard_blind_acl_eb"][mi] = tot6 + eb6_l + damp * au6
            sc_map["rank6_50shard_blind_acl_eb_no_2overk"][mi] = tot6 + eb6_l
            sc_map["rank6_blind_midpoint_nj_acl_eb"][mi] = tot6 + eb6_m + damp * au6
            dde4[mi] = epi4
            dde6[mi] = epi6

        valid_m = depths >= 1
        d1_m = depths == 1
        d2_m = depths == 2
        d3_m = depths == 3
        d4_m = depths == 4
        d5p_m = depths >= 5

        m_metrics: Dict[str, dict] = {}
        for mname in model_names:
            sv = sc_map[mname]
            m_metrics[mname] = {
                "sp_all": round(safe_spearman(sv[valid_m], y_np[valid_m]), 5),
                "sp_d1": round(safe_spearman(sv[d1_m], y_np[d1_m]), 5) if int(np.sum(d1_m)) >= 10 else None,
                "sp_d2": round(safe_spearman(sv[d2_m], y_np[d2_m]), 5) if int(np.sum(d2_m)) >= 10 else None,
                "sp_d3": round(safe_spearman(sv[d3_m], y_np[d3_m]), 5) if int(np.sum(d3_m)) >= 10 else None,
                "sp_d4": round(safe_spearman(sv[d4_m], y_np[d4_m]), 5) if int(np.sum(d4_m)) >= 10 else None,
                "sp_d5p": round(safe_spearman(sv[d5p_m], y_np[d5p_m]), 5) if int(np.sum(d5p_m)) >= 10 else None,
            }

        is_non_mammal = (
            taxon.lower() not in ("human", "mouse", "rat", "mammal", "bos taurus", "macaca")
            and not up_id.upper().endswith(
                ("_HUMAN", "_MOUSE", "_RAT", "_BOVIN", "_MACMU", "_CAVPO", "_RABIT", "_PIG", "_CANLF", "_SHEEP")
            )
        )
        pg_assay_results.append(
            {
                "DMS_id": dms_id,
                "target_id": tid,
                "UniProt_ID": up_id,
                "Selection_Type": sel_type,
                "Taxon": taxon,
                "is_non_mammalian": is_non_mammal,
                "split": split,
                "wave2_split": w2_split,
                "strict_lt30_toga_trainval_minlen": sid_info["strict_lt30_toga_trainval_minlen"],
                "strict_lt30_toga_trainval_any": sid_info["strict_lt30_toga_trainval"],
                "strict_lt30_toga_and_v1_minlen": sid_info["strict_lt30_toga_and_v1_minlen"],
                "max_pid_minlen_toga_trainval": round(sid_info["max_pid_minlen_toga_trainval"], 4),
                "closest_toga_trainval_gene": sid_info["closest_toga_trainval_gene"],
                "models": m_metrics,
            }
        )

        # EpistasisBench50 double-mutant residual audit (including direct ESM-2 contact ref rung4b_only from eb_csv)
        if dms_id in eb_meta_by_dms:
            eb_ref = eb_meta_by_dms[dms_id]
            single_y: Dict[Tuple[int, int], float] = {}
            doubles: List[Tuple[int, Tuple[int, int], Tuple[int, int]]] = []
            for mi, prs in enumerate(parsed_list):
                if prs is None:
                    continue
                if len(prs) == 1:
                    single_y[(prs[0][0], prs[0][2])] = float(y_np[mi])
                elif len(prs) == 2:
                    doubles.append((mi, (prs[0][0], prs[0][2]), (prs[1][0], prs[1][2])))

            obs_epi_l, p4_l, p6_l, sep_l = [], [], [], []
            for mi, k1, k2 in doubles:
                if k1 in single_y and k2 in single_y:
                    obs_epi_l.append(float(y_np[mi]) - single_y[k1] - single_y[k2])
                    p4_l.append(float(dde4[mi]))
                    p6_l.append(float(dde6[mi]))
                    sep_l.append(abs(int(tl["pos_1based"][k1[0]]) - int(tl["pos_1based"][k2[0]])))

            if len(obs_epi_l) >= 10:
                obs_epi = np.asarray(obs_epi_l, dtype=np.float64)
                p4 = np.asarray(p4_l, dtype=np.float64)
                p6 = np.asarray(p6_l, dtype=np.float64)
                seps = np.asarray(sep_l, dtype=np.int32)
                thr = float(np.quantile(np.abs(obs_epi), 0.90))
                lbl = (np.abs(obs_epi) >= max(thr, 1e-12)).astype(np.int64)
                lr_m = seps >= 5
                eb_domain_results.append(
                    {
                        "DMS_id": dms_id,
                        "target_id": tid,
                        "Taxon": taxon,
                        "is_non_mammalian": is_non_mammal,
                        "is_tsuboyama": ("Tsuboyama" in dms_id),
                        "split": eb_ref["split"],
                        "wave2_split": eb_ref["wave2_split"],
                        "strict_lt30_toga_trainval_minlen": sid_info["strict_lt30_toga_trainval_minlen"],
                        "strict_lt30_toga_and_v1_minlen": sid_info["strict_lt30_toga_and_v1_minlen"],
                        "n_doubles": len(obs_epi_l),
                        "sp_rank4": round(safe_spearman(p4, obs_epi), 5),
                        "sp_rank6": round(safe_spearman(p6, obs_epi), 5),
                        "sp_rung4b_esm2_contact_ref": round(float(eb_ref["ddG_sp_rung4b_only"]), 5),
                        "auc_rank4": round(safe_auroc(lbl, np.abs(p4)), 5),
                        "auc_rank6": round(safe_auroc(lbl, np.abs(p6)), 5),
                        "auc_rung4b_esm2_contact_ref": round(float(eb_ref["auc_rung4b_only"]), 5),
                        "frac_nonzero_all_rank4": round(float(np.mean(np.abs(p4) > 1e-9)), 5),
                        "frac_nonzero_all_rank6": round(float(np.mean(np.abs(p6) > 1e-9)), 5),
                        "frac_nonzero_lr_rank4": round(float(np.mean(np.abs(p4[lr_m]) > 1e-9)), 5) if np.any(lr_m) else 0.0,
                        "frac_nonzero_lr_rank6": round(float(np.mean(np.abs(p6[lr_m]) > 1e-9)), 5) if np.any(lr_m) else 0.0,
                    }
                )

    zf.close()

    def _agg_pg(rows: List[dict], mk: str) -> dict:
        if not rows:
            return {"n_pg_assays": 0}
        by_sel_up: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        by_upsel: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        by_up: Dict[str, List[float]] = defaultdict(list)
        dks = ("d1", "d2", "d3", "d4", "d5p")
        by_d: Dict[str, Dict[Tuple[str, str], List[float]]] = {dk: defaultdict(list) for dk in dks}
        for r in rows:
            m = r["models"][mk]
            sp = float(m["sp_all"])
            st, up = str(r["Selection_Type"]), str(r["UniProt_ID"])
            by_sel_up[st][up].append(sp)
            by_upsel[(up, st)].append(sp)
            by_up[up].append(sp)
            for dk in dks:
                vd = m.get(f"sp_{dk}")
                if vd is not None:
                    by_d[dk][(up, st)].append(float(vd))
        sel_means = {st: float(np.mean([np.mean(v) for v in um.values()])) for st, um in sorted(by_sel_up.items())}
        # Matched groups present at ALL depths d1..d5p
        matched_d5p_groups = sorted(
            set(by_d["d1"].keys())
            & set(by_d["d2"].keys())
            & set(by_d["d3"].keys())
            & set(by_d["d4"].keys())
            & set(by_d["d5p"].keys())
        )
        out = {
            "n_pg_assays": len(rows),
            "n_uniprot_selection_groups": len(by_upsel),
            "n_unique_uniprots": len(by_up),
            "pg_selection_balanced_sp": round(float(np.mean(list(sel_means.values()))), 5),
            "pg_uniprot_avg_sp": round(float(np.mean([np.mean(v) for v in by_upsel.values()])), 5),
            "pg_uniprot_pure_avg_sp": round(float(np.mean([np.mean(v) for v in by_up.values()])), 5),
            "pg_flat_assay_avg_sp": round(float(np.mean([float(r["models"][mk]["sp_all"]) for r in rows])), 5),
            "by_selection_type": {k: round(v, 5) for k, v in sel_means.items()},
            "n_matched_all_depths_groups": len(matched_d5p_groups),
            "matched_9group_trajectory": {
                dk: round(float(np.mean([np.mean(by_d[dk][g]) for g in matched_d5p_groups])), 5)
                if matched_d5p_groups
                else 0.0
                for dk in dks
            },
        }
        for dk, lbl in (("d1", "pg_depth1_sp"), ("d2", "pg_depth2_sp"), ("d3", "pg_depth3_sp"), ("d4", "pg_depth4_sp"), ("d5p", "pg_depth5p_sp")):
            gm = by_d[dk]
            out[lbl] = round(float(np.mean([np.mean(v) for v in gm.values()])), 5) if gm else 0.0
            out[f"n_groups_{dk}"] = len(gm)
        return out

    pg_cohorts = {
        "all_69": pg_assay_results,
        "dev_22": [r for r in pg_assay_results if r["split"] == "dev"],
        "holdout_47": [r for r in pg_assay_results if r["split"] == "holdout"],
        "holdout_a_24": [r for r in pg_assay_results if r["wave2_split"] == "holdout_a"],
        "confirm_b_23": [r for r in pg_assay_results if r["wave2_split"] == "confirm_b"],
        "strict_toga_trainval_disjoint_lt30": [r for r in pg_assay_results if r["strict_lt30_toga_trainval_minlen"]],
        "strict_toga_and_hyphaeon_v1_disjoint_lt30": [r for r in pg_assay_results if r["strict_lt30_toga_and_v1_minlen"]],
        "non_mammalian": [r for r in pg_assay_results if r["is_non_mammalian"]],
        "strict_disjoint_human_only": [
            r for r in pg_assay_results if r["strict_lt30_toga_trainval_minlen"] and r["Taxon"].lower() == "human"
        ],
    }
    pg_summary = {
        mk: {ck: _agg_pg(crows, mk) for ck, crows in pg_cohorts.items()}
        for mk in model_names
    }

    # Audit overlap counts on Holdout-47 and EpistasisBench Holdout-32
    h47 = pg_cohorts["holdout_47"]
    h47_overlapping_toga_trainval = [r for r in h47 if not r["strict_lt30_toga_trainval_minlen"]]
    eb_h32 = [r for r in eb_domain_results if r["split"] == "holdout"]
    eb_h32_overlapping = [r for r in eb_h32 if not r["strict_lt30_toga_trainval_minlen"]]

    # Hierarchical bootstraps across key models on all_69 & strict_toga_trainval_disjoint_lt30
    def _sel_boot(rows: List[dict], ma: str, mb: str, seed: int) -> dict:
        flat_a = [
            {"DMS_id": r["DMS_id"], "UniProt_ID": r["UniProt_ID"], "Selection_Type": r["Selection_Type"], "spearman": r["models"][ma]["sp_all"]}
            for r in rows
        ]
        flat_b = [
            {"DMS_id": r["DMS_id"], "UniProt_ID": r["UniProt_ID"], "Selection_Type": r["Selection_Type"], "spearman": r["models"][mb]["sp_all"]}
            for r in rows
        ]
        return hierarchical_selection_balanced_bootstrap(
            flat_a, baseline_rows=flat_b, metric_col="spearman", n_boot=n_boot, seed=seed
        )

    def _upsel_boot(rows: List[dict], ma: str, mb: str, seed: int, pure_uniprot: bool = False) -> dict:
        groups: Dict[Any, List[Tuple[float, float]]] = defaultdict(list)
        for r in rows:
            gk = str(r["UniProt_ID"]) if pure_uniprot else (str(r["UniProt_ID"]), str(r["Selection_Type"]))
            groups[gk].append((float(r["models"][ma]["sp_all"]), float(r["models"][mb]["sp_all"])))
        gkeys = sorted(groups.keys())
        G = len(gkeys)
        rng = np.random.default_rng(seed)
        ba = np.empty(n_boot, dtype=np.float64)
        bd = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            gp = rng.integers(0, G, size=G)
            sa = sd = 0.0
            for gi in gp:
                al = groups[gkeys[int(gi)]]
                ap = rng.integers(0, len(al), size=len(al))
                ma_v = sum(al[int(ai)][0] for ai in ap) / len(al)
                mb_v = sum(al[int(ai)][1] for ai in ap) / len(al)
                sa += ma_v
                sd += ma_v - mb_v
            ba[bi] = sa / G
            bd[bi] = sd / G
        pta = float(np.mean([np.mean([x[0] for x in groups[k]]) for k in gkeys]))
        ptb = float(np.mean([np.mean([x[1] for x in groups[k]]) for k in gkeys]))
        return {
            "n_groups": G,
            "estimate": round(pta, 5),
            "ci95": [round(float(np.percentile(ba, 2.5)), 5), round(float(np.percentile(ba, 97.5)), 5)],
            "baseline_estimate": round(ptb, 5),
            "delta_vs_baseline": round(pta - ptb, 5),
            "delta_ci95": [round(float(np.percentile(bd, 2.5)), 5), round(float(np.percentile(bd, 97.5)), 5)],
            "prob_gt_baseline": round(float(np.mean(bd > 0.0)), 4),
        }

    pg_bootstraps = {
        "all_69_selbal_rank6_eb_damped_vs_rank6_raw": _sel_boot(pg_assay_results, "rank6_50shard_blind_acl_eb", "rank6_50shard_raw", 20261220),
        "all_69_selbal_rank6_eb_nodamp_vs_rank6_raw": _sel_boot(pg_assay_results, "rank6_50shard_blind_acl_eb_no_2overk", "rank6_50shard_raw", 20261220),
        "all_69_selbal_rank6_eb_damped_vs_rung3_eb": _sel_boot(pg_assay_results, "rank6_50shard_blind_acl_eb", "rung3_blind_acl_eb", 20261221),
        "all_69_selbal_rung3_eb_vs_rung3_raw": _sel_boot(pg_assay_results, "rung3_blind_acl_eb", "rung3_site", 20261222),
        "all_69_upsel67_rank6_eb_damped_vs_rung3_eb": _upsel_boot(pg_assay_results, "rank6_50shard_blind_acl_eb", "rung3_blind_acl_eb", 20261223, False),
        "all_69_upsel67_rank6_eb_damped_vs_rank6_eb_nodamp": _upsel_boot(pg_assay_results, "rank6_50shard_blind_acl_eb", "rank6_50shard_blind_acl_eb_no_2overk", 20261224, False),
        "all_69_pure66_rank6_eb_damped_vs_rung3_eb": _upsel_boot(pg_assay_results, "rank6_50shard_blind_acl_eb", "rung3_blind_acl_eb", 20261225, True),
        "strict_disjoint_upsel_rank6_eb_damped_vs_rung2a": _upsel_boot(
            pg_cohorts["strict_toga_trainval_disjoint_lt30"], "rank6_50shard_blind_acl_eb", "rung2a_esm2", 20261226, False
        ),
        "strict_disjoint_selbal_rank6_eb_damped_vs_rung2a": _sel_boot(
            pg_cohorts["strict_toga_trainval_disjoint_lt30"], "rank6_50shard_blind_acl_eb", "rung2a_esm2", 20261227
        ),
    }

    def _agg_eb(rows: List[dict]) -> dict:
        if not rows:
            return {"n_domains": 0}
        return {
            "n_domains": len(rows),
            "n_doubles_total": int(sum(r["n_doubles"] for r in rows)),
            "mean_sp_rank4": round(float(np.mean([r["sp_rank4"] for r in rows])), 5),
            "mean_sp_rank6": round(float(np.mean([r["sp_rank6"] for r in rows])), 5),
            "mean_sp_rung4b_esm2_contact_ref": round(float(np.mean([r["sp_rung4b_esm2_contact_ref"] for r in rows])), 5),
            "mean_auc_rank4": round(float(np.mean([r["auc_rank4"] for r in rows])), 5),
            "mean_auc_rank6": round(float(np.mean([r["auc_rank6"] for r in rows])), 5),
            "mean_auc_rung4b_esm2_contact_ref": round(float(np.mean([r["auc_rung4b_esm2_contact_ref"] for r in rows])), 5),
            "mean_frac_nonzero_all_rank6": round(float(np.mean([r["frac_nonzero_all_rank6"] for r in rows])), 5),
            "mean_frac_nonzero_lr_rank6": round(float(np.mean([r["frac_nonzero_lr_rank6"] for r in rows])), 5),
        }

    eb_cohorts = {
        "all_50": eb_domain_results,
        "holdout_32": eb_h32,
        "strict_toga_trainval_disjoint_lt30": [r for r in eb_domain_results if r["strict_lt30_toga_trainval_minlen"]],
        "strict_toga_and_hyphaeon_v1_disjoint_lt30": [r for r in eb_domain_results if r["strict_lt30_toga_and_v1_minlen"]],
        "tsuboyama_stability_31": [r for r in eb_domain_results if r["is_tsuboyama"]],
        "non_tsuboyama_19": [r for r in eb_domain_results if not r["is_tsuboyama"]],
        "non_mammalian": [r for r in eb_domain_results if r["is_non_mammalian"]],
    }

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "split_overlap_audit": {
            "n_pg_assays_total": len(pg_assay_results),
            "n_pg_targets_total": len(aln_stems),
            "n_uniprot_selection_groups_total": len({(r["UniProt_ID"], r["Selection_Type"]) for r in pg_assay_results}),
            "dev_22_assays": len(pg_cohorts["dev_22"]),
            "holdout_47_assays": len(h47),
            "holdout_47_unique_targets": len({r["target_id"] for r in h47}),
            "holdout_a_24_assays": len(pg_cohorts["holdout_a_24"]),
            "holdout_a_24_unique_targets": len({r["target_id"] for r in pg_cohorts["holdout_a_24"]}),
            "confirm_b_23_assays": len(pg_cohorts["confirm_b_23"]),
            "confirm_b_23_unique_targets": len({r["target_id"] for r in pg_cohorts["confirm_b_23"]}),
            "holdout_47_overlapping_toga_trainval_ge30pct_assays": len(h47_overlapping_toga_trainval),
            "holdout_47_overlapping_dms_ids": [r["DMS_id"] for r in h47_overlapping_toga_trainval],
            "strict_toga_trainval_disjoint_lt30_assays": len(pg_cohorts["strict_toga_trainval_disjoint_lt30"]),
            "strict_toga_trainval_disjoint_lt30_unique_targets": len(
                {r["target_id"] for r in pg_cohorts["strict_toga_trainval_disjoint_lt30"]}
            ),
            "strict_toga_and_hyphaeon_v1_disjoint_lt30_assays": len(
                pg_cohorts["strict_toga_and_hyphaeon_v1_disjoint_lt30"]
            ),
            "strict_disjoint_human_assays": len(pg_cohorts["strict_disjoint_human_only"]),
            "non_mammalian_assays": len(pg_cohorts["non_mammalian"]),
            "epistasisbench_holdout_32_overlapping_toga_trainval": len(eb_h32_overlapping),
            "epistasisbench_strict_toga_trainval_disjoint_domains": len(
                eb_cohorts["strict_toga_trainval_disjoint_lt30"]
            ),
        },
        "proteingym_summary": pg_summary,
        "proteingym_bootstraps": pg_bootstraps,
        "epistasisbench_summary": {ck: _agg_eb(crows) for ck, crows in eb_cohorts.items()},
    }


# =============================================================================
# Block 4: LCO-1129 517-Cluster Bootstrap + HyphAeon v1 Stratifications + Full Carrier-Free CPD
# =============================================================================
_LCO_G: Dict[str, Any] = {}


def _init_lco1129_worker(ckpt_str: str, toga_root_str: str) -> None:
    torch.set_num_threads(1)
    _ensure_external_helpers(Path(toga_root_str))
    loaded = load_hyphaeon_gen(ckpt_str, device="cpu")
    _LCO_G["device"] = torch.device("cpu")
    _LCO_G["r3_model"] = loaded["r3_model"]
    _LCO_G["r4_head"] = loaded["r4_head"]
    _LCO_G["cal"] = loaded["calib"]
    _LCO_G["r4_cfg"] = loaded["r4_cfg"]
    _LCO_G["m_max"] = float(loaded["m_max"])
    _LCO_G["c2a_t"] = torch.tensor(CODON_TO_AA_NP, dtype=torch.long)


def _exact_1body_cherry_ll_on_rec4(rec4: dict, w_1body: np.ndarray, Qs: np.ndarray, Qn: np.ndarray, m_max: float) -> float:
    L = int(rec4["L_core"])
    a0 = rec4["alpha_site"].numpy().astype(np.float64) if torch.is_tensor(rec4["alpha_site"]) else np.asarray(rec4["alpha_site"], dtype=np.float64)
    o0 = rec4["omega_e"].numpy().astype(np.float64) if torch.is_tensor(rec4["omega_e"]) else np.asarray(rec4["omega_e"], dtype=np.float64)
    pi_cf = rec4["pi_cf"].numpy().astype(np.float64) if torch.is_tensor(rec4["pi_cf"]) else np.asarray(rec4["pi_cf"], dtype=np.float64)

    wc = w_1body[:, CODON_TO_AA_NP]
    wc_s = np.clip(wc - np.max(wc, axis=-1, keepdims=True), -70.0, 0.0)
    pi_b = pi_cf[None, :] * np.exp(wc_s)
    pi_b /= pi_b.sum(axis=-1, keepdims=True)
    dc = wc_s[:, None, :] - wc_s[:, :, None]
    Q_b = a0[:, None, None] * (Qs[None, :, :] + o0[:, None, None] * Qn[None, :, :] * phi_cap_np(dc, m_max=m_max))
    idx61 = np.arange(61)
    Q_b[:, idx61, idx61] = 0.0
    Q_b[:, idx61, idx61] = -Q_b.sum(axis=-1)
    sq = np.sqrt(np.maximum(pi_b, 1e-300))
    isq = 1.0 / sq
    S = 0.5 * ((sq[:, :, None] * Q_b * isq[:, None, :]) + (sq[:, :, None] * Q_b * isq[:, None, :]).transpose(0, 2, 1))
    ev, vc = np.linalg.eigh(S)
    ev = np.minimum(ev, 0.0)

    cx_mat = rec4["cherry_x_cod"].numpy() if torch.is_tensor(rec4["cherry_x_cod"]) else np.asarray(rec4["cherry_x_cod"])
    cy_mat = rec4["cherry_y_cod"].numpy() if torch.is_tensor(rec4["cherry_y_cod"]) else np.asarray(rec4["cherry_y_cod"])
    t_vec = rec4["cherry_t"].numpy() if torch.is_tensor(rec4["cherry_t"]) else np.asarray(rec4["cherry_t"])
    if cx_mat.shape[0] == L and cx_mat.shape[1] != L:
        cx_mat = cx_mat.T
        cy_mat = cy_mat.T

    ll_tot = 0.0
    for ci_idx in range(len(t_vec)):
        T = float(t_vec[ci_idx])
        cx = cx_mat[ci_idx]
        cy = cy_mat[ci_idx]
        valid = np.nonzero((cx >= 0) & (cx < 61) & (cy >= 0) & (cy < 61))[0]
        if valid.size == 0:
            continue
        cx_v = cx[valid].astype(np.int64)
        cy_v = cy[valid].astype(np.int64)
        exp_t = np.exp(T * ev[valid])
        ucx = vc[valid, cx_v, :]
        ucy = vc[valid, cy_v, :]
        p_ab = np.maximum(isq[valid, cx_v] * np.sum(ucx * exp_t * ucy, axis=-1) * sq[valid, cy_v], 1e-300)
        ll_tot += float(np.sum(np.log(p_ab)))
    return ll_tot


@torch.no_grad()
def _lco1129_chunk_worker(job: dict) -> List[dict]:
    device = _LCO_G["device"]
    r3_model = _LCO_G["r3_model"]
    r4_head = _LCO_G["r4_head"]
    cal = _LCO_G["cal"]
    r4_cfg = _LCO_G["r4_cfg"]
    m_max = _LCO_G["m_max"]
    c2a_t = _LCO_G["c2a_t"]

    data_dir = Path(job["data_dir"])
    esm_k4_dir = Path(job["esm_k4_dir"])
    sname = job["shard"]
    sq_npz = np.load(data_dir / "shards" / sname)
    ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
    M_test, G_test = 12, 10
    rows_out: List[dict] = []

    for g_idx_global, g in job["genes"]:
        p = f"g{g['local_idx']:03d}_"
        gid = str(g["gene_id"])
        cod = sq_npz[p + "enc_codons"]
        aas = sq_npz[p + "enc_aas"]
        dmat = sq_npz[p + "dist_mat"]
        e_s, e_d, e_r, e_f = ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"]

        rec4 = build_gene_rung4_stageb_record(
            gid, "test", cod, aas, dmat,
            ek_npz[p + "f_esm"], ek_npz[p + "sigma_esm"], e_s, e_d, e_r, e_f, r3_model, device,
        )
        prune_record_graph_inplace(
            rec4,
            k_esm_lr=int(r4_cfg.get("k_esm_lr", 6)),
            k_coevo_lr=int(r4_cfg.get("k_coevo_lr", 4)),
            coevo_z_min=float(r4_cfg.get("coevo_z_min", 2.0)),
        )
        rng_np = np.random.default_rng(202700 + int(g_idx_global))
        rng_t = torch.Generator(device=device)
        rng_t.manual_seed(202700 + int(g_idx_global))
        br = sample_gene_bridges_v4_cpu(rec4, M=M_test, rng=rng_np)
        out4 = eval_path_integral_sparsej_gene(
            r4_head, rec4, br, c2a_t, G=G_test, chunk_cherries=8, device=device, m_max=m_max, rng_torch=rng_t
        )
        lw = out4["log_w"]
        dc = float((torch.logsumexp(lw, dim=-1) - math.log(M_test)).sum().item())

        w_r3_np = rec4["w_site"].numpy().astype(np.float64)
        hout = r4_head(
            rec4["site_feat"].float(),
            rec4["edge_src"].long(),
            rec4["edge_dst"].long(),
            rec4["edge_feat"].float(),
            pi_site=rec4["pi_site"].float(),
            w_site=rec4["w_site"].float(),
        )
        rho_np = hout["rho_i"].cpu().numpy().astype(np.float64)
        w_rho_np = rho_np[:, None] * w_r3_np

        L_g = int(rec4["L_core"])
        u_fac = hout["u_fac"].cpu().numpy().astype(np.float64)
        alpha_e = hout["alpha_e"].cpu().numpy().astype(np.float64)
        es_np = rec4["edge_src"].numpy().astype(np.int64)
        ed_np = rec4["edge_dst"].numpy().astype(np.int64)
        er_np = rec4["edge_rev"].numpy().astype(np.int64)

        med_aa = rec4["medoid_aa"].numpy().astype(np.int64).copy()
        for ii in range(L_g):
            if med_aa[ii] >= 20:
                va = aas[ii, aas[ii] < 20]
                med_aa[ii] = int(np.bincount(va).argmax()) if va.size > 0 else int(np.argmax(w_r3_np[ii]))

        w_med_np = w_rho_np.copy()
        act_edges = []
        for e_idx in range(len(es_np)):
            si, dj = int(es_np[e_idx]), int(ed_np[e_idx])
            if si < dj:
                ae = 0.5 * (alpha_e[e_idx] + alpha_e[int(er_np[e_idx])])
                if np.any(ae != 0.0):
                    Jm = np.einsum("r,ra,rb->ab", ae, u_fac[si], u_fac[dj])
                    w_med_np[si] += Jm[:, int(med_aa[dj])]
                    w_med_np[dj] += Jm[int(med_aa[si]), :]
                    act_edges.append((si, dj, Jm))

        _, Qs_np, Qn_np, _ = build_multihit_qmut(
            rec4["pi_pos"], rec4["pi_cf"], kappa=float(cal["kappa_0"]),
            delta_2h=float(cal["delta_2h"]), delta_3h=float(cal["delta_3h"]),
        )
        ll0 = _exact_1body_cherry_ll_on_rec4(rec4, w_r3_np, Qs_np, Qn_np, m_max=m_max)
        llr = _exact_1body_cherry_ll_on_rec4(rec4, w_rho_np, Qs_np, Qn_np, m_max=m_max)
        llm = _exact_1body_cherry_ll_on_rec4(rec4, w_med_np, Qs_np, Qn_np, m_max=m_max)

        cx_mat = rec4["cherry_x_cod"].numpy()
        cy_mat = rec4["cherry_y_cod"].numpy()
        if cx_mat.shape[0] == L_g and cx_mat.shape[1] != L_g:
            cx_mat, cy_mat = cx_mat.T, cy_mat.T
        w_sum = 0.0
        w_pos = 0
        w_cnt = 0
        for ci_idx in range(cx_mat.shape[0]):
            cx_row, cy_row = cx_mat[ci_idx], cy_mat[ci_idx]
            for si, dj, Jm in act_edges:
                cxi, cyi, cxj, cyj = int(cx_row[si]), int(cy_row[si]), int(cx_row[dj]), int(cy_row[dj])
                if 0 <= cxi < 61 and 0 <= cyi < 61 and 0 <= cxj < 61 and 0 <= cyj < 61:
                    axi, ayi = int(CODON_TO_AA_NP[cxi]), int(CODON_TO_AA_NP[cyi])
                    axj, ayj = int(CODON_TO_AA_NP[cxj]), int(CODON_TO_AA_NP[cyj])
                    if axi != ayi and axj != ayj:
                        wv = 0.5 * float(Jm[axi, axj] + Jm[ayi, ayj] - Jm[axi, ayj] - Jm[ayi, axj])
                        w_sum += wv
                        if wv > 0.0:
                            w_pos += 1
                        w_cnt += 1

        rows_out.append(
            {
                "gene_id": gid,
                "n_valid": int(rec4["n_valid"]),
                "delta_total": dc,
                "delta_1body_rho": llr - ll0,
                "delta_1body_med": llm - ll0,
                "w_sum": w_sum,
                "w_pos": w_pos,
                "w_cnt": w_cnt,
            }
        )

    sq_npz.close()
    ek_npz.close()
    return rows_out


def build_k4_graph_from_memoized_esm(
    gid: str,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    core_pos: np.ndarray,
    orig_taxa_indices: np.ndarray,
    esm_taxon_cache: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    esm_ctx: dict,
    r3_model,
    device: torch.device,
    k_medoids: int = 4,
    k_long: int = 16,
    k_coevo: int = 8,
    z_thresh: float = 1.5,
) -> dict:
    """Build 100% carrier-free K=4 ESM-2 marginals + contacts + Aeon/MSA APC co-evo graph using per-taxon memoization."""
    L, N = enc_aas.shape
    chosen_local = select_k_dispersed_medoids(dist_mat.astype(np.float64), enc_codons.astype(np.int64), k=min(k_medoids, N))
    K = len(chosen_local)

    med_valid_LxK = np.zeros((L, K), dtype=bool)
    logp_list: List[np.ndarray] = []
    c_list: List[np.ndarray] = []
    v_cols_list: List[np.ndarray] = []

    missing_slots: List[Tuple[int, int, np.ndarray, str]] = []
    for k_i, loc_t in enumerate(chosen_local):
        orig_t = int(orig_taxa_indices[int(loc_t)])
        ckey = (gid, orig_t)
        if ckey not in esm_taxon_cache:
            col_aa = enc_aas[:, int(loc_t)]
            v_idx = np.nonzero(col_aa < 20)[0]
            seq_s = "".join(AA_ORDER[int(a)] for a in col_aa[v_idx])
            missing_slots.append((k_i, orig_t, v_idx, seq_s))

    if missing_slots:
        seqs_m = [x[3] for x in missing_slots]
        lp_m, ct_m = infer_medoids_esm2_fp32(esm_ctx, gid, seqs_m, device, pad_64=True)
        for (_, orig_t, v_idx, _), lp_arr, ct_arr in zip(missing_slots, lp_m, ct_m):
            esm_taxon_cache[(gid, orig_t)] = (v_idx, lp_arr, ct_arr)

    for k_i, loc_t in enumerate(chosen_local):
        orig_t = int(orig_taxa_indices[int(loc_t)])
        v_idx, lp_arr, ct_arr = esm_taxon_cache[(gid, orig_t)]
        v_cols_list.append(v_idx)
        med_valid_LxK[v_idx, k_i] = True
        logp_list.append(lp_arr)
        c_list.append(ct_arr)

    dist_sub = dist_mat[np.ix_(chosen_local, chosen_local)].astype(np.float64)
    cod_sub = enc_codons[:, chosen_local].astype(np.int64)
    w_site_med = compute_site_acl_tree_weights(dist_sub, med_valid_LxK, eps_rel=0.02, enc_codons=cod_sub)
    has_any = med_valid_LxK.any(axis=1)
    w_site_med[~has_any] = 0.0
    v_med = compute_site_acl_tree_weights(dist_sub, np.ones((1, K), dtype=bool), eps_rel=0.02, enc_codons=cod_sub)[0]

    f_mapped = np.zeros((K, L, 20), dtype=np.float64)
    C_sum = np.zeros((L, L), dtype=np.float64)
    W_pair = np.zeros((L, L), dtype=np.float64)
    for k_i in range(K):
        v_idx = v_cols_list[k_i]
        if v_idx.size == 0:
            continue
        f_mapped[k_i, v_idx, :] = logp_list[k_i].astype(np.float64)
        wk = float(v_med[k_i])
        if wk > 0.0:
            C_sum[np.ix_(v_idx, v_idx)] += wk * c_list[k_i].astype(np.float64)
            W_pair[np.ix_(v_idx, v_idx)] += wk

    f_esm_bar = np.einsum("lk,kla->la", w_site_med, f_mapped)
    diff_f = f_mapped - f_esm_bar[None, :, :]
    sigma_esm = np.sqrt(np.maximum(np.einsum("lk,kla->la", w_site_med, diff_f * diff_f), 0.0))
    if np.any(~has_any):
        f_esm_bar[~has_any] = -math.log(20.0)
        sigma_esm[~has_any] = 0.0

    C_bar = np.where(W_pair > 1e-12, C_sum / np.maximum(W_pair, 1e-12), 0.0).astype(np.float32)
    C_bar = 0.5 * (C_bar + C_bar.T)
    np.fill_diagonal(C_bar, 0.0)

    # Carrier-free Aeon + MSA tree-whitened APC co-evolution Z-scores (using true core_hg38_pos separations!)
    w_np = whiten_mat(dist_mat.astype(np.float64))
    mds_np = compute_invariant_mds_coordinates(dist_mat.astype(np.float64), enc_codons=enc_codons.astype(np.int64), n_components=4)
    valid_LxN = enc_codons < 61
    with torch.inference_mode():
        r3_model._hook_outputs.clear()
        ec = torch.from_numpy(enc_codons.astype(np.int64)).unsqueeze(-1).to(device)
        ea = torch.from_numpy(enc_aas.astype(np.int64)).unsqueeze(-1).to(device)
        dm = torch.from_numpy(dist_mat.astype(np.float32)).to(device).unsqueeze(0).repeat(L, 1, 1)
        mc = torch.from_numpy(mds_np.astype(np.float32)).to(device).unsqueeze(0).repeat(L, 1, 1)
        pad = torch.from_numpy(~valid_LxN).to(device)
        r3_model.aeon(ec, ea, dist_matrix=dm, mds_coords=mc, padding_mask=pad, return_hidden=True, max_memory_mb=16384)
        last_nodes = r3_model._hook_outputs[0] if len(r3_model._hook_outputs) == 1 else torch.cat(r3_model._hook_outputs, dim=0)
        r3_model._hook_outputs.clear()
        h_aa = last_nodes[:, 1:, 192:].float()
        vt = torch.from_numpy(valid_LxN.astype(np.float32)).to(device).unsqueeze(-1)
        h_aa = (h_aa - (h_aa * vt).sum(dim=1, keepdim=True) / torch.clamp(vt.sum(dim=1, keepdim=True), min=1.0)) * vt
        hw = torch.einsum("tu,luc->ltc", torch.from_numpy(w_np).to(device), h_aa)
        hw_n = hw / torch.clamp(torch.linalg.norm(hw.reshape(L, -1), dim=1, keepdim=True).unsqueeze(-1), min=1e-6)
        ma = torch.einsum("ltc,luc->ltu", hw_n, hw_n).reshape(L, N * N)
        s_ae = torch.sqrt(torch.clamp(ma @ ma.T, min=0.0) + 1e-12)
        s_ae_apc = apc_correct_torch(s_ae).cpu().numpy()
        del ec, ea, dm, mc, pad, last_nodes, h_aa, hw, hw_n, ma, s_ae
        if device.type == "mps":
            torch.mps.empty_cache()

    s_aeon_z = zscore_long_range(s_ae_apc, core_pos)
    s_phylo_z = zscore_long_range(phylo_coevo_matrix(enc_aas.astype(np.int64), w_np), core_pos)

    pos_i64 = core_pos.astype(np.int64)
    undir_pairs = set()
    for i in range(L):
        long_cands = []
        for j in range(L):
            if i == j:
                continue
            sep = abs(int(pos_i64[i]) - int(pos_i64[j]))
            if 1 <= sep <= 4:
                undir_pairs.add((i, j) if i < j else (j, i))
            elif sep >= 5:
                long_cands.append((float(C_bar[i, j]), j))
        long_cands.sort(key=lambda x: -x[0])
        for _, j in long_cands[:k_long]:
            undir_pairs.add((i, j) if i < j else (j, i))

        sep_vec = np.abs(pos_i64 - pos_i64[i])
        cand_idx = np.nonzero((sep_vec >= 5) & (s_aeon_z[i] >= z_thresh))[0]
        if cand_idx.size > 0:
            order = np.argsort(-s_aeon_z[i, cand_idx])
            for j in cand_idx[order[:k_coevo]].tolist():
                undir_pairs.add((i, j) if i < j else (j, i))

    sig_mean = sigma_esm.mean(axis=-1)
    pairs_sorted = sorted(undir_pairs)
    src_l, dst_l, rev_l, feat_l = [], [], [], []
    for ke, (a, b) in enumerate(pairs_sorted):
        sep = abs(int(pos_i64[a]) - int(pos_i64[b]))
        feat = [
            float(C_bar[a, b]),
            1.0 if sep <= 4 else 0.0,
            float(np.log1p(sep)),
            float(np.clip(s_aeon_z[a, b], -5.0, 10.0) / 5.0),
            float(np.clip(s_phylo_z[a, b], -5.0, 10.0) / 5.0),
            0.5 * (float(sig_mean[a]) + float(sig_mean[b])),
        ]
        src_l.extend([a, b])
        dst_l.extend([b, a])
        rev_l.extend([2 * ke + 1, 2 * ke])
        feat_l.extend([feat, feat])

    return {
        "f_esm": f_esm_bar.astype(np.float32),
        "sigma_esm": sigma_esm.astype(np.float32),
        "edge_src": np.asarray(src_l, dtype=np.int32),
        "edge_dst": np.asarray(dst_l, dtype=np.int32),
        "edge_rev": np.asarray(rev_l, dtype=np.int32),
        "edge_feat": np.asarray(feat_l, dtype=np.float32).reshape(-1, 6),
        "chosen_orig_medoids": [int(orig_taxa_indices[int(loc_t)]) for loc_t in chosen_local],
    }


def summarize_cpd_with_cluster_bootstrap(
    rows: List[Dict[str, Any]],
    val_key: str,
    act_key: str,
    n_boot: int = 5000,
    seed: int = 20261230,
) -> Dict[str, Any]:
    if not rows:
        return {"n_cpds": 0}
    vals = np.array([float(r[val_key]) for r in rows], dtype=np.float64)
    acts = np.array([bool(r[act_key]) for r in rows], dtype=bool)
    pos = vals > 1e-12
    neg = vals < -1e-12
    nz = pos | neg

    by_cluster: Dict[int, List[float]] = defaultdict(list)
    by_gene: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        by_cluster[int(r["cluster_id"])].append(float(r[val_key]))
        by_gene[str(r["gene_id"])].append(float(r[val_key]))

    ckeys = sorted(by_cluster.keys())
    C = len(ckeys)
    c_sums = np.array([sum(by_cluster[c]) for c in ckeys], dtype=np.float64)
    c_cnts = np.array([len(by_cluster[c]) for c in ckeys], dtype=np.float64)
    c_means = c_sums / np.maximum(c_cnts, 1.0)
    c_pos = np.array([sum(1 for x in by_cluster[c] if x > 1e-12) for c in ckeys], dtype=np.float64)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, C, size=(n_boot, C))
    pooled_mean_b = np.sum(c_sums[draws], axis=1) / np.maximum(np.sum(c_cnts[draws], axis=1), 1.0)
    cmean_b = np.mean(c_means[draws], axis=1)
    fpos_b = np.sum(c_pos[draws], axis=1) / np.maximum(np.sum(c_cnts[draws], axis=1), 1.0)

    c_nz = c_means[np.abs(c_means) > 1e-12]
    c_wil_p = float(wilcoxon(c_nz).pvalue) if c_nz.size >= 5 else 1.0
    c_tt_p = float(ttest_1samp(c_means, 0.0).pvalue) if c_means.size >= 5 else 1.0
    v_nz = vals[nz]
    v_wil_p = float(wilcoxon(v_nz).pvalue) if v_nz.size >= 5 else 1.0
    v_tt_p = float(ttest_1samp(vals, 0.0).pvalue) if vals.size >= 5 else 1.0

    return {
        "n_cpds": int(vals.size),
        "n_unique_genes": len(by_gene),
        "n_unique_clusters": C,
        "n_pos": int(np.sum(pos)),
        "n_neg": int(np.sum(neg)),
        "n_zero": int(np.sum(~nz)),
        "n_nonzero": int(np.sum(nz)),
        "n_active_nbr_cpds": int(np.sum(acts)),
        "n_pos_active_nbr": int(np.sum(pos & acts)),
        "frac_pos_all": float(np.mean(pos)),
        "frac_pos_all_cluster_ci95": [float(np.percentile(fpos_b, 2.5)), float(np.percentile(fpos_b, 97.5))],
        "frac_pos_nonzero": float(np.mean(pos[nz])) if np.any(nz) else 0.0,
        "frac_pos_active_nbr": float(np.mean(pos[acts])) if np.any(acts) else 0.0,
        "mean_nats": float(np.mean(vals)),
        "mean_nats_cluster_ci95": [float(np.percentile(pooled_mean_b, 2.5)), float(np.percentile(pooled_mean_b, 97.5))],
        "cluster_mean_nats": float(np.mean(c_means)),
        "cluster_mean_nats_ci95": [float(np.percentile(cmean_b, 2.5)), float(np.percentile(cmean_b, 97.5))],
        "median_nats": float(np.median(vals)),
        "variant_level_wilcoxon_p": v_wil_p,
        "variant_level_ttest_p": v_tt_p,
        "cluster_level_wilcoxon_p": c_wil_p,
        "cluster_level_ttest_p": c_tt_p,
    }


def evaluate_full_carrier_free_cpd_and_v1_stratifications(
    data_dir: Path,
    esm_k4_dir: Path,
    clinvar_path: Path,
    splits_manifest_gz: Path,
    omegafold_json_p: Path,
    r3_model,
    r4_head,
    cal: Dict[str, Any],
    r4_cfg: Dict[str, Any],
    m_max: float,
    esm_ctx: dict,
    device: torch.device,
) -> Dict[str, Any]:
    """Run 100% carrier-free (including K=4 ESM-2 + contacts) cluster-bootstrapped CPD audit + v1 stratifications."""
    t0 = time.perf_counter()
    m3_ev = importlib.import_module("m3_eval_sparsej_all")
    AA3_TO_1 = m3_ev.AA3_TO_1
    P_MISSENSE_RE = m3_ev.P_MISSENSE_RE

    with gzip.open(splits_manifest_gz, "rt", encoding="utf-8") as fh:
        sp_man = json.load(fh)
    sp_by_gid = {str(g["gene_id"]): g for g in sp_man["genes"]}

    with gzip.open(data_dir / "manifest.json.gz", "rt", encoding="utf-8") as fh:
        manifest = json.load(fh)

    by_symbol: Dict[str, List[dict]] = defaultdict(list)
    by_gid: Dict[str, dict] = {}
    for sh in manifest["shards"]:
        sname, sp = sh["shard"], sh["split"]
        sq_npz = np.load(data_dir / "shards" / sname)
        for g in sh["genes"]:
            gid = str(g["gene_id"])
            if "#" not in gid:
                continue
            enst, sym = gid.split("#", 1)
            cpos = sq_npz[f"g{g['local_idx']:03d}_core_hg38_pos"].astype(np.int64)
            pos_map = {int(pos_v): ci for ci, pos_v in enumerate(cpos)}
            srec = sp_by_gid[gid]
            rec = {
                "gene_id": gid,
                "enst_base": enst.split(".")[0],
                "symbol": sym,
                "split": sp,
                "cluster_id": int(srec["cluster_30pct_id"]),
                "in_v1": bool(srec["in_hyphaeon_v1_meme_pretrain"]),
                "lt30_v1": bool(srec["cluster_lt30pct_to_all_hyphaeon_v1_pretrain"]),
                "shard": sname,
                "local_idx": g["local_idx"],
                "L_core": g["L_core"],
                "hg38_full_aa": g["hg38_full_aa"],
                "pos_to_core": pos_map,
            }
            by_symbol[sym].append(rec)
            by_gid[gid] = rec
        sq_npz.close()

    matched_by_gene: Dict[str, Dict[Tuple[int, int], Tuple[int, str, str]]] = defaultdict(dict)
    with gzip.open(clinvar_path, "rt", errors="replace") as f:
        hdr = f.readline().lstrip("#").rstrip("\n").split("\t")
        col = {k: i for i, k in enumerate(hdr)}
        i_type, i_name, i_sym, i_sig, i_asm, i_rev = (
            col["Type"],
            col["Name"],
            col["GeneSymbol"],
            col["ClinicalSignificance"],
            col["Assembly"],
            col["ReviewStatus"],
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

    # Group test-split ClinVar genes + all pathogenic-CPD genes by shard
    test_cv_by_shard: Dict[str, List[Tuple[dict, List[Tuple[int, int, int, int, str]]]]] = defaultdict(list)
    cpd_cand_by_shard: Dict[str, List[Tuple[dict, List[Tuple[int, int, int, str]]]]] = defaultdict(list)

    for gid, d in matched_by_gene.items():
        rec = by_gid[gid]
        if rec["split"] == "test":
            cv_l = [(ci, AA_TO_IDX[r1], ai, lbl, vstr) for (ci, ai), (lbl, vstr, r1) in sorted(d.items()) if lbl in (0, 1)]
            if cv_l:
                test_cv_by_shard[rec["shard"]].append((rec, cv_l))
        p_vars = [(ci, AA_TO_IDX[r1], ai, vstr) for (ci, ai), (lbl, vstr, r1) in sorted(d.items()) if lbl == 1]
        if p_vars:
            cpd_cand_by_shard[rec["shard"]].append((rec, p_vars))

    # 1) Unseen test ClinVar stratified by HyphAeon v1 overlap
    test_cv_rows: List[dict] = []
    for sname, items in sorted(test_cv_by_shard.items()):
        sq_npz = np.load(data_dir / "shards" / sname)
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
        for rec, cv_l in items:
            p = f"g{rec['local_idx']:03d}_"
            cod = sq_npz[p + "enc_codons"].astype(np.int64)
            aas = sq_npz[p + "enc_aas"].astype(np.int64)
            dmat = sq_npz[p + "dist_mat"].astype(np.float64)
            land = infer_full_gene_sparsej_landscape(
                cod, aas, dmat,
                ek_npz[p + "f_esm"], ek_npz[p + "sigma_esm"],
                ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"],
                r3_model, r4_head, cal, r4_cfg, m_max, device,
            )
            x0 = aas[:, 0]
            for ci, ri, ai, lbl, _ in cv_l:
                if int(x0[ci]) != ri:
                    continue
                test_cv_rows.append(
                    {
                        "gene_id": rec["gene_id"],
                        "cluster_id": rec["cluster_id"],
                        "in_v1": rec["in_v1"],
                        "lt30_v1": rec["lt30_v1"],
                        "lbl": int(lbl),
                        "s_esm": -float(land["f_esm"][ci, ai] - land["f_esm"][ci, ri]),
                        "s_r2a": -float(land["w_r2a"][ci, ai] - land["w_r2a"][ci, ri]),
                        "s_r3": -float(land["w_r3"][ci, ai] - land["w_r3"][ci, ri]),
                        "s_r4": -float(land["w_loc_hg38"][ci, ai] - land["w_loc_hg38"][ci, ri]),
                    }
                )
        sq_npz.close()
        ek_npz.close()

    def _sum_cv_sub(sub: List[dict]) -> dict:
        if not sub:
            return {"n_variants": 0}
        y = np.array([r["lbl"] for r in sub], dtype=np.int64)
        out = {
            "n_variants": int(y.size),
            "n_pathogenic": int(np.sum(y == 1)),
            "n_benign": int(np.sum(y == 0)),
            "n_genes": len({r["gene_id"] for r in sub}),
            "n_clusters": len({r["cluster_id"] for r in sub}),
        }
        for mk in ("s_esm", "s_r2a", "s_r3", "s_r4"):
            sc = np.array([r[mk] for r in sub], dtype=np.float64)
            out[mk] = {
                "auroc": float(auroc_score(y, sc)),
                "auprc": float(auprc_score(y, sc)),
            }
        return out

    clinvar_v1_strat = {
        "test_all": _sum_cv_sub(test_cv_rows),
        "test_absent_from_hyphaeon_v1": _sum_cv_sub([r for r in test_cv_rows if not r["in_v1"]]),
        "test_strict_lt30_to_hyphaeon_v1": _sum_cv_sub([r for r in test_cv_rows if r["lt30_v1"]]),
    }

    # 2) 100% Carrier-Free CPD Audit across ALL 480 / 476 CPDs (excluding carriers from K=4 ESM-2 + contacts + co-evo!)
    cpd_full_rows: List[dict] = []
    cpd_noc_rows: List[dict] = []
    n_medoid_was_carrier = 0
    n_masks_total = 0
    n_masks_testable = 0

    for sname, items in sorted(cpd_cand_by_shard.items()):
        sq_npz = np.load(data_dir / "shards" / sname)
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
        for rec, p_vars in items:
            gid = rec["gene_id"]
            p = f"g{rec['local_idx']:03d}_"
            cod = sq_npz[p + "enc_codons"].astype(np.int64)
            aas = sq_npz[p + "enc_aas"].astype(np.int64)
            dmat = sq_npz[p + "dist_mat"].astype(np.float64)
            x0 = aas[:, 0]

            cpds = []
            for ci, ri, ai, vstr in p_vars:
                if int(x0[ci]) != ri:
                    continue
                t_car = np.nonzero(aas[ci, 1:] == ai)[0] + 1
                if t_car.size > 0:
                    cpds.append((ci, ri, ai, vstr, t_car))
            if not cpds:
                continue

            f_esm = ek_npz[p + "f_esm"]
            sig_esm = ek_npz[p + "sigma_esm"]
            e_s, e_d, e_r, e_f = ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"]
            cpos_arr = sq_npz[p + "core_hg38_pos"].astype(np.int64)

            land_full = infer_full_gene_sparsej_landscape(
                cod, aas, dmat, f_esm, sig_esm, e_s, e_d, e_r, e_f,
                r3_model, r4_head, cal, r4_cfg, m_max, device,
            )
            orig_medoids = set(select_k_dispersed_medoids(dmat, cod, k=4))

            # Per-gene memoization of single-taxon ESM-2 (650M) float32 passes across carrier masks
            gene_esm_cache: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            by_mask: Dict[Tuple[int, ...], List[Tuple[int, int, int, str, np.ndarray]]] = defaultdict(list)
            for ctup in cpds:
                by_mask[tuple(int(x) for x in ctup[4].tolist())].append(ctup)

            for car_tuple, c_list in by_mask.items():
                car_set = set(car_tuple)
                n_masks_total += 1
                if not orig_medoids.isdisjoint(car_set):
                    n_medoid_was_carrier += 1
                keep_idx = np.array([t for t in range(cod.shape[1]) if t not in car_set], dtype=np.int64)

                if keep_idx.size >= 4:
                    n_masks_testable += 1
                    cod_k = cod[:, keep_idx]
                    aas_k = aas[:, keep_idx]
                    dmat_k = dmat[np.ix_(keep_idx, keep_idx)]
                    k4_cf = build_k4_graph_from_memoized_esm(
                        gid, cod_k, aas_k, dmat_k, cpos_arr, keep_idx, gene_esm_cache, esm_ctx, r3_model, device
                    )
                    assert set(k4_cf["chosen_orig_medoids"]).isdisjoint(car_set)
                    land_cf = infer_full_gene_sparsej_landscape(
                        cod_k, aas_k, dmat_k,
                        k4_cf["f_esm"], k4_cf["sigma_esm"],
                        k4_cf["edge_src"], k4_cf["edge_dst"], k4_cf["edge_rev"], k4_cf["edge_feat"],
                        r3_model, r4_head, cal, r4_cfg, m_max, device,
                    )
                else:
                    land_cf = None

                for ci, ri, ai, vstr, t_car in c_list:
                    de_full = np.zeros(aas.shape[1], dtype=np.float64)
                    chg_full = False
                    for jj, Jm in land_full["nbrs"][ci]:
                        Jp = np.zeros((20, 21), dtype=np.float64)
                        Jp[:, :20] = Jm
                        de_full += (Jp[ai, :] - Jp[ri, :])[aas[jj, :]]
                        if np.any((aas[jj, t_car] != aas[jj, 0]) & (aas[jj, t_car] < 20)):
                            chg_full = True
                    cpd_full_rows.append(
                        {
                            "gene_id": gid,
                            "cluster_id": rec["cluster_id"],
                            "split": rec["split"],
                            "in_v1": rec["in_v1"],
                            "lt30_v1": rec["lt30_v1"],
                            "variant": vstr,
                            "val": float(np.mean(de_full[t_car]) - de_full[0]),
                            "has_act_chg": chg_full,
                        }
                    )

                    if land_cf is not None:
                        de_cf = np.zeros(aas.shape[1], dtype=np.float64)
                        chg_cf = False
                        for jj, Jm in land_cf["nbrs"][ci]:
                            Jp = np.zeros((20, 21), dtype=np.float64)
                            Jp[:, :20] = Jm
                            de_cf += (Jp[ai, :] - Jp[ri, :])[aas[jj, :]]
                            if np.any((aas[jj, t_car] != aas[jj, 0]) & (aas[jj, t_car] < 20)):
                                chg_cf = True
                        cpd_noc_rows.append(
                            {
                                "gene_id": gid,
                                "cluster_id": rec["cluster_id"],
                                "split": rec["split"],
                                "in_v1": rec["in_v1"],
                                "lt30_v1": rec["lt30_v1"],
                                "variant": vstr,
                                "val": float(np.mean(de_cf[t_car]) - de_cf[0]),
                                "has_act_chg": chg_cf,
                            }
                        )
            gene_esm_cache.clear()
        sq_npz.close()
        ek_npz.close()

    # 3) 30-gene foldability stratified by HyphAeon v1 overlap
    of_doc = load_strict_json(omegafold_json_p)
    f30_all = of_doc["per_gene"]
    f30_abs_v1 = [g for g in f30_all if not sp_by_gid[str(g["gene_id"])]["in_hyphaeon_v1_meme_pretrain"]]
    f30_lt30_v1 = [g for g in f30_all if sp_by_gid[str(g["gene_id"])]["cluster_lt30pct_to_all_hyphaeon_v1_pretrain"]]

    def _f30_sub(sub_g: List[dict], flag_key: str) -> dict:
        hi = [g for g in sub_g if g[flag_key]]
        if not hi:
            return {"n_genes": 0}
        out_m = {}
        for mk in ("Rung0_Rung1_FEL_FlatCF3x4", "Rung2a_K4ESM2", "Rung3_HyphAeon_Site", "Rung4_HyphAeon_SparseJ"):
            n_tot = sum(int(g["denovo_summary"][mk]["n"]) for g in hi)
            n_07 = sum(int(g["denovo_summary"][mk]["n_tm_ge_07"]) for g in hi)
            n_05 = sum(int(g["denovo_summary"][mk]["n_tm_ge_05"]) for g in hi)
            gms = [float(g["denovo_summary"][mk]["tm_score"]["mean"]) for g in hi]
            out_m[mk] = {
                "n_draws": n_tot,
                "frac_tm_ge_07": float(n_07) / max(float(n_tot), 1.0),
                "frac_tm_ge_05": float(n_05) / max(float(n_tot), 1.0),
                "mean_of_gene_means_tm": float(np.mean(gms)),
            }
        return {
            "n_genes": len(hi),
            "n_clusters": len({int(sp_by_gid[str(g["gene_id"])]["cluster_30pct_id"]) for g in hi}),
            "models": out_m,
        }

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "clinvar_unseen_test_v1_stratified": clinvar_v1_strat,
        "foldability_30gene_v1_stratified": {
            "all_30": {
                "esmfold_hi": _f30_sub(f30_all, "is_esmfold_wt_plddt_ge_75"),
                "omegafold_hi": _f30_sub(f30_all, "is_omegafold_wt_plddt_ge_75"),
            },
            "absent_from_hyphaeon_v1_12": {
                "esmfold_hi": _f30_sub(f30_abs_v1, "is_esmfold_wt_plddt_ge_75"),
                "omegafold_hi": _f30_sub(f30_abs_v1, "is_omegafold_wt_plddt_ge_75"),
            },
            "strict_lt30_to_hyphaeon_v1_4": {
                "esmfold_hi": _f30_sub(f30_lt30_v1, "is_esmfold_wt_plddt_ge_75"),
                "omegafold_hi": _f30_sub(f30_lt30_v1, "is_omegafold_wt_plddt_ge_75"),
            },
        },
        "cpd_full_vs_100pct_carrier_free_audit": {
            "n_masks_total": n_masks_total,
            "n_masks_testable": n_masks_testable,
            "n_carrier_masks_evaluated": n_masks_total,
            "n_carrier_masks_overlapping_original_k4_medoids": n_medoid_was_carrier,
            "full_alignment_carrier_included": {
                "all_splits": summarize_cpd_with_cluster_bootstrap(cpd_full_rows, "val", "has_act_chg", seed=20261231),
                "unseen_test_lt30": summarize_cpd_with_cluster_bootstrap(
                    [r for r in cpd_full_rows if r["split"] == "test"], "val", "has_act_chg", seed=20261232
                ),
            },
            "strict_100pct_carrier_free_k4_esm2_contacts_coevo": {
                "all_splits": summarize_cpd_with_cluster_bootstrap(cpd_noc_rows, "val", "has_act_chg", seed=20261233),
                "unseen_test_lt30": summarize_cpd_with_cluster_bootstrap(
                    [r for r in cpd_noc_rows if r["split"] == "test"], "val", "has_act_chg", seed=20261234
                ),
                "unseen_test_strict_lt30_hyphaeon_v1": summarize_cpd_with_cluster_bootstrap(
                    [r for r in cpd_noc_rows if r["split"] == "test" and r["lt30_v1"]], "val", "has_act_chg", seed=20261235
                ),
            },
        },
    }


# =============================================================================
# Block 5 (MJ8): Exact 3,721 x 3,721 Matrix-Exponential vs 4,096-Bridge Check
# =============================================================================
def verify_promoted_checkpoint_exact_two_site_expm(
    r3_model,
    r4_head,
    cal: Dict[str, Any],
    r4_cfg: Dict[str, Any],
    m_max: float,
    device: torch.device,
) -> Dict[str, Any]:
    """Run exact 3,721 x 3,721 sparse expm_multiply vs 4,096 Hobolth-Stone bridges on promoted TPK1 landscape."""
    gdir = PAPER_DIR / "data" / "tpk1"
    b = np.load(gdir / "tpk1_bundle.npz")
    ek = np.load(gdir / "tpk1_v4_k4_edges.npz")
    cod = b["enc_codons"].astype(np.int64)
    aas = b["enc_aas"].astype(np.int64)
    dmat = b["dist_mat"].astype(np.float64)

    land = infer_full_gene_sparsej_landscape(
        cod, aas, dmat,
        ek["f_esm"], ek["sigma_esm"],
        ek["edge_src"], ek["edge_dst"], ek["edge_rev"], ek["edge_feat"],
        r3_model, r4_head, cal, r4_cfg, m_max, device,
    )

    # Identify strongest long-range active pair (|i - j| >= 5) in promoted Rank-6 TPK1 landscape
    best_lr = max(
        ((i, j, Jm) for (i, j), Jm in land["pair_map"].items() if i < j and (j - i) >= 5),
        key=lambda x: float(np.linalg.norm(x[2])),
    )
    i_top, j_top, J_top = best_lr

    def _run_pair_check(i0: int, j0: int, J01: np.ndarray, T: float = 0.5, n_bridges: int = 4096) -> Dict[str, Any]:
        # Proposal unary = w_r3; target coupled = w_r4_unary + J01
        w0_p = land["w_r3"][[i0, j0]].astype(np.float64)
        wu_p = land["w_r4_unary"][[i0, j0]].astype(np.float64)
        al_p = land["alpha_r3"][[i0, j0]].astype(np.float64)
        om_p = land["omega_r3"][[i0, j0]].astype(np.float64)
        Qs = land["Q_syn"].astype(np.float64)
        Qn = land["Q_nsyn"].astype(np.float64)
        pi_cf = land["pi_cf"].astype(np.float64)

        rows, cols, vals = [], [], []
        diag_vals = np.zeros(3721, dtype=np.float64)
        syn_ii, syn_jj = np.nonzero(SYN_MASK_ALL)
        nsyn_ii, nsyn_jj = np.nonzero(NSYN_MASK_ALL)

        for c0 in range(61):
            a0 = int(CODON_TO_AA_IDX[c0])
            for c1 in range(61):
                a1 = int(CODON_TO_AA_IDX[c1])
                s = c0 * 61 + c1
                for cs0, ct0 in zip(syn_ii[syn_ii == c0], syn_jj[syn_ii == c0]):
                    r = al_p[0] * Qs[cs0, ct0]
                    rows.append(s)
                    cols.append(int(ct0) * 61 + c1)
                    vals.append(r)
                    diag_vals[s] -= r
                for cn0, ct0 in zip(nsyn_ii[nsyn_ii == c0], nsyn_jj[nsyn_ii == c0]):
                    an0 = int(CODON_TO_AA_IDX[ct0])
                    de = (wu_p[0, an0] - wu_p[0, a0]) + (J01[an0, a1] - J01[a0, a1])
                    r = al_p[0] * om_p[0] * Qn[cn0, ct0] * float(phi_cap_np(de, m_max=m_max))
                    rows.append(s)
                    cols.append(int(ct0) * 61 + c1)
                    vals.append(r)
                    diag_vals[s] -= r
                for cs1, ct1 in zip(syn_ii[syn_ii == c1], syn_jj[syn_ii == c1]):
                    r = al_p[1] * Qs[cs1, ct1]
                    rows.append(s)
                    cols.append(c0 * 61 + int(ct1))
                    vals.append(r)
                    diag_vals[s] -= r
                for cn1, ct1 in zip(nsyn_ii[nsyn_ii == c1], nsyn_jj[nsyn_ii == c1]):
                    an1 = int(CODON_TO_AA_IDX[ct1])
                    de = (wu_p[1, an1] - wu_p[1, a1]) + (J01[a0, an1] - J01[a0, a1])
                    r = al_p[1] * om_p[1] * Qn[cn1, ct1] * float(phi_cap_np(de, m_max=m_max))
                    rows.append(s)
                    cols.append(c0 * 61 + int(ct1))
                    vals.append(r)
                    diag_vals[s] -= r

        idx_all = np.arange(3721, dtype=np.int64)
        rows.extend(idx_all.tolist())
        cols.extend(idx_all.tolist())
        vals.extend(diag_vals.tolist())
        Q_sp = coo_matrix((vals, (rows, cols)), shape=(3721, 3721)).tocsc()

        # Verify detailed balance on 3,721-state space
        log_pi_2 = np.zeros(3721, dtype=np.float64)
        for c0 in range(61):
            a0 = int(CODON_TO_AA_IDX[c0])
            for c1 in range(61):
                a1 = int(CODON_TO_AA_IDX[c1])
                log_pi_2[c0 * 61 + c1] = (
                    math.log(max(float(pi_cf[c0]), 1e-300))
                    + math.log(max(float(pi_cf[c1]), 1e-300))
                    + wu_p[0, a0]
                    + wu_p[1, a1]
                    + J01[a0, a1]
                )
        log_pi_2 -= float(scipy_logsumexp(log_pi_2))
        pi_2 = np.exp(log_pi_2)
        Q_coo = Q_sp.tocoo()
        Q_dok = Q_sp.todok()
        max_db = 0.0
        for r_i, c_j, q_ij in zip(Q_coo.row, Q_coo.col, Q_coo.data):
            if r_i < c_j and q_ij > 0.0:
                q_ji = float(Q_dok[c_j, r_i])
                max_db = max(max_db, abs(pi_2[r_i] * q_ij - pi_2[c_j] * q_ji))

        # Double-nonsynonymous transition across T=0.5 between two observed TPK1 taxa differing at (i0, j0), or WT -> double mutant
        c_wt0 = int(cod[i0, 0]) if cod[i0, 0] < 61 else 0
        c_wt1 = int(cod[j0, 0]) if cod[j0, 0] < 61 else 0
        a_wt0, a_wt1 = int(CODON_TO_AA_IDX[c_wt0]), int(CODON_TO_AA_IDX[c_wt1])
        # Pick highest-J01 partner state differing in both amino acids
        best_alt = max(
            (
                (c0, c1)
                for c0 in range(61)
                for c1 in range(61)
                if int(CODON_TO_AA_IDX[c0]) != a_wt0 and int(CODON_TO_AA_IDX[c1]) != a_wt1
            ),
            key=lambda p: float(J01[int(CODON_TO_AA_IDX[p[0]]), int(CODON_TO_AA_IDX[p[1]])]),
        )
        cx = np.array([c_wt0, c_wt1], dtype=np.int64)
        cy = np.array([best_alt[0], best_alt[1]], dtype=np.int64)

        s_start = int(cx[0]) * 61 + int(cx[1])
        s_end = int(cy[0]) * 61 + int(cy[1])
        e_vec = np.zeros(3721, dtype=np.float64)
        e_vec[s_start] = 1.0
        p_row = expm_multiply(T * Q_sp.T, e_vec)
        log_p_exact = math.log(max(float(p_row[s_end]), 1e-300))

        # Proposal Rung 3 2-site site-independent CTMC + 4,096 Hobolth-Stone bridges
        Q0_b, pi0_b, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, w0_p, al_p, om_p, m_max=m_max)
        sq0, isq0, ev0, vc0 = m2_base.eigh_site_batch_f64(Q0_b, pi0_b)
        exp_t = np.exp(T * ev0)
        p_ab0 = np.maximum(
            isq0[np.arange(2), cx] * np.sum(vc0[np.arange(2), cx, :] * exp_t * vc0[np.arange(2), cy, :], axis=-1) * sq0[np.arange(2), cy],
            1e-300,
        )
        log_p_r3_indep = float(np.sum(np.log(p_ab0)))
        caches = [m2_base._hobolth_stone_site_cache_f64(Q0_b[vi], float(p_ab0[vi]), T, int(cx[vi]), int(cy[vi])) for vi in range(2)]

        q_nsyn_aa = Qn @ CODON_TO_AA_ONEHOT
        nbr_2 = [[(1, J01)], [(0, J01.T)]]
        ao_2 = al_p * om_p

        def _bridge_est(w_target_u: np.ndarray, use_j: bool, seed: int) -> Tuple[float, float, float]:
            rng_b = np.random.default_rng(seed)
            aa_init = CODON_TO_AA_NP[cx]
            w_loc0 = w_target_u.copy()
            if use_j:
                w_loc0[0] += J01[:, int(aa_init[1])]
                w_loc0[1] += J01[int(aa_init[0]), :]
            de0 = w_loc0 - w_loc0[np.arange(2), aa_init][:, None]
            dw0 = w0_p - w0_p[np.arange(2), aa_init][:, None]
            dlam0 = ao_2 * np.sum(q_nsyn_aa[cx] * (phi_cap_np(de0, m_max=m_max) - phi_cap_np(dw0, m_max=m_max)), axis=-1)
            lws = np.zeros(n_bridges, dtype=np.float64)

            for m in range(n_bridges):
                jmps = []
                for vi, ca in enumerate(caches):
                    n = int(rng_b.choice(ca["ns"], p=ca["pn"]))
                    if n == 0:
                        continue
                    ts = np.sort(rng_b.uniform(0.0, T, size=n))
                    c_prev = ca["cx"]
                    for sm in range(1, n):
                        wv = ca["R"][c_prev, :] * ca["u_vecs"][n - sm]
                        ws = float(wv.sum())
                        if ws <= 0.0:
                            wv = ca["R"][c_prev, :].copy()
                            ws = float(wv.sum())
                        c_nxt = int(rng_b.choice(61, p=wv / ws))
                        if c_nxt != c_prev:
                            jmps.append((float(ts[sm - 1]), vi, c_prev, c_nxt))
                        c_prev = c_nxt
                    if ca["cy"] != c_prev:
                        jmps.append((float(ts[n - 1]), vi, c_prev, ca["cy"]))
                jmps.sort(key=lambda z: z[0])

                c_cur = cx.copy()
                aa_cur = aa_init.copy()
                w_loc = w_loc0.copy()
                dlam = dlam0.copy()
                lw = 0.0
                t_prev = 0.0
                for tc, si, co, cn in jmps:
                    if tc > t_prev:
                        lw -= (tc - t_prev) * float(np.sum(dlam))
                        t_prev = tc
                    ao_c, an_c = int(CODON_TO_AA_NP[co]), int(CODON_TO_AA_NP[cn])
                    c_cur[si] = cn
                    if ao_c != an_c:
                        lw += float(log_phi_cap_np(w_loc[si, an_c] - w_loc[si, ao_c], m_max=m_max)) - float(
                            log_phi_cap_np(w0_p[si, an_c] - w0_p[si, ao_c], m_max=m_max)
                        )
                        aa_cur[si] = an_c
                        if use_j:
                            for jj, Jm in nbr_2[si]:
                                w_loc[jj] += Jm[an_c, :] - Jm[ao_c, :]
                    de_c = w_loc - w_loc[np.arange(2), aa_cur][:, None]
                    dw_c = w0_p - w0_p[np.arange(2), aa_cur][:, None]
                    dlam = ao_2 * np.sum(q_nsyn_aa[c_cur] * (phi_cap_np(de_c, m_max=m_max) - phi_cap_np(dw_c, m_max=m_max)), axis=-1)
                if T > t_prev:
                    lw -= (T - t_prev) * float(np.sum(dlam))
                lws[m] = lw

            delta_est = float(scipy_logsumexp(lws) - math.log(float(n_bridges)))
            wn = np.exp(lws - float(scipy_logsumexp(lws)))
            ess = float(1.0 / max(float(np.sum(wn * wn)), 1e-30))
            max_abs_lw = float(np.max(np.abs(lws)))
            return log_p_r3_indep + delta_est, ess, max_abs_lw

        log_p_gamma0, ess_g0, max_lw_g0 = _bridge_est(w0_p, False, 20261240)
        log_p_bridge, ess_g1, _ = _bridge_est(wu_p, True, 20261241)

        return {
            "pair_0based": [int(i0), int(j0)],
            "pair_1based": [int(i0 + 1), int(j0 + 1)],
            "wt_aa_pair": f"{AA_ORDER[a_wt0]}{i0+1}-{AA_ORDER[a_wt1]}{j0+1}",
            "target_aa_pair": f"{AA_ORDER[int(CODON_TO_AA_IDX[cy[0]])]}{i0+1}-{AA_ORDER[int(CODON_TO_AA_IDX[cy[1]])]}{j0+1}",
            "J_fro": float(np.linalg.norm(J01)),
            "rho_pair": [float(land["rho_i"][i0]), float(land["rho_i"][j0])],
            "T": T,
            "n_bridges": n_bridges,
            "max_3721_detailed_balance_err": max_db,
            "gamma0_max_abs_log_weight": max_lw_g0,
            "gamma0_abs_err_vs_r3_exact": abs(log_p_gamma0 - log_p_r3_indep),
            "gamma0_ESS": ess_g0,
            "log_p_r3_proposal": log_p_r3_indep,
            "log_p_coupled_exact_3721_expm": log_p_exact,
            "log_p_coupled_4096_bridges": log_p_bridge,
            "abs_err_bridges_vs_exact_3721_nats": abs(log_p_bridge - log_p_exact),
            "coupled_ESS_of_4096": ess_g1,
        }

    j_25_128 = land["pair_map"].get((25, 128), np.zeros((20, 20), dtype=np.float64))
    j_168_229 = land["pair_map"].get((168, 229), np.zeros((20, 20), dtype=np.float64))
    return {
        "tpk1_strongest_long_range_pair_promoted": _run_pair_check(i_top, j_top, J_top, T=0.5, n_bridges=4096),
        "tpk1_lys169_glu230_T0p20_promoted": _run_pair_check(168, 229, j_168_229, T=0.20, n_bridges=4096),
        "tpk1_lys169_glu230_T0p50_promoted": _run_pair_check(168, 229, j_168_229, T=0.50, n_bridges=4096),
        "tpk1_gln26_ala129_under_promoted": _run_pair_check(25, 128, j_25_128, T=0.5, n_bridges=4096),
    }


# =============================================================================
# Block 6 (MJ1, MJ18): Pinion 435-Clade S9 & 257-Clade rbcL Paired Bootstraps + Spike Audit
# =============================================================================
PINION_RECALL_Q = 0.10


class CladeBootstrapLocal:
    def __init__(self, clade_idx: np.ndarray, reps: int = 5000, seed: int = 0):
        self.clade = clade_idx
        self.n_clades = int(clade_idx.max()) + 1
        rng = np.random.default_rng(seed)
        self.pick = rng.integers(0, self.n_clades, size=(reps, self.n_clades))

    def summarize(self, vals: np.ndarray) -> Tuple[float, float, float]:
        sums = np.bincount(self.clade, weights=vals, minlength=self.n_clades)
        cnts = np.bincount(self.clade, minlength=self.n_clades).astype(np.float64)
        means = sums[self.pick].sum(1) / np.maximum(cnts[self.pick].sum(1), 1.0)
        return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score_pinion_compact_test_events(
    te: dict,
    mu12: np.ndarray,
    spec: dict,
    m_max: float = 15.0,
) -> Dict[str, np.ndarray]:
    """Pure-NumPy Pinion 19L AA / 9L NT candidate evaluator over pre-indexed unique test parents."""
    up_L = te["up_L"]
    up_aligned_aa = te["up_aligned_aa"]
    up_ref_flat = te["up_ref_flat"]
    up_ref_off = te["up_ref_off"]
    cand_k = te["cand_k"]
    cand_col = te["cand_col"]
    cand_ref = te["cand_ref"]
    cand_var = te["cand_var"]
    cand_cfrom = te["cand_cfrom"]
    cand_cto = te["cand_cto"]
    cand_mutype = te["cand_mutype"]
    cand_off = te["cand_off"]
    ev_upidx = te["ev_upidx"]
    ev_obs_nspos = te["ev_obs_nspos"]
    ev_k_obs = te["ev_k_obs"]
    ev_a_obs = te["ev_a_obs"]

    n_up = len(up_L)
    n_ev = len(ev_upidx)
    dna_mode = spec.get("dna_mode", "mu12")
    Q_mut = spec.get("Q_mut")
    w_site = spec["w_site"]
    log_rate_site = spec.get("log_rate_site")
    epistatic_mode = spec.get("epistatic_mode", "none")
    nbrs = spec.get("nbrs")
    W = w_site.shape[0]

    parent_p_ns: List[Optional[np.ndarray]] = [None] * n_up
    parent_cell_sums: List[Optional[np.ndarray]] = [None] * n_up
    parent_nonwt_probs: List[Optional[np.ndarray]] = [None] * n_up

    for upi in range(n_up):
        s0, s1 = int(cand_off[upi]), int(cand_off[upi + 1])
        ks = cand_k[s0:s1]
        cols = cand_col[s0:s1]
        refs = cand_ref[s0:s1]
        vars_ = cand_var[s0:s1]

        if dna_mode == "mu12":
            logw = np.log(np.clip(mu12[cand_mutype[s0:s1]], 1e-30, None))
        elif dna_mode == "qmut":
            logw = np.log(np.clip(Q_mut[cand_cfrom[s0:s1], cand_cto[s0:s1]], 1e-30, None))
        else:
            logw = np.zeros(s1 - s0, dtype=np.float64)

        if epistatic_mode == "none":
            de = w_site[cols, vars_] - w_site[cols, refs]
        else:
            al_aa = up_aligned_aa[upi]
            w_loc = w_site.copy()
            for ii in range(W):
                for jj, Jm in nbrs[ii]:
                    aj = int(al_aa[jj])
                    if aj < 20:
                        w_loc[ii] += Jm[:, aj]
            de = w_loc[cols, vars_] - w_loc[cols, refs]

        logw = logw + log_phi_cap_np(de, m_max=m_max)
        if log_rate_site is not None:
            logw = logw + log_rate_site[cols]

        w_ns = np.exp(logw - np.max(logw))
        p_ns = w_ns / float(w_ns.sum())
        parent_p_ns[upi] = p_ns

        Lp = int(up_L[upi])
        cell_sums = np.zeros((Lp, 20), dtype=np.float64)
        np.add.at(cell_sums, (ks, vars_), p_ns)
        parent_cell_sums[upi] = cell_sums

        r0, r1 = int(up_ref_off[upi]), int(up_ref_off[upi + 1])
        wt_mask = np.zeros((Lp, 20), dtype=bool)
        wt_mask[np.arange(Lp), up_ref_flat[r0:r1]] = True
        parent_nonwt_probs[upi] = cell_sums[~wt_mask]

    ig_aa = np.empty(n_ev, dtype=np.float64)
    rq_aa = np.empty(n_ev, dtype=np.float64)
    ig_ns = np.empty(n_ev, dtype=np.float64)
    rq_ns = np.empty(n_ev, dtype=np.float64)

    for i in range(n_ev):
        upi = int(ev_upidx[i])
        p_ns_i = parent_p_ns[upi]
        assert p_ns_i is not None
        p_obs_ns = float(p_ns_i[int(ev_obs_nspos[i])])
        n_cands_ns = len(p_ns_i)
        ig_ns[i] = math.log(max(p_obs_ns, 1e-30) * n_cands_ns)
        rq_ns[i] = (int((p_ns_i > p_obs_ns).sum()) + (int((p_ns_i == p_obs_ns).sum()) + 1.0) / 2.0) / n_cands_ns

        Lp = int(up_L[upi])
        grid = 19 * Lp
        cs_i = parent_cell_sums[upi]
        nonwt_i = parent_nonwt_probs[upi]
        assert cs_i is not None and nonwt_i is not None
        p_obs_aa = float(cs_i[int(ev_k_obs[i]), int(ev_a_obs[i])])
        ig_aa[i] = math.log(max(p_obs_aa, 1e-30) * grid)
        rq_aa[i] = (int((nonwt_i > p_obs_aa).sum()) + (int((nonwt_i == p_obs_aa).sum()) + 1.0) / 2.0) / grid

    return {"ig_aa": ig_aa, "rq_aa": rq_aa, "ig_ns": ig_ns, "rq_ns": rq_ns}


def evaluate_pinion_repaired_bootstraps_and_spike(
    toga_root: Path,
    r3_model,
    r4_head,
    cal: Dict[str, Any],
    r4_cfg: Dict[str, Any],
    m_max: float,
    device: torch.device,
) -> Dict[str, Any]:
    m4_dir = toga_root / "v4_overnight" / "m4"
    z = np.load(m4_dir / "bundles" / "pinion_k4_bundle.npz", allow_pickle=False)
    meta = json.loads(bytes(z["meta_json_bytes"]).decode("utf-8"))

    ds_scores: Dict[str, Dict[str, Dict[str, List[np.ndarray]]]] = {
        "rubisco": defaultdict(lambda: defaultdict(list)),
        "s9": defaultdict(lambda: defaultdict(list)),
    }
    ds_pathways: List[str] = []

    for fr_obj in meta["frames"]:
        ds = fr_obj["dataset"]
        frame = fr_obj["frame"]
        p = f"{frame}_"
        fmeta = meta["frame_meta"][frame]
        enc_cod = z[p + "enc_codons"].astype(np.int64)
        enc_aa = z[p + "enc_aas"].astype(np.int64)
        dmat = z[p + "dist_mat"].astype(np.float64)
        f_esm = z[p + "f_esm"].astype(np.float32)
        sig_esm = z[p + "sigma_esm"].astype(np.float32)
        e_src, e_dst, e_rev, e_feat = z[p + "edge_src"], z[p + "edge_dst"], z[p + "edge_rev"], z[p + "edge_feat"]
        mu12 = z[p + "mu12"].astype(np.float64)

        land = infer_full_gene_sparsej_landscape(
            enc_cod, enc_aa, dmat, f_esm, sig_esm, e_src, e_dst, e_rev, e_feat,
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        te = {
            "up_L": z[p + "te_up_L"],
            "up_aligned_aa": z[p + "te_up_aligned_aa"],
            "up_ref_flat": z[p + "te_up_ref_aa_flat"],
            "up_ref_off": z[p + "te_up_ref_offsets"],
            "cand_k": z[p + "te_cand_k"].astype(np.int64),
            "cand_col": z[p + "te_cand_col"].astype(np.int64),
            "cand_ref": z[p + "te_cand_ref"].astype(np.int64),
            "cand_var": z[p + "te_cand_var"].astype(np.int64),
            "cand_cfrom": z[p + "te_cand_cfrom"].astype(np.int64),
            "cand_cto": z[p + "te_cand_cto"].astype(np.int64),
            "cand_mutype": z[p + "te_cand_mutype"].astype(np.int64),
            "cand_off": z[p + "te_cand_offsets"].astype(np.int64),
            "ev_upidx": z[p + "te_ev_upidx"].astype(np.int64),
            "ev_obs_nspos": z[p + "te_ev_obs_nspos"].astype(np.int64),
            "ev_k_obs": z[p + "te_ev_k_obs"].astype(np.int64),
            "ev_a_obs": z[p + "te_ev_a_obs"].astype(np.int64),
        }
        if ds == "rubisco":
            ds_pathways.extend(fmeta["te_ev_pathways"])

        r3_log_ao = np.log(np.clip(land["alpha_r3"] * land["omega_r3"], 1e-6, 50.0))
        q_mut_land = land["Q_syn"] + land["Q_nsyn"]
        land_potts = {**land, "kappa_glob": 0.0}
        specs = {
            "Rung3_Site_ZS_CF3x4": {
                "dna_mode": "qmut", "Q_mut": q_mut_land, "phi_mode": "phi_cap",
                "w_site": land["w_r3"], "log_rate_site": r3_log_ao,
            },
            "Rung3_Site_ZS_mu12": {
                "dna_mode": "mu12", "phi_mode": "phi_cap",
                "w_site": land["w_r3"], "log_rate_site": r3_log_ao,
            },
            "Rung4_SparseJ_ZS_CF3x4": {
                "dna_mode": "qmut", "Q_mut": q_mut_land, "phi_mode": "phi_cap",
                "w_site": land["w_r4_unary"], "log_rate_site": r3_log_ao,
                "epistatic_mode": "potts", "nbrs": land["nbrs"], "land": land_potts,
            },
            "Rung4_SparseJ_ZS_mu12": {
                "dna_mode": "mu12", "phi_mode": "phi_cap",
                "w_site": land["w_r4_unary"], "log_rate_site": r3_log_ao,
                "epistatic_mode": "potts", "nbrs": land["nbrs"], "land": land_potts,
            },
        }
        for mname, sp in specs.items():
            sc = score_pinion_compact_test_events(te, mu12, sp, m_max=m_max)
            for k, arr in sc.items():
                ds_scores[ds][mname][k].append(arr)
    z.close()

    pinion_out: Dict[str, Any] = {}
    scores_map = {"rubisco": meta["scores_rubisco"], "s9": meta["scores_s9"]}
    for ds in ("rubisco", "s9"):
        ref_scores = scores_map[ds]
        # TRUE held-out clade indices (257 on rubisco, 435 on s9)
        clade_idx = np.asarray(ref_scores["clade"], dtype=np.int64)
        boot = CladeBootstrapLocal(clade_idx, reps=5000, seed=0)
        pin_p_ig = np.asarray(ref_scores["primary"]["ig_aa"], dtype=np.float64)
        pin_cf_ig = np.asarray(ref_scores["arms"]["context_free"]["ig_aa"], dtype=np.float64)

        ds_res: Dict[str, Any] = {
            "n_true_heldout_clades": int(clade_idx.max()) + 1,
            "n_events": int(len(clade_idx)),
            "models": {},
        }
        ig_by_m: Dict[str, np.ndarray] = {}
        for mname, arrays in ds_scores[ds].items():
            ig_arr = np.concatenate(arrays["ig_aa"])
            rec_arr = (np.concatenate(arrays["rq_aa"]) <= PINION_RECALL_Q).astype(np.float64)
            igns_arr = np.concatenate(arrays["ig_ns"])
            recns_arr = (np.concatenate(arrays["rq_ns"]) <= PINION_RECALL_Q).astype(np.float64)
            ig_by_m[mname] = ig_arr
            ig_m, ig_lo, ig_hi = boot.summarize(ig_arr)
            rc_m, rc_lo, rc_hi = boot.summarize(rec_arr)
            igns_m, igns_lo, igns_hi = boot.summarize(igns_arr)
            rcns_m, rcns_lo, rcns_hi = boot.summarize(recns_arr)
            dp_m, dp_lo, dp_hi = boot.summarize(ig_arr - pin_p_ig)
            dc_m, dc_lo, dc_hi = boot.summarize(ig_arr - pin_cf_ig)
            ds_res["models"][mname] = {
                "ig_aa": ig_m,
                "ig_aa_ci95": [ig_lo, ig_hi],
                "recall_aa_at_10pct": rc_m,
                "recall_aa_ci95": [rc_lo, rc_hi],
                "ig_ns": igns_m,
                "ig_ns_ci95": [igns_lo, igns_hi],
                "recall_ns_at_10pct": rcns_m,
                "recall_ns_ci95": [rcns_lo, rcns_hi],
                "delta_ig_aa_vs_pinion_primary": dp_m,
                "delta_vs_primary_ci95": [dp_lo, dp_hi],
                "delta_ig_aa_vs_pinion_cf": dc_m,
                "delta_vs_cf_ci95": [dc_lo, dc_hi],
            }

        # Paired Rung 4 - Rung 3 differences
        d43_cf, d43_cf_lo, d43_cf_hi = boot.summarize(ig_by_m["Rung4_SparseJ_ZS_CF3x4"] - ig_by_m["Rung3_Site_ZS_CF3x4"])
        d43_mu, d43_mu_lo, d43_mu_hi = boot.summarize(ig_by_m["Rung4_SparseJ_ZS_mu12"] - ig_by_m["Rung3_Site_ZS_mu12"])
        ds_res["paired_r4_minus_r3_ig_aa_cf3x4"] = {"delta": d43_cf, "ci95": [d43_cf_lo, d43_cf_hi]}
        ds_res["paired_r4_minus_r3_ig_aa_mu12"] = {"delta": d43_mu, "ci95": [d43_mu_lo, d43_mu_hi]}

        if ds == "rubisco":
            pw_counts = Counter(ds_pathways)
            ds_res["pathway_counts_exact"] = {str(k): int(v) for k, v in sorted(pw_counts.items())}
        pinion_out[ds] = ds_res

    # SARS-CoV-2 Spike pure Delta E vs log_selection summary from archived viral_dasm + bars_v2_local
    sanitized_vd_p = PAPER_DIR / "data" / "eval_viral_dasm_head2head.json"
    if sanitized_vd_p.exists():
        v_doc = load_strict_json(sanitized_vd_p)
    else:
        v_doc = json.loads((toga_root / "results_v4_overnight" / "eval_viral_dasm_head2head.json").read_text(encoding="utf-8"))
    b_loc = load_strict_json(PAPER_DIR / "data" / "eval_chemistry_controls.json")
    dom_rows = v_doc.get("domain_stratified_dms_correlations", [])
    dom_summary: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in dom_rows:
        if r.get("stratum") == "all" and r.get("pearson_r") is not None and math.isfinite(float(r["pearson_r"])):
            dom_summary[str(r["domain"])][str(r["predictor"])].append(float(r["pearson_r"]))
    dom_means = {
        dom: {pr: round(float(np.mean(vals)), 5) for pr, vals in sorted(pmap.items())}
        for dom, pmap in sorted(dom_summary.items())
    }

    return {
        "pinion_repaired_clade_bootstraps": pinion_out,
        "spike_pure_delta_E_vs_log_selection": {
            "overall_from_bars_v2_local": b_loc.get("spike_dms_audit", {}),
            "domain_mean_pearson_r_from_viral_dasm": dom_means,
        },
    }


# =============================================================================
# Main Orchestrator
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toga-root", type=str, default=str(ROOT / "hyphaeon_gen_toga"))
    ap.add_argument("--esm-k4-dir", type=str, default="")
    ap.add_argument("--bench-dir", type=str, default="")
    ap.add_argument("--dms-zip", type=str, default="")
    ap.add_argument("--bench-cache-pt", type=str, default="")
    ap.add_argument("--rank4-ckpt", type=str, default="")
    ap.add_argument("--out-json", type=str, default=str(PAPER_DIR / "data" / "eval_methodology_sensitivity_controls.json"))
    ap.add_argument("--eb-calib-cache", type=str, default="")
    ap.add_argument("--ctx36-cache-dir", type=str, default="")
    ap.add_argument("--precomputed-b356-json", type=str, default="")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    t_all = time.perf_counter()
    toga_root = Path(args.toga_root)
    ckpt_p = REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"
    splits_gz = PAPER_DIR / "data" / "toga_v4_splits_manifest.json.gz"
    omegafold_p = PAPER_DIR / "data" / "eval_30gene_omegafold.json"
    bars_m3_p = PAPER_DIR / "data" / "eval_overlap_controls.json"

    data_dir = toga_root / "data"
    esm_k4_dir = Path(args.esm_k4_dir) if args.esm_k4_dir else (toga_root / "esm2_k4_shards")
    clinvar_p = toga_root / "eval_data" / "variant_summary.txt.gz"
    bundle100_p = toga_root / "v4_overnight" / "m2" / "toga_test100_bundle.npz"
    meta100_p = toga_root / "v4_overnight" / "m2" / "toga_test100_meta.json"
    b100_p = toga_root / "results_v4_overnight" / "eval_100gene_phylo_baselines.json"
    pinion_b_p = toga_root / "v4_overnight" / "m4" / "bundles" / "pinion_k4_bundle.npz"

    r6_dir = toga_root / "v4_rank6_distill"
    bench_dir = Path(args.bench_dir) if args.bench_dir else (r6_dir / "local_bench_inputs" / "experiments")
    dms_zip_p = Path(args.dms_zip) if args.dms_zip else (toga_root / "eval_data" / "DMS_ProteinGym_substitutions.zip")
    if not dms_zip_p.exists():
        dms_zip_p = r6_dir / "local_bench_inputs" / "DMS_ProteinGym_substitutions.zip"
    bench_cache_p = Path(args.bench_cache_pt) if args.bench_cache_pt else (r6_dir / "local_bench_k4_r3_cache.pt")
    rank4_ckpt_p = Path(args.rank4_ckpt) if args.rank4_ckpt else (toga_root / "checkpoints_v4_sparsej" / "hyphaeon_gen_v4_rung4_sparsej_best.pt")
    if not rank4_ckpt_p.exists():
        rank4_ckpt_p = r6_dir / "local_ckpts" / "hyphaeon_gen_v4_rung4_sparsej_best.pt"

    preflight_require_paths(
        [
            ("promoted_v4_sparsej_ckpt", ckpt_p),
            ("toga_v4_splits_manifest_gz", splits_gz),
            ("eval_30gene_omegafold_json", omegafold_p),
            ("toga_data_manifest_gz", data_dir / "manifest.json.gz"),
            ("clinvar_variant_summary_gz", clinvar_p),
            ("toga_test100_bundle_npz", bundle100_p),
            ("toga_test100_meta_json", meta100_p),
            ("eval_100gene_phylo_baselines_json", b100_p),
            ("pinion_k4_bundle_npz", pinion_b_p),
            ("proteingym_bench_cache_pt", bench_cache_p),
            ("dms_proteingym_zip", dms_zip_p),
            ("rank4_ckpt", rank4_ckpt_p),
        ],
        script_name="eval_methodology_sensitivity_controls.py",
    )
    _ensure_external_helpers(toga_root)

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    loaded = load_hyphaeon_gen(str(ckpt_p), device=str(dev))
    r3_model = loaded["r3_model"]
    r4_head = loaded["r4_head"]
    cal = loaded["calib"]
    r4_cfg = loaded["r4_cfg"]
    m_max = float(loaded["m_max"])

    with gzip.open(splits_gz, "rt", encoding="utf-8") as fh:
        sp_man = json.load(fh)
    sp_by_gid = {str(g["gene_id"]): g for g in sp_man["genes"]}

    print(f"=== [1/6] CR1: Calibrating EB-Dirichlet (2p & 5p) Across All 4 Weighting Schemes ({args.workers} workers) ===", flush=True)
    if args.eb_calib_cache and Path(args.eb_calib_cache).exists():
        eb_calib = load_strict_json(Path(args.eb_calib_cache))
        print(f"  [CR1] Loaded cached EB calibration from {args.eb_calib_cache}", flush=True)
    else:
        eb_calib = load_and_calibrate_eb_all_schemes(data_dir, esm_k4_dir, cal, m_max, args.workers)
        if args.eb_calib_cache:
            dump_strict_json(eb_calib, Path(args.eb_calib_cache))

    # Also compute exact TPK1 & FOXP3 N_eff (full64 and K=4) across all 4 weighting schemes
    tf_weight_audit: Dict[str, Any] = {}
    for pref in ("tpk1", "foxp3"):
        zb = np.load(PAPER_DIR / "data" / pref / f"{pref}_bundle.npz")
        c_tf = zb["enc_codons"].astype(np.int64)
        a_tf = zb["enc_aas"].astype(np.int64)
        d_tf = zb["dist_mat"].astype(np.float64)
        v_tf = c_tf < 61
        med4 = select_k_dispersed_medoids(d_tf, c_tf, k=4)
        c4_tf, a4_tf, d4_tf = c_tf[:, med4], a_tf[:, med4], d_tf[np.ix_(med4, med4)]
        v4_tf = a4_tf < 20
        tf_weight_audit[pref] = {}
        for sc in ("leaf_ref_acl", "midpoint_nj_acl", "henikoff", "uniform"):
            w64 = compute_scheme_weights(sc, c_tf, a_tf, d_tf, v_tf)
            w64_g = compute_scheme_weights(sc, c_tf, a_tf, d_tf, np.ones((1, c_tf.shape[1]), dtype=bool))[0]
            w4 = compute_scheme_weights(sc, c4_tf, a4_tf, d4_tf, v4_tf)
            w4_g = compute_scheme_weights(sc, c4_tf, a4_tf, d4_tf, np.ones((1, len(med4)), dtype=bool))[0]
            tf_weight_audit[pref][sc] = {
                "full64_global_neff": float(1.0 / np.sum(w64_g * w64_g)),
                "full64_sitewise_mean_neff": float(np.mean(1.0 / np.maximum(np.sum(w64 * w64, axis=1), 1e-12))),
                "k4_global_neff": float(1.0 / np.sum(w4_g * w4_g)),
                "k4_sitewise_mean_neff": float(np.mean(1.0 / np.maximum(np.sum(w4 * w4, axis=1), 1e-12))),
            }

    print(f"=== [2/6] CR1 & CR4: Extracting Context-Only K=4 ESM-2 + Contacts + Co-evo Graph on Test-100 ({dev}) ===", flush=True)
    t_b2 = time.perf_counter()
    esm_ctx = load_esm2_650m_context(dev)
    meta100 = load_strict_json(meta100_p)
    b100 = load_strict_json(b100_p)
    r3_by_gid = {str(g["gene_id"]): g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"] for g in b100["per_gene"]}

    npz100 = np.load(bundle100_p)
    jobs100: List[Dict[str, Any]] = []
    for idx_g, g in enumerate(meta100["genes"]):
        bidx = int(g["bundle_idx"])
        gid = str(g["gene_id"])
        cid = int(sp_by_gid[gid]["cluster_30pct_id"])
        p = f"g{bidx:03d}_"
        cod = npz100[p + "enc_codons"].astype(np.int64)
        aas = npz100[p + "enc_aas"].astype(np.int64)
        dmat = npz100[p + "dist_mat"].astype(np.float64)
        f_esm_full = npz100[p + "f_esm"].astype(np.float32)

        L, N = cod.shape
        root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
        tspec = compile_level_tree(root_id, ch_map, N, n_nodes)
        seed = int(hashlib.md5(gid.encode("utf-8")).hexdigest()[:8], 16)
        in_idx, out_idx = sample_lco_clade_split(
            tspec, dmat, np.random.default_rng(seed), n_in_min=36, n_in_max=36, n_out_min=12, n_out_max=16, require_true_clade=True
        )
        cod_in = cod[:, in_idx]
        aas_in = aas[:, in_idx]
        dmat_in = dmat[np.ix_(in_idx, in_idx)]

        # 100% context-only K=4 ESM-2 marginals + contacts + Aeon/MSA co-evo graph + Rung 3 + Rung 4 Sparse-J
        c_p = (Path(args.ctx36_cache_dir) / f"b{bidx:03d}_ctx36.npz") if args.ctx36_cache_dir else None
        if c_p is not None:
            c_p.parent.mkdir(parents=True, exist_ok=True)
        k4_in = extract_k4_esm2_and_graph(f"{gid}_ctx36", cod_in, aas_in, dmat_in, r3_model, dev, cache_path=c_p)
        land_strict = infer_full_gene_sparsej_landscape(
            cod_in, aas_in, dmat_in,
            k4_in["f_esm"], k4_in["sigma_esm"],
            k4_in["edge_src"], k4_in["edge_dst"], k4_in["edge_rev"], k4_in["edge_feat"],
            r3_model, r4_head, cal, r4_cfg, m_max, dev,
        )

        jobs100.append(
            {
                "toga_root": str(toga_root),
                "bundle_idx": bidx,
                "gene_id": gid,
                "cluster_id": cid,
                "enc_codons": cod.astype(np.uint8),
                "enc_aas": aas.astype(np.uint8),
                "dist_mat": dmat,
                "f_esm_full": f_esm_full,
                "f_esm_in": k4_in["f_esm"],
                "cal": cal,
                "m_max": m_max,
                "eb_calib": eb_calib,
                "in_idx": in_idx,
                "out_idx": out_idx,
                "w_r3_strict": land_strict["w_r3"],
                "w_rho_strict": land_strict["w_r4_unary"],
                "w_med_strict": land_strict["w_eff_medoid"],
                "alpha_r3_strict": land_strict["alpha_r3"],
                "omega_r3_strict": land_strict["omega_r3"],
                "nbrs_strict": land_strict["nbrs"],
            }
        )
        if (idx_g + 1) % 25 == 0:
            print(f"  [Context-only K=4 + R4] {idx_g + 1}/100 genes extracted ({time.perf_counter()-t_b2:.1f}s)", flush=True)
    npz100.close()

    ctx_sp = mp.get_context("spawn")
    with ctx_sp.Pool(processes=min(args.workers, 20)) as pool100:
        res100 = list(pool100.imap_unordered(_test100_worker, sorted(jobs100, key=lambda x: -x["enc_codons"].shape[0])))
    res100.sort(key=lambda r: r["bundle_idx"])

    # Aggregate Test-100 CR1 & CR4
    tot_L100 = sum(int(r["L_core"]) for r in res100)
    tot_out100 = sum(int(r["n_out_obs"]) for r in res100)
    cids_100 = sorted({int(r["cluster_id"]) for r in res100})
    c2i_100 = {c: idx for idx, c in enumerate(cids_100)}
    C100 = len(cids_100)
    ng_c100 = np.zeros(C100, dtype=np.float64)
    out_c100 = np.zeros(C100, dtype=np.float64)
    for r in res100:
        ci = c2i_100[int(r["cluster_id"])]
        ng_c100[ci] += 1.0
        out_c100[ci] += float(r["n_out_obs"])

    r3_tot_bic = float(b100["aggregate_models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["total_bic"])
    r0_tot_bic = float(b100["aggregate_models"]["1_Rung0_MG94_MultiHit"]["total_bic"])

    cr1_schemes_agg: Dict[str, Any] = {}
    for sc in ("leaf_ref_acl", "midpoint_nj_acl", "henikoff", "uniform"):
        sc_obj: Dict[str, Any] = {
            "mean_site_neff_full64": float(np.mean([r["schemes"][sc]["mean_site_neff_full64"] for r in res100])),
            "mean_site_neff_ctx36": float(np.mean([r["schemes"][sc]["mean_site_neff_ctx36"] for r in res100])),
            "mean_poly_entropy_full64": float(np.mean([r["schemes"][sc]["mean_poly_entropy_full64"] for r in res100])),
        }
        for ek in ("eb2", "eb5"):
            t_ll = sum(float(r["schemes"][sc][ek]["tree_ll"]) for r in res100)
            t_bic = sum(float(r["schemes"][sc][ek]["bic"]) for r in res100)
            t_aicc = sum(float(r["schemes"][sc][ek]["aicc"]) for r in res100)
            ch_c = sum(float(r["schemes"][sc][ek]["cherry_cond_total"]) for r in res100)
            ch_n = sum(int(r["schemes"][sc][ek]["cherry_n_pairs"]) for r in res100)
            va_c = sum(float(r["schemes"][sc][ek]["cherry_var_aa_total"]) for r in res100)
            va_n = sum(int(r["schemes"][sc][ek]["cherry_n_var_aa"]) for r in res100)
            lco_ll = sum(float(r["schemes"][sc][ek]["lco_strict_ll"]) for r in res100)
            r3_wins_bic = sum(
                1 for r in res100 if float(r3_by_gid[r["gene_id"]]["bic"]) < float(r["schemes"][sc][ek]["bic"])
            )
            r3_wins_lco = sum(
                1
                for r in res100
                if float(r["lco_strict_felsenstein"]["r3_ll"]) > float(r["schemes"][sc][ek]["lco_strict_ll"])
            )
            num_r3_vs_eb = np.zeros(C100, dtype=np.float64)
            for r in res100:
                num_r3_vs_eb[c2i_100[int(r["cluster_id"])]] += float(
                    r["lco_strict_felsenstein"]["r3_ll"] - r["schemes"][sc][ek]["lco_strict_ll"]
                )
            sc_obj[ek] = {
                "tree_ll_per_codon": t_ll / tot_L100,
                "total_bic": t_bic,
                "delta_bic_vs_rung0": t_bic - r0_tot_bic,
                "delta_bic_r3_minus_eb": r3_tot_bic - t_bic,
                "r3_wins_bic_of_100": r3_wins_bic,
                "sister_cherry_all_cond_ll": ch_c / max(ch_n, 1),
                "sister_cherry_var_aa_cond_ll": va_c / max(va_n, 1),
                "lco_strict_ll_per_out_codon": lco_ll / max(tot_out100, 1),
                "r3_wins_lco_strict_of_100": r3_wins_lco,
                "r3_minus_eb_lco_strict_bootstrap": cluster_bootstrap_ratio_and_mean(
                    cids_100, num_r3_vs_eb, out_c100, ng_c100, 100, args.n_boot, 20261250
                ),
            }
        cr1_schemes_agg[sc] = sc_obj

    # Aggregate CR4 Test-100 LCO_strict for Static-Medoid R4 & Coupled 64-bridge Rung 4
    num_med_vs_r3 = np.zeros(C100, dtype=np.float64)
    num_r4ch_vs_r3 = np.zeros(C100, dtype=np.float64)
    num_dynch_vs_med = np.zeros(C100, dtype=np.float64)
    den_ch_out = np.zeros(C100, dtype=np.float64)
    w_out_all: List[float] = []
    for r in res100:
        ci = c2i_100[int(r["cluster_id"])]
        num_med_vs_r3[ci] += float(
            r["lco_strict_felsenstein"]["static_medoid_r4_ll"] - r["lco_strict_felsenstein"]["r3_ll"]
        )
        hc = r["lco_strict_heldout_cherries"]
        num_r4ch_vs_r3[ci] += float(hc["r4_coupled_64bridge_delta_nats"])
        num_dynch_vs_med[ci] += float(hc["dynamic_over_medoid_nats"])
        den_ch_out[ci] += float(hc["n_out_cherry_codons"])
        w_out_all.extend(hc["w_cherry_out_obs"])

    cr4_test100_lco_strict = {
        "n_genes": 100,
        "n_clusters": C100,
        "context_medoid_target_clade_overlap_genes": 0,
        "felsenstein_lco_strict_per_out_codon": {
            mk: sum(float(r["lco_strict_felsenstein"][mk]) for r in res100) / max(tot_out100, 1)
            for mk in ("r0_ll", "r2a_ll", "r3_ll", "attenuation_only_r4_ll", "static_medoid_r4_ll")
        },
        "static_medoid_r4_beats_r3_genes_of_100": sum(
            1
            for r in res100
            if float(r["lco_strict_felsenstein"]["static_medoid_r4_ll"]) > float(r["lco_strict_felsenstein"]["r3_ll"])
        ),
        "static_medoid_r4_minus_r3_felsenstein_lco_strict_bootstrap": cluster_bootstrap_ratio_and_mean(
            cids_100, num_med_vs_r3, out_c100, ng_c100, 100, args.n_boot, 20261251
        ),
        "heldout_clade_cherries_coupled_64bridge_lco_strict": {
            "total_heldout_cherries": sum(int(r["lco_strict_heldout_cherries"]["n_out_cherries"]) for r in res100),
            "total_heldout_cherry_codons": sum(int(r["lco_strict_heldout_cherries"]["n_out_cherry_codons"]) for r in res100),
            "r4_coupled_beats_r3_genes_of_100": sum(
                1 for r in res100 if float(r["lco_strict_heldout_cherries"]["r4_coupled_64bridge_delta_nats"]) > 0.0
            ),
            "r4_coupled_beats_static_medoid_genes_of_100": sum(
                1 for r in res100 if float(r["lco_strict_heldout_cherries"]["dynamic_over_medoid_nats"]) > 0.0
            ),
            "r4_coupled_minus_r3_bootstrap": cluster_bootstrap_ratio_and_mean(
                cids_100, num_r4ch_vs_r3, den_ch_out, ng_c100, 100, args.n_boot, 20261252
            ),
            "dynamic_over_static_medoid_bootstrap": cluster_bootstrap_ratio_and_mean(
                cids_100, num_dynch_vs_med, den_ch_out, ng_c100, 100, args.n_boot, 20261253
            ),
            "heldout_w_cherry_n_events": len(w_out_all),
            "heldout_w_cherry_mean_nats": float(np.mean(w_out_all)) if w_out_all else 0.0,
            "heldout_w_cherry_frac_pos": float(np.mean(np.asarray(w_out_all) > 0.0)) if w_out_all else 0.0,
        },
    }

    pre_b356 = load_strict_json(Path(args.precomputed_b356_json)) if (args.precomputed_b356_json and Path(args.precomputed_b356_json).exists()) else None
    if pre_b356 is not None:
        print("=== [3/6] Loaded precomputed Block 3 (ProteinGym69 & EpistasisBench50) ===", flush=True)
        pg_eb_controls = pre_b356["b3"]
    else:
        print(f"=== [3/6] CR2/CR7/MJ9/MJ16/MJ19: ProteinGym69 & EpistasisBench50 Controls ({dev}) ===", flush=True)
        pg_eb_controls = evaluate_proteingym_and_epistasisbench_controls(
            bench_dir,
            dms_zip_p,
            bench_cache_p,
            rank4_ckpt_p,
            ckpt_p,
            data_dir / "manifest.json.gz",
            splits_gz,
            dev,
            n_boot=args.n_boot,
        )

    print(f"=== [4/6] CR3/CR4/CR6: LCO-1129 517-Cluster Bootstrap + Full Carrier-Free CPD Audit ===", flush=True)
    # 4a) Run LCO-1129 per-gene decomposition across CPU pool for exact 517-cluster bootstrap & v1 stratifications
    with gzip.open(data_dir / "manifest.json.gz", "rt", encoding="utf-8") as fh:
        dman = json.load(fh)
    lco_jobs = []
    g_cnt = 0
    for sh in dman["shards"]:
        if sh["split"] != "test":
            continue
        gl = []
        for g in sh["genes"]:
            gl.append((g_cnt, g))
            g_cnt += 1
        for si in range(0, len(gl), 16):
            lco_jobs.append({"data_dir": str(data_dir), "esm_k4_dir": str(esm_k4_dir), "shard": sh["shard"], "genes": gl[si : si + 16]})

    lco1129_rows: List[dict] = []
    with ctx_sp.Pool(
        processes=min(args.workers, 24),
        initializer=_init_lco1129_worker,
        initargs=(str(ckpt_p), str(toga_root)),
    ) as pool1129:
        for chunk_r in pool1129.imap_unordered(_lco1129_chunk_worker, lco_jobs):
            lco1129_rows.extend(chunk_r)

    def _sum_lco1129_sub(sub_rows: List[dict], seed_base: int) -> dict:
        cids = sorted({int(sp_by_gid[r["gene_id"]]["cluster_30pct_id"]) for r in sub_rows})
        c2i = {c: idx for idx, c in enumerate(cids)}
        C = len(cids)
        ng = np.zeros(C, dtype=np.float64)
        nv = np.zeros(C, dtype=np.float64)
        dt = np.zeros(C, dtype=np.float64)
        dm = np.zeros(C, dtype=np.float64)
        dd = np.zeros(C, dtype=np.float64)
        ws = np.zeros(C, dtype=np.float64)
        wc = np.zeros(C, dtype=np.float64)
        for r in sub_rows:
            ci = c2i[int(sp_by_gid[r["gene_id"]]["cluster_30pct_id"])]
            ng[ci] += 1.0
            nv[ci] += float(r["n_valid"])
            dt[ci] += float(r["delta_total"])
            dm[ci] += float(r["delta_1body_med"])
            dd[ci] += float(r["delta_total"] - r["delta_1body_med"])
            ws[ci] += float(r["w_sum"])
            wc[ci] += float(r["w_cnt"])
        return {
            "n_alignments": len(sub_rows),
            "n_clusters": C,
            "n_pair_codons": int(np.sum(nv)),
            "n_alignments_total_pos": sum(1 for r in sub_rows if r["delta_total"] > 0.0),
            "n_alignments_dynamic_over_medoid_pos": sum(
                1 for r in sub_rows if (r["delta_total"] - r["delta_1body_med"]) > 0.0
            ),
            "total_delta_bootstrap": cluster_bootstrap_ratio_and_mean(cids, dt, nv, ng, len(sub_rows), args.n_boot, seed_base),
            "static_medoid_delta_bootstrap": cluster_bootstrap_ratio_and_mean(
                cids, dm, nv, ng, len(sub_rows), args.n_boot, seed_base + 1
            ),
            "dynamic_over_medoid_bootstrap": cluster_bootstrap_ratio_and_mean(
                cids, dd, nv, ng, len(sub_rows), args.n_boot, seed_base + 2
            ),
            "w_cherry_cluster_bootstrap": cluster_bootstrap_ratio_and_mean(
                cids, ws, wc, ng, len(sub_rows), args.n_boot, seed_base + 3
            ),
        }

    lco1129_strat = {
        "all_1129": _sum_lco1129_sub(lco1129_rows, 20261260),
        "absent_from_hyphaeon_v1_541": _sum_lco1129_sub(
            [r for r in lco1129_rows if not sp_by_gid[r["gene_id"]]["in_hyphaeon_v1_meme_pretrain"]], 20261270
        ),
        "strict_lt30_to_hyphaeon_v1_251": _sum_lco1129_sub(
            [r for r in lco1129_rows if sp_by_gid[r["gene_id"]]["cluster_lt30pct_to_all_hyphaeon_v1_pretrain"]], 20261280
        ),
    }

    # 4b) Full carrier-free CPD + ClinVar + 30-gene foldability v1 stratifications
    cpd_and_v1 = evaluate_full_carrier_free_cpd_and_v1_stratifications(
        data_dir,
        esm_k4_dir,
        clinvar_p,
        splits_gz,
        omegafold_p,
        r3_model,
        r4_head,
        cal,
        r4_cfg,
        m_max,
        esm_ctx,
        dev,
    )

    if pre_b356 is not None:
        print("=== [5/6 & 6/6] Loaded precomputed Blocks 5 & 6 ===", flush=True)
        expm_check = pre_b356["b5"]
        pinion_and_spike = pre_b356["b6"]
    else:
        print("=== [5/6] MJ8: Exact 3,721 x 3,721 Matrix-Exponential vs 4,096-Bridge Verification on Promoted Checkpoint ===", flush=True)
        expm_check = verify_promoted_checkpoint_exact_two_site_expm(r3_model, r4_head, cal, r4_cfg, m_max, dev)

        print("=== [6/6] MJ1 & MJ18: Pinion 435-Clade S9 & 257-Clade rbcL Paired Bootstraps + Spike Audit ===", flush=True)
        pinion_and_spike = evaluate_pinion_repaired_bootstraps_and_spike(toga_root, r3_model, r4_head, cal, r4_cfg, m_max, dev)

    payload = {
        "schema": "hyphaeon_methodology_sensitivity_controls_v1",
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "device": str(dev),
        "promoted_checkpoint_sha256": hashlib.sha256(ckpt_p.read_bytes()).hexdigest(),
        "cr1_weighting_and_eb_dirichlet_controls": {
            "eb_train64_val64_calibration_by_scheme": eb_calib,
            "tpk1_foxp3_neff_by_scheme": tf_weight_audit,
            "test100_aggregate_by_scheme": cr1_schemes_agg,
        },
        "cr4_test100_rung4_lco_strict": cr4_test100_lco_strict,
        "cr2_cr7_proteingym_and_epistasisbench_controls": pg_eb_controls,
        "cr3_cr4_lco1129_cluster_bootstraps_and_v1_stratification": {
            "archived_sequential_seed_ref": load_strict_json(bars_m3_p)["lco_1129_eq_s9_decomposition"] if bars_m3_p.exists() else {},
            "per_cluster_bootstrapped_and_v1_stratified": lco1129_strat,
        },
        "cr3_cr6_v1_stratifications_and_full_carrier_free_cpd": cpd_and_v1,
        "mj8_promoted_checkpoint_exact_3721_expm_check": expm_check,
        "mj1_mj18_pinion_and_spike_controls": pinion_and_spike,
    }

    out_p = Path(args.out_json)
    dump_strict_json(payload, out_p)
    print(f"\n=== ALL 6 REVIEW CONTROL BLOCKS SAVED TO {out_p} IN {payload['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
