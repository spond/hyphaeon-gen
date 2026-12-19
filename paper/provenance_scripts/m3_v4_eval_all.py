#!/usr/bin/env python3
"""Stage 4 (v4_locked): Full Locked Evaluation Suite for HyphAeon-Gen v4 (Rung 3 & Unified Rung 4).

Evaluates with ZERO post-hoc tuning across all 4 locked benchmarks:
1. TPK1 (L=243) & FOXP3 (L=431) case studies:
   - Exact Newick & NJ tree LogL across nested Rungs 0 -> 2a -> 3 (MultiHit + per-gene CF3x4 + phi_cap),
   - Exact 61-state MultiHit Hobolth-Stone coupled path-integral LogL for Unified Rung 4 (J_ij + Global Cliff),
   - Ancestral-root seeded 64-taxon forward Gillespie simulations (Felsenstein root posterior + 10*L Rung-4 root MH),
   - Unconditioned de novo stationary equilibrium sampling (s ~ pi_theta(s), ZERO natural sequence copied!) +
     float32 ESMFold 3D foldability & float32 ESM-2 (650M) masked PLL on TPK1 (L=243) and FOXP3 Forkhead (336:421, L=85),
   - Strictly pure-Delta-E DMS & ClinVar variant scores.
2. Held-out <30%-ID test corpus (1,129 genes) + 30-gene ancestral-root forward 64-taxon simulations:
   - Exact Leave-Clade-Out & Full-64 Felsenstein LogL ladder + Held-out Path-Integral IWAE gain,
   - 61^L MultiHit + Global-Cliff detailed balance verification (<1e-12 across 1,020 moves),
   - Ancestral-root first-order (mean/median JSD, AA/codon diversity, Grantham from sampled root) AND
     second-order co-evolution recovery (tree-whitened APC S_ij, 400-dim connected covariance C_ij, sister cherries).
3. Unsupervised ClinVar GRCh38 (~85,955 missense variants) + Compensated Pathogenic Deviations (CPDs):
   - Scored strictly on pure fitness -Delta E (zero codon-multiplicity log_pi_aa noise) vs ESM-2 & AlphaMissense,
   - CPD epistatic rescue in carrier mammals vs distance-matched non-carrier mammals & site-permuted null.
4. Human ProteinGym v1.3 (66 DMS assays):
   - Scored strictly on pure fitness +Delta E across single-mutant (overall & unseen val+test), multi-mutant,
     and double-mutant pairwise epistasis (both contact-coupled ddJ and unified contact+stability-cliff ddE).
"""

import argparse
import csv
import gc
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import esm
import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import expm as scipy_expm
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import pearsonr, rankdata, spearmanr, ttest_1samp, wasserstein_distance, wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
TOGA_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(TOGA_ROOT))
sys.path.insert(0, str(TOGA_ROOT / "scripts"))

from m3_eval_mg94_test1_physics_sim import (  # noqa: E402
    GRANTHAM_MAT,
    SimpleNode,
    parse_simple_newick,
)
from m3_eval_rung4_second_order import (  # noqa: E402
    compute_sim_second_order_metrics,
    connected_cov_pairs,
    extract_disjoint_cherries,
    summarize_delta_array,
)
from m3_step1b_coevo_edges import phylo_coevo_matrix, whiten_mat  # noqa: E402
from m3_v4_step2a_train_rung3 import (  # noqa: E402
    attach_gene_qmut_matrices,
    eval_rung0_felsenstein_full64,
    eval_rung2a_felsenstein,
    evaluate_rung3_split,
    load_or_build_v4_gene_records,
)
from m3_v4_step2b_train_rung4 import (  # noqa: E402
    build_gene_rung4_stageb_record,
    eval_path_integral_v4_gene,
    sample_gene_bridges_v4_cpu,
)
from v4_primitives import (  # noqa: E402
    AA_ORDER,
    AA_TO_IDX,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    HyphAeonGenV4Rung3,
    UnifiedRung4Head,
    build_leaf_liks,
    build_multihit_qmut,
    build_reversible_codon_q_and_sym_torch,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
    compute_w_esm_and_entropy_torch,
    felsenstein_tree_lls_torch,
    install_numpy_pickle_shim,
    load_pretrained_aeon,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    phi_cap_torch,
    select_k_dispersed_medoids,
)

AA3_TO_1 = {
    "Ala": "A", "Cys": "C", "Asp": "D", "Glu": "E", "Phe": "F",
    "Gly": "G", "His": "H", "Ile": "I", "Lys": "K", "Leu": "L",
    "Met": "M", "Asn": "N", "Pro": "P", "Gln": "Q", "Arg": "R",
    "Ser": "S", "Thr": "T", "Val": "V", "Trp": "W", "Tyr": "Y",
}
P_MISSENSE_RE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)$")


def auroc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n1, n0 = int(np.sum(y_true == 1)), int(np.sum(y_true == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    return (float(np.sum(ranks[y_true == 1])) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def auprc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n1 = int(np.sum(y_true == 1))
    if n1 == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    ys = y_true[order]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    return float(np.sum(prec[ys == 1]) / n1)


def write_json_atomic(obj: dict, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Model Loading & Unified Landscape Extractor
# ---------------------------------------------------------------------------
def load_v4_models(
    r3_ckpt_path: str,
    r4_ckpt_path: str,
    aeon_src: str,
    device: torch.device,
) -> Tuple[HyphAeonGenV4Rung3, UnifiedRung4Head, dict, float]:
    install_numpy_pickle_shim()
    r3_ck = torch.load(r3_ckpt_path, map_location="cpu", weights_only=False)
    r4_ck = torch.load(r4_ckpt_path, map_location="cpu", weights_only=False)

    cal = r4_ck.get("calib", r3_ck["calib"])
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

    r4_head = UnifiedRung4Head(
        in_dim=r4_cfg["in_dim"],
        node_dim=r4_cfg.get("node_dim", 64),
        edge_feat_dim=r4_cfg["edge_feat_dim"],
        rank=r4_cfg.get("rank", 4),
    ).to(device)
    r4_head.load_state_dict({k: v.to(device) for k, v in r4_ck["r4_state_dict"].items()}, strict=True)
    r4_head.eval()
    return r3_model, r4_head, cal, m_max


@torch.no_grad()
def infer_full_gene_v4_landscape(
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
    r4_head: UnifiedRung4Head,
    cal: dict,
    m_max: float,
    device: torch.device,
) -> dict:
    """Infer full-alignment Rung 2a, Rung 3, and Unified Rung 4 energy landscape & CTMC parameters."""
    cod = enc_codons.astype(np.int64)
    aas = enc_aas.astype(np.int64)
    dmat = dist_mat.astype(np.float64)
    L, _ = cod.shape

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
    src_t = torch.from_numpy(edge_src.astype(np.int64)).to(device)
    dst_t = torch.from_numpy(edge_dst.astype(np.int64)).to(device)
    ef_t = torch.from_numpy(edge_feat.astype(np.float32)).to(device)

    alpha_e_t, u_fac_t, _ = r4_head.epi_head.compute_alpha_u(enc["site_feat"], src_t, dst_t, ef_t, pi_site=pi_site_t)
    kg_t, sg_t, dm_t = r4_head.glob_head(enc["site_feat"])

    alpha_e = alpha_e_t.cpu().numpy().astype(np.float64)
    u_fac = u_fac_t.cpu().numpy().astype(np.float64)
    kappa_glob = float(kg_t.item())
    sigma_glob = float(sg_t.item())
    delta_margin = float(dm_t.item())
    pi_site_np = pi_site_t.cpu().numpy().astype(np.float64)

    # Build symmetrized active neighbor tables & pair dictionary
    e_src = edge_src.astype(np.int64)
    e_dst = edge_dst.astype(np.int64)
    e_rev = edge_rev.astype(np.int64)
    nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
    pair_map: Dict[Tuple[int, int], np.ndarray] = {}
    max_sym_err = 0.0
    n_undir = 0
    n_active_undir = 0
    j_fros = []

    seen = set()
    for ef_i in range(len(e_src)):
        eb_i = int(e_rev[ef_i])
        if (ef_i, eb_i) in seen or (eb_i, ef_i) in seen:
            continue
        seen.add((ef_i, eb_i))
        n_undir += 1
        a, b = int(e_src[ef_i]), int(e_dst[ef_i])
        J_ab = np.einsum("r,ra,rb->ab", alpha_e[ef_i], u_fac[a], u_fac[b])
        J_ba = np.einsum("r,rb,ra->ba", alpha_e[eb_i], u_fac[b], u_fac[a])
        max_sym_err = max(max_sym_err, float(np.max(np.abs(J_ab - J_ba.T))))
        J_sym = 0.5 * (J_ab + J_ba.T)
        fro = float(np.linalg.norm(J_sym))
        j_fros.append(fro)
        if fro > 0.0:
            n_active_undir += 1
            nbrs[a].append((b, J_sym))
            nbrs[b].append((a, J_sym.T))
            pair_map[(a, b)] = J_sym
            pair_map[(b, a)] = J_sym.T

    # Primary patristic medoid sequence s_medoid for U_thresh
    m0 = select_k_dispersed_medoids(dmat, cod, k=1)[0]
    med_aa = aas[:, m0].copy()
    if np.any(med_aa >= 20):
        med_aa[med_aa >= 20] = np.argmax(pi_site_np[med_aa >= 20], axis=-1)

    def calc_full_U(aa_seq: np.ndarray) -> float:
        u1 = float(np.sum(w_r3[np.arange(L), aa_seq]))
        u2 = 0.0
        for ii in range(L):
            ai = int(aa_seq[ii])
            for jj, Jm in nbrs[ii]:
                u2 += 0.5 * float(Jm[ai, int(aa_seq[jj])])
        return u1 + u2

    u_medoid = calc_full_U(med_aa)
    u_thresh = u_medoid - float(L) * delta_margin

    # Also build hg38 WT reference sequence (filling any gapped positions with med_aa for whole-protein U(s_WT))
    hg38_raw_aa = aas[:, 0].copy()
    hg38_complete_aa = np.where(hg38_raw_aa < 20, hg38_raw_aa, med_aa)
    u_wt_hg38 = calc_full_U(hg38_complete_aa)
    e_wt_hg38 = float(UnifiedRung4Head.apply_stability_cliff_np(u_wt_hg38, u_thresh, float(L), kappa_glob, sigma_glob))

    ctx_hg38 = np.zeros((L, 20), dtype=np.float64)
    for ii in range(L):
        for jj, Jm in nbrs[ii]:
            if hg38_raw_aa[jj] < 20:
                ctx_hg38[ii] += Jm[:, int(hg38_raw_aa[jj])]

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
        "alpha_r3": alpha_r3,
        "omega_r3": omega_r3,
        "beta_i": beta_i,
        "eta_i": eta_i,
        "pi_site": pi_site_np,
        "nbrs": nbrs,
        "pair_map": pair_map,
        "n_undir_edges": n_undir,
        "n_active_undir_edges": n_active_undir,
        "sparse_zero_frac": 1.0 - (n_active_undir / max(n_undir, 1)),
        "mean_J_fro": float(np.mean(j_fros)) if j_fros else 0.0,
        "max_sym_err": max_sym_err,
        "kappa_glob": kappa_glob,
        "sigma_glob": sigma_glob,
        "delta_margin": delta_margin,
        "medoid_aa": med_aa,
        "u_medoid": u_medoid,
        "u_thresh": u_thresh,
        "hg38_raw_aa": hg38_raw_aa,
        "hg38_complete_aa": hg38_complete_aa,
        "u_wt_hg38": u_wt_hg38,
        "e_wt_hg38": e_wt_hg38,
        "ctx_hg38": ctx_hg38,
    }


# ---------------------------------------------------------------------------
# Ancestral-Root Felsenstein Posterior & Coupled Stationary Boltzmann MH
# ---------------------------------------------------------------------------
def compute_felsenstein_root_posterior(
    root: SimpleNode,
    enc_taxa: List[str],
    enc_codons_LxN: np.ndarray,
    c_scale: float,
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_e_vec: np.ndarray,
    pi_cf: np.ndarray,
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    m_max: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact sitewise Felsenstein root posterior P(c_root,i = c | Y_i, T) proportional to pi_i(c) L_root(i, c),
    stationary codon marginals pi_i(c) [L, 61], and exact site log-likelihoods [L] on Newick tree `root`.
    """
    L = enc_codons_LxN.shape[0]
    w_c = w_site.astype(np.float64)[:, CODON_TO_AA_NP]  # [L, 61]
    pi_b = pi_cf.astype(np.float64)[None, :] * np.exp(w_c - np.max(w_c, axis=-1, keepdims=True))
    pi_b /= np.sum(pi_b, axis=-1, keepdims=True)

    delta_c = w_c[:, None, :] - w_c[:, :, None]  # [L, 61_from, 61_to]
    Q_b = alpha_vec.astype(np.float64)[:, None, None] * (
        Q_syn.astype(np.float64)[None, :, :]
        + omega_e_vec.astype(np.float64)[:, None, None]
        * Q_nsyn.astype(np.float64)[None, :, :]
        * phi_cap_np(delta_c, m_max=m_max)
    )
    idx61 = np.arange(61)
    Q_b[:, idx61, idx61] = 0.0
    Q_b[:, idx61, idx61] = -np.sum(Q_b, axis=-1)

    sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
    isq_pi = 1.0 / sq_pi
    S_b = sq_pi[:, :, None] * Q_b * isq_pi[:, None, :]
    S_b = 0.5 * (S_b + S_b.transpose(0, 2, 1))
    evals, evecs = np.linalg.eigh(S_b)
    evals = np.minimum(evals, 0.0)

    taxa_to_idx = {t: idx for idx, t in enumerate(enc_taxa)}

    def prune(node: SimpleNode) -> Tuple[np.ndarray, np.ndarray]:
        if not node.children:
            t_idx = taxa_to_idx[node.name]
            col = enc_codons_LxN[:, t_idx]
            lik = np.zeros((L, 61), dtype=np.float64)
            obs = (col >= 0) & (col < 61)
            lik[obs, col[obs]] = 1.0
            lik[~obs, :] = 1.0
            return lik, np.zeros(L, dtype=np.float64)

        lik = np.ones((L, 61), dtype=np.float64)
        lsc = np.zeros(L, dtype=np.float64)
        for ch in node.children:
            ch_lik, ch_lsc = prune(ch)
            lsc += ch_lsc
            tb = float(c_scale * max(ch.length, 0.0))
            if tb <= 1e-12:
                msg = ch_lik
            else:
                v = sq_pi * ch_lik
                proj = np.einsum("lca,lc->la", evecs, v)
                proj *= np.exp(tb * evals)
                msg = np.maximum(isq_pi * np.einsum("lca,la->lc", evecs, proj), 0.0)
            lik *= msg
            mx = np.max(lik, axis=1, keepdims=True)
            has_pos = mx[:, 0] > 1e-300
            safe_mx = np.where(mx > 1e-300, mx, 1.0)
            lik = lik / safe_mx
            lsc += np.where(has_pos, np.log(safe_mx[:, 0]), 0.0)
        return lik, lsc

    root_lik, root_lsc = prune(root)
    unnorm = pi_b * root_lik
    Z = np.sum(unnorm, axis=1, keepdims=True)
    site_lls = np.log(np.maximum(Z[:, 0], 1e-300)) + root_lsc
    P_root = np.where(Z > 1e-300, unnorm / np.maximum(Z, 1e-300), pi_b)
    P_root /= np.sum(P_root, axis=1, keepdims=True)
    return P_root, pi_b, site_lls


def sample_categorical_rows(probs_LxK: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one categorical index per row from normalized row distributions probs_LxK [L, K]."""
    cdf = np.cumsum(probs_LxK, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((probs_LxK.shape[0], 1))
    return np.argmax(u < cdf, axis=1).astype(np.int64)


def compute_site_equilibrium_codons(w_site: np.ndarray, pi_cf: np.ndarray) -> np.ndarray:
    """Exact sitewise stationary codon probabilities pi_i(c) proportional to pi_CF(c) exp(w_i(aa(c))) [L, 61]."""
    w_c = w_site.astype(np.float64)[:, CODON_TO_AA_NP]
    pi_b = pi_cf.astype(np.float64)[None, :] * np.exp(w_c - np.max(w_c, axis=-1, keepdims=True))
    pi_b /= np.sum(pi_b, axis=-1, keepdims=True)
    return pi_b


def run_stationary_coupled_mh(
    c_init: np.ndarray,
    w_site: np.ndarray,
    nbrs: List[List[Tuple[int, np.ndarray]]],
    pi_cf: np.ndarray,
    kappa_glob: float,
    sigma_glob: float,
    u_thresh: float,
    n_steps: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, dict]:
    """Exact coupled stationary Metropolis-Hastings codon sampler targeting
    pi_theta(c) proportional to (prod_i pi_CF(c_i)) * exp(E(aa(c)))
    with symmetric uniform off-diagonal codon proposal and exact min(1, exp(Delta log pi_CF + Delta E)) acceptance.
    """
    L = len(c_init)
    c_seq = c_init.astype(np.int64).copy()
    a_seq = CODON_TO_AA_NP[c_seq].copy()
    w_s = w_site.astype(np.float64)
    log_pi_cf = np.log(np.maximum(pi_cf.astype(np.float64), 1e-300))

    w_loc = w_s.copy()
    u2 = 0.0
    for i in range(L):
        for j, J_ij in nbrs[i]:
            col = J_ij[:, int(a_seq[j])]
            w_loc[i] += col
            u2 += 0.5 * float(col[int(a_seq[i])])
    u_cur = float(np.sum(w_s[np.arange(L), a_seq])) + u2
    u_init = u_cur
    e_init = float(UnifiedRung4Head.apply_stability_cliff_np(u_cur, u_thresh, float(L), kappa_glob, sigma_glob))
    inv_ls = 1.0 / max(float(L) * sigma_glob, 1e-12)

    def _softplus_scalar(z: float) -> float:
        return (z + math.log1p(math.exp(-z))) if z > 0.0 else math.log1p(math.exp(z))

    n_acc = 0
    if n_steps > 0:
        sites = rng.integers(0, L, size=n_steps)
        offsets = rng.integers(1, 61, size=n_steps)
        log_u = np.log(np.maximum(rng.random(n_steps), 1e-300))
        for step in range(n_steps):
            i = int(sites[step])
            c_old = int(c_seq[i])
            c_new = (c_old + int(offsets[step])) % 61
            a_old = int(a_seq[i])
            a_new = int(CODON_TO_AA_NP[c_new])
            dl_cf = float(log_pi_cf[c_new] - log_pi_cf[c_old])
            if a_new == a_old:
                du = 0.0
                de = 0.0
            else:
                du = float(w_loc[i, a_new] - w_loc[i, a_old])
                if kappa_glob > 0.0:
                    z_cur = (u_thresh - u_cur) * inv_ls
                    z_new = (u_thresh - (u_cur + du)) * inv_ls
                    de = du - kappa_glob * float(L) * (_softplus_scalar(z_new) - _softplus_scalar(z_cur))
                else:
                    de = du
            log_acc = dl_cf + de
            if log_acc >= 0.0 or float(log_u[step]) < log_acc:
                n_acc += 1
                c_seq[i] = c_new
                if a_new != a_old:
                    a_seq[i] = a_new
                    u_cur += du
                    for j, J_ij in nbrs[i]:
                        w_loc[j] += J_ij[a_new, :] - J_ij[a_old, :]

    # Verify zero floating-point drift in incremental u_cur
    u_chk = float(np.sum(w_s[np.arange(L), a_seq])) + sum(
        0.5 * float(Jm[int(a_seq[ii]), int(a_seq[jj])]) for ii in range(L) for jj, Jm in nbrs[ii]
    )
    assert abs(u_cur - u_chk) < 1e-7, f"Coupled MH incremental U drift: {u_cur} vs {u_chk}"
    e_final = float(UnifiedRung4Head.apply_stability_cliff_np(u_cur, u_thresh, float(L), kappa_glob, sigma_glob))
    return c_seq, {
        "n_steps": int(n_steps),
        "acc_rate": float(n_acc / max(n_steps, 1)),
        "u_init": float(u_init),
        "u_final": float(u_cur),
        "e_init": float(e_init),
        "e_final": float(e_final),
        "delta_e_relaxation": float(e_final - e_init),
    }


# ---------------------------------------------------------------------------
# Exact MultiHit + Global-Cliff + Sparse-Potts 64-Taxon Gillespie Simulator
# ---------------------------------------------------------------------------
def run_v4_unified_codon_gillespie(
    root: SimpleNode,
    enc_taxa: List[str],
    c_root: np.ndarray,
    c_scale: float,
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_e_vec: np.ndarray,
    nbrs: List[List[Tuple[int, np.ndarray]]],
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    kappa_glob: float,
    sigma_glob: float,
    u_thresh: float,
    m_max: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Exact 61^L continuous-time Gillespie simulation across 64 taxa under MultiHit + Potts + Global Cliff."""
    L = len(c_root)
    q_syn_sum = Q_syn.sum(axis=1)  # [61]
    syn_nbrs = [np.nonzero(Q_syn[c] > 0.0)[0] for c in range(61)]
    syn_probs = [Q_syn[c, syn_nbrs[c]] / max(float(q_syn_sum[c]), 1e-30) if syn_nbrs[c].size > 0 else np.zeros(0) for c in range(61)]

    q_nsyn_aa = Q_nsyn @ CODON_TO_AA_ONEHOT  # [61, 20]
    # Conditional codon distribution given (c_old, target_aa b)
    aa_cods = [np.nonzero(CODON_TO_AA_NP == b)[0] for b in range(20)]
    cond_cod_probs: List[List[Optional[np.ndarray]]] = [[None] * 20 for _ in range(61)]
    for c in range(61):
        for b in range(20):
            tot_cb = float(q_nsyn_aa[c, b])
            if tot_cb > 0.0:
                p_cb = Q_nsyn[c, aa_cods[b]].copy()
                cond_cod_probs[c][b] = p_cb / p_cb.sum()

    ao_scale = alpha_vec * omega_e_vec  # [L]
    l_ar = np.arange(L)

    def phi_cliff_vec(u_arr: np.ndarray) -> np.ndarray:
        return UnifiedRung4Head.apply_stability_cliff_np(u_arr, u_thresh, float(L), kappa_glob, sigma_glob)

    def compute_all_rates(c_s: np.ndarray, a_s: np.ndarray, w_l: np.ndarray, u_cur: float):
        r_syn = alpha_vec * q_syn_sum[c_s]  # [L]
        du = w_l - w_l[l_ar, a_s][:, None]  # [L, 20]
        if kappa_glob > 0.0:
            e_cur = float(phi_cliff_vec(u_cur))
            de = phi_cliff_vec(u_cur + du) - e_cur
        else:
            de = du
        r_nsyn_mat = ao_scale[:, None] * q_nsyn_aa[c_s] * phi_cap_np(de, m_max=m_max)  # [L, 20]
        d_tot = r_syn + r_nsyn_mat.sum(axis=1)
        return d_tot, r_syn, r_nsyn_mat, du

    aa0 = CODON_TO_AA_NP[c_root].copy()
    w0 = w_site.copy()
    u2_0 = 0.0
    for i in range(L):
        for j, J_ij in nbrs[i]:
            col = J_ij[:, int(aa0[j])]
            w0[i] += col
            u2_0 += 0.5 * float(col[int(aa0[i])])
    u0 = float(np.sum(w_site[l_ar, aa0])) + u2_0

    syn_cnt = [0]
    nsyn_cnt = [0]
    leaf_seqs: Dict[str, np.ndarray] = {}

    def sim_branch(c_anc, a_anc, w_anc, u_anc: float, tb: float):
        c_s, a_s, w_l = c_anc.copy(), a_anc.copy(), w_anc.copy()
        u_c = float(u_anc)
        if tb <= 1e-9:
            return c_s, a_s, w_l, u_c
        d_tot, r_syn, r_nsyn_mat, du_mat = compute_all_rates(c_s, a_s, w_l, u_c)
        R_tot = float(d_tot.sum())
        tc = 0.0
        while R_tot > 1e-12:
            dt = float(rng.exponential(1.0 / R_tot))
            if tc + dt > tb:
                break
            tc += dt
            i = int(rng.choice(L, p=d_tot / R_tot))
            c_old = int(c_s[i])
            ti = float(d_tot[i])
            if ti <= 0.0:
                continue
            if float(rng.uniform()) < float(r_syn[i]) / ti and syn_nbrs[c_old].size > 0:
                c_new = int(rng.choice(syn_nbrs[c_old], p=syn_probs[c_old]))
                c_s[i] = c_new
                syn_cnt[0] += 1
                # Synonymous move leaves AA sequence & u_c unchanged; update site i only!
                r_syn[i] = alpha_vec[i] * q_syn_sum[c_new]
                if kappa_glob > 0.0:
                    e_c = float(phi_cliff_vec(u_c))
                    de_i = phi_cliff_vec(u_c + du_mat[i]) - e_c
                else:
                    de_i = du_mat[i]
                r_nsyn_mat[i] = ao_scale[i] * q_nsyn_aa[c_new] * phi_cap_np(de_i, m_max=m_max)
                d_tot[i] = r_syn[i] + float(r_nsyn_mat[i].sum())
                R_tot = float(d_tot.sum())
            else:
                p_b = r_nsyn_mat[i]
                s_pb = float(p_b.sum())
                if s_pb <= 0.0:
                    continue
                b_new = int(rng.choice(20, p=p_b / s_pb))
                cands_c = aa_cods[b_new]
                c_new = int(cands_c[0]) if len(cands_c) == 1 else int(rng.choice(cands_c, p=cond_cod_probs[c_old][b_new]))
                a_old = int(a_s[i])
                u_c += float(du_mat[i, b_new])
                c_s[i] = c_new
                a_s[i] = b_new
                nsyn_cnt[0] += 1
                for j, J_ij in nbrs[i]:
                    w_l[j] += J_ij[b_new, :] - J_ij[a_old, :]
                d_tot, r_syn, r_nsyn_mat, du_mat = compute_all_rates(c_s, a_s, w_l, u_c)
                R_tot = float(d_tot.sum())
        return c_s, a_s, w_l, u_c

    def dfs(node: SimpleNode, c_p, a_p, w_p, u_p: float):
        if not node.children:
            if node.name:
                leaf_seqs[node.name] = c_p
            return
        for ch in node.children:
            c_n, a_n, w_n, u_n = sim_branch(c_p, a_p, w_p, u_p, c_scale * ch.length)
            dfs(ch, c_n, a_n, w_n, u_n)

    dfs(root, c_root, aa0, w0, u0)
    sim_cod = np.stack([leaf_seqs[t] for t in enc_taxa], axis=0)
    ns_ratio = float(nsyn_cnt[0] / max(syn_cnt[0], 1))
    return sim_cod, ns_ratio


def eval_first_order_sim_stats(
    sim_cod: np.ndarray,
    true_cod: np.ndarray,
    true_aas: np.ndarray,
    root_aa: np.ndarray,
    nbrs_ref: List[List[Tuple[int, np.ndarray]]],
) -> dict:
    sim_aa = CODON_TO_AA_NP[sim_cod]
    L = sim_aa.shape[1]
    eps = 1e-3
    jsds, aa_divs, cod_divs, grans, ep_vals = [], [], [], [], []
    true_neffs, sim_neffs = [], []

    for i in range(L):
        tc = true_aas[:, i]
        tv = tc[tc < 20]
        ca = sim_aa[:, i]
        if len(tv) >= 10:
            pt = np.bincount(tv, minlength=20).astype(np.float64) + eps
            pt /= pt.sum()
            ps = np.bincount(ca, minlength=20).astype(np.float64) + eps
            ps /= ps.sum()
            m = 0.5 * (pt + ps)
            jsds.append(float(0.5 * np.sum(pt * np.log(pt / m)) + 0.5 * np.sum(ps * np.log(ps / m))))
        if len(tv) >= 2:
            pt_r = np.bincount(tv, minlength=20).astype(np.float64); pt_r /= pt_r.sum()
            nz_t = pt_r[pt_r > 0]
            true_neffs.append(float(np.exp(-np.sum(nz_t * np.log(nz_t)))))
            ps_r = np.bincount(ca, minlength=20).astype(np.float64); ps_r /= ps_r.sum()
            nz_s = ps_r[ps_r > 0]
            sim_neffs.append(float(np.exp(-np.sum(nz_s * np.log(nz_s)))))

        cnt_a = np.bincount(ca, minlength=20)
        ma = len(ca)
        aa_divs.append(1.0 - float(np.sum(cnt_a * (cnt_a - 1))) / (ma * (ma - 1)))
        cc = sim_cod[:, i]
        cnt_c = np.bincount(cc, minlength=61)
        mc = len(cc)
        cod_divs.append(1.0 - float(np.sum(cnt_c * (cnt_c - 1))) / (mc * (mc - 1)))
        dcol = ca[ca != root_aa[i]]
        if len(dcol) > 0:
            grans.append(float(np.mean(GRANTHAM_MAT[root_aa[i], dcol])))

    for k in range(sim_aa.shape[0]):
        aa = sim_aa[k]
        ep = 0.0
        for i in range(L):
            ai = int(aa[i])
            for j, J_ij in nbrs_ref[i]:
                ep += 0.5 * float(J_ij[ai, int(aa[j])])
        ep_vals.append(-ep / L)

    hg38_aa = true_aas[0]
    hg38_valid = hg38_aa < 20
    id_to_hg38 = float(np.mean(sim_aa[:, hg38_valid] == hg38_aa[None, hg38_valid])) if np.any(hg38_valid) else 0.0
    id_to_root = float(np.mean(sim_aa == root_aa[None, :]))
    mean_jsd = float(np.mean(jsds)) if jsds else 0.0
    med_jsd = float(np.median(jsds)) if jsds else 0.0
    mean_aa_div = float(np.mean(aa_divs))
    mean_cod_div = float(np.mean(cod_divs))
    mean_gran = float(np.mean(grans)) if grans else 0.0

    return {
        "mean_site_jsd": mean_jsd,
        "median_site_jsd": med_jsd,
        "jsd": mean_jsd,
        "neff_w1": float(wasserstein_distance(true_neffs, sim_neffs)) if true_neffs else 0.0,
        "id_to_sampled_root": id_to_root,
        "id_to_hg38": id_to_hg38,
        "id": id_to_root,
        "mean_pairwise_aa_div": mean_aa_div,
        "aa_div": mean_aa_div,
        "mean_pairwise_codon_div": mean_cod_div,
        "cod_div": mean_cod_div,
        "grantham_from_root": mean_gran,
        "gran": mean_gran,
        "ep_energy": float(np.mean(ep_vals)),
    }


def build_second_order_pair_sets(
    true_aas_LxN: np.ndarray,
    dmat: np.ndarray,
    core_pos: np.ndarray,
    e_s: np.ndarray,
    e_d: np.ndarray,
    e_f: np.ndarray,
    pair_map: Dict[Tuple[int, int], np.ndarray],
    rng_sub: np.random.Generator,
) -> dict:
    """Precompute tree whitening & pair subsets for all 3 second-order co-evolution diagnostics."""
    L = true_aas_LxN.shape[0]
    w_mat = whiten_mat(dmat)
    act_esm_pairs, act_all_pairs, act_set = [], [], set()
    for ei in range(len(e_s)):
        u, v = int(e_s[ei]), int(e_d[ei])
        if u < v and (u, v) in pair_map:
            if abs(int(core_pos[u]) - int(core_pos[v])) >= 5:
                act_all_pairs.append((u, v))
                act_set.add((u, v))
                if float(e_f[ei, 0]) > 0.0 and float(e_f[ei, 1]) == 0.0:
                    act_esm_pairs.append((u, v))

    obs_var = np.array([len(np.unique(true_aas_LxN[i, true_aas_LxN[i] < 20])) >= 2 for i in range(L)], dtype=bool)
    iu, ju = np.triu_indices(L, k=1)
    var_lr_mask = (np.abs(core_pos[iu] - core_pos[ju]) >= 5) & obs_var[iu] & obs_var[ju]
    var_lr_i, var_lr_j = iu[var_lr_mask], ju[var_lr_mask]
    non_cand = [(int(i), int(j)) for i, j in zip(var_lr_i.tolist(), var_lr_j.tolist()) if (i, j) not in act_set]
    if len(non_cand) > 600:
        sel = rng_sub.choice(len(non_cand), size=600, replace=False)
        non_cand = [non_cand[k] for k in sel.tolist()]

    def _p_arr(pl):
        if not pl:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        arr = np.asarray(pl, dtype=np.int64)
        return arr[:, 0], arr[:, 1]

    act_esm_i, act_esm_j = _p_arr([(i, j) for (i, j) in act_esm_pairs if obs_var[i] and obs_var[j]])
    act_all_i, act_all_j = _p_arr([(i, j) for (i, j) in act_all_pairs if obs_var[i] and obs_var[j]])
    non_i, non_j = _p_arr(non_cand)

    S_obs = phylo_coevo_matrix(true_aas_LxN, w_mat)
    C_obs_esm = connected_cov_pairs(true_aas_LxN, act_esm_i, act_esm_j)
    C_obs_all = connected_cov_pairs(true_aas_LxN, act_all_i, act_all_j)
    return {
        "w_mat": w_mat,
        "S_obs": S_obs,
        "C_obs_esm": C_obs_esm,
        "C_obs_all": C_obs_all,
        "act_esm_i": act_esm_i,
        "act_esm_j": act_esm_j,
        "act_all_i": act_all_i,
        "act_all_j": act_all_j,
        "non_i": non_i,
        "non_j": non_j,
        "var_lr_i": var_lr_i,
        "var_lr_j": var_lr_j,
    }


def eval_second_order_sim_stats(sim_aa_LxN: np.ndarray, pair_ctx: dict, cherries: list) -> dict:
    st2 = compute_sim_second_order_metrics(
        sim_aa_LxN,
        pair_ctx["w_mat"],
        pair_ctx["S_obs"],
        pair_ctx["C_obs_esm"],
        pair_ctx["C_obs_all"],
        pair_ctx["act_esm_i"],
        pair_ctx["act_esm_j"],
        pair_ctx["act_all_i"],
        pair_ctx["act_all_j"],
        pair_ctx["non_i"],
        pair_ctx["non_j"],
        pair_ctx["var_lr_i"],
        pair_ctx["var_lr_j"],
        cherries,
    )
    if st2.get("cherry_excess_act_esm_lr") is not None and st2.get("cherry_excess_non_lr"):
        st2["cherry_rel_act_esm_over_non"] = float(st2["cherry_excess_act_esm_lr"] / st2["cherry_excess_non_lr"])
    if st2.get("cherry_excess_act_all_lr") is not None and st2.get("cherry_excess_non_lr"):
        st2["cherry_rel_act_all_over_non"] = float(st2["cherry_excess_act_all_lr"] / st2["cherry_excess_non_lr"])
    return st2


# ---------------------------------------------------------------------------
# De Novo Stationary Equilibrium Sampling (s ~ pi_theta(s)) + ESMFold 3D Foldability
# ---------------------------------------------------------------------------
def seq_sha16(seq: str) -> str:
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()[:16]


def codons_to_aa_str(codons: np.ndarray) -> str:
    return "".join(AA_ORDER[int(CODON_TO_AA_NP[int(c)])] if int(c) < 61 else "-" for c in codons)


def parse_pdb_ca_and_plddt(pdb_text: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse CA coordinates [N, 3] and pLDDT B-factors [N] (scaled to 0..100) from PDB text."""
    coords: List[List[float]] = []
    bfactors: List[float] = []
    seen = set()
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        alt_loc = line[16] if len(line) > 16 else " "
        if alt_loc not in (" ", "A"):
            continue
        chain = line[21] if len(line) > 21 else "A"
        resseq = int(line[22:26].strip())
        if (chain, resseq) in seen:
            continue
        seen.add((chain, resseq))
        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        bfactors.append(float(line[60:66]))
    if not coords:
        raise ValueError("Parsed 0 CA atoms from PDB")
    coords_arr = np.asarray(coords, dtype=np.float64)
    bf_arr = np.asarray(bfactors, dtype=np.float64)
    if float(np.max(bf_arr)) <= 1.05:
        bf_arr = bf_arr * 100.0
    if not (np.all(np.isfinite(coords_arr)) and np.all(np.isfinite(bf_arr))):
        raise ValueError("Non-finite CA coordinates or B-factors in PDB")
    return coords_arr, bf_arr


def kabsch_align_coords(P: np.ndarray, Q: np.ndarray, weights: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted Kabsch superposition aligning mobile P [N, 3] onto reference Q [N, 3]."""
    if weights is None:
        w = np.full(P.shape[0], 1.0 / P.shape[0], dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.maximum(np.sum(w), 1e-12)
    p_mean = np.sum(w[:, None] * P, axis=0)
    q_mean = np.sum(w[:, None] * Q, axis=0)
    P_c = P - p_mean
    Q_c = Q - q_mean
    H = (w[:, None] * P_c).T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return P_c @ R.T, Q_c


def compute_foldability_structure_metrics(
    seq: str,
    wt_seq: str,
    coords: np.ndarray,
    plddts: np.ndarray,
    wt_coords: np.ndarray,
) -> dict:
    """Compute SeqID to hg38 WT, mean pLDDT, unweighted Kabsch CA RMSD, and 3-iter TM-score."""
    assert len(seq) == len(wt_seq) == len(coords) == len(wt_coords), (
        f"Length mismatch: seq={len(seq)}, wt={len(wt_seq)}, ca={len(coords)}, wt_ca={len(wt_coords)}"
    )
    L_ref = len(wt_seq)
    seq_id = float(sum(a == b for a, b in zip(seq, wt_seq)) / L_ref)
    mean_plddt = float(np.mean(plddts))

    P_al, Q_c = kabsch_align_coords(coords, wt_coords, weights=None)
    dists = np.linalg.norm(P_al - Q_c, axis=1)
    rmsd = float(np.sqrt(np.mean(dists ** 2)))

    d0 = 1.24 * (max(L_ref - 15, 1) ** (1.0 / 3.0)) - 1.8
    d0_sq = d0 * d0
    best_tm = float(np.sum(1.0 / (1.0 + (dists ** 2) / d0_sq)) / L_ref)
    cur_dists = dists
    for _ in range(3):
        w = 1.0 / (1.0 + (cur_dists ** 2) / d0_sq)
        P_w, Q_w = kabsch_align_coords(coords, wt_coords, weights=w)
        cur_dists = np.linalg.norm(P_w - Q_w, axis=1)
        tm_it = float(np.sum(1.0 / (1.0 + (cur_dists ** 2) / d0_sq)) / L_ref)
        if tm_it > best_tm:
            best_tm = tm_it

    for val in (seq_id, mean_plddt, rmsd, best_tm):
        assert math.isfinite(val), f"Non-finite foldability metric: {val}"
    return {
        "seq_identity": seq_id,
        "mean_plddt": mean_plddt,
        "ca_rmsd": rmsd,
        "tm_score": best_tm,
    }


def summarize_foldability_records(records: List[dict]) -> dict:
    metrics = ["seq_identity", "mean_plddt", "ca_rmsd", "tm_score", "esm2_pll"]
    out: dict = {"n": len(records)}
    for m in metrics:
        vals = np.array([r[m] for r in records if r.get(m) is not None], dtype=np.float64)
        if vals.size == 0:
            continue
        assert np.all(np.isfinite(vals)), f"NaN/Inf in foldability summary metric {m}"
        out[m] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "median": float(np.median(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    if records and records[0].get("tm_score") is not None:
        plddts = np.array([r["mean_plddt"] for r in records], dtype=np.float64)
        tms = np.array([r["tm_score"] for r in records], dtype=np.float64)
        rmsds = np.array([r["ca_rmsd"] for r in records], dtype=np.float64)
        out["frac_plddt_ge_70"] = float(np.mean(plddts >= 70.0))
        out["frac_plddt_ge_80"] = float(np.mean(plddts >= 80.0))
        out["frac_tm_ge_05"] = float(np.mean(tms >= 0.5))
        out["frac_tm_ge_07"] = float(np.mean(tms >= 0.7))
        out["frac_rmsd_le_2"] = float(np.mean(rmsds <= 2.0))
    if records and "mh_acc_rate" in records[0]:
        out["mean_mh_acc_rate"] = float(np.mean([r["mh_acc_rate"] for r in records]))
        out["mean_delta_e_relaxation"] = float(np.mean([r["mh_delta_e_relaxation"] for r in records]))
    return out


@torch.no_grad()
def compute_esm2_650m_pll_float32(seqs: List[str], device: torch.device, batch_size: int = 64) -> Dict[str, float]:
    """Compute exact single-site masked pseudo-log-likelihood (nats/residue) using ESM-2 (650M) strictly in float32."""
    unique_seqs: List[str] = []
    seen = set()
    for s in seqs:
        if s not in seen:
            seen.add(s)
            unique_seqs.append(s)

    print(f"  [DeNovo ESM-2 650M float32 PLL] Scoring {len(unique_seqs)} unique sequences on {device}...", flush=True)
    t0 = time.time()
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.float().eval().to(device)
    for p in model.parameters():
        assert p.dtype == torch.float32, f"ESM-2 parameter dtype must be float32, got {p.dtype}"
    batch_converter = alphabet.get_batch_converter()

    pll_map: Dict[str, float] = {}
    with torch.inference_mode():
        for idx, seq in enumerate(unique_seqs):
            _, _, toks = batch_converter([("seq", seq)])
            toks = toks[0]  # [L + 2]
            L = len(seq)
            ll_sum = 0.0
            for start in range(0, L, batch_size):
                end = min(L, start + batch_size)
                bs = end - start
                batch = toks.unsqueeze(0).repeat(bs, 1)
                pos_idx = torch.arange(start, end)
                batch[torch.arange(bs), 1 + pos_idx] = alphabet.mask_idx
                tgts = toks[1 + pos_idx].to(device)
                logits = model(batch.to(device), repr_layers=[], return_contacts=False)["logits"]
                sel = logits[torch.arange(bs, device=device), 1 + pos_idx.to(device), :].float()
                lp = F.log_softmax(sel, dim=-1)
                ll_sum += float(lp[torch.arange(bs, device=device), tgts].sum().item())
            pll = ll_sum / max(L, 1)
            assert math.isfinite(pll), f"Non-finite ESM-2 PLL for sequence {idx}"
            pll_map[seq] = pll
    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"  [DeNovo ESM-2 650M float32 PLL] Done in {time.time() - t0:.1f}s", flush=True)
    return pll_map


def fold_sequences_esmfold_float32(
    seqs: List[str],
    cache_dir: Path,
    device: torch.device,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Fold unique AA sequences via facebook/esmfold_v1 strictly in float32 with sha16 PDB caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdb_coords_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    to_fold: List[Tuple[str, str]] = []
    seen = set()
    for seq in seqs:
        if seq in seen:
            continue
        seen.add(seq)
        h = seq_sha16(seq)
        p = cache_dir / f"{h}.pdb"
        if p.exists():
            coords, bf = parse_pdb_ca_and_plddt(p.read_text())
            if len(coords) == len(seq):
                pdb_coords_map[seq] = (coords, bf)
                continue
        to_fold.append((h, seq))

    if not to_fold:
        print(f"  [DeNovo ESMFold float32] All {len(pdb_coords_map)} unique sequences hit PDB cache {cache_dir}", flush=True)
        return pdb_coords_map

    from transformers import AutoTokenizer, EsmForProteinFolding

    print(
        f"  [DeNovo ESMFold float32] Loading facebook/esmfold_v1 in float32 on {device} "
        f"({len(to_fold)} new, {len(pdb_coords_map)} cached)...",
        flush=True,
    )
    t0 = time.time()
    try:
        tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1", local_files_only=True)
        fold_model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", dtype=torch.float32, local_files_only=True)
    except Exception:
        os.environ.pop("HF_HUB_OFFLINE", None)
        tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
        try:
            fold_model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", dtype=torch.float32)
        except TypeError:
            fold_model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", torch_dtype=torch.float32)

    dev = device
    fold_model = fold_model.float().eval().to(dev)
    print(f"  [DeNovo ESMFold float32] Loaded facebook/esmfold_v1 in {time.time() - t0:.1f}s", flush=True)

    def _fold_one(seq_s: str, cur_dev: torch.device) -> str:
        inputs = tokenizer([seq_s], return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(cur_dev) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = fold_model(**inputs)
        return fold_model.output_to_pdb(outputs)[0]

    for idx, (h, seq) in enumerate(to_fold):
        ts = time.time()
        try:
            pdb_txt = _fold_one(seq, dev)
            coords, bf = parse_pdb_ca_and_plddt(pdb_txt)
            assert len(coords) == len(seq)
        except Exception as exc:
            if dev.type == "mps":
                print(f"    [ESMFold MPS->CPU fallback on sha={h}] {exc}", flush=True)
                dev = torch.device("cpu")
                fold_model = fold_model.to(dev)
                pdb_txt = _fold_one(seq, dev)
                coords, bf = parse_pdb_ca_and_plddt(pdb_txt)
                assert len(coords) == len(seq)
            else:
                raise
        tmp = cache_dir / f"{h}.pdb.tmp"
        tmp.write_text(pdb_txt)
        tmp.replace(cache_dir / f"{h}.pdb")
        pdb_coords_map[seq] = (coords, bf)
        if (idx + 1) % 4 == 0 or (idx + 1) == len(to_fold):
            print(
                f"    [ESMFold {idx+1}/{len(to_fold)}] len={len(seq)} sha={h} pLDDT={bf.mean():.2f} ({time.time()-ts:.1f}s)",
                flush=True,
            )

    del fold_model, tokenizer
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return pdb_coords_map


def evaluate_denovo_equilibrium_foldability(
    case_bundles: Dict[str, dict],
    esmfold_cache_dir: Path,
    device: torch.device,
    n_denovo: int = 8,
    mh_sweeps_per_site: int = 50,
    seed_base: int = 202700,
    skip_esmfold: bool = False,
) -> dict:
    """Unconditioned De Novo Stationary Equilibrium Check (s ~ pi_theta(s), copying ZERO natural sequence!)
    + float32 ESMFold 3D foldability & float32 ESM-2 (650M) masked PLL on TPK1 (L=243) and FOXP3 Forkhead (336:421, L=85).
    """
    print("\n=== Unconditioned De Novo Stationary Equilibrium (s ~ pi_theta(s)) + ESMFold 3D Foldability ===", flush=True)
    t0 = time.time()
    region_specs = [
        ("tpk1", "tpk1", slice(0, 243)),
        ("foxp3_forkhead", "foxp3", slice(336, 421)),
    ]
    denovo_models = [
        "Rung0_MultiHit",
        "Rung2a_MultiHit_K4ESM2",
        "Rung3_HyphAeon_V4_Site",
        "Rung4_HyphAeon_V4_Unified",
    ]

    sampled_regions: Dict[str, dict] = {}
    all_fold_seqs: List[str] = []

    for reg_idx, (reg_key, pref, fold_slice) in enumerate(region_specs):
        b = case_bundles[pref]
        land = b["land"]
        cod_nat = b["cod"]
        L_full = land["L_core"]

        # WT hg38 reference sequence is used ONLY as post-hoc structural evaluation target, NEVER in sampling!
        wt_full_seq = codons_to_aa_str(cod_nat[:, 0])
        wt_fold_seq = codons_to_aa_str(cod_nat[fold_slice, 0])
        assert "-" not in wt_fold_seq, f"Unexpected gap in WT {reg_key}"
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
                elif mname == "Rung4_HyphAeon_V4_Unified":
                    # Initialize from an independent i.i.d. Rung-3 equilibrium draw (ZERO natural sequence copied!)
                    c_init_r3 = sample_categorical_rows(pi_r3, rng)
                    c_draw, mh_info = run_stationary_coupled_mh(
                        c_init_r3,
                        land["w_r3"],
                        land["nbrs"],
                        land["pi_cf"],
                        land["kappa_glob"],
                        land["sigma_glob"],
                        land["u_thresh"],
                        n_steps=mh_sweeps_per_site * L_full,
                        rng=rng,
                    )
                else:
                    raise ValueError(f"Unknown de novo model {mname}")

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

    # 1. Exact float32 ESM-2 (650M) single-site masked PLL on WT + all de novo sequences
    pll_map = compute_esm2_650m_pll_float32(all_fold_seqs, device=device, batch_size=64)

    # 2. Exact float32 ESMFold 3D structure prediction & Kabsch/TM comparison against cached WT PDBs
    if not skip_esmfold:
        pdb_map = fold_sequences_esmfold_float32(all_fold_seqs, esmfold_cache_dir, device=device)
    else:
        pdb_map = {}
        for reg_key in sampled_regions:
            wt_s = sampled_regions[reg_key]["wt"]["seq"]
            wt_p = esmfold_cache_dir / f"{seq_sha16(wt_s)}.pdb"
            if wt_p.exists():
                pdb_map[wt_s] = parse_pdb_ca_and_plddt(wt_p.read_text())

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
                    assert wt_coords is not None
                    rec.update(compute_foldability_structure_metrics(s, wt_seq, coords, bf, wt_coords))
                else:
                    rec["seq_identity"] = float(sum(a == b for a, b in zip(s, wt_seq)) / len(wt_seq))
            summary[mname] = summarize_foldability_records(reg_obj["groups"][mname])
        reg_obj["summary"] = summary

        if not skip_esmfold:
            print(
                f"  [DeNovo Equilibrium {reg_key.upper()} (L={reg_obj['L_folded']}, WT pLDDT={reg_obj['wt']['mean_plddt']:.1f}, "
                f"WT PLL={reg_obj['wt']['esm2_pll']:.3f})]",
                flush=True,
            )
            for mname in denovo_models:
                sm = summary[mname]
                print(
                    f"    {mname:<28s} | SeqID={sm['seq_identity']['mean']:.3f} | "
                    f"pLDDT={sm['mean_plddt']['mean']:.2f}±{sm['mean_plddt']['std']:.2f} | "
                    f"RMSD={sm['ca_rmsd']['mean']:.2f}A | TM={sm['tm_score']['mean']:.3f} | "
                    f"TM>=0.7={sm['frac_tm_ge_07']:.2f} | PLL={sm['esm2_pll']['mean']:.3f}",
                    flush=True,
                )

    return {
        "protocol": "unconditioned_denovo_stationary_equilibrium_zero_natural_copied",
        "n_denovo_per_model": int(n_denovo),
        "rung4_mh_sweeps_per_site": int(mh_sweeps_per_site),
        "esmfold_model": "facebook/esmfold_v1_float32",
        "esm2_pll_model": "esm2_t33_650M_UR50D_float32",
        "esmfold_skipped": bool(skip_esmfold),
        "elapsed_sec": round(time.time() - t0, 1),
        "regions": sampled_regions,
    }


def verify_gene_61L_db(land: dict, m_max: float, rng: np.random.Generator, n_moves: int = 34) -> float:
    """Verify exact 61^L detailed balance across 1H, 2H, and 3H moves under Unified Rung 4."""
    L = land["L_core"]
    w = land["w_r3"]
    a_v = land["alpha_r3"]
    o_v = land["omega_r3"]
    nbrs = land["nbrs"]
    Q_nsyn = land["Q_nsyn"]
    log_pi_cf = np.log(np.maximum(land["pi_cf"], 1e-300))
    kg, sg, u_th = land["kappa_glob"], land["sigma_glob"], land["u_thresh"]

    def full_E(c_seq: np.ndarray) -> float:
        aa = CODON_TO_AA_NP[c_seq]
        u = float(np.sum(w[np.arange(L), aa]))
        for ii in range(L):
            ai = int(aa[ii])
            for jj, Jm in nbrs[ii]:
                u += 0.5 * float(Jm[ai, int(aa[jj])])
        return float(UnifiedRung4Head.apply_stability_cliff_np(u, u_th, float(L), kg, sg))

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


# ---------------------------------------------------------------------------
# Sub-Evaluation 1: TPK1 & FOXP3 Case Studies (Exact Tree + Hobolth-Stone + Sim + Pure Delta E)
# ---------------------------------------------------------------------------
def _hobolth_stone_site_cache(Q0_site: np.ndarray, p_ab_exact: float, T: float, cx: int, cy: int) -> dict:
    diag = -np.diag(Q0_site)
    mu = max(float(np.max(diag)) * 1.05, 1e-6)
    R = np.maximum(np.eye(61, dtype=np.float64) + Q0_site / mu, 0.0)
    R /= np.sum(R, axis=1, keepdims=True)
    p_ab = float(max(p_ab_exact, 1e-300))
    muT = mu * T
    lmuT = math.log(max(muT, 1e-300))
    n_min_cap = max(32, int(math.ceil(muT + 14.0 * math.sqrt(muT + 1.0))))

    u_vecs = []
    u_v = np.zeros(61, dtype=np.float64); u_v[cy] = 1.0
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
    ns = np.array([k for k, _ in lterms], dtype=np.int64)
    lts = np.array([v for _, v in lterms], dtype=np.float64)
    lts -= scipy_logsumexp(lts)
    pn = np.exp(lts); pn /= pn.sum()
    return {"T": float(T), "cx": int(cx), "cy": int(cy), "log_p_ab": math.log(p_ab), "ns": ns, "pn": pn, "R": R, "u_vecs": u_vecs}


def _eval_hobolth_stone_unified_cherries(land: dict, enc_codons: np.ndarray, dist_mat: np.ndarray, c_tree: float, m_max: float, n_bridges: int = 64) -> dict:
    """Exact 61-state MultiHit Hobolth-Stone coupled path-integral across 16 stratified cherries."""
    L, N = enc_codons.shape
    iu, ju = np.triu_indices(N, k=1)
    dists = dist_mat[iu, ju]
    rng_p = np.random.default_rng(42)
    cherries = []
    for pool, need in ((np.nonzero(dists <= 0.15)[0], 5), (np.nonzero((dists > 0.15) & (dists <= 0.35))[0], 6), (np.nonzero(dists > 0.35)[0], 5)):
        if pool.size > 0:
            for p in rng_p.choice(pool, size=min(need, pool.size), replace=False).tolist():
                cherries.append((float(c_tree * max(dists[p], 1e-5)), int(iu[p]), int(ju[p])))

    w0 = land["w_r3"]
    a0 = land["alpha_r3"]
    o0 = land["omega_r3"]
    Q_syn = land["Q_syn"]
    Q_nsyn = land["Q_nsyn"]
    q_nsyn_aa = Q_nsyn @ CODON_TO_AA_ONEHOT
    nbrs = land["nbrs"]
    kg, sg, dm = land["kappa_glob"], land["sigma_glob"], land["delta_margin"]
    med_aa = land["medoid_aa"]

    # Build Rung 3 61x61 Q0 matrices
    w_c = w0[:, CODON_TO_AA_NP]
    pi_b = land["pi_cf"][None, :] * np.exp(w_c - np.max(w_c, axis=-1, keepdims=True))
    pi_b /= pi_b.sum(axis=-1, keepdims=True)
    delta_c = w_c[:, None, :] - w_c[:, :, None]  # w_to - w_from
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

        w_v, a_v, o_v, med_v = w0[valid], a0[valid], o0[valid], med_aa[valid]
        ao_v = a_v * o_v
        cx_v, cy_v = cx_all[valid].astype(np.int64), cy_all[valid].astype(np.int64)
        ll_r3_stat += float(np.sum(np.log(np.maximum(pi_b[valid, cx_v], 1e-300))))

        # Fast exact p_ab[Lv] via precomputed symmetric eigendecomposition
        exp_tlam = np.exp(T * evals0_b[valid])  # [Lv, 61]
        u_cx = evecs0_b[valid, cx_v, :]         # [Lv, 61]
        u_cy = evecs0_b[valid, cy_v, :]         # [Lv, 61]
        p_ab_vec = isq_pi[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq_pi[valid, cy_v]
        caches = [_hobolth_stone_site_cache(Q0_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi])) for vi in range(Lv)]
        ll_r3_cond += sum(c["log_p_ab"] for c in caches)

        def calc_u_and_dlam(c_cur, aa_cur, u_th_v):
            w_loc = w_v.copy()
            u2 = 0.0
            for ii in range(Lv):
                for jj, Jm in nbr_v[ii]:
                    col = Jm[:, int(aa_cur[jj])]
                    w_loc[ii] += col
                    u2 += 0.5 * float(col[int(aa_cur[ii])])
            u_c = float(np.sum(w_v[np.arange(Lv), aa_cur])) + u2
            du = w_loc - w_loc[np.arange(Lv), aa_cur][:, None]
            if kg > 0.0:
                ec = float(UnifiedRung4Head.apply_stability_cliff_np(u_c, u_th_v, float(Lv), kg, sg))
                de = UnifiedRung4Head.apply_stability_cliff_np(u_c + du, u_th_v, float(Lv), kg, sg) - ec
            else:
                de = du
            dw0 = w_v - w_v[np.arange(Lv), aa_cur][:, None]
            q_aa = q_nsyn_aa[c_cur]
            dl = float(np.sum(ao_v * np.sum(q_aa * (phi_cap_np(de, m_max=m_max) - phi_cap_np(dw0, m_max=m_max)), axis=-1)))
            return u_c, dl

        u_med_v = float(np.sum(w_v[np.arange(Lv), med_v])) + sum(
            0.5 * float(Jm[int(med_v[ii]), int(med_v[jj])]) for ii in range(Lv) for jj, Jm in nbr_v[ii]
        )
        u_th_v = u_med_v - float(Lv) * dm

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
                        wv = ca["R"][c_prev, :].copy(); ws = float(wv.sum())
                    c_nxt = int(rng_hs.choice(61, p=wv / ws))
                    if c_nxt != c_prev:
                        jmps.append((float(ts[sm - 1]), vi, c_prev, c_nxt))
                    c_prev = c_nxt
                if ca["cy"] != c_prev:
                    jmps.append((float(ts[n - 1]), vi, c_prev, ca["cy"]))
            jmps.sort(key=lambda z: z[0])

            c_cur = cx_v.copy()
            aa_cur = CODON_TO_AA_NP[c_cur]
            u_c, dlam = calc_u_and_dlam(c_cur, aa_cur, u_th_v)
            lw, t_prev = 0.0, 0.0
            for tc, si, co, cn in jmps:
                if tc > t_prev:
                    lw -= (tc - t_prev) * dlam
                t_prev = tc
                ao, an = int(CODON_TO_AA_NP[co]), int(CODON_TO_AA_NP[cn])
                c_cur[si] = cn
                if ao != an:
                    e_old = float(UnifiedRung4Head.apply_stability_cliff_np(u_c, u_th_v, float(Lv), kg, sg))
                    aa_cur[si] = an
                    u_c_new, dlam = calc_u_and_dlam(c_cur, aa_cur, u_th_v)
                    e_new = float(UnifiedRung4Head.apply_stability_cliff_np(u_c_new, u_th_v, float(Lv), kg, sg))
                    lw += float(log_phi_cap_np(e_new - e_old, m_max=m_max)) - float(log_phi_cap_np(w_v[si, an] - w_v[si, ao], m_max=m_max))
                    u_c = u_c_new
                else:
                    u_c, dlam = calc_u_and_dlam(c_cur, aa_cur, u_th_v)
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


def _score_case_study_variants_pure_de(land: dict, enc_codons: np.ndarray, clinvar_rows: list, pg_rows: list) -> dict:
    """Score TPK1 / FOXP3 ClinVar & DMS variants strictly on pure Delta E (zero log_pi_aa noise!)."""
    L = land["L_core"]
    x0_aa = CODON_TO_AA_NP[np.where(enc_codons[:, 0] < 61, enc_codons[:, 0], 0)]
    u_wt = land["u_wt_hg38"]
    e_wt = land["e_wt_hg38"]
    u_th = land["u_thresh"]
    kg, sg = land["kappa_glob"], land["sigma_glob"]

    w_loc_wt = land["w_r3"] + land["ctx_hg38"]  # [L, 20]

    def eval_single_scores(field_2d: Optional[np.ndarray], use_unified_cliff: bool = False) -> dict:
        def mut_de(ci: int, alt_i: int) -> float:
            wt_i = int(x0_aa[ci])
            if not use_unified_cliff:
                return float(field_2d[ci, alt_i] - field_2d[ci, wt_i])
            du = float(w_loc_wt[ci, alt_i] - w_loc_wt[ci, wt_i])
            e_mut = float(UnifiedRung4Head.apply_stability_cliff_np(u_wt + du, u_th, float(L), kg, sg))
            return e_mut - e_wt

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
        "ESM2_K4_Dispersed_ZS": eval_single_scores(land["f_esm"], use_unified_cliff=False),
        "Rung2a_MultiHit_K4ESM2_PureDE": eval_single_scores(land["w_r2a"], use_unified_cliff=False),
        "Rung3_HyphAeon_V4_PureDE": eval_single_scores(land["w_r3"], use_unified_cliff=False),
        "Rung4_HyphAeon_V4_Potts_PureDU": eval_single_scores(w_loc_wt, use_unified_cliff=False),
        "Rung4_HyphAeon_V4_Unified_PureDE": eval_single_scores(None, use_unified_cliff=True),
    }


def evaluate_part1_tpk1_foxp3(
    case_dir: Path,
    esm_k4_dir: Path,
    esmfold_cache_dir: Path,
    r3_model: HyphAeonGenV4Rung3,
    r4_head: UnifiedRung4Head,
    cal: dict,
    m_max: float,
    device: torch.device,
    n_hs_bridges: int = 64,
    n_sim_reps: int = 5,
    n_denovo: int = 8,
    mh_sweeps_per_site: int = 50,
    skip_esmfold: bool = False,
) -> dict:
    print("\n=== Stage 4 Part 1: TPK1 (L=243) & FOXP3 (L=431) Complete Locked Ladder ===", flush=True)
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
        core_pos = npz["core_hg38_pos"].astype(np.int64) if "core_hg38_pos" in npz else np.arange(cod.shape[0], dtype=np.int64)
        L, N = cod.shape

        # Load K=4 ESM-2 shard features if present, else fallback cleanly for local self-test
        ek_path = esm_k4_dir / f"esm2_k4_{meta['shard']}"
        if ek_path.exists():
            ek = np.load(ek_path)
            p = f"g{meta['local_idx']:03d}_"
            f_esm = ek[p + "f_esm"].astype(np.float32)
            sig_esm = ek[p + "sigma_esm"].astype(np.float32)
            e_src = ek[p + "edge_src"]
            e_dst = ek[p + "edge_dst"]
            e_rev = ek[p + "edge_rev"]
            e_feat = ek[p + "edge_feat"]
            ek.close()
        else:
            f_esm = npz["f_esm"].astype(np.float32)
            sig_esm = np.full_like(f_esm, 0.12)
            e_src = npz["coevo_edge_src"]
            e_dst = npz["coevo_edge_dst"]
            e_rev = npz["coevo_edge_rev"]
            ef5 = npz["coevo_edge_feat"].astype(np.float32)
            e_feat = np.hstack([ef5, np.full((ef5.shape[0], 1), 0.12, dtype=np.float32)])

        land = infer_full_gene_v4_landscape(
            cod, aas, dmat, f_esm, sig_esm, e_src, e_dst, e_rev, e_feat, r3_model, r4_head, cal, m_max, device
        )
        case_bundles[pref] = {"land": land, "cod": cod, "meta": meta}

        # Exact NJ tree Felsenstein across Rung 0, Rung 2a, and Rung 3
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

        # Rung 0: zero-shot & 2-param (c_tree, omega)
        ll_r0_0p = tree_ll_for(zeros_w, ones_L, torch.full((L,), float(cal["omega_0"]), device=device), float(cal["c_0"]))
        res_r0 = minimize(
            lambda x: -tree_ll_for(zeros_w, ones_L, torch.full((L,), math.exp(float(x[1])), device=device), math.exp(float(x[0]))),
            x0=[math.log(cal["c_0"]), math.log(cal["omega_0"])], method="Nelder-Mead", options={"maxiter": 45},
        )
        c_r0, om_r0 = math.exp(float(res_r0.x[0])), math.exp(float(res_r0.x[1]))
        ll_r0_2p = -float(res_r0.fun)

        # Rung 2a: zero-shot & 1-param c_tree
        w_r2a_t = torch.from_numpy(land["w_r2a"].astype(np.float32)).to(device)
        ll_r2a_0p = tree_ll_for(w_r2a_t, ones_L, ones_L, float(cal["c_tree"]))
        res_r2a = minimize_scalar(
            lambda lc: -tree_ll_for(w_r2a_t, ones_L, ones_L, math.exp(float(lc))),
            bounds=(math.log(0.1), math.log(10.0)), method="bounded", options={"xatol": 1e-3},
        )
        c_r2a, ll_r2a_1p = math.exp(float(res_r2a.x)), -float(res_r2a.fun)

        # Rung 3: zero-shot & 1-param c_tree
        w_r3_t = torch.from_numpy(land["w_r3"].astype(np.float32)).to(device)
        a_r3_t = torch.from_numpy(land["alpha_r3"].astype(np.float32)).to(device)
        o_r3_t = torch.from_numpy(land["omega_r3"].astype(np.float32)).to(device)
        ll_r3_0p = tree_ll_for(w_r3_t, a_r3_t, o_r3_t, float(cal["c_tree"]))
        res_r3 = minimize_scalar(
            lambda lc: -tree_ll_for(w_r3_t, a_r3_t, o_r3_t, math.exp(float(lc))),
            bounds=(math.log(0.1), math.log(10.0)), method="bounded", options={"xatol": 1e-3},
        )
        c_r3, ll_r3_1p = math.exp(float(res_r3.x)), -float(res_r3.fun)

        # Rung 4: 61^L DB check + Exact 61-state MultiHit Hobolth-Stone coupled path-integral across 16 cherries
        db_err = verify_gene_61L_db(land, m_max, np.random.default_rng(2027), n_moves=200)
        assert db_err < 1e-12
        hs_pi = _eval_hobolth_stone_unified_cherries(land, cod, dmat, c_tree=c_r3, m_max=m_max, n_bridges=n_hs_bridges)

        # Ancestral-Root Seeded 64-Taxon Forward Gillespie Simulations (Felsenstein root posterior + 10*L Rung-4 MH)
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

        pair_ctx = build_second_order_pair_sets(true_aas_LxN, dmat, core_pos, e_src, e_dst, e_feat, land["pair_map"], rng_sub)

        # Natural 64-species reference stats (relative to MAP ancestral root + hg38 + all 3 second-order metrics)
        a_root_map = CODON_TO_AA_NP[np.argmax(P_root_r3, axis=1)]
        hg38_aa = true_aas_NxL[0]
        valid_a = true_aas_NxL < 20
        nat_id_hg38 = float(np.mean((true_aas_NxL == hg38_aa[None, :])[valid_a]))
        nat_id_anc = float(np.mean((true_aas_NxL == a_root_map[None, :])[valid_a]))
        nat_st1 = eval_first_order_sim_stats(
            np.where(true_cod_NxL < 61, true_cod_NxL, 0), true_cod_NxL, true_aas_NxL, a_root_map, land["nbrs"]
        )
        nat_st2 = eval_second_order_sim_stats(true_aas_LxN, pair_ctx, cherries)
        nat_summary = dict(nat_st2)
        nat_summary.update({
            "id_to_hg38": nat_id_hg38,
            "id_to_sampled_root": nat_id_anc,
            "id": nat_id_anc,
            "mean_pairwise_aa_div": nat_st1["mean_pairwise_aa_div"],
            "aa_div": nat_st1["aa_div"],
            "mean_pairwise_codon_div": nat_st1["mean_pairwise_codon_div"],
            "cod_div": nat_st1["cod_div"],
            "grantham_from_root": nat_st1["grantham_from_root"],
            "grantham": nat_st1["gran"],
            "ep_energy": nat_st1["ep_energy"],
        })

        sim_specs = [
            ("Rung0_MultiHit", False, P_root_r0, c_r0, np.zeros((L, 20)), np.ones(L), np.full(L, om_r0), empty_nbrs, 0.0),
            ("Rung2a_MultiHit_K4ESM2", False, P_root_r2a, c_r2a, land["w_r2a"], np.ones(L), np.ones(L), empty_nbrs, 0.0),
            ("Rung3_HyphAeon_V4_Site", False, P_root_r3, c_r3, land["w_r3"], land["alpha_r3"], land["omega_r3"], empty_nbrs, 0.0),
            ("Rung4_HyphAeon_V4_PottsOnly", True, P_root_r3, c_r3, land["w_r3"], land["alpha_r3"], land["omega_r3"], land["nbrs"], 0.0),
            ("Rung4_HyphAeon_V4_Unified", True, P_root_r3, c_r3, land["w_r3"], land["alpha_r3"], land["omega_r3"], land["nbrs"], land["kappa_glob"]),
        ]
        sim_out: dict = {
            "seeding_protocol": "felsenstein_ancestral_root_posterior_plus_10L_coupled_mh_for_rung4",
            "natural_64taxa": nat_summary,
        }
        for s_idx, (sname, is_coupled, p_root_mat, cs, ws, als, oms, nbs, kg_s) in enumerate(sim_specs):
            reps = []
            for rep in range(n_sim_reps):
                rng_rep = np.random.default_rng(7700 + s_idx * 100 + rep)
                c_root_rep = sample_categorical_rows(p_root_mat, rng_rep)
                root_mh_info = None
                if is_coupled:
                    c_root_rep, root_mh_info = run_stationary_coupled_mh(
                        c_root_rep, ws, nbs, land["pi_cf"], kg_s, land["sigma_glob"], land["u_thresh"],
                        n_steps=10 * L, rng=rng_rep,
                    )
                a_root_rep = CODON_TO_AA_NP[c_root_rep]
                scod, nsr = run_v4_unified_codon_gillespie(
                    tree_root, enc_taxa, c_root_rep, cs, ws, als, oms, nbs,
                    land["Q_syn"], land["Q_nsyn"], kg_s, land["sigma_glob"], land["u_thresh"], m_max,
                    rng_rep,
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
            agg = {}
            for k in keys:
                vals = [r[k] for r in reps if r.get(k) is not None and np.isfinite(r[k])]
                if vals:
                    agg[k] = float(np.mean(vals))
            sim_out[sname] = agg

        var_out = _score_case_study_variants_pure_de(land, cod, meta["clinvar"], meta["proteingym"])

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
            },
            "rung4_hobolth_stone_path_integral": hs_pi,
            "rung4_parameters": {
                "n_undir_edges": land["n_undir_edges"],
                "n_active_undir_edges": land["n_active_undir_edges"],
                "sparse_zero_frac": land["sparse_zero_frac"],
                "mean_J_fro": land["mean_J_fro"],
                "kappa_glob": land["kappa_glob"],
                "sigma_glob": land["sigma_glob"],
                "delta_margin": land["delta_margin"],
                "max_sym_err": land["max_sym_err"],
                "max_61L_detailed_balance_err": db_err,
                "mean_beta_i": float(np.mean(land["beta_i"])),
                "mean_eta_i": float(np.mean(land["eta_i"])),
            },
            "simulation_64taxa": sim_out,
            "pure_delta_E_variants": var_out,
        }
        print(
            f"  [{pref.upper()}] TreeLL: R0={ll_r0_2p:.1f} -> R2a={ll_r2a_1p:.1f} -> R3={ll_r3_1p:.1f} (0p={ll_r3_0p:.1f}) | "
            f"R4_HS_dPI={hs_pi['r4_hobolth_stone_delta_total_nats']:+.2f} nats (ESS={hs_pi['mean_ESS']:.1f}/{n_hs_bridges}) | "
            f"AncRootSim JSD: R3={sim_out['Rung3_HyphAeon_V4_Site']['mean_site_jsd']:.4f}, "
            f"R4={sim_out['Rung4_HyphAeon_V4_Unified']['mean_site_jsd']:.4f} | 61^L_DB={db_err:.2e}",
            flush=True,
        )

    # Upgrade 2: Unconditioned De Novo Stationary Equilibrium (s ~ pi_theta(s)) + ESMFold 3D Foldability
    denovo_out = evaluate_denovo_equilibrium_foldability(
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


# ---------------------------------------------------------------------------
# Sub-Evaluation 2: <30%-ID Test Corpus (1,129 genes) + 30-Gene Sim & Co-Evolution
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_part2_test_corpus_and_sim(
    data_dir: Path,
    esm_k4_dir: Path,
    tree_cache_dir: Path,
    r3_model: HyphAeonGenV4Rung3,
    r4_head: UnifiedRung4Head,
    cal: dict,
    m_max: float,
    device: torch.device,
    n_sim_genes: int = 30,
) -> dict:
    print("\n=== Stage 4 Part 2: Held-Out <30%-ID Test Corpus (1,129 genes) + 30-Gene Forward Sim & Co-Evo ===", flush=True)
    t0 = time.time()
    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)

    # Load test shards only
    test_shards = [sh for sh in manifest["shards"] if sh["split"] == "test"]
    test_r3_recs = []
    for sh in test_shards:
        sp_map = load_or_build_v4_gene_records(data_dir, esm_k4_dir, tree_cache_dir, only_shard=sh["shard"])
        test_r3_recs.extend(sp_map["test"])

    attach_gene_qmut_matrices(test_r3_recs, cal["kappa_0"], cal["delta_2h"], cal["delta_3h"])
    print(f"  Evaluating exact Felsenstein ladder across {len(test_r3_recs)} <30%-ID test genes...", flush=True)

    r0_f64 = eval_rung0_felsenstein_full64(
        test_r3_recs, cal["kappa_0"], cal["delta_2h"], cal["delta_3h"], cal["c_0"], cal["omega_0"]
    )
    r2a_res = eval_rung2a_felsenstein(test_r3_recs, cal["beta_0"], cal["c_tree"], device, lco_only=False)
    r3_res = evaluate_rung3_split(r3_model, test_r3_recs, device, eval_full64=True)

    # Evaluate Rung 4 Held-Out Leave-Clade-Out Path-Integral IWAE across all 1,129 test genes
    print(f"  Evaluating Rung 4 Leave-Clade-Out Path-Integral IWAE across {len(test_r3_recs)} test genes...", flush=True)
    c2a_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)
    M_test, G_test = 12, 10
    rng_np = np.random.default_rng(2027)
    rng_t = torch.Generator(device=device); rng_t.manual_seed(2027)

    tot_pi_delta, tot_pi_valid = 0.0, 0
    ess_list, fro_list, zero_list, kg_list = [], [], [], []
    max_sym_test = 0.0

    # Also index test shards for 30-gene forward simulation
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
            br = sample_gene_bridges_v4_cpu(rec4, M=M_test, rng=rng_np)
            out4 = eval_path_integral_v4_gene(
                r4_head, rec4, br, c2a_t, G=G_test, chunk_cherries=8, device=device, m_max=m_max, rng_torch=rng_t
            )
            lw = out4["log_w"]
            dc = torch.logsumexp(lw, dim=-1) - math.log(M_test)
            tot_pi_delta += float(dc.sum().item())
            tot_pi_valid += rec4["n_valid"]
            wn = torch.softmax(lw, dim=-1)
            ess_list.extend((1.0 / torch.clamp((wn ** 2).sum(dim=-1), min=1e-12)).cpu().tolist())
            kg_list.append(float(out4["kappa_glob"].item()))
            ae = out4["alpha_e"]
            if ae.numel() > 0:
                fro_list.append(float(out4["fro_mean"].item()))
                zero_list.append(float((out4["fro_vec"] == 0.0).float().mean().item()))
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
        "mean_J_fro": float(np.mean(fro_list)) if fro_list else 0.0,
        "exact_zero_edge_frac": float(np.mean(zero_list)) if zero_list else 1.0,
        "mean_kappa_glob": float(np.mean(kg_list)) if kg_list else 0.0,
        "max_alpha_sym_err": max_sym_test,
    }
    print(
        f"  [Test 1,129 Genes] Full64_LL: R0={r0_f64:.5f} -> R2a={r2a_res['full64_ll_per_codon']:.5f} -> "
        f"R3={r3_res['full64_ll_per_codon']:.5f} | LCO_LL: R2a={r2a_res['lco_cond_ll_per_codon']:.5f} -> "
        f"R3={r3_res['lco_cond_ll_per_codon']:.5f} | R4_LCO_dPI/site={r4_lco_pi['test_lco_pi_delta_vs_r3_per_site']:+.5f} "
        f"(tot={tot_pi_delta:+.1f} nats, ESS={r4_lco_pi['mean_ESS']:.2f}/{M_test})",
        flush=True,
    )

    # 30-Gene Forward 64-Taxon Gillespie Simulations (First-Order + Second-Order Co-Evolution + 61^L DB)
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
        "Rung4_HyphAeon_V4_PottsOnly",
        "Rung4_HyphAeon_V4_Unified",
    )
    model_sim_recs: Dict[str, List[dict]] = {m: [] for m in mnames}
    obs_sim_recs: List[dict] = []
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

        land = infer_full_gene_v4_landscape(
            cod, aas, dmat, g["f_esm"], g["sigma_esm"], e_s, e_d, e_r, e_f, r3_model, r4_head, cal, m_max, device
        )
        max_sym_all = max(max_sym_all, land["max_sym_err"])
        total_edges_chk += len(e_s)
        db_g = verify_gene_61L_db(land, m_max, rng_db, n_moves=34)
        max_db_all = max(max_db_all, db_g)
        total_muts_chk += 34

        tinfo = trees_map[gid]
        root = parse_simple_newick(tinfo["enc_newick"])
        enc_taxa = tinfo["enc_taxa"]
        taxa_to_idx = {t: idx for idx, t in enumerate(enc_taxa)}
        cherries = extract_disjoint_cherries(root, taxa_to_idx)

        true_cod_NxL = cod.T
        true_aas_NxL = np.where(true_cod_NxL < 61, CODON_TO_AA_NP[np.minimum(true_cod_NxL, 60)], 20)
        true_aas_LxN = true_aas_NxL.T

        # Exact site-level Felsenstein root posteriors P(c_root,i | Y_i, T) for Rungs 0, 2a, and 3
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

        pair_ctx = build_second_order_pair_sets(true_aas_LxN, dmat, core_pos, e_s, e_d, e_f, land["pair_map"], rng_sub)

        a_root_map = CODON_TO_AA_NP[np.argmax(P_root_r3, axis=1)]
        hg38_aa = true_aas_NxL[0]
        valid_a = true_aas_NxL < 20
        obs_m = eval_second_order_sim_stats(true_aas_LxN, pair_ctx, cherries)
        obs_m["id_to_hg38"] = float(np.mean((true_aas_NxL == hg38_aa[None, :])[valid_a]))
        obs_m["id_to_sampled_root"] = float(np.mean((true_aas_NxL == a_root_map[None, :])[valid_a]))
        obs_m["id"] = obs_m["id_to_sampled_root"]
        nat_1st = eval_first_order_sim_stats(
            np.where(true_cod_NxL < 61, true_cod_NxL, 0), true_cod_NxL, true_aas_NxL, a_root_map, land["nbrs"]
        )
        obs_m["mean_pairwise_aa_div"] = nat_1st["mean_pairwise_aa_div"]
        obs_m["aa_div"] = nat_1st["aa_div"]
        obs_m["mean_pairwise_codon_div"] = nat_1st["mean_pairwise_codon_div"]
        obs_m["cod_div"] = nat_1st["cod_div"]
        obs_m["grantham_from_root"] = nat_1st["grantham_from_root"]
        obs_m["gran"] = nat_1st["gran"]
        obs_m["ep_energy"] = nat_1st["ep_energy"]
        obs_sim_recs.append(obs_m)

        empty_nbrs = [[] for _ in range(L)]
        specs = [
            ("Rung0_MultiHit", False, P_root_r0, float(cal["c_0"]), np.zeros((L, 20)), np.ones(L), np.full(L, float(cal["omega_0"])), empty_nbrs, 0.0),
            ("Rung2a_MultiHit_K4ESM2", False, P_root_r2a, float(cal["c_tree"]), land["w_r2a"], np.ones(L), np.ones(L), empty_nbrs, 0.0),
            ("Rung3_HyphAeon_V4_Site", False, P_root_r3, float(cal["c_tree"]), land["w_r3"], land["alpha_r3"], land["omega_r3"], empty_nbrs, 0.0),
            ("Rung4_HyphAeon_V4_PottsOnly", True, P_root_r3, float(cal["c_tree"]), land["w_r3"], land["alpha_r3"], land["omega_r3"], land["nbrs"], 0.0),
            ("Rung4_HyphAeon_V4_Unified", True, P_root_r3, float(cal["c_tree"]), land["w_r3"], land["alpha_r3"], land["omega_r3"], land["nbrs"], land["kappa_glob"]),
        ]
        for s_idx, (mname, is_coupled, p_root_mat, cs, ws, als, oms, nbs, kg_s) in enumerate(specs):
            for rep in range(2):
                rng_rep = np.random.default_rng(5000 + gi * 100 + s_idx * 10 + rep)
                c_root_rep = sample_categorical_rows(p_root_mat, rng_rep)
                root_mh_info = None
                if is_coupled:
                    c_root_rep, root_mh_info = run_stationary_coupled_mh(
                        c_root_rep, ws, nbs, land["pi_cf"], kg_s, land["sigma_glob"], land["u_thresh"],
                        n_steps=10 * L, rng=rng_rep,
                    )
                a_root_rep = CODON_TO_AA_NP[c_root_rep]
                scod, nsr = run_v4_unified_codon_gillespie(
                    root, enc_taxa, c_root_rep, cs, ws, als, oms, nbs,
                    land["Q_syn"], land["Q_nsyn"], kg_s, land["sigma_glob"], land["u_thresh"], m_max,
                    rng_rep,
                )
                st1 = eval_first_order_sim_stats(scod, true_cod_NxL, true_aas_NxL, a_root_rep, land["nbrs"])
                sim_aa_LxN = CODON_TO_AA_NP[scod].T
                st2 = eval_second_order_sim_stats(sim_aa_LxN, pair_ctx, cherries)
                st2.update(st1)
                st2["nsyn_syn_ratio"] = nsr
                if root_mh_info is not None:
                    st2["root_mh_acc_rate"] = root_mh_info["acc_rate"]
                    st2["root_mh_delta_e"] = root_mh_info["delta_e_relaxation"]
                model_sim_recs[mname].append(st2)

        if (gi + 1) % 10 == 0 or (gi + 1) == len(picked):
            print(f"    [30-Gene Sim] {gi+1}/{len(picked)} done | max_sym={max_sym_all:.2e}, max_db={max_db_all:.2e}", flush=True)

    assert max_sym_all < 1e-5, f"Symmetry check failed: {max_sym_all}"
    assert max_db_all < 1e-12, f"61^L Detailed balance failed: {max_db_all}"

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
            "seeding_protocol": "felsenstein_ancestral_root_posterior_plus_10L_coupled_mh_for_rung4",
            "n_sim_genes": len(picked),
            "total_edges_checked": total_edges_chk,
            "total_random_mutations_checked": total_muts_chk,
            "max_J_sym_err": max_sym_all,
            "max_61L_detailed_balance_err": max_db_all,
            "natural_64taxa": _agg_sim(obs_sim_recs),
            "models": {m: _agg_sim(model_sim_recs[m]) for m in mnames},
        },
    }


# ---------------------------------------------------------------------------
# Sub-Evaluation 3: Unsupervised ClinVar GRCh38 (Pure Delta E) + CPD Rescue
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_part3_clinvar_and_cpd(
    data_dir: Path,
    esm_k4_dir: Path,
    clinvar_path: Path,
    am_path: Path,
    r3_model: HyphAeonGenV4Rung3,
    r4_head: UnifiedRung4Head,
    cal: dict,
    m_max: float,
    device: torch.device,
) -> dict:
    print("\n=== Stage 4 Part 3: Unsupervised ClinVar GRCh38 (Pure Delta E) + CPD Rescue ===", flush=True)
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

            land = infer_full_gene_v4_landscape(
                cod, aas, dmat,
                ek_npz[p + "f_esm"], ek_npz[p + "sigma_esm"],
                ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"],
                r3_model, r4_head, cal, m_max, device,
            )
            n_genes_scored += 1
            if device.type == "mps" and n_genes_scored % 12 == 0:
                torch.mps.empty_cache()

            x0_np = aas[:, 0]
            f_esm_np = land["f_esm"]
            w_r2a = land["w_r2a"]
            w_r3 = land["w_r3"]
            w_loc_hg38 = w_r3 + land["ctx_hg38"]
            u_wt = land["u_wt_hg38"]
            e_wt = land["e_wt_hg38"]
            u_th = land["u_thresh"]
            kg, sg = land["kappa_glob"], land["sigma_glob"]
            tbase = rec["enst_base"]

            # Precompute padded neighbors for fast vectorized CPD rescue across 64 mammals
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
                # STRICTLY PURE DELTA E SCORES (-Delta E = pathogenicity)
                s_esm_k4 = -(f_esm_np[ci, ai] - f_esm_np[ci, ri])
                s_r2a = -(w_r2a[ci, ai] - w_r2a[ci, ri])
                s_r3 = -(w_r3[ci, ai] - w_r3[ci, ri])
                du_wt = float(w_loc_hg38[ci, ai] - w_loc_hg38[ci, ri])
                s_r4_potts = -du_wt
                de_wt = float(UnifiedRung4Head.apply_stability_cliff_np(u_wt + du_wt, u_th, float(L), kg, sg)) - e_wt
                s_r4_unif = -de_wt
                am = am_scores.get((tbase, vstr), float("nan"))
                clinvar_rows.append((rec["split"], gid, lbl, am, s_esm_k4, s_r2a, s_r3, s_r4_potts, s_r4_unif))

                # Check if observed in >=1 non-human mammal (CPD benchmark)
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
            "Rung4_V4_Potts_PureDU",
            "Rung4_V4_Unified_PureDE",
        ]
        c_idxs = [3, 4, 5, 6, 7, 8]
        out = {"n_variants": len(y), "n_pathogenic": int(y.sum()), "n_benign": int((1 - y).sum()), "n_gene_balanced_genes": len(elig_g), "models": {}}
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
    all_m = res["clinvar_pure_delta_E"]["all_genes_zero_clinvar_supervision_all"].get("models", {})
    print(
        f"  [ClinVar Pure Delta E (n={len(clinvar_rows)})] "
        f"ESM2_K4={all_m.get('ESM2_650M_K4_ZS', {}).get('auroc', 0):.4f} | "
        f"R2a={all_m.get('Rung2a_V4_PureDE', {}).get('auroc', 0):.4f} | "
        f"R3={all_m.get('Rung3_V4_PureDE', {}).get('auroc', 0):.4f} | "
        f"R4_Unified={all_m.get('Rung4_V4_Unified_PureDE', {}).get('auroc', 0):.4f}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Sub-Evaluation 4: Human ProteinGym v1.3 (66 DMS Assays, Strictly Pure Delta E)
# ---------------------------------------------------------------------------
def _match_target_to_hg38(target_seq: str, hg38_seq: str) -> Optional[Dict[int, int]]:
    if target_seq == hg38_seq:
        return {i: i for i in range(len(target_seq))}
    idx = hg38_seq.find(target_seq)
    if idx >= 0:
        return {i: idx + i for i in range(len(target_seq))}
    idx_rev = target_seq.find(hg38_seq)
    if idx_rev >= 0:
        return {idx_rev + i: i for i in range(len(hg38_seq))}
    sm = SequenceMatcher(None, target_seq, hg38_seq, autojunk=False)
    blocks = sm.get_matching_blocks()
    if sum(b.size for b in blocks) / max(1, min(len(target_seq), len(hg38_seq))) < 0.95:
        return None
    mapping = {}
    for b in blocks:
        for k in range(b.size):
            mapping[b.a + k] = b.b + k
    return mapping


def _parse_mutants(mut_str: str) -> Optional[List[Tuple[int, str, str]]]:
    out = []
    for tok in mut_str.strip().split(":"):
        tok = tok.strip()
        if len(tok) < 3:
            return None
        wt, alt = tok[0], tok[-1]
        if wt not in AA_TO_IDX or alt not in AA_TO_IDX or not tok[1:-1].isdigit():
            return None
        out.append((int(tok[1:-1]) - 1, wt, alt))
    return out


@torch.no_grad()
def evaluate_part4_proteingym(
    data_dir: Path,
    esm_k4_dir: Path,
    pg_ref_path: Path,
    pg_dir: Path,
    r3_model: HyphAeonGenV4Rung3,
    r4_head: UnifiedRung4Head,
    cal: dict,
    m_max: float,
    device: torch.device,
) -> dict:
    print("\n=== Stage 4 Part 4: Human ProteinGym v1.3 (66 Assays, Strictly Pure Delta E) ===", flush=True)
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

    print(f"  Matched {len(matched_assays)} Human ProteinGym assays to TOGA2 genes", flush=True)

    unique_recs = {rec["gene_id"]: rec for _, _, rec, _ in matched_assays}
    landscapes = {}
    for gid, rec in unique_recs.items():
        sq_npz = np.load(data_dir / "shards" / rec["shard"])
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{rec['shard']}")
        p = f"g{rec['local_idx']:03d}_"
        landscapes[gid] = infer_full_gene_v4_landscape(
            sq_npz[p + "enc_codons"], sq_npz[p + "enc_aas"], sq_npz[p + "dist_mat"],
            ek_npz[p + "f_esm"], ek_npz[p + "sigma_esm"],
            ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"],
            r3_model, r4_head, cal, m_max, device,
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
        L = land["L_core"]
        f_esm = land["f_esm"]
        w_r2a = land["w_r2a"]
        w_r3 = land["w_r3"]
        w_loc_wt = w_r3 + land["ctx_hg38"]
        pmap = land["pair_map"]
        u_wt, e_wt, u_th = land["u_wt_hg38"], land["e_wt_hg38"], land["u_thresh"]
        kg, sg = land["kappa_glob"], land["sigma_glob"]

        dms_d1, esm_d1, r2a_d1, r3_d1, r4_potts_d1, r4_unif_d1 = [], [], [], [], [], []
        dms_dm, esm_dm, r2a_dm, r3_dm, r4_add_dm, r4_potts_dm, r4_unif_dm = [], [], [], [], [], [], []
        single_dms_lookup = {}
        single_de_lookup = {}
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
                        ok = False; break
                    hpos = tmap[tpos]
                    if hpos >= len(hg_seq) or hg_seq[hpos] != wt or hpos not in pos_to_core or int(x0[pos_to_core[hpos]]) != AA_TO_IDX[wt]:
                        ok = False; break
                    mapped_core.append((pos_to_core[hpos], AA_TO_IDX[wt], AA_TO_IDX[alt]))
                if not ok:
                    continue

                # Pure Delta E scores (NO log_pi_aa codon-multiplicity noise!)
                s_esm = sum(float(f_esm[ci, ai] - f_esm[ci, wi]) for ci, wi, ai in mapped_core)
                s_r2a = sum(float(w_r2a[ci, ai] - w_r2a[ci, wi]) for ci, wi, ai in mapped_core)
                s_r3 = sum(float(w_r3[ci, ai] - w_r3[ci, wi]) for ci, wi, ai in mapped_core)
                du_add = sum(float(w_loc_wt[ci, ai] - w_loc_wt[ci, wi]) for ci, wi, ai in mapped_core)
                dd_j = 0.0
                if len(mapped_core) >= 2:
                    for p1 in range(len(mapped_core)):
                        ci, wi, ai = mapped_core[p1]
                        for p2 in range(p1 + 1, len(mapped_core)):
                            cj, wj, aj = mapped_core[p2]
                            J_ij = pmap.get((ci, cj))
                            if J_ij is not None:
                                dd_j += float(J_ij[ai, aj] - J_ij[wi, aj] - J_ij[ai, wj] + J_ij[wi, wj])
                du_potts = du_add + dd_j
                de_unif = float(UnifiedRung4Head.apply_stability_cliff_np(u_wt + du_potts, u_th, float(L), kg, sg)) - e_wt

                if len(mapped_core) == 1:
                    dms_d1.append(dms_s); esm_d1.append(s_esm); r2a_d1.append(s_r2a); r3_d1.append(s_r3)
                    r4_potts_d1.append(du_potts); r4_unif_d1.append(de_unif)
                    ci, _, ai = mapped_core[0]
                    single_dms_lookup[(ci, ai)] = dms_s
                    single_de_lookup[(ci, ai)] = de_unif
                else:
                    dms_dm.append(dms_s); esm_dm.append(s_esm); r2a_dm.append(s_r2a); r3_dm.append(s_r3)
                    r4_add_dm.append(du_add); r4_potts_dm.append(du_potts); r4_unif_dm.append(de_unif)
                    if len(mapped_core) == 2:
                        doubles_raw.append((mapped_core[0], mapped_core[1], dms_s, dd_j, de_unif))

        if len(dms_d1) < 20 and len(dms_dm) < 20:
            continue

        entry = {"DMS_id": row["DMS_id"], "gene_id": gid, "split": rec["split"], "n_d1": len(dms_d1), "n_dmulti": len(dms_dm)}
        if len(dms_d1) >= 20:
            entry["d1"] = {
                "ESM2_650M_K4": float(spearmanr(dms_d1, esm_d1).statistic),
                "Rung2a_V4_PureDE": float(spearmanr(dms_d1, r2a_d1).statistic),
                "Rung3_V4_PureDE": float(spearmanr(dms_d1, r3_d1).statistic),
                "Rung4_V4_Potts_PureDU": float(spearmanr(dms_d1, r4_potts_d1).statistic),
                "Rung4_V4_Unified_PureDE": float(spearmanr(dms_d1, r4_unif_d1).statistic),
            }
        if len(dms_dm) >= 20:
            entry["dmulti"] = {
                "ESM2_650M_K4": float(spearmanr(dms_dm, esm_dm).statistic),
                "Rung2a_V4_PureDE": float(spearmanr(dms_dm, r2a_dm).statistic),
                "Rung3_V4_PureDE": float(spearmanr(dms_dm, r3_dm).statistic),
                "Rung4_V4_Additive_PureDU": float(spearmanr(dms_dm, r4_add_dm).statistic),
                "Rung4_V4_Potts_PureDU": float(spearmanr(dms_dm, r4_potts_dm).statistic),
                "Rung4_V4_Unified_PureDE": float(spearmanr(dms_dm, r4_unif_dm).statistic),
            }
            epi_exp_c, epi_pred_c = [], []
            epi_exp_all, epi_pred_all = [], []
            for (ci, _, ai), (cj, _, aj), d_ab, dd_j, de_ab in doubles_raw:
                if (ci, ai) in single_dms_lookup and (cj, aj) in single_dms_lookup:
                    exp_dd = d_ab - single_dms_lookup[(ci, ai)] - single_dms_lookup[(cj, aj)]
                    dd_e_unif = de_ab - single_de_lookup[(ci, ai)] - single_de_lookup[(cj, aj)]
                    if abs(dd_j) > 0.0:
                        epi_exp_c.append(exp_dd)
                        epi_pred_c.append(dd_j)
                    if abs(dd_e_unif) > 1e-12:
                        epi_exp_all.append(exp_dd)
                        epi_pred_all.append(dd_e_unif)
            if len(epi_exp_c) >= 20:
                entry["pairwise_epistasis_contact"] = {
                    "n_coupled_doubles": len(epi_exp_c),
                    "spearman_ddJ_vs_dms_epi": float(spearmanr(epi_exp_c, epi_pred_c).statistic),
                }
            if len(epi_exp_all) >= 20 and np.std(epi_pred_all) > 1e-12:
                entry["pairwise_epistasis_unified"] = {
                    "n_doubles": len(epi_exp_all),
                    "spearman_ddE_vs_dms_epi": float(spearmanr(epi_exp_all, epi_pred_all).statistic),
                }
        assay_results.append(entry)

    def _agg_pg(sub: List[dict]) -> dict:
        d1s = [a["d1"] for a in sub if "d1" in a]
        dms = [a["dmulti"] for a in sub if "dmulti" in a]
        ep_c = [a["pairwise_epistasis_contact"] for a in sub if "pairwise_epistasis_contact" in a]
        ep_u = [a["pairwise_epistasis_unified"] for a in sub if "pairwise_epistasis_unified" in a]
        out = {
            "n_assays_d1": len(d1s),
            "n_assays_dmulti": len(dms),
            "n_assays_contact_epi": len(ep_c),
            "n_assays_unified_epi": len(ep_u),
        }
        if d1s:
            out["mean_d1_spearman"] = {k: float(np.mean([x[k] for x in d1s])) for k in d1s[0]}
        if dms:
            out["mean_dmulti_spearman"] = {k: float(np.mean([x[k] for x in dms])) for k in dms[0]}
        if ep_c:
            out["mean_contact_epi_spearman"] = float(np.mean([x["spearman_ddJ_vs_dms_epi"] for x in ep_c]))
        if ep_u:
            out["mean_unified_epi_spearman"] = float(np.mean([x["spearman_ddE_vs_dms_epi"] for x in ep_u]))
        return out

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_matched_assays": len(assay_results),
        "overall": _agg_pg(assay_results),
        "unseen_val_test": _agg_pg([a for a in assay_results if a["split"] in ("val", "test")]),
        "unseen_test_lt30pct": _agg_pg([a for a in assay_results if a["split"] == "test"]),
        "per_assay": assay_results,
    }
    ov = summary["overall"].get("mean_d1_spearman", {})
    print(
        f"  [ProteinGym Pure Delta E ({len(assay_results)} assays)] "
        f"d1: ESM2_K4={ov.get('ESM2_650M_K4', 0):.4f} | R3={ov.get('Rung3_V4_PureDE', 0):.4f} | "
        f"R4_Unified={ov.get('Rung4_V4_Unified_PureDE', 0):.4f} | "
        f"contact_epi={summary['overall'].get('mean_contact_epi_spearman')}",
        flush=True,
    )
    return summary


def run_local_self_test(case_dir: Path, aeon_src: str, esmfold_cache_dir: Path, device: torch.device):
    """Verify full Stage-4 Part 1 pipeline (tree LL, Felsenstein root posterior parity vs scipy.expm,
    Hobolth-Stone MultiHit PI, ancestral-root Gillespie sim, de novo equilibrium MH + float32 ESM-2 PLL + Kabsch/TM).
    """
    print(f"=== Stage 4 Self-Test (TPK1 & FOXP3 + Ancestral Root + De Novo Equilibrium) on device={device} ===", flush=True)
    install_numpy_pickle_shim()

    # Gate 1: Verify compute_felsenstein_root_posterior against brute-force unscaled scipy.linalg.expm on a 4-taxon tree
    nwk_small = "((t0:0.15,t1:0.25):0.10,(t2:0.30,t3:0.20):0.12);"
    rt_small = parse_simple_newick(nwk_small)
    rng_g = np.random.default_rng(123)
    cod_small = rng_g.integers(0, 61, size=(5, 4), dtype=np.int64)
    cod_small[2, 1] = 61  # include missing/gap marginalization check!
    pi_pos_s, pi_cf_s, _ = compute_empirical_cf3x4(cod_small)
    _, Qs_s, Qn_s, _ = build_multihit_qmut(pi_pos_s, pi_cf_s, kappa=3.2, delta_2h=0.03, delta_3h=0.003)
    w_s = rng_g.normal(0.0, 0.7, size=(5, 20))
    al_s = np.array([0.7, 1.2, 0.9, 1.4, 0.8], dtype=np.float64)
    om_s = np.array([1.0, 1.3, 1.0, 1.6, 1.1], dtype=np.float64)
    P_rt, pi_rt, lls_rt = compute_felsenstein_root_posterior(
        rt_small, ["t0", "t1", "t2", "t3"], cod_small, 1.35, w_s, al_s, om_s, pi_cf_s, Qs_s, Qn_s, m_max=15.0
    )
    assert np.max(np.abs(P_rt.sum(axis=1) - 1.0)) < 1e-13
    max_post_diff, max_ll_diff = 0.0, 0.0
    for si in range(5):
        wc = w_s[si, CODON_TO_AA_NP]
        dc = wc[None, :] - wc[:, None]
        Qi = al_s[si] * (Qs_s + om_s[si] * Qn_s * phi_cap_np(dc, m_max=15.0))
        Qi[np.arange(61), np.arange(61)] = 0.0
        Qi[np.arange(61), np.arange(61)] = -Qi.sum(axis=1)
        leaves_l = []
        for ti in range(4):
            v = np.ones(61, dtype=np.float64) if cod_small[si, ti] >= 61 else np.eye(61, dtype=np.float64)[cod_small[si, ti]]
            leaves_l.append(v)
        L_left = (scipy_expm(1.35 * 0.15 * Qi) @ leaves_l[0]) * (scipy_expm(1.35 * 0.25 * Qi) @ leaves_l[1])
        L_right = (scipy_expm(1.35 * 0.30 * Qi) @ leaves_l[2]) * (scipy_expm(1.35 * 0.20 * Qi) @ leaves_l[3])
        L_root_bf = (scipy_expm(1.35 * 0.10 * Qi) @ L_left) * (scipy_expm(1.35 * 0.12 * Qi) @ L_right)
        un_bf = pi_rt[si] * L_root_bf
        ll_bf = math.log(float(un_bf.sum()))
        post_bf = un_bf / un_bf.sum()
        max_ll_diff = max(max_ll_diff, abs(ll_bf - float(lls_rt[si])))
        max_post_diff = max(max_post_diff, float(np.max(np.abs(post_bf - P_rt[si]))))
    print(f"  [Gate 1] Felsenstein root posterior vs scipy.expm: max_ll_diff={max_ll_diff:.2e}, max_post_diff={max_post_diff:.2e}", flush=True)
    assert max_ll_diff < 1e-12 and max_post_diff < 1e-12

    # Gate 2: Verify cached WT PDB parsing & Kabsch/TM-score metrics
    for pref_chk, sl_chk in [("tpk1", slice(0, 243)), ("foxp3", slice(336, 421))]:
        npz_chk = np.load(case_dir / pref_chk / f"{pref_chk}_bundle.npz")
        wt_s = codons_to_aa_str(npz_chk["enc_codons"][sl_chk, 0])
        p_wt = esmfold_cache_dir / f"{seq_sha16(wt_s)}.pdb"
        if p_wt.exists():
            ca_wt, bf_wt = parse_pdb_ca_and_plddt(p_wt.read_text())
            m_self = compute_foldability_structure_metrics(wt_s, wt_s, ca_wt, bf_wt, ca_wt)
            assert abs(m_self["ca_rmsd"]) < 1e-12 and abs(m_self["tm_score"] - 1.0) < 1e-12 and m_self["mean_plddt"] > 80.0
            print(f"  [Gate 2] Cached WT {pref_chk} (len={len(wt_s)}) pLDDT={m_self['mean_plddt']:.2f}, self-TM={m_self['tm_score']:.4f}", flush=True)

    assets_ckpt = TOGA_ROOT.parent / "enterovirus_epistasis" / "assets" / "hyphaeon_gen_mg94_site_best.pt"
    ck_ref = torch.load(assets_ckpt, map_location="cpu", weights_only=False)
    aeon, cfg = load_pretrained_aeon(aeon_src, cfg=ck_ref["cfg"], wt_path=None, unfreeze_top_layers=False)
    aeon.load_state_dict({k[5:]: v for k, v in ck_ref["state_dict"].items() if k.startswith("aeon.")}, strict=True)

    cal = {"kappa_0": 3.5, "delta_2h": 0.02, "delta_3h": 0.002, "c_0": 1.0, "omega_0": 0.3, "beta_0": 0.65, "c_tree": 1.0}
    r3 = HyphAeonGenV4Rung3(aeon, beta_0=0.65, c_tree=1.0, kappa_0=3.5, delta_2h=0.02, delta_3h=0.002).to(device)
    r3.eval()
    r4 = UnifiedRung4Head(in_dim=r3.site_feat_dim, edge_feat_dim=6, rank=4).to(device)
    # Turn on small J_ij and kappa_glob so self-test exercises active coupled Hobolth-Stone + MH + Gillespie!
    with torch.no_grad():
        torch.manual_seed(42)
        r4.epi_head.alpha_out.weight.normal_(0.0, 0.015)
        r4.glob_head.kappa_out.bias.fill_(0.20)
    r4.eval()

    res1 = evaluate_part1_tpk1_foxp3(
        case_dir,
        Path("/nonexistent_esm_k4"),
        esmfold_cache_dir,
        r3,
        r4,
        cal,
        m_max=15.0,
        device=device,
        n_hs_bridges=8,
        n_sim_reps=2,
        n_denovo=2,
        mh_sweeps_per_site=50,
        skip_esmfold=True,
    )
    assert "tpk1" in res1 and "foxp3" in res1 and "denovo_equilibrium_foldability" in res1
    assert res1["tpk1"]["rung4_parameters"]["max_61L_detailed_balance_err"] < 1e-12
    assert res1["foxp3"]["rung4_parameters"]["max_61L_detailed_balance_err"] < 1e-12
    dn_tpk1 = res1["denovo_equilibrium_foldability"]["regions"]["tpk1"]["summary"]["Rung4_HyphAeon_V4_Unified"]
    assert "esm2_pll" in dn_tpk1 and math.isfinite(dn_tpk1["esm2_pll"]["mean"])
    print(f"  [Gate 3] De Novo Rung4 TPK1 float32 ESM-2 PLL={dn_tpk1['esm2_pll']['mean']:.3f}, MH acc={dn_tpk1['mean_mh_acc_rate']:.3f}", flush=True)
    print("STAGE 4 SELF-TEST PASSED!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/data"))
    parser.add_argument("--esm-k4-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esm2_k4_shards"))
    parser.add_argument("--tree-cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/cache_v4_trees"))
    parser.add_argument("--aeon-src", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/aeon_src"))
    parser.add_argument("--case-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/v4/case_data"))
    parser.add_argument("--esmfold-cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esmfold_cache"))
    parser.add_argument("--r3-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked/hyphaeon_gen_v4_rung3_best.pt"))
    parser.add_argument("--r4-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked/hyphaeon_gen_v4_rung4_best.pt"))
    parser.add_argument("--clinvar", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/variant_summary.txt.gz"))
    parser.add_argument("--alphamissense", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/AlphaMissense_isoforms_aa_substitutions.tsv.gz"))
    parser.add_argument("--pg-ref", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/DMS_substitutions.csv"))
    parser.add_argument("--pg-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/proteingym"))
    parser.add_argument("--out-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_locked"))
    parser.add_argument("--part", choices=["all", "1", "2", "3", "4"], default="all")
    parser.add_argument("--n-denovo", type=int, default=8)
    parser.add_argument("--mh-sweeps", type=int, default=50)
    parser.add_argument("--skip-esmfold", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    if args.self_test:
        case_local = args.case_dir
        if not os.path.isdir(case_local):
            case_local = str(TOGA_ROOT.parent / "hyphaeon_gen_paper" / "data")
        aeon_local = args.aeon_src
        if not os.path.isdir(aeon_local):
            aeon_local = str(TOGA_ROOT.parent / "enterovirus_epistasis" / "assets" / "aeon_src")
        ef_cache_local = args.esmfold_cache_dir
        if not os.path.isdir(ef_cache_local):
            ef_cache_local = str(TOGA_ROOT.parent / "hyphaeon_gen_paper" / "data" / "esmfold_cache")
        run_local_self_test(Path(case_local), aeon_local, Path(ef_cache_local), device)
        return

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    r3_model, r4_head, cal, m_max = load_v4_models(args.r3_ckpt, args.r4_ckpt, args.aeon_src, device)

    p1_path = out_dir / "eval1_tpk1_foxp3.json"
    p2_path = out_dir / "eval2_test_corpus_and_sim.json"
    p3_path = out_dir / "eval3_clinvar_and_cpd.json"
    p4_path = out_dir / "eval4_proteingym.json"

    if args.part in ("all", "1"):
        if p1_path.exists() and not args.overwrite:
            print(f"[Part 1] SKIP existing {p1_path}", flush=True)
            res1 = json.loads(p1_path.read_text())
        else:
            res1 = evaluate_part1_tpk1_foxp3(
                Path(args.case_dir),
                Path(args.esm_k4_dir),
                Path(args.esmfold_cache_dir),
                r3_model,
                r4_head,
                cal,
                m_max,
                device,
                n_denovo=args.n_denovo,
                mh_sweeps_per_site=args.mh_sweeps,
                skip_esmfold=args.skip_esmfold,
            )
            write_json_atomic(res1, p1_path)
            print(f"SAVED {p1_path}", flush=True)
    else:
        res1 = json.loads(p1_path.read_text()) if p1_path.exists() else None

    if args.part in ("all", "2"):
        if p2_path.exists() and not args.overwrite:
            print(f"[Part 2] SKIP existing {p2_path}", flush=True)
            res2 = json.loads(p2_path.read_text())
        else:
            res2 = evaluate_part2_test_corpus_and_sim(
                Path(args.data_dir), Path(args.esm_k4_dir), Path(args.tree_cache_dir), r3_model, r4_head, cal, m_max, device
            )
            write_json_atomic(res2, p2_path)
            print(f"SAVED {p2_path}", flush=True)
    else:
        res2 = json.loads(p2_path.read_text()) if p2_path.exists() else None

    if args.part in ("all", "3"):
        if p3_path.exists() and not args.overwrite:
            print(f"[Part 3] SKIP existing {p3_path}", flush=True)
            res3 = json.loads(p3_path.read_text())
        else:
            res3 = evaluate_part3_clinvar_and_cpd(
                Path(args.data_dir), Path(args.esm_k4_dir), Path(args.clinvar), Path(args.alphamissense),
                r3_model, r4_head, cal, m_max, device,
            )
            write_json_atomic(res3, p3_path)
            print(f"SAVED {p3_path}", flush=True)
    else:
        res3 = json.loads(p3_path.read_text()) if p3_path.exists() else None

    if args.part in ("all", "4"):
        if p4_path.exists() and not args.overwrite:
            print(f"[Part 4] SKIP existing {p4_path}", flush=True)
            res4 = json.loads(p4_path.read_text())
        else:
            res4 = evaluate_part4_proteingym(
                Path(args.data_dir), Path(args.esm_k4_dir), Path(args.pg_ref), Path(args.pg_dir),
                r3_model, r4_head, cal, m_max, device,
            )
            write_json_atomic(res4, p4_path)
            print(f"SAVED {p4_path}", flush=True)
    else:
        res4 = json.loads(p4_path.read_text()) if p4_path.exists() else None

    if all(x is not None for x in (res1, res2, res3, res4)):
        master = {
            "total_eval_elapsed_sec": round(time.time() - t0, 1),
            "calib": cal,
            "tpk1": res1.get("tpk1"),
            "foxp3": res1.get("foxp3"),
            "denovo_equilibrium_foldability": res1.get("denovo_equilibrium_foldability"),
            "test_corpus_1129_felsenstein": res2.get("felsenstein_ladder"),
            "test_corpus_1129_rung4_lco_pi": res2.get("rung4_leave_clade_out_path_integral"),
            "sim_30genes": res2.get("simulations_and_coevolution_30genes"),
            "clinvar_pure_delta_E": res3.get("clinvar_pure_delta_E"),
            "cpd_epistatic_rescue": res3.get("cpd_epistatic_rescue"),
            "proteingym_overall": res4.get("overall"),
            "proteingym_unseen_val_test": res4.get("unseen_val_test"),
            "proteingym_unseen_test_lt30pct": res4.get("unseen_test_lt30pct"),
        }
        m_path = out_dir / "v4_locked_master_summary.json"
        write_json_atomic(master, m_path)
        print(f"\nALL 4 STAGE-4 BENCHMARKS COMPLETE! Saved master summary to {m_path}", flush=True)


if __name__ == "__main__":
    main()
