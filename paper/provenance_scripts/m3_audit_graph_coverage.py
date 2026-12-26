#!/usr/bin/env python3
r"""Zero-Retraining Empirical Graph-Coverage & 3D-Contact-Injection Audit for Rung 4 Sparse-J.

Audits the Rung 4 Sparse-J candidate contact graph E (|i-j|<=2 + top-6 ESM-2 + top-4 whitened APC co-evo z>=2.0):

Check 1 — Structural Contact Recall & Outside-E Residual Co-Substitution Audit:
  - Across the exact 30 unseen <30%-ID test proteins from eval_30gene_esmfold.json (reporting both the
    17 natively folded WT pLDDT >= 75 proteins/domains and all 30 genes) plus TPK1 and FOXP3:
    1) Exact long-range (|i-j| >= 5) 3D contact recall from cached float32 ESMFold WT PDBs across
       C-alpha (<6 A, <8 A, <10 A), C-beta (<8 A, CA for GLY), and all-heavy-atom (<5 A, <8 A)
       captured by:
         (a) tight (3, 2, z>=2.5),
         (b) default Sparse-J (6, 4, z>=2.0) [plus active ||J||_F > 0 subset],
         (c) wide cached graph (16, 8, z>=1.5) [plus local<=2 + (16,8,z>=1.5) ablation].
    2) Exhaustive (\binom{L}{2}, |i-j| >= 5) disjoint sister-species cherry (X, Y) nonsynonymous AA
       co-substitution audit (X_i != Y_i and X_j != Y_j, both non-gapped), computing p_both,
       p_indep = E[p_i * p_j], excess ratio p_both / p_indep, raw excess events (obs_both - exp_both),
       and cherry-branch-heterogeneity-adjusted (Rasch/IPF) excess events partitioned across:
         Bucket 1: Inside default E (6, 4, z>=2.0),
         Bucket 2: Wide-only tail ((16, 8, z>=1.5) \ (6, 4, z>=2.0)),
         Bucket 3: Outside wide graph (all remaining \binom{L}{2} long-range pairs).
    3) Exact partition of all long-range tree-whitened APC pairs with z >= 3.0 and z >= 4.0
       (MSA phylo_z, HyphAeon aeon_z, and max(aeon_z, phylo_z)) across the 3 buckets.

Check 2 — Zero-Retraining Graph-Width Sweep & 100% <8 A 3D Contact Injection Check:
  - Using frozen hyphaeon_gen_v4_rung4_sparsej_best.pt (zero retraining!), evaluates TPK1, FOXP3,
    and the 17 natively folded (WT pLDDT >= 75) unseen <30%-ID test proteins across:
      1) tight (3, 2, z>=2.5)
      2) default Sparse-J (6, 4, z>=2.0)
      3) wide cache (16, 8, z>=1.5) [and wide_lr_only (local<=2 + 16, 8, z>=1.5)]
      4) default Sparse-J + 100% of true WT <8 A long-range C-alpha contacts injected
         (evaluated under both authentic WT PDB contact proxy exp(-max(0, d_ca - 6.0)/2.0) and
          exact K=4 float32 ESM-2 alignment C_bar[i,j] for any <8 A contact outside the (16,8) cache,
          with bit-exact local=0, log(1+sep), z_aeon/5, z_phylo/5, and 0.5*(mean_sigma_i + mean_sigma_j)).
  - Records candidate edges/site, active edges/site (||J||_F > 0), ReLU pruning fraction, mean rho_i
    on coupled sites, and exact 61-state Hobolth-Stone path-integral Delta LogL over Rung 3
    (n_bridges = 64) and mean ESS on both disjoint phylogenetic sister cherries and the locked
    16 distance-stratified cherries.
  - Evaluates all 480 mammalian pathogenic CPDs (and the 28 unseen <30%-ID test CPDs) across
    tight (3,2), default (6,4), and wide (16,8) candidate graphs under the identical frozen weights.
"""

import argparse
import gc
import gzip
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import esm
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
for _cand in (
    THIS_DIR.parent / "v4",
    THIS_DIR.parent / "scripts",
    THIS_DIR.parent.parent / "v4",
    THIS_DIR.parent.parent / "scripts",
    THIS_DIR.parent,
    THIS_DIR.parent.parent,
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from m3_eval_mg94_test1_physics_sim import parse_simple_newick  # noqa: E402
from m3_eval_rung4_second_order import extract_disjoint_cherries, summarize_delta_array  # noqa: E402
from m3_eval_sparsej_all import load_sparsej_models  # noqa: E402
from m3_step1b_coevo_edges import (  # noqa: E402
    apc_correct_torch,
    phylo_coevo_matrix,
    whiten_mat,
    zscore_long_range,
)
from m3_v4_eval_all import (  # noqa: E402
    AA3_TO_1,
    P_MISSENSE_RE,
    _hobolth_stone_site_cache,
    codons_to_aa_str,
    fold_sequences_esmfold_float32,
    seq_sha16,
    write_json_atomic,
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
    load_pretrained_aeon,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    select_k_dispersed_medoids,
    tighten_candidate_graph,
)
from v4_primitives import compute_site_acl_tree_weights  # noqa: E402


# ---------------------------------------------------------------------------
# All-Atom / CA / CB PDB Parser & Pairwise 3D Distance Matrices
# ---------------------------------------------------------------------------
def parse_pdb_all_atoms_and_plddt(pdb_text: str) -> dict:
    """Parse CA [L,3], CB [L,3] (CA fallback for GLY), heavy atoms per residue, AA sequence, and pLDDT [L]."""
    residues: Dict[Tuple[str, int], dict] = {}
    order: List[Tuple[str, int]] = []

    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        alt_loc = line[16] if len(line) > 16 else " "
        if alt_loc not in (" ", "A"):
            continue
        atom_name = line[12:16].strip()
        res_name = line[17:20].strip()
        chain = line[21] if len(line) > 21 else "A"
        resseq = int(line[22:26].strip())
        elem = line[76:78].strip() if len(line) >= 78 else ""
        if elem == "H" or atom_name.startswith("H"):
            continue

        xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        bfac = float(line[60:66])
        key = (chain, resseq)
        if key not in residues:
            residues[key] = {
                "res_name": res_name,
                "ca": None,
                "cb": None,
                "bfac_ca": None,
                "heavy": [],
            }
            order.append(key)
        residues[key]["heavy"].append(xyz)
        if atom_name == "CA":
            residues[key]["ca"] = xyz
            residues[key]["bfac_ca"] = bfac
        elif atom_name == "CB":
            residues[key]["cb"] = xyz

    if not order:
        raise ValueError("Parsed 0 residues from PDB")

    L = len(order)
    ca_arr = np.zeros((L, 3), dtype=np.float64)
    cb_arr = np.zeros((L, 3), dtype=np.float64)
    bf_arr = np.zeros(L, dtype=np.float64)
    heavy_list: List[np.ndarray] = []
    aa_chars: List[str] = []
    n_cb_present = 0

    for idx, key in enumerate(order):
        r = residues[key]
        if r["ca"] is None:
            raise ValueError(f"Missing CA atom at residue {key}")
        ca_arr[idx] = r["ca"]
        if r["cb"] is not None:
            cb_arr[idx] = r["cb"]
            n_cb_present += 1
        else:
            cb_arr[idx] = r["ca"]  # Standard GLY CB -> CA fallback
        bf_arr[idx] = float(r["bfac_ca"])
        heavy_list.append(np.asarray(r["heavy"], dtype=np.float64))
        aa1 = AA3_TO_1.get(r["res_name"].capitalize(), "X")
        aa_chars.append(aa1)

    if float(np.max(bf_arr)) <= 1.05:
        bf_arr = bf_arr * 100.0

    # Pairwise C-alpha and C-beta distance matrices [L, L]
    d_ca = np.linalg.norm(ca_arr[:, None, :] - ca_arr[None, :, :], axis=-1)
    d_cb = np.linalg.norm(cb_arr[:, None, :] - cb_arr[None, :, :], axis=-1)

    # Exact all-heavy-atom minimum inter-residue distance matrix [L, L]
    # Pack heavy atoms into [L, M_max, 3] padded with +1e6 so vectorized broadcasting takes <5ms for L=571
    m_max_atoms = max(h.shape[0] for h in heavy_list)
    h_pad = np.full((L, m_max_atoms, 3), 1e6, dtype=np.float32)
    h_valid = np.zeros((L, m_max_atoms), dtype=bool)
    for i, h in enumerate(heavy_list):
        m = h.shape[0]
        h_pad[i, :m, :] = h.astype(np.float32)
        h_valid[i, :m] = True

    d_heavy = np.full((L, L), np.inf, dtype=np.float64)
    chunk = 64
    for i0 in range(0, L, chunk):
        i1 = min(L, i0 + chunk)
        # [chunk, 1, M, 1, 3] - [1, L, 1, M, 3] -> [chunk, L, M, M]
        diff = h_pad[i0:i1, None, :, None, :] - h_pad[None, :, None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        vmask = h_valid[i0:i1, None, :, None] & h_valid[None, :, None, :]
        dist2 = np.where(vmask, dist2, np.inf)
        d_heavy[i0:i1, :] = np.sqrt(np.min(dist2, axis=(2, 3)).astype(np.float64))
    np.fill_diagonal(d_heavy, 0.0)

    return {
        "L_pdb": L,
        "seq": "".join(aa_chars),
        "ca": ca_arr,
        "cb": cb_arr,
        "plddt": bf_arr,
        "mean_plddt": float(np.mean(bf_arr)),
        "n_cb_explicit": n_cb_present,
        "d_ca": d_ca,
        "d_cb": d_cb,
        "d_heavy": d_heavy,
    }


def extract_undirected_pair_set(edge_src: np.ndarray, edge_dst: np.ndarray) -> Set[Tuple[int, int]]:
    es = np.asarray(edge_src, dtype=np.int64)
    ed = np.asarray(edge_dst, dtype=np.int64)
    mask = es < ed
    return set(zip(es[mask].tolist(), ed[mask].tolist()))


def extract_undirected_edge_dict(
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_feat: np.ndarray,
) -> Dict[Tuple[int, int], np.ndarray]:
    es = np.asarray(edge_src, dtype=np.int64)
    ed = np.asarray(edge_dst, dtype=np.int64)
    ef = np.asarray(edge_feat, dtype=np.float32)
    out: Dict[Tuple[int, int], np.ndarray] = {}
    for a, b, f in zip(es.tolist(), ed.tolist(), ef):
        if a < b:
            out[(int(a), int(b))] = f.copy()
    return out


def pack_bidirectional_edges(pair_to_feat: Dict[Tuple[int, int], np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not pair_to_feat:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros((0, 6), dtype=np.float32),
        )
    pairs_sorted = sorted(pair_to_feat.keys())
    n_u = len(pairs_sorted)
    n_dir = 2 * n_u
    new_src = np.empty(n_dir, dtype=np.int32)
    new_dst = np.empty(n_dir, dtype=np.int32)
    new_rev = np.empty(n_dir, dtype=np.int32)
    new_feat = np.empty((n_dir, 6), dtype=np.float32)

    ka = np.array([p[0] for p in pairs_sorted], dtype=np.int32)
    kb = np.array([p[1] for p in pairs_sorted], dtype=np.int32)
    kf = np.stack([pair_to_feat[p].astype(np.float32) for p in pairs_sorted], axis=0)

    new_src[0::2] = ka
    new_src[1::2] = kb
    new_dst[0::2] = kb
    new_dst[1::2] = ka
    new_rev[0::2] = np.arange(1, n_dir, 2, dtype=np.int32)
    new_rev[1::2] = np.arange(0, n_dir, 2, dtype=np.int32)
    new_feat[0::2] = kf
    new_feat[1::2] = kf
    return new_src, new_dst, new_rev, new_feat


# ---------------------------------------------------------------------------
# Authentic Full-Matrix Edge-Feature Primitives (s_aeon_z, s_phylo_z, K=4 C_bar)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_exact_aeon_and_phylo_z(
    aeon_raw,
    aeon_hooks: list,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    mds_coords: np.ndarray,
    core_pos: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reproduce exact LxL tree-whitened APC z-score matrices (s_aeon_z, s_phylo_z) from m3_step1b_coevo_edges.py."""
    L, N = enc_aas.shape
    cpos_i64 = core_pos.astype(np.int64)
    w_np = whiten_mat(dist_mat)
    s_phylo_apc = phylo_coevo_matrix(enc_aas.astype(np.int64), w_np)
    s_phylo_z = zscore_long_range(s_phylo_apc, cpos_i64)

    aeon_hooks.clear()
    ec = torch.from_numpy(enc_codons.astype(np.int64)).unsqueeze(-1).to(device)
    ea = torch.from_numpy(enc_aas.astype(np.int64)).unsqueeze(-1).to(device)
    dm = torch.from_numpy(dist_mat.astype(np.float32)).to(device).unsqueeze(0).repeat(L, 1, 1)
    mc = torch.from_numpy(mds_coords.astype(np.float32)).to(device).unsqueeze(0).repeat(L, 1, 1)
    pad = torch.zeros((L, N), dtype=torch.bool, device=device)
    aeon_raw(ec, ea, dist_matrix=dm, mds_coords=mc, padding_mask=pad, return_hidden=True, max_memory_mb=16384)
    last_nodes = aeon_hooks[0] if len(aeon_hooks) == 1 else torch.cat(aeon_hooks, dim=0)
    aeon_hooks.clear()

    h_aa = last_nodes[:, 1:, 192:].float()
    h_aa = h_aa - h_aa.mean(dim=1, keepdim=True)
    w_t = torch.from_numpy(w_np).to(device)
    hw = torch.einsum("tu,luc->ltc", w_t, h_aa)
    nrm = torch.linalg.norm(hw.reshape(L, -1), dim=1, keepdim=True).unsqueeze(-1)
    hw_n = hw / torch.clamp(nrm, min=1e-6)
    ma = torch.einsum("ltc,luc->ltu", hw_n, hw_n).reshape(L, N * N)
    s_ae = torch.sqrt(torch.clamp(ma @ ma.T, min=0.0) + 1e-12)
    s_aeon_apc = apc_correct_torch(s_ae).cpu().numpy()
    s_aeon_z = zscore_long_range(s_aeon_apc, cpos_i64)

    del ec, ea, dm, mc, pad, last_nodes, h_aa, w_t, hw, nrm, hw_n, ma, s_ae
    return s_aeon_z.astype(np.float32), s_phylo_z.astype(np.float32)


@torch.no_grad()
def compute_exact_k4_cbar(
    esm_model,
    batch_converter,
    gid: str,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    device: torch.device,
    k_medoids: int = 4,
) -> np.ndarray:
    """Reproduce exact LxL float32 K=4 ACL-weighted ESM-2 (650M) contact map C_bar from m3_v4_step1_k4_esm2.py."""
    L, _ = enc_aas.shape
    chosen = select_k_dispersed_medoids(dist_mat.astype(np.float64), enc_codons.astype(np.int64), k=k_medoids)
    K = len(chosen)

    seqs: List[str] = []
    valid_cols_per_k: List[np.ndarray] = []
    for t_idx in chosen:
        col_aa = enc_aas[:, t_idx]
        v_idx = np.nonzero(col_aa < 20)[0]
        valid_cols_per_k.append(v_idx)
        seqs.append("".join(AA_ORDER[int(a)] for a in col_aa[v_idx]))

    dist_sub = dist_mat[np.ix_(chosen, chosen)].astype(np.float64)
    cod_sub = enc_codons[:, chosen].astype(np.int64)
    v_med = compute_site_acl_tree_weights(
        dist_sub, np.ones((1, K), dtype=bool), eps_rel=0.02, enc_codons=cod_sub
    )[0]

    C_sum = np.zeros((L, L), dtype=np.float64)
    W_pair = np.zeros((L, L), dtype=np.float64)
    with torch.inference_mode():
        for k_i, seq in enumerate(seqs):
            v_idx = valid_cols_per_k[k_i]
            Lk = len(seq)
            if Lk == 0:
                continue
            _, _, toks = batch_converter([(f"{gid}_m{k_i}", seq)])
            toks_dev = toks.to(device)
            out_un = esm_model(toks_dev, repr_layers=[], return_contacts=True)
            c_sub = out_un["contacts"][0, :Lk, :Lk].float().cpu().numpy()
            c_sub = 0.5 * (c_sub + c_sub.T)
            np.fill_diagonal(c_sub, 0.0)
            wk = float(v_med[k_i])
            if wk > 0.0:
                C_sum[np.ix_(v_idx, v_idx)] += wk * c_sub.astype(np.float64)
                W_pair[np.ix_(v_idx, v_idx)] += wk
            del out_un, toks_dev

    C_bar = np.where(W_pair > 1e-12, C_sum / np.maximum(W_pair, 1e-12), 0.0).astype(np.float32)
    C_bar = 0.5 * (C_bar + C_bar.T)
    np.fill_diagonal(C_bar, 0.0)
    return C_bar


# ---------------------------------------------------------------------------
# Fast Modular Rung 3 Encoding + Multi-Graph Rung 4 Sparse-J Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_gene_rung3_context(
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    f_esm: np.ndarray,
    sigma_esm: np.ndarray,
    r3_model: HyphAeonGenV4Rung3,
    cal: dict,
    device: torch.device,
) -> dict:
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
    pi_site_t = compute_equilibrium_aa_marginal_torch(
        enc["w_site"], torch.from_numpy(pi_cf.astype(np.float32)).to(device), r3_model.codon_to_aa
    )

    return {
        "L_core": L,
        "cod": cod,
        "aas": aas,
        "dmat": dmat,
        "pi_cf": pi_cf,
        "Q_syn": Q_syn,
        "Q_nsyn": Q_nsyn,
        "site_feat_t": enc["site_feat"].detach(),
        "pi_site_t": pi_site_t.detach(),
        "w_site_t": enc["w_site"].detach(),
        "w_r3": enc["w_site"].cpu().numpy().astype(np.float64),
        "alpha_r3": enc["alpha_site"].cpu().numpy().astype(np.float64),
        "omega_r3": enc["omega_e"].cpu().numpy().astype(np.float64),
        "pi_site_np": pi_site_t.cpu().numpy().astype(np.float64),
        "sigma_esm": sigma_esm.astype(np.float64),
    }


@torch.no_grad()
def eval_r4_head_on_graph(
    r3_ctx: dict,
    r4_head: SparseJRung4Head,
    es_p: np.ndarray,
    ed_p: np.ndarray,
    er_p: np.ndarray,
    ef_p: np.ndarray,
    device: torch.device,
) -> dict:
    """Evaluate frozen SparseJRung4Head on any candidate bidirectional graph (es_p, ed_p, er_p, ef_p)."""
    L = int(r3_ctx["L_core"])
    w_r3 = r3_ctx["w_r3"]

    src_t = torch.from_numpy(es_p.astype(np.int64)).to(device)
    dst_t = torch.from_numpy(ed_p.astype(np.int64)).to(device)
    ef_t = torch.from_numpy(ef_p.astype(np.float32)).to(device)

    hout = r4_head(r3_ctx["site_feat_t"], src_t, dst_t, ef_t, pi_site=r3_ctx["pi_site_t"], w_site=r3_ctx["w_site_t"])
    alpha_e = hout["alpha_e"].cpu().numpy().astype(np.float64)
    u_fac = hout["u_fac"].cpu().numpy().astype(np.float64)
    rho_i = hout["rho_i"].cpu().numpy().astype(np.float64)
    deg_act = hout["deg_active_i"].cpu().numpy().astype(np.float64)

    w_r4_unary = rho_i[:, None] * w_r3

    nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
    active_pairs: Set[Tuple[int, int]] = set()
    j_fros_all: List[float] = []
    j_fros_act: List[float] = []
    max_sym_err = 0.0
    n_cand_u = len(es_p) // 2
    n_active_u = 0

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
            n_active_u += 1
            j_fros_act.append(fro)
            nbrs[a].append((b, J_sym))
            nbrs[b].append((a, J_sym.T))
            u_pair = (a, b) if a < b else (b, a)
            active_pairs.add(u_pair)

    return {
        "L_core": L,
        "rho_i": rho_i,
        "deg_act": deg_act,
        "w_r4_unary": w_r4_unary,
        "nbrs": nbrs,
        "active_pairs": active_pairs,
        "n_cand_undir": n_cand_u,
        "n_active_undir": n_active_u,
        "cand_undir_per_site": n_cand_u / float(max(L, 1)),
        "active_undir_per_site": n_active_u / float(max(L, 1)),
        "relu_pruned_frac": 1.0 - (n_active_u / float(max(n_cand_u, 1))) if n_cand_u > 0 else 0.0,
        "mean_J_fro_cand": float(np.mean(j_fros_all)) if j_fros_all else 0.0,
        "mean_J_fro_active": float(np.mean(j_fros_act)) if j_fros_act else 0.0,
        "mean_rho_all": float(np.mean(rho_i)),
        "mean_rho_coupled": float(np.mean(rho_i[deg_act > 0])) if np.any(deg_act > 0) else 1.0,
        "n_coupled_sites": int(np.sum(deg_act > 0)),
        "max_sym_err": max_sym_err,
    }


# ---------------------------------------------------------------------------
# Pre-Sampled Common-Random-Number Exact 61-State Hobolth-Stone Bridges
# ---------------------------------------------------------------------------
def build_stratified_16_cherries(dist_mat: np.ndarray, c_tree: float) -> List[Tuple[float, int, int]]:
    """Exact 16 distance-stratified cherries matching _eval_hobolth_stone_sparsej_cherries in m3_eval_sparsej_all.py."""
    N = dist_mat.shape[0]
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
    return cherries


def build_disjoint_sister_cherries(
    enc_newick: str,
    enc_taxa: List[str],
    dist_mat: np.ndarray,
    c_tree: float,
) -> List[Tuple[float, int, int]]:
    """True phylogenetic disjoint sister-species cherries (X, Y) directly from the Newick tree."""
    root = parse_simple_newick(enc_newick)
    t2i = {t: idx for idx, t in enumerate(enc_taxa)}
    pairs = extract_disjoint_cherries(root, t2i)
    out = []
    for ti, tj in pairs:
        out.append((float(c_tree * max(float(dist_mat[ti, tj]), 1e-5)), int(ti), int(tj)))
    return out


def _log_phi_cap_scalar(d: float, inv_m_max: float) -> float:
    """Bit-exact float64 scalar log_phi_cap avoiding NumPy small-array allocation overhead."""
    u = 0.5 * abs(d)
    if u < 1e-4:
        a_val = math.exp(-u) * (1.0 + (u * u) / 6.0 + (u ** 4) / 120.0)
    else:
        a_val = -math.expm1(-2.0 * u) / (2.0 * u)
    em1 = -math.expm1(-u)
    b_val = (em1 * em1) * inv_m_max
    return (d if d < 0.0 else 0.0) - 0.5 * math.log(a_val * a_val + b_val * b_val)


def presample_hobolth_stone_r3_bridges(
    r3_ctx: dict,
    cherries: List[Tuple[float, int, int]],
    m_max: float,
    n_bridges: int = 64,
    seed: int = 2027,
    exact_legacy_rng: bool = False,
) -> dict:
    """Sample exact 61-state MultiHit Rung-3 Hobolth-Stone continuous-time bridges ONCE per gene/cherry-set."""
    cod = r3_ctx["cod"]
    w0 = r3_ctx["w_r3"]
    a0 = r3_ctx["alpha_r3"]
    o0 = r3_ctx["omega_r3"]
    Q_syn = r3_ctx["Q_syn"]
    Q_nsyn = r3_ctx["Q_nsyn"]

    w_c = w0[:, CODON_TO_AA_NP]
    pi_b = r3_ctx["pi_cf"][None, :] * np.exp(w_c - np.max(w_c, axis=-1, keepdims=True))
    pi_b /= pi_b.sum(axis=-1, keepdims=True)
    delta_c = w_c[:, None, :] - w_c[:, :, None]
    Q0_b = a0[:, None, None] * (
        Q_syn[None, :, :] + o0[:, None, None] * Q_nsyn[None, :, :] * phi_cap_np(delta_c, m_max=m_max)
    )
    idx61 = np.arange(61)
    Q0_b[:, idx61, idx61] = -Q0_b.sum(axis=-1)
    sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
    isq_pi = 1.0 / sq_pi
    sym_term = sq_pi[:, :, None] * Q0_b * isq_pi[:, None, :]
    S0_b = 0.5 * (sym_term + sym_term.transpose(0, 2, 1))
    evals0_b, evecs0_b = np.linalg.eigh(S0_b)
    evals0_b = np.minimum(evals0_b, 0.0)

    rng_hs = np.random.default_rng(seed)
    ll_r3_cond = 0.0
    ll_r3_stat = 0.0
    n_pairs_obs = 0
    cherry_bundles = []

    for T, ti, tj in cherries:
        cx_all = cod[:, ti]
        cy_all = cod[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = len(valid)
        if Lv == 0:
            continue
        n_pairs_obs += Lv
        cx_v = cx_all[valid].astype(np.int64)
        cy_v = cy_all[valid].astype(np.int64)
        ll_r3_stat += float(np.sum(np.log(np.maximum(pi_b[valid, cx_v], 1e-300))))

        exp_tlam = np.exp(T * evals0_b[valid])
        u_cx = evecs0_b[valid, cx_v, :]
        u_cy = evecs0_b[valid, cy_v, :]
        p_ab_vec = isq_pi[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq_pi[valid, cy_v]
        caches = [
            _hobolth_stone_site_cache(Q0_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi]))
            for vi in range(Lv)
        ]
        ll_r3_cond += sum(c["log_p_ab"] for c in caches)

        if exact_legacy_rng:
            bridges_jmps = []
            for _ in range(n_bridges):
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
                bridges_jmps.append(jmps)
        else:
            bridges_jmps = [[] for _ in range(n_bridges)]
            for vi, ca in enumerate(caches):
                cdf_pn = np.cumsum(ca["pn"])
                cdf_pn[-1] = 1.0
                ns_drawn = ca["ns"][np.searchsorted(cdf_pn, rng_hs.random(n_bridges))]
                nz_ms = np.nonzero(ns_drawn > 0)[0]
                if nz_ms.size == 0:
                    continue
                R_mat = ca["R"]
                u_vecs = ca["u_vecs"]
                cx_i = ca["cx"]
                cy_i = ca["cy"]
                for m_i in nz_ms.tolist():
                    n = int(ns_drawn[m_i])
                    ts = np.sort(rng_hs.uniform(0.0, T, size=n))
                    c_prev = cx_i
                    b_jmps = bridges_jmps[m_i]
                    for sm in range(1, n):
                        wv = R_mat[c_prev, :] * u_vecs[n - sm]
                        ws = float(wv.sum())
                        if ws <= 0.0:
                            wv = R_mat[c_prev, :]
                            ws = float(wv.sum())
                        c_nxt = min(int(np.searchsorted(np.cumsum(wv), rng_hs.random() * ws)), 60)
                        if c_nxt != c_prev:
                            b_jmps.append((float(ts[sm - 1]), vi, c_prev, c_nxt))
                        c_prev = c_nxt
                    if cy_i != c_prev:
                        b_jmps.append((float(ts[n - 1]), vi, c_prev, cy_i))
            for b_jmps in bridges_jmps:
                b_jmps.sort(key=lambda z: z[0])

        cherry_bundles.append({
            "T": T,
            "ti": ti,
            "tj": tj,
            "valid": valid,
            "cx_v": cx_v,
            "cy_v": cy_v,
            "bridges_jmps": bridges_jmps,
        })

    return {
        "n_bridges": n_bridges,
        "n_cherries": len(cherry_bundles),
        "n_cherry_codon_obs": n_pairs_obs,
        "ll_r3_cond": ll_r3_cond,
        "ll_r3_stat": ll_r3_stat,
        "cherry_bundles": cherry_bundles,
        "q_nsyn_aa": r3_ctx["Q_nsyn"] @ CODON_TO_AA_ONEHOT,
    }


def eval_hobolth_stone_on_presampled_bridges(
    r3_ctx: dict,
    r4_out: dict,
    hs_bundle: dict,
    m_max: float,
    verify_naive_first_cherry: bool = False,
) -> dict:
    """Exact vectorized O(1+deg) incremental continuous-time survival integration on 61-state Hobolth-Stone bridges."""
    w0 = r3_ctx["w_r3"]
    w_att = r4_out["w_r4_unary"]
    ao_all = r3_ctx["alpha_r3"] * r3_ctx["omega_r3"]
    nbrs = r4_out["nbrs"]
    q_nsyn_aa = hs_bundle["q_nsyn_aa"]
    n_bridges = hs_bundle["n_bridges"]
    inv_m_max = 1.0 / float(m_max)

    delta_pi_tot = 0.0
    ess_list = []
    max_naive_parity_err = 0.0

    for c_idx, cb in enumerate(hs_bundle["cherry_bundles"]):
        T = cb["T"]
        valid = cb["valid"]
        Lv = len(valid)
        cx_v = cb["cx_v"]
        g2v = {int(g): v for v, g in enumerate(valid.tolist())}

        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        nb_idx_list: List[np.ndarray] = []
        upd_idx_list: List[np.ndarray] = []
        J_stack_list: List[Optional[np.ndarray]] = []
        for vi in range(Lv):
            if nbr_v[vi]:
                nbs_arr = np.array([nb for nb, _ in nbr_v[vi]], dtype=np.int64)
                nb_idx_list.append(nbs_arr)
                upd_idx_list.append(np.concatenate(([vi], nbs_arr)))
                J_stack_list.append(np.stack([Jm for _, Jm in nbr_v[vi]], axis=0))
            else:
                nb_idx_list.append(np.empty(0, dtype=np.int64))
                upd_idx_list.append(np.array([vi], dtype=np.int64))
                J_stack_list.append(None)

        w0_v = w0[valid]
        watt_v = w_att[valid]
        ao_v = ao_all[valid]

        dw0_mat = w0_v[:, None, :] - w0_v[:, :, None]
        phi_dw0_table = phi_cap_np(dw0_mat, m_max=m_max)
        log_phi_dw0_table = log_phi_cap_np(dw0_mat, m_max=m_max)

        lws = np.zeros(n_bridges, dtype=np.float64)

        for m, jmps in enumerate(cb["bridges_jmps"]):
            c_cur = cx_v.copy()
            aa_cur = CODON_TO_AA_NP[c_cur].copy()

            w_loc = watt_v.copy()
            for ii in range(Lv):
                jst_i = J_stack_list[ii]
                if jst_i is not None:
                    nbs_i = nb_idx_list[ii]
                    w_loc[ii] += np.sum(jst_i[np.arange(nbs_i.size), :, aa_cur[nbs_i]], axis=0)

            de_init = w_loc - w_loc[np.arange(Lv), aa_cur][:, None]
            pdiff_cur = phi_cap_np(de_init, m_max=m_max) - phi_dw0_table[np.arange(Lv), aa_cur, :]
            site_dlam = ao_v * np.sum(q_nsyn_aa[c_cur] * pdiff_cur, axis=-1)
            dlam = float(np.sum(site_dlam))

            lw = 0.0
            t_prev = 0.0
            for tc, si, co, cn in jmps:
                if tc > t_prev:
                    lw -= (tc - t_prev) * dlam
                t_prev = tc
                ao = int(CODON_TO_AA_NP[co])
                an = int(CODON_TO_AA_NP[cn])
                c_cur[si] = cn

                if ao == an:
                    # Synonymous jump: w_loc, aa_cur, and pdiff_cur unchanged everywhere!
                    new_r_si = float(ao_v[si] * np.dot(q_nsyn_aa[cn], pdiff_cur[si]))
                    dlam += new_r_si - float(site_dlam[si])
                    site_dlam[si] = new_r_si
                else:
                    de_j = float(w_loc[si, an] - w_loc[si, ao])
                    lw += _log_phi_cap_scalar(de_j, inv_m_max) - float(log_phi_dw0_table[si, ao, an])
                    aa_cur[si] = an

                    jst = J_stack_list[si]
                    if jst is not None:
                        w_loc[nb_idx_list[si]] += jst[:, an, :] - jst[:, ao, :]

                    upd = upd_idx_list[si]
                    a_u = aa_cur[upd]
                    de_u = w_loc[upd] - w_loc[upd, a_u][:, None]
                    pdiff_u = phi_cap_np(de_u, m_max=m_max) - phi_dw0_table[upd, a_u, :]
                    pdiff_cur[upd] = pdiff_u
                    new_r = ao_v[upd] * np.sum(q_nsyn_aa[c_cur[upd]] * pdiff_u, axis=-1)
                    dlam += float(np.sum(new_r - site_dlam[upd]))
                    site_dlam[upd] = new_r

            if T > t_prev:
                lw -= (T - t_prev) * dlam
            lws[m] = lw

            # Optional Gate-2 float64 parity verification against full O(|E|) recomputation on first cherry & first 4 bridges
            if verify_naive_first_cherry and c_idx == 0 and m < 4:
                c_chk = cx_v.copy()
                aa_chk = CODON_TO_AA_NP[c_chk].copy()

                def _naive_dlam(cc, aac):
                    wl = watt_v.copy()
                    for i2 in range(Lv):
                        for j2, J2 in nbr_v[i2]:
                            wl[i2] += J2[:, int(aac[j2])]
                    de2 = wl - wl[np.arange(Lv), aac][:, None]
                    dw2 = w0_v - w0_v[np.arange(Lv), aac][:, None]
                    dl2 = float(
                        np.sum(
                            ao_v * np.sum(q_nsyn_aa[cc] * (phi_cap_np(de2, m_max=m_max) - phi_cap_np(dw2, m_max=m_max)), axis=-1)
                        )
                    )
                    return wl, dl2

                wl_n, dl_n = _naive_dlam(c_chk, aa_chk)
                lw_n, tp_n = 0.0, 0.0
                for tc, si, co, cn in jmps:
                    if tc > tp_n:
                        lw_n -= (tc - tp_n) * dl_n
                    tp_n = tc
                    ao, an = int(CODON_TO_AA_NP[co]), int(CODON_TO_AA_NP[cn])
                    c_chk[si] = cn
                    if ao != an:
                        lw_n += float(log_phi_cap_np(float(wl_n[si, an] - wl_n[si, ao]), m_max=m_max)) - float(
                            log_phi_cap_np(float(w0_v[si, an] - w0_v[si, ao]), m_max=m_max)
                        )
                        aa_chk[si] = an
                    wl_n, dl_n = _naive_dlam(c_chk, aa_chk)
                if T > tp_n:
                    lw_n -= (T - tp_n) * dl_n
                max_naive_parity_err = max(max_naive_parity_err, abs(lw - lw_n))

        d_est = float(scipy_logsumexp(lws) - math.log(n_bridges))
        delta_pi_tot += d_est
        wn = np.exp(lws - scipy_logsumexp(lws))
        ess_list.append(float(1.0 / np.sum(wn * wn)))

    n_obs = max(int(hs_bundle["n_cherry_codon_obs"]), 1)
    ll_r3_cond = float(hs_bundle["ll_r3_cond"])
    ll_r3_stat = float(hs_bundle["ll_r3_stat"])

    res = {
        "n_bridges": n_bridges,
        "n_cherries": hs_bundle["n_cherries"],
        "n_cherry_codon_obs": hs_bundle["n_cherry_codon_obs"],
        "r3_cherry_cond_ll_per_codon": ll_r3_cond / n_obs,
        "r3_cherry_joint_ll_per_codon": (ll_r3_stat + ll_r3_cond) / n_obs,
        "r4_hobolth_stone_delta_total_nats": delta_pi_tot,
        "r4_hobolth_stone_delta_per_codon": delta_pi_tot / n_obs,
        "r4_cherry_cond_ll_per_codon": (ll_r3_cond + delta_pi_tot) / n_obs,
        "r4_cherry_joint_ll_per_codon": (ll_r3_stat + ll_r3_cond + delta_pi_tot) / n_obs,
        "mean_ESS": float(np.mean(ess_list)) if ess_list else float(n_bridges),
        "median_ESS": float(np.median(ess_list)) if ess_list else float(n_bridges),
    }
    if verify_naive_first_cherry:
        res["max_incremental_vs_naive_err_nats"] = max_naive_parity_err
    return res


def fit_r3_1param_c_tree(r3_ctx: dict, m_max: float, device: torch.device) -> float:
    """Exact 1-parameter NJ Felsenstein c_r3 MLE matching m3_eval_sparsej_all.py Part 1 (TPK1 & FOXP3)."""
    cod = r3_ctx["cod"]
    dmat = r3_ctx["dmat"]
    L, N = cod.shape
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
    tspec = compile_level_tree(root_id, ch_map, N, n_nodes)
    c2a_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)
    leaf_all = build_leaf_liks(torch.from_numpy(cod), [np.ones(N, dtype=bool)], torch.float32, device)
    Qs_t = torch.from_numpy(r3_ctx["Q_syn"].astype(np.float32)).to(device)
    Qn_t = torch.from_numpy(r3_ctx["Q_nsyn"].astype(np.float32)).to(device)
    picf_t = torch.from_numpy(r3_ctx["pi_cf"].astype(np.float32)).to(device)
    w_t = torch.from_numpy(r3_ctx["w_r3"].astype(np.float32)).to(device)
    a_t = torch.from_numpy(r3_ctx["alpha_r3"].astype(np.float32)).to(device)
    o_t = torch.from_numpy(r3_ctx["omega_r3"].astype(np.float32)).to(device)

    def nll(lc: float) -> float:
        with torch.no_grad():
            ll = felsenstein_tree_lls_torch(
                Qs_t, Qn_t, picf_t, w_t, a_t, o_t, c2a_t, leaf_all, math.exp(float(lc)), tspec, m_max=m_max
            )[0].sum().item()
            return -float(ll)

    res = minimize_scalar(nll, bounds=(math.log(0.1), math.log(10.0)), method="bounded", options={"xatol": 1e-3})
    return math.exp(float(res.x))


# ---------------------------------------------------------------------------
# Check 1 Helpers: 3D Contact Recall, All-Pairs Cherry Co-Substitution, APC Z Tail
# ---------------------------------------------------------------------------
DIST_SPECS = [
    ("ca_lt_6A", "d_ca", 6.0),
    ("ca_lt_8A", "d_ca", 8.0),
    ("ca_lt_10A", "d_ca", 10.0),
    ("cb_lt_8A", "d_cb", 8.0),
    ("heavy_lt_5A", "d_heavy", 5.0),
    ("heavy_lt_8A", "d_heavy", 8.0),
]


def compute_gene_3d_contact_recall(
    pdb_info: dict,
    fold_start: int,
    fold_end: int,
    graph_pair_sets: Dict[str, Set[Tuple[int, int]]],
) -> dict:
    """Compute exact long-range (|i-j| >= 5) 3D contact recall and LR precision inside [fold_start, fold_end)."""
    Lf = int(fold_end - fold_start)
    assert pdb_info["L_pdb"] == Lf, f"PDB length {pdb_info['L_pdb']} != L_folded {Lf}"
    ri, rj = np.triu_indices(Lf, k=5)  # Exact |i - j| >= 5
    ai = ri + int(fold_start)
    aj = rj + int(fold_start)
    n_lr_window_pairs = int(ai.size)

    # Restrict each graph's long-range (|i-j|>=5) pairs to the folded window [fold_start, fold_end)
    lr_graph_in_win: Dict[str, Set[Tuple[int, int]]] = {}
    for gname, pset in graph_pair_sets.items():
        lr_graph_in_win[gname] = {
            (a, b) for (a, b) in pset
            if fold_start <= a < b < fold_end and (b - a) >= 5
        }

    out = {
        "L_folded": Lf,
        "fold_range": [int(fold_start), int(fold_end)],
        "n_lr_pairs_in_folded_window": n_lr_window_pairs,
        "mean_plddt": pdb_info["mean_plddt"],
        "n_cb_explicit": pdb_info["n_cb_explicit"],
        "graph_lr_edges_in_window": {gname: len(s) for gname, s in lr_graph_in_win.items()},
        "thresholds": {},
    }

    for tname, dkey, cutoff in DIST_SPECS:
        dmat_3d = pdb_info[dkey]
        is_c = dmat_3d[ri, rj] < float(cutoff)
        ci = ai[is_c].tolist()
        cj = aj[is_c].tolist()
        true_contacts = set(zip(ci, cj))
        n_true = len(true_contacts)
        t_entry = {"n_true_lr_contacts": n_true, "graphs": {}}
        for gname, gset in lr_graph_in_win.items():
            hits = len(true_contacts & gset)
            n_g = len(gset)
            t_entry["graphs"][gname] = {
                "hits": hits,
                "recall": float(hits / n_true) if n_true > 0 else None,
                "precision_lr": float(hits / n_g) if n_g > 0 else 0.0,
            }
        out["thresholds"][tname] = t_entry
    return out


def aggregate_3d_contact_recalls(gene_recalls: List[dict], graph_names: List[str]) -> dict:
    out = {
        "n_genes": len(gene_recalls),
        "total_L_folded": int(sum(g["L_folded"] for g in gene_recalls)),
        "mean_wt_plddt": float(np.mean([g["mean_plddt"] for g in gene_recalls])) if gene_recalls else 0.0,
        "thresholds": {},
    }
    for tname, _, _ in DIST_SPECS:
        tot_true = sum(g["thresholds"][tname]["n_true_lr_contacts"] for g in gene_recalls)
        g_agg = {}
        for gname in graph_names:
            tot_hits = sum(g["thresholds"][tname]["graphs"][gname]["hits"] for g in gene_recalls)
            tot_gedges = sum(g["graph_lr_edges_in_window"][gname] for g in gene_recalls)
            per_g_rec = [
                g["thresholds"][tname]["graphs"][gname]["recall"]
                for g in gene_recalls
                if g["thresholds"][tname]["graphs"][gname]["recall"] is not None
            ]
            per_g_prec = [g["thresholds"][tname]["graphs"][gname]["precision_lr"] for g in gene_recalls]
            g_agg[gname] = {
                "total_hits": int(tot_hits),
                "total_true_contacts": int(tot_true),
                "total_graph_lr_edges_in_window": int(tot_gedges),
                "pooled_recall": float(tot_hits / tot_true) if tot_true > 0 else None,
                "pooled_precision_lr": float(tot_hits / tot_gedges) if tot_gedges > 0 else 0.0,
                "macro_mean_recall": float(np.mean(per_g_rec)) if per_g_rec else None,
                "macro_median_recall": float(np.median(per_g_rec)) if per_g_rec else None,
                "macro_std_recall": float(np.std(per_g_rec)) if per_g_rec else None,
                "macro_mean_precision_lr": float(np.mean(per_g_prec)) if per_g_prec else 0.0,
            }
        out["thresholds"][tname] = {
            "total_true_lr_contacts": int(tot_true),
            "graphs": g_agg,
        }
    return out


def fit_site_cherry_ipf_null(S: np.ndarray, V: np.ndarray, n_iters: int = 80) -> np.ndarray:
    """Fit exact site x cherry independent marginal probabilities P_hat [L, K] on valid entries V [L, K]
    such that row sums match each site's exact substitution count and column sums match each cherry's
    exact branch substitution count (controlling for branch-length heterogeneity across cherries).
    Returns V * P_hat [L, K] in [0, 1].
    """
    L, K = S.shape
    if L == 0 or K == 0 or float(S.sum()) == 0.0:
        return np.zeros_like(S, dtype=np.float64)

    row_obs = S.sum(axis=1)  # [L]
    col_obs = S.sum(axis=0)  # [K]

    # Logistic Rasch / Bregman IPF parameterization: P_{i,c} = (u_i * b_c) / (1 + u_i * b_c) on V_{i,c} == 1
    u = np.maximum(row_obs / np.maximum(V.sum(axis=1) - row_obs + 1e-6, 1e-6), 0.0)
    b = np.maximum(col_obs / np.maximum(V.sum(axis=0), 1.0), 1e-6)
    u = np.where(row_obs == 0, 0.0, np.maximum(u, 1e-8))
    b = np.where(col_obs == 0, 0.0, np.maximum(b, 1e-8))

    for _ in range(n_iters):
        # Update u_i to match row_obs
        ub = u[:, None] * b[None, :]
        p = V * (ub / (1.0 + ub))
        r_pred = p.sum(axis=1)
        mask_r = (row_obs > 0) & (r_pred > 1e-12)
        u[mask_r] *= row_obs[mask_r] / r_pred[mask_r]
        u[row_obs == 0] = 0.0

        # Update b_c to match col_obs
        ub = u[:, None] * b[None, :]
        p = V * (ub / (1.0 + ub))
        c_pred = p.sum(axis=0)
        mask_c = (col_obs > 0) & (c_pred > 1e-12)
        b[mask_c] *= col_obs[mask_c] / c_pred[mask_c]
        b[col_obs == 0] = 0.0

    ub = u[:, None] * b[None, :]
    p_hat = V * (ub / (1.0 + ub))
    return p_hat


def audit_gene_cosub_and_apc_buckets(
    enc_aas: np.ndarray,
    enc_newick: str,
    enc_taxa: List[str],
    s_aeon_z: np.ndarray,
    s_phylo_z: np.ndarray,
    default_pairs: Set[Tuple[int, int]],
    active_default_pairs: Set[Tuple[int, int]],
    wide_pairs: Set[Tuple[int, int]],
) -> dict:
    """Exact exhaustive all-pairs (\binom{L}{2}, |i-j|>=5) sister-cherry co-substitution & whitened APC bucket audit."""
    L, _ = enc_aas.shape
    root = parse_simple_newick(enc_newick)
    t2i = {t: idx for idx, t in enumerate(enc_taxa)}
    cherries = extract_disjoint_cherries(root, t2i)
    K_c = len(cherries)
    assert K_c > 0, "Expected >=1 disjoint sister cherry"

    cx = np.array([c[0] for c in cherries], dtype=np.int64)
    cy = np.array([c[1] for c in cherries], dtype=np.int64)
    ax = enc_aas[:, cx]  # [L, K_c]
    ay = enc_aas[:, cy]  # [L, K_c]

    V = ((ax < 20) & (ay < 20)).astype(np.float64)            # [L, K_c]: both non-gapped
    S = ((ax < 20) & (ay < 20) & (ax != ay)).astype(np.float64)  # [L, K_c]: nonsynonymous AA substitution

    # Sitewise marginal substitution probability p_i across valid cherries
    v_site = V.sum(axis=1)
    s_site = S.sum(axis=1)
    p_site = np.where(v_site > 0, s_site / np.maximum(v_site, 1.0), 0.0)  # [L]

    # Exact O(L^2 K_c) BLAS matrices across ALL L x L pairs
    obs_mat = S @ S.T                           # [L, L]: exact observed simultaneous co-substitutions
    n_valid_mat = V @ V.T                       # [L, L]: exact jointly non-gapped cherry observations
    p_prod_mat = p_site[:, None] * p_site[None, :]  # [L, L]: p_i * p_j
    exp_raw_mat = n_valid_mat * p_prod_mat      # [L, L]: n_ij * p_i * p_j

    # Cherry-branch-length-conditioned independent marginal null (controls for long vs short cherries)
    P_ipf = fit_site_cherry_ipf_null(S, V)
    exp_adj_mat = P_ipf @ P_ipf.T               # [L, L]: sum_c v_{ij,c} p_hat_{i,c} p_hat_{j,c}

    # Upper-triangle long-range mask: 0 <= i < j < L with |i - j| >= 5
    iu, ju = np.triu_indices(L, k=5)
    n_lr_total = int(iu.size)

    # Encode pairs as 64-bit integers a * L + b for fast vectorized set membership
    codes_all = iu.astype(np.int64) * L + ju.astype(np.int64)

    def _pair_codes(pset: Set[Tuple[int, int]]) -> np.ndarray:
        arr = [a * L + b for (a, b) in pset if 0 <= a < b < L and (b - a) >= 5]
        return np.array(sorted(arr), dtype=np.int64) if arr else np.zeros(0, dtype=np.int64)

    c_def = _pair_codes(default_pairs)
    c_act = _pair_codes(active_default_pairs)
    c_wid = _pair_codes(wide_pairs)

    in_def = np.isin(codes_all, c_def)
    in_act = np.isin(codes_all, c_act)
    in_wid = np.isin(codes_all, c_wid)
    assert bool(np.all(in_def <= in_wid)), "Default (6,4,z>=2.0) must be a strict subset of wide cache (16,8,z>=1.5)!"
    assert bool(np.all(in_act <= in_def)), "Active default must be a subset of default!"

    m_b1 = in_def
    m_b1_act = in_act
    m_b1_pruned = in_def & (~in_act)
    m_b2 = in_wid & (~in_def)
    m_b3 = ~in_wid
    assert int(m_b1.sum() + m_b2.sum() + m_b3.sum()) == n_lr_total

    obs_lr = obs_mat[iu, ju]
    nv_lr = n_valid_mat[iu, ju]
    exp_raw_lr = exp_raw_mat[iu, ju]
    exp_adj_lr = exp_adj_mat[iu, ju]
    pprod_lr = p_prod_mat[iu, ju]

    def _bucket_raw_counts(mask: np.ndarray) -> dict:
        n_p = int(np.sum(mask))
        nv = float(np.sum(nv_lr[mask])) if n_p > 0 else 0.0
        ob = float(np.sum(obs_lr[mask])) if n_p > 0 else 0.0
        er = float(np.sum(exp_raw_lr[mask])) if n_p > 0 else 0.0
        ea = float(np.sum(exp_adj_lr[mask])) if n_p > 0 else 0.0
        pp_unw = float(np.mean(pprod_lr[mask])) if n_p > 0 else 0.0
        return {
            "n_lr_pairs": n_p,
            "n_valid_cherry_obs": int(round(nv)),
            "obs_both": float(ob),
            "exp_both_site_marginal": float(er),
            "exp_both_cherry_branch_adj": float(ea),
            "unweighted_mean_pi_pj": pp_unw,
        }

    buckets_raw = {
        "all_lr": _bucket_raw_counts(np.ones(n_lr_total, dtype=bool)),
        "bucket1_default_6_4_z2p0": _bucket_raw_counts(m_b1),
        "bucket1a_default_active_J_gt_0": _bucket_raw_counts(m_b1_act),
        "bucket1b_default_relu_pruned_J_eq_0": _bucket_raw_counts(m_b1_pruned),
        "bucket2_wide_only_tail_16_8_minus_6_4": _bucket_raw_counts(m_b2),
        "bucket3_outside_wide": _bucket_raw_counts(m_b3),
    }

    # Tree-whitened APC z >= 3.0 and z >= 4.0 partition across the 3 buckets
    z_ph_lr = s_phylo_z[iu, ju]
    z_ae_lr = s_aeon_z[iu, ju]
    z_mx_lr = np.maximum(z_ae_lr, z_ph_lr)

    apc_tail = {}
    for z_name, z_vec in (
        ("phylo_msa_apc_z", z_ph_lr),
        ("aeon_hidden_apc_z", z_ae_lr),
        ("combined_max_apc_z", z_mx_lr),
    ):
        apc_tail[z_name] = {}
        for z_thr_label, z_thr in (("z_ge_3p0", 3.0), ("z_ge_4p0", 4.0)):
            zm = z_vec >= z_thr
            n_tot_z = int(np.sum(zm))
            n1 = int(np.sum(zm & m_b1))
            n1_act = int(np.sum(zm & m_b1_act))
            n2 = int(np.sum(zm & m_b2))
            n3 = int(np.sum(zm & m_b3))
            assert n1 + n2 + n3 == n_tot_z
            apc_tail[z_name][z_thr_label] = {
                "n_total": n_tot_z,
                "n_bucket1_default": n1,
                "n_bucket1_active_J": n1_act,
                "n_bucket2_wide_tail": n2,
                "n_bucket3_outside_wide": n3,
                "frac_bucket1_default": float(n1 / n_tot_z) if n_tot_z > 0 else None,
                "frac_bucket1_active_J": float(n1_act / n_tot_z) if n_tot_z > 0 else None,
                "frac_bucket2_wide_tail": float(n2 / n_tot_z) if n_tot_z > 0 else None,
                "frac_bucket3_outside_wide": float(n3 / n_tot_z) if n_tot_z > 0 else None,
            }

    return {
        "L_core": L,
        "n_disjoint_cherries": K_c,
        "n_lr_pairs_total": n_lr_total,
        "buckets_raw": buckets_raw,
        "apc_tail": apc_tail,
    }


def finalize_cosub_bucket_stats(raw_list: List[dict]) -> dict:
    """Finalize pooled and per-gene co-substitution metrics across a set of genes."""
    bkeys = [
        "all_lr",
        "bucket1_default_6_4_z2p0",
        "bucket1a_default_active_J_gt_0",
        "bucket1b_default_relu_pruned_J_eq_0",
        "bucket2_wide_only_tail_16_8_minus_6_4",
        "bucket3_outside_wide",
    ]
    main3 = [
        "bucket1_default_6_4_z2p0",
        "bucket2_wide_only_tail_16_8_minus_6_4",
        "bucket3_outside_wide",
    ]

    pooled_sums = {}
    for bk in bkeys:
        n_lr = sum(g["buckets_raw"][bk]["n_lr_pairs"] for g in raw_list)
        nv = sum(g["buckets_raw"][bk]["n_valid_cherry_obs"] for g in raw_list)
        ob = sum(g["buckets_raw"][bk]["obs_both"] for g in raw_list)
        er = sum(g["buckets_raw"][bk]["exp_both_site_marginal"] for g in raw_list)
        ea = sum(g["buckets_raw"][bk]["exp_both_cherry_branch_adj"] for g in raw_list)
        pooled_sums[bk] = {
            "n_lr_pairs": int(n_lr),
            "n_valid_cherry_obs": int(nv),
            "obs_both": float(ob),
            "exp_both_site_marginal": float(er),
            "exp_both_cherry_branch_adj": float(ea),
        }

    tot_lr = max(pooled_sums["all_lr"]["n_lr_pairs"], 1)
    tot_raw_excess = sum(pooled_sums[bk]["obs_both"] - pooled_sums[bk]["exp_both_site_marginal"] for bk in main3)
    tot_adj_excess = sum(pooled_sums[bk]["obs_both"] - pooled_sums[bk]["exp_both_cherry_branch_adj"] for bk in main3)

    # Outside-wide (Bucket 3) empirical ratio p_both / p_indep serves as neutral shared-branch-length baseline
    b3 = pooled_sums["bucket3_outside_wide"]
    b3_ratio = (b3["obs_both"] / max(b3["exp_both_site_marginal"], 1e-12)) if b3["exp_both_site_marginal"] > 0 else 1.0

    # Total contact-specific excess events above Bucket-3 shared-branch-length baseline
    tot_above_b3_excess = sum(
        pooled_sums[bk]["obs_both"] - b3_ratio * pooled_sums[bk]["exp_both_site_marginal"] for bk in main3
    )

    buckets_out = {}
    for bk in bkeys:
        ps = pooled_sums[bk]
        nv = max(ps["n_valid_cherry_obs"], 1)
        p_both = ps["obs_both"] / nv
        p_indep = ps["exp_both_site_marginal"] / nv
        p_indep_adj = ps["exp_both_cherry_branch_adj"] / nv
        ratio_raw = p_both / max(p_indep, 1e-15) if p_indep > 0 else None
        ratio_adj = p_both / max(p_indep_adj, 1e-15) if p_indep_adj > 0 else None
        ex_raw = ps["obs_both"] - ps["exp_both_site_marginal"]
        ex_adj = ps["obs_both"] - ps["exp_both_cherry_branch_adj"]
        ex_above_b3 = ps["obs_both"] - b3_ratio * ps["exp_both_site_marginal"]

        # Macro per-gene excess ratios
        gene_ratios_raw = []
        gene_ratios_adj = []
        for g in raw_list:
            gb = g["buckets_raw"][bk]
            if gb["exp_both_site_marginal"] > 1e-9:
                gene_ratios_raw.append(gb["obs_both"] / gb["exp_both_site_marginal"])
            if gb["exp_both_cherry_branch_adj"] > 1e-9:
                gene_ratios_adj.append(gb["obs_both"] / gb["exp_both_cherry_branch_adj"])

        buckets_out[bk] = {
            "n_lr_pairs": ps["n_lr_pairs"],
            "frac_of_all_lr_pairs": float(ps["n_lr_pairs"] / tot_lr),
            "n_valid_cherry_obs": ps["n_valid_cherry_obs"],
            "obs_both": ps["obs_both"],
            "exp_both_site_marginal": ps["exp_both_site_marginal"],
            "p_both": p_both,
            "p_indep_site_marginal": p_indep,
            "excess_ratio_p_both_over_p_indep": ratio_raw,
            "excess_ratio_relative_to_outside_wide": (ratio_raw / b3_ratio) if (ratio_raw is not None and b3_ratio > 0) else None,
            "excess_events_obs_minus_exp": ex_raw,
            "share_of_total_raw_excess_events": float(ex_raw / tot_raw_excess) if abs(tot_raw_excess) > 1e-9 else None,
            "excess_events_above_outside_wide_baseline": ex_above_b3,
            "share_of_excess_above_outside_wide_baseline": (
                float(ex_above_b3 / tot_above_b3_excess) if abs(tot_above_b3_excess) > 1e-9 else None
            ),
            "exp_both_cherry_branch_adj": ps["exp_both_cherry_branch_adj"],
            "p_indep_cherry_branch_adj": p_indep_adj,
            "excess_ratio_cherry_branch_adj": ratio_adj,
            "excess_events_cherry_branch_adj": ex_adj,
            "share_of_positive_cherry_branch_adj_excess": (
                float(ex_adj / max(
                    sum(max(0.0, pooled_sums[m]["obs_both"] - pooled_sums[m]["exp_both_cherry_branch_adj"]) for m in main3),
                    1e-12,
                ))
                if bk in main3 else None
            ),
            "macro_mean_gene_excess_ratio": float(np.mean(gene_ratios_raw)) if gene_ratios_raw else None,
            "macro_median_gene_excess_ratio": float(np.median(gene_ratios_raw)) if gene_ratios_raw else None,
            "macro_mean_gene_excess_ratio_branch_adj": float(np.mean(gene_ratios_adj)) if gene_ratios_adj else None,
            "macro_median_gene_excess_ratio_branch_adj": float(np.median(gene_ratios_adj)) if gene_ratios_adj else None,
            "net_cherry_branch_adj_excess_check": tot_adj_excess,
        }

    # Aggregate whitened APC z >= 3.0 and z >= 4.0 across genes
    apc_agg = {}
    for z_name in ("phylo_msa_apc_z", "aeon_hidden_apc_z", "combined_max_apc_z"):
        apc_agg[z_name] = {}
        for z_thr_label in ("z_ge_3p0", "z_ge_4p0"):
            nt = sum(g["apc_tail"][z_name][z_thr_label]["n_total"] for g in raw_list)
            n1 = sum(g["apc_tail"][z_name][z_thr_label]["n_bucket1_default"] for g in raw_list)
            n1a = sum(g["apc_tail"][z_name][z_thr_label]["n_bucket1_active_J"] for g in raw_list)
            n2 = sum(g["apc_tail"][z_name][z_thr_label]["n_bucket2_wide_tail"] for g in raw_list)
            n3 = sum(g["apc_tail"][z_name][z_thr_label]["n_bucket3_outside_wide"] for g in raw_list)
            assert n1 + n2 + n3 == nt
            apc_agg[z_name][z_thr_label] = {
                "n_total": int(nt),
                "n_bucket1_default": int(n1),
                "n_bucket1_active_J": int(n1a),
                "n_bucket2_wide_tail": int(n2),
                "n_bucket3_outside_wide": int(n3),
                "frac_bucket1_default": float(n1 / nt) if nt > 0 else None,
                "frac_bucket1_active_J": float(n1a / nt) if nt > 0 else None,
                "frac_bucket2_wide_tail": float(n2 / nt) if nt > 0 else None,
                "frac_bucket3_outside_wide": float(n3 / nt) if nt > 0 else None,
            }

    return {
        "n_genes": len(raw_list),
        "total_disjoint_cherries": int(sum(g["n_disjoint_cherries"] for g in raw_list)),
        "total_lr_pairs": int(pooled_sums["all_lr"]["n_lr_pairs"]),
        "buckets": buckets_out,
        "whitened_apc_tail_partition": apc_agg,
    }


# ---------------------------------------------------------------------------
# Check 2 Part B: Zero-Retraining Mammalian CPD Rescue Graph-Width Sweep
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_cpd_graph_width_sweep(
    data_dir: Path,
    esm_k4_dir: Path,
    clinvar_path: Path,
    r3_model: HyphAeonGenV4Rung3,
    r4_head: SparseJRung4Head,
    cal: dict,
    m_max: float,
    device: torch.device,
) -> dict:
    """Evaluate all 480 mammalian pathogenic CPDs (and 28 unseen <30%-ID test CPDs) across candidate graph widths."""
    print("\n=== Check 2B: Mammalian CPD Epistatic Rescue Sweep Across Graph Budgets (480 All / 28 Unseen <30%-ID Test) ===", flush=True)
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
                "gene_id": gid,
                "enst_base": enst.split(".")[0],
                "symbol": sym,
                "split": sp,
                "shard": sname,
                "local_idx": g["local_idx"],
                "L_core": g["L_core"],
                "hg38_full_aa": g["hg38_full_aa"],
                "core_pos": cpos,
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
    for gid, d in matched_by_gene.items():
        lst = []
        for (ci, ai), (lbl, vstr, r1) in d.items():
            if lbl in (0, 1):
                lst.append((ci, AA_TO_IDX[r1], ai, lbl, vstr))
        if lst:
            clean_by_gene[gid] = lst

    # IMPORTANT: Preserve exact rng_perm = default_rng(42) draw sequence across ALL ClinVar genes
    # in sorted(by_shard.items()) order so Gate 4 matches eval_sparsej_all.json (including permuted_partner_null!)
    # while only running r3_model.encode_clade on genes that have >=1 pathogenic mammalian CPD!
    by_shard: Dict[str, List[dict]] = defaultdict(list)
    for gid in clean_by_gene:
        by_shard[by_gid[gid]["shard"]].append(by_gid[gid])

    graph_regimes = [
        ("tight_3_2_z2p5", (3, 2, 2.5)),
        ("default_6_4_z2p0", (6, 4, 2.0)),
        ("wide_lr_only_16_8_z1p5", (16, 8, 1.5)),
        ("wide_cache_16_8_z1p5", None),  # Full cached esm2_k4 graph (~19 pairs/site)
    ]
    cpd_rows_by_regime: Dict[str, List[dict]] = {rk: [] for rk, _ in graph_regimes}
    rng_perm = np.random.default_rng(42)
    n_path_cpd_genes = 0

    for sname, grecs in sorted(by_shard.items()):
        sq_npz = np.load(data_dir / "shards" / sname)
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
        for rec in grecs:
            gid = rec["gene_id"]
            p = f"g{rec['local_idx']:03d}_"
            aas = sq_npz[p + "enc_aas"].astype(np.int64)
            L, n_taxa = aas.shape
            x0_np = aas[:, 0]

            # Advance rng_perm identically to m3_eval_sparsej_all.py on every ClinVar gene
            enc_perm = aas.copy()
            for jj in range(L):
                enc_perm[jj, 1:] = enc_perm[jj, 1 + rng_perm.permutation(n_taxa - 1)]

            # Check if this gene has at least one pathogenic mammalian CPD (lbl == 1 and carrier mammal exists)
            path_cpds_here = []
            for ci, ri, ai, lbl, vstr in clean_by_gene[gid]:
                if int(x0_np[ci]) != ri or lbl != 1:
                    continue
                t_car = np.nonzero(aas[ci, 1:] == ai)[0] + 1
                if t_car.size > 0:
                    path_cpds_here.append((ci, ri, ai, lbl, vstr, t_car))

            if not path_cpds_here:
                continue

            n_path_cpd_genes += 1
            cod = sq_npz[p + "enc_codons"].astype(np.int64)
            dmat = sq_npz[p + "dist_mat"].astype(np.float64)
            e_s, e_d, e_r, e_f = (
                ek_npz[p + "edge_src"],
                ek_npz[p + "edge_dst"],
                ek_npz[p + "edge_rev"],
                ek_npz[p + "edge_feat"],
            )
            r3_ctx = encode_gene_rung3_context(
                cod, aas, dmat, ek_npz[p + "f_esm"], ek_npz[p + "sigma_esm"], r3_model, cal, device
            )
            if device.type == "mps" and n_path_cpd_genes % 24 == 0:
                torch.mps.empty_cache()

            for rkey, t_args in graph_regimes:
                if t_args is None:
                    es_g, ed_g, er_g, ef_g = e_s, e_d, e_r, e_f
                else:
                    es_g, ed_g, er_g, ef_g, _, _ = tighten_candidate_graph(
                        L, e_s, e_d, e_r, e_f, k_esm_lr=t_args[0], k_coevo_lr=t_args[1], coevo_z_min=t_args[2]
                    )
                r4_out = eval_r4_head_on_graph(r3_ctx, r4_head, es_g, ed_g, er_g, ef_g, device)

                nbrs_pad: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
                for ii in range(L):
                    for jj, Jm in r4_out["nbrs"][ii]:
                        Jp = np.zeros((20, 21), dtype=np.float64)
                        Jp[:, :20] = Jm
                        nbrs_pad[ii].append((jj, Jp))

                for ci, ri, ai, lbl, vstr, t_car in path_cpds_here:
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
                    cpd_rows_by_regime[rkey].append({
                        "split": rec["split"],
                        "gene_id": gid,
                        "variant": vstr,
                        "n_carriers": int(t_car.size),
                        "has_changed_active_nbr": bool(np.any(chg_vs_hg >= 1)),
                        "rescue_vs_hg38": epi_car - epi_hg,
                        "rescue_matched": resc_mat,
                        "rescue_perm_null": resc_prm,
                    })

        sq_npz.close()
        ek_npz.close()

    def _summarize_sub(rows: List[dict]) -> dict:
        ms = [r for r in rows if r["rescue_matched"] is not None]
        chg = [r for r in rows if r["has_changed_active_nbr"]]
        return {
            "n_variants": len(rows),
            "n_changed_active_nbr": len(chg),
            "vs_hg38": summarize_delta_array(np.array([r["rescue_vs_hg38"] for r in rows], dtype=np.float64)),
            "matched_non_carrier": summarize_delta_array(np.array([r["rescue_matched"] for r in ms], dtype=np.float64)),
            "permuted_partner_null": summarize_delta_array(np.array([r["rescue_perm_null"] for r in ms], dtype=np.float64)),
        }

    def _compare_pair(rows_def: List[dict], rows_alt: List[dict]) -> dict:
        assert len(rows_def) == len(rows_alt)
        both_pos, gained, lost, both_nonpos = 0, 0, 0, 0
        gained_examples, lost_examples = [], []
        for rd, ra in zip(rows_def, rows_alt):
            assert rd["gene_id"] == ra["gene_id"] and rd["variant"] == ra["variant"]
            pd = rd["rescue_vs_hg38"] > 1e-12
            pa = ra["rescue_vs_hg38"] > 1e-12
            if pd and pa:
                both_pos += 1
            elif (not pd) and pa:
                gained += 1
                gained_examples.append({
                    "gene_id": rd["gene_id"],
                    "variant": rd["variant"],
                    "default_ddE": rd["rescue_vs_hg38"],
                    "alt_ddE": ra["rescue_vs_hg38"],
                })
            elif pd and (not pa):
                lost += 1
                lost_examples.append({
                    "gene_id": rd["gene_id"],
                    "variant": rd["variant"],
                    "default_ddE": rd["rescue_vs_hg38"],
                    "alt_ddE": ra["rescue_vs_hg38"],
                })
            else:
                both_nonpos += 1
        return {
            "n": len(rows_def),
            "rescued_in_both": both_pos,
            "gained_positive_rescue": gained,
            "lost_positive_rescue": lost,
            "non_positive_in_both": both_nonpos,
            "net_change_in_rescued_count": gained - lost,
            "gained_examples": gained_examples[:10],
            "lost_examples": lost_examples[:10],
        }

    summary_regimes = {}
    for rkey, _ in graph_regimes:
        all_r = cpd_rows_by_regime[rkey]
        tst_r = [r for r in all_r if r["split"] == "test"]
        summary_regimes[rkey] = {
            "all_splits_480": _summarize_sub(all_r),
            "test_split_lt30pct_28": _summarize_sub(tst_r),
        }
        a_hg = summary_regimes[rkey]["all_splits_480"]["vs_hg38"]
        t_hg = summary_regimes[rkey]["test_split_lt30pct_28"]["vs_hg38"]
        print(
            f"  [CPD {rkey:<24s}] All: {a_hg['n_pos']}/{a_hg['n']} ({a_hg['frac_pos_all']*100:.2f}%, mean={a_hg['mean']:+.4f}, p={a_hg['wilcoxon_two_sided_p']:.2e}) | "
            f"Unseen <30% Test: {t_hg['n_pos']}/{t_hg['n']} ({t_hg['frac_pos_all']*100:.2f}%, mean={t_hg['mean']:+.4f}, p={t_hg['wilcoxon_two_sided_p']:.2e})",
            flush=True,
        )

    def_all = cpd_rows_by_regime["default_6_4_z2p0"]
    def_tst = [r for r in def_all if r["split"] == "test"]
    transitions = {}
    for rkey in ("tight_3_2_z2p5", "wide_lr_only_16_8_z1p5", "wide_cache_16_8_z1p5"):
        alt_all = cpd_rows_by_regime[rkey]
        alt_tst = [r for r in alt_all if r["split"] == "test"]
        transitions[f"default_to_{rkey}"] = {
            "all_splits_480": _compare_pair(def_all, alt_all),
            "test_split_lt30pct_28": _compare_pair(def_tst, alt_tst),
        }

    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_pathogenic_cpd_genes_scored": n_path_cpd_genes,
        "regimes": summary_regimes,
        "paired_transitions_vs_default": transitions,
    }


# ---------------------------------------------------------------------------
# Main End-to-End Audit Pipeline
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/data"))
    parser.add_argument("--esm-k4-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esm2_k4_shards"))
    parser.add_argument("--aeon-src", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/aeon_src"))
    parser.add_argument("--case-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/v4/case_data"))
    parser.add_argument("--esmfold-cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esmfold_cache"))
    parser.add_argument("--r3-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked/hyphaeon_gen_v4_rung3_best.pt"))
    parser.add_argument("--r4-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_sparsej/hyphaeon_gen_v4_rung4_sparsej_best.pt"))
    parser.add_argument("--eval-30gene-json", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_overnight/eval_30gene_esmfold.json"))
    parser.add_argument("--eval-sparsej-json", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_overnight/eval_sparsej_all.json"))
    parser.add_argument("--clinvar", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/variant_summary.txt.gz"))
    parser.add_argument("--out-json", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_overnight/sparsej_graph_coverage_audit.json"))
    parser.add_argument("--n-bridges", type=int, default=64)
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Sparse-J Candidate Graph Coverage & 3D-Contact Injection Audit on {device} ===", flush=True)

    data_dir = Path(args.data_dir)
    esm_k4_dir = Path(args.esm_k4_dir)
    case_dir = Path(args.case_dir)
    esmfold_cache_dir = Path(args.esmfold_cache_dir)

    eval30 = json.loads(Path(args.eval_30gene_json).read_text())
    eval_sj = json.loads(Path(args.eval_sparsej_json).read_text())

    # 1) Load frozen Rung 3 + frozen Rung 4 Sparse-J + frozen raw pretrained HyphAeon (for bit-exact z_aeon/5)
    r3_model, r4_head, cal, r4_cfg, m_max = load_sparsej_models(args.r3_ckpt, args.r4_ckpt, args.aeon_src, device)
    aeon_raw, _ = load_pretrained_aeon(args.aeon_src, cfg=None, wt_path=None, unfreeze_top_layers=False)
    aeon_raw = aeon_raw.eval().to(device)
    aeon_hooks: list = []
    aeon_raw.row_norms[-1].register_forward_hook(lambda _m, _i, out: aeon_hooks.append(out))

    # 2) Ensure full-length FOXP3 (L=431) WT PDB is also folded/cached in float32 ESMFold alongside cached Forkhead [336:421]
    foxp3_npz = np.load(case_dir / "foxp3" / "foxp3_bundle.npz")
    foxp3_full_wt_seq = codons_to_aa_str(foxp3_npz["enc_codons"][:, 0])
    foxp3_full_pdb_path = esmfold_cache_dir / f"{seq_sha16(foxp3_full_wt_seq)}.pdb"
    if not foxp3_full_pdb_path.exists():
        print("  Folding 1 missing full-length FOXP3 WT sequence (L=431) in float32 ESMFold...", flush=True)
        fold_sequences_esmfold_float32([foxp3_full_wt_seq], esmfold_cache_dir, device=device)
        if device.type == "mps":
            gc.collect()
            torch.mps.empty_cache()
    assert foxp3_full_pdb_path.exists()

    # 3) Load ESM-2 (650M) float32 once for exact K=4 C_bar reconstruction on Check-2 genes (TPK1, FOXP3, 17 native test genes)
    print("  Loading float32 esm2_t33_650M_UR50D for exact K=4 C_bar verification & out-of-cache feature check...", flush=True)
    esm2_model, esm2_alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    esm2_model = esm2_model.float().eval().to(device)
    for p in esm2_model.parameters():
        p.requires_grad_(False)
    esm2_batch_converter = esm2_alphabet.get_batch_converter()

    # 4) Gather all 30 unseen <30%-ID test gene bundles + Newick trees + TPK1 & FOXP3
    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)
    with gzip.open(data_dir / "val_test_trees.json.gz", "rt") as f:
        trees_map = json.load(f)

    gene_meta_30 = {g["gene_id"]: g for g in eval30["per_gene"]}
    assert len(gene_meta_30) == 30

    raw_30_bundles: Dict[str, dict] = {}
    for sh in manifest["shards"]:
        if sh["split"] != "test":
            continue
        sname = sh["shard"]
        sq_npz = np.load(data_dir / "shards" / sname)
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
        for g in sh["genes"]:
            gid = g["gene_id"]
            if gid not in gene_meta_30:
                continue
            p = f"g{g['local_idx']:03d}_"
            raw_30_bundles[gid] = {
                "gene_id": gid,
                "enc_codons": sq_npz[p + "enc_codons"].astype(np.int64),
                "enc_aas": sq_npz[p + "enc_aas"].astype(np.int64),
                "dist_mat": sq_npz[p + "dist_mat"].astype(np.float64),
                "mds_coords": sq_npz[p + "mds_coords"].astype(np.float32),
                "core_pos": sq_npz[p + "core_hg38_pos"].astype(np.int64),
                "f_esm": ek_npz[p + "f_esm"].astype(np.float32),
                "sigma_esm": ek_npz[p + "sigma_esm"].astype(np.float32),
                "edge_src": ek_npz[p + "edge_src"],
                "edge_dst": ek_npz[p + "edge_dst"],
                "edge_rev": ek_npz[p + "edge_rev"],
                "edge_feat": ek_npz[p + "edge_feat"],
                "enc_newick": trees_map[gid]["enc_newick"],
                "enc_taxa": trees_map[gid]["enc_taxa"],
            }
        sq_npz.close()
        ek_npz.close()
    assert len(raw_30_bundles) == 30

    # Order the 30 unseen test genes identically to eval_30gene_esmfold.json
    ordered_30_gids = [g["gene_id"] for g in eval30["per_gene"]]

    case_records: Dict[str, dict] = {}
    for pref in ("tpk1", "foxp3"):
        c_npz = np.load(case_dir / pref / f"{pref}_bundle.npz")
        c_meta = json.loads((case_dir / pref / f"{pref}_meta.json").read_text())
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{c_meta['shard']}")
        p = f"g{c_meta['local_idx']:03d}_"
        case_records[pref] = {
            "gene_id": c_meta["gene_id"],
            "enc_codons": c_npz["enc_codons"].astype(np.int64),
            "enc_aas": c_npz["enc_aas"].astype(np.int64),
            "dist_mat": c_npz["dist_mat"].astype(np.float64),
            "mds_coords": c_npz["mds_coords"].astype(np.float32),
            "core_pos": c_npz["core_hg38_pos"].astype(np.int64),
            "f_esm": ek_npz[p + "f_esm"].astype(np.float32),
            "sigma_esm": ek_npz[p + "sigma_esm"].astype(np.float32),
            "edge_src": ek_npz[p + "edge_src"],
            "edge_dst": ek_npz[p + "edge_dst"],
            "edge_rev": ek_npz[p + "edge_rev"],
            "edge_feat": ek_npz[p + "edge_feat"],
            "enc_newick": c_meta["enc_newick"],
            "enc_taxa": c_meta["enc_taxa"],
        }
        ek_npz.close()

    # -----------------------------------------------------------------------
    # Run Check 1 across all 30 test genes + TPK1 + FOXP3, and Check 2 on TPK1, FOXP3, and 17 WT pLDDT>=75 genes
    # -----------------------------------------------------------------------
    GRAPH_RECALL_NAMES = [
        "tight_3_2_z2p5",
        "default_6_4_z2p0",
        "default_6_4_z2p0_active",
        "wide_lr_only_16_8_z1p5",
        "wide_cache_16_8_z1p5",
    ]
    CHECK2_REGIMES = [
        "tight_3_2_z2p5",
        "default_6_4_z2p0",
        "wide_lr_only_16_8_z1p5",
        "wide_cache_16_8_z1p5",
        "injected_100pct_8A_pdb_proxy",
        "injected_100pct_8A_exact_cbar",
    ]

    max_feat_parity_err = {"cbar": 0.0, "aeon_z": 0.0, "phylo_z": 0.0, "sigma_edge": 0.0}
    pdb_seq_verified_count = 0

    def process_single_gene(
        label_id: str,
        bundle: dict,
        fold_start: int,
        fold_end: int,
        is_native_plddt75: Optional[bool],
        run_check2: bool,
        use_1param_c_r3: bool = False,
        verify_hs_naive: bool = False,
    ) -> dict:
        nonlocal pdb_seq_verified_count
        cod = bundle["enc_codons"]
        aas = bundle["enc_aas"]
        dmat = bundle["dist_mat"]
        mds = bundle["mds_coords"]
        cpos = bundle["core_pos"]
        L = cod.shape[0]
        e_s, e_d, e_r, e_f = bundle["edge_src"], bundle["edge_dst"], bundle["edge_rev"], bundle["edge_feat"]

        # Verify & parse cached float32 ESMFold WT PDB
        wt_fold_seq = codons_to_aa_str(cod[fold_start:fold_end, 0])
        wt_sha = seq_sha16(wt_fold_seq)
        pdb_path = esmfold_cache_dir / f"{wt_sha}.pdb"
        assert pdb_path.exists(), f"Missing cached WT PDB {pdb_path} for {label_id}"
        pdb_info = parse_pdb_all_atoms_and_plddt(pdb_path.read_text())
        assert pdb_info["seq"] == wt_fold_seq, f"WT PDB AA mismatch on {label_id}!"
        pdb_seq_verified_count += 1
        if is_native_plddt75 is None:
            is_native_plddt75 = bool(pdb_info["mean_plddt"] >= 75.0)

        # Exact LxL s_aeon_z and s_phylo_z matrices + parity verification against cached edge_feat
        s_aeon_z, s_phylo_z = compute_exact_aeon_and_phylo_z(
            aeon_raw, aeon_hooks, cod, aas, dmat, mds, cpos, device
        )
        sig_site_mean = bundle["sigma_esm"].astype(np.float64).mean(axis=-1)
        if len(e_s) > 0:
            ph_pred = np.clip(s_phylo_z[e_s, e_d], -5.0, 10.0) / 5.0
            ae_pred = np.clip(s_aeon_z[e_s, e_d], -5.0, 10.0) / 5.0
            sig_pred = 0.5 * (sig_site_mean[e_s] + sig_site_mean[e_d])
            max_feat_parity_err["phylo_z"] = max(max_feat_parity_err["phylo_z"], float(np.max(np.abs(ph_pred - e_f[:, 4]))))
            has_ae = e_f[:, 3] != 0.0
            if np.any(has_ae):
                max_feat_parity_err["aeon_z"] = max(
                    max_feat_parity_err["aeon_z"], float(np.max(np.abs(ae_pred[has_ae] - e_f[has_ae, 3])))
                )
            max_feat_parity_err["sigma_edge"] = max(
                max_feat_parity_err["sigma_edge"], float(np.max(np.abs(sig_pred - e_f[:, 5])))
            )

        # Build candidate graphs (tight, default, wide_lr_only, wide_cache)
        es_t, ed_t, er_t, ef_t, _, _ = tighten_candidate_graph(L, e_s, e_d, e_r, e_f, 3, 2, 2.5)
        es_d, ed_d, er_d, ef_d, _, _ = tighten_candidate_graph(L, e_s, e_d, e_r, e_f, 6, 4, 2.0)
        es_wl, ed_wl, er_wl, ef_wl, _, _ = tighten_candidate_graph(L, e_s, e_d, e_r, e_f, 16, 8, 1.5)
        es_wc, ed_wc, er_wc, ef_wc = e_s, e_d, e_r, e_f

        r3_ctx = encode_gene_rung3_context(
            cod, aas, dmat, bundle["f_esm"], bundle["sigma_esm"], r3_model, cal, device
        )
        r4_default = eval_r4_head_on_graph(r3_ctx, r4_head, es_d, ed_d, er_d, ef_d, device)

        set_tight = extract_undirected_pair_set(es_t, ed_t)
        set_def = extract_undirected_pair_set(es_d, ed_d)
        set_def_act = r4_default["active_pairs"]
        set_wlr = extract_undirected_pair_set(es_wl, ed_wl)
        set_wcache = extract_undirected_pair_set(es_wc, ed_wc)

        assert set_tight.issubset(set_def) and set_def.issubset(set_wlr) and set_wlr.issubset(set_wcache)

        # Check 1A: 3D Contact Recall
        recall_res = compute_gene_3d_contact_recall(
            pdb_info,
            fold_start,
            fold_end,
            {
                "tight_3_2_z2p5": set_tight,
                "default_6_4_z2p0": set_def,
                "default_6_4_z2p0_active": set_def_act,
                "wide_lr_only_16_8_z1p5": set_wlr,
                "wide_cache_16_8_z1p5": set_wcache,
            },
        )

        # Check 1B & 1C: Exhaustive all-pairs sister-cherry co-substitution & whitened APC z>=3/z>=4 audit
        cosub_res = audit_gene_cosub_and_apc_buckets(
            aas,
            bundle["enc_newick"],
            bundle["enc_taxa"],
            s_aeon_z,
            s_phylo_z,
            set_def,
            set_def_act,
            set_wcache,
        )

        check2_res = None
        if run_check2:
            C_bar = compute_exact_k4_cbar(
                esm2_model, esm2_batch_converter, bundle["gene_id"], cod, aas, dmat, device
            )
            if len(e_s) > 0:
                max_feat_parity_err["cbar"] = max(
                    max_feat_parity_err["cbar"], float(np.max(np.abs(C_bar[e_s, e_d] - e_f[:, 0])))
                )

            # Build 100% WT <8 A long-range (|i-j| >= 5) C-alpha contact-injected candidate graphs
            def_dict = extract_undirected_edge_dict(es_d, ed_d, ef_d)
            wide_dict = extract_undirected_edge_dict(es_wc, ed_wc, ef_wc)

            inj_proxy_dict = dict(def_dict)
            inj_cbar_dict = dict(def_dict)

            Lf = fold_end - fold_start
            ri8, rj8 = np.triu_indices(Lf, k=5)
            d_ca_lr = pdb_info["d_ca"][ri8, rj8]
            m8 = d_ca_lr < 8.0
            n_true_8a = int(np.sum(m8))
            n_already_in_def = 0
            n_from_wide_cache = 0
            n_newly_constructed_outside_wide = 0
            newly_constructed_pairs: Set[Tuple[int, int]] = set()
            injected_all_8a_pairs: Set[Tuple[int, int]] = set()

            for r_a, r_b, d_val in zip(ri8[m8].tolist(), rj8[m8].tolist(), d_ca_lr[m8].tolist()):
                a = int(fold_start + r_a)
                b = int(fold_start + r_b)
                pair = (a, b)
                injected_all_8a_pairs.add(pair)
                if pair in def_dict:
                    n_already_in_def += 1
                elif pair in wide_dict:
                    n_from_wide_cache += 1
                    inj_proxy_dict[pair] = wide_dict[pair].copy()
                    inj_cbar_dict[pair] = wide_dict[pair].copy()
                else:
                    n_newly_constructed_outside_wide += 1
                    newly_constructed_pairs.add(pair)
                    sep = abs(int(cpos[a]) - int(cpos[b]))
                    is_loc = 0.0  # Guaranteed long-range |a - b| >= 5 and sep >= 5
                    log1p_sep = float(np.log1p(sep))
                    ae_z = float(np.clip(s_aeon_z[a, b], -5.0, 10.0) / 5.0)
                    ph_z = float(np.clip(s_phylo_z[a, b], -5.0, 10.0) / 5.0)
                    sig_e = 0.5 * (float(sig_site_mean[a]) + float(sig_site_mean[b]))
                    c_proxy = float(math.exp(-max(0.0, float(d_val) - 6.0) / 2.0))
                    c_exact = float(C_bar[a, b])

                    inj_proxy_dict[pair] = np.array([c_proxy, is_loc, log1p_sep, ae_z, ph_z, sig_e], dtype=np.float32)
                    inj_cbar_dict[pair] = np.array([c_exact, is_loc, log1p_sep, ae_z, ph_z, sig_e], dtype=np.float32)

            assert n_already_in_def + n_from_wide_cache + n_newly_constructed_outside_wide == n_true_8a

            es_ip, ed_ip, er_ip, ef_ip = pack_bidirectional_edges(inj_proxy_dict)
            es_ic, ed_ic, er_ic, ef_ic = pack_bidirectional_edges(inj_cbar_dict)

            # Determine c_tree for Rung 3 Hobolth-Stone proposal
            c_tree_use = fit_r3_1param_c_tree(r3_ctx, m_max, device) if use_1param_c_r3 else float(cal["c_tree"])

            # Pre-sample common-random-number 61-state Hobolth-Stone bridges ONCE for BOTH cherry sets:
            # 1) Disjoint phylogenetic sister-species cherries (Newick tree)
            sis_cherries = build_disjoint_sister_cherries(bundle["enc_newick"], bundle["enc_taxa"], dmat, c_tree_use)
            hs_sis_bundle = presample_hobolth_stone_r3_bridges(
                r3_ctx, sis_cherries, m_max=m_max, n_bridges=args.n_bridges, seed=2027, exact_legacy_rng=False
            )
            # 2) Locked 16 distance-stratified cherries (exact eval_sparsej_all.json parity on TPK1/FOXP3)
            strat_cherries = build_stratified_16_cherries(dmat, c_tree_use)
            hs_strat_bundle = presample_hobolth_stone_r3_bridges(
                r3_ctx, strat_cherries, m_max=m_max, n_bridges=args.n_bridges, seed=2027, exact_legacy_rng=use_1param_c_r3
            )

            regime_graphs = [
                ("tight_3_2_z2p5", (es_t, ed_t, er_t, ef_t)),
                ("default_6_4_z2p0", (es_d, ed_d, er_d, ef_d)),
                ("wide_lr_only_16_8_z1p5", (es_wl, ed_wl, er_wl, ef_wl)),
                ("wide_cache_16_8_z1p5", (es_wc, ed_wc, er_wc, ef_wc)),
                ("injected_100pct_8A_pdb_proxy", (es_ip, ed_ip, er_ip, ef_ip)),
                ("injected_100pct_8A_exact_cbar", (es_ic, ed_ic, er_ic, ef_ic)),
            ]

            regimes_out = {}
            for rname, (gx_s, gx_d, gx_r, gx_f) in regime_graphs:
                r4_g = r4_default if rname == "default_6_4_z2p0" else eval_r4_head_on_graph(
                    r3_ctx, r4_head, gx_s, gx_d, gx_r, gx_f, device
                )
                do_naive_chk = bool(verify_hs_naive and rname == "default_6_4_z2p0")
                hs_sis = eval_hobolth_stone_on_presampled_bridges(
                    r3_ctx, r4_g, hs_sis_bundle, m_max=m_max, verify_naive_first_cherry=False
                )
                hs_strat = eval_hobolth_stone_on_presampled_bridges(
                    r3_ctx, r4_g, hs_strat_bundle, m_max=m_max, verify_naive_first_cherry=do_naive_chk
                )

                act_8a = len(r4_g["active_pairs"] & injected_all_8a_pairs)
                act_new_out = len(r4_g["active_pairs"] & newly_constructed_pairs)

                regimes_out[rname] = {
                    "n_cand_undir": r4_g["n_cand_undir"],
                    "n_active_undir": r4_g["n_active_undir"],
                    "cand_undir_per_site": r4_g["cand_undir_per_site"],
                    "active_undir_per_site": r4_g["active_undir_per_site"],
                    "relu_pruned_frac": r4_g["relu_pruned_frac"],
                    "mean_rho_all": r4_g["mean_rho_all"],
                    "mean_rho_coupled": r4_g["mean_rho_coupled"],
                    "n_coupled_sites": r4_g["n_coupled_sites"],
                    "mean_J_fro_cand": r4_g["mean_J_fro_cand"],
                    "mean_J_fro_active": r4_g["mean_J_fro_active"],
                    "max_sym_err": r4_g["max_sym_err"],
                    "active_8A_contacts": act_8a,
                    "active_8A_contact_recall": float(act_8a / n_true_8a) if n_true_8a > 0 else None,
                    "active_newly_constructed_outside_wide": act_new_out,
                    "hobolth_stone_disjoint_sister_cherries": hs_sis,
                    "hobolth_stone_stratified_16_cherries": hs_strat,
                }

            check2_res = {
                "c_tree_used": c_tree_use,
                "n_true_lr_8A_contacts": n_true_8a,
                "n_8A_already_in_default": n_already_in_def,
                "n_8A_added_from_wide_cache": n_from_wide_cache,
                "n_8A_newly_constructed_outside_wide": n_newly_constructed_outside_wide,
                "regimes": regimes_out,
            }

        if device.type == "mps":
            torch.mps.empty_cache()

        return {
            "label": label_id,
            "gene_id": bundle["gene_id"],
            "L_core": L,
            "L_folded": int(fold_end - fold_start),
            "fold_range": [int(fold_start), int(fold_end)],
            "wt_plddt": pdb_info["mean_plddt"],
            "is_native_folded_plddt_ge_75": is_native_plddt75,
            "recall": recall_res,
            "cosub": cosub_res,
            "check2": check2_res,
        }

    # --- Execute on TPK1 & FOXP3 (both cached Forkhead [336:421] and full-length [0:431]) ---
    print("\n=== Evaluating Case-Study Proteins: TPK1 (L=243) & FOXP3 (Forkhead [336:421] + Full [0:431]) ===", flush=True)
    tpk1_res = process_single_gene(
        "tpk1", case_records["tpk1"], 0, 243, True, run_check2=True, use_1param_c_r3=True, verify_hs_naive=True
    )
    foxp3_fk_res = process_single_gene(
        "foxp3_forkhead_cached", case_records["foxp3"], 336, 421, True, run_check2=True, use_1param_c_r3=True, verify_hs_naive=False
    )
    foxp3_full_res = process_single_gene(
        "foxp3_full_length", case_records["foxp3"], 0, 431, None, run_check2=True, use_1param_c_r3=True, verify_hs_naive=False
    )

    # Gate 2 Check: Verify bit-exact parity with locked eval_sparsej_all.json on TPK1 and FOXP3
    tpk1_hs_ref = float(eval_sj["part1_tpk1_foxp3"]["tpk1"]["rung4_hobolth_stone_path_integral"]["r4_hobolth_stone_delta_total_nats"])
    foxp3_hs_ref = float(eval_sj["part1_tpk1_foxp3"]["foxp3"]["rung4_hobolth_stone_path_integral"]["r4_hobolth_stone_delta_total_nats"])
    tpk1_hs_got = float(
        tpk1_res["check2"]["regimes"]["default_6_4_z2p0"]["hobolth_stone_stratified_16_cherries"]["r4_hobolth_stone_delta_total_nats"]
    )
    foxp3_hs_got = float(
        foxp3_full_res["check2"]["regimes"]["default_6_4_z2p0"]["hobolth_stone_stratified_16_cherries"]["r4_hobolth_stone_delta_total_nats"]
    )
    inc_vs_naive_err = float(
        tpk1_res["check2"]["regimes"]["default_6_4_z2p0"]["hobolth_stone_stratified_16_cherries"]["max_incremental_vs_naive_err_nats"]
    )
    print(
        f"  [Gate 2 Parity] TPK1 HS dLogL={tpk1_hs_got:+.6f} (ref={tpk1_hs_ref:+.6f}, |diff|={abs(tpk1_hs_got-tpk1_hs_ref):.2e}, "
        f"inc_vs_naive={inc_vs_naive_err:.2e}) | FOXP3 HS dLogL={foxp3_hs_got:+.6f} (ref={foxp3_hs_ref:+.6f}, |diff|={abs(foxp3_hs_got-foxp3_hs_ref):.2e})",
        flush=True,
    )
    assert inc_vs_naive_err < 1e-10, f"Incremental HS parity failed: {inc_vs_naive_err}"
    assert abs(tpk1_hs_got - tpk1_hs_ref) < 1e-5, f"TPK1 HS ref mismatch: {tpk1_hs_got} vs {tpk1_hs_ref}"
    assert abs(foxp3_hs_got - foxp3_hs_ref) < 1e-5, f"FOXP3 HS ref mismatch: {foxp3_hs_got} vs {foxp3_hs_ref}"

    for cname, cres in (("TPK1 [0:243]", tpk1_res), ("FOXP3_Forkhead [336:421]", foxp3_fk_res), ("FOXP3_Full [0:431]", foxp3_full_res)):
        r8 = cres["recall"]["thresholds"]["ca_lt_8A"]
        print(
            f"  [{cname:<24s}] <8A CA={r8['n_true_lr_contacts']:3d} | recall: tight={r8['graphs']['tight_3_2_z2p5']['recall']*100:5.1f}% "
            f"def={r8['graphs']['default_6_4_z2p0']['recall']*100:5.1f}% wide={r8['graphs']['wide_cache_16_8_z1p5']['recall']*100:5.1f}% | "
            f"SisCherry dLogL: tight={cres['check2']['regimes']['tight_3_2_z2p5']['hobolth_stone_disjoint_sister_cherries']['r4_hobolth_stone_delta_total_nats']:+6.2f} "
            f"def={cres['check2']['regimes']['default_6_4_z2p0']['hobolth_stone_disjoint_sister_cherries']['r4_hobolth_stone_delta_total_nats']:+6.2f} "
            f"wide={cres['check2']['regimes']['wide_cache_16_8_z1p5']['hobolth_stone_disjoint_sister_cherries']['r4_hobolth_stone_delta_total_nats']:+6.2f} "
            f"inj_prx={cres['check2']['regimes']['injected_100pct_8A_pdb_proxy']['hobolth_stone_disjoint_sister_cherries']['r4_hobolth_stone_delta_total_nats']:+6.2f} "
            f"inj_cb={cres['check2']['regimes']['injected_100pct_8A_exact_cbar']['hobolth_stone_disjoint_sister_cherries']['r4_hobolth_stone_delta_total_nats']:+6.2f}",
            flush=True,
        )

    # --- Execute across all 30 unseen <30%-ID test genes (Check 1 on all 30, Check 2 on the 17 WT pLDDT >= 75) ---
    print("\n=== Evaluating 30 Unseen <30%-ID Test Genes (Check 1 on All 30; Check 2 on 17 WT pLDDT >= 75) ===", flush=True)
    test30_results: List[dict] = []
    for idx_g, gid in enumerate(ordered_30_gids):
        gm = gene_meta_30[gid]
        f_st, f_en = int(gm["fold_codon_range"][0]), int(gm["fold_codon_range"][1])
        is_nat = bool(gm["wt"]["is_native_folded_plddt_ge_75"])
        gres = process_single_gene(
            gid,
            raw_30_bundles[gid],
            f_st,
            f_en,
            is_nat,
            run_check2=is_nat,
            use_1param_c_r3=False,
            verify_hs_naive=False,
        )
        test30_results.append(gres)
        print(
            f"  [Test {idx_g+1:2d}/30] {gid:<34s} L={gres['L_core']:3d} pLDDT={gres['wt_plddt']:5.2f} (nat75={str(is_nat):<5s}) "
            f"elapsed={time.time()-t_start:.1f}s",
            flush=True,
        )

    # Free ESM-2 & raw HyphAeon before Check 2B CPD sweep
    del esm2_model, aeon_raw
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print(
        f"\n  [Gate 1 Feature Parity Across Cached Edges] max|C_bar diff|={max_feat_parity_err['cbar']:.2e}, "
        f"max|aeon_z diff|={max_feat_parity_err['aeon_z']:.2e}, max|phylo_z diff|={max_feat_parity_err['phylo_z']:.2e}, "
        f"max|sigma_edge diff|={max_feat_parity_err['sigma_edge']:.2e}",
        flush=True,
    )
    assert max_feat_parity_err["cbar"] < 1e-4
    assert max_feat_parity_err["aeon_z"] < 1e-5
    assert max_feat_parity_err["phylo_z"] < 1e-5
    assert max_feat_parity_err["sigma_edge"] < 1e-5
    assert pdb_seq_verified_count == 33  # 30 test + TPK1 + FOXP3_forkhead + FOXP3_full

    # Aggregate Check 1 results
    native17_results = [g for g in test30_results if g["is_native_folded_plddt_ge_75"]]
    assert len(native17_results) == 17

    recall_17 = aggregate_3d_contact_recalls([g["recall"] for g in native17_results], GRAPH_RECALL_NAMES)
    recall_30 = aggregate_3d_contact_recalls([g["recall"] for g in test30_results], GRAPH_RECALL_NAMES)

    cosub_30 = finalize_cosub_bucket_stats([g["cosub"] for g in test30_results])
    cosub_17 = finalize_cosub_bucket_stats([g["cosub"] for g in native17_results])
    cosub_tpk1 = finalize_cosub_bucket_stats([tpk1_res["cosub"]])
    cosub_foxp3 = finalize_cosub_bucket_stats([foxp3_full_res["cosub"]])

    # Aggregate Check 2 results across the 17 natively folded unseen test proteins
    def aggregate_check2_genes(glist: List[dict]) -> dict:
        n_g = len(glist)
        tot_8a = sum(g["check2"]["n_true_lr_8A_contacts"] for g in glist)
        tot_in_def = sum(g["check2"]["n_8A_already_in_default"] for g in glist)
        tot_in_wide = sum(g["check2"]["n_8A_added_from_wide_cache"] for g in glist)
        tot_new_out = sum(g["check2"]["n_8A_newly_constructed_outside_wide"] for g in glist)

        reg_agg = {}
        for rname in CHECK2_REGIMES:
            r_list = [g["check2"]["regimes"][rname] for g in glist]
            sis_list = [r["hobolth_stone_disjoint_sister_cherries"] for r in r_list]
            str_list = [r["hobolth_stone_stratified_16_cherries"] for r in r_list]

            tot_sis_d = sum(s["r4_hobolth_stone_delta_total_nats"] for s in sis_list)
            tot_sis_obs = sum(s["n_cherry_codon_obs"] for s in sis_list)
            tot_str_d = sum(s["r4_hobolth_stone_delta_total_nats"] for s in str_list)
            tot_str_obs = sum(s["n_cherry_codon_obs"] for s in str_list)

            tot_act_8a = sum(r["active_8A_contacts"] for r in r_list)
            tot_act_new = sum(r["active_newly_constructed_outside_wide"] for r in r_list)

            reg_agg[rname] = {
                "mean_cand_undir_per_site": float(np.mean([r["cand_undir_per_site"] for r in r_list])),
                "mean_active_undir_per_site": float(np.mean([r["active_undir_per_site"] for r in r_list])),
                "mean_relu_pruned_frac": float(np.mean([r["relu_pruned_frac"] for r in r_list])),
                "mean_rho_all": float(np.mean([r["mean_rho_all"] for r in r_list])),
                "mean_rho_coupled": float(np.mean([r["mean_rho_coupled"] for r in r_list])),
                "mean_J_fro_cand": float(np.mean([r["mean_J_fro_cand"] for r in r_list])),
                "mean_J_fro_active": float(np.mean([r["mean_J_fro_active"] for r in r_list])),
                "pooled_active_8A_contact_recall": float(tot_act_8a / tot_8a) if tot_8a > 0 else None,
                "active_newly_constructed_outside_wide": int(tot_act_new),
                "frac_newly_constructed_active": float(tot_act_new / tot_new_out) if tot_new_out > 0 else None,
                "disjoint_sister_cherries_hs": {
                    "n_bridges": args.n_bridges,
                    "total_cherry_codon_obs": int(tot_sis_obs),
                    "total_delta_logl_nats": float(tot_sis_d),
                    "pooled_delta_logl_per_codon": float(tot_sis_d / max(tot_sis_obs, 1)),
                    "mean_gene_delta_logl_nats": float(np.mean([s["r4_hobolth_stone_delta_total_nats"] for s in sis_list])),
                    "median_gene_delta_logl_nats": float(np.median([s["r4_hobolth_stone_delta_total_nats"] for s in sis_list])),
                    "mean_gene_delta_logl_per_codon": float(np.mean([s["r4_hobolth_stone_delta_per_codon"] for s in sis_list])),
                    "n_genes_positive_delta_logl": int(sum(1 for s in sis_list if s["r4_hobolth_stone_delta_total_nats"] > 0.0)),
                    "mean_ESS": float(np.mean([s["mean_ESS"] for s in sis_list])),
                    "median_ESS": float(np.median([s["mean_ESS"] for s in sis_list])),
                },
                "stratified_16_cherries_hs": {
                    "n_bridges": args.n_bridges,
                    "total_cherry_codon_obs": int(tot_str_obs),
                    "total_delta_logl_nats": float(tot_str_d),
                    "pooled_delta_logl_per_codon": float(tot_str_d / max(tot_str_obs, 1)),
                    "mean_gene_delta_logl_nats": float(np.mean([s["r4_hobolth_stone_delta_total_nats"] for s in str_list])),
                    "median_gene_delta_logl_nats": float(np.median([s["r4_hobolth_stone_delta_total_nats"] for s in str_list])),
                    "mean_gene_delta_logl_per_codon": float(np.mean([s["r4_hobolth_stone_delta_per_codon"] for s in str_list])),
                    "n_genes_positive_delta_logl": int(sum(1 for s in str_list if s["r4_hobolth_stone_delta_total_nats"] > 0.0)),
                    "mean_ESS": float(np.mean([s["mean_ESS"] for s in str_list])),
                    "median_ESS": float(np.median([s["mean_ESS"] for s in str_list])),
                },
            }

        return {
            "n_genes": n_g,
            "total_true_lr_8A_contacts": int(tot_8a),
            "total_8A_already_in_default": int(tot_in_def),
            "total_8A_added_from_wide_cache": int(tot_in_wide),
            "total_8A_newly_constructed_outside_wide": int(tot_new_out),
            "regimes": reg_agg,
        }

    check2_native17_summary = aggregate_check2_genes(native17_results)

    # --- Execute Check 2B: Mammalian CPD Graph-Width Sweep ---
    cpd_sweep_res = run_cpd_graph_width_sweep(
        data_dir, esm_k4_dir, Path(args.clinvar), r3_model, r4_head, cal, m_max, device
    )

    # Gate 4 Check: Verify exact baseline reproduction of eval_sparsej_all.json under default (6,4,z>=2.0)
    def_cpd_480 = cpd_sweep_res["regimes"]["default_6_4_z2p0"]["all_splits_480"]["vs_hg38"]
    def_cpd_28 = cpd_sweep_res["regimes"]["default_6_4_z2p0"]["test_split_lt30pct_28"]["vs_hg38"]
    ref_cpd_480 = eval_sj["part3_clinvar_and_cpd"]["cpd_epistatic_rescue"]["all_splits"]["pathogenic_cpd"]["vs_hg38"]
    ref_cpd_28 = eval_sj["part3_clinvar_and_cpd"]["cpd_epistatic_rescue"]["test_split_lt30pct"]["pathogenic_cpd"]["vs_hg38"]
    assert def_cpd_480["n"] == ref_cpd_480["n"] and def_cpd_480["n_pos"] == ref_cpd_480["n_pos"], f"Gate 4 all-CPD mismatch: {def_cpd_480} vs {ref_cpd_480}"
    assert def_cpd_28["n"] == ref_cpd_28["n"] and def_cpd_28["n_pos"] == ref_cpd_28["n_pos"], f"Gate 4 test-CPD mismatch: {def_cpd_28} vs {ref_cpd_28}"

    # Print concise summary to stdout
    print("\n================ CHECK 1 SUMMARY: 3D CONTACT RECALL (17 Native Folded WT pLDDT>=75) ================", flush=True)
    for tname, _, _ in DIST_SPECS:
        tr = recall_17["thresholds"][tname]
        print(
            f"  {tname:<12s} (n={tr['total_true_lr_contacts']:4d}) | "
            f"tight(3,2)={tr['graphs']['tight_3_2_z2p5']['pooled_recall']*100:5.1f}% | "
            f"default(6,4)={tr['graphs']['default_6_4_z2p0']['pooled_recall']*100:5.1f}% "
            f"(act={tr['graphs']['default_6_4_z2p0_active']['pooled_recall']*100:5.1f}%) | "
            f"wide(16,8)={tr['graphs']['wide_cache_16_8_z1p5']['pooled_recall']*100:5.1f}%",
            flush=True,
        )

    print("\n================ CHECK 1 SUMMARY: SISTER-CHERRY CO-SUBSTITUTION PARTITION (30 Unseen Test Genes) ================", flush=True)
    for bk in (
        "bucket1_default_6_4_z2p0",
        "bucket1a_default_active_J_gt_0",
        "bucket2_wide_only_tail_16_8_minus_6_4",
        "bucket3_outside_wide",
    ):
        b = cosub_30["buckets"][bk]
        print(
            f"  {bk:<38s} | pairs={b['n_lr_pairs']:7d} ({b['frac_of_all_lr_pairs']*100:5.2f}%) | "
            f"p_both={b['p_both']:.5f} p_ind={b['p_indep_site_marginal']:.5f} ratio={b['excess_ratio_p_both_over_p_indep']:.3f}x "
            f"(rel_out={b['excess_ratio_relative_to_outside_wide']:.3f}x, branch_adj={b['excess_ratio_cherry_branch_adj']:.3f}x) | "
            f"raw_exc={b['excess_events_obs_minus_exp']:+9.1f} | adj_exc={b['excess_events_cherry_branch_adj']:+8.1f}",
            flush=True,
        )

    print("\n================ CHECK 2 SUMMARY: 17 NATIVELY FOLDED TEST GENES (n_bridges=64) ================", flush=True)
    for rname in CHECK2_REGIMES:
        rg = check2_native17_summary["regimes"][rname]
        hs_s = rg["disjoint_sister_cherries_hs"]
        hs_16 = rg["stratified_16_cherries_hs"]
        print(
            f"  {rname:<30s} | cand={rg['mean_cand_undir_per_site']:5.2f}/site act={rg['mean_active_undir_per_site']:4.2f}/site "
            f"(prune={rg['mean_relu_pruned_frac']*100:4.1f}%) rho_c={rg['mean_rho_coupled']:.3f} | "
            f"SisCherry dLogL={hs_s['total_delta_logl_nats']:+7.2f} ({hs_s['pooled_delta_logl_per_codon']:+.5f}/cod, ESS={hs_s['mean_ESS']:4.1f}) | "
            f"Strat16 dLogL={hs_16['total_delta_logl_nats']:+7.2f} ({hs_16['pooled_delta_logl_per_codon']:+.5f}/cod, ESS={hs_16['mean_ESS']:4.1f})",
            flush=True,
        )

    payload = {
        "audit": "sparsej_candidate_graph_coverage_and_3d_contact_injection_zero_retraining",
        "elapsed_sec": round(time.time() - t_start, 1),
        "r3_ckpt": args.r3_ckpt,
        "r4_ckpt": args.r4_ckpt,
        "r4_cfg": r4_cfg,
        "calib": cal,
        "m_max": m_max,
        "verification_gates": {
            "gate1_edge_feat_max_abs_diff": max_feat_parity_err,
            "gate2_incremental_vs_naive_hs_err_nats": inc_vs_naive_err,
            "gate2_tpk1_hs_delta_nats_got_vs_ref": [tpk1_hs_got, tpk1_hs_ref],
            "gate2_foxp3_hs_delta_nats_got_vs_ref": [foxp3_hs_got, foxp3_hs_ref],
            "gate3_wt_pdb_exact_sequence_matches": pdb_seq_verified_count,
            "gate4_default_cpd_480_and_28_reproduced": True,
        },
        "injected_edge_feature_specification": {
            "in_default_or_wide_cache": "Exact cached 6-element edge_feat from esm2_k4_{shard} preserved unmodified.",
            "outside_wide_cache_injected_100pct_8A_pdb_proxy": [
                "f0: exp(-max(0.0, d_ca - 6.0) / 2.0) in (0.3679, 1.0] from cached float32 ESMFold WT PDB C-alpha distance d_ca < 8.0 A",
                "f1: 0.0 (long-range indicator: |i - j| >= 5 and |core_pos[i] - core_pos[j]| >= 5)",
                "f2: log(1 + |core_pos[i] - core_pos[j]|) (equals log(1 + |i - j|) on all contiguous alignments)",
                "f3: clip(z_aeon[i, j], -5.0, 10.0) / 5.0 (bit-exact tree-whitened pretrained HyphAeon APC z-score / 5)",
                "f4: clip(z_phylo[i, j], -5.0, 10.0) / 5.0 (bit-exact tree-whitened MSA one-hot APC z-score / 5)",
                "f5: 0.5 * (mean_a(sigma_esm[i]) + mean_a(sigma_esm[j])) (bit-exact across-medoid ESM-2 uncertainty)",
            ],
            "outside_wide_cache_injected_100pct_8A_exact_cbar": (
                "Identical f1..f5, with f0 = C_bar[i, j] from exact float32 K=4 ACL-weighted medoid ESM-2 (650M) contact map."
            ),
        },
        "check1_structural_contact_recall": {
            "unseen_17_native_folded_wt_plddt_ge_75": recall_17,
            "unseen_30_all_test_genes": recall_30,
            "tpk1": tpk1_res["recall"],
            "foxp3_forkhead_cached_336_421": foxp3_fk_res["recall"],
            "foxp3_full_length_0_431": foxp3_full_res["recall"],
            "per_gene_30_test": [
                {
                    "gene_id": g["gene_id"],
                    "L_core": g["L_core"],
                    "L_folded": g["L_folded"],
                    "fold_range": g["fold_range"],
                    "wt_plddt": g["wt_plddt"],
                    "is_native_folded_plddt_ge_75": g["is_native_folded_plddt_ge_75"],
                    "recall": g["recall"],
                }
                for g in test30_results
            ],
        },
        "check1_outside_E_cosubstitution_and_apc_audit": {
            "unseen_30_all_test_genes": cosub_30,
            "unseen_17_native_folded_wt_plddt_ge_75": cosub_17,
            "tpk1": cosub_tpk1,
            "foxp3": cosub_foxp3,
            "per_gene_30_test": [
                {
                    "gene_id": g["gene_id"],
                    "L_core": g["L_core"],
                    "wt_plddt": g["wt_plddt"],
                    "is_native_folded_plddt_ge_75": g["is_native_folded_plddt_ge_75"],
                    "n_disjoint_cherries": g["cosub"]["n_disjoint_cherries"],
                    "n_lr_pairs_total": g["cosub"]["n_lr_pairs_total"],
                    "buckets_raw": g["cosub"]["buckets_raw"],
                    "apc_tail": g["cosub"]["apc_tail"],
                }
                for g in test30_results
            ],
        },
        "check2_zero_retraining_graph_sweep_and_3d_injection": {
            "n_bridges": args.n_bridges,
            "unseen_17_native_folded_wt_plddt_ge_75": check2_native17_summary,
            "tpk1": {
                "gene_id": tpk1_res["gene_id"],
                "L_core": tpk1_res["L_core"],
                "wt_plddt": tpk1_res["wt_plddt"],
                **tpk1_res["check2"],
            },
            "foxp3_forkhead_cached_336_421_injection": {
                "gene_id": foxp3_fk_res["gene_id"],
                "L_core": foxp3_fk_res["L_core"],
                "fold_range": foxp3_fk_res["fold_range"],
                "wt_plddt": foxp3_fk_res["wt_plddt"],
                **foxp3_fk_res["check2"],
            },
            "foxp3_full_length_0_431_injection": {
                "gene_id": foxp3_full_res["gene_id"],
                "L_core": foxp3_full_res["L_core"],
                "fold_range": foxp3_full_res["fold_range"],
                "wt_plddt": foxp3_full_res["wt_plddt"],
                **foxp3_full_res["check2"],
            },
            "per_gene_17_native_folded_test": [
                {
                    "gene_id": g["gene_id"],
                    "L_core": g["L_core"],
                    "L_folded": g["L_folded"],
                    "fold_range": g["fold_range"],
                    "wt_plddt": g["wt_plddt"],
                    **g["check2"],
                }
                for g in native17_results
            ],
            "mammalian_cpd_rescue_graph_sweep": cpd_sweep_res,
        },
    }

    out_path = Path(args.out_json)
    write_json_atomic(payload, out_path)
    print(f"\nSAVED complete Sparse-J graph coverage audit to {out_path} in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
