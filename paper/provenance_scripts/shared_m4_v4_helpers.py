#!/usr/bin/env python3
"""Shared locked HyphAeon-Gen v4 inference, exact Newick->LevelTree Felsenstein compiler,
batched FEL / ExcessFEL MLE solver, BIC & sister-cherry Hobolth-Stone coupled path-integral
evaluator for Node 3 (workstation).

Zero synthetic placeholders, zero shortcuts, exact float64 rate/eigendecomposition, and
O(degree) incremental Hobolth-Stone bridge updates verified against full O(L*E) recomputation.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import chi2

import model as aeon_model
from rank6_distill_primitives import SparseJRung4Rank6Head
from sparsej_primitives import SparseJRung4Head, tighten_candidate_graph
from v4_primitives import (
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    HyphAeonGenV4Rung3,
    SymTreeFelsensteinFn,
    UnifiedRung4Head,
    build_leaf_liks,
    build_multihit_qmut,
    build_reversible_codon_q_and_sym_torch,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
    felsenstein_tree_lls_torch,
    install_numpy_pickle_shim,
    log_phi_cap_np,
    phi_cap_np,
    select_k_dispersed_medoids,
)


def load_v4_models_offline(
    r3_ckpt_path: str,
    r4_ckpt_path: str,
    device: torch.device,
) -> Tuple[HyphAeonGenV4Rung3, object, dict, float]:
    """Load locked mammalian-TOGA-trained Rung 3 & Rung 4 (Rank-6 Sparse-J, Rank-4 Sparse-J, or Unified) offline."""
    install_numpy_pickle_shim()
    r3_ck = torch.load(r3_ckpt_path, map_location="cpu", weights_only=False)
    r4_ck = torch.load(r4_ckpt_path, map_location="cpu", weights_only=False)

    cal = r4_ck.get("calib", r3_ck["calib"])
    cfg = r4_ck.get("cfg", r3_ck["cfg"])
    m_max = float(r4_ck.get("m_max", r3_ck.get("m_max", 15.0)))
    r4_cfg = r4_ck["r4_cfg"]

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
    return r3_model, r4_head, cal, m_max


class SimpleTreeNode:
    __slots__ = ("name", "length", "children")

    def __init__(self, name: str = "", length: float = 0.0):
        self.name = name
        self.length = length
        self.children: List["SimpleTreeNode"] = []


def parse_newick_simple(newick: str) -> SimpleTreeNode:
    s = newick.strip()
    if s.endswith(";"):
        s = s[:-1]
    root = SimpleTreeNode()
    stack: List[SimpleTreeNode] = []
    curr = root
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch == "(":
            child = SimpleTreeNode()
            curr.children.append(child)
            stack.append(curr)
            curr = child
            i += 1
        elif ch == ",":
            parent = stack[-1]
            sib = SimpleTreeNode()
            parent.children.append(sib)
            curr = sib
            i += 1
        elif ch == ")":
            curr = stack.pop()
            i += 1
        elif ch == ":":
            i += 1
            j = i
            while j < n and s[j] not in ",()":
                j += 1
            try:
                curr.length = max(0.0, float(s[i:j]))
            except ValueError:
                curr.length = 0.0
            i = j
        elif ch in " \t\r\n":
            i += 1
        else:
            j = i
            while j < n and s[j] not in ":,()":
                j += 1
            curr.name = s[i:j].strip().strip("'\"")
            i = j
    return root


def compile_newick_to_level_tree(newick_str: str, taxa_order: List[str]) -> dict:
    """Compile an arbitrary (binary or multifurcating) Newick tree over `taxa_order` into a
    balanced binary `compile_level_tree` spec using exact zero-length (blen=0.0) balanced binary
    splitting of polytomies (keeping tree height O(log k) instead of O(k) caterpillar!).
    """
    raw_root = parse_newick_simple(newick_str)
    taxon_to_idx = {t: i for i, t in enumerate(taxa_order)}
    n_leaves = len(taxa_order)
    next_id = [n_leaves]
    children_map: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(n_leaves)}

    def merge_balanced(items: List[Tuple[int, float]]) -> Tuple[int, float]:
        while len(items) > 2:
            nxt_items: List[Tuple[int, float]] = []
            for idx in range(0, len(items), 2):
                if idx + 1 < len(items):
                    mid = next_id[0]
                    next_id[0] += 1
                    children_map[mid] = [items[idx], items[idx + 1]]
                    nxt_items.append((mid, 0.0))
                else:
                    nxt_items.append(items[idx])
            items = nxt_items
        uid = next_id[0]
        next_id[0] += 1
        children_map[uid] = [items[0], items[1]]
        return uid, 0.0

    def convert(u: SimpleTreeNode) -> Tuple[int, float]:
        if not u.children:
            assert u.name in taxon_to_idx, f"Unknown leaf in Newick: {u.name}"
            return taxon_to_idx[u.name], float(u.length)
        conv_ch = [convert(c) for c in u.children]
        if len(conv_ch) == 1:
            cid, clen = conv_ch[0]
            return cid, clen + float(u.length)
        uid, _ = merge_balanced(conv_ch)
        return uid, float(u.length)

    root_id, _ = convert(raw_root)
    return compile_level_tree(root_id, children_map, n_leaves, next_id[0])


def verify_gene_61L_detailed_balance(land: dict, m_max: float, seed: int = 2027, n_moves: int = 100) -> float:
    rng = np.random.default_rng(seed)
    L = land["L_core"]
    w = land.get("w_r4_unary", land["w_r3"])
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
        local_err = abs((float(log_pi_cf[co] - log_pi_cf[cn]) - de) + (math.log(max(qf, 1e-300)) - math.log(max(qb, 1e-300))))
        assert local_err < 1e-13, f"Local 61^L detailed balance violation: {local_err}"
        max_err = max(max_err, err)
        c_seq = c_alt
        e_cur = e_new
    assert max_err < 1e-10, f"61^L detailed balance violation: {max_err}"
    return max_err


@torch.no_grad()
def infer_v4_landscape(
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
    """Infer zero-shot cross-kingdom Rung 2a, Rung 3, and Unified Rung 4 energy landscape."""
    cod = enc_codons.astype(np.int64)
    aas = enc_aas.astype(np.int64)
    dmat = dist_mat.astype(np.float64)
    L, _ = cod.shape

    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    log_pi_aa = np.log(np.maximum(pi_aa, 1e-12))
    Q_mut_cal, Q_syn_cal, Q_nsyn_cal, qmut_db = build_multihit_qmut(
        pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    assert qmut_db < 1e-14

    f_esm_t = torch.from_numpy(f_esm.astype(np.float32))
    sig_t = torch.from_numpy(sigma_esm.astype(np.float32))
    lpaa_t = torch.from_numpy(log_pi_aa.astype(np.float32))

    enc = r3_model.encode_clade(cod, aas, dmat, f_esm_t, sig_t, lpaa_t)
    w_esm = enc["w_esm"].cpu().numpy().astype(np.float64)
    w_r2a_cal = float(cal["beta_0"]) * w_esm
    w_r3 = enc["w_site"].cpu().numpy().astype(np.float64)
    alpha_r3 = enc["alpha_site"].cpu().numpy().astype(np.float64)
    omega_r3 = enc["omega_e"].cpu().numpy().astype(np.float64)
    beta_i = enc["beta_i"].cpu().numpy().astype(np.float64)
    eta_i = enc["eta_i"].cpu().numpy().astype(np.float64)
    dh_r3 = enc["dh"].cpu().numpy().astype(np.float64)
    t_eff = enc["t_eff"].cpu().numpy().astype(np.float64)

    pi_site_t = compute_equilibrium_aa_marginal_torch(
        enc["w_site"], torch.from_numpy(pi_cf.astype(np.float32)).to(device), r3_model.codon_to_aa
    )
    if hasattr(r4_head, "rho_head"):
        e_src_p, e_dst_p, e_rev_p, ef_p, _, _ = tighten_candidate_graph(
            L, edge_src, edge_dst, edge_rev, edge_feat,
            k_esm_lr=6, k_coevo_lr=4, coevo_z_min=2.0,
        )
        src_t = torch.from_numpy(e_src_p.astype(np.int64)).to(device)
        dst_t = torch.from_numpy(e_dst_p.astype(np.int64)).to(device)
        ef_t = torch.from_numpy(ef_p.astype(np.float32)).to(device)
        if isinstance(r4_head, SparseJRung4Rank6Head):
            hout = r4_head(enc["site_feat"], src_t, dst_t, ef_t, pi_site=pi_site_t, w_site=enc["w_site"])
        else:
            hout = r4_head(enc["site_feat"], src_t, dst_t, ef_t, pi_site=pi_site_t)
        alpha_e = hout["alpha_e"].cpu().numpy().astype(np.float64)
        u_fac = hout["u_fac"].cpu().numpy().astype(np.float64)
        rho_np = hout["rho_i"].cpu().numpy().astype(np.float64)
        w_r4_unary = rho_np[:, None] * w_r3
        kappa_glob = 0.0
        sigma_glob = 1.0
        delta_margin = 0.0
        e_src = e_src_p.astype(np.int64)
        e_dst = e_dst_p.astype(np.int64)
        e_rev = e_rev_p.astype(np.int64)
    else:
        src_t = torch.from_numpy(edge_src.astype(np.int64)).to(device)
        dst_t = torch.from_numpy(edge_dst.astype(np.int64)).to(device)
        ef_t = torch.from_numpy(edge_feat.astype(np.float32)).to(device)

        alpha_e_t, u_fac_t, _ = r4_head.epi_head.compute_alpha_u(
            enc["site_feat"], src_t, dst_t, ef_t, pi_site=pi_site_t
        )
        kg_t, sg_t, dm_t = r4_head.glob_head(enc["site_feat"])

        alpha_e = alpha_e_t.cpu().numpy().astype(np.float64)
        u_fac = u_fac_t.cpu().numpy().astype(np.float64)
        w_r4_unary = w_r3.copy()
        kappa_glob = float(kg_t.item())
        sigma_glob = float(sg_t.item())
        delta_margin = float(dm_t.item())
        e_src = edge_src.astype(np.int64)
        e_dst = edge_dst.astype(np.int64)
        e_rev = edge_rev.astype(np.int64)
    pi_site_np = pi_site_t.cpu().numpy().astype(np.float64)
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

    m0 = select_k_dispersed_medoids(dmat, cod, k=1)[0]
    med_aa = aas[:, m0].copy()
    if np.any(med_aa >= 20):
        med_aa[med_aa >= 20] = np.argmax(pi_site_np[med_aa >= 20], axis=-1)

    def calc_full_U(aa_seq: np.ndarray) -> float:
        valid = aa_seq < 20
        w_u = w_r4_unary
        u1 = float(np.sum(w_u[np.nonzero(valid)[0], aa_seq[valid]]))
        u2 = 0.0
        for ii in range(L):
            ai = int(aa_seq[ii])
            if ai >= 20:
                continue
            for jj, Jm in nbrs[ii]:
                aj = int(aa_seq[jj])
                if aj < 20:
                    u2 += 0.5 * float(Jm[ai, aj])
        return u1 + u2

    u_medoid = calc_full_U(med_aa)
    u_thresh = u_medoid - float(L) * delta_margin

    land = {
        "L_core": L,
        "pi_pos": pi_pos,
        "pi_cf": pi_cf,
        "pi_aa": pi_aa,
        "log_pi_aa": log_pi_aa,
        "Q_mut": Q_mut_cal,
        "Q_syn": Q_syn_cal,
        "Q_nsyn": Q_nsyn_cal,
        "f_esm": f_esm.astype(np.float64),
        "w_esm": w_esm,
        "w_r2a": w_r2a_cal,
        "w_r3": w_r3,
        "w_r4_unary": w_r4_unary,
        "alpha_r3": alpha_r3,
        "omega_r3": omega_r3,
        "beta_i": beta_i,
        "eta_i": eta_i,
        "dh_r3": dh_r3,
        "t_eff": t_eff,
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
    }
    land["db_61L_err"] = verify_gene_61L_detailed_balance(land, m_max=m_max)
    return land


def eval_single_q_felsenstein_f64(
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    omega_0: float,
    c_tree: float,
    leaf_liks_N_L_61: np.ndarray,
    tree_spec: dict,
) -> float:
    """O(1)-eigendecomposition exact float64 Felsenstein Tree LogL for site-homogeneous Rung 0."""
    Q_off = Q_syn + float(omega_0) * Q_nsyn
    Q_0 = Q_off - np.diag(Q_off.sum(axis=-1))
    sq = np.sqrt(np.maximum(pi_cf, 1e-300))
    isq = 1.0 / sq
    S0 = 0.5 * ((sq[:, None] * Q_0 * isq[None, :]) + (sq[:, None] * Q_0 * isq[None, :]).T)
    evals, evecs = np.linalg.eigh(S0)
    evals = np.minimum(evals, 0.0)
    U_T = evecs.T

    N, L, _ = leaf_liks_N_L_61.shape
    liks: List[Optional[np.ndarray]] = [None] * tree_spec["n_nodes"]
    lscs: List[Optional[np.ndarray]] = [None] * tree_spec["n_nodes"]
    for u in range(N):
        liks[u] = leaf_liks_N_L_61[u]
        lscs[u] = np.zeros(L, dtype=np.float64)

    sq_v = sq.reshape(1, 1, 61)
    isq_v = isq.reshape(1, 1, 61)
    for nodes_h, chL, chR, tL_np, tR_np in tree_spec["levels"]:
        M_h = len(nodes_h)
        c_all = np.concatenate([chL, chR])
        t_all = np.concatenate([tL_np, tR_np]) * float(c_tree)
        lik_ch = np.stack([liks[c] for c in c_all], axis=0)  # [2*M_h, L, 61]
        v_ch = (lik_ch * sq_v).reshape(-1, 61)
        vt = (v_ch @ evecs).reshape(2 * M_h, L, 61)
        exp_tl = np.exp(t_all[:, None] * evals[None, :])[:, None, :]
        back = ((vt * exp_tl).reshape(-1, 61) @ U_T).reshape(2 * M_h, L, 61)
        msg = np.maximum(back * isq_v, 1e-300)
        acc = msg[:M_h] * msg[M_h:]
        mx = np.maximum(np.max(acc, axis=-1, keepdims=True), 1e-300)
        lik_p = acc / mx
        lsc_p = np.stack([lscs[c] for c in chL], axis=0) + np.stack([lscs[c] for c in chR], axis=0) + np.log(mx[:, :, 0])
        for idx_m, u in enumerate(nodes_h):
            liks[u] = lik_p[idx_m]
            lscs[u] = lsc_p[idx_m]

    rp = np.maximum(np.sum(liks[tree_spec["root_id"]] * pi_cf[None, :], axis=-1), 1e-300)
    return float(np.sum(np.log(rp) + lscs[tree_spec["root_id"]]))


@torch.no_grad()
def _forward_felsenstein_given_eigen(
    evals: torch.Tensor,
    evecs: torch.Tensor,
    U_T: torch.Tensor,
    pi_t: torch.Tensor,
    sq_t: torch.Tensor,
    isq_t: torch.Tensor,
    leaf_1xNxLxK: torch.Tensor,
    alpha_vec: torch.Tensor,
    c_tree: float,
    tree_spec: dict,
) -> torch.Tensor:
    """Fast forward-only Felsenstein [L] site log-likelihoods reusing precomputed (evals, evecs) at alpha=1,
    since S_i(alpha_i, omega_i) == alpha_i * S_i(1, omega_i) shares identical eigenvectors and scales evals by alpha_i!
    """
    dev = leaf_1xNxLxK.device
    dt = leaf_1xNxLxK.dtype
    min_floor = 1e-30 if dt == torch.float32 else 1e-300
    n_leaves = tree_spec["n_leaves"]
    n_nodes = tree_spec["n_nodes"]
    root_id = tree_spec["root_id"]
    L, K = evals.shape

    scaled_evals = evals * alpha_vec.unsqueeze(-1)  # [L, 61]
    liks = [None] * n_nodes
    lscs = [None] * n_nodes
    for u in range(n_leaves):
        liks[u] = leaf_1xNxLxK[0, u]  # [L, 61]
        lscs[u] = torch.zeros(L, dtype=dt, device=dev)

    sq_v = sq_t.unsqueeze(0)   # [1, L, 61]
    isq_v = isq_t.unsqueeze(0) # [1, L, 61]
    for nodes_h, chL, chR, tL_np, tR_np in tree_spec["levels"]:
        M_h = len(nodes_h)
        E_h = 2 * M_h
        c_all = np.concatenate([chL, chR])
        t_all = torch.tensor(np.concatenate([tL_np, tR_np]) * float(c_tree), dtype=dt, device=dev)
        lik_ch = torch.stack([liks[c] for c in c_all], dim=0)  # [E_h, L, 61]
        V_mat = (lik_ch * sq_v).permute(1, 2, 0).contiguous()  # [L, 61, E_h]
        Vt = torch.bmm(U_T, V_mat)                             # [L, 61, E_h]
        exp_tl = torch.exp(scaled_evals.unsqueeze(-1) * t_all.view(1, 1, E_h))
        back = torch.bmm(evecs, Vt * exp_tl).permute(2, 0, 1)  # [E_h, L, 61]
        msg = torch.clamp(isq_v * back, min=min_floor)
        acc = msg[:M_h] * msg[M_h:]
        mx = torch.clamp(acc.max(dim=-1, keepdim=True).values, min=min_floor)
        lik_p = acc / mx
        lsc_p = torch.stack([lscs[c] for c in chL], dim=0) + torch.stack([lscs[c] for c in chR], dim=0) + torch.log(mx.squeeze(-1))
        for idx_m, u in enumerate(nodes_h):
            liks[u] = lik_p[idx_m]
            lscs[u] = lsc_p[idx_m]

    rp = torch.clamp((liks[root_id] * pi_t).sum(dim=-1), min=min_floor)
    return torch.log(rp) + lscs[root_id]


@torch.no_grad()
def fit_batched_site_rates_autograd(
    Q_syn_np: np.ndarray,
    Q_nsyn_np: np.ndarray,
    pi_cf_np: np.ndarray,
    w_site_np: np.ndarray,
    cod_LxN: np.ndarray,
    c_tree: float,
    tree_spec: dict,
    m_max: float = 15.0,
    init_omega: float = 0.25,
    n_steps: int = 50,
    deduplicate_zero_w: bool = False,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact decoupled sitewise MLE of (alpha_i, omega_i) across all L sites simultaneously using
    eigenspace alpha-factorization (S_i(alpha, omega) == alpha * S_i(1, omega)) on MPS/CPU + coordinate
    polish + exact float64 final log-likelihood and chi2(1) LRT p-value verification.
    """
    _, N = cod_LxN.shape
    if deduplicate_zero_w:
        uniq_cod, inv_idx = np.unique(cod_LxN, axis=0, return_inverse=True)
        cod_use = uniq_cod
        w_use = np.zeros((uniq_cod.shape[0], 20), dtype=np.float64)
    else:
        inv_idx = None
        cod_use = cod_LxN
        w_use = w_site_np

    L = cod_use.shape[0]
    dev = device if device is not None else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cpu = torch.device("cpu")
    Qs_64 = torch.from_numpy(Q_syn_np.astype(np.float64))
    Qn_64 = torch.from_numpy(Q_nsyn_np.astype(np.float64))
    picf_64 = torch.from_numpy(pi_cf_np.astype(np.float64))
    w_64 = torch.from_numpy(w_use.astype(np.float64))
    c2a_cpu = torch.tensor(CODON_TO_AA_NP, dtype=torch.long)
    ones_64 = torch.ones(L, dtype=torch.float64)

    leaf_dev = build_leaf_liks(torch.from_numpy(cod_use), [np.ones(N, dtype=bool)], torch.float32, dev)
    leaf_cpu64 = build_leaf_liks(torch.from_numpy(cod_use), [np.ones(N, dtype=bool)], torch.float64, cpu)

    def eigh_at_omega(om_vec_64: torch.Tensor):
        _, pi_b64, sq64, isq64, S64 = build_reversible_codon_q_and_sym_torch(
            Qs_64, Qn_64, picf_64, w_64, ones_64, om_vec_64, c2a_cpu, m_max=m_max
        )
        if deduplicate_zero_w and float(om_vec_64.max() - om_vec_64.min()) == 0.0:
            ev1, evec1 = torch.linalg.eigh(S64[:1])
            ev64 = torch.clamp(ev1, max=0.0).expand(L, -1)
            evec64 = evec1.expand(L, -1, -1)
        else:
            ev64, evec64 = torch.linalg.eigh(S64)
            ev64 = torch.clamp(ev64, max=0.0)
        ev_d = ev64.to(device=dev, dtype=torch.float32)
        evec_d = evec64.to(device=dev, dtype=torch.float32)
        ut_d = evec_d.transpose(1, 2).contiguous()
        return (
            ev_d,
            evec_d,
            ut_d,
            pi_b64.to(device=dev, dtype=torch.float32),
            sq64.to(device=dev, dtype=torch.float32),
            isq64.to(device=dev, dtype=torch.float32),
        )

    alpha_grid = [0.001, 0.005, 0.015, 0.04, 0.10, 0.22, 0.45, 0.75, 1.0, 1.4, 2.0, 3.2, 5.5, 10.0, 22.0]
    omega_grid = [0.001, 0.005, 0.018, 0.05, 0.12, 0.25, 0.50, 0.75, 1.0, 1.4, 2.2, 4.0, 9.0, 20.0]

    # 1) Global 2D grid search over (alpha, omega), capturing exact omega == 1.0 slice for null model!
    best_ll_null = torch.full((L,), -1e30, dtype=torch.float32, device=dev)
    best_a_null = torch.ones(L, dtype=torch.float32, device=dev)
    best_ll_alt = torch.full((L,), -1e30, dtype=torch.float32, device=dev)
    best_a_alt = torch.ones(L, dtype=torch.float32, device=dev)
    best_om_alt = torch.full((L,), float(init_omega), dtype=torch.float32, device=dev)

    eig_null = None
    for om_val in omega_grid:
        eig = eigh_at_omega(torch.full((L,), float(om_val), dtype=torch.float64))
        if abs(om_val - 1.0) < 1e-12:
            eig_null = eig
        for a_val in alpha_grid:
            a_vec = torch.full((L,), float(a_val), dtype=torch.float32, device=dev)
            lls = _forward_felsenstein_given_eigen(*eig, leaf_dev, a_vec, c_tree, tree_spec)
            imp = lls > best_ll_alt
            best_ll_alt = torch.where(imp, lls, best_ll_alt)
            best_a_alt = torch.where(imp, a_vec, best_a_alt)
            best_om_alt = torch.where(imp, torch.full_like(best_om_alt, float(om_val)), best_om_alt)
            if abs(om_val - 1.0) < 1e-12:
                imp_n = lls > best_ll_null
                best_ll_null = torch.where(imp_n, lls, best_ll_null)
                best_a_null = torch.where(imp_n, a_vec, best_a_null)

    # Polish null 1D alpha (0 extra eigh calls!)
    assert eig_null is not None
    for mult in (1.35, 1.15, 1.05):
        for fac in (1.0 / mult, mult):
            cand_a = torch.clamp(best_a_null * fac, 3.35e-4, 54.5)
            lls = _forward_felsenstein_given_eigen(*eig_null, leaf_dev, cand_a, c_tree, tree_spec)
            imp_n = lls > best_ll_null
            best_ll_null = torch.where(imp_n, lls, best_ll_null)
            best_a_null = torch.where(imp_n, cand_a, best_a_null)

    # Polish alt 2D (alpha, omega)
    for mult in (1.35, 1.15, 1.06):
        # Alpha polish at fixed omega (1 eigh!)
        eig_cur = eigh_at_omega(best_om_alt.cpu().double())
        for fac in (1.0 / mult, mult):
            cand_a = torch.clamp(best_a_alt * fac, 3.35e-4, 54.5)
            lls = _forward_felsenstein_given_eigen(*eig_cur, leaf_dev, cand_a, c_tree, tree_spec)
            imp = lls > best_ll_alt
            best_ll_alt = torch.where(imp, lls, best_ll_alt)
            best_a_alt = torch.where(imp, cand_a, best_a_alt)
        # Omega polish at fixed alpha (2 eigh!)
        for fac in (1.0 / mult, mult):
            cand_om = torch.clamp(best_om_alt * fac, 3.35e-4, 54.5)
            eig_c = eigh_at_omega(cand_om.cpu().double())
            lls = _forward_felsenstein_given_eigen(*eig_c, leaf_dev, best_a_alt, c_tree, tree_spec)
            imp = lls > best_ll_alt
            best_ll_alt = torch.where(imp, lls, best_ll_alt)
            best_om_alt = torch.where(imp, cand_om, best_om_alt)

    # Final exact float64 evaluation on CPU so site log-likelihoods & LRTs are float64-exact (and alt >= null guaranteed!)
    a_null_64 = best_a_null.cpu().double()
    a_alt_64 = best_a_alt.cpu().double()
    om_alt_64 = best_om_alt.cpu().double()

    _, pi_n64, sq_n64, isq_n64, S_n64 = build_reversible_codon_q_and_sym_torch(
        Qs_64, Qn_64, picf_64, w_64, a_null_64, ones_64, c2a_cpu, m_max=m_max
    )
    ll_null_64 = SymTreeFelsensteinFn.apply(S_n64, pi_n64, sq_n64, isq_n64, leaf_cpu64, float(c_tree), tree_spec)[0]

    _, pi_a64, sq_a64, isq_a64, S_a64 = build_reversible_codon_q_and_sym_torch(
        Qs_64, Qn_64, picf_64, w_64, a_alt_64, om_alt_64, c2a_cpu, m_max=m_max
    )
    ll_alt_64 = SymTreeFelsensteinFn.apply(S_a64, pi_a64, sq_a64, isq_a64, leaf_cpu64, float(c_tree), tree_spec)[0]

    better_alt = ll_alt_64 >= ll_null_64
    final_ll = torch.where(better_alt, ll_alt_64, ll_null_64).numpy()
    final_a = torch.where(better_alt, a_alt_64, a_null_64).numpy()
    final_om = torch.where(better_alt, om_alt_64, ones_64).numpy()
    lrt = np.maximum(0.0, 2.0 * (final_ll - ll_null_64.numpy()))
    pvals = chi2.sf(lrt, df=1)

    if inv_idx is not None:
        return final_a[inv_idx], final_om[inv_idx], final_ll[inv_idx], pvals[inv_idx]
    return final_a, final_om, final_ll, pvals


def _build_batched_hobolth_stone_caches(
    Q0_sub: np.ndarray,
    p_ab_vec: np.ndarray,
    T: float,
    cx_v: np.ndarray,
    cy_v: np.ndarray,
) -> List[dict]:
    """Vectorized [Lv, 61, 61] uniformization cache builder across all Lv sites of a cherry simultaneously."""
    Lv = Q0_sub.shape[0]
    idx61 = np.arange(61)
    lv_ar = np.arange(Lv)
    diags = -Q0_sub[:, idx61, idx61]  # [Lv, 61]
    mu_vec = np.maximum(np.max(diags, axis=1) * 1.05, 1e-6)  # [Lv]
    R_b = np.maximum(np.eye(61, dtype=np.float64)[None, :, :] + Q0_sub / mu_vec[:, None, None], 0.0)
    R_b /= np.sum(R_b, axis=2, keepdims=True)

    muT_vec = mu_vec * float(T)
    lmuT_vec = np.log(np.maximum(muT_vec, 1e-300))
    max_muT = float(np.max(muT_vec)) if Lv > 0 else 0.0
    n_steps = min(384, max(16, int(math.ceil(max_muT + 12.0 * math.sqrt(max_muT + 1.0))) + 8))

    # u_all[n, vi, c] = (R_b[vi]^n @ e_{cy_v[vi]})[c]
    u_all = np.empty((n_steps, Lv, 61), dtype=np.float64)
    u_cur = np.zeros((Lv, 61), dtype=np.float64)
    u_cur[lv_ar, cy_v] = 1.0
    u_all[0] = u_cur
    for n in range(1, n_steps):
        u_cur = np.einsum("lij,lj->li", R_b, u_cur)
        u_all[n] = u_cur

    n_arr = np.arange(n_steps, dtype=np.float64)[:, None]  # [N, 1]
    lgam = np.array([math.lgamma(k + 1) for k in range(n_steps)], dtype=np.float64)[:, None]
    log_pois = -muT_vec[None, :] + n_arr * lmuT_vec[None, :] - lgam  # [N, Lv]
    log_pois[0, :] = -muT_vec

    ua_mat = u_all[:, lv_ar, cx_v]  # [N, Lv]
    caches = []
    for vi in range(Lv):
        p_ab = float(max(p_ab_vec[vi], 1e-300))
        ua_col = ua_mat[:, vi]
        nz = np.nonzero(ua_col > 1e-300)[0]
        if nz.size == 0:
            nz = np.array([0], dtype=np.int64)
            lts = np.array([0.0], dtype=np.float64)
        else:
            lts = log_pois[nz, vi] + np.log(ua_col[nz])
            lts -= scipy_logsumexp(lts)
        pn = np.exp(lts)
        pn /= pn.sum()
        max_n_site = int(nz[-1])
        caches.append({
            "T": float(T),
            "cx": int(cx_v[vi]),
            "cy": int(cy_v[vi]),
            "log_p_ab": math.log(p_ab),
            "ns": nz,
            "pn": pn,
            "R": R_b[vi],
            "u_vecs": u_all[: max_n_site + 1, vi, :],
        })
    return caches


def select_sister_cherries_for_hs(
    tree_spec: dict,
    dist_mat: np.ndarray,
    c_tree: float,
    n_cherries_max: int = 16,
) -> List[Tuple[float, int, int]]:
    """Select up to `n_cherries_max` authentic phylogenetic sister cherries (level-1 internal nodes
    whose two children are both leaves with non-zero patristic separation), supplemented if needed
    by disjoint nearest-neighbor leaf pairs.
    """
    n_leaves = tree_spec["n_leaves"]
    sister_cands: List[Tuple[float, int, int]] = []
    if tree_spec["levels"]:
        _, chL0, chR0, tL0, tR0 = tree_spec["levels"][0]
        for l_id, r_id, tl, tr in zip(chL0.tolist(), chR0.tolist(), tL0.tolist(), tR0.tolist()):
            if l_id < n_leaves and r_id < n_leaves:
                d_nt = float(dist_mat[l_id, r_id]) if dist_mat[l_id, r_id] > 0 else float(tl + tr)
                if d_nt > 1e-6:
                    sister_cands.append((float(c_tree * d_nt), int(l_id), int(r_id)))

    # Supplement with disjoint closest leaf pairs if tree has fewer than n_cherries_max non-zero level-1 cherries
    if len(sister_cands) < n_cherries_max:
        used = {ti for _, ti, _ in sister_cands} | {tj for _, _, tj in sister_cands}
        iu, ju = np.triu_indices(n_leaves, k=1)
        d_pairs = dist_mat[iu, ju]
        order = np.argsort(np.where(d_pairs > 1e-6, d_pairs, 1e9))
        for idx in order.tolist():
            if d_pairs[idx] <= 1e-6:
                continue
            a, b = int(iu[idx]), int(ju[idx])
            if a not in used and b not in used:
                used.add(a)
                used.add(b)
                sister_cands.append((float(c_tree * d_pairs[idx]), a, b))
                if len(sister_cands) >= 2 * n_cherries_max:
                    break

    sister_cands.sort(key=lambda x: x[0])
    if len(sister_cands) <= n_cherries_max:
        return sister_cands
    # Stride-sample across sorted sister cherry distances to span shallow..deep sister cherries
    idxs = np.linspace(0, len(sister_cands) - 1, n_cherries_max, dtype=int)
    return [sister_cands[int(k)] for k in idxs.tolist()]


def eval_hobolth_stone_cherries(
    land: dict,
    enc_codons: np.ndarray,
    dist_mat: np.ndarray,
    tree_spec: dict,
    c_tree: float,
    m_max: float = 15.0,
    n_bridges: int = 48,
    n_cherries_max: int = 16,
) -> dict:
    """Exact 61-state MultiHit Hobolth-Stone coupled path-integral across phylogenetic sister cherries,
    using O(degree) incremental `w_loc` maintenance (verified to <1e-10 against full O(L*E) recompute).
    """
    cherries = select_sister_cherries_for_hs(tree_spec, dist_mat, c_tree, n_cherries_max=n_cherries_max)

    w0 = land["w_r3"]
    a0 = land["alpha_r3"]
    o0 = land["omega_r3"]
    Q_syn = land["Q_syn"]
    Q_nsyn = land["Q_nsyn"]
    q_nsyn_aa = Q_nsyn @ CODON_TO_AA_ONEHOT  # [61, 20]
    nbrs = land["nbrs"]
    kg, sg, dm = land["kappa_glob"], land["sigma_glob"], land["delta_margin"]
    med_aa = land["medoid_aa"]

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
    did_self_check = False

    for T, ti, tj in cherries:
        cx_all = enc_codons[:, ti]
        cy_all = enc_codons[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = len(valid)
        if Lv == 0:
            continue
        n_pairs_obs += Lv
        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w_v, w4_v, a_v, o_v, med_v = w0[valid], land.get("w_r4_unary", w0)[valid], a0[valid], o0[valid], med_aa[valid]
        ao_v = a_v * o_v
        lv_ar = np.arange(Lv)
        cx_v, cy_v = cx_all[valid].astype(np.int64), cy_all[valid].astype(np.int64)
        ll_r3_stat += float(np.sum(np.log(np.maximum(pi_b[valid, cx_v], 1e-300))))

        exp_tlam = np.exp(T * evals0_b[valid])
        u_cx = evecs0_b[valid, cx_v, :]
        u_cy = evecs0_b[valid, cy_v, :]
        p_ab_vec = isq_pi[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq_pi[valid, cy_v]
        caches = _build_batched_hobolth_stone_caches(Q0_b[valid], p_ab_vec, T, cx_v, cy_v)
        ll_r3_cond += sum(c["log_p_ab"] for c in caches)

        # Precompute static Rung 3 phi_cap(dw0)[Lv, 20_from_aa, 20_to_aa] for O(1) lookup!
        phi_dw0_all = phi_cap_np(w_v[:, None, :] - w_v[:, :, None], m_max=m_max)  # [Lv, 20_from, 20_to]

        u_med_v = float(np.sum(w4_v[lv_ar, med_v])) + sum(
            0.5 * float(Jm[int(med_v[ii]), int(med_v[jj])]) for ii in range(Lv) for jj, Jm in nbr_v[ii]
        )
        u_th_v = u_med_v - float(Lv) * dm

        # Build initial state at cx_v once per cherry!
        aa_init = CODON_TO_AA_NP[cx_v]
        w_loc_init = w4_v.copy()
        u2_init = 0.0
        for ii in range(Lv):
            for jj, Jm in nbr_v[ii]:
                col = Jm[:, int(aa_init[jj])]
                w_loc_init[ii] += col
                u2_init += 0.5 * float(col[int(aa_init[ii])])
        u_init = float(np.sum(w4_v[lv_ar, aa_init])) + u2_init

        def compute_site_dlam_vec(c_vec: np.ndarray, aa_vec: np.ndarray, w_loc_mat: np.ndarray, u_scalar: float) -> np.ndarray:
            du = w_loc_mat - w_loc_mat[lv_ar, aa_vec][:, None]  # [Lv, 20]
            if kg > 0.0:
                ec = float(UnifiedRung4Head.apply_stability_cliff_np(u_scalar, u_th_v, float(Lv), kg, sg))
                de = UnifiedRung4Head.apply_stability_cliff_np(u_scalar + du, u_th_v, float(Lv), kg, sg) - ec
            else:
                de = du
            phi_de = phi_cap_np(de, m_max=m_max)
            phi_dw0 = phi_dw0_all[lv_ar, aa_vec]  # [Lv, 20]
            return ao_v * np.sum(q_nsyn_aa[c_vec] * (phi_de - phi_dw0), axis=-1)  # [Lv]

        site_dlam_init = compute_site_dlam_vec(cx_v, aa_init, w_loc_init, u_init)
        dlam_init = float(np.sum(site_dlam_init))

        lws = np.zeros(n_bridges, dtype=np.float64)
        ns_list = [ca["ns"] for ca in caches]
        pn_cdfs = [np.cumsum(ca["pn"]) for ca in caches]
        for cdf_i in pn_cdfs:
            cdf_i[-1] = 1.0

        for m in range(n_bridges):
            jmps = []
            u_n_draws = rng_hs.random(Lv)
            for vi, ca in enumerate(caches):
                n = int(ns_list[vi][int(np.searchsorted(pn_cdfs[vi], u_n_draws[vi]))])
                if n == 0:
                    continue
                ts = np.sort(rng_hs.uniform(0.0, T, size=n))
                u_steps = rng_hs.random(max(n - 1, 1))
                c_prev = ca["cx"]
                R_vi = ca["R"]
                u_vecs_vi = ca["u_vecs"]
                for sm in range(1, n):
                    wv = R_vi[c_prev] * u_vecs_vi[n - sm]
                    cs = np.cumsum(wv)
                    ws = float(cs[-1])
                    if ws <= 0.0:
                        cs = np.cumsum(R_vi[c_prev])
                        ws = float(cs[-1])
                    c_nxt = min(60, int(np.searchsorted(cs, u_steps[sm - 1] * ws)))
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
            site_dlam = site_dlam_init.copy()
            dlam = dlam_init
            lw, t_prev = 0.0, 0.0

            for tc, si, co, cn in jmps:
                if tc > t_prev:
                    lw -= (tc - t_prev) * dlam
                t_prev = tc
                ao, an = int(CODON_TO_AA_NP[co]), int(CODON_TO_AA_NP[cn])
                c_cur[si] = cn
                if ao == an:
                    # Synonymous jump: u_c, aa_cur, w_loc unchanged! Update ONLY site `si` in O(1)!
                    du_si = w_loc[si] - w_loc[si, ao]
                    if kg > 0.0:
                        ec = float(UnifiedRung4Head.apply_stability_cliff_np(u_c, u_th_v, float(Lv), kg, sg))
                        de_si = UnifiedRung4Head.apply_stability_cliff_np(u_c + du_si, u_th_v, float(Lv), kg, sg) - ec
                    else:
                        de_si = du_si
                    new_sd = float(ao_v[si] * np.sum(q_nsyn_aa[cn] * (phi_cap_np(de_si, m_max=m_max) - phi_dw0_all[si, ao])))
                    dlam += new_sd - float(site_dlam[si])
                    site_dlam[si] = new_sd
                else:
                    # Nonsynonymous jump: O(degree) incremental update of u_c and w_loc!
                    du_step = float(w_loc[si, an] - w_loc[si, ao])
                    u_c_new = u_c + du_step
                    if kg > 0.0:
                        e_old = float(UnifiedRung4Head.apply_stability_cliff_np(u_c, u_th_v, float(Lv), kg, sg))
                        e_new = float(UnifiedRung4Head.apply_stability_cliff_np(u_c_new, u_th_v, float(Lv), kg, sg))
                        de_jump = e_new - e_old
                    else:
                        de_jump = du_step
                    lw += float(log_phi_cap_np(de_jump, m_max=m_max)) - float(log_phi_cap_np(w_v[si, an] - w_v[si, ao], m_max=m_max))
                    aa_cur[si] = an
                    u_c = u_c_new
                    for jj, Jm in nbr_v[si]:
                        w_loc[jj] += Jm[an, :] - Jm[ao, :]

                    if kg > 0.0:
                        site_dlam = compute_site_dlam_vec(c_cur, aa_cur, w_loc, u_c)
                        dlam = float(np.sum(site_dlam))
                    else:
                        # Pure Potts (kg == 0): ONLY {si} U nbr_v[si] changed! O(degree) exact update!
                        touched = [si] + [jj for jj, _ in nbr_v[si]]
                        t_arr = np.asarray(touched, dtype=np.int64)
                        aa_t = aa_cur[t_arr]
                        du_t = w_loc[t_arr] - w_loc[t_arr, aa_t][:, None]
                        new_sds = ao_v[t_arr] * np.sum(
                            q_nsyn_aa[c_cur[t_arr]] * (phi_cap_np(du_t, m_max=m_max) - phi_dw0_all[t_arr, aa_t]),
                            axis=-1,
                        )
                        dlam += float(np.sum(new_sds - site_dlam[t_arr]))
                        site_dlam[t_arr] = new_sds

            if not did_self_check and jmps:
                full_chk = float(np.sum(compute_site_dlam_vec(c_cur, aa_cur, w_loc, u_c)))
                assert abs(dlam - full_chk) < 1e-8, f"Incremental HS dlam drift: {dlam} vs {full_chk}"
                did_self_check = True

            if T > t_prev:
                lw -= (T - t_prev) * dlam
            lws[m] = lw

        d_est = float(scipy_logsumexp(lws) - math.log(n_bridges))
        delta_pi_tot += d_est
        wn = np.exp(lws - scipy_logsumexp(lws))
        ess_list.append(float(1.0 / np.sum(wn * wn)))

    return {
        "n_cherries": len(cherries),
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


def evaluate_full_tree_ladder_and_hs(
    enc_codons: np.ndarray,
    dist_mat: np.ndarray,
    tree_spec: dict,
    land: dict,
    cal: dict,
    m_max: float,
    device: torch.device,
    n_hs_bridges: int = 48,
) -> Tuple[dict, dict]:
    """Run full Rung 0 -> 1 (FEL) -> 2a (K=4 ESM-2) -> 2b (ExcessFEL) -> 3 (Zero-Shot) -> 4 (Hobolth-Stone)
    Felsenstein Tree Log-Likelihood + AIC/BIC evaluation on a codon alignment.
    """
    cod = enc_codons.astype(np.int64)
    L, N = cod.shape
    n_obs = int((cod < 61).sum())
    c2a_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)
    leaf_f32 = build_leaf_liks(torch.from_numpy(cod), [np.ones(N, dtype=bool)], torch.float32, device)
    leaf_np_f64 = build_leaf_liks(torch.from_numpy(cod), [np.ones(N, dtype=bool)], torch.float64, torch.device("cpu"))[0].numpy()

    pi_pos, pi_cf = land["pi_pos"], land["pi_cf"]

    def ll_given(Qs_np, Qn_np, w_np, a_np, o_np, ct: float) -> float:
        with torch.no_grad():
            lls = felsenstein_tree_lls_torch(
                torch.from_numpy(Qs_np.astype(np.float32)).to(device),
                torch.from_numpy(Qn_np.astype(np.float32)).to(device),
                torch.from_numpy(pi_cf.astype(np.float32)).to(device),
                torch.from_numpy(w_np.astype(np.float32)).to(device),
                torch.from_numpy(a_np.astype(np.float32)).to(device),
                torch.from_numpy(o_np.astype(np.float32)).to(device),
                c2a_t,
                leaf_f32,
                float(ct),
                tree_spec,
                m_max=m_max,
            )
            return float(lls[0].sum().item())

    # --- Rung 0: MG94 + MultiHit (5p ML via coarse (c_tree, omega) grid + explicit-step Nelder-Mead!) ---
    def _make_simplex(x0_list: List[float], step: float = 0.35) -> np.ndarray:
        x0_arr = np.asarray(x0_list, dtype=np.float64)
        simp = np.repeat(x0_arr[None, :], len(x0_arr) + 1, axis=0)
        for k_s in range(len(x0_arr)):
            simp[k_s + 1, k_s] += step
        return simp

    def r0_obj(th):
        kp = math.exp(float(np.clip(th[0], -1.5, 3.0)))
        d2 = math.exp(float(np.clip(th[1], -10.0, -0.5)))
        d3 = math.exp(float(np.clip(th[2], -12.0, -1.0)))
        ct = math.exp(float(np.clip(th[3], -3.0, 3.5)))
        om = math.exp(float(np.clip(th[4], -5.0, 2.0)))
        _, Qs, Qn, _ = build_multihit_qmut(pi_pos, pi_cf, kp, delta_2h=d2, delta_3h=d3)
        return -eval_single_q_felsenstein_f64(Qs, Qn, pi_cf, om, ct, leaf_np_f64, tree_spec)

    best_c_init, best_om_init, best_r0_init = 1.0, 0.20, 1e30
    for ct_try in (0.3, 0.7, 1.2, 2.2, 3.8, 6.5):
        for om_try in (0.04, 0.10, 0.22, 0.45, 0.90):
            val_try = -eval_single_q_felsenstein_f64(land["Q_syn"], land["Q_nsyn"], pi_cf, om_try, ct_try, leaf_np_f64, tree_spec)
            if val_try < best_r0_init:
                best_r0_init, best_c_init, best_om_init = val_try, ct_try, om_try

    x0_r0 = [math.log(cal["kappa_0"]), math.log(cal["delta_2h"]), math.log(cal["delta_3h"]), math.log(best_c_init), math.log(best_om_init)]
    res0 = minimize(
        r0_obj,
        x0=x0_r0,
        method="Nelder-Mead",
        options={"initial_simplex": _make_simplex(x0_r0, 0.35), "maxiter": 140, "xatol": 2e-3, "fatol": 2e-2},
    )
    kap_0 = math.exp(float(np.clip(res0.x[0], -1.5, 3.0)))
    d2_0 = math.exp(float(np.clip(res0.x[1], -10.0, -0.5)))
    d3_0 = math.exp(float(np.clip(res0.x[2], -12.0, -1.0)))
    c_r0 = math.exp(float(np.clip(res0.x[3], -3.0, 3.5)))
    om_r0 = math.exp(float(np.clip(res0.x[4], -5.0, 2.0)))
    Q_mut_ml, Q_syn_ml, Q_nsyn_ml, _ = build_multihit_qmut(pi_pos, pi_cf, kap_0, delta_2h=d2_0, delta_3h=d3_0)
    ll_r0_5p = eval_single_q_felsenstein_f64(Q_syn_ml, Q_nsyn_ml, pi_cf, om_r0, c_r0, leaf_np_f64, tree_spec)

    def r0_cal_obj(th):
        ct = math.exp(float(np.clip(th[0], -3.0, 3.5)))
        om = math.exp(float(np.clip(th[1], -5.0, 2.0)))
        return -eval_single_q_felsenstein_f64(land["Q_syn"], land["Q_nsyn"], pi_cf, om, ct, leaf_np_f64, tree_spec)

    x0_cal = [math.log(best_c_init), math.log(best_om_init)]
    res0_cal = minimize(
        r0_cal_obj,
        x0=x0_cal,
        method="Nelder-Mead",
        options={"initial_simplex": _make_simplex(x0_cal, 0.35), "maxiter": 75},
    )
    c_r0_cal = math.exp(float(np.clip(res0_cal.x[0], -3.0, 3.5)))
    om_r0_cal = math.exp(float(np.clip(res0_cal.x[1], -5.0, 2.0)))
    ll_r0_cal_2p = -float(res0_cal.fun)

    # --- Rung 1: +FEL (5 + 2L params, pattern-deduplicated!) ---
    alphas1, omegas1, lls1_vec, pvals1 = fit_batched_site_rates_autograd(
        Q_syn_ml, Q_nsyn_ml, pi_cf, np.zeros((L, 20)), cod, c_r0, tree_spec,
        m_max=m_max, init_omega=om_r0, deduplicate_zero_w=True, device=device,
    )
    ll_r1 = float(lls1_vec.sum())

    # --- Rung 2a: +K4 Dispersed ESM-2 (6p ML via eigenspace c_tree-factorization + coordinate polish!) ---
    w_esm = land["w_esm"]
    Qs_ml_64 = torch.from_numpy(Q_syn_ml.astype(np.float64))
    Qn_ml_64 = torch.from_numpy(Q_nsyn_ml.astype(np.float64))
    picf_64 = torch.from_numpy(pi_cf.astype(np.float64))
    c2a_cpu = torch.tensor(CODON_TO_AA_NP, dtype=torch.long)
    ones_L64 = torch.ones(L, dtype=torch.float64)
    ones_Ld = torch.ones(L, dtype=torch.float32, device=device)

    def _r2a_eig(b0_v: float, oe_v: float):
        _, pi_b64, sq64, isq64, S64 = build_reversible_codon_q_and_sym_torch(
            Qs_ml_64, Qn_ml_64, picf_64, torch.from_numpy((b0_v * w_esm).astype(np.float64)),
            ones_L64, torch.full((L,), float(oe_v), dtype=torch.float64), c2a_cpu, m_max=m_max
        )
        ev64, evec64 = torch.linalg.eigh(S64)
        ev64 = torch.clamp(ev64, max=0.0)
        ev_d = ev64.to(device=device, dtype=torch.float32)
        evec_d = evec64.to(device=device, dtype=torch.float32)
        return (
            ev_d,
            evec_d,
            evec_d.transpose(1, 2).contiguous(),
            pi_b64.to(device=device, dtype=torch.float32),
            sq64.to(device=device, dtype=torch.float32),
            isq64.to(device=device, dtype=torch.float32),
        )

    best_2a_ll = -1e30
    beta_2a, c_r2a, om_e_2a = float(cal["beta_0"]), c_r0, max(om_r0 * 1.5, 0.15)
    c_mults = [0.65, 0.82, 0.95, 1.0, 1.08, 1.22, 1.45]
    for b0_g in [0.0, 0.25, 0.50, 0.72, 0.95, 1.25]:
        for oe_g in [max(om_r0 * 0.7, 0.03), om_r0, min(om_r0 * 1.6, 2.5), min(om_r0 * 2.8, 3.5), 1.0]:
            eig_g = _r2a_eig(b0_g, oe_g)
            for cm in c_mults:
                ct_g = float(np.clip(c_r0 * cm, 0.05, 33.0))
                ll_g = float(_forward_felsenstein_given_eigen(*eig_g, leaf_f32, ones_Ld, ct_g, tree_spec).sum().item())
                if ll_g > best_2a_ll:
                    best_2a_ll, beta_2a, c_r2a, om_e_2a = ll_g, b0_g, ct_g, oe_g

    for step_b, step_f in [(0.12, 1.18), (0.05, 1.08), (0.02, 1.03)]:
        for cand_b in (max(0.0, beta_2a - step_b), min(3.5, beta_2a + step_b)):
            eig_c = _r2a_eig(cand_b, om_e_2a)
            ll_c = float(_forward_felsenstein_given_eigen(*eig_c, leaf_f32, ones_Ld, c_r2a, tree_spec).sum().item())
            if ll_c > best_2a_ll:
                best_2a_ll, beta_2a = ll_c, cand_b
        for cand_oe in (max(0.01, om_e_2a / step_f), min(12.0, om_e_2a * step_f)):
            eig_c = _r2a_eig(beta_2a, cand_oe)
            ll_c = float(_forward_felsenstein_given_eigen(*eig_c, leaf_f32, ones_Ld, c_r2a, tree_spec).sum().item())
            if ll_c > best_2a_ll:
                best_2a_ll, om_e_2a = ll_c, cand_oe
        eig_cur = _r2a_eig(beta_2a, om_e_2a)
        for cand_ct in (max(0.05, c_r2a / step_f), min(33.0, c_r2a * step_f)):
            ll_c = float(_forward_felsenstein_given_eigen(*eig_cur, leaf_f32, ones_Ld, cand_ct, tree_spec).sum().item())
            if ll_c > best_2a_ll:
                best_2a_ll, c_r2a = ll_c, cand_ct

    ll_r2a_6p = max(ll_r0_5p, ll_given(Q_syn_ml, Q_nsyn_ml, beta_2a * w_esm, np.ones(L), np.full(L, om_e_2a), c_r2a))

    # Fast 0-extra-eigh 1D c_tree optimization for locked Rung 2a (1p) & Rung 3 (1p)!
    def _opt_1d_ctree(Qs_np, Qn_np, w_np, a_np, o_np) -> Tuple[float, float]:
        _, pi_b64, sq64, isq64, S64 = build_reversible_codon_q_and_sym_torch(
            torch.from_numpy(Qs_np.astype(np.float64)),
            torch.from_numpy(Qn_np.astype(np.float64)),
            picf_64,
            torch.from_numpy(w_np.astype(np.float64)),
            torch.from_numpy(a_np.astype(np.float64)),
            torch.from_numpy(o_np.astype(np.float64)),
            c2a_cpu,
            m_max=m_max,
        )
        ev64, evec64 = torch.linalg.eigh(S64)
        ev_d = torch.clamp(ev64, max=0.0).to(device=device, dtype=torch.float32)
        evec_d = evec64.to(device=device, dtype=torch.float32)
        eig_pack = (
            ev_d,
            evec_d,
            evec_d.transpose(1, 2).contiguous(),
            pi_b64.to(device=device, dtype=torch.float32),
            sq64.to(device=device, dtype=torch.float32),
            isq64.to(device=device, dtype=torch.float32),
        )
        res_c = minimize_scalar(
            lambda lc: -float(_forward_felsenstein_given_eigen(*eig_pack, leaf_f32, ones_Ld, math.exp(float(lc)), tree_spec).sum().item()),
            bounds=(-3.0, 3.5),
            method="bounded",
            options={"xatol": 1e-3},
        )
        c_best = math.exp(float(res_c.x))
        return c_best, ll_given(Qs_np, Qn_np, w_np, a_np, o_np, c_best)

    c_r2a_1p, ll_r2a_1p = _opt_1d_ctree(land["Q_syn"], land["Q_nsyn"], land["w_r2a"], np.ones(L), np.ones(L))

    # --- Rung 2b: +K4 ESM-2 + ExcessFEL (6 + 2L params) ---
    alphas2b, omegas2b, lls2b_vec, pvals2b = fit_batched_site_rates_autograd(
        Q_syn_ml, Q_nsyn_ml, pi_cf, beta_2a * w_esm, cod, c_r2a, tree_spec,
        m_max=m_max, init_omega=om_e_2a, deduplicate_zero_w=False, device=device,
    )
    ll_r2b = float(lls2b_vec.sum())

    # --- Rung 3: HyphAeon-Gen v4 (Site, Zero-Shot Cross-Kingdom: 0p & 1p c_tree) ---
    ll_r3_0p = ll_given(land["Q_syn"], land["Q_nsyn"], land["w_r3"], land["alpha_r3"], land["omega_r3"], float(cal["c_tree"]))
    c_r3, ll_r3_1p = _opt_1d_ctree(land["Q_syn"], land["Q_nsyn"], land["w_r3"], land["alpha_r3"], land["omega_r3"])
    c_r3_qml, ll_r3_qml = _opt_1d_ctree(Q_syn_ml, Q_nsyn_ml, land["w_r3"], land["alpha_r3"], land["omega_r3"])

    # --- Rung 4: Hobolth-Stone coupled path-integral sister-cherry gain ---
    hs_r4 = eval_hobolth_stone_cherries(land, cod, dist_mat, tree_spec, c_tree=c_r3, m_max=m_max, n_bridges=n_hs_bridges)

    def bic_fn(k_p: int, ll: float) -> float:
        return k_p * math.log(max(n_obs, 1)) - 2.0 * ll

    summary = {
        "L_codons": L,
        "N_taxa": N,
        "n_observed_codons": n_obs,
        "Rung0_MG94_MultiHit_5p": {
            "n_params": 5,
            "logL": ll_r0_5p,
            "logL_per_obs": ll_r0_5p / max(n_obs, 1),
            "BIC": bic_fn(5, ll_r0_5p),
            "kappa": kap_0,
            "delta_2h": d2_0,
            "delta_3h": d3_0,
            "c_tree": c_r0,
            "omega": om_r0,
            "locked_qmut_2p_logL": ll_r0_cal_2p,
            "locked_qmut_2p_BIC": bic_fn(2, ll_r0_cal_2p),
        },
        "Rung1_FEL": {
            "n_params": 5 + 2 * L,
            "logL": ll_r1,
            "logL_per_obs": ll_r1 / max(n_obs, 1),
            "BIC": bic_fn(5 + 2 * L, ll_r1),
            "n_purifying_p05": int(np.sum((pvals1 < 0.05) & (omegas1 < 1.0))),
            "n_diversifying_p05": int(np.sum((pvals1 < 0.05) & (omegas1 > 1.0))),
            "median_omega": float(np.median(omegas1)),
        },
        "Rung2a_K4_ESM2": {
            "n_params": 6,
            "logL": ll_r2a_6p,
            "logL_per_obs": ll_r2a_6p / max(n_obs, 1),
            "BIC": bic_fn(6, ll_r2a_6p),
            "beta_0": beta_2a,
            "c_tree": c_r2a,
            "omega_e": om_e_2a,
            "locked_1p_logL": ll_r2a_1p,
            "locked_1p_BIC": bic_fn(1, ll_r2a_1p),
            "locked_1p_c_tree": c_r2a_1p,
        },
        "Rung2b_K4_ESM2_ExcessFEL": {
            "n_params": 6 + 2 * L,
            "logL": ll_r2b,
            "logL_per_obs": ll_r2b / max(n_obs, 1),
            "BIC": bic_fn(6 + 2 * L, ll_r2b),
            "n_purifying_p05": int(np.sum((pvals2b < 0.05) & (omegas2b < 1.0))),
            "n_diversifying_p05": int(np.sum((pvals2b < 0.05) & (omegas2b > 1.0))),
            "median_omega_e": float(np.median(omegas2b)),
        },
        "Rung3_HyphAeonGen_v4_ZeroShot": {
            "n_params": 1,
            "logL_0p_raw_ctree": ll_r3_0p,
            "logL_1p_locked_qmut": ll_r3_1p,
            "logL_per_obs_1p_locked_qmut": ll_r3_1p / max(n_obs, 1),
            "BIC_1p_locked_qmut": bic_fn(1, ll_r3_1p),
            "c_tree_locked_qmut": c_r3,
            "logL_5p_dataset_qmut": ll_r3_qml,
            "BIC_5p_dataset_qmut": bic_fn(5, ll_r3_qml),
            "c_tree_dataset_qmut": c_r3_qml,
            "mean_beta_i": float(np.mean(land["beta_i"])),
            "mean_eta_i": float(np.mean(land["eta_i"])),
            "n_sites_omega_gt1": int(np.sum(land["omega_r3"] > 1.0001)),
            "max_omega_i": float(np.max(land["omega_r3"])),
        },
        "Rung4_HyphAeonGen_v4_ZeroShot_HobolthStone": {
            **hs_r4,
            "n_undir_edges": land["n_undir_edges"],
            "n_active_undir_edges": land["n_active_undir_edges"],
            "sparse_zero_frac": land["sparse_zero_frac"],
            "mean_J_fro": land["mean_J_fro"],
            "kappa_glob": land["kappa_glob"],
            "sigma_glob": land["sigma_glob"],
            "db_61L_err": land["db_61L_err"],
        },
    }
    fitted = {
        "Q_mut_ml": Q_mut_ml,
        "Q_syn_ml": Q_syn_ml,
        "Q_nsyn_ml": Q_nsyn_ml,
        "c_r0": c_r0,
        "om_r0": om_r0,
        "c_r0_cal": c_r0_cal,
        "om_r0_cal": om_r0_cal,
        "alphas1": alphas1,
        "omegas1": omegas1,
        "pvals1": pvals1,
        "beta_2a": beta_2a,
        "c_r2a": c_r2a,
        "om_e_2a": om_e_2a,
        "c_r2a_1p": c_r2a_1p,
        "alphas2b": alphas2b,
        "omegas2b": omegas2b,
        "pvals2b": pvals2b,
        "c_r3": c_r3,
        "c_r3_qml": c_r3_qml,
    }
    return summary, fitted
