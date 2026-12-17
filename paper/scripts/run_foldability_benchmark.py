#!/usr/bin/env python3
"""Evaluate 3D foldability (ESMFold via ESM Atlas API) and ESM-2 (650M) masked PLL
across Natural Orthologs and MG94 ladder Rungs 0, 2a, 3, and 4 on TPK1 and FOXP3 Forkhead.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import esm
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

PAPER_SCRIPTS = Path(__file__).resolve().parent
PAPER_DATA = PAPER_SCRIPTS.parent / "data"
CACHE_DIR = PAPER_DATA / "esmfold_cache"
SEQS_PLL_JSON = PAPER_DATA / "foldability_seqs_and_pll.json"
OUT_JSON = PAPER_DATA / "foldability_benchmark.json"
ESMATLAS_URL = "https://api.esmatlas.com/foldSequence/v1/pdb/"

sys.path.insert(0, str(PAPER_SCRIPTS))

from _paper_contracts import dump_strict_json, preflight_require_paths  # noqa: E402
from run_tpk1_mg94_ladder import (  # noqa: E402
    AA_ORDER,
    CODON_TO_AA_IDX,
    NSYN_MASK,
    SYN_MASK,
    build_site_codon_ctmc,
    estimate_cf3x4,
    felsenstein_site_lls,
    hb_phi_np,
    make_mutation_base,
    parse_newick,
    prepare_tree_arrays,
    simulate_branch_codon_gillespie,
    verify_codon_invariants,
)
from run_mg94_rungs3_4 import (  # noqa: E402
    ASSETS,
    build_mg94_from_fields,
    load_mg94_model,
    verify_coupled_potts_db,
)


RUNG_ORDER = [
    "Rung0_MG94",
    "Rung2a_MG94_ESM2",
    "Rung3_HyphAeon_SiteOnly",
    "Rung4_HyphAeon_Full",
]


def seq_sha16(seq: str) -> str:
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()[:16]


def parse_pdb_ca(pdb_text: str) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Parse CA coordinates, B-factors (scaled to 0..100), and residue numbers from PDB text."""
    coords: List[List[float]] = []
    bfactors: List[float] = []
    resseqs: List[int] = []
    seen = set()
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        alt_loc = line[16] if len(line) > 16 else " "
        if alt_loc not in (" ", "A"):
            continue
        chain = line[21] if len(line) > 21 else "A"
        resseq = int(line[22:26].strip())
        key = (chain, resseq)
        if key in seen:
            continue
        seen.add(key)
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        b = float(line[60:66])
        coords.append([x, y, z])
        bfactors.append(b)
        resseqs.append(resseq)

    if not coords:
        raise ValueError("Parsed 0 CA atoms from PDB")
    coords_arr = np.asarray(coords, dtype=np.float64)
    bf_arr = np.asarray(bfactors, dtype=np.float64)
    if float(np.max(bf_arr)) <= 1.05:
        bf_arr = bf_arr * 100.0
    if not np.all(np.isfinite(coords_arr)) or not np.all(np.isfinite(bf_arr)):
        raise ValueError("Non-finite coordinates or B-factors in PDB")
    return coords_arr, bf_arr, resseqs


def fetch_esmfold_pdb(seq: str, cache_dir: Path, max_tries: int = 4, pause_sec: float = 0.15) -> Tuple[str, bool]:
    """Fetch ESMFold PDB from ESM Atlas API with local sha16 cache and retries/backoff."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = seq_sha16(seq)
    cache_path = cache_dir / f"{h}.pdb"
    if cache_path.exists():
        text = cache_path.read_text()
        coords, _, _ = parse_pdb_ca(text)
        if len(coords) == len(seq):
            return text, True

    last_err: Optional[Exception] = None
    for attempt in range(max_tries):
        try:
            req = urllib.request.Request(
                ESMATLAS_URL,
                data=seq.encode("utf-8"),
                method="POST",
                headers={"Content-Type": "text/plain"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                pdb_text = resp.read().decode("utf-8")
            coords, _, _ = parse_pdb_ca(pdb_text)
            if len(coords) != len(seq):
                raise ValueError(f"Expected {len(seq)} CA atoms, got {len(coords)}")
            tmp_path = cache_dir / f"{h}.pdb.tmp"
            tmp_path.write_text(pdb_text)
            tmp_path.replace(cache_path)
            time.sleep(pause_sec)
            return pdb_text, False
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            last_err = exc
            if attempt + 1 < max_tries:
                backoff = min(40.0, 10.0 * (2 ** attempt))
                print(
                    f"    [ESMFold retry {attempt+1}/{max_tries} sha={h} len={len(seq)}] {exc}; sleeping {backoff:.1f}s",
                    flush=True,
                )
                time.sleep(backoff)
    raise RuntimeError(f"ESMFold API failed after {max_tries} tries for sha={h} (len={len(seq)}): {last_err}")


def kabsch_align(P: np.ndarray, Q: np.ndarray, weights: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted Kabsch superposition aligning mobile P [N,3] onto reference Q [N,3]."""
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
    P_al = P_c @ R.T
    return P_al, Q_c


def compute_structure_metrics(
    seq: str,
    wt_seq: str,
    coords: np.ndarray,
    plddts: np.ndarray,
    wt_coords: np.ndarray,
    aligned_idx: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> dict:
    """Compute mean pLDDT, Kabsch CA RMSD, 3-iter TM-score, and sequence identity against WT."""
    if aligned_idx is None:
        assert len(seq) == len(wt_seq) == len(coords) == len(wt_coords)
        P = coords
        Q = wt_coords
        seq_id = float(sum(a == b for a, b in zip(seq, wt_seq)) / len(wt_seq))
        L_ref = len(wt_seq)
    else:
        idx_m, idx_r = aligned_idx
        P = coords[idx_m]
        Q = wt_coords[idx_r]
        seq_id = float(sum(seq[i] == wt_seq[j] for i, j in zip(idx_m, idx_r)) / len(idx_r))
        L_ref = len(wt_seq)

    mean_plddt = float(np.mean(plddts))

    # Exact unweighted Kabsch CA RMSD
    P_al, Q_c = kabsch_align(P, Q, weights=None)
    dists = np.linalg.norm(P_al - Q_c, axis=1)
    rmsd = float(np.sqrt(np.mean(dists ** 2)))

    # Exact TM-score: initial Kabsch + 3 iterations of TM-weighted Kabsch superposition
    d0 = 1.24 * (max(L_ref - 15, 1) ** (1.0 / 3.0)) - 1.8
    d0_sq = d0 * d0
    best_tm = float(np.sum(1.0 / (1.0 + (dists ** 2) / d0_sq)) / L_ref)
    cur_dists = dists
    for _ in range(3):
        w = 1.0 / (1.0 + (cur_dists ** 2) / d0_sq)
        P_w, Q_w = kabsch_align(P, Q, weights=w)
        cur_dists = np.linalg.norm(P_w - Q_w, axis=1)
        tm_it = float(np.sum(1.0 / (1.0 + (cur_dists ** 2) / d0_sq)) / L_ref)
        if tm_it > best_tm:
            best_tm = tm_it

    for val in (seq_id, mean_plddt, rmsd, best_tm):
        assert math.isfinite(val), f"Non-finite metric: {val}"

    return {
        "seq_identity": seq_id,
        "mean_plddt": mean_plddt,
        "ca_rmsd": rmsd,
        "tm_score": best_tm,
    }


def codons_to_aa_str(codons: np.ndarray) -> str:
    return "".join(AA_ORDER[CODON_TO_AA_IDX[int(c)]] if int(c) < 61 else "-" for c in codons)


def select_diverged_orthologs(enc_codons_sub: np.ndarray, enc_taxa: List[str], dist_mat: np.ndarray, k: int = 8) -> List[dict]:
    """Select k most-diverged mammalian taxa from hg38 (taxon 0) with 0 gaps (>=98% fallback)."""
    L_sub = enc_codons_sub.shape[0]
    wt_cod = enc_codons_sub[:, 0]
    assert np.all(wt_cod < 61), "hg38 has gaps in folded region"
    wt_aa = CODON_TO_AA_IDX[wt_cod]

    rows_0gap = []
    rows_98 = []
    for t in range(1, len(enc_taxa)):
        col = enc_codons_sub[:, t]
        n_gaps = int(np.sum(col >= 61))
        ungapped_frac = 1.0 - n_gaps / L_sub
        valid = (wt_cod < 61) & (col < 61)
        aa_col = np.where(col < 61, CODON_TO_AA_IDX[np.minimum(col, 60)], 20)
        seq_id = float(np.mean(aa_col[valid] == wt_aa[valid]))
        entry = {
            "taxon_idx": int(t),
            "taxon": enc_taxa[t],
            "tree_dist_from_hg38": float(dist_mat[0, t]),
            "n_gaps": n_gaps,
            "ungapped_frac": float(ungapped_frac),
            "nat_seq_identity_to_wt": seq_id,
        }
        if n_gaps == 0:
            rows_0gap.append(entry)
        if ungapped_frac >= 0.98:
            rows_98.append(entry)

    pool = rows_0gap if len(rows_0gap) >= k else rows_98
    assert len(pool) >= k, f"Only {len(pool)} taxa satisfy gap threshold"
    pool.sort(key=lambda r: -r["tree_dist_from_hg38"])
    return pool[:k]


class CoupledPottsSimulator:
    """Exact coupled 61^L codon Gillespie simulator matching run_mg94_rungs3_4.py."""

    def __init__(
        self,
        w_site: np.ndarray,
        alpha_vec: np.ndarray,
        omega_e_vec: np.ndarray,
        nbr_idx: List[List[int]],
        nbr_j: List[List[np.ndarray]],
        Q_syn: np.ndarray,
        Q_nsyn: np.ndarray,
    ):
        self.L = w_site.shape[0]
        self.w_site = w_site
        self.alpha_vec = alpha_vec
        self.omega_e_vec = omega_e_vec
        self.nbr_idx = nbr_idx
        self.nbr_j = nbr_j
        self.syn_nbrs = [np.nonzero(SYN_MASK[c])[0] for c in range(61)]
        self.syn_q = [Q_syn[c, self.syn_nbrs[c]] for c in range(61)]
        self.nsyn_nbrs = [np.nonzero(NSYN_MASK[c])[0] for c in range(61)]
        self.nsyn_q = [Q_nsyn[c, self.nsyn_nbrs[c]] for c in range(61)]
        self.nsyn_aa = [CODON_TO_AA_IDX[self.nsyn_nbrs[c]] for c in range(61)]

    def site_exit_rates(self, i: int, c_i: int, w_loc_i: np.ndarray):
        a_i = CODON_TO_AA_IDX[c_i]
        r_syn = self.alpha_vec[i] * self.syn_q[c_i]
        delta = w_loc_i[self.nsyn_aa[c_i]] - w_loc_i[a_i]
        r_nsyn = self.alpha_vec[i] * self.omega_e_vec[i] * self.nsyn_q[c_i] * hb_phi_np(delta)
        tot = float(r_syn.sum() + r_nsyn.sum())
        return tot, r_syn, r_nsyn

    def init_state(self, c_init: np.ndarray):
        aa = CODON_TO_AA_IDX[c_init]
        w_loc = self.w_site.copy()
        for i in range(self.L):
            for j, J_ij in zip(self.nbr_idx[i], self.nbr_j[i]):
                w_loc[i] += J_ij[:, aa[j]]
        diag = np.array([self.site_exit_rates(i, int(c_init[i]), w_loc[i])[0] for i in range(self.L)], dtype=np.float64)
        return c_init.copy(), aa.copy(), w_loc, diag

    def evolve_branch(self, c_anc, aa_anc, w_anc, diag_anc, t_branch: float, rng: np.random.Generator):
        c_seq = c_anc.copy()
        aa_seq = aa_anc.copy()
        w_loc = w_anc.copy()
        diag = diag_anc.copy()
        n_syn, n_nsyn = 0, 0
        if t_branch <= 1e-9:
            return c_seq, aa_seq, w_loc, diag, n_syn, n_nsyn
        R_tot = float(diag.sum())
        t_cur = 0.0
        while R_tot > 1e-12:
            dt = float(rng.exponential(1.0 / R_tot))
            if t_cur + dt > t_branch:
                break
            t_cur += dt
            i = int(rng.choice(self.L, p=diag / R_tot))
            c_old = int(c_seq[i])
            tot_i, r_syn, r_nsyn = self.site_exit_rates(i, c_old, w_loc[i])
            if tot_i <= 0.0:
                continue
            r_all = np.concatenate([r_syn, r_nsyn])
            idx_pick = int(rng.choice(len(r_all), p=r_all / r_all.sum()))
            if idx_pick < len(r_syn):
                c_new = int(self.syn_nbrs[c_old][idx_pick])
                c_seq[i] = c_new
                n_syn += 1
                diag[i] = self.site_exit_rates(i, c_new, w_loc[i])[0]
            else:
                c_new = int(self.nsyn_nbrs[c_old][idx_pick - len(r_syn)])
                a_old = int(aa_seq[i])
                a_new = int(CODON_TO_AA_IDX[c_new])
                c_seq[i] = c_new
                aa_seq[i] = a_new
                n_nsyn += 1
                diag[i] = self.site_exit_rates(i, c_new, w_loc[i])[0]
                for j, J_ij in zip(self.nbr_idx[i], self.nbr_j[i]):
                    w_loc[j] += J_ij[a_new, :] - J_ij[a_old, :]
                    diag[j] = self.site_exit_rates(j, int(c_seq[j]), w_loc[j])[0]
            R_tot = float(diag.sum())
        return c_seq, aa_seq, w_loc, diag, n_syn, n_nsyn

    def simulate_tree(self, root, c_init: np.ndarray, c_tree: float, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        c0, a0, w0, d0 = self.init_state(c_init)
        leaves: Dict[str, np.ndarray] = {}

        def dfs(nd, c_s, a_s, w_s, d_s):
            if not nd.children:
                leaves[nd.name] = c_s
                return
            for ch in nd.children:
                c_ch, a_ch, w_ch, d_ch, _, _ = self.evolve_branch(c_s, a_s, w_s, d_s, c_tree * ch.length, rng)
                dfs(ch, c_ch, a_ch, w_ch, d_ch)

        dfs(root, c0, a0, w0, d0)
        return leaves


def simulate_uncoupled_tree(root, c_init: np.ndarray, c_tree: float, Q_b: np.ndarray, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    leaves: Dict[str, np.ndarray] = {}

    def dfs(nd, c_anc):
        if not nd.children:
            leaves[nd.name] = c_anc
            return
        for ch in nd.children:
            c_ch, _, _ = simulate_branch_codon_gillespie(c_anc, c_tree * ch.length, Q_b, rng)
            dfs(ch, c_ch)

    dfs(root, c_init)
    return leaves


def build_gene_models(prefix: str, device: torch.device, gen3, ckpt3, pi_cf3, Q_syn3, Q_nsyn3, gen4, ckpt4, pi_cf4, Q_syn4, Q_nsyn4) -> dict:
    """Reconstruct exact Rungs 0, 2a, 3, and 4 generators/simulators and verify LL & DB invariants."""
    data_dir = PAPER_DATA / prefix
    npz = np.load(data_dir / f"{prefix}_bundle.npz")
    meta = json.loads((data_dir / f"{prefix}_meta.json").read_text())
    r02 = json.loads((data_dir / f"{prefix}_mg94_rungs0_2.json").read_text())
    r34 = json.loads((data_dir / f"{prefix}_mg94_rungs3_4.json").read_text())

    enc_codons = npz["enc_codons"].astype(np.int64)
    enc_aas = npz["enc_aas"].astype(np.int64)
    dist_mat = npz["dist_mat"].astype(np.float64)
    mds_coords = npz["mds_coords"].astype(np.float32)
    f_esm = npz["f_esm"].astype(np.float64)
    L = enc_codons.shape[0]

    pi_pos, pi_cf, pi_aa_cf = estimate_cf3x4(enc_codons)
    root, postorder = parse_newick(meta["enc_newick"])
    _, leaf_lik, children_map, branch_lengths = prepare_tree_arrays(postorder, meta["enc_taxa"], enc_codons)

    # --- Rung 0: MG94 + GTRxCF3x4 ---
    r0_meta = r02["rungs"]["Rung0_MG94"]
    theta5_0 = np.array(r0_meta["theta5_rel_AG"], dtype=np.float64)
    omega_0 = float(r0_meta["biology"]["median_omega"])
    Q_mut_0 = make_mutation_base(theta5_0, pi_pos, pi_cf)
    Q0, pi0 = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[0], 0.0, 1.0, omega_0)
    verify_codon_invariants(Q0, pi0)
    res_c0 = minimize_scalar(
        lambda lc: -float(felsenstein_site_lls(Q0[None], pi0[None], math.exp(lc), postorder, leaf_lik, children_map, branch_lengths).sum()),
        bounds=(math.log(0.05), math.log(20.0)),
        method="bounded",
        options={"xatol": 1e-4},
    )
    c_tree_0 = math.exp(float(res_c0.x))
    ll0 = float(felsenstein_site_lls(Q0[None], pi0[None], c_tree_0, postorder, leaf_lik, children_map, branch_lengths).sum())
    ll0_diff = abs(ll0 - float(r0_meta["tree_total_ll"]))
    assert ll0_diff < 0.5, f"{prefix} Rung 0 LL diff {ll0_diff} >= 0.5"
    Q0_b = np.repeat(Q0[None, :, :], L, axis=0)

    # --- Rung 2a: MG94 + ESM-2 ---
    r2a_meta = r02["rungs"]["Rung2a_MG94_ESM2"]
    beta_2a = float(r2a_meta["beta_0"])
    omega_e_2a = float(r2a_meta["omega_e"])
    Q2a_b = np.zeros((L, 61, 61), dtype=np.float64)
    pi2a_b = np.zeros((L, 61), dtype=np.float64)
    for i in range(L):
        Q2a_b[i], pi2a_b[i] = build_site_codon_ctmc(Q_mut_0, pi_cf, pi_aa_cf, f_esm[i], beta_2a, 1.0, omega_e_2a)
    verify_codon_invariants(Q2a_b[0], pi2a_b[0])
    res_c2a = minimize_scalar(
        lambda lc: -float(felsenstein_site_lls(Q2a_b, pi2a_b, math.exp(lc), postorder, leaf_lik, children_map, branch_lengths).sum()),
        bounds=(math.log(0.05), math.log(20.0)),
        method="bounded",
        options={"xatol": 1e-4},
    )
    c_tree_2a = math.exp(float(res_c2a.x))
    ll2a = float(felsenstein_site_lls(Q2a_b, pi2a_b, c_tree_2a, postorder, leaf_lik, children_map, branch_lengths).sum())
    ll2a_diff = abs(ll2a - float(r2a_meta["tree_total_ll"]))
    assert ll2a_diff < 0.5, f"{prefix} Rung 2a LL diff {ll2a_diff} >= 0.5"

    # --- Rungs 3 & 4 input tensor bundle ---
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

    # --- Rung 3: HyphAeon-Gen Site-Only ---
    r3_meta = r34["rungs"]["Rung3_MG94_HyphAeon_SiteOnly"]
    with torch.inference_mode():
        _, dh3, log_a3, log_o3 = gen3.encode_sites(gene_t)
        w_site_3 = (gen3.beta_0 * (gene_t["f_esm"] - gen3.log_pi_aa_cf.unsqueeze(0)) + dh3).cpu().numpy().astype(np.float64)
        alpha_3 = torch.exp(log_a3).cpu().numpy().astype(np.float64)
        omega_e_3 = (gen3.omega_e0 * torch.exp(log_o3)).cpu().numpy().astype(np.float64)
    Q3_b, pi3_b = build_mg94_from_fields(Q_syn3, Q_nsyn3, pi_cf3, w_site_3, alpha_3, omega_e_3)
    verify_codon_invariants(Q3_b[0], pi3_b[0])
    c_tree_3 = float(r3_meta["c_tree"])
    ll3 = float(felsenstein_site_lls(Q3_b, pi3_b, c_tree_3, postorder, leaf_lik, children_map, branch_lengths).sum())
    ll3_diff = abs(ll3 - float(r3_meta["tree_total_ll"]))
    assert ll3_diff < 0.5, f"{prefix} Rung 3 LL diff {ll3_diff} >= 0.5"

    # --- Rung 4: HyphAeon-Gen Full (+ Sparse J_ij) ---
    with torch.inference_mode():
        feat4, dh4, log_a4, log_o4 = gen4.encode_sites(gene_t)
        w_site_4_t = gen4.beta_0 * (gene_t["f_esm"] - gen4.log_pi_aa_cf.unsqueeze(0)) + dh4
        pi_site_4_t = torch.softmax(gen4.log_pi_aa_cf.unsqueeze(0) + w_site_4_t, dim=-1)
        alpha_e_t, u_4_t, _ = gen4.epi_head.compute_alpha_u(
            feat4, gene_t["edge_src"], gene_t["edge_dst"], gene_t["edge_feat"], pi_site=pi_site_4_t,
        )
        w_site_4 = w_site_4_t.cpu().numpy().astype(np.float64)
        alpha_4 = torch.exp(log_a4).cpu().numpy().astype(np.float64)
        omega_e_4 = (gen4.omega_e0 * torch.exp(log_o4)).cpu().numpy().astype(np.float64)
        alpha_e_np = alpha_e_t.cpu().numpy().astype(np.float64)
        u_4_np = u_4_t.cpu().numpy().astype(np.float64)

    e_src = npz["coevo_edge_src"]
    e_dst = npz["coevo_edge_dst"]
    n_undir = len(e_src) // 2
    nbr_idx: List[List[int]] = [[] for _ in range(L)]
    nbr_j: List[List[np.ndarray]] = [[] for _ in range(L)]
    max_sym_err = 0.0
    active_edges = 0
    for k in range(n_undir):
        ef, eb = 2 * k, 2 * k + 1
        a, b = int(e_src[ef]), int(e_dst[ef])
        J_ab = np.einsum("r,ra,rb->ab", alpha_e_np[ef], u_4_np[a], u_4_np[b])
        J_ba = np.einsum("r,rb,ra->ba", alpha_e_np[eb], u_4_np[b], u_4_np[a])
        max_sym_err = max(max_sym_err, float(np.max(np.abs(J_ab - J_ba.T))))
        if float(np.linalg.norm(J_ab)) > 0.0:
            active_edges += 1
            J_sym = 0.5 * (J_ab + J_ba.T)
            nbr_idx[a].append(b)
            nbr_j[a].append(J_sym)
            nbr_idx[b].append(a)
            nbr_j[b].append(J_sym.T)
    assert max_sym_err < 1e-5, f"{prefix} Rung 4 J_ij symmetry error {max_sym_err}"

    log_pi_cf4 = np.log(np.maximum(pi_cf4, 1e-12))
    full_db_err = verify_coupled_potts_db(w_site_4, alpha_4, omega_e_4, nbr_idx, nbr_j, Q_syn4, Q_nsyn4, log_pi_cf4)
    assert full_db_err < 1e-10, f"{prefix} Rung 4 coupled DB error {full_db_err}"
    coupled_sim = CoupledPottsSimulator(w_site_4, alpha_4, omega_e_4, nbr_idx, nbr_j, Q_syn4, Q_nsyn4)

    calibration = {
        "Rung0_MG94": {"c_tree": c_tree_0, "omega": omega_0, "tree_total_ll": ll0, "ll_diff_vs_saved": ll0_diff},
        "Rung2a_MG94_ESM2": {"c_tree": c_tree_2a, "beta_0": beta_2a, "omega_e": omega_e_2a, "tree_total_ll": ll2a, "ll_diff_vs_saved": ll2a_diff},
        "Rung3_HyphAeon_SiteOnly": {"c_tree": c_tree_3, "tree_total_ll": ll3, "ll_diff_vs_saved": ll3_diff},
        "Rung4_HyphAeon_Full": {
            "c_tree": c_tree_3,
            "n_active_edges": active_edges,
            "n_candidate_edges": n_undir,
            "max_sym_err": max_sym_err,
            "full_coupled_db_err": full_db_err,
        },
    }
    print(
        f"[{prefix.upper()}] Calibration OK: R0 diff={ll0_diff:.2e} (c={c_tree_0:.4f}) | "
        f"R2a diff={ll2a_diff:.2e} (c={c_tree_2a:.4f}) | R3 diff={ll3_diff:.2e} (c={c_tree_3:.4f}) | "
        f"R4 sym={max_sym_err:.2e} db={full_db_err:.2e} edges={active_edges}/{n_undir}",
        flush=True,
    )

    return {
        "prefix": prefix,
        "L": L,
        "enc_codons": enc_codons,
        "dist_mat": dist_mat,
        "meta": meta,
        "root": root,
        "calibration": calibration,
        "rungs": {
            "Rung0_MG94": {"type": "uncoupled", "c_tree": c_tree_0, "Q_b": Q0_b},
            "Rung2a_MG94_ESM2": {"type": "uncoupled", "c_tree": c_tree_2a, "Q_b": Q2a_b},
            "Rung3_HyphAeon_SiteOnly": {"type": "uncoupled", "c_tree": c_tree_3, "Q_b": Q3_b},
            "Rung4_HyphAeon_Full": {"type": "coupled", "c_tree": c_tree_3, "coupled_sim": coupled_sim},
        },
    }


def summarize_records(records: List[dict], include_pll: bool = False) -> dict:
    metrics = ["seq_identity", "mean_plddt", "ca_rmsd", "tm_score"]
    if include_pll:
        metrics.append("esm2_pll")
    out = {"n": len(records)}
    for m in metrics:
        vals = np.array([r[m] for r in records], dtype=np.float64)
        assert np.all(np.isfinite(vals)), f"NaN/Inf in summary metric {m}"
        out[m] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "median": float(np.median(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    plddts = np.array([r["mean_plddt"] for r in records], dtype=np.float64)
    tms = np.array([r["tm_score"] for r in records], dtype=np.float64)
    rmsds = np.array([r["ca_rmsd"] for r in records], dtype=np.float64)
    out["frac_plddt_ge_70"] = float(np.mean(plddts >= 70.0))
    out["frac_plddt_ge_80"] = float(np.mean(plddts >= 80.0))
    out["frac_tm_ge_05"] = float(np.mean(tms >= 0.5))
    out["frac_tm_ge_07"] = float(np.mean(tms >= 0.7))
    out["frac_rmsd_le_2"] = float(np.mean(rmsds <= 2.0))
    return out


def compute_esm2_650m_pll_batch(seqs: List[str], device: torch.device, batch_size: int = 64) -> Dict[str, float]:
    """Compute exact single-site masked pseudo-log-likelihood (nats/residue) using ESM-2 650M."""
    unique_seqs = []
    seen = set()
    for s in seqs:
        if s not in seen:
            seen.add(s)
            unique_seqs.append(s)

    print(f"\n[ESM-2 650M PLL] Scoring {len(unique_seqs)} unique TPK1 sequences on {device} (batch_size={batch_size})...", flush=True)
    t0 = time.time()
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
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
            pll = ll_sum / L
            assert math.isfinite(pll), f"Non-finite PLL for seq {idx}"
            pll_map[seq] = pll
            if (idx + 1) % 10 == 0 or (idx + 1) == len(unique_seqs):
                print(
                    f"  [ESM-2 PLL] {idx+1}/{len(unique_seqs)} | last={pll:.4f} nats/res | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
    return pll_map


def collect_regime_a_seqs(
    gene_bundle: dict,
    region_name: str,
    region_slice: slice,
    seed_base: int,
) -> dict:
    """Regime A sequence generation: WT + 8 most-diverged orthologs + 8 64-taxon simulated tips per rung."""
    enc_codons = gene_bundle["enc_codons"]
    enc_sub = enc_codons[region_slice]
    enc_taxa = gene_bundle["meta"]["enc_taxa"]
    dist_mat = gene_bundle["dist_mat"]
    root = gene_bundle["root"]

    root_cod = np.where(enc_codons[:, 0] < 61, enc_codons[:, 0], 0)
    wt_seq = codons_to_aa_str(enc_sub[:, 0])
    assert "-" not in wt_seq, f"Unexpected gap in WT {region_name}"

    selected_taxa = select_diverged_orthologs(enc_sub, enc_taxa, dist_mat, k=8)
    print(
        f"[Regime A: {region_name}] Top 8 diverged taxa: "
        + ", ".join(f"{t['taxon']}(d={t['tree_dist_from_hg38']:.3f},id={t['nat_seq_identity_to_wt']:.3f})" for t in selected_taxa),
        flush=True,
    )

    groups: Dict[str, List[dict]] = {"Natural_Orthologs": []}
    for tinfo in selected_taxa:
        col_sub = enc_sub[:, tinfo["taxon_idx"]]
        valid_mask = (enc_sub[:, 0] < 61) & (col_sub < 61)
        wt_idx = np.nonzero(valid_mask)[0]
        ungapped_pos = np.nonzero(col_sub < 61)[0]
        pos_map = {int(orig): int(u) for u, orig in enumerate(ungapped_pos)}
        orth_idx = np.array([pos_map[int(p)] for p in wt_idx], dtype=np.int64)
        orth_seq = codons_to_aa_str(col_sub[ungapped_pos])
        groups["Natural_Orthologs"].append({
            "taxon": tinfo["taxon"],
            "taxon_idx": tinfo["taxon_idx"],
            "tree_dist_from_hg38": tinfo["tree_dist_from_hg38"],
            "seq": orth_seq,
            "sha16": seq_sha16(orth_seq),
            "aligned_orth_idx": orth_idx.tolist(),
            "aligned_wt_idx": wt_idx.tolist(),
        })

    for r_idx, r_name in enumerate(RUNG_ORDER):
        r_cfg = gene_bundle["rungs"][r_name]
        rng = np.random.default_rng(seed_base + r_idx)
        if r_cfg["type"] == "uncoupled":
            leaves = simulate_uncoupled_tree(root, root_cod, r_cfg["c_tree"], r_cfg["Q_b"], rng)
        else:
            leaves = r_cfg["coupled_sim"].simulate_tree(root, root_cod, r_cfg["c_tree"], rng)

        groups[r_name] = []
        for tinfo in selected_taxa:
            sim_cod_sub = leaves[tinfo["taxon"]][region_slice]
            sim_seq = codons_to_aa_str(sim_cod_sub)
            groups[r_name].append({
                "taxon": tinfo["taxon"],
                "taxon_idx": tinfo["taxon_idx"],
                "tree_dist_from_hg38": tinfo["tree_dist_from_hg38"],
                "seq": sim_seq,
                "sha16": seq_sha16(sim_seq),
            })

    return {
        "region": region_name,
        "L": len(wt_seq),
        "wt": {
            "seq": wt_seq,
            "sha16": seq_sha16(wt_seq),
        },
        "selected_taxa": selected_taxa,
        "groups": groups,
    }


def collect_regime_b_seqs(
    gene_bundle: dict,
    t_trees: List[float],
    n_reps: int = 4,
    seed_base: int = 9000,
) -> dict:
    """Regime B sequence generation: deep-divergence single-branch trajectories on TPK1."""
    enc_codons = gene_bundle["enc_codons"]
    root_cod = np.where(enc_codons[:, 0] < 61, enc_codons[:, 0], 0)
    results: Dict[str, Dict[str, List[dict]]] = {}

    for r_idx, r_name in enumerate(RUNG_ORDER):
        r_cfg = gene_bundle["rungs"][r_name]
        results[r_name] = {}
        if r_cfg["type"] == "coupled":
            c0, a0, w0, d0 = r_cfg["coupled_sim"].init_state(root_cod)
        for t_idx, t_tree in enumerate(t_trees):
            t_key = f"{t_tree:.1f}"
            results[r_name][t_key] = []
            t_branch = r_cfg["c_tree"] * t_tree
            for rep in range(n_reps):
                rng = np.random.default_rng(seed_base + r_idx * 100 + t_idx * 10 + rep)
                if r_cfg["type"] == "uncoupled":
                    c_end, n_syn, n_nsyn = simulate_branch_codon_gillespie(root_cod, t_branch, r_cfg["Q_b"], rng)
                else:
                    c_end, _, _, _, n_syn, n_nsyn = r_cfg["coupled_sim"].evolve_branch(c0, a0, w0, d0, t_branch, rng)
                sim_seq = codons_to_aa_str(c_end)
                results[r_name][t_key].append({
                    "t_tree": float(t_tree),
                    "branch_length_scaled": float(t_branch),
                    "rep": int(rep),
                    "n_syn_events": int(n_syn),
                    "n_nsyn_events": int(n_nsyn),
                    "seq": sim_seq,
                    "sha16": seq_sha16(sim_seq),
                })
    return results


def load_cached_pdb_coords(seq: str, pdb_cache: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    h = seq_sha16(seq)
    if h not in pdb_cache:
        cache_path = CACHE_DIR / f"{h}.pdb"
        if not cache_path.exists():
            raise FileNotFoundError(f"Missing cached PDB {cache_path} for len={len(seq)}")
        coords, plddts, _ = parse_pdb_ca(cache_path.read_text())
        assert len(coords) == len(seq), f"PDB {h} CA count {len(coords)} != {len(seq)}"
        pdb_cache[h] = (coords, plddts)
    return pdb_cache[h]


def score_from_cached_pdbs(seqs_data: dict) -> dict:
    """Compute structural metrics from cached PDBs and assemble final foldability_benchmark.json."""
    pdb_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    out_reg_a = {}

    for region_key in ["tpk1", "foxp3_forkhead"]:
        src = seqs_data["regime_a"][region_key]
        wt_seq = src["wt"]["seq"]
        wt_coords, wt_plddts = load_cached_pdb_coords(wt_seq, pdb_cache)
        wt_plddt_mean = float(np.mean(wt_plddts))
        assert math.isfinite(wt_plddt_mean) and wt_plddt_mean > 80.0, f"WT {region_key} pLDDT={wt_plddt_mean}"
        wt_entry = {
            "seq": wt_seq,
            "sha16": src["wt"]["sha16"],
            "mean_plddt": wt_plddt_mean,
            "ca_rmsd": 0.0,
            "tm_score": 1.0,
            "seq_identity": 1.0,
        }
        if "esm2_pll" in src["wt"]:
            wt_entry["esm2_pll"] = src["wt"]["esm2_pll"]

        groups = {}
        for gname in ["Natural_Orthologs"] + RUNG_ORDER:
            groups[gname] = []
            for item in src["groups"][gname]:
                coords, plddts = load_cached_pdb_coords(item["seq"], pdb_cache)
                aligned_idx = None
                if len(item["seq"]) != len(wt_seq) and "aligned_orth_idx" in item:
                    aligned_idx = (
                        np.array(item["aligned_orth_idx"], dtype=np.int64),
                        np.array(item["aligned_wt_idx"], dtype=np.int64),
                    )
                m = compute_structure_metrics(item["seq"], wt_seq, coords, plddts, wt_coords, aligned_idx=aligned_idx)
                rec = dict(item)
                rec.update(m)
                rec.pop("aligned_orth_idx", None)
                rec.pop("aligned_wt_idx", None)
                groups[gname].append(rec)

        has_pll = region_key == "tpk1"
        summary = {
            gname: summarize_records(groups[gname], include_pll=has_pll)
            for gname in ["Natural_Orthologs"] + RUNG_ORDER
        }
        out_reg_a[region_key] = {
            "region": src["region"],
            "L": src["L"],
            "wt": wt_entry,
            "selected_taxa": src["selected_taxa"],
            "groups": groups,
            "summary": summary,
        }

    # Regime B (TPK1)
    wt_tpk1_seq = out_reg_a["tpk1"]["wt"]["seq"]
    wt_tpk1_coords, _ = pdb_cache[out_reg_a["tpk1"]["wt"]["sha16"]]
    reg_b_src = seqs_data["regime_b"]["tpk1"]["records"]
    reg_b_records: Dict[str, Dict[str, List[dict]]] = {}
    reg_b_summary: Dict[str, Dict[str, dict]] = {}
    for r_name in RUNG_ORDER:
        reg_b_records[r_name] = {}
        reg_b_summary[r_name] = {}
        for t_key in ["0.5", "1.0", "2.0"]:
            reg_b_records[r_name][t_key] = []
            for item in reg_b_src[r_name][t_key]:
                coords, plddts = load_cached_pdb_coords(item["seq"], pdb_cache)
                m = compute_structure_metrics(item["seq"], wt_tpk1_seq, coords, plddts, wt_tpk1_coords, aligned_idx=None)
                rec = dict(item)
                rec.update(m)
                reg_b_records[r_name][t_key].append(rec)
            reg_b_summary[r_name][t_key] = summarize_records(reg_b_records[r_name][t_key], include_pll=True)

    return {
        "benchmark": "HyphAeon-Gen 3D Foldability & ESM-2 PLL Benchmark",
        "seed": seqs_data["seed"],
        "esmfold_source": "local_transformers_facebook_esmfold_v1_and_esmatlas_cache",
        "esm2_model": seqs_data["esm2_model"],
        "n_unique_folded_sequences": len(pdb_cache),
        "n_unique_tpk1_pll_sequences": seqs_data["n_unique_tpk1_pll_sequences"],
        "calibration": seqs_data["calibration"],
        "regime_a": out_reg_a,
        "regime_b": {
            "tpk1": {
                "L": 243,
                "t_trees": [0.5, 1.0, 2.0],
                "n_reps": 4,
                "records": reg_b_records,
                "summary": reg_b_summary,
            }
        },
    }


def print_summary_tables(out: dict):
    print("\n" + "=" * 96)
    print("REGIME A: 64-TAXON REAL TREE TIPS (8 MOST-DIVERGED MAMMALS VS HUMAN WT)")
    print("=" * 96)
    for region_key, title in [("tpk1", "TPK1 (L=243)"), ("foxp3_forkhead", "FOXP3 Forkhead (336:421, L=85)")]:
        reg = out["regime_a"][region_key]
        has_pll = "esm2_pll" in reg["wt"]
        print(f"\n--- {title} | WT pLDDT = {reg['wt']['mean_plddt']:.2f}" + (f" | WT ESM-2 PLL = {reg['wt']['esm2_pll']:.4f}" if has_pll else "") + " ---")
        hdr = f"{'Group':<26s} {'SeqID':>8s} {'pLDDT':>12s} {'RMSD(A)':>12s} {'TM-score':>12s} {'TM>=0.7':>8s}"
        if has_pll:
            hdr += f" {'ESM2-PLL':>12s}"
        print(hdr)
        print("-" * len(hdr))
        for gname in ["Natural_Orthologs"] + RUNG_ORDER:
            s = reg["summary"][gname]
            line = (
                f"{gname:<26s} "
                f"{s['seq_identity']['mean']:>8.3f} "
                f"{s['mean_plddt']['mean']:>6.2f}±{s['mean_plddt']['std']:<5.2f} "
                f"{s['ca_rmsd']['mean']:>6.2f}±{s['ca_rmsd']['std']:<5.2f} "
                f"{s['tm_score']['mean']:>6.3f}±{s['tm_score']['std']:<5.3f} "
                f"{s['frac_tm_ge_07']:>8.2f}"
            )
            if has_pll:
                line += f" {s['esm2_pll']['mean']:>6.3f}±{s['esm2_pll']['std']:<5.3f}"
            print(line)

    print("\n" + "=" * 96)
    print("REGIME B: DEEP-DIVERGENCE SINGLE-BRANCH STRESS TEST ON TPK1 (L=243, 4 REPS PER CELL)")
    print("=" * 96)
    reg_b = out["regime_b"]["tpk1"]
    hdr = f"{'t_tree':>6s} {'Rung':<26s} {'SeqID':>8s} {'pLDDT':>12s} {'RMSD(A)':>12s} {'TM-score':>12s} {'TM>=0.7':>8s} {'ESM2-PLL':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for t_key in ["0.5", "1.0", "2.0"]:
        for r_name in RUNG_ORDER:
            s = reg_b["summary"][r_name][t_key]
            print(
                f"{t_key:>6s} {r_name:<26s} "
                f"{s['seq_identity']['mean']:>8.3f} "
                f"{s['mean_plddt']['mean']:>6.2f}±{s['mean_plddt']['std']:<5.2f} "
                f"{s['ca_rmsd']['mean']:>6.2f}±{s['ca_rmsd']['std']:<5.2f} "
                f"{s['tm_score']['mean']:>6.3f}±{s['tm_score']['std']:<5.3f} "
                f"{s['frac_tm_ge_07']:>8.2f} "
                f"{s['esm2_pll']['mean']:>6.3f}±{s['esm2_pll']['std']:<5.3f}"
            )
    print("=" * 96 + "\n", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--pll-batch-size", type=int, default=64)
    parser.add_argument("--stage", type=str, default="all", choices=["all", "seqs_and_pll", "score_pdbs"])
    args = parser.parse_args()

    t_start = time.time()
    if args.stage in ("all", "seqs_and_pll"):
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Using torch device: {device}", flush=True)

        gen3, ckpt3, _, pi_cf3, _, Q_syn3, Q_nsyn3 = load_mg94_model(ASSETS / "hyphaeon_gen_mg94_site_best.pt", device)
        gen4, ckpt4, _, pi_cf4, _, Q_syn4, Q_nsyn4 = load_mg94_model(ASSETS / "hyphaeon_gen_mg94_best.pt", device)

        tpk1_bundle = build_gene_models("tpk1", device, gen3, ckpt3, pi_cf3, Q_syn3, Q_nsyn3, gen4, ckpt4, pi_cf4, Q_syn4, Q_nsyn4)
        foxp3_bundle = build_gene_models("foxp3", device, gen3, ckpt3, pi_cf3, Q_syn3, Q_nsyn3, gen4, ckpt4, pi_cf4, Q_syn4, Q_nsyn4)

        reg_a_tpk1_seqs = collect_regime_a_seqs(tpk1_bundle, "tpk1", slice(None), seed_base=args.seed + 100)
        reg_a_foxp3_seqs = collect_regime_a_seqs(foxp3_bundle, "foxp3_forkhead", slice(336, 421), seed_base=args.seed + 200)
        reg_b_tpk1_seqs = collect_regime_b_seqs(tpk1_bundle, t_trees=[0.5, 1.0, 2.0], n_reps=4, seed_base=args.seed + 300)

        del gen3, gen4
        if device.type == "mps":
            torch.mps.empty_cache()

        wt_tpk1_seq = reg_a_tpk1_seqs["wt"]["seq"]
        tpk1_seqs_for_pll = [wt_tpk1_seq]
        for gname in ["Natural_Orthologs"] + RUNG_ORDER:
            tpk1_seqs_for_pll.extend([r["seq"] for r in reg_a_tpk1_seqs["groups"][gname]])
        for r_name in RUNG_ORDER:
            for t_key in ["0.5", "1.0", "2.0"]:
                tpk1_seqs_for_pll.extend([r["seq"] for r in reg_b_tpk1_seqs[r_name][t_key]])

        pll_map = compute_esm2_650m_pll_batch(tpk1_seqs_for_pll, device=device, batch_size=args.pll_batch_size)

        reg_a_tpk1_seqs["wt"]["esm2_pll"] = pll_map[wt_tpk1_seq]
        for gname in ["Natural_Orthologs"] + RUNG_ORDER:
            for r in reg_a_tpk1_seqs["groups"][gname]:
                r["esm2_pll"] = pll_map[r["seq"]]
        for r_name in RUNG_ORDER:
            for t_key in ["0.5", "1.0", "2.0"]:
                for r in reg_b_tpk1_seqs[r_name][t_key]:
                    r["esm2_pll"] = pll_map[r["seq"]]

        unique_targets = []
        seen_sha = set()

        def add_target(seq: str, region: str):
            h = seq_sha16(seq)
            if h not in seen_sha:
                seen_sha.add(h)
                unique_targets.append({"sha16": h, "seq": seq, "len": len(seq), "region": region})

        add_target(reg_a_tpk1_seqs["wt"]["seq"], "tpk1")
        for gname in ["Natural_Orthologs"] + RUNG_ORDER:
            for r in reg_a_tpk1_seqs["groups"][gname]:
                add_target(r["seq"], "tpk1")
        for r_name in RUNG_ORDER:
            for t_key in ["0.5", "1.0", "2.0"]:
                for r in reg_b_tpk1_seqs[r_name][t_key]:
                    add_target(r["seq"], "tpk1")
        add_target(reg_a_foxp3_seqs["wt"]["seq"], "foxp3_forkhead")
        for gname in ["Natural_Orthologs"] + RUNG_ORDER:
            for r in reg_a_foxp3_seqs["groups"][gname]:
                add_target(r["seq"], "foxp3_forkhead")

        seqs_data = {
            "seed": args.seed,
            "esm2_model": "esm2_t33_650M_UR50D",
            "elapsed_stage1_sec": round(time.time() - t_start, 2),
            "n_unique_fold_targets": len(unique_targets),
            "n_unique_tpk1_pll_sequences": len(pll_map),
            "calibration": {
                "tpk1": tpk1_bundle["calibration"],
                "foxp3": foxp3_bundle["calibration"],
            },
            "unique_fold_targets": unique_targets,
            "regime_a": {
                "tpk1": reg_a_tpk1_seqs,
                "foxp3_forkhead": reg_a_foxp3_seqs,
            },
            "regime_b": {
                "tpk1": {
                    "L": 243,
                    "t_trees": [0.5, 1.0, 2.0],
                    "n_reps": 4,
                    "records": reg_b_tpk1_seqs,
                }
            },
        }
        dump_strict_json(seqs_data, SEQS_PLL_JSON)
        print(
            f"\nSAVED {SEQS_PLL_JSON} | unique_fold_targets={len(unique_targets)} | "
            f"tpk1_pll={len(pll_map)} | elapsed={seqs_data['elapsed_stage1_sec']}s",
            flush=True,
        )
        if args.stage == "seqs_and_pll":
            return

    if args.stage == "score_pdbs":
        preflight_require_paths(
            [("foldability_seqs_and_pll_json", SEQS_PLL_JSON), ("esmfold_pdb_cache_dir", CACHE_DIR)],
            script_name="run_foldability_benchmark.py",
        )
        seqs_data = json.loads(SEQS_PLL_JSON.read_text(encoding="utf-8"))

    if args.stage == "all":
        for tgt in seqs_data["unique_fold_targets"]:
            fetch_esmfold_pdb(tgt["seq"], CACHE_DIR, max_tries=4, pause_sec=0.15)

    out = score_from_cached_pdbs(seqs_data)
    out["elapsed_sec"] = round(time.time() - t_start, 2)
    dump_strict_json(out, OUT_JSON)
    print(f"\nSAVED {OUT_JSON} ({out['n_unique_folded_sequences']} PDBs scored) in {out['elapsed_sec']}s", flush=True)
    print_summary_tables(out)


if __name__ == "__main__":
    main()
