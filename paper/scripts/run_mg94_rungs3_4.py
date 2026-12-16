#!/usr/bin/env python3
"""Evaluate Rung 3 (HyphAeon-Gen MG94 Site-Only) and Rung 4 (Full + Sparse J_ij) on TPK1 / FOXP3."""

import argparse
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
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr, wasserstein_distance

PAPER_SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = PAPER_SCRIPTS.parent.parent
TOGA_SCRIPTS = REPO_ROOT.parent / "hyphaeon_gen_toga"
ASSETS = REPO_ROOT / "checkpoints"

sys.path.insert(0, str(PAPER_SCRIPTS))
sys.path.insert(0, str(REPO_ROOT / "src"))

from _paper_contracts import dump_strict_json, preflight_require_paths  # noqa: E402
from run_tpk1_mg94_ladder import (  # noqa: E402
    CODON_TO_AA_IDX,
    GRANTHAM_MAT,
    NSYN_MASK,
    NUC_MAP as MG94_TOPO_NUC,
    SENSE_CODONS,
    SN_MASK,
    SYN_MASK,
    cherry_codon_decomposition,
    compute_branch_probs_batch,
    evaluate_codon_simulation,
    felsenstein_site_lls,
    hb_phi_np,
    parse_newick,
    prepare_tree_arrays,
    sample_codon_cherries,
    score_variants,
    verify_codon_invariants,
)


def install_numpy_pickle_shim():
    if "numpy._core" not in sys.modules:
        import numpy.core as _np_core
        sys.modules["numpy._core"] = _np_core
        for _sub in ("multiarray", "numeric", "_multiarray_umath", "umath"):
            if hasattr(_np_core, _sub):
                sys.modules.setdefault(f"numpy._core.{_sub}", getattr(_np_core, _sub))


def build_mg94_from_fields(
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_e_vec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact reversible [B, 61, 61] codon Q and [B, 61] pi from site AA log-potentials w_site."""
    B = w_site.shape[0]
    w_c = w_site[:, CODON_TO_AA_IDX].astype(np.float64)
    w_c_shift = w_c - np.max(w_c, axis=-1, keepdims=True)
    pi_b = pi_cf[None, :] * np.exp(w_c_shift)
    pi_b /= pi_b.sum(axis=-1, keepdims=True)

    delta = w_c[:, None, :] - w_c[:, :, None]  # [B, 61, 61]
    phi = hb_phi_np(delta)
    Q_b = np.zeros((B, 61, 61), dtype=np.float64)
    syn_ii, syn_jj = np.nonzero(SYN_MASK)
    nsyn_ii, nsyn_jj = np.nonzero(NSYN_MASK)
    Q_b[:, syn_ii, syn_jj] = alpha_vec[:, None] * Q_syn[None, syn_ii, syn_jj]
    Q_b[:, nsyn_ii, nsyn_jj] = alpha_vec[:, None] * omega_e_vec[:, None] * Q_nsyn[None, nsyn_ii, nsyn_jj] * phi[:, nsyn_ii, nsyn_jj]
    diag_sum = Q_b.sum(axis=-1)
    idx61 = np.arange(61)
    Q_b[:, idx61, idx61] = -diag_sum
    return Q_b, pi_b


def make_hky_f64(pi_pos: np.ndarray, kappa: float, mg94_topo: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact float64 CF3x4 pi_cf and HKY Q_syn, Q_nsyn (neutral rate = 3.0 subst/codon)."""
    pi_p = pi_pos.astype(np.float64)
    codon_nuc = np.array([[MG94_TOPO_NUC[c[0]], MG94_TOPO_NUC[c[1]], MG94_TOPO_NUC[c[2]]] for c in SENSE_CODONS], dtype=np.int64)
    pi_cf = np.array([pi_p[0, codon_nuc[c, 0]] * pi_p[1, codon_nuc[c, 1]] * pi_p[2, codon_nuc[c, 2]] for c in range(61)], dtype=np.float64)
    pi_cf /= pi_cf.sum()
    pi_tgt = pi_p[mg94_topo["tgt_pos"], mg94_topo["tgt_nuc"]]
    Q_mut = (kappa * mg94_topo["ti_mask"].astype(np.float64) + mg94_topo["tv_mask"].astype(np.float64)) * pi_tgt
    mean_rate = float(np.sum(pi_cf * Q_mut.sum(axis=1)))
    Q_mut *= 3.0 / max(mean_rate, 1e-12)
    Q_syn = Q_mut * mg94_topo["syn_mask"].astype(np.float64)
    Q_nsyn = Q_mut * mg94_topo["nsyn_mask"].astype(np.float64)
    return pi_cf, Q_syn, Q_nsyn


def load_mg94_model(ckpt_path: Path, device: torch.device):
    preflight_require_paths(
        [
            ("legacy_mg94_checkpoint", ckpt_path),
            ("external_toga_training_dir", TOGA_SCRIPTS),
        ],
        script_name="run_mg94_rungs3_4.py",
        note="Legacy v3 MG94 checkpoints and external hyphaeon_gen_toga scripts are archival training prerequisites.",
    )
    if str(TOGA_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(TOGA_SCRIPTS))
    if (ASSETS / "aeon_src").exists() and str(ASSETS / "aeon_src") not in sys.path:
        sys.path.insert(0, str(ASSETS / "aeon_src"))

    from hyphaeon_gen.aeon_backbone import PhyloAxialTransformer as _PhyloAxialTransformer
    from m3_step2_train_mg94_mps import (
        MG94_TOPO,
        HyphAeonGenMG94,
        make_hky_mutation_matrices,
    )

    install_numpy_pickle_shim()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    epi_cfg = ckpt["epi_cfg"]
    pi_pos = ckpt["pi_pos"].astype(np.float64)
    pi_cf_ckpt = ckpt["pi_cf"].astype(np.float64)
    pi_cf, Q_syn_f64, Q_nsyn_f64 = make_hky_f64(pi_pos, float(ckpt["kappa"]), MG94_TOPO)
    pi_aa_cf = np.bincount(CODON_TO_AA_IDX, weights=pi_cf, minlength=20).astype(np.float64)
    Q_syn_np, Q_nsyn_np = make_hky_mutation_matrices(pi_pos.astype(np.float32), pi_cf_ckpt.astype(np.float32), float(ckpt["kappa"]))

    aeon = _PhyloAxialTransformer(
        num_tokens=cfg["num_tokens"], embed_dim=cfg["embed_dim"], num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"], window_size=cfg["window_size"], max_species=cfg["max_species"],
        dropout=0.0, max_k=cfg["max_k"], num_thresholds=cfg["num_thresholds"],
    )
    gen = HyphAeonGenMG94(
        aeon,
        beta_0=float(ckpt["beta_0"]),
        c_mg94=float(ckpt["c_mg94"]),
        omega_e0=float(ckpt["omega_e0"]),
        kappa=float(ckpt["kappa"]),
        Q_syn=torch.tensor(Q_syn_np, dtype=torch.float32, device=device),
        Q_nsyn=torch.tensor(Q_nsyn_np, dtype=torch.float32, device=device),
        log_pi_cf=torch.log(torch.tensor(pi_cf.astype(np.float32), dtype=torch.float32, device=device)),
        log_pi_aa_cf=torch.log(torch.tensor(pi_aa_cf.astype(np.float32), dtype=torch.float32, device=device)),
        codon_to_aa=torch.tensor(CODON_TO_AA_IDX, dtype=torch.long, device=device),
        edge_feat_dim=epi_cfg["edge_feat_dim"],
        use_sparse_gate=epi_cfg["use_sparse_gate"],
        pi_center=epi_cfg["pi_center"],
    )
    missing, unexpected = gen.load_state_dict(ckpt["state_dict"], strict=True)
    assert len(missing) == 0 and len(unexpected) == 0
    gen.eval().to(device)
    return gen, ckpt, pi_pos, pi_cf, pi_aa_cf, Q_syn_f64, Q_nsyn_f64


def run_coupled_cherry_decomp(
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_e_vec: np.ndarray,
    nbr_idx: List[List[int]],
    nbr_j: List[List[np.ndarray]],
    c_tree: float,
    enc_codons: np.ndarray,
    dist_mat: np.ndarray,
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
) -> Tuple[dict, np.ndarray]:
    """Exact 16-cherry coupled 61x61 codon decomposition matching HyphAeonGenMG94 forward physics."""
    L = w_site.shape[0]
    cherries = sample_codon_cherries(enc_codons, dist_mat)
    M = len(cherries)
    ts = np.array([c_tree * p[0] for p in cherries], dtype=np.float64)

    joint, stat, cond = [], [], []
    var_cod_cond, var_aa_cond = [], []
    site_joint_ll = np.zeros(L, dtype=np.float64)
    site_cnt = np.zeros(L, dtype=np.int64)

    for m, (_, ti, tj) in enumerate(cherries):
        cx = enc_codons[:, ti]
        cy = enc_codons[:, tj]
        ax = np.where(cx < 61, CODON_TO_AA_IDX[np.minimum(cx, 60)], 20)
        ay = np.where(cy < 61, CODON_TO_AA_IDX[np.minimum(cy, 60)], 20)
        w_m = w_site.copy()
        for i in range(L):
            for j, J_ij in zip(nbr_idx[i], nbr_j[i]):
                if ax[j] < 20:
                    w_m[i] += 0.5 * J_ij[:, ax[j]]
                if ay[j] < 20:
                    w_m[i] += 0.5 * J_ij[:, ay[j]]

        Qb, pib = build_mg94_from_fields(Q_syn, Q_nsyn, pi_cf, w_m, alpha_vec, omega_e_vec)
        P_m = compute_branch_probs_batch(Qb, pib, np.array([ts[m]]))[:, 0, :, :]  # [L, 61, 61]
        valid = (cx < 61) & (cy < 61)
        idx = np.nonzero(valid)[0]
        lpi = np.log(np.maximum(pib[idx, cx[idx]], 1e-12))
        ltr = np.log(np.maximum(P_m[idx, cx[idx], cy[idx]], 1e-12))
        jl = lpi + ltr
        joint.extend(jl.tolist())
        stat.extend(lpi.tolist())
        cond.extend(ltr.tolist())
        site_joint_ll[idx] += jl
        site_cnt[idx] += 1
        dc = cx[idx] != cy[idx]
        if np.any(dc):
            var_cod_cond.extend(ltr[dc].tolist())
        da = CODON_TO_AA_IDX[cx[idx]] != CODON_TO_AA_IDX[cy[idx]]
        if np.any(da):
            var_aa_cond.extend(ltr[da].tolist())

    res = {
        "n_pairs": len(joint),
        "joint_ll_per_codon": float(np.mean(joint)),
        "stationary_ll_per_codon": float(np.mean(stat)),
        "cond_ll_per_codon": float(np.mean(cond)),
        "var_codon_cond_ll": float(np.mean(var_cod_cond)),
        "n_var_codon_pairs": len(var_cod_cond),
        "var_aa_cond_ll": float(np.mean(var_aa_cond)),
        "n_var_aa_pairs": len(var_aa_cond),
    }
    return res, site_joint_ll / np.maximum(site_cnt, 1)


def verify_coupled_potts_db(
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_e_vec: np.ndarray,
    nbr_idx: List[List[int]],
    nbr_j: List[List[np.ndarray]],
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    log_pi_cf: np.ndarray,
) -> float:
    """Verify exact microscopic detailed balance on 100 random nonsynonymous single-codon moves in full 61^L space."""
    L = w_site.shape[0]
    rng = np.random.default_rng(101)
    max_err = 0.0
    c_seq = rng.integers(0, 61, size=L)
    nsyn_nbrs = [np.nonzero(NSYN_MASK[c])[0] for c in range(61)]

    def total_energy(seq):
        aa = CODON_TO_AA_IDX[seq]
        e1 = float(np.sum(log_pi_cf[seq] + w_site[np.arange(L), aa]))
        e2 = 0.0
        for i in range(L):
            ai = aa[i]
            for j, J_ij in zip(nbr_idx[i], nbr_j[i]):
                e2 += 0.5 * float(J_ij[ai, aa[j]])
        return e1 + e2

    def cond_energy_vec(seq, i):
        aa = CODON_TO_AA_IDX[seq]
        w = w_site[i].copy()
        for j, J_ij in zip(nbr_idx[i], nbr_j[i]):
            w += J_ij[:, aa[j]]
        return w

    for _ in range(100):
        i = int(rng.integers(0, L))
        c_old = int(c_seq[i])
        cands = nsyn_nbrs[c_old]
        c_new = int(rng.choice(cands))
        c_alt = c_seq.copy()
        c_alt[i] = c_new

        E_old = total_energy(c_seq)
        E_new = total_energy(c_alt)

        wc = cond_energy_vec(c_seq, i)[CODON_TO_AA_IDX]
        q_fwd = alpha_vec[i] * omega_e_vec[i] * Q_nsyn[c_old, c_new] * float(hb_phi_np(wc[c_new] - wc[c_old]))
        q_bwd = alpha_vec[i] * omega_e_vec[i] * Q_nsyn[c_new, c_old] * float(hb_phi_np(wc[c_old] - wc[c_new]))
        # Account for pi_cf in single-codon mutation Q_nsyn: log(pi_cf[c']*Q_nsyn[c',c] / (pi_cf[c]*Q_nsyn[c,c'])) == 0
        lhs = E_old + math.log(max(q_fwd, 1e-300))
        rhs = E_new + math.log(max(q_bwd, 1e-300))
        max_err = max(max_err, abs(lhs - rhs))
        c_seq = c_alt
    return max_err


def run_coupled_gillespie_sim(
    root,
    enc_taxa: List[str],
    true_codons: np.ndarray,
    c_tree: float,
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_e_vec: np.ndarray,
    nbr_idx: List[List[int]],
    nbr_j: List[List[np.ndarray]],
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    n_reps: int = 5,
) -> dict:
    """Exact coupled 61^L codon Gillespie simulation across 64 taxa."""
    L = true_codons.shape[0]
    true_cod = true_codons.T  # [64, L]
    true_aas = np.where(true_cod < 61, CODON_TO_AA_IDX[np.minimum(true_cod, 60)], 20)
    root_cod = np.where(true_cod[0] < 61, true_cod[0], 0)
    root_aa = CODON_TO_AA_IDX[root_cod]

    # Precompute outgoing single-nucleotide codon neighbors for each codon 0..60
    syn_nbrs = [np.nonzero(SYN_MASK[c])[0] for c in range(61)]
    syn_q = [Q_syn[c, syn_nbrs[c]] for c in range(61)]
    nsyn_nbrs = [np.nonzero(NSYN_MASK[c])[0] for c in range(61)]
    nsyn_q = [Q_nsyn[c, nsyn_nbrs[c]] for c in range(61)]
    nsyn_aa = [CODON_TO_AA_IDX[nsyn_nbrs[c]] for c in range(61)]

    def site_exit_rates(i: int, c_i: int, w_loc_i: np.ndarray):
        a_i = CODON_TO_AA_IDX[c_i]
        r_syn = alpha_vec[i] * syn_q[c_i]
        delta = w_loc_i[nsyn_aa[c_i]] - w_loc_i[a_i]
        r_nsyn = alpha_vec[i] * omega_e_vec[i] * nsyn_q[c_i] * hb_phi_np(delta)
        tot = float(r_syn.sum() + r_nsyn.sum())
        return tot, r_syn, r_nsyn

    def init_state(c_init: np.ndarray):
        aa = CODON_TO_AA_IDX[c_init]
        w_loc = w_site.copy()
        for i in range(L):
            for j, J_ij in zip(nbr_idx[i], nbr_j[i]):
                w_loc[i] += J_ij[:, aa[j]]
        diag = np.array([site_exit_rates(i, int(c_init[i]), w_loc[i])[0] for i in range(L)], dtype=np.float64)
        return c_init.copy(), aa.copy(), w_loc, diag

    def evolve_branch(c_anc, aa_anc, w_anc, diag_anc, t_branch: float, rng: np.random.Generator):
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
            i = int(rng.choice(L, p=diag / R_tot))
            c_old = int(c_seq[i])
            tot_i, r_syn, r_nsyn = site_exit_rates(i, c_old, w_loc[i])
            if tot_i <= 0.0:
                continue
            r_all = np.concatenate([r_syn, r_nsyn])
            idx_pick = int(rng.choice(len(r_all), p=r_all / r_all.sum()))
            if idx_pick < len(r_syn):
                c_new = int(syn_nbrs[c_old][idx_pick])
                c_seq[i] = c_new
                n_syn += 1
                diag[i] = site_exit_rates(i, c_new, w_loc[i])[0]
            else:
                c_new = int(nsyn_nbrs[c_old][idx_pick - len(r_syn)])
                a_old = int(aa_seq[i])
                a_new = int(CODON_TO_AA_IDX[c_new])
                c_seq[i] = c_new
                aa_seq[i] = a_new
                n_nsyn += 1
                diag[i] = site_exit_rates(i, c_new, w_loc[i])[0]
                for j, J_ij in zip(nbr_idx[i], nbr_j[i]):
                    # Note nbr_j[i] stores J_ij [20_i, 20_j]; J_ji = J_ij.T
                    w_loc[j] += J_ij[a_new, :] - J_ij[a_old, :]
                    diag[j] = site_exit_rates(j, int(c_seq[j]), w_loc[j])[0]
            R_tot = float(diag.sum())
        return c_seq, aa_seq, w_loc, diag, n_syn, n_nsyn

    def pair_energy_per_site(aa_mat: np.ndarray) -> float:
        vals = []
        for t in range(aa_mat.shape[0]):
            aa = aa_mat[t]
            e = 0.0
            for i in range(L):
                ai = int(aa[i])
                if ai >= 20:
                    continue
                for j, J_ij in zip(nbr_idx[i], nbr_j[i]):
                    aj = int(aa[j])
                    if aj < 20:
                        e += 0.5 * float(J_ij[ai, aj])
            vals.append(e / L)
        return float(np.mean(vals))

    def aa_stats(aa_mat: np.ndarray):
        neffs, divs, granthams = [], [], []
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
    true_pair_e = pair_energy_per_site(true_aas)

    jsds, neff_w1s, ids, aa_divs, cod_divs, grans, ns_ratios, pair_es = [], [], [], [], [], [], [], []
    eps = 1e-4
    c0, a0, w0, d0 = init_state(root_cod)
    for rep in range(n_reps):
        rng = np.random.default_rng(7700 + rep)
        leaves: Dict[str, np.ndarray] = {}
        syn_tot, nsyn_tot = [0], [0]

        def dfs_sim(nd, c_s, a_s, w_s, d_s):
            if not nd.children:
                leaves[nd.name] = c_s
                return
            for ch in nd.children:
                c_ch, a_ch, w_ch, d_ch, ns, nns = evolve_branch(c_s, a_s, w_s, d_s, c_tree * ch.length, rng)
                syn_tot[0] += ns
                nsyn_tot[0] += nns
                dfs_sim(ch, c_ch, a_ch, w_ch, d_ch)

        dfs_sim(root, c0, a0, w0, d0)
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
        pair_es.append(pair_energy_per_site(sim_aa))

    return {
        "true_ref": {
            "id_to_hg38": true_id,
            "mean_pairwise_aa_div": true_aa_div,
            "mean_pairwise_codon_div": true_cod_div,
            "mean_neff": float(np.mean(true_neff)),
            "mean_grantham_from_hg38": true_gran,
            "mean_pair_energy_per_site": true_pair_e,
        },
        "mean_site_jsd": float(np.mean(jsds)),
        "neff_wasserstein": float(np.mean(neff_w1s)),
        "mean_id_to_hg38": float(np.mean(ids)),
        "mean_pairwise_aa_div": float(np.mean(aa_divs)),
        "mean_pairwise_codon_div": float(np.mean(cod_divs)),
        "mean_grantham_from_hg38": float(np.mean(grans)),
        "sim_nsyn_to_syn_changes_ratio": float(np.mean(ns_ratios)),
        "mean_pair_energy_per_site": float(np.mean(pair_es)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gene-dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data_dir = Path(args.gene_dir)
    npz = np.load(data_dir / f"{args.prefix}_bundle.npz")
    meta = json.loads((data_dir / f"{args.prefix}_meta.json").read_text())

    enc_codons = npz["enc_codons"].astype(np.int64)
    enc_aas = npz["enc_aas"].astype(np.int64)
    dist_mat = npz["dist_mat"].astype(np.float64)
    mds_coords = npz["mds_coords"].astype(np.float32)
    f_esm = npz["f_esm"].astype(np.float64)
    L = enc_codons.shape[0]

    p_esm = np.exp(f_esm)
    p_esm /= p_esm.sum(axis=1, keepdims=True)
    esm_neff = np.exp(-np.sum(p_esm * np.log(np.maximum(p_esm, 1e-12)), axis=1))

    root, postorder = parse_newick(meta["enc_newick"])
    _, leaf_lik, children_map, branch_lengths = prepare_tree_arrays(postorder, meta["enc_taxa"], enc_codons)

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

    # --- RUNG 3: HyphAeon-Gen MG94 Site-Only ---
    gen3, ckpt3, _, pi_cf3, pi_aa_cf3, Q_syn3, Q_nsyn3 = load_mg94_model(ASSETS / "hyphaeon_gen_mg94_site_best.pt", device)
    with torch.inference_mode():
        feat3, dh3, log_a3, log_o3 = gen3.encode_sites(gene_t)
        w_site_3 = (gen3.beta_0 * (gene_t["f_esm"] - gen3.log_pi_aa_cf.unsqueeze(0)) + dh3).cpu().numpy().astype(np.float64)
        alpha_3 = torch.exp(log_a3).cpu().numpy().astype(np.float64)
        omega_e_3 = (gen3.omega_e0 * torch.exp(log_o3)).cpu().numpy().astype(np.float64)
    Q3_b, pi3_b = build_mg94_from_fields(Q_syn3, Q_nsyn3, pi_cf3, w_site_3, alpha_3, omega_e_3)
    verify_codon_invariants(Q3_b[0], pi3_b[0])

    c_mg94_3 = float(ckpt3["c_mg94"])
    lls3_0param = felsenstein_site_lls(Q3_b, pi3_b, c_mg94_3, postorder, leaf_lik, children_map, branch_lengths)
    res_c3 = minimize_scalar(
        lambda lc: -float(felsenstein_site_lls(Q3_b, pi3_b, math.exp(lc), postorder, leaf_lik, children_map, branch_lengths).sum()),
        bounds=(math.log(0.1), math.log(10.0)), method="bounded", options={"xatol": 1e-3},
    )
    c_tree_3 = math.exp(float(res_c3.x))
    lls3 = felsenstein_site_lls(Q3_b, pi3_b, c_tree_3, postorder, leaf_lik, children_map, branch_lengths)
    cherry3 = cherry_codon_decomposition(Q3_b, pi3_b, c_tree_3, enc_codons, dist_mat)
    sim3 = evaluate_codon_simulation(root, meta["enc_taxa"], enc_codons, c_tree_3, Q3_b, n_reps=5)
    u_aa_3 = np.log(np.maximum(pi_aa_cf3[None, :], 1e-12)) + w_site_3
    var3 = score_variants(u_aa_3, enc_codons, meta["clinvar"], meta["proteingym"])
    print(f"[{args.prefix.upper()} Rung 3 Site-Only] ll={lls3.sum():.2f} ({lls3.mean():.4f}/site, 0p={lls3_0param.sum():.2f}) | c={c_tree_3:.3f} | cherry_var_aa={cherry3['var_aa_cond_ll']:.4f} | JSD={sim3['mean_site_jsd']:.4f}", flush=True)

    # --- RUNG 4: HyphAeon-Gen MG94 Full (+ Sparse J_ij) ---
    gen4, ckpt4, _, pi_cf4, pi_aa_cf4, Q_syn4, Q_nsyn4 = load_mg94_model(ASSETS / "hyphaeon_gen_mg94_best.pt", device)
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
    edge_j_fros = []
    for k in range(n_undir):
        ef, eb = 2 * k, 2 * k + 1
        a, b = int(e_src[ef]), int(e_dst[ef])
        J_ab = np.einsum("r,ra,rb->ab", alpha_e_np[ef], u_4_np[a], u_4_np[b])
        J_ba = np.einsum("r,rb,ra->ba", alpha_e_np[eb], u_4_np[b], u_4_np[a])
        max_sym_err = max(max_sym_err, float(np.max(np.abs(J_ab - J_ba.T))))
        fro = float(np.linalg.norm(J_ab))
        if fro > 0.0:
            active_edges += 1
            edge_j_fros.append(fro)
            J_sym = 0.5 * (J_ab + J_ba.T)
            nbr_idx[a].append(b)
            nbr_j[a].append(J_sym)
            nbr_idx[b].append(a)
            nbr_j[b].append(J_sym.T)
    assert max_sym_err < 1e-5, f"Symmetry error {max_sym_err}"
    sparse_zero_frac = 1.0 - (active_edges / max(n_undir, 1))

    log_pi_cf4 = np.log(np.maximum(pi_cf4, 1e-12))
    full_db_err = verify_coupled_potts_db(w_site_4, alpha_4, omega_e_4, nbr_idx, nbr_j, Q_syn4, Q_nsyn4, log_pi_cf4)
    assert full_db_err < 1e-10, f"Coupled DB err {full_db_err}"

    # Coupled Cherry Decomposition + 64-taxon Coupled Gillespie Simulation
    # Use c_tree_3 (same 1 global branch scale fit under Rung 3) so Rung 4 adds 0 extra branch parameters
    cherry4, site_cherry_lls4 = run_coupled_cherry_decomp(
        w_site_4, alpha_4, omega_e_4, nbr_idx, nbr_j, c_tree_3, enc_codons, dist_mat, Q_syn4, Q_nsyn4, pi_cf4,
    )
    cherry4_j0, _ = run_coupled_cherry_decomp(
        w_site_4, alpha_4, omega_e_4, [[] for _ in range(L)], [[] for _ in range(L)], c_tree_3, enc_codons, dist_mat, Q_syn4, Q_nsyn4, pi_cf4,
    )
    sim4 = run_coupled_gillespie_sim(
        root, meta["enc_taxa"], enc_codons, c_tree_3, w_site_4, alpha_4, omega_e_4, nbr_idx, nbr_j, Q_syn4, Q_nsyn4, n_reps=5,
    )
    sim4_j0 = run_coupled_gillespie_sim(
        root, meta["enc_taxa"], enc_codons, c_tree_3, w_site_4, alpha_4, omega_e_4, [[] for _ in range(L)], [[] for _ in range(L)], Q_syn4, Q_nsyn4, n_reps=5,
    )

    # Full WT Potts variant prediction (Rung 4) vs Stage-B J=0 (Rung 4 J=0)
    hg38_aa = np.where(enc_codons[:, 0] < 61, CODON_TO_AA_IDX[np.minimum(enc_codons[:, 0], 60)], 0)
    u_aa_4_j0 = np.log(np.maximum(pi_aa_cf4[None, :], 1e-12)) + w_site_4
    u_aa_4_full = u_aa_4_j0.copy()
    for i in range(L):
        for j, J_ij in zip(nbr_idx[i], nbr_j[i]):
            u_aa_4_full[i] += J_ij[:, int(hg38_aa[j])]
    var4 = score_variants(u_aa_4_full, enc_codons, meta["clinvar"], meta["proteingym"])
    var4_j0 = score_variants(u_aa_4_j0, enc_codons, meta["clinvar"], meta["proteingym"])

    n_obs = L * 64
    out = {
        "gene_id": meta["gene_id"],
        "L_core": L,
        "elapsed_sec": round(time.time() - t0, 1),
        "rungs": {
            "Rung3_MG94_HyphAeon_SiteOnly": {
                "n_gene_params": 1,
                "c_tree": c_tree_3,
                "c_mg94_zeroshot": c_mg94_3,
                "tree_total_ll": float(lls3.sum()),
                "tree_total_ll_0param": float(lls3_0param.sum()),
                "tree_ll_per_codon": float(lls3.mean()),
                "aic_1param": 2 * 1 - 2 * float(lls3.sum()),
                "bic_1param": 1 * math.log(n_obs) - 2 * float(lls3.sum()),
                "cherry_decomp": cherry3,
                "simulation_64taxa": sim3,
                "biology": {
                    "median_alpha": float(np.median(alpha_3)),
                    "median_omega_e": float(np.median(omega_e_3)),
                    "iqr_omega_e": [float(np.percentile(omega_e_3, 25)), float(np.percentile(omega_e_3, 75))],
                    "spearman_omega_e_vs_esm_neff": float(spearmanr(omega_e_3, esm_neff).statistic),
                },
                "variant_prediction": var3,
                "site_lls": [round(float(v), 5) for v in lls3],
                "site_alphas": [round(float(v), 5) for v in alpha_3],
                "site_omega_es": [round(float(v), 5) for v in omega_e_3],
            },
            "Rung4_MG94_HyphAeon_Full": {
                "n_gene_params": 1,
                "c_tree": c_tree_3,
                "n_candidate_edges": n_undir,
                "n_active_edges": active_edges,
                "sparse_zero_frac": sparse_zero_frac,
                "mean_active_J_fro": float(np.mean(edge_j_fros)) if edge_j_fros else 0.0,
                "max_sym_err": max_sym_err,
                "full_coupled_db_err": full_db_err,
                "cherry_decomp": cherry4,
                "cherry_decomp_stageB_j0": cherry4_j0,
                "simulation_64taxa": sim4,
                "simulation_64taxa_stageB_j0": sim4_j0,
                "biology": {
                    "median_alpha": float(np.median(alpha_4)),
                    "median_omega_e": float(np.median(omega_e_4)),
                    "iqr_omega_e": [float(np.percentile(omega_e_4, 25)), float(np.percentile(omega_e_4, 75))],
                    "spearman_omega_e_vs_esm_neff": float(spearmanr(omega_e_4, esm_neff).statistic),
                },
                "variant_prediction": var4,
                "variant_prediction_stageB_j0": var4_j0,
                "site_cherry_lls": [round(float(v), 5) for v in site_cherry_lls4],
                "site_alphas": [round(float(v), 5) for v in alpha_4],
                "site_omega_es": [round(float(v), 5) for v in omega_e_4],
            },
        },
    }
    out_path = data_dir / f"{args.prefix}_mg94_rungs3_4.json"
    dump_strict_json(out, out_path)
    print(f"[{args.prefix.upper()} Rung 4 Full] edges={active_edges}/{n_undir} ({sparse_zero_frac*100:.1f}% zero) sym={max_sym_err:.2e} db={full_db_err:.2e} | cherry_var_aa={cherry4['var_aa_cond_ll']:.4f} (StageB_J0={cherry4_j0['var_aa_cond_ll']:.4f}) | JSD={sim4['mean_site_jsd']:.4f} (StageB_J0={sim4_j0['mean_site_jsd']:.4f}) | var={var4}")
    print(f"SAVED {out_path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
