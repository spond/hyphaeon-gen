#!/usr/bin/env python3
"""Overnight Task 1C: Site-Independent Null Falsification & Taxon-Count (N) Scaling Controls.

Implements two rigorous falsification & calibration experiments on unseen <30%-ID test genes:
1. Null Falsification (J_{ij} == 0 Ground Truth, 30 unseen <30%-ID test genes):
   - Forward-simulates 64-species alignments along each gene's 64-species Newick tree under:
     (a) Neutral Rung 0 (w_i = 0, omega = 1.0, J_ij = 0)
     (b) Purifying Rung 0 (w_i = 0, omega = omega_0, J_ij = 0)
     (c) Site-independent Rung 2a (w_i = beta_0 * w_ESM, omega_e = 1.0, J_ij = 0)
     (d) Site-independent Rung 3 (w_i = w_R3, alpha_i = alpha_R3, omega_e = omega_R3, J_ij = 0)
   - Runs leak-free Leave-Clade-Out (LCO) Rung 3 + Rung 4 Sparse-J inference (infer strictly on T_in,
     recomputing MSA APC co-evolution z-scores strictly on T_in; score LCO path-integral Delta LogL vs
     inferred Rung 3 on disjoint held-out T_out) across Real, Null-Rung2a, and Null-Rung3 alignments.
   - Verifies Rung 4 Sparse-J does NOT hallucinate positive held-out path-integral gains when true J_ij == 0,
     and measures Rung 3's false-positive rate of omega_e > 1.05 on neutral Rung-0 and purifying Rung-2a nulls.
2. Alignment-Depth Scaling (N_in in {4, 8, 16, 32, 48} + Full N=64 across 100 unseen <30%-ID test genes):
   - Holds out a fixed 12-species non-human target clade T_out per gene.
   - Subsamples nested MaxMin-dispersed context clades T_in of sizes N_in in {4, 8, 16, 32, 48} from the
     remaining 52 species (including hg38).
   - Scores exact Felsenstein target-clade log-likelihood per codon (`all_sites`, `var_codon`, `var_aa`)
     + Rung 4 LCO path-integral + ClinVar pure-Delta-E AUROC/AUPRC across N_in for Rung 2a, Rung 3, and
     Rung 4 Sparse-J, verifying smooth Empirical-Bayes shrinkage to Rung 2a at tiny N and monotonic gains with N.

Saves complete results to `eval_null_and_n_scaling.json`.
"""

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
for _cand in (
    THIS_DIR.parent / "v4",
    THIS_DIR.parent / "scripts",
    THIS_DIR.parent / "v4_rank6_distill",
    THIS_DIR.parent.parent / "v4",
    THIS_DIR.parent.parent / "scripts",
    THIS_DIR.parent.parent / "v4_rank6_distill",
    THIS_DIR.parent,
    THIS_DIR.parent.parent,
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from scipy.special import logsumexp as scipy_logsumexp  # noqa: E402
from m3_eval_mg94_test1_physics_sim import parse_simple_newick  # noqa: E402
from m3_eval_rung4_second_order import summarize_delta_array  # noqa: E402
from m3_eval_sparsej_all import (  # noqa: E402
    infer_full_gene_sparsej_landscape,
    load_sparsej_models,
)
from m3_step1b_coevo_edges import phylo_coevo_matrix, whiten_mat, zscore_long_range  # noqa: E402
from m3_train_rung4_sparsej import (  # noqa: E402
    eval_path_integral_sparsej_gene,
    prune_record_graph_inplace,
)
from m3_v4_eval_all import (  # noqa: E402
    AA3_TO_1,
    P_MISSENSE_RE,
    _hobolth_stone_site_cache,
    auprc_score,
    auroc_score,
    compute_felsenstein_root_posterior,
    run_v4_unified_codon_gillespie,
    sample_categorical_rows,
)
from m3_v4_step2a_train_rung3 import load_or_build_v4_gene_records  # noqa: E402
from m3_v4_step2b_train_rung4 import (  # noqa: E402
    build_gene_rung4_stageb_record,
    sample_gene_bridges_v4_cpu,
    sample_heldout_clade_cherries,
)
from rank6_distill_primitives import SparseJRung4Rank6Head  # noqa: E402
from sparsej_primitives import (  # noqa: E402
    AA_TO_IDX,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    build_leaf_liks,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
    compute_w_esm_and_entropy_torch,
    felsenstein_tree_lls_torch,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    sample_lco_clade_split,
    tighten_candidate_graph,
)
from train_rung4_rank6_distill import eval_path_integral_rank6_gene  # noqa: E402


def _sanitize_strict_json(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_strict_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float in strict JSON payload: {fv!r}")
        return fv
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def write_json_atomic(obj: dict, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_strict_json(obj)
    txt = json.dumps(clean, indent=2, allow_nan=False)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    tmp.write_text(txt)
    os.replace(tmp, path)


def _call_r4_head(
    r4_head,
    site_feat: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    edge_feat: torch.Tensor,
    pi_site: torch.Tensor,
    w_site: torch.Tensor,
) -> dict:
    try:
        return r4_head(site_feat, edge_src, edge_dst, edge_feat, pi_site=pi_site, w_site=w_site)
    except TypeError:
        return r4_head(site_feat, edge_src, edge_dst, edge_feat, pi_site=pi_site)


def _eval_pi_gene(
    r4_head,
    rec: dict,
    br: dict,
    codon_to_aa_t: torch.Tensor,
    G: int,
    chunk_cherries: int,
    device: torch.device,
    m_max: float = 15.0,
    deterministic_midpoint: bool = False,
    rng_torch: torch.Generator = None,
) -> dict:
    if isinstance(r4_head, SparseJRung4Rank6Head):
        return eval_path_integral_rank6_gene(
            r4_head,
            rec,
            br,
            codon_to_aa_t,
            G=G,
            chunk_cherries=chunk_cherries,
            device=device,
            m_max=m_max,
            deterministic_midpoint=deterministic_midpoint,
            rng_torch=rng_torch,
        )
    return eval_path_integral_sparsej_gene(
        r4_head,
        rec,
        br,
        codon_to_aa_t,
        G=G,
        chunk_cherries=chunk_cherries,
        device=device,
        m_max=m_max,
        deterministic_midpoint=deterministic_midpoint,
        rng_torch=rng_torch,
    )


def _eval_24bridge_hs_on_heldout_cherries(
    cod_mat: np.ndarray,
    dmat: np.ndarray,
    out_sister_cherries: List[Tuple[int, int]],
    rec_w: dict,
    rho_np: np.ndarray,
    nbrs_lco: List[List[Tuple[int, np.ndarray]]],
    cal: dict,
    c_tree: float,
    m_max: float,
    n_bridges: int,
    hs_seed: int,
) -> Tuple[float, float, float, int, float]:
    """Exact 24-bridge 61-state MultiHit Hobolth-Stone coupled path-integral on held-out T_out sister cherries.
    Returns (delta_total_nats, delta_static_medoid_nats, delta_pure_dynamic_nats, n_obs, mean_ess).
    """
    if not out_sister_cherries:
        return 0.0, 0.0, 0.0, 0, float(n_bridges)

    L = int(rec_w["L_core"])
    w0 = rec_w["w_site"].numpy().astype(np.float64)
    w_att = rho_np[:, None] * w0
    a0 = rec_w["alpha_site"].numpy().astype(np.float64)
    o0 = rec_w["omega_e"].numpy().astype(np.float64)
    med_aa = rec_w["medoid_aa"].numpy().astype(np.int64)
    pi_pos = rec_w["pi_pos"].astype(np.float64)
    pi_cf = rec_w["pi_cf"].astype(np.float64)
    _, Q_syn, Q_nsyn, _ = build_multihit_qmut(
        pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    q_nsyn_aa = Q_nsyn @ CODON_TO_AA_ONEHOT

    ctx_med = np.zeros((L, 20), dtype=np.float64)
    for ii in range(L):
        for jj, Jm in nbrs_lco[ii]:
            if med_aa[jj] < 20:
                ctx_med[ii] += Jm[:, int(med_aa[jj])]
    w_med_static = w_att + ctx_med

    w_c = w0[:, CODON_TO_AA_NP]
    pi_b = pi_cf[None, :] * np.exp(w_c - np.max(w_c, axis=-1, keepdims=True))
    pi_b /= np.maximum(pi_b.sum(axis=-1, keepdims=True), 1e-300)
    delta_c = w_c[:, None, :] - w_c[:, :, None]
    Q0_b = a0[:, None, None] * (Q_syn[None, :, :] + o0[:, None, None] * Q_nsyn[None, :, :] * phi_cap_np(delta_c, m_max=m_max))
    idx61 = np.arange(61)
    Q0_b[:, idx61, idx61] = -Q0_b.sum(axis=-1)
    sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
    isq_pi = 1.0 / sq_pi
    S0_b = 0.5 * ((sq_pi[:, :, None] * Q0_b * isq_pi[:, None, :]) + (sq_pi[:, :, None] * Q0_b * isq_pi[:, None, :]).transpose(0, 2, 1))
    evals0_b, evecs0_b = np.linalg.eigh(S0_b)
    evals0_b = np.minimum(evals0_b, 0.0)

    # Exact closed-form 61-state transition eigendecomposition for Static 1-Body Medoid field w_med_static
    wm_c = w_med_static[:, CODON_TO_AA_NP]
    pim_b = pi_cf[None, :] * np.exp(wm_c - np.max(wm_c, axis=-1, keepdims=True))
    pim_b /= np.maximum(pim_b.sum(axis=-1, keepdims=True), 1e-300)
    deltam_c = wm_c[:, None, :] - wm_c[:, :, None]
    Qm_b = a0[:, None, None] * (Q_syn[None, :, :] + o0[:, None, None] * Q_nsyn[None, :, :] * phi_cap_np(deltam_c, m_max=m_max))
    Qm_b[:, idx61, idx61] = -Qm_b.sum(axis=-1)
    sqm_pi = np.sqrt(np.maximum(pim_b, 1e-300))
    isqm_pi = 1.0 / sqm_pi
    Sm_b = 0.5 * ((sqm_pi[:, :, None] * Qm_b * isqm_pi[:, None, :]) + (sqm_pi[:, :, None] * Qm_b * isqm_pi[:, None, :]).transpose(0, 2, 1))
    evalsm_b, evecsm_b = np.linalg.eigh(Sm_b)
    evalsm_b = np.minimum(evalsm_b, 0.0)

    rng_hs = np.random.default_rng(hs_seed)
    delta_tot = 0.0
    delta_med_tot = 0.0
    n_obs = 0
    ess_list: List[float] = []

    for ti, tj in out_sister_cherries:
        T = float(c_tree) * max(float(dmat[ti, tj]), 1e-5)
        cx_all = cod_mat[:, ti]
        cy_all = cod_mat[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = int(valid.size)
        if Lv == 0:
            continue
        n_obs += Lv
        cx_v = cx_all[valid].astype(np.int64)
        cy_v = cy_all[valid].astype(np.int64)

        exp_tlam = np.exp(T * evals0_b[valid])
        u_cx = evecs0_b[valid, cx_v, :]
        u_cy = evecs0_b[valid, cy_v, :]
        p_ab_vec = np.maximum(
            isq_pi[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq_pi[valid, cy_v],
            1e-300,
        )
        expm_tlam = np.exp(T * evalsm_b[valid])
        um_cx = evecsm_b[valid, cx_v, :]
        um_cy = evecsm_b[valid, cy_v, :]
        pm_ab_vec = np.maximum(
            isqm_pi[valid, cx_v] * np.sum(um_cx * expm_tlam * um_cy, axis=-1) * sqm_pi[valid, cy_v],
            1e-300,
        )
        delta_med_tot += float(np.sum(np.log(pm_ab_vec) - np.log(p_ab_vec)))

        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs_lco[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w0_v = w0[valid]
        watt_v = w_att[valid]
        ao_v = a0[valid] * o0[valid]
        ar_Lv = np.arange(Lv)
        caches = [
            _hobolth_stone_site_cache(Q0_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi]))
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
            dlam_sum = float(dlam_vec.sum())
            lw = 0.0
            t_prev = 0.0
            for tc, si, co, cn in jmps:
                if tc > t_prev:
                    lw -= (tc - t_prev) * dlam_sum
                    t_prev = tc
                ao, an = int(CODON_TO_AA_NP[co]), int(CODON_TO_AA_NP[cn])
                c_cur[si] = cn
                if ao != an:
                    de_j = float(w_loc[si, an] - w_loc[si, ao])
                    dw0_j = float(w0_v[si, an] - w0_v[si, ao])
                    lw += float(log_phi_cap_np(de_j, m_max=m_max)) - float(log_phi_cap_np(dw0_j, m_max=m_max))
                    aa_cur[si] = an
                    for jj, Jm in nbr_v[si]:
                        w_loc[jj] += Jm[an, :] - Jm[ao, :]
                    aff = np.array([si] + [jj for jj, _ in nbr_v[si]], dtype=np.int64)
                    old_aff = float(dlam_vec[aff].sum())
                    aa_aff = aa_cur[aff]
                    de_aff = w_loc[aff] - w_loc[aff, aa_aff][:, None]
                    dw0_aff = w0_v[aff] - w0_v[aff, aa_aff][:, None]
                    dlam_vec[aff] = ao_v[aff] * np.sum(
                        q_nsyn_aa[c_cur[aff]] * (phi_cap_np(de_aff, m_max=m_max) - phi_cap_np(dw0_aff, m_max=m_max)),
                        axis=-1,
                    )
                    dlam_sum += float(dlam_vec[aff].sum()) - old_aff
                else:
                    old_si = float(dlam_vec[si])
                    de_si = w_loc[si] - w_loc[si, an]
                    dw0_si = w0_v[si] - w0_v[si, an]
                    new_si = ao_v[si] * float(
                        np.dot(q_nsyn_aa[cn], phi_cap_np(de_si, m_max=m_max) - phi_cap_np(dw0_si, m_max=m_max))
                    )
                    dlam_vec[si] = new_si
                    dlam_sum += new_si - old_si
            if T > t_prev:
                lw -= (T - t_prev) * dlam_sum
            lws[m] = lw

        lse = float(scipy_logsumexp(lws))
        delta_tot += float(lse - math.log(float(n_bridges)))
        wn = np.exp(lws - lse)
        ess_list.append(float(1.0 / np.sum(wn * wn)))

    delta_dyn = delta_tot - delta_med_tot
    return delta_tot, delta_med_tot, delta_dyn, n_obs, (float(np.mean(ess_list)) if ess_list else float(n_bridges))


def refresh_edge_feat_for_clade(
    aas_sub_LxN: np.ndarray,
    dmat_sub: np.ndarray,
    core_pos: np.ndarray,
    base_edge_src: np.ndarray,
    base_edge_dst: np.ndarray,
    base_edge_rev: np.ndarray,
    base_edge_feat: np.ndarray,
    zero_aeon_coevo_for_null: bool = False,
) -> np.ndarray:
    """Recompute tree-whitened MSA APC co-evolution z-score (col 4) strictly from `aas_sub_LxN` & `dmat_sub`.

    Prevents any leakage of real-64-species MSA co-evolution into null simulations or held-out clades!
    """
    ef = base_edge_feat.astype(np.float32).copy()
    if ef.shape[0] == 0:
        return ef
    if aas_sub_LxN.shape[1] >= 3:
        s_apc = phylo_coevo_matrix(aas_sub_LxN.astype(np.int64), whiten_mat(dmat_sub.astype(np.float64)))
        s_z = zscore_long_range(s_apc, core_pos.astype(np.int64))
        ph_div5 = np.clip(s_z[base_edge_src, base_edge_dst], -5.0, 10.0) / 5.0
        ef[:, 4] = ph_div5.astype(np.float32)
        if zero_aeon_coevo_for_null:
            # Replace precomputed 64-species Aeon-MSA z-score (col 3) with this alignment's own whitened APC z-score
            ef[:, 3] = ph_div5.astype(np.float32)
    else:
        ef[:, 4] = 0.0
        if zero_aeon_coevo_for_null:
            ef[:, 3] = 0.0
    # Enforce exact bidirectional symmetry
    ef = 0.5 * (ef + ef[base_edge_rev])
    return ef


def compute_site_effective_dnds(
    w_site: np.ndarray,
    omega_e: np.ndarray,
    pi_cf: np.ndarray,
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    m_max: float = 15.0,
) -> np.ndarray:
    """Compute true stationary sitewise dN/dS = omega_eff_i of Rung 3's reversible Halpern-Bruno generator."""
    from sparsej_primitives import phi_cap_np

    w_c = w_site[:, CODON_TO_AA_NP]  # [L, 61]
    pi_b = pi_cf[None, :] * np.exp(w_c - np.max(w_c, axis=-1, keepdims=True))
    pi_b /= np.maximum(pi_b.sum(axis=-1, keepdims=True), 1e-300)
    phi_c = phi_cap_np(w_c[:, None, :] - w_c[:, :, None], m_max=m_max)
    neut_nsyn = float(np.sum(pi_cf[:, None] * Q_nsyn))
    neut_syn = float(np.sum(pi_cf[:, None] * Q_syn))
    site_nsyn = omega_e * np.sum(pi_b[:, :, None] * Q_nsyn[None, :, :] * phi_c, axis=(1, 2))
    site_syn = np.sum(pi_b[:, :, None] * Q_syn[None, :, :], axis=(1, 2))
    return (site_nsyn / np.maximum(site_syn, 1e-15)) * (neut_syn / max(neut_nsyn, 1e-15))


@torch.no_grad()
def evaluate_part1_null_falsification(
    picked_30: List[dict],
    trees_map: dict,
    core_pos_map: Dict[str, np.ndarray],
    edge_map_test: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    r3_model,
    r4_head,
    cal: dict,
    r4_cfg: dict,
    m_max: float,
    device: torch.device,
    M_eval: int = 16,
    G_eval: int = 12,
) -> dict:
    print("\n=== Task 1C.1: Site-Independent Null Falsification (J_{ij} == 0 Ground Truth, 30 Unseen Test Genes) ===", flush=True)
    t0 = time.time()
    c2a_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)

    omega_stats = {
        "Real_64taxa": [],
        "Null_Rung0_Neutral_omega1_FlatPrior": [],
        "Null_Rung0_Neutral_omega1_ESMPrior": [],
        "Null_Rung0_Purifying_FlatPrior": [],
        "Null_Rung0_Purifying_ESMPrior": [],
        "Null_Rung2a_SiteIndep": [],
        "Null_Rung3_SiteIndep": [],
    }
    eff_dnds_stats = {k: [] for k in omega_stats}

    pi_worlds = ("Real_64taxa", "Null_Rung2a_SiteIndep", "Null_Rung3_SiteIndep")
    pi_per_gene: Dict[str, List[dict]] = {w: [] for w in pi_worlds}
    hs24_per_gene: Dict[str, List[dict]] = {w: [] for w in pi_worlds}
    cherry_chimera_work: Dict[str, List[float]] = {w: [] for w in pi_worlds}

    for gi, g in enumerate(picked_30):
        gid = g["gene_id"]
        cod_real = g["enc_codons"].astype(np.int64)
        aas_real = g["enc_aas"].astype(np.int64)
        dmat = g["dist_mat"].astype(np.float64)
        L, N = cod_real.shape
        core_pos = core_pos_map[gid]
        e_s, e_d, e_r, e_f = edge_map_test[gid]

        land = infer_full_gene_sparsej_landscape(
            cod_real, aas_real, dmat, g["f_esm"], g["sigma_esm"], e_s, e_d, e_r, e_f,
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )

        tinfo = trees_map[gid]
        root = parse_simple_newick(tinfo["enc_newick"])
        enc_taxa = tinfo["enc_taxa"]
        taxa_to_idx = {t_nm: idx for idx, t_nm in enumerate(enc_taxa)}
        empty_nbrs = [[] for _ in range(L)]

        # Extract disjoint Newick sister cherries for held-out chimera co-substitution test
        all_newick_cherries: List[Tuple[int, int]] = []

        def _collect_newick_cherries(node):
            if len(node.children) == 2 and (not node.children[0].children) and (not node.children[1].children):
                c0, c1 = node.children[0], node.children[1]
                if c0.name in taxa_to_idx and c1.name in taxa_to_idx:
                    all_newick_cherries.append((taxa_to_idx[c0.name], taxa_to_idx[c1.name]))
                    return
            for ch in node.children:
                _collect_newick_cherries(ch)

        _collect_newick_cherries(root)

        # Ancestral root posteriors for simulating the 4 site-independent null worlds
        P_root_r0_neut, _, _ = compute_felsenstein_root_posterior(
            root, enc_taxa, cod_real, float(cal["c_0"]), np.zeros((L, 20)), np.ones(L),
            np.ones(L), land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )
        P_root_r0_pur, _, _ = compute_felsenstein_root_posterior(
            root, enc_taxa, cod_real, float(cal["c_0"]), np.zeros((L, 20)), np.ones(L),
            np.full(L, float(cal["omega_0"])), land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )
        P_root_r2a, _, _ = compute_felsenstein_root_posterior(
            root, enc_taxa, cod_real, float(cal["c_tree"]), land["w_r2a"], np.ones(L),
            np.ones(L), land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )
        P_root_r3, _, _ = compute_felsenstein_root_posterior(
            root, enc_taxa, cod_real, float(cal["c_tree"]), land["w_r3"], land["alpha_r3"],
            land["omega_r3"], land["pi_cf"], land["Q_syn"], land["Q_nsyn"], m_max,
        )

        def sim_null_world(seed_val: int, p_rt: np.ndarray, cs: float, ws: np.ndarray, als: np.ndarray, oms: np.ndarray):
            rng_s = np.random.default_rng(seed_val)
            c_rt = sample_categorical_rows(p_rt, rng_s)
            scod_NxL, _ = run_v4_unified_codon_gillespie(
                root, enc_taxa, c_rt, cs, ws, als, oms, empty_nbrs,
                land["Q_syn"], land["Q_nsyn"], 0.0, 1.0, 0.0, m_max, rng_s,
            )
            cod_LxN = scod_NxL.T.astype(np.int64)
            # Preserve exact natural gap mask if any (ensures identical missingness structure!)
            gap_mask = cod_real >= 61
            if np.any(gap_mask):
                cod_LxN = np.where(gap_mask, 61, cod_LxN)
            aas_LxN = np.where(cod_LxN < 61, CODON_TO_AA_NP[np.minimum(cod_LxN, 60)], 20).astype(np.int64)
            return cod_LxN, aas_LxN

        cod_r0n, aas_r0n = sim_null_world(910000 + gi * 10 + 1, P_root_r0_neut, float(cal["c_0"]), np.zeros((L, 20)), np.ones(L), np.ones(L))
        cod_r0p, aas_r0p = sim_null_world(910000 + gi * 10 + 2, P_root_r0_pur, float(cal["c_0"]), np.zeros((L, 20)), np.ones(L), np.full(L, float(cal["omega_0"])))
        cod_r2a, aas_r2a = sim_null_world(910000 + gi * 10 + 3, P_root_r2a, float(cal["c_tree"]), land["w_r2a"], np.ones(L), np.ones(L))
        cod_r3, aas_r3 = sim_null_world(910000 + gi * 10 + 4, P_root_r3, float(cal["c_tree"]), land["w_r3"], land["alpha_r3"], land["omega_r3"])

        alignments = {
            "Real_64taxa": (cod_real, aas_real),
            "Null_Rung2a_SiteIndep": (cod_r2a, aas_r2a),
            "Null_Rung3_SiteIndep": (cod_r3, aas_r3),
        }

        # 1) Rung 3 raw omega_e > 1.05 AND true effective stationary sitewise dN/dS > 1.05 check
        f_esm_t = torch.from_numpy(g["f_esm"].astype(np.float32))
        f_zero_t = torch.zeros_like(f_esm_t)
        sig_t = torch.from_numpy(g["sigma_esm"].astype(np.float32))
        omega_eval_configs = [
            ("Real_64taxa", cod_real, aas_real, f_esm_t),
            ("Null_Rung0_Neutral_omega1_FlatPrior", cod_r0n, aas_r0n, f_zero_t),
            ("Null_Rung0_Neutral_omega1_ESMPrior", cod_r0n, aas_r0n, f_esm_t),
            ("Null_Rung0_Purifying_FlatPrior", cod_r0p, aas_r0p, f_zero_t),
            ("Null_Rung0_Purifying_ESMPrior", cod_r0p, aas_r0p, f_esm_t),
            ("Null_Rung2a_SiteIndep", cod_r2a, aas_r2a, f_esm_t),
            ("Null_Rung3_SiteIndep", cod_r3, aas_r3, f_esm_t),
        ]
        for wname, c_mat, a_mat, f_prior_t in omega_eval_configs:
            pp_w, pc_w, pi_aa_w = compute_empirical_cf3x4(c_mat, pseudocount=1e-3)
            _, Qs_w, Qn_w, _ = build_multihit_qmut(
                pp_w, pc_w, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
            )
            lpaa_w = torch.from_numpy(np.log(np.maximum(pi_aa_w, 1e-12)).astype(np.float32))
            enc_w = r3_model.encode_clade(c_mat, a_mat, dmat, f_prior_t, sig_t, lpaa_w)
            w_w = enc_w["w_site"].cpu().numpy().astype(np.float64)
            om_w = enc_w["omega_e"].cpu().numpy().astype(np.float64)
            omega_stats[wname].append(om_w)
            eff_dnds_stats[wname].append(compute_site_effective_dnds(w_w, om_w, pc_w, Qs_w, Qn_w, m_max=m_max))

        # 2) Identical Leave-Clade-Out split & leak-free Rung 4 Sparse-J path-integral evaluation across Real, Null-R2a, Null-R3
        root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod_real)
        tspec_real = compile_level_tree(root_id, ch_map, N, n_nodes)
        seed_sp = int(hashlib.md5((gid + "_lco_split").encode("utf-8")).hexdigest()[:8], 16)
        in_idx, out_idx = sample_lco_clade_split(
            tspec_real, dmat, np.random.default_rng(seed_sp), n_in_min=32, n_in_max=44, two_subclades=True
        )
        out_set = set(out_idx.tolist())
        # Held-out Newick sister cherries strictly inside T_out (or disjoint sister pairs inside T_out)
        out_sister_cherries = [(ti, tj) for ti, tj in all_newick_cherries if ti in out_set and tj in out_set]

        for w_i, wname in enumerate(pi_worlds):
            c_mat, a_mat = alignments[wname]
            # Recompute co-evolution edge features strictly on context clade T_in (zero real-MSA or T_out leakage!)
            ef_clade = refresh_edge_feat_for_clade(
                a_mat[:, in_idx],
                dmat[np.ix_(in_idx, in_idx)],
                core_pos,
                e_s,
                e_d,
                e_r,
                e_f,
                zero_aeon_coevo_for_null=True,
            )
            rec_w = _build_matched_split_stageb_record(
                gid, c_mat, a_mat, dmat, in_idx, out_idx,
                g["f_esm"], g["sigma_esm"], e_s, e_d, e_r, ef_clade,
                r3_model, device,
            )
            prune_record_graph_inplace(
                rec_w,
                k_esm_lr=int(r4_cfg.get("k_esm_lr", 6)),
                k_coevo_lr=int(r4_cfg.get("k_coevo_lr", 4)),
                coevo_z_min=float(r4_cfg.get("coevo_z_min", 2.0)),
            )
            rng_br = np.random.default_rng(88000 + gi * 10 + w_i)
            rng_qt = torch.Generator(device=device)
            rng_qt.manual_seed(88000 + gi * 10 + w_i)
            br_w = sample_gene_bridges_v4_cpu(rec_w, M=M_eval, rng=rng_br)
            out_w = _eval_pi_gene(
                r4_head, rec_w, br_w, c2a_t, G=G_eval, chunk_cherries=8,
                device=device, m_max=m_max, rng_torch=rng_qt,
            )
            # Exact matched-bridge decomposition into Static 1-Body Medoid Mean-Field vs Pure Dynamic Epistasis
            out_coup_det = _eval_pi_gene(
                r4_head, rec_w, br_w, c2a_t, G=G_eval, chunk_cherries=8,
                device=device, m_max=m_max, deterministic_midpoint=True,
            )
            br_med = dict(br_w)
            med_aa_t = rec_w["medoid_aa"].to(br_w["st_aa"].dtype)
            br_med["st_aa"] = med_aa_t.view(1, 1, L, 1).expand_as(br_w["st_aa"]).contiguous()
            out_med_det = _eval_pi_gene(
                r4_head, rec_w, br_med, c2a_t, G=G_eval, chunk_cherries=8,
                device=device, m_max=m_max, deterministic_midpoint=True,
            )
            d_coup_det = float((torch.logsumexp(out_coup_det["log_w"], dim=-1) - math.log(M_eval)).sum().item())
            d_med_det = float((torch.logsumexp(out_med_det["log_w"], dim=-1) - math.log(M_eval)).sum().item())
            d_dyn_det = d_coup_det - d_med_det

            # Extract LCO-inferred Rung-4 Sparse-J couplings & rho_i strictly from T_in (with w_site!)
            nbrs_lco: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
            hout_w = _call_r4_head(
                r4_head,
                rec_w["site_feat"].to(device).float(),
                rec_w["edge_src"].to(device).long(),
                rec_w["edge_dst"].to(device).long(),
                rec_w["edge_feat"].to(device).float(),
                pi_site=rec_w["pi_site"].to(device).float(),
                w_site=rec_w["w_site"].to(device).float(),
            )
            rho_w_np = hout_w["rho_i"].cpu().numpy().astype(np.float64)
            if rec_w["edge_src"].numel() > 0:
                al_np = hout_w["alpha_e"].cpu().numpy().astype(np.float64)
                uf_np = hout_w["u_fac"].cpu().numpy().astype(np.float64)
                es_np = rec_w["edge_src"].numpy()
                ed_np = rec_w["edge_dst"].numpy()
                er_np = rec_w["edge_rev"].numpy()
                seen_e = set()
                for ei in range(len(es_np)):
                    ebi = int(er_np[ei])
                    if (ei, ebi) in seen_e or (ebi, ei) in seen_e:
                        continue
                    seen_e.add((ei, ebi))
                    ai_idx, bi_idx = int(es_np[ei]), int(ed_np[ei])
                    J_sym = 0.5 * (
                        np.einsum("r,ra,rb->ab", al_np[ei], uf_np[ai_idx], uf_np[bi_idx])
                        + np.einsum("r,rb,ra->ba", al_np[ebi], uf_np[bi_idx], uf_np[ai_idx]).T
                    )
                    if float(np.linalg.norm(J_sym)) <= 0.0:
                        continue
                    nbrs_lco[ai_idx].append((bi_idx, J_sym))
                    nbrs_lco[bi_idx].append((ai_idx, J_sym.T))
                    for ti_c, tj_c in out_sister_cherries:
                        xi, yi = int(a_mat[ai_idx, ti_c]), int(a_mat[ai_idx, tj_c])
                        xj, yj = int(a_mat[bi_idx, ti_c]), int(a_mat[bi_idx, tj_c])
                        if xi < 20 and yi < 20 and xj < 20 and yj < 20 and xi != yi and xj != yj:
                            w_ch = 0.5 * float(J_sym[xi, xj] + J_sym[yi, yj] - J_sym[xi, yj] - J_sym[yi, xj])
                            cherry_chimera_work[wname].append(w_ch)

            hs_tot, hs_med, hs_dyn, hs_nobs, hs_ess = _eval_24bridge_hs_on_heldout_cherries(
                c_mat, dmat, out_sister_cherries, rec_w, rho_w_np, nbrs_lco,
                cal, float(cal["c_tree"]), m_max, n_bridges=24, hs_seed=97000 + gi * 10 + w_i,
            )
            hs24_per_gene[wname].append({
                "gene_id": gid,
                "n_obs": int(hs_nobs),
                "total_delta_nats": float(hs_tot),
                "static_medoid_delta_nats": float(hs_med),
                "pure_dynamic_delta_nats": float(hs_dyn),
                "total_delta_per_site": float(hs_tot / max(hs_nobs, 1)),
                "static_medoid_delta_per_site": float(hs_med / max(hs_nobs, 1)),
                "pure_dynamic_delta_per_site": float(hs_dyn / max(hs_nobs, 1)),
                "mean_ESS": float(hs_ess),
            })

            lw = out_w["log_w"]
            dc = torch.logsumexp(lw, dim=-1) - math.log(M_eval)
            d_tot = float(dc.sum().item())
            n_val = max(1, int(rec_w["n_valid"]))
            wn = torch.softmax(lw, dim=-1)
            ess_m = float((1.0 / torch.clamp((wn ** 2).sum(dim=-1), min=1e-12)).mean().item())
            fv = out_w["fro_vec"]
            n_act_u = 0.5 * float((fv > 0.0).sum().item())
            pi_per_gene[wname].append({
                "gene_id": gid,
                "L_core": L,
                "n_valid": n_val,
                "delta_logl_total_nats": d_tot,
                "delta_logl_per_site": d_tot / float(n_val),
                "static_medoid_1body_delta_per_site": d_med_det / float(n_val),
                "pure_dynamic_epistasis_delta_nats": d_dyn_det,
                "pure_dynamic_epistasis_delta_per_site": d_dyn_det / float(n_val),
                "mean_ESS": ess_m,
                "active_undir_per_site": n_act_u / float(L),
                "mean_J_fro_active": float(fv[fv > 0.0].mean().item()) if n_act_u > 0 else 0.0,
                "mean_rho_all": float(out_w["rho_i"].mean().item()),
                "turnover_ratio": float(out_w["turnover_ratio"].item()),
            })

        if (gi + 1) % 10 == 0 or (gi + 1) == len(picked_30):
            r_dyn = np.mean([x["pure_dynamic_epistasis_delta_per_site"] for x in pi_per_gene["Real_64taxa"]])
            n2_dyn = np.mean([x["pure_dynamic_epistasis_delta_per_site"] for x in pi_per_gene["Null_Rung2a_SiteIndep"]])
            n3_dyn = np.mean([x["pure_dynamic_epistasis_delta_per_site"] for x in pi_per_gene["Null_Rung3_SiteIndep"]])
            print(
                f"  [Null Falsification {gi+1}/30] PureDynamicEpistasis/site: Real={r_dyn:+.5f} | "
                f"Null_R2a={n2_dyn:+.5f} | Null_R3={n3_dyn:+.5f}",
                flush=True,
            )
        if device.type == "mps" and (gi + 1) % 6 == 0:
            torch.mps.empty_cache()

    # Summarize Rung 3 raw omega_e AND true effective sitewise dN/dS false-positive rates
    omega_summary = {}
    eff_dnds_summary = {}
    for wname in omega_stats:
        all_om = np.concatenate(omega_stats[wname])
        per_gene_fp105 = [float(np.mean(a > 1.05)) for a in omega_stats[wname]]
        omega_summary[wname] = {
            "n_sites_total": int(all_om.size),
            "frac_omega_gt_1_00": float(np.mean(all_om > 1.0 + 1e-6)),
            "frac_omega_gt_1_05": float(np.mean(all_om > 1.05)),
            "frac_omega_gt_1_10": float(np.mean(all_om > 1.10)),
            "frac_omega_gt_1_25": float(np.mean(all_om > 1.25)),
            "mean_per_gene_frac_gt_1_05": float(np.mean(per_gene_fp105)),
            "median_per_gene_frac_gt_1_05": float(np.median(per_gene_fp105)),
            "mean_omega_e": float(np.mean(all_om)),
            "mean_omega_excess": float(np.mean(all_om - 1.0)),
            "p95_omega_e": float(np.percentile(all_om, 95)),
        }
        all_dn = np.concatenate(eff_dnds_stats[wname])
        pg_dn105 = [float(np.mean(a > 1.05)) for a in eff_dnds_stats[wname]]
        eff_dnds_summary[wname] = {
            "n_sites_total": int(all_dn.size),
            "frac_eff_dnds_gt_1_00": float(np.mean(all_dn > 1.0)),
            "frac_eff_dnds_gt_1_05": float(np.mean(all_dn > 1.05)),
            "frac_eff_dnds_gt_1_10": float(np.mean(all_dn > 1.10)),
            "frac_eff_dnds_gt_1_25": float(np.mean(all_dn > 1.25)),
            "mean_per_gene_frac_gt_1_05": float(np.mean(pg_dn105)),
            "median_per_gene_frac_gt_1_05": float(np.median(pg_dn105)),
            "mean_eff_dnds": float(np.mean(all_dn)),
            "median_eff_dnds": float(np.median(all_dn)),
            "p95_eff_dnds": float(np.percentile(all_dn, 95)),
        }

    # Summarize Rung 4 Sparse-J LCO path-integral falsification & decomposition
    pi_summary = {}
    chimera_summary = {}
    for wname in pi_worlds:
        rows = pi_per_gene[wname]
        tot_d = sum(r["delta_logl_total_nats"] for r in rows)
        tot_v = sum(r["n_valid"] for r in rows)
        tot_dyn = sum(r["pure_dynamic_epistasis_delta_nats"] for r in rows)
        tot_med = sum(r["static_medoid_1body_delta_per_site"] * r["n_valid"] for r in rows)
        ps = np.array([r["delta_logl_per_site"] for r in rows], dtype=np.float64)
        ps_med = np.array([r["static_medoid_1body_delta_per_site"] for r in rows], dtype=np.float64)
        ps_dyn = np.array([r["pure_dynamic_epistasis_delta_per_site"] for r in rows], dtype=np.float64)
        pi_summary[wname] = {
            "n_genes": len(rows),
            "M_bridges": M_eval,
            "G_quad": G_eval,
            "weighted_delta_logl_per_site": tot_d / max(tot_v, 1),
            "total_delta_logl_nats": tot_d,
            "weighted_static_medoid_1body_delta_per_site": tot_med / max(tot_v, 1),
            "weighted_pure_dynamic_epistasis_delta_per_site": tot_dyn / max(tot_v, 1),
            "total_pure_dynamic_epistasis_delta_nats": tot_dyn,
            "per_gene_delta_logl_per_site": summarize_delta_array(ps),
            "per_gene_static_medoid_1body_delta_per_site": summarize_delta_array(ps_med),
            "per_gene_pure_dynamic_epistasis_delta_per_site": summarize_delta_array(ps_dyn),
            "mean_ESS": float(np.mean([r["mean_ESS"] for r in rows])),
            "mean_active_undir_per_site": float(np.mean([r["active_undir_per_site"] for r in rows])),
            "mean_J_fro_active": float(np.mean([r["mean_J_fro_active"] for r in rows])),
            "mean_rho_all": float(np.mean([r["mean_rho_all"] for r in rows])),
            "mean_turnover_ratio": float(np.mean([r["turnover_ratio"] for r in rows])),
        }
        ch_arr = np.array(cherry_chimera_work[wname], dtype=np.float64)
        chimera_summary[wname] = summarize_delta_array(ch_arr) if ch_arr.size > 0 else {"n": 0}

    real_ps = np.array([r["delta_logl_per_site"] for r in pi_per_gene["Real_64taxa"]], dtype=np.float64)
    n2_ps = np.array([r["delta_logl_per_site"] for r in pi_per_gene["Null_Rung2a_SiteIndep"]], dtype=np.float64)
    n3_ps = np.array([r["delta_logl_per_site"] for r in pi_per_gene["Null_Rung3_SiteIndep"]], dtype=np.float64)
    real_dyn = np.array([r["pure_dynamic_epistasis_delta_per_site"] for r in pi_per_gene["Real_64taxa"]], dtype=np.float64)
    n2_dyn = np.array([r["pure_dynamic_epistasis_delta_per_site"] for r in pi_per_gene["Null_Rung2a_SiteIndep"]], dtype=np.float64)
    n3_dyn = np.array([r["pure_dynamic_epistasis_delta_per_site"] for r in pi_per_gene["Null_Rung3_SiteIndep"]], dtype=np.float64)

    print(
        f"  [Rung 3 Eff dN/dS>1.05] Real={eff_dnds_summary['Real_64taxa']['frac_eff_dnds_gt_1_05']*100:.2f}% | "
        f"Neutral_R0(flat)={eff_dnds_summary['Null_Rung0_Neutral_omega1_FlatPrior']['frac_eff_dnds_gt_1_05']*100:.2f}% "
        f"(mean={eff_dnds_summary['Null_Rung0_Neutral_omega1_FlatPrior']['mean_eff_dnds']:.3f}) | "
        f"Purifying_R0(flat)={eff_dnds_summary['Null_Rung0_Purifying_FlatPrior']['frac_eff_dnds_gt_1_05']*100:.2f}% | "
        f"Purifying_R2a={eff_dnds_summary['Null_Rung2a_SiteIndep']['frac_eff_dnds_gt_1_05']*100:.2f}%",
        flush=True,
    )
    for wname in pi_worlds:
        cs = chimera_summary[wname]
        print(
            f"  [Held-Out Sister-Cherry Chimera Work] {wname:<22s}: n={cs.get('n', 0)}, "
            f"mean={cs.get('mean', 0.0):+.5f}, frac_pos={cs.get('frac_pos_all', 0.0)*100:.2f}%, "
            f"wilcoxon_p={cs.get('wilcoxon_two_sided_p', 1.0):.3e}",
            flush=True,
        )
    hs24_summary = {}
    for wname in pi_worlds:
        hrows = [r for r in hs24_per_gene[wname] if r["n_obs"] > 0]
        hn = max(sum(r["n_obs"] for r in hrows), 1)
        htot = sum(r["total_delta_nats"] for r in hrows)
        hmed = sum(r["static_medoid_delta_nats"] for r in hrows)
        hdyn = sum(r["pure_dynamic_delta_nats"] for r in hrows)
        hps_tot = np.array([r["total_delta_per_site"] for r in hrows], dtype=np.float64)
        hps_dyn = np.array([r["pure_dynamic_delta_per_site"] for r in hrows], dtype=np.float64)
        hs24_summary[wname] = {
            "n_genes_with_heldout_sister_cherries": len(hrows),
            "n_obs_total": int(sum(r["n_obs"] for r in hrows)),
            "weighted_delta_logl_per_site": float(htot / hn),
            "total_delta_logl_nats": float(htot),
            "weighted_static_medoid_1body_delta_per_site": float(hmed / hn),
            "weighted_pure_dynamic_epistasis_delta_per_site": float(hdyn / hn),
            "total_pure_dynamic_epistasis_delta_nats": float(hdyn),
            "n_pos_genes": int(np.sum(hps_tot > 0.0)) if hps_tot.size else 0,
            "median_per_gene": float(np.median(hps_tot)) if hps_tot.size else 0.0,
            "n_pos_genes_pure_dynamic": int(np.sum(hps_dyn > 0.0)) if hps_dyn.size else 0,
            "median_per_gene_pure_dynamic": float(np.median(hps_dyn)) if hps_dyn.size else 0.0,
            "per_gene_total_delta_per_site": summarize_delta_array(hps_tot) if hps_tot.size else {"n": 0},
            "per_gene_pure_dynamic_delta_per_site": summarize_delta_array(hps_dyn) if hps_dyn.size else {"n": 0},
            "mean_ESS": float(np.mean([r["mean_ESS"] for r in hrows])) if hrows else 24.0,
        }

    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_genes": len(picked_30),
        "rung3_raw_halpern_bruno_omega_e_control": omega_summary,
        "rung3_effective_sitewise_dnds_control": eff_dnds_summary,
        "exact_61state_hobolth_stone_sister_cherry_audit_24bridges": hs24_summary,
        "heldout_sister_cherry_chimera_cosubstitution_work": chimera_summary,
        "rung4_lco_path_integral_falsification": {
            "worlds": pi_summary,
            "paired_real_minus_null_rung2a_total_per_site": summarize_delta_array(real_ps - n2_ps),
            "paired_real_minus_null_rung3_total_per_site": summarize_delta_array(real_ps - n3_ps),
            "paired_real_minus_null_rung2a_pure_dynamic_epistasis_per_site": summarize_delta_array(real_dyn - n2_dyn),
            "paired_real_minus_null_rung3_pure_dynamic_epistasis_per_site": summarize_delta_array(real_dyn - n3_dyn),
            "per_gene_records": pi_per_gene,
        },
    }


def _build_matched_split_stageb_record(
    gid: str,
    cod: np.ndarray,
    aas: np.ndarray,
    dmat: np.ndarray,
    in_idx: np.ndarray,
    out_idx: np.ndarray,
    f_esm: np.ndarray,
    sigma_esm: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_rev: np.ndarray,
    edge_feat: np.ndarray,
    r3_model,
    device: torch.device,
) -> dict:
    """Build Stage-B LCO record for an alignment using an explicit fixed (in_idx, out_idx) clade split."""
    from m3_v4_step2b_train_rung4 import MIDS2_NP, PATHS3_MIDS, PATHS3_NJUMPS, _one_jump_weight
    from sparsej_primitives import HAMMING_NT_NP, phi_cap_np, select_k_dispersed_medoids

    L, _ = cod.shape
    cod_in = cod[:, in_idx]
    aas_in = aas[:, in_idx]
    dmat_in = dmat[np.ix_(in_idx, in_idx)]
    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod_in, pseudocount=1e-3)
    log_pi_aa = np.log(np.maximum(pi_aa, 1e-12)).astype(np.float32)

    kappa_0 = float(r3_model.kappa_0.item())
    delta_2h = float(r3_model.delta_2h.item())
    delta_3h = float(r3_model.delta_3h.item())
    c_tree = float(r3_model.c_tree.item())
    m_max = float(r3_model.m_max.item())

    _, Q_syn_np, Q_nsyn_np, _ = build_multihit_qmut(pi_pos, pi_cf, kappa=kappa_0, delta_2h=delta_2h, delta_3h=delta_3h)
    q_nsyn_aa_np = (Q_nsyn_np @ CODON_TO_AA_ONEHOT).astype(np.float32)
    syn_sum_np = Q_syn_np.sum(axis=1).astype(np.float64)

    with torch.inference_mode():
        enc = r3_model.encode_clade(
            cod_in, aas_in, dmat_in,
            torch.from_numpy(f_esm.astype(np.float32)),
            torch.from_numpy(sigma_esm.astype(np.float32)),
            torch.from_numpy(log_pi_aa),
        )
        w_site = enc["w_site"].float()
        alpha_site = enc["alpha_site"].float()
        omega_e = enc["omega_e"].float()
        pi_site = compute_equilibrium_aa_marginal_torch(
            w_site, torch.from_numpy(pi_cf.astype(np.float32)).to(device), r3_model.codon_to_aa
        )
        site_feat_cpu = enc["site_feat"].half().cpu()
        w_site_cpu = w_site.cpu()
        alpha_site_cpu = alpha_site.cpu()
        omega_e_cpu = omega_e.cpu()
        pi_site_cpu = pi_site.cpu()

    m0_loc = select_k_dispersed_medoids(dmat_in, cod_in, k=1)[0]
    med_aa_raw = aas_in[:, m0_loc].copy()
    pi_site_np = pi_site_cpu.numpy()
    if np.any(med_aa_raw >= 20):
        med_aa_raw[med_aa_raw >= 20] = np.argmax(pi_site_np[med_aa_raw >= 20], axis=-1)

    w0_np = w_site_cpu.numpy().astype(np.float64)
    a0_np = alpha_site_cpu.numpy().astype(np.float64)
    o0_np = omega_e_cpu.numpy().astype(np.float64)

    dw_all = w0_np[:, None, :] - w0_np[:, CODON_TO_AA_NP, None]
    phi0_all = phi_cap_np(dw_all, m_max=m_max)
    lam0_nsyn_np = (a0_np * o0_np)[:, None] * np.einsum("cb,lcb->lc", q_nsyn_aa_np.astype(np.float64), phi0_all)
    lam0_tot_np = a0_np[:, None] * syn_sum_np[None, :] + lam0_nsyn_np

    cx_cod, cy_cod, raw_t_nt = sample_heldout_clade_cherries(gid, cod, dmat, out_idx, n_pairs=16)
    cherry_t = (c_tree * raw_t_nt).astype(np.float32)

    valid = (cx_cod < 61) & (cy_cod < 61)
    changed = valid & (cx_cod != cy_cod)
    ch_c, ch_i = np.nonzero(changed)
    ch_x = cx_cod[ch_c, ch_i]
    ch_y = cy_cod[ch_c, ch_i]
    ch_h = HAMMING_NT_NP[ch_x, ch_y]

    n_ch = len(ch_c)
    ch_dlam = np.zeros(n_ch, dtype=np.float32)
    ch_cdf2 = np.zeros((n_ch, 3), dtype=np.float32)
    ch_cdf3 = np.zeros((n_ch, 13), dtype=np.float32)

    def q0_entry(site_i: int, ca: int, cb: int) -> float:
        qs = float(Q_syn_np[ca, cb])
        if qs > 0.0:
            return a0_np[site_i] * qs
        qn = float(Q_nsyn_np[ca, cb])
        if qn > 0.0:
            aa_a = int(CODON_TO_AA_NP[ca])
            aa_b = int(CODON_TO_AA_NP[cb])
            return a0_np[site_i] * o0_np[site_i] * qn * float(phi_cap_np(w0_np[site_i, aa_b] - w0_np[site_i, aa_a], m_max=m_max))
        return 0.0

    for idx in range(n_ch):
        si = int(ch_i[idx])
        x = int(ch_x[idx])
        y = int(ch_y[idx])
        h = int(ch_h[idx])
        Tc = float(cherry_t[int(ch_c[idx])])
        lx = float(lam0_tot_np[si, x])
        ly = float(lam0_tot_np[si, y])
        ch_dlam[idx] = float(lx - ly)
        if h == 2:
            w_dir = _one_jump_weight(q0_entry(si, x, y), lx, ly, Tc)
            m0 = int(MIDS2_NP[x, y, 0])
            m1 = int(MIDS2_NP[x, y, 1])
            w_m0 = 0.0
            if m0 >= 0:
                lm0 = float(lam0_tot_np[si, m0])
                w_m0 = 0.5 * (Tc * Tc) * math.exp(-(lx + lm0 + ly) * Tc / 3.0) * q0_entry(si, x, m0) * q0_entry(si, m0, y)
            w_m1 = 0.0
            if m1 >= 0:
                lm1 = float(lam0_tot_np[si, m1])
                w_m1 = 0.5 * (Tc * Tc) * math.exp(-(lx + lm1 + ly) * Tc / 3.0) * q0_entry(si, x, m1) * q0_entry(si, m1, y)
            ws2 = np.array([w_dir, w_m0, w_m1], dtype=np.float64)
            s2 = float(ws2.sum())
            if s2 <= 0.0:
                ws2[0] = 1.0
                s2 = 1.0
            ch_cdf2[idx] = np.cumsum(ws2 / s2).astype(np.float32)
            ch_cdf2[idx, -1] = 1.0
        elif h == 3:
            ws3 = np.zeros(13, dtype=np.float64)
            for kp in range(13):
                nj = int(PATHS3_NJUMPS[x, y, kp])
                if nj == 0:
                    break
                m1 = int(PATHS3_MIDS[x, y, kp, 0])
                m2 = int(PATHS3_MIDS[x, y, kp, 1])
                if nj == 1:
                    ws3[kp] = _one_jump_weight(q0_entry(si, x, y), lx, ly, Tc)
                elif nj == 2 and m1 >= 0:
                    lm1 = float(lam0_tot_np[si, m1])
                    ws3[kp] = 0.5 * (Tc * Tc) * math.exp(-(lx + lm1 + ly) * Tc / 3.0) * q0_entry(si, x, m1) * q0_entry(si, m1, y)
                elif nj == 3 and m1 >= 0 and m2 >= 0:
                    lm1 = float(lam0_tot_np[si, m1])
                    lm2 = float(lam0_tot_np[si, m2])
                    ws3[kp] = (
                        (Tc ** 3) / 6.0
                        * math.exp(-0.25 * (lx + lm1 + lm2 + ly) * Tc)
                        * q0_entry(si, x, m1) * q0_entry(si, m1, m2) * q0_entry(si, m2, y)
                    )
            s3 = float(ws3.sum())
            if s3 <= 0.0:
                ws3[0] = 1.0
                s3 = 1.0
            ch_cdf3[idx] = np.cumsum(ws3 / s3).astype(np.float32)
            ch_cdf3[idx, -1] = 1.0

    return {
        "gene_id": gid,
        "split": "test",
        "L_core": L,
        "n_valid": max(1, int(valid.sum())),
        "site_feat": site_feat_cpu,
        "w_site": w_site_cpu,
        "alpha_site": alpha_site_cpu,
        "omega_e": omega_e_cpu,
        "pi_site": pi_site_cpu,
        "medoid_aa": torch.from_numpy(med_aa_raw.astype(np.uint8)),
        "pi_pos": pi_pos.astype(np.float64),
        "pi_cf": pi_cf.astype(np.float64),
        "q_nsyn_aa": torch.from_numpy(q_nsyn_aa_np),
        "cherry_x_cod": torch.from_numpy(cx_cod.astype(np.uint8)),
        "cherry_y_cod": torch.from_numpy(cy_cod.astype(np.uint8)),
        "cherry_t": torch.from_numpy(cherry_t),
        "edge_src": torch.from_numpy(edge_src.astype(np.int32)),
        "edge_dst": torch.from_numpy(edge_dst.astype(np.int32)),
        "edge_rev": torch.from_numpy(edge_rev.astype(np.int32)),
        "edge_feat": torch.from_numpy(edge_feat.astype(np.float32)),
        "ch_c": torch.from_numpy(ch_c.astype(np.int16)),
        "ch_i": torch.from_numpy(ch_i.astype(np.int16)),
        "ch_x": torch.from_numpy(ch_x.astype(np.uint8)),
        "ch_y": torch.from_numpy(ch_y.astype(np.uint8)),
        "ch_h": torch.from_numpy(ch_h.astype(np.uint8)),
        "ch_dlam": torch.from_numpy(ch_dlam),
        "ch_cdf2": torch.from_numpy(ch_cdf2),
        "ch_cdf3": torch.from_numpy(ch_cdf3),
    }


def _select_12_species_nonhuman_target_clade(tree_spec: dict, dist_mat: np.ndarray, gid: str) -> np.ndarray:
    """Deterministically select a 12-species held-out target clade strictly from non-human leaves {1..N-1}."""
    N = dist_mat.shape[0]
    seed = int(hashlib.md5((gid + "_nscale_out12").encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    # Prefer exact monophyletic clades of size 10..15 excluding taxon 0, trimmed/padded deterministically to 12
    cands = [c for c in tree_spec["clades"] if (0 not in c.tolist()) and (10 <= c.size <= 16)]
    if cands:
        c_pick = cands[int(rng.integers(0, len(cands)))]
        if c_pick.size == 12:
            return np.sort(c_pick.astype(np.int64))
        center = int(c_pick[0])
    else:
        non_h = np.arange(1, N, dtype=np.int64)
        center = int(non_h[int(rng.integers(0, len(non_h)))])

    non_h = np.arange(1, N, dtype=np.int64)
    ord_d = np.argsort(dist_mat[center, non_h])
    out12 = np.sort(non_h[ord_d[:12]])
    assert len(out12) == 12 and (0 not in out12.tolist())
    return out12


def _build_nested_context_pools(dist_mat: np.ndarray, out_idx: np.ndarray, gid: str) -> Dict[int, np.ndarray]:
    """Build nested MaxMin-dispersed context clades T_in^(4) subset T_in^(8) ... subset T_in^(48) (starting at hg38=0)."""
    N = dist_mat.shape[0]
    rem = np.setdiff1d(np.arange(N, dtype=np.int64), out_idx)
    assert 0 in rem.tolist() and len(rem) >= 48

    chosen = [0]
    rem_set = set(rem.tolist()) - {0}
    while len(chosen) < 48:
        cand_list = sorted(rem_set)
        min_d = [min(float(dist_mat[c, ch]) for ch in chosen) for c in cand_list]
        best_c = cand_list[int(np.argmax(min_d))]
        chosen.append(best_c)
        rem_set.remove(best_c)

    nested = {}
    for k in (4, 8, 16, 32, 48):
        nested[k] = np.sort(np.array(chosen[:k], dtype=np.int64))
    nested[64] = np.arange(N, dtype=np.int64)
    return nested


@torch.no_grad()
def evaluate_part2_n_scaling(
    test_r3_recs: List[dict],
    core_pos_map: Dict[str, np.ndarray],
    edge_map_test: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    clinvar_test_by_gid: Dict[str, List[Tuple[int, int, int, int]]],
    r3_model,
    r4_head,
    cal: dict,
    r4_cfg: dict,
    m_max: float,
    device: torch.device,
    n_genes_scale: int = 100,
) -> dict:
    print(f"\n=== Task 1C.2: Alignment-Depth (N) Scaling across {n_genes_scale} Unseen <30%-ID Test Genes ===", flush=True)
    t0 = time.time()
    c2a_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)

    # Select 100 unseen <30%-ID test genes with N==64, prioritizing ClinVar-annotated test genes for high-power AUROC
    elig64 = [g for g in test_r3_recs if g["enc_codons"].shape[1] == 64]
    with_cv = sorted(
        [g for g in elig64 if len(clinvar_test_by_gid.get(g["gene_id"], [])) > 0],
        key=lambda x: (-len(clinvar_test_by_gid[x["gene_id"]]), x["gene_id"]),
    )
    without_cv = sorted(
        [g for g in elig64 if len(clinvar_test_by_gid.get(g["gene_id"], [])) == 0],
        key=lambda x: (x["L_core"], x["gene_id"]),
    )
    picked_100 = with_cv[:n_genes_scale]
    if len(picked_100) < n_genes_scale and without_cv:
        need = n_genes_scale - len(picked_100)
        st = max(1, len(without_cv) // need)
        picked_100.extend(without_cv[i * st] for i in range(min(need, len(without_cv))))
    print(
        f"  Selected {len(picked_100)} <30%-ID test genes ({sum(1 for g in picked_100 if g['gene_id'] in clinvar_test_by_gid)} with ClinVar variants)",
        flush=True,
    )

    n_in_levels = (4, 8, 16, 32, 48)
    all_levels = (4, 8, 16, 32, 48, 64)

    # Accumulators per N_in
    acc = {
        n_lv: {
            "n_obs_all": 0,
            "n_obs_var_cod": 0,
            "n_obs_var_aa": 0,
            "marg_ll": {m: {"all": 0.0, "var_cod": 0.0, "var_aa": 0.0} for m in ("Rung2a", "Rung3", "Rung4_SparseJ_MeanField")},
            "cond_ll": {m: {"all": 0.0, "var_cod": 0.0, "var_aa": 0.0} for m in ("Rung2a", "Rung3", "Rung4_SparseJ_MeanField")},
            "r4_lco_pi_delta_nats": 0.0,
            "r4_lco_pi_valid": 0,
            "teff_list": [],
            "eta_list": [],
            "w_rms_r3_vs_r2a": [],
            "act_undir_per_site": [],
            "rho_coupled": [],
            "cv_rows": [],  # (gid, lbl, s_r2a, s_r3, s_r4)
        }
        for n_lv in all_levels
    }

    for gi, g in enumerate(picked_100):
        gid = g["gene_id"]
        cod = g["enc_codons"].astype(np.int64)
        aas = g["enc_aas"].astype(np.int64)
        dmat = g["dist_mat"].astype(np.float64)
        L, N = cod.shape
        tspec = g["tree_spec"]
        core_pos = core_pos_map[gid]
        e_s, e_d, e_r, e_f = edge_map_test[gid]
        cv_list = clinvar_test_by_gid.get(gid, [])

        out_idx = _select_12_species_nonhuman_target_clade(tspec, dmat, gid)
        nested_in = _build_nested_context_pools(dmat, out_idx, gid)

        # Target clade T_out site masks & observation counts (IDENTICAL across all N_in in {4, 8, 16, 32, 48}!)
        cod_out = cod[:, out_idx]
        aas_out = aas[:, out_idx]
        obs_per_site = (cod_out < 61).sum(axis=1)  # [L]
        has_obs = obs_per_site > 0
        var_cod_mask = np.array([len(np.unique(cod_out[i, cod_out[i] < 61])) >= 2 for i in range(L)], dtype=bool)
        var_aa_mask = np.array([len(np.unique(aas_out[i, aas_out[i] < 20])) >= 2 for i in range(L)], dtype=bool)

        n_all_g = int(obs_per_site[has_obs].sum())
        n_vc_g = int(obs_per_site[var_cod_mask].sum())
        n_va_g = int(obs_per_site[var_aa_mask].sum())

        out_mask_bool = np.zeros(N, dtype=bool)
        out_mask_bool[out_idx] = True

        # Use target-invariant full-gene neutral MultiHit base Q_mut when evaluating fixed target subtree marginal LL
        # AND context-only CF3x4 for strict LCO inference!
        f_esm_t = torch.from_numpy(g["f_esm"].astype(np.float32))
        sig_t = torch.from_numpy(g["sigma_esm"].astype(np.float32))
        ones_L = torch.ones(L, dtype=torch.float32, device=device)

        for n_lv in all_levels:
            in_idx = nested_in[n_lv]
            cod_in = cod[:, in_idx]
            aas_in = aas[:, in_idx]
            dmat_in = dmat[np.ix_(in_idx, in_idx)]

            pi_pos_in, pi_cf_in, pi_aa_in = compute_empirical_cf3x4(cod_in, pseudocount=1e-3)
            log_pi_aa_in = np.log(np.maximum(pi_aa_in, 1e-12)).astype(np.float32)
            _, Q_syn_in, Q_nsyn_in, _ = build_multihit_qmut(
                pi_pos_in, pi_cf_in, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
            )

            lpaa_t = torch.from_numpy(log_pi_aa_in)
            enc = r3_model.encode_clade(cod_in, aas_in, dmat_in, f_esm_t, sig_t, lpaa_t)
            w_r2a_t = float(cal["beta_0"]) * enc["w_esm"].float()
            w_r3_t = enc["w_site"].float()
            a_r3_t = enc["alpha_site"].float()
            o_r3_t = enc["omega_e"].float()

            acc[n_lv]["teff_list"].append(float(enc["t_eff"].mean().item()))
            acc[n_lv]["eta_list"].append(float(enc["eta_i"].mean().item()))
            acc[n_lv]["w_rms_r3_vs_r2a"].append(float(torch.sqrt(((w_r3_t - w_r2a_t) ** 2).mean()).item()))

            # Leak-free Rung 4 Sparse-J inference using ONLY context clade T_in co-evolution
            ef_in = refresh_edge_feat_for_clade(aas_in, dmat_in, core_pos, e_s, e_d, e_r, e_f, zero_aeon_coevo_for_null=False)
            es_p, ed_p, er_p, ef_p, _, _ = tighten_candidate_graph(
                L, e_s, e_d, e_r, ef_in,
                k_esm_lr=int(r4_cfg.get("k_esm_lr", 6)),
                k_coevo_lr=int(r4_cfg.get("k_coevo_lr", 4)),
                coevo_z_min=float(r4_cfg.get("coevo_z_min", 2.0)),
            )
            pi_site_t = compute_equilibrium_aa_marginal_torch(
                w_r3_t, torch.from_numpy(pi_cf_in.astype(np.float32)).to(device), r3_model.codon_to_aa
            )
            hout = _call_r4_head(
                r4_head,
                enc["site_feat"],
                torch.from_numpy(es_p.astype(np.int64)).to(device),
                torch.from_numpy(ed_p.astype(np.int64)).to(device),
                torch.from_numpy(ef_p.astype(np.float32)).to(device),
                pi_site=pi_site_t,
                w_site=w_r3_t,
            )
            alpha_e_np = hout["alpha_e"].cpu().numpy().astype(np.float64)
            u_fac_np = hout["u_fac"].cpu().numpy().astype(np.float64)
            rho_np = hout["rho_i"].cpu().numpy().astype(np.float64)
            deg_np = hout["deg_active_i"].cpu().numpy().astype(np.float64)

            w_r2a_np = w_r2a_t.cpu().numpy().astype(np.float64)
            w_r3_np = w_r3_t.cpu().numpy().astype(np.float64)
            w_r4_u = rho_np[:, None] * w_r3_np

            nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
            seen = set()
            n_act_u = 0
            for ef_i in range(len(es_p)):
                eb_i = int(er_p[ef_i])
                if (ef_i, eb_i) in seen or (eb_i, ef_i) in seen:
                    continue
                seen.add((ef_i, eb_i))
                a, b = int(es_p[ef_i]), int(ed_p[ef_i])
                J_ab = np.einsum("r,ra,rb->ab", alpha_e_np[ef_i], u_fac_np[a], u_fac_np[b])
                J_ba = np.einsum("r,rb,ra->ba", alpha_e_np[eb_i], u_fac_np[b], u_fac_np[a])
                J_sym = 0.5 * (J_ab + J_ba.T)
                if float(np.linalg.norm(J_sym)) > 0.0:
                    n_act_u += 1
                    nbrs[a].append((b, J_sym))
                    nbrs[b].append((a, J_sym.T))

            acc[n_lv]["act_undir_per_site"].append(n_act_u / float(L))
            if np.any(deg_np > 0):
                acc[n_lv]["rho_coupled"].append(float(np.mean(rho_np[deg_np > 0])))

            # Context-clade hg38 local field (taxon 0 is always in nested_in!)
            hg38_aa = aas[:, 0]
            ctx_hg = np.zeros((L, 20), dtype=np.float64)
            for ii in range(L):
                for jj, Jm in nbrs[ii]:
                    if hg38_aa[jj] < 20:
                        ctx_hg[ii] += Jm[:, int(hg38_aa[jj])]
            w_loc_hg = w_r4_u + ctx_hg

            for ci, ri, ai, lbl in cv_list:
                if int(hg38_aa[ci]) == ri:
                    acc[n_lv]["cv_rows"].append((
                        gid,
                        lbl,
                        -float(w_r2a_np[ci, ai] - w_r2a_np[ci, ri]),
                        -float(w_r3_np[ci, ai] - w_r3_np[ci, ri]),
                        -float(w_loc_hg[ci, ai] - w_loc_hg[ci, ri]),
                    ))

            # For N_in in {4, 8, 16, 32, 48}, score exact Felsenstein LL on disjoint fixed 12-species target clade T_out
            if n_lv in n_in_levels:
                acc[n_lv]["n_obs_all"] += n_all_g
                acc[n_lv]["n_obs_var_cod"] += n_vc_g
                acc[n_lv]["n_obs_var_aa"] += n_va_g

                in_mask_bool = np.zeros(N, dtype=bool)
                in_mask_bool[in_idx] = True
                union_mask_bool = in_mask_bool | out_mask_bool

                # Build leaf likelihoods for [T_out_only, T_in U T_out, T_in_only]
                leaf_liks = build_leaf_liks(
                    torch.from_numpy(cod), [out_mask_bool, union_mask_bool, in_mask_bool], torch.float32, device
                )
                Qs_t = torch.from_numpy(Q_syn_in.astype(np.float32)).to(device)
                Qn_t = torch.from_numpy(Q_nsyn_in.astype(np.float32)).to(device)
                picf_t = torch.from_numpy(pi_cf_in.astype(np.float32)).to(device)

                # Mean-field effective field over context medoid(s) for Felsenstein projection of Rung 4
                w_r4_mf_t = torch.from_numpy(w_loc_hg.astype(np.float32)).to(device)

                for mkey, wt, at, ot in [
                    ("Rung2a", w_r2a_t, ones_L, ones_L),
                    ("Rung3", w_r3_t, a_r3_t, o_r3_t),
                    ("Rung4_SparseJ_MeanField", w_r4_mf_t, a_r3_t, o_r3_t),
                ]:
                    lls = felsenstein_tree_lls_torch(
                        Qs_t, Qn_t, picf_t, wt, at, ot, c2a_t, leaf_liks,
                        c_tree=float(cal["c_tree"]), tree_spec=tspec, m_max=m_max,
                    ).cpu().numpy().astype(np.float64)  # [3, L]
                    ll_marg = lls[0]
                    ll_cond = lls[1] - lls[2]
                    acc[n_lv]["marg_ll"][mkey]["all"] += float(ll_marg[has_obs].sum())
                    acc[n_lv]["marg_ll"][mkey]["var_cod"] += float(ll_marg[var_cod_mask].sum())
                    acc[n_lv]["marg_ll"][mkey]["var_aa"] += float(ll_marg[var_aa_mask].sum())
                    acc[n_lv]["cond_ll"][mkey]["all"] += float(ll_cond[has_obs].sum())
                    acc[n_lv]["cond_ll"][mkey]["var_cod"] += float(ll_cond[var_cod_mask].sum())
                    acc[n_lv]["cond_ll"][mkey]["var_aa"] += float(ll_cond[var_aa_mask].sum())

                # Also score coupled Rung 4 Sparse-J LCO path-integral gain on the fixed 12-species T_out cherries!
                rec_n = _build_matched_split_stageb_record(
                    gid, cod, aas, dmat, in_idx, out_idx,
                    g["f_esm"], g["sigma_esm"], es_p, ed_p, er_p, ef_p,
                    r3_model, device,
                )
                rng_br = np.random.default_rng(71000 + gi * 100 + n_lv)
                rng_qt = torch.Generator(device=device)
                rng_qt.manual_seed(71000 + gi * 100 + n_lv)
                br_n = sample_gene_bridges_v4_cpu(rec_n, M=8, rng=rng_br)
                out_n = _eval_pi_gene(
                    r4_head, rec_n, br_n, c2a_t, G=8, chunk_cherries=8,
                    device=device, m_max=m_max, rng_torch=rng_qt,
                )
                dc_n = torch.logsumexp(out_n["log_w"], dim=-1) - math.log(8)
                acc[n_lv]["r4_lco_pi_delta_nats"] += float(dc_n.sum().item())
                acc[n_lv]["r4_lco_pi_valid"] += int(rec_n["n_valid"])

        if (gi + 1) % 20 == 0 or (gi + 1) == len(picked_100):
            print(f"  [N-Scaling {gi+1}/{len(picked_100)}] done ({time.time()-t0:.1f}s)", flush=True)
        if device.type == "mps" and (gi + 1) % 8 == 0:
            torch.mps.empty_cache()

    levels_out = {}
    for n_lv in all_levels:
        d = acc[n_lv]
        cv = d["cv_rows"]
        y = np.array([r[1] for r in cv], dtype=np.int32)
        by_g = defaultdict(list)
        for idx_r, r in enumerate(cv):
            by_g[r[0]].append(idx_r)
        elig_g = [g_id for g_id, idxs in by_g.items() if y[idxs].sum() >= 3 and (len(idxs) - y[idxs].sum()) >= 3]

        cv_summary = {
            "n_variants": len(y),
            "n_pathogenic": int(y.sum()) if len(y) else 0,
            "n_benign": int((1 - y).sum()) if len(y) else 0,
            "n_balanced_genes": len(elig_g),
            "models": {},
        }
        for mname, col_i in [("Rung2a", 2), ("Rung3", 3), ("Rung4_SparseJ", 4)]:
            sc = np.array([r[col_i] for r in cv], dtype=np.float64)
            g_aucs = [auroc_score(y[by_g[g_id]], sc[by_g[g_id]]) for g_id in elig_g]
            cv_summary["models"][mname] = {
                "auroc": auroc_score(y, sc) if len(y) else None,
                "auprc": auprc_score(y, sc) if len(y) else None,
                "mean_per_gene_auroc": float(np.mean(g_aucs)) if g_aucs else None,
            }

        entry = {
            "N_in": n_lv,
            "mean_t_eff": float(np.mean(d["teff_list"])),
            "mean_eta_i": float(np.mean(d["eta_list"])),
            "rms_w_r3_minus_r2a": float(np.mean(d["w_rms_r3_vs_r2a"])),
            "mean_active_undir_per_site": float(np.mean(d["act_undir_per_site"])),
            "mean_rho_coupled": float(np.mean(d["rho_coupled"])) if d["rho_coupled"] else 1.0,
            "clinvar_pure_delta_E": cv_summary,
        }
        if n_lv in n_in_levels:
            na = max(d["n_obs_all"], 1)
            nvc = max(d["n_obs_var_cod"], 1)
            nva = max(d["n_obs_var_aa"], 1)
            pi_d_site = d["r4_lco_pi_delta_nats"] / max(d["r4_lco_pi_valid"], 1)

            entry["target_clade_marginal_felsenstein_ll_per_codon"] = {
                m: {
                    "all_sites": d["marg_ll"][m]["all"] / na,
                    "var_codon": d["marg_ll"][m]["var_cod"] / nvc,
                    "var_aa": d["marg_ll"][m]["var_aa"] / nva,
                }
                for m in ("Rung2a", "Rung3", "Rung4_SparseJ_MeanField")
            }
            entry["target_clade_conditional_felsenstein_ll_per_codon"] = {
                m: {
                    "all_sites": d["cond_ll"][m]["all"] / na,
                    "var_codon": d["cond_ll"][m]["var_cod"] / nvc,
                    "var_aa": d["cond_ll"][m]["var_aa"] / nva,
                }
                for m in ("Rung2a", "Rung3", "Rung4_SparseJ_MeanField")
            }
            entry["rung3_minus_rung2a_cond_ll_gain"] = {
                "all_sites": (d["cond_ll"]["Rung3"]["all"] - d["cond_ll"]["Rung2a"]["all"]) / na,
                "var_codon": (d["cond_ll"]["Rung3"]["var_cod"] - d["cond_ll"]["Rung2a"]["var_cod"]) / nvc,
                "var_aa": (d["cond_ll"]["Rung3"]["var_aa"] - d["cond_ll"]["Rung2a"]["var_aa"]) / nva,
            }
            entry["rung4_lco_path_integral_delta_vs_rung3_per_site"] = pi_d_site
            entry["rung4_coupled_cond_ll_est_all_sites"] = (d["cond_ll"]["Rung3"]["all"] / na) + pi_d_site

            print(
                f"  [N_in={n_lv:2d}] T_eff={entry['mean_t_eff']:.2f} eta={entry['mean_eta_i']:.3f} | "
                f"MargLL(all): R2a={entry['target_clade_marginal_felsenstein_ll_per_codon']['Rung2a']['all_sites']:.4f} "
                f"R3={entry['target_clade_marginal_felsenstein_ll_per_codon']['Rung3']['all_sites']:.4f} | "
                f"dCondLL(R3-R2a): all={entry['rung3_minus_rung2a_cond_ll_gain']['all_sites']:+.4f} "
                f"varAA={entry['rung3_minus_rung2a_cond_ll_gain']['var_aa']:+.4f} | "
                f"R4_dPI={pi_d_site:+.4f} | "
                f"ClinVar AUROC: R2a={cv_summary['models']['Rung2a']['auroc']:.4f} "
                f"R3={cv_summary['models']['Rung3']['auroc']:.4f} "
                f"R4={cv_summary['models']['Rung4_SparseJ']['auroc']:.4f}",
                flush=True,
            )
        else:
            print(
                f"  [N_in=64 (full)] T_eff={entry['mean_t_eff']:.2f} eta={entry['mean_eta_i']:.3f} | "
                f"ClinVar AUROC: R2a={cv_summary['models']['Rung2a']['auroc']:.4f} "
                f"R3={cv_summary['models']['Rung3']['auroc']:.4f} "
                f"R4={cv_summary['models']['Rung4_SparseJ']['auroc']:.4f}",
                flush=True,
            )
        levels_out[f"N_{n_lv}"] = entry

    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_test_genes": len(picked_100),
        "fixed_target_clade_size": 12,
        "context_sizes_evaluated": list(all_levels),
        "levels": levels_out,
    }


def _load_test_clinvar_variants(data_dir: Path, clinvar_path: Path) -> Dict[str, List[Tuple[int, int, int, int]]]:
    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)

    by_symbol: Dict[str, List[dict]] = defaultdict(list)
    by_gid: Dict[str, dict] = {}
    for sh in manifest["shards"]:
        if sh["split"] != "test":
            continue
        sname = sh["shard"]
        sq_npz = np.load(data_dir / "shards" / sname)
        for g in sh["genes"]:
            gid = g["gene_id"]
            if "#" not in gid:
                continue
            _, sym = gid.split("#", 1)
            cpos = sq_npz[f"g{g['local_idx']:03d}_core_hg38_pos"].astype(np.int64)
            rec = {
                "gene_id": gid,
                "symbol": sym,
                "hg38_full_aa": g["hg38_full_aa"],
                "pos_to_core": {int(p): ci for ci, p in enumerate(cpos)},
            }
            by_symbol[sym].append(rec)
            by_gid[gid] = rec
        sq_npz.close()

    matched: Dict[str, Dict[Tuple[int, int], Tuple[int, str]]] = defaultdict(dict)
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
                    prev = matched[rec["gene_id"]].get((ci, ai))
                    if prev is None:
                        matched[rec["gene_id"]][(ci, ai)] = (lbl, r1)
                    elif prev[0] != lbl:
                        matched[rec["gene_id"]][(ci, ai)] = (-1, r1)
                    break

    clean: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for gid, d in matched.items():
        lst = [(ci, AA_TO_IDX[r1], ai, lbl) for (ci, ai), (lbl, r1) in d.items() if lbl in (0, 1)]
        if lst:
            clean[gid] = lst
    return clean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/data"))
    parser.add_argument("--esm-k4-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esm2_k4_shards"))
    parser.add_argument("--tree-cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/cache_v4_trees"))
    parser.add_argument("--aeon-src", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/aeon_src"))
    parser.add_argument("--r3-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked/hyphaeon_gen_v4_rung3_best.pt"))
    _def_r4 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints", "hyphaeon_gen_v4_sparsej.pt"))
    if not os.path.exists(_def_r4):
        _def_r4 = os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_rank6_50shard/hyphaeon_gen_v4_rung4_rank6_50shard_best.pt")
    parser.add_argument("--r4-ckpt", type=str, default=_def_r4)
    parser.add_argument("--clinvar", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/variant_summary.txt.gz"))
    parser.add_argument("--out-path", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_overnight/eval_null_and_n_scaling.json"))
    parser.add_argument("--n-scale-genes", type=int, default=100)
    parser.add_argument("--only-part1", action="store_true", help="Re-run Part 1 null falsification and preserve existing Part 2 N-scaling JSON block if present.")
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    data_dir = Path(args.data_dir)
    esm_k4_dir = Path(args.esm_k4_dir)
    tree_cache_dir = Path(args.tree_cache_dir)

    r3_model, r4_head, cal, r4_cfg, m_max = load_sparsej_models(args.r3_ckpt, args.r4_ckpt, args.aeon_src, device)

    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)
    with gzip.open(data_dir / "val_test_trees.json.gz", "rt") as f:
        trees_map = json.load(f)

    test_shards = [sh for sh in manifest["shards"] if sh["split"] == "test"]
    test_r3_recs = []
    core_pos_map = {}
    edge_map_test = {}
    for sh in test_shards:
        sname = sh["shard"]
        sp_map = load_or_build_v4_gene_records(data_dir, esm_k4_dir, tree_cache_dir, only_shard=sname)
        test_r3_recs.extend(sp_map["test"])
        sq_npz = np.load(data_dir / "shards" / sname)
        ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
        for g in sh["genes"]:
            p = f"g{g['local_idx']:03d}_"
            gid = g["gene_id"]
            core_pos_map[gid] = sq_npz[p + "core_hg38_pos"].astype(np.int64)
            edge_map_test[gid] = (
                ek_npz[p + "edge_src"],
                ek_npz[p + "edge_dst"],
                ek_npz[p + "edge_rev"],
                ek_npz[p + "edge_feat"],
            )
        sq_npz.close()
        ek_npz.close()

    eligible = [
        g for g in test_r3_recs
        if g["gene_id"] in trees_map
        and np.all(g["enc_codons"][:, 0] < 61)
        and float(np.max(g["dist_mat"])) >= 0.20
    ]
    eligible.sort(key=lambda g: g["L_core"])
    step = max(1, len(eligible) // 30)
    picked_30 = [eligible[i * step] for i in range(min(30, len(eligible)))]

    null_res = evaluate_part1_null_falsification(
        picked_30, trees_map, core_pos_map, edge_map_test,
        r3_model, r4_head, cal, r4_cfg, m_max, device,
    )

    out_p = Path(args.out_path)
    if args.only_part1 and out_p.exists():
        prev_payload = json.loads(out_p.read_text())
        nscale_res = prev_payload["part2_alignment_depth_n_scaling"]
        tot_sec = round(float(null_res["elapsed_sec"]) + float(nscale_res.get("elapsed_sec", 0.0)), 1)
    else:
        clinvar_test_by_gid = _load_test_clinvar_variants(data_dir, Path(args.clinvar))
        nscale_res = evaluate_part2_n_scaling(
            test_r3_recs, core_pos_map, edge_map_test, clinvar_test_by_gid,
            r3_model, r4_head, cal, r4_cfg, m_max, device,
            n_genes_scale=args.n_scale_genes,
        )
        tot_sec = round(time.time() - t0, 1)

    payload = {
        "total_elapsed_sec": tot_sec,
        "r4_ckpt": args.r4_ckpt,
        "part1_site_independent_null_falsification": null_res,
        "part2_alignment_depth_n_scaling": nscale_res,
    }
    write_json_atomic(payload, out_p)
    print(f"\nSAVED Task 1C null falsification & N-scaling controls to {args.out_path} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
