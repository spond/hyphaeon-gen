#!/usr/bin/env python3
"""Chemistry & Pretraining-Overlap Controls (Local CPU):
  1. Exact Eq. (S9) Rung 4 decomposition (DeltaL_total, DeltaL_1body_rho, DeltaL_1body_med,
     DeltaL_dyn, and 1-body-invariant sister-cherry chimera work W_cherry) on:
     - Flagship mammalian proteins TPK1 (L=243, N=64) and FOXP3 (L=431, N=64)
     - Cross-kingdom plant chloroplast Rubisco rbcL (L=492, N=250) and 5 bacterial S9 phyla
  2. SARS-CoV-2 Spike (200-seq pre2023 & 250-seq 2019-2025) DMS correlations under the locked
     Sparse-J Rung 4 checkpoint BOTH unmodified (ungated) and eta_i*eta_j depth-gated, alongside
     Rung 3, Rung 2a, ESM-2, and 1.7e7-genome viral-dasm references.
  3. Consistent evaluation of eta_i*eta_j depth-gated Rung 4 on the 100-gene unseen mammalian
     sister-cherry benchmark (overall and shallow stratum d <= 0.15).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import pearsonr, spearmanr, ttest_1samp, wilcoxon

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = PAPER_DIR.parent if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir() else (PAPER_DIR.parent / "hyphaeon-gen")
ROOT = REPO_ROOT.parent

for _p in (
    SCRIPTS_DIR,
    REPO_ROOT / "src",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _paper_contracts import dump_strict_json, preflight_require_paths  # noqa: E402
from hyphaeon_gen.inference import load_hyphaeon_gen  # noqa: E402
from hyphaeon_gen.primitives import (  # noqa: E402
    AA_ORDER,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    log_phi_cap_np,
    phi_cap_np,
)

m2_base = None
infer_full_gene_sparsej_landscape = None
m4_sh = None

AA_TO_IDX = {ch: idx for idx, ch in enumerate(AA_ORDER)}


def apply_depth_gate_to_landscape(land: dict) -> Tuple[np.ndarray, List[List[Tuple[int, np.ndarray]]], Dict[Tuple[int, int], np.ndarray]]:
    """Apply zero-parameter eta_i*eta_j pairwise depth gating consistently to a Sparse-J landscape."""
    L = int(land["L_core"])
    eta = land["eta_i"].astype(np.float64)
    rho = land["rho_i"].astype(np.float64)
    w_r3 = land["w_r3"].astype(np.float64)

    nbrs_g: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
    pmap_g: Dict[Tuple[int, int], np.ndarray] = {}
    rho_g = np.ones(L, dtype=np.float64)

    for i in range(L):
        if not land["nbrs"][i]:
            rho_g[i] = 1.0
            continue
        gs = []
        for j, Jm in land["nbrs"][i]:
            g_ij = float(eta[i] * eta[j])
            Jg = g_ij * Jm
            nbrs_g[i].append((j, Jg))
            if i < j:
                pmap_g[(i, j)] = Jg
            gs.append(g_ij)
        mean_g = float(np.mean(gs))
        rho_g[i] = 1.0 - mean_g * (1.0 - float(rho[i]))

    w_unary_g = rho_g[:, None] * w_r3
    return w_unary_g, nbrs_g, pmap_g


def decompose_cherries_eq_s9(
    enc_codons: np.ndarray,
    cherries_fmt: List[Tuple[int, int, float]],
    w_r3: np.ndarray,
    w_r4_unary: np.ndarray,
    w_eff_medoid: np.ndarray,
    alpha_r3: np.ndarray,
    omega_r3: np.ndarray,
    nbrs: List[List[Tuple[int, np.ndarray]]],
    pair_map: Dict[Tuple[int, int], np.ndarray],
    pi_cf: np.ndarray,
    Qs: np.ndarray,
    Qn: np.ndarray,
    lam_r3: float,
    m_max: float,
    n_bridges: int,
    rng_seed: int,
) -> dict:
    """Compute exact Hobolth-Stone coupled gain, 1-body rho & medoid shifts, pure dynamic epistasis, and W_cherry."""
    L, N = enc_codons.shape
    Q0_b, pi0_b, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, w_r3, alpha_r3, omega_r3, m_max=m_max)
    sq0, isq0, ev0, vc0 = m2_base.eigh_site_batch_f64(Q0_b, pi0_b)

    Qr_b, pir_b, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, w_r4_unary, alpha_r3, omega_r3, m_max=m_max)
    sqr, isqr, evr, vcr = m2_base.eigh_site_batch_f64(Qr_b, pir_b)

    Qm_b, pim_b, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, w_eff_medoid, alpha_r3, omega_r3, m_max=m_max)
    sqm, isqm, evm, vcm = m2_base.eigh_site_batch_f64(Qm_b, pim_b)

    ch0 = m2_base.eval_sister_cherries_site_indep_f64(pi0_b, sq0, isq0, ev0, vc0, lam_r3, enc_codons, cherries_fmt)
    chr_ = m2_base.eval_sister_cherries_site_indep_f64(pir_b, sqr, isqr, evr, vcr, lam_r3, enc_codons, cherries_fmt)
    chm = m2_base.eval_sister_cherries_site_indep_f64(pim_b, sqm, isqm, evm, vcm, lam_r3, enc_codons, cherries_fmt)

    delta_1body_rho = float(chr_["cond_ll_total"] - ch0["cond_ll_total"])
    delta_1body_med = float(chm["cond_ll_total"] - ch0["cond_ll_total"])

    q_nsyn_aa = Qn @ CODON_TO_AA_ONEHOT
    rng_hs = np.random.default_rng(rng_seed)

    delta_hs_tot = 0.0
    delta_hs_by_stratum = {"shallow": 0.0, "medium": 0.0, "deep": 0.0}
    n_obs_by_stratum = {"shallow": 0, "medium": 0, "deep": 0}
    ess_list: List[float] = []
    w_cherry_vals: List[float] = []
    w_cherry_perm: List[float] = []

    enc_aas = np.where(enc_codons < 61, CODON_TO_AA_NP[np.minimum(enc_codons, 60)], 20)
    rng_perm = np.random.default_rng(rng_seed + 999)
    aas_perm = enc_aas.copy()
    for ii in range(L):
        aas_perm[ii] = aas_perm[ii, rng_perm.permutation(N)]
    act_edges = [(i, j, Jm) for (i, j), Jm in sorted(pair_map.items()) if i < j]

    for ti, tj, d_pat in cherries_fmt:
        st_key = "shallow" if d_pat <= 0.15 else ("medium" if d_pat <= 0.35 else "deep")
        T = float(lam_r3) * max(float(d_pat), 1e-5)
        cx_all = enc_codons[:, ti]
        cy_all = enc_codons[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        if valid.size == 0:
            continue
        Lv = int(valid.size)
        n_obs_by_stratum[st_key] += Lv

        # W_cherry across double-variable active coupled pairs
        ax = enc_aas[:, ti]
        ay = enc_aas[:, tj]
        px = aas_perm[:, ti]
        py = aas_perm[:, tj]
        for i_e, j_e, Jm in act_edges:
            axi, ayi, axj, ayj = int(ax[i_e]), int(ay[i_e]), int(ax[j_e]), int(ay[j_e])
            if axi < 20 and ayi < 20 and axj < 20 and ayj < 20 and axi != ayi and axj != ayj:
                w_val = 0.5 * float(Jm[axi, axj] + Jm[ayi, ayj] - Jm[axi, ayj] - Jm[ayi, axj])
                w_cherry_vals.append(w_val)
            pxi, pyi, pxj, pyj = int(px[i_e]), int(py[i_e]), int(px[j_e]), int(py[j_e])
            if pxi < 20 and pyi < 20 and pxj < 20 and pyj < 20 and pxi != pyi and pxj != pyj:
                w_p = 0.5 * float(Jm[pxi, pxj] + Jm[pyi, pyj] - Jm[pxi, pyj] - Jm[pyi, pxj])
                w_cherry_perm.append(w_p)

        cx_v = cx_all[valid].astype(np.int64)
        cy_v = cy_all[valid].astype(np.int64)
        exp_tlam = np.exp(T * ev0[valid])
        u_cx = vc0[valid, cx_v, :]
        u_cy = vc0[valid, cy_v, :]
        p_ab_vec = np.maximum(isq0[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq0[valid, cy_v], 1e-300)

        g2l = np.full(L, -1, dtype=np.int64)
        g2l[valid] = np.arange(Lv, dtype=np.int64)
        nbrs_loc: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for li, gi in enumerate(valid.tolist()):
            for gj, Jm in nbrs[gi]:
                lj = int(g2l[gj])
                if lj >= 0:
                    nbrs_loc[li].append((lj, Jm))

        w0_v = w_r3[valid]
        wa_v = w_r4_unary[valid]
        ao_v = (alpha_r3[valid] * omega_r3[valid]).astype(np.float64)
        phi0_all = phi_cap_np(w0_v[:, None, :] - w0_v[:, :, None], m_max=m_max)

        caches = [
            m2_base._hobolth_stone_site_cache_f64(Q0_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi]))
            for vi in range(Lv)
        ]

        def site_dlam(vi: int, sc: int, sa: int, w_loc_row: np.ndarray) -> float:
            dphi = phi_cap_np(w_loc_row - w_loc_row[sa], m_max=m_max) - phi0_all[vi, sa]
            return float(ao_v[vi] * np.dot(q_nsyn_aa[sc], dphi))

        ax_v = CODON_TO_AA_NP[cx_v]
        w_loc_init = wa_v.copy()
        for li in range(Lv):
            for lj, Jm in nbrs_loc[li]:
                w_loc_init[li] += Jm[:, int(ax_v[lj])]
        dlam_init = np.array([site_dlam(vi, int(cx_v[vi]), int(ax_v[vi]), w_loc_init[vi]) for vi in range(Lv)], dtype=np.float64)
        dlam_init_sum = float(np.sum(dlam_init))

        log_ws = np.zeros(n_bridges, dtype=np.float64)
        for m_idx in range(n_bridges):
            all_ev = []
            for vi, ca in enumerate(caches):
                n_j = int(rng_hs.choice(ca["ns"], p=ca["pn"]))
                if n_j == 0:
                    continue
                ts = np.sort(rng_hs.uniform(0.0, T, size=n_j))
                cur = int(ca["cx"])
                cT = int(ca["cy"])
                R_i = ca["R"]
                u_mat = ca["u_vecs"]
                for step in range(1, n_j):
                    rem = n_j - step
                    probs = R_i[cur] * u_mat[rem]
                    ps = float(probs.sum())
                    if ps <= 0.0:
                        probs = R_i[cur].copy()
                        ps = float(probs.sum())
                    nxt = int(rng_hs.choice(61, p=probs / ps)) if ps > 0.0 else cT
                    if nxt != cur:
                        all_ev.append((float(ts[step - 1]), vi, cur, nxt))
                    cur = nxt
                if cur != cT:
                    all_ev.append((float(ts[n_j - 1]), vi, cur, cT))

            if not all_ev:
                log_ws[m_idx] = -T * dlam_init_sum
                continue

            all_ev.sort(key=lambda x: x[0])
            c_cur = cx_v.copy()
            a_cur = ax_v.copy()
            w_loc = w_loc_init.copy()
            s_dlam = dlam_init.copy()
            cur_dlam = dlam_init_sum
            t_prev = 0.0
            int_dlam = 0.0
            j_lr = 0.0

            for t_ev, s_loc, c_old, c_new in all_ev:
                dt = t_ev - t_prev
                if dt > 0.0:
                    int_dlam += dt * cur_dlam
                t_prev = t_ev
                a_old = int(a_cur[s_loc])
                a_new = int(CODON_TO_AA_NP[c_new])
                c_cur[s_loc] = c_new
                if a_new != a_old:
                    dw_t = float(w_loc[s_loc, a_new] - w_loc[s_loc, a_old])
                    dw_0 = float(w0_v[s_loc, a_new] - w0_v[s_loc, a_old])
                    j_lr += float(log_phi_cap_np(dw_t, m_max=m_max)) - float(log_phi_cap_np(dw_0, m_max=m_max))
                    a_cur[s_loc] = a_new
                    ns_new = site_dlam(s_loc, c_new, a_new, w_loc[s_loc])
                    cur_dlam += ns_new - float(s_dlam[s_loc])
                    s_dlam[s_loc] = ns_new
                    for u_loc, J_su in nbrs_loc[s_loc]:
                        w_loc[u_loc] += J_su[a_new, :] - J_su[a_old, :]
                        nu_new = site_dlam(u_loc, int(c_cur[u_loc]), int(a_cur[u_loc]), w_loc[u_loc])
                        cur_dlam += nu_new - float(s_dlam[u_loc])
                        s_dlam[u_loc] = nu_new
                else:
                    ns_new = site_dlam(s_loc, c_new, a_old, w_loc[s_loc])
                    cur_dlam += ns_new - float(s_dlam[s_loc])
                    s_dlam[s_loc] = ns_new

            if T > t_prev:
                int_dlam += (T - t_prev) * cur_dlam
            log_ws[m_idx] = j_lr - int_dlam

        d_ch = float(scipy_logsumexp(log_ws) - math.log(n_bridges))
        delta_hs_tot += d_ch
        delta_hs_by_stratum[st_key] += d_ch
        lw_s = log_ws - np.max(log_ws)
        w_n = np.exp(lw_s)
        w_n /= np.sum(w_n)
        ess_list.append(float(1.0 / max(float(np.sum(w_n * w_n)), 1e-12)))

    w_arr = np.array(w_cherry_vals, dtype=np.float64)
    wp_arr = np.array(w_cherry_perm, dtype=np.float64)
    nz = w_arr[np.abs(w_arr) > 1e-12]
    nzp = wp_arr[np.abs(wp_arr) > 1e-12]

    return {
        "n_cherries": len(ess_list),
        "n_cherry_codon_obs": int(ch0["n_pairs"]),
        "hobolth_stone_delta_total_nats": delta_hs_tot,
        "onebody_mf_rho_delta_nats": delta_1body_rho,
        "onebody_medoid_delta_nats": delta_1body_med,
        "pure_dynamic_epistasis_over_medoid_nats": delta_hs_tot - delta_1body_med,
        "pure_dynamic_epistasis_over_mf_rho_nats": delta_hs_tot - delta_1body_rho,
        "delta_by_stratum": delta_hs_by_stratum,
        "n_obs_by_stratum": n_obs_by_stratum,
        "mean_ESS": float(np.mean(ess_list)) if ess_list else 0.0,
        "W_cherry": {
            "n_events": int(w_arr.size),
            "mean_nats": float(np.mean(w_arr)) if w_arr.size > 0 else 0.0,
            "median_nats": float(np.median(w_arr)) if w_arr.size > 0 else 0.0,
            "frac_positive": float(np.mean(w_arr > 0.0)) if w_arr.size > 0 else 0.0,
            "wilcoxon_p": float(wilcoxon(nz).pvalue) if nz.size >= 5 else None,
            "permuted_null_mean_nats": float(np.mean(wp_arr)) if wp_arr.size > 0 else 0.0,
            "permuted_null_wilcoxon_p": float(wilcoxon(nzp).pvalue) if nzp.size >= 5 else None,
        },
    }


def _ensure_external_helpers(ext_root: Path) -> None:
    global m2_base, infer_full_gene_sparsej_landscape, m4_sh
    if m2_base is not None and infer_full_gene_sparsej_landscape is not None and m4_sh is not None:
        return
    for _p in (
        ext_root / "enterovirus_epistasis" / "assets" / "aeon_src",
        ext_root / "hyphaeon_gen_toga" / "aeon_src",
        ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m2",
        ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m3",
        ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m4",
        ext_root / "hyphaeon_gen_toga" / "v4",
    ):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import importlib

    m2_base = importlib.import_module("run_100gene_phylo_baselines_m2")
    infer_full_gene_sparsej_landscape = importlib.import_module("m3_eval_sparsej_all").infer_full_gene_sparsej_landscape
    m4_sh = importlib.import_module("shared_m4_v4_helpers")


def _test100_gated_worker(job: dict) -> dict:
    _ensure_external_helpers(Path(job["ext_root"]))
    w_ug, nbrs_g, pmap_g = apply_depth_gate_to_landscape(job["land"])
    res_g = decompose_cherries_eq_s9(
        enc_codons=job["enc_codons"],
        cherries_fmt=job["cherries"],
        w_r3=job["land"]["w_r3"],
        w_r4_unary=w_ug,
        w_eff_medoid=job["land"]["w_eff_medoid"],
        alpha_r3=job["land"]["alpha_r3"],
        omega_r3=job["land"]["omega_r3"],
        nbrs=nbrs_g,
        pair_map=pmap_g,
        pi_cf=job["land"]["pi_cf"],
        Qs=job["land"]["Q_syn"],
        Qn=job["land"]["Q_nsyn"],
        lam_r3=job["lam_r3"],
        m_max=job["m_max"],
        n_bridges=64,
        rng_seed=20270 + int(job["bundle_idx"]),
    )
    return {"bundle_idx": job["bundle_idx"], "gene_id": job["gene_id"], "mean_eta": float(np.mean(job["land"]["eta_i"])), **res_g}


def main():
    t0 = time.time()
    ext_root = Path(os.environ.get("HYPHAEON_PAPER_EXTERNAL_ROOT", str(ROOT)))
    ov_dir = ext_root / "hyphaeon_gen_toga" / "results_v4_overnight"
    m2_dir = ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m2"
    m4_dir = ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m4"
    preflight_require_paths(
        [
            ("eval_sparsej_all", ov_dir / "eval_sparsej_all.json"),
            ("eval_pinion", ov_dir / "eval_pinion_head2head.json"),
            ("eval_100gene", ov_dir / "eval_100gene_phylo_baselines.json"),
            ("pinion_bundle", m4_dir / "bundles" / "pinion_k4_bundle.npz"),
            ("viral_dasm_bundle", m4_dir / "bundles" / "viral_dasm_k4_bundle.npz"),
            ("test100_bundle", m2_dir / "toga_test100_bundle.npz"),
        ],
        script_name="eval_chemistry_and_overlap_controls.py",
    )
    _ensure_external_helpers(ext_root)

    device = torch.device("cpu")
    models = load_hyphaeon_gen(device=device)
    r3_model, r4_head, cal, r4_cfg, m_max = models["r3_model"], models["r4_head"], models["calib"], models["r4_cfg"], float(models["m_max"])

    # 1. TPK1 & FOXP3 Eq. (S9) Decomposition
    print("=== 1. TPK1 & FOXP3 Eq. (S9) Rung 4 Decomposition ===", flush=True)
    sp_tf = json.loads((ov_dir / "eval_sparsej_all.json").read_text())["part1_tpk1_foxp3"]
    tf_decomp = {}
    for prefix in ("tpk1", "foxp3"):
        b = np.load(PAPER_DIR / "data" / prefix / f"{prefix}_bundle.npz")
        ek = np.load(PAPER_DIR / "data" / prefix / f"{prefix}_v4_k4_edges.npz")
        cod = b["enc_codons"].astype(np.int64)
        aas = b["enc_aas"].astype(np.int64)
        dmat = b["dist_mat"].astype(np.float64)
        land = infer_full_gene_sparsej_landscape(
            cod, aas, dmat, ek["f_esm"], ek["sigma_esm"],
            ek["edge_src"], ek["edge_dst"], ek["edge_rev"], ek["edge_feat"],
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        c_r3 = float(sp_tf[prefix]["tree_log_likelihood"]["c_tree_r3"])
        # Exact same 16 stratified pairs as _eval_hobolth_stone_sparsej_cherries (seed 42)
        N = cod.shape[1]
        iu, ju = np.triu_indices(N, k=1)
        dists = dmat[iu, ju]
        rng_p = np.random.default_rng(42)
        cherries_fmt = []
        for pool, need in (
            (np.nonzero(dists <= 0.15)[0], 5),
            (np.nonzero((dists > 0.15) & (dists <= 0.35))[0], 6),
            (np.nonzero(dists > 0.35)[0], 5),
        ):
            if pool.size > 0:
                for p in rng_p.choice(pool, size=min(need, pool.size), replace=False).tolist():
                    cherries_fmt.append((int(iu[p]), int(ju[p]), float(max(dists[p], 1e-5))))
        tf_decomp[prefix] = decompose_cherries_eq_s9(
            cod, cherries_fmt, land["w_r3"], land["w_r4_unary"], land["w_eff_medoid"],
            land["alpha_r3"], land["omega_r3"], land["nbrs"], land["pair_map"],
            land["pi_cf"], land["Q_syn"], land["Q_nsyn"], c_r3, m_max, n_bridges=64, rng_seed=2027,
        )
        print(f"  [{prefix}] total={tf_decomp[prefix]['hobolth_stone_delta_total_nats']:+.2f} | "
              f"1body_med={tf_decomp[prefix]['onebody_medoid_delta_nats']:+.2f} | "
              f"dyn={tf_decomp[prefix]['pure_dynamic_epistasis_over_medoid_nats']:+.2f} | "
              f"W_cherry={tf_decomp[prefix]['W_cherry']['mean_nats']:+.4f} (n={tf_decomp[prefix]['W_cherry']['n_events']})", flush=True)

    # 2. Cross-Kingdom Plant rbcL & 5 Bacterial S9 Phyla Eq. (S9) Decomposition
    print("=== 2. Cross-Kingdom Plant rbcL & Bacterial S9 Eq. (S9) Decomposition ===", flush=True)
    z_pin = np.load(m4_dir / "bundles" / "pinion_k4_bundle.npz", allow_pickle=False)
    meta_pin = json.loads(bytes(z_pin["meta_json_bytes"]).decode("utf-8"))
    prev_pin = json.loads((ov_dir / "eval_pinion_head2head.json").read_text())
    pin_decomp = {}
    for fr_obj in meta_pin["frames"]:
        frame = fr_obj["frame"]
        p = f"{frame}_"
        fmeta = meta_pin["frame_meta"][frame]
        cod = z_pin[p + "enc_codons"].astype(np.int64)
        aas = z_pin[p + "enc_aas"].astype(np.int64)
        dmat = z_pin[p + "dist_mat"].astype(np.float64)
        land = infer_full_gene_sparsej_landscape(
            cod, aas, dmat, z_pin[p + "f_esm"].astype(np.float32), z_pin[p + "sigma_esm"].astype(np.float32),
            z_pin[p + "edge_src"], z_pin[p + "edge_dst"], z_pin[p + "edge_rev"], z_pin[p + "edge_feat"],
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        tree_spec = m4_sh.compile_newick_to_level_tree(fmeta["newick_nt"], fmeta["taxa"])
        c_r3_frame = float(prev_pin["tree_log_likelihood_and_hobolth_stone"][frame]["Rung3_HyphAeonGen_v4_ZeroShot"]["c_tree_locked_qmut"])
        cherries_nwk = m4_sh.select_sister_cherries_for_hs(tree_spec, dmat, c_tree=1.0, n_cherries_max=16)
        cherries_fmt = [(int(ti), int(tj), float(tsum)) for tsum, ti, tj in cherries_nwk]
        pin_decomp[frame] = decompose_cherries_eq_s9(
            cod, cherries_fmt, land["w_r3"], land["w_r4_unary"], land["w_eff_medoid"],
            land["alpha_r3"], land["omega_r3"], land["nbrs"], land["pair_map"],
            land["pi_cf"], land["Q_syn"], land["Q_nsyn"], c_r3_frame, m_max, n_bridges=64, rng_seed=20270,
        )
        print(f"  [{frame}] total={pin_decomp[frame]['hobolth_stone_delta_total_nats']:+.2f} | "
              f"1body_med={pin_decomp[frame]['onebody_medoid_delta_nats']:+.2f} | "
              f"dyn={pin_decomp[frame]['pure_dynamic_epistasis_over_medoid_nats']:+.2f} | "
              f"W_cherry={pin_decomp[frame]['W_cherry']['mean_nats']:+.4f} (n={pin_decomp[frame]['W_cherry']['n_events']})", flush=True)
    z_pin.close()

    # 3. SARS-CoV-2 Spike DMS under Locked Sparse-J Rung 4 (BOTH Ungated AND eta_i*eta_j Depth-Gated)
    print("=== 3. SARS-CoV-2 Spike DMS under Locked Sparse-J Rung 4 (Ungated vs Depth-Gated) ===", flush=True)
    z_vd = np.load(m4_dir / "bundles" / "viral_dasm_k4_bundle.npz", allow_pickle=False)
    meta_vd = json.loads(bytes(z_vd["meta_json_bytes"]).decode("utf-8"))
    founders_aa = meta_vd["founders_aa"]
    homologs = [("Delta", "21J"), ("BA.1", "21K"), ("XBB.1.5", "23A"), ("KP.3.1.1", "24E")]

    def lookup_2d_delta(mat_Lx20: np.ndarray, sites_1b: np.ndarray, paas: np.ndarray, maas: np.ndarray) -> np.ndarray:
        out = np.full(len(sites_1b), np.nan, dtype=np.float64)
        for idx_m in range(len(sites_1b)):
            s0 = int(sites_1b[idx_m]) - 1
            pa, ma = AA_TO_IDX.get(str(paas[idx_m])), AA_TO_IDX.get(str(maas[idx_m]))
            if 0 <= s0 < mat_Lx20.shape[0] and pa is not None and ma is not None:
                out[idx_m] = float(mat_Lx20[s0, ma] - mat_Lx20[s0, pa])
        return out

    spike_out = {}
    for tag in ("pre2023", "2019_2025"):
        cod = z_vd[f"{tag}_enc_codons"].astype(np.int64)
        aas = z_vd[f"{tag}_enc_aas"].astype(np.int64)
        dmat = z_vd[f"{tag}_dist_mat"].astype(np.float64)
        land = infer_full_gene_sparsej_landscape(
            cod, aas, dmat, z_vd[f"{tag}_f_esm"].astype(np.float32), z_vd[f"{tag}_sigma_esm"].astype(np.float32),
            z_vd[f"{tag}_edge_src"], z_vd[f"{tag}_edge_dst"], z_vd[f"{tag}_edge_rev"], z_vd[f"{tag}_edge_feat"],
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        w_ug, nbrs_g, _ = apply_depth_gate_to_landscape(land)
        L_sp = int(land["L_core"])

        per_stratum: Dict[str, Dict[str, List[float]]] = {"all": {}, "single_nt": {}}
        per_domain: Dict[str, Dict[str, List[float]]] = {}

        for hom, clade in homologs:
            df = pd.DataFrame(meta_vd["dms_tables"][hom])
            sites = df["aa_site"].to_numpy(dtype=int)
            idx0 = sites - 1
            paas = df["parent_aa"].astype(str).to_numpy()
            maas = df["mutant_aa"].astype(str).to_numpy()
            y = df["dms_cell_entry"].to_numpy(dtype=np.float64)
            f_seq = np.array([AA_TO_IDX[ch] for ch in founders_aa[clade]], dtype=np.int64)

            w_loc_raw = land["w_r4_unary"].copy()
            w_loc_gat = w_ug.copy()
            for ii in range(L_sp):
                for jj, Jm in land["nbrs"][ii]:
                    w_loc_raw[ii] += Jm[:, int(f_seq[jj])]
                for jj, Jg in nbrs_g[ii]:
                    w_loc_gat[ii] += Jg[:, int(f_seq[jj])]

            log_om_r3 = np.log(np.clip(land["omega_r3"][idx0], 1e-6, 50.0))
            dw_esm = lookup_2d_delta(land["w_esm"], sites, paas, maas)
            dw_r3 = lookup_2d_delta(land["w_r3"], sites, paas, maas)
            de_r4_raw = lookup_2d_delta(w_loc_raw, sites, paas, maas)
            de_r4_gat = lookup_2d_delta(w_loc_gat, sites, paas, maas)

            preds = {
                "viral_dasm_17M": df["dasm"].to_numpy(dtype=np.float64),
                "ESM2_K4_dw": dw_esm,
                "Rung3_dw": dw_r3,
                "Rung3_log_selection": log_om_r3 + log_phi_cap_np(dw_r3, m_max=m_max),
                "Rung4_SparseJ_Ungated_dE": de_r4_raw,
                "Rung4_SparseJ_Ungated_log_selection": log_om_r3 + log_phi_cap_np(de_r4_raw, m_max=m_max),
                "Rung4_SparseJ_DepthGated_dE": de_r4_gat,
                "Rung4_SparseJ_DepthGated_log_selection": log_om_r3 + log_phi_cap_np(de_r4_gat, m_max=m_max),
            }
            for st in ("all", "single_nt"):
                sm = np.ones(len(df), dtype=bool) if st == "all" else (df["stratum"].to_numpy() == st)
                for pname, arr in preds.items():
                    v = sm & np.isfinite(arr) & np.isfinite(y)
                    r_p = float(pearsonr(arr[v], y[v])[0])
                    per_stratum[st].setdefault(pname, []).append(r_p)

            if "domain" in df.columns:
                for dom in sorted(df["domain"].dropna().unique()):
                    dm = df["domain"].to_numpy() == dom
                    per_domain.setdefault(str(dom), {})
                    for pname, arr in preds.items():
                        v = dm & np.isfinite(arr) & np.isfinite(y)
                        if int(np.sum(v)) >= 20:
                            per_domain[str(dom)].setdefault(pname, []).append(float(pearsonr(arr[v], y[v])[0]))

        spike_out[tag] = {
            "mean_eta_i": float(np.mean(land["eta_i"])),
            "median_eta_i": float(np.median(land["eta_i"])),
            "n_active_undir_edges": int(land["n_active_undir_edges"]),
            "mean_pearson_r_across_4_variants": {
                st: {k: float(np.mean(v)) for k, v in d.items()} for st, d in per_stratum.items()
            },
            "domain_mean_pearson_r": {
                dom: {k: float(np.mean(v)) for k, v in d.items()} for dom, d in per_domain.items()
            },
        }
        print(f"  [Spike {tag}] mean_eta={spike_out[tag]['mean_eta_i']:.3f} | "
              f"all: R3={spike_out[tag]['mean_pearson_r_across_4_variants']['all']['Rung3_log_selection']:.3f}, "
              f"R4_ungated={spike_out[tag]['mean_pearson_r_across_4_variants']['all']['Rung4_SparseJ_Ungated_log_selection']:.3f}, "
              f"R4_gated={spike_out[tag]['mean_pearson_r_across_4_variants']['all']['Rung4_SparseJ_DepthGated_log_selection']:.3f}, "
              f"dasm_17M={spike_out[tag]['mean_pearson_r_across_4_variants']['all']['viral_dasm_17M']:.3f}", flush=True)
    z_vd.close()

    # 4. Consistent Test of eta_i*eta_j Depth Gating on 100 Unseen Mammalian Genes (Shallow & Overall Sister Cherries)
    print("=== 4. 100-Gene Unseen Mammalian Sister Cherries with eta_i*eta_j Depth Gating ===", flush=True)
    b100 = json.loads((ov_dir / "eval_100gene_phylo_baselines.json").read_text())
    r3_by_gid = {g["gene_id"]: g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"] for g in b100["per_gene"]}
    z100 = np.load(m2_dir / "toga_test100_bundle.npz", allow_pickle=False)
    meta100 = b100["per_gene"]
    jobs100 = []
    for g in meta100:
        bidx = int(g["bundle_idx"])
        gid = g["gene_id"]
        p = f"g{bidx:03d}_"
        cod = z100[p + "enc_codons"].astype(np.int64)
        aas = z100[p + "enc_aas"].astype(np.int64)
        dmat = z100[p + "dist_mat"].astype(np.float64)
        land = infer_full_gene_sparsej_landscape(
            cod, aas, dmat, z100[p + "f_esm"].astype(np.float32), z100[p + "sigma_esm"].astype(np.float32),
            z100[p + "edge_src"], z100[p + "edge_dst"], z100[p + "edge_rev"], z100[p + "edge_feat"],
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        _, ch_map, _ = m2_base.neighbor_joining_from_dist(dmat, enc_codons=cod)
        cherries = m2_base.extract_sister_cherries_from_nj(ch_map, cod.shape[1], dmat)
        jobs100.append({
            "bundle_idx": bidx, "gene_id": gid, "enc_codons": cod, "cherries": cherries,
            "land": land, "lam_r3": float(r3_by_gid[gid]["params"]["lambda"]), "m_max": m_max,
            "ext_root": str(ext_root),
        })
    z100.close()

    with mp.Pool(processes=min(10, os.cpu_count() or 8)) as pool:
        res100_g = list(pool.imap_unordered(_test100_gated_worker, jobs100, chunksize=1))

    tot_g = sum(r["hobolth_stone_delta_total_nats"] for r in res100_g)
    sh_g = sum(r["delta_by_stratum"]["shallow"] for r in res100_g)
    md_g = sum(r["delta_by_stratum"]["medium"] for r in res100_g)
    dp_g = sum(r["delta_by_stratum"]["deep"] for r in res100_g)
    n_pos_g = sum(1 for r in res100_g if r["hobolth_stone_delta_total_nats"] > 0.0)
    gated_100_summary = {
        "mean_eta_i_across_100_mammalian_genes": float(np.mean([r["mean_eta"] for r in res100_g])),
        "gated_total_delta_nats": tot_g,
        "gated_n_genes_positive_of_100": n_pos_g,
        "gated_delta_by_stratum": {"shallow": sh_g, "medium": md_g, "deep": dp_g},
    }
    print("  [100-gene Depth-Gated Summary]:", json.dumps(gated_100_summary, indent=2), flush=True)

    payload = {
        "elapsed_sec": round(time.time() - t0, 2),
        "tpk1_foxp3_eq_s9_decomposition": tf_decomp,
        "pinion_rbcL_and_S9_eq_s9_decomposition": pin_decomp,
        "spike_sparsej_ungated_vs_depth_gated": spike_out,
        "mammalian_100gene_depth_gated_control": gated_100_summary,
    }
    out_p = PAPER_DIR / "data" / "eval_chemistry_controls.json"
    dump_strict_json(payload, out_p)
    print(f"SAVED {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
