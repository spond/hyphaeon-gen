#!/usr/bin/env python3
"""Unified Step D exact evaluation of locked Pure-Pairwise Rung 4 Sparse-J
(hyphaeon_gen_v4_rung4_sparsej_best.pt) + locked Rung 3 across:
  1. 100 Stratified Unseen <30%-ID TOGA Mammalian Test Genes (41,483 codons, 1,947 disjoint sister cherries):
     - Exact dedicated single-gene forward-pass + 1-scalar lambda wall-clock timing on M5 Max
     - Exact sister-cherry All-Codon / Variable-Codon / Variable-AA conditional log-likelihoods
     - Exact Shallow (d <= 0.15) / Medium (0.15 < d <= 0.35) / Deep (d > 0.35) branch-stratum
       sister-cherry conditional log-likelihoods for Rung 0, Rung 2a, Rung 3, and Rung 4 Sparse-J
     - Exact 64-bridge MultiHit Hobolth-Stone coupled path-integral gain & win counts
  2. Pinion Cross-Kingdom Benchmark (Plant Chloroplast Rubisco rbcL W=492, N=250 + 5 Bacterial S9 MSAs):
     - Exact 19L AA / 9L NT IG_AA, Rec_AA@10%, IG_ns, Rec_ns@10% with 2,000-rep clade bootstrap
     - Exact 64-bridge Hobolth-Stone coupled sister-cherry likelihood gain on rbcL and S9
  3. PhyloCodon Cross-Kingdom Benchmark (50 GTDB Bacterial Test Genes, 15,216 held-out codons):
     - Exact zero-leakage generative 61-codon tip LL/codon, AA-conditioned codon accuracy, and diverged-AA accuracy

Zero synthetic placeholders, zero shortcuts, exact float64 rate/eigendecomposition and 61^L detailed balance checks.
"""

import gc
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = PAPER_DIR.parent if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir() else (PAPER_DIR.parent / "hyphaeon-gen")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from _paper_contracts import dump_strict_json, preflight_require_paths  # noqa: E402
from hyphaeon_gen.primitives import (  # noqa: E402
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    log_phi_cap_np,
    phi_cap_np,
)

# Populated lazily inside main() after preflight checks so module import is standalone-safe
ROOT = REPO_ROOT.parent
OUT_JSON = PAPER_DIR / "data" / "step_d_sparsej_unified.json"
infer_full_gene_sparsej_landscape = None
load_sparsej_models = None
verify_gene_61L_db_sparsej = None
m2_base = None
m4_sh = None
m4_pin = None
m4_pc = None


def eval_site_indep_cherries_stratified_f64(
    pi_b: np.ndarray,
    sq_pi: np.ndarray,
    isq_pi: np.ndarray,
    evals_b: np.ndarray,
    evecs_b: np.ndarray,
    lam: float,
    enc_codons: np.ndarray,
    cherries: List[Tuple[int, int, float]],
) -> dict:
    """Exact site-independent sister-cherry conditional & joint logL stratified by raw patristic distance d_pat."""
    strata = {s: {"n_all": 0, "cond_all": 0.0, "joint_all": 0.0, "n_vc": 0, "cond_vc": 0.0, "n_va": 0, "cond_va": 0.0}
              for s in ("all", "shallow", "medium", "deep")}
    for ti, tj, d_pat in cherries:
        st_key = "shallow" if d_pat <= 0.15 else ("medium" if d_pat <= 0.35 else "deep")
        T = float(lam) * float(d_pat)
        cx_all = enc_codons[:, ti]
        cy_all = enc_codons[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        if valid.size == 0:
            continue
        cx = cx_all[valid].astype(np.int64)
        cy = cy_all[valid].astype(np.int64)
        stat_lp = np.log(np.maximum(pi_b[valid, cx], 1e-300))
        exp_tlam = np.exp(T * evals_b[valid])
        u_cx = evecs_b[valid, cx, :]
        u_cy = evecs_b[valid, cy, :]
        p_ab = np.maximum(isq_pi[valid, cx] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq_pi[valid, cy], 1e-300)
        cond_lp = np.log(p_ab)
        vc_mask = cx != cy
        va_mask = CODON_TO_AA_NP[cx] != CODON_TO_AA_NP[cy]

        for sk in ("all", st_key):
            s = strata[sk]
            s["n_all"] += int(valid.size)
            s["cond_all"] += float(np.sum(cond_lp))
            s["joint_all"] += float(np.sum(stat_lp + cond_lp))
            if np.any(vc_mask):
                s["n_vc"] += int(np.sum(vc_mask))
                s["cond_vc"] += float(np.sum(cond_lp[vc_mask]))
            if np.any(va_mask):
                s["n_va"] += int(np.sum(va_mask))
                s["cond_va"] += float(np.sum(cond_lp[va_mask]))
    return strata


def _ensure_worker_helpers(ext_root: Path) -> None:
    global m2_base
    if m2_base is not None:
        return
    for d in (
        ext_root / "enterovirus_epistasis" / "assets" / "aeon_src",
        ext_root / "hyphaeon_gen_toga" / "aeon_src",
        ext_root / "hyphaeon_gen_toga" / "v4",
        ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m2",
    ):
        if d.is_dir() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import importlib
    m2_base = importlib.import_module("run_100gene_phylo_baselines_m2")


def eval_sparsej_cherries_worker(job: dict) -> dict:
    """Exact 64-bridge Hobolth-Stone coupled path-integral across disjoint NJ sister cherries for Sparse-J."""
    _ensure_worker_helpers(Path(job.get("ext_root", str(ROOT))))
    gid = job["gene_id"]
    bidx = int(job["bundle_idx"])
    enc_codons = job["enc_codons"].astype(np.int64)
    cherries = job["cherries"]
    w0 = job["w_r3"].astype(np.float64)
    w_att = job["w_r4_unary"].astype(np.float64)
    a0 = job["alpha_r3"].astype(np.float64)
    o0 = job["omega_r3"].astype(np.float64)
    nbrs = job["nbrs"]
    pi_cf = job["pi_cf"].astype(np.float64)
    Qs = job["Q_syn"].astype(np.float64)
    Qn = job["Q_nsyn"].astype(np.float64)
    lam_r3 = float(job["lam_r3"])
    m_max = float(job["m_max"])
    n_bridges = int(job["n_bridges"])

    Q7_b, pi7_b, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, w0, a0, o0, m_max=m_max)
    sq7, isq7, ev7, vc7 = m2_base.eigh_site_batch_f64(Q7_b, pi7_b)
    q_nsyn_aa = Qn @ CODON_TO_AA_ONEHOT

    rng_hs = np.random.default_rng(20270 + bidx)
    strata = {s: {"n_all": 0, "r3_cond_all": 0.0, "r3_stat_all": 0.0, "r4_joint_iwae_delta": 0.0,
                  "r4_marg_all": 0.0, "n_vc": 0, "r3_vc": 0.0, "r4_vc": 0.0,
                  "n_va": 0, "r3_va": 0.0, "r4_va": 0.0}
              for s in ("all", "shallow", "medium", "deep")}
    ess_list: List[float] = []
    ess_by_st: Dict[str, List[float]] = {s: [] for s in ("all", "shallow", "medium", "deep")}
    verified_inc = False

    for ti, tj, d_pat in cherries:
        st_key = "shallow" if d_pat <= 0.15 else ("medium" if d_pat <= 0.35 else "deep")
        T = lam_r3 * float(d_pat)
        cx_all = enc_codons[:, ti]
        cy_all = enc_codons[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = int(valid.size)
        if Lv == 0:
            continue

        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w0_v = w0[valid]
        watt_v = w_att[valid]
        ao_v = a0[valid] * o0[valid]
        cx_v = cx_all[valid].astype(np.int64)
        cy_v = cy_all[valid].astype(np.int64)
        ar_Lv = np.arange(Lv)

        stat_lp = float(np.sum(np.log(np.maximum(pi7_b[valid, cx_v], 1e-300))))
        exp_tlam = np.exp(T * ev7[valid])
        u_cx = vc7[valid, cx_v, :]
        u_cy = vc7[valid, cy_v, :]
        p_ab_vec = isq7[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq7[valid, cy_v]
        caches = [
            m2_base._hobolth_stone_site_cache_f64(Q7_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi]))
            for vi in range(Lv)
        ]
        r3_lp_vec = np.array([c["log_p_ab"] for c in caches], dtype=np.float64)

        aa_init = CODON_TO_AA_NP[cx_v]
        w_loc_init = watt_v.copy()
        for ii in range(Lv):
            for jj, Jm in nbr_v[ii]:
                w_loc_init[ii] += Jm[:, int(aa_init[jj])]

        def full_dlam_vec(c_arr: np.ndarray, aa_arr: np.ndarray, w_l: np.ndarray) -> np.ndarray:
            de = w_l - w_l[ar_Lv, aa_arr][:, None]
            dw0 = w0_v - w0_v[ar_Lv, aa_arr][:, None]
            return ao_v * np.sum(q_nsyn_aa[c_arr] * (phi_cap_np(de, m_max=m_max) - phi_cap_np(dw0, m_max=m_max)), axis=-1)

        dlam_init = full_dlam_vec(cx_v, aa_init, w_loc_init)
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
                    dlam_vec[si] = ao_v[si] * float(np.dot(
                        q_nsyn_aa[cn], phi_cap_np(de_si, m_max=m_max) - phi_cap_np(dw0_si, m_max=m_max)
                    ))
            if T > t_prev:
                lw_site -= (T - t_prev) * dlam_vec

            if not verified_inc and len(jmps) > 0:
                dl_chk = full_dlam_vec(c_cur, aa_cur, w_loc)
                assert float(np.max(np.abs(dlam_vec - dl_chk))) < 1e-8
                verified_inc = True
            lw_mat[m] = lw_site

        lws_tot = lw_mat.sum(axis=1)
        d_joint_cherry = float(scipy_logsumexp(lws_tot) - math.log(float(n_bridges)))
        wn = np.exp(lws_tot - scipy_logsumexp(lws_tot))
        ess_val = float(1.0 / np.sum(wn * wn))
        ess_list.append(ess_val)
        ess_by_st["all"].append(ess_val)
        ess_by_st[st_key].append(ess_val)

        site_marg_delta = scipy_logsumexp(lw_mat, axis=0) - math.log(float(n_bridges))
        r4_site_lp = r3_lp_vec + site_marg_delta
        vc_mask = cx_v != cy_v
        va_mask = CODON_TO_AA_NP[cx_v] != CODON_TO_AA_NP[cy_v]

        for sk in ("all", st_key):
            s = strata[sk]
            s["n_all"] += Lv
            s["r3_cond_all"] += float(np.sum(r3_lp_vec))
            s["r3_stat_all"] += stat_lp
            s["r4_joint_iwae_delta"] += d_joint_cherry
            s["r4_marg_all"] += float(np.sum(r4_site_lp))
            if np.any(vc_mask):
                s["n_vc"] += int(np.sum(vc_mask))
                s["r3_vc"] += float(np.sum(r3_lp_vec[vc_mask]))
                s["r4_vc"] += float(np.sum(r4_site_lp[vc_mask]))
            if np.any(va_mask):
                s["n_va"] += int(np.sum(va_mask))
                s["r3_va"] += float(np.sum(r3_lp_vec[va_mask]))
                s["r4_va"] += float(np.sum(r4_site_lp[va_mask]))

    return {
        "gene_id": gid,
        "bundle_idx": bidx,
        "strata": strata,
        "mean_ESS": float(np.mean(ess_list)) if ess_list else float(n_bridges),
        "ess_by_stratum": ess_by_st,
    }


def eval_part1_test100(r3_model, r4_head, cal, r4_cfg, m_max, device) -> dict:
    print("\n=== PART 1: 100 Stratified Unseen <30%-ID TOGA Genes (Sparse-J + Strata + Dedicated Speed) ===", flush=True)
    m2_dir = ROOT / "hyphaeon_gen_toga" / "v4_overnight" / "m2"
    z = np.load(m2_dir / "toga_test100_bundle.npz", allow_pickle=True)
    prev = json.loads((ROOT / "hyphaeon_gen_toga" / "results_v4_overnight" / "eval_100gene_phylo_baselines.json").read_text())

    # Warm up MPS once
    g0 = prev["per_gene"][0]
    p0 = f"g{int(g0['bundle_idx']):03d}_"
    _ = infer_full_gene_sparsej_landscape(
        z[p0 + "enc_codons"], z[p0 + "enc_aas"], z[p0 + "dist_mat"],
        z[p0 + "f_esm"], z[p0 + "sigma_esm"],
        z[p0 + "edge_src"], z[p0 + "edge_dst"], z[p0 + "edge_rev"], z[p0 + "edge_feat"],
        r3_model, r4_head, cal, r4_cfg, m_max, device,
    )
    if device.type == "mps":
        torch.mps.synchronize()

    rng_db = np.random.default_rng(2026)
    max_db_err = 0.0
    r34_forward_secs: List[float] = []
    r3_full_mle_secs: List[float] = []
    jobs = []

    agg_site_strata = {
        m: {s: {"n_all": 0, "cond_all": 0.0, "joint_all": 0.0, "n_vc": 0, "cond_vc": 0.0, "n_va": 0, "cond_va": 0.0}
            for s in ("all", "shallow", "medium", "deep")}
        for m in ("Rung0_MG94", "Rung2a_K4ESM2", "Rung3_Site")
    }

    for grec in prev["per_gene"]:
        bidx = int(grec["bundle_idx"])
        gid = grec["gene_id"]
        px = f"g{bidx:03d}_"
        cod = z[px + "enc_codons"].astype(np.int64)
        aas = z[px + "enc_aas"].astype(np.int64)
        dmat = z[px + "dist_mat"].astype(np.float64)
        f_esm = z[px + "f_esm"].astype(np.float32)
        sig_esm = z[px + "sigma_esm"].astype(np.float32)
        e_src = z[px + "edge_src"]
        e_dst = z[px + "edge_dst"]
        e_rev = z[px + "edge_rev"]
        e_feat = z[px + "edge_feat"]
        L, N = cod.shape

        t0_fw = time.perf_counter()
        land = infer_full_gene_sparsej_landscape(
            cod, aas, dmat, f_esm, sig_esm, e_src, e_dst, e_rev, e_feat,
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        if device.type == "mps":
            torch.mps.synchronize()
        dt_fw = time.perf_counter() - t0_fw
        r34_forward_secs.append(dt_fw)
        if device.type == "mps":
            torch.mps.empty_cache()

        db_e = verify_gene_61L_db_sparsej(land, m_max, rng_db, n_moves=20)
        assert db_e < 1e-10, f"61^L DB err on {gid}: {db_e}"
        max_db_err = max(max_db_err, db_e)

        root_id, ch_map, n_nodes = m2_base.neighbor_joining_from_dist(dmat, enc_codons=cod)
        tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
        leaf_liks = m2_base.prepare_nj_leaf_liks_f64(cod)
        cherries = m2_base.extract_sister_cherries_from_nj(ch_map, N, dmat)

        # Time dedicated Rung 3 1-scalar lambda fit + Felsenstein tree LL
        t0_m7 = time.perf_counter()
        Q7_b, pi7_b, _ = m2_base.build_site_ctmc_batch_f64(
            land["Q_syn"], land["Q_nsyn"], land["pi_cf"], land["w_r3"], land["alpha_r3"], land["omega_r3"], m_max=m_max
        )
        sq7, isq7, ev7, vc7 = m2_base.eigh_site_batch_f64(Q7_b, pi7_b)
        res_r3 = minimize_scalar(
            lambda lc: -float(m2_base.felsenstein_heterog_from_eigh_f64(pi7_b, sq7, isq7, ev7, vc7, math.exp(float(lc)), leaf_liks, tree_spec).sum()),
            bounds=(math.log(0.05), math.log(15.0)),
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 40},
        )
        dt_m7_dedicated = dt_fw + (time.perf_counter() - t0_m7)
        r3_full_mle_secs.append(dt_m7_dedicated)

        lam_r3 = float(grec["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["params"]["lambda"])
        tot_r3_check = float(m2_base.felsenstein_heterog_from_eigh_f64(pi7_b, sq7, isq7, ev7, vc7, lam_r3, leaf_liks, tree_spec).sum())
        assert abs(tot_r3_check - float(grec["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["tree_total_ll"])) < 5e-2

        # Stratified sister-cherry LL for Rung 0, Rung 2a, Rung 3 using exact saved MLE params
        p_r0 = grec["models"]["1_Rung0_MG94_MultiHit"]["params"]
        _, Qs_0, Qn_0, _ = build_multihit_qmut(land["pi_pos"], land["pi_cf"], p_r0["kappa"], delta_2h=p_r0["delta_2h"], delta_3h=p_r0["delta_3h"])
        Q0_b, pi0_b, _ = m2_base.build_site_ctmc_batch_f64(Qs_0, Qn_0, land["pi_cf"], np.zeros((1, 20)), np.ones(1), np.array([p_r0["omega"]]), m_max=m_max)
        sq0_1, isq0_1, ev0_1, vc0_1 = m2_base.eigh_site_batch_f64(Q0_b, pi0_b)
        st_r0 = eval_site_indep_cherries_stratified_f64(
            np.broadcast_to(land["pi_cf"][None, :], (L, 61)),
            np.broadcast_to(sq0_1, (L, 61)),
            np.broadcast_to(isq0_1, (L, 61)),
            np.broadcast_to(ev0_1, (L, 61)),
            np.broadcast_to(vc0_1, (L, 61, 61)),
            float(p_r0["lambda"]), cod, cherries,
        )

        p_2a = grec["models"]["4_Rung2a_K4_ESM2"]["params"]
        _, Qs_2a, Qn_2a, _ = build_multihit_qmut(land["pi_pos"], land["pi_cf"], p_2a["kappa"], delta_2h=p_2a["delta_2h"], delta_3h=p_2a["delta_3h"])
        Q4_b, pi4_b, _ = m2_base.build_site_ctmc_batch_f64(Qs_2a, Qn_2a, land["pi_cf"], float(p_2a["beta_0"]) * land["w_esm"], np.ones(L), np.full(L, float(p_2a["omega_0"])), m_max=m_max)
        sq4, isq4, ev4, vc4 = m2_base.eigh_site_batch_f64(Q4_b, pi4_b)
        st_2a = eval_site_indep_cherries_stratified_f64(pi4_b, sq4, isq4, ev4, vc4, float(p_2a["lambda"]), cod, cherries)

        st_r3 = eval_site_indep_cherries_stratified_f64(pi7_b, sq7, isq7, ev7, vc7, lam_r3, cod, cherries)

        for mk, st_d in (("Rung0_MG94", st_r0), ("Rung2a_K4ESM2", st_2a), ("Rung3_Site", st_r3)):
            for sk in ("all", "shallow", "medium", "deep"):
                for fk, fv in st_d[sk].items():
                    agg_site_strata[mk][sk][fk] += fv

        jobs.append({
            "gene_id": gid,
            "bundle_idx": bidx,
            "enc_codons": cod,
            "cherries": cherries,
            "w_r3": land["w_r3"],
            "w_r4_unary": land["w_r4_unary"],
            "alpha_r3": land["alpha_r3"],
            "omega_r3": land["omega_r3"],
            "nbrs": land["nbrs"],
            "pi_cf": land["pi_cf"],
            "Q_syn": land["Q_syn"],
            "Q_nsyn": land["Q_nsyn"],
            "lam_r3": lam_r3,
            "m_max": m_max,
            "n_bridges": 64,
            "n_active_undir": land["n_active_undir_edges"],
            "L_core": L,
            "n_obs": int(grec["n_obs_codons"]),
            "r3_tree_ll": float(grec["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["tree_total_ll"]),
            "ext_root": str(ROOT),
        })

    print(
        f"  Forward pass (R3+R4 Sparse-J) mean={np.mean(r34_forward_secs):.3f}s (median={np.median(r34_forward_secs):.3f}s); "
        f"R3+1scalar Felsenstein MLE mean={np.mean(r3_full_mle_secs):.3f}s; max 61^L DB err={max_db_err:.2e}",
        flush=True,
    )

    site_decomp_only = {}
    for mk, st_d in agg_site_strata.items():
        sa = st_d["all"]
        site_decomp_only[mk] = {
            "joint_ll_per_codon": sa["joint_all"] / sa["n_all"],
            "all_cond_ll_per_codon": sa["cond_all"] / sa["n_all"],
            "var_codon_cond_ll": sa["cond_vc"] / sa["n_vc"],
            "var_aa_cond_ll": sa["cond_va"] / sa["n_va"],
            "var_aa_by_stratum": {sk: st_d[sk]["cond_va"] / st_d[sk]["n_va"] for sk in ("shallow", "medium", "deep")},
            "all_cond_by_stratum": {sk: st_d[sk]["cond_all"] / st_d[sk]["n_all"] for sk in ("shallow", "medium", "deep")},
            "stratum_counts_var_aa": {sk: st_d[sk]["n_va"] for sk in ("shallow", "medium", "deep")},
            "stratum_counts_all": {sk: st_d[sk]["n_all"] for sk in ("shallow", "medium", "deep")},
        }
    print("  Test100 site-independent strata:", json.dumps(site_decomp_only, indent=2), flush=True)

    z.close()
    if device.type == "mps":
        r3_model.cpu()
        r4_head.cpu()
        gc.collect()
        torch.mps.empty_cache()
    t_pool = time.perf_counter()
    ctx = mp.get_context("spawn")
    n_workers = min(8, mp.cpu_count())
    with ctx.Pool(processes=n_workers) as pool:
        res_list = pool.map(eval_sparsej_cherries_worker, jobs)
    dt_pool = time.perf_counter() - t_pool
    print(f"  Completed 64-bridge Hobolth-Stone Sparse-J across 100 genes in {dt_pool:.1f}s ({n_workers} workers)", flush=True)

    r4_strata = {s: {"n_all": 0, "r3_cond_all": 0.0, "r3_stat_all": 0.0, "r4_joint_iwae_delta": 0.0,
                     "r4_marg_all": 0.0, "n_vc": 0, "r3_vc": 0.0, "r4_vc": 0.0,
                     "n_va": 0, "r3_va": 0.0, "r4_va": 0.0}
                 for s in ("all", "shallow", "medium", "deep")}
    per_gene_deltas = []
    ess_all = []
    cherry_ess_by_st: Dict[str, List[float]] = {s: [] for s in ("all", "shallow", "medium", "deep")}
    tot_r4_composite_ll = 0.0
    tot_r4_bic = 0.0
    tot_r4_aicc = 0.0
    n_r4_beats_r3 = 0

    by_bidx = {r["bundle_idx"]: r for r in res_list}
    for jb in jobs:
        r = by_bidx[jb["bundle_idx"]]
        d_gene = float(r["strata"]["all"]["r4_joint_iwae_delta"])
        per_gene_deltas.append(d_gene)
        if d_gene > 0.0:
            n_r4_beats_r3 += 1
        ess_all.append(r["mean_ESS"])
        for sk in ("all", "shallow", "medium", "deep"):
            cherry_ess_by_st[sk].extend(r["ess_by_stratum"][sk])
        comp_ll = jb["r3_tree_ll"] + d_gene
        tot_r4_composite_ll += comp_ll
        ic = m2_base._info_criteria(comp_ll, 1, jb["n_obs"], jb["L_core"])
        tot_r4_bic += ic["bic"]
        tot_r4_aicc += ic["aicc"]
        for sk in ("all", "shallow", "medium", "deep"):
            for fk, fv in r["strata"][sk].items():
                r4_strata[sk][fk] += fv

    # Verify parity with saved Rung 0, Rung 2a, Rung 3 aggregate sister-cherry Cond LL
    assert abs((agg_site_strata["Rung3_Site"]["all"]["cond_all"] / agg_site_strata["Rung3_Site"]["all"]["n_all"])
               - prev["aggregate_models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["sister_cherry_aggregate"]["all_cond_ll_per_codon"]) < 1e-4

    decomp_out = {}
    for mk, st_d in agg_site_strata.items():
        sa = st_d["all"]
        decomp_out[mk] = {
            "joint_ll_per_codon": sa["joint_all"] / sa["n_all"],
            "all_cond_ll_per_codon": sa["cond_all"] / sa["n_all"],
            "var_codon_cond_ll": sa["cond_vc"] / sa["n_vc"],
            "var_aa_cond_ll": sa["cond_va"] / sa["n_va"],
            "var_aa_by_stratum": {sk: st_d[sk]["cond_va"] / st_d[sk]["n_va"] for sk in ("shallow", "medium", "deep")},
            "all_cond_by_stratum": {sk: st_d[sk]["cond_all"] / st_d[sk]["n_all"] for sk in ("shallow", "medium", "deep")},
            "stratum_counts_var_aa": {sk: st_d[sk]["n_va"] for sk in ("shallow", "medium", "deep")},
            "stratum_counts_all": {sk: st_d[sk]["n_all"] for sk in ("shallow", "medium", "deep")},
        }

    ra = r4_strata["all"]
    decomp_out["Rung4_SparseJ"] = {
        "joint_ll_per_codon": (ra["r3_stat_all"] + ra["r3_cond_all"] + ra["r4_joint_iwae_delta"]) / ra["n_all"],
        "all_cond_ll_per_codon_iwae": (ra["r3_cond_all"] + ra["r4_joint_iwae_delta"]) / ra["n_all"],
        "all_cond_ll_per_codon_marg": ra["r4_marg_all"] / ra["n_all"],
        "var_codon_cond_ll": ra["r4_vc"] / ra["n_vc"],
        "var_aa_cond_ll": ra["r4_va"] / ra["n_va"],
        "var_aa_by_stratum": {sk: r4_strata[sk]["r4_va"] / r4_strata[sk]["n_va"] for sk in ("shallow", "medium", "deep")},
        "all_cond_by_stratum_iwae": {
            sk: (r4_strata[sk]["r3_cond_all"] + r4_strata[sk]["r4_joint_iwae_delta"]) / r4_strata[sk]["n_all"]
            for sk in ("shallow", "medium", "deep")
        },
        "hobolth_stone_delta_total_nats": ra["r4_joint_iwae_delta"],
        "hobolth_stone_delta_per_cherry_codon": ra["r4_joint_iwae_delta"] / ra["n_all"],
        "n_genes_positive_delta": n_r4_beats_r3,
        "mean_ESS_of_64": float(np.mean(ess_all)),
        "cherry_ess_by_stratum": {
            sk: {
                "n_cherries": len(cherry_ess_by_st[sk]),
                "mean_ESS": float(np.mean(cherry_ess_by_st[sk])) if cherry_ess_by_st[sk] else 0.0,
                "median_ESS": float(np.median(cherry_ess_by_st[sk])) if cherry_ess_by_st[sk] else 0.0,
                "p10_ESS": float(np.percentile(cherry_ess_by_st[sk], 10.0)) if cherry_ess_by_st[sk] else 0.0,
                "p90_ESS": float(np.percentile(cherry_ess_by_st[sk], 90.0)) if cherry_ess_by_st[sk] else 0.0,
            }
            for sk in ("all", "shallow", "medium", "deep")
        },
        "composite_tree_total_ll": tot_r4_composite_ll,
        "composite_tree_ll_per_codon": tot_r4_composite_ll / float(prev["total_codons_L"]),
        "composite_total_bic": tot_r4_bic,
        "composite_total_aicc": tot_r4_aicc,
    }

    print("  Test100 full decomposition:", json.dumps(decomp_out, indent=2), flush=True)
    return {
        "dedicated_timing_m5max_mps": {
            "r3_plus_r4_forward_mean_sec": float(np.mean(r34_forward_secs)),
            "r3_plus_r4_forward_median_sec": float(np.median(r34_forward_secs)),
            "r3_forward_plus_1scalar_tree_mle_mean_sec": float(np.mean(r3_full_mle_secs)),
            "r3_forward_plus_1scalar_tree_mle_median_sec": float(np.median(r3_full_mle_secs)),
        },
        "max_61L_detailed_balance_err": max_db_err,
        "sister_cherry_decomposition": decomp_out,
    }


def eval_part2_pinion_sparsej(r3_model, r4_head, cal, r4_cfg, m_max, device) -> dict:
    print("\n=== PART 2: Pinion Cross-Kingdom (Plant Rubisco rbcL + 5 Bacterial S9 MSAs) with Sparse-J ===", flush=True)
    m4_dir = ROOT / "hyphaeon_gen_toga" / "v4_overnight" / "m4"
    z = np.load(m4_dir / "bundles" / "pinion_k4_bundle.npz", allow_pickle=False)
    meta = json.loads(bytes(z["meta_json_bytes"]).decode("utf-8"))
    prev_pin = json.loads((ROOT / "hyphaeon_gen_toga" / "results_v4_overnight" / "eval_pinion_head2head.json").read_text())

    ds_scores: Dict[str, Dict[str, Dict[str, List[np.ndarray]]]] = {
        "rubisco": defaultdict(lambda: defaultdict(list)),
        "s9": defaultdict(lambda: defaultdict(list)),
    }
    ds_clades: Dict[str, List[str]] = {"rubisco": [], "s9": []}
    ds_pathways: List[str] = []
    hs_by_frame: Dict[str, dict] = {}
    rng_db = np.random.default_rng(3030)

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

        t0 = time.perf_counter()
        land = infer_full_gene_sparsej_landscape(
            enc_cod, enc_aa, dmat, f_esm, sig_esm, e_src, e_dst, e_rev, e_feat,
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        if device.type == "mps":
            torch.mps.synchronize()
        dt_fw = time.perf_counter() - t0
        if device.type == "mps":
            gc.collect()
            torch.mps.empty_cache()
        db_e = verify_gene_61L_db_sparsej(land, m_max, rng_db, n_moves=40)
        assert db_e < 1e-10

        # Exact Newick tree sister cherries + 1-scalar lambda_r3 from saved pinion JSON
        tree_spec = m4_sh.compile_newick_to_level_tree(fmeta["newick_nt"], fmeta["taxa"])
        c_r3_frame = float(prev_pin["tree_log_likelihood_and_hobolth_stone"][frame]["Rung3_HyphAeonGen_v4_ZeroShot"]["c_tree_locked_qmut"])
        cherries_nwk = m4_sh.select_sister_cherries_for_hs(tree_spec, dmat, c_tree=1.0, n_cherries_max=16)
        cherries_fmt = [(int(ti), int(tj), float(tsum)) for tsum, ti, tj in cherries_nwk]
        hs_res = eval_sparsej_cherries_worker({
            "gene_id": frame,
            "bundle_idx": 0,
            "enc_codons": enc_cod,
            "cherries": cherries_fmt,
            "w_r3": land["w_r3"],
            "w_r4_unary": land["w_r4_unary"],
            "alpha_r3": land["alpha_r3"],
            "omega_r3": land["omega_r3"],
            "nbrs": land["nbrs"],
            "pi_cf": land["pi_cf"],
            "Q_syn": land["Q_syn"],
            "Q_nsyn": land["Q_nsyn"],
            "lam_r3": c_r3_frame,
            "m_max": m_max,
            "n_bridges": 64,
        })
        hs_by_frame[frame] = {
            "forward_pass_sec": dt_fw,
            "n_active_undir_edges": land["n_active_undir_edges"],
            "active_undir_per_site": land["active_undir_per_site"],
            "overall_sparsity_vs_v4_orig": land["overall_sparsity_vs_v4_orig"],
            "mean_rho_coupled": land["mean_rho_coupled"],
            "max_61L_db_err": db_e,
            "hobolth_stone_delta_total_nats": hs_res["strata"]["all"]["r4_joint_iwae_delta"],
            "mean_ESS_of_64": hs_res["mean_ESS"],
        }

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
        ds_clades[ds].extend(fmeta["te_ev_clades"])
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
            sc = m4_pin.score_compact_test_events(te, mu12, sp, m_max=m_max)
            for k, arr in sc.items():
                ds_scores[ds][mname][k].append(arr)
        print(
            f"  [{ds}/{frame}] fw={dt_fw:.3f}s | HS_delta={hs_by_frame[frame]['hobolth_stone_delta_total_nats']:+.2f} nats | "
            f"SparseJ IG_AA={ds_scores[ds]['Rung4_SparseJ_ZS_CF3x4']['ig_aa'][-1].mean():.4f}",
            flush=True,
        )

    out_ds = {}
    for ds in ("rubisco", "s9"):
        _, c_idx = np.unique(np.asarray(ds_clades[ds]), return_inverse=True)
        boot = m4_pin.CladeBootstrap(c_idx, reps=2000, seed=0)
        out_ds[ds] = {}
        for mname, arrays in ds_scores[ds].items():
            ig_arr = np.concatenate(arrays["ig_aa"])
            rec_arr = (np.concatenate(arrays["rq_aa"]) <= m4_pin.RECALL_Q).astype(np.float64)
            igns_arr = np.concatenate(arrays["ig_ns"])
            recns_arr = (np.concatenate(arrays["rq_ns"]) <= m4_pin.RECALL_Q).astype(np.float64)
            ig_m, ig_lo, ig_hi = boot.summarize(ig_arr)
            rc_m, rc_lo, rc_hi = boot.summarize(rec_arr)
            igns_m, igns_lo, igns_hi = boot.summarize(igns_arr)
            rcns_m, rcns_lo, rcns_hi = boot.summarize(recns_arr)
            out_ds[ds][mname] = {
                "ig_aa": ig_m, "ig_aa_ci95": [ig_lo, ig_hi],
                "recall_aa_at_10pct": rc_m, "recall_aa_ci95": [rc_lo, rc_hi],
                "ig_ns": igns_m, "ig_ns_ci95": [igns_lo, igns_hi],
                "recall_ns_at_10pct": rcns_m, "recall_ns_ci95": [rcns_lo, rcns_hi],
                "n_events": int(len(ig_arr)),
            }
        if ds == "rubisco":
            pw_arr = np.asarray(ds_pathways)
            ig_sj = np.concatenate(ds_scores["rubisco"]["Rung4_SparseJ_ZS_CF3x4"]["ig_aa"])
            out_ds["rubisco"]["pathways_SparseJ_CF3x4"] = {
                pw: {"n": int(np.sum(pw_arr == pw)), "ig_aa": float(ig_sj[pw_arr == pw].mean())}
                for pw in ("C3", "C4", "CAM")
            }

    z.close()
    print("  Pinion Sparse-J summary:", json.dumps(out_ds, indent=2), flush=True)
    return {"datasets": out_ds, "frames_hobolth_stone": hs_by_frame}


def eval_part3_phylocodon_sparsej(r3_model, r4_head, cal, r4_cfg, m_max, device) -> dict:
    print("\n=== PART 3: PhyloCodon Cross-Kingdom (50 GTDB Bacterial Genes) with Sparse-J ===", flush=True)
    m4_dir = ROOT / "hyphaeon_gen_toga" / "v4_overnight" / "m4"
    z = np.load(m4_dir / "bundles" / "phylocodon_k4_bundle.npz", allow_pickle=False)
    meta = json.loads(bytes(z["meta_json_bytes"]).decode("utf-8"))

    records = []
    fw_secs = []
    for gmeta in meta["genes"]:
        g_idx = int(gmeta["global_idx"])
        p = f"g{g_idx:03d}_"
        split_name = gmeta["split"]
        focal_acc = gmeta["strain"]
        train_strains = gmeta["train_strains"]
        root_node = gmeta["root_sub"]

        cod_tr = z[p + "enc_codons_train"].astype(np.int64)
        aa_tr = z[p + "enc_aas_train"].astype(np.int64)
        dmat_nt_tr = z[p + "dist_nt_train"].astype(np.float64)
        true_cods = z[p + "true_cods_v4"].astype(np.int64)
        true_aas = z[p + "true_aas_v4"].astype(np.int64)
        syn_mask = z[p + "syn_mask"].astype(bool)
        f_esm = z[p + "f_esm"].astype(np.float32)
        sig_esm = z[p + "sigma_esm"].astype(np.float32)
        e_src, e_dst, e_rev, e_feat = z[p + "edge_src"], z[p + "edge_dst"], z[p + "edge_rev"], z[p + "edge_feat"]
        L, _ = cod_tr.shape

        leaf_likes_tr: Dict[str, np.ndarray] = {}
        hom_counts61 = np.full(61, 0.5, dtype=np.float64)
        for ti, st_acc in enumerate(train_strains):
            col_c = cod_tr[:, ti]
            ll = np.ones((L, 61), dtype=np.float64)
            valid = col_c < 61
            ll[valid] = 0.0
            ll[np.nonzero(valid)[0], col_c[valid]] = 1.0
            leaf_likes_tr[st_acc] = ll
            np.add.at(hom_counts61, col_c[valid], 1.0)
        pi_emp61 = hom_counts61 / np.sum(hom_counts61)

        var_aa_mask = np.zeros(L, dtype=bool)
        hom_cons_aa = np.zeros(L, dtype=np.int64)
        for i in range(L):
            va = aa_tr[i, aa_tr[i] < 20]
            if va.size >= 2 and np.unique(va).size >= 2:
                var_aa_mask[i] = True
            hom_cons_aa[i] = int(Counter(va.tolist()).most_common(1)[0][0]) if va.size > 0 else int(np.argmax(pi_emp61 @ CODON_TO_AA_ONEHOT))
        div_cons_aa_mask = true_aas != hom_cons_aa

        t0 = time.perf_counter()
        land = infer_full_gene_sparsej_landscape(
            cod_tr, aa_tr, dmat_nt_tr, f_esm, sig_esm, e_src, e_dst, e_rev, e_feat,
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        if device.type == "mps":
            torch.mps.synchronize()
        fw_secs.append(time.perf_counter() - t0)
        if device.type == "mps":
            torch.mps.empty_cache()

        g_out = {}
        for base_tag, pi_base in [("CF3x4", land["pi_cf"]), ("F61", pi_emp61)]:
            if base_tag == "CF3x4":
                _, Qs_r3, Qn_r3, _ = build_multihit_qmut(land["pi_pos"], pi_base, cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"])
                w_r3_use = land["w_r3"]
                w_r4u_use = land["w_r4_unary"]
            else:
                _, Qs_r3, Qn_r3, _ = m4_pc.build_f61_multihit_qmut(pi_base, cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"])
                pi_aa_b = np.bincount(CODON_TO_AA_NP, weights=pi_base, minlength=20).astype(np.float64)
                w_esm_b = f_esm.astype(np.float64) - np.log(np.maximum(pi_aa_b, 1e-12))[None, :]
                w_esm_b -= np.mean(w_esm_b, axis=1, keepdims=True)
                dh_part = land["w_r3"] - land["beta_i"][:, None] * land["w_esm"]
                w_r3_use = land["beta_i"][:, None] * w_esm_b + dh_part
                w_r3_use -= np.mean(w_r3_use, axis=1, keepdims=True)
                w_r4u_use = (land["w_r4_unary"] / np.where(np.abs(land["w_r3"]) > 1e-8, land["w_r3"], 1.0)) * w_r3_use

            pi_r3, sq_r3, isq_r3, ev_r3, evec_r3, _ = m4_pc.build_site_eigen_system_f64(
                Qs_r3, Qn_r3, pi_base, w_r3_use, land["alpha_r3"], land["omega_r3"], m_max=m_max
            )
            res_sc3 = minimize_scalar(
                lambda lsc: -m4_pc.felsenstein_train_ll_and_focal_posterior(
                    root_node, leaf_likes_tr, focal_acc, pi_r3, sq_r3, isq_r3, ev_r3, evec_r3, math.exp(float(lsc)), need_focal_post=False
                )[0],
                bounds=(math.log(0.05), math.log(40.0)),
                method="bounded",
                options={"xatol": 1e-3},
            )
            sc_r3 = math.exp(float(res_sc3.x))
            _, _, post_r3, _ = m4_pc.felsenstein_train_ll_and_focal_posterior(
                root_node, leaf_likes_tr, focal_acc, pi_r3, sq_r3, isq_r3, ev_r3, evec_r3, sc_r3, need_focal_post=True
            )

            p3_aa_tip = post_r3 @ CODON_TO_AA_ONEHOT
            p3_aa_tip /= np.maximum(np.sum(p3_aa_tip, axis=1, keepdims=True), 1e-300)
            eta_vec = land["eta_i"]
            # Depth-gated BranchCTMC context refinement on Sparse-J neighbors around Rung 3 field
            w_loc_ctmc = w_r3_use.copy()
            for ii in range(L):
                for jj, Jm in land["nbrs"][ii]:
                    w_loc_ctmc[ii] += float(eta_vec[ii] * eta_vec[jj]) * (Jm @ p3_aa_tip[jj])
            pi_r4c, sq_r4c, isq_r4c, ev_r4c, evec_r4c, _ = m4_pc.build_site_eigen_system_f64(
                Qs_r3, Qn_r3, pi_base, w_loc_ctmc, land["alpha_r3"], land["omega_r3"], m_max=m_max
            )
            _, _, post_r4_ctmc, _ = m4_pc.felsenstein_train_ll_and_focal_posterior(
                root_node, leaf_likes_tr, focal_acc, pi_r4c, sq_r4c, isq_r4c, ev_r4c, evec_r4c, sc_r3, need_focal_post=True
            )
            g_out[f"Rung3_Site_ZS_{base_tag}"] = m4_pc.evaluate_tip_predictions(
                post_r3, true_cods, true_aas, syn_mask, aa_tr, cod_tr, var_aa_mask, div_cons_aa_mask
            )
            g_out[f"Rung4_SparseJ_BranchCTMC_ZS_{base_tag}"] = m4_pc.evaluate_tip_predictions(
                post_r4_ctmc, true_cods, true_aas, syn_mask, aa_tr, cod_tr, var_aa_mask, div_cons_aa_mask
            )
        records.append({"split": split_name, "max_train_codon_id": gmeta["max_train_codon_id"], "models": g_out})

    agg = {}
    for mk in ("Rung3_Site_ZS_CF3x4", "Rung4_SparseJ_BranchCTMC_ZS_CF3x4", "Rung3_Site_ZS_F61", "Rung4_SparseJ_BranchCTMC_ZS_F61"):
        agg[mk] = {
            "aacond_codon_acc_mean": float(np.mean([r["models"][mk]["aacond_overall_codon_acc"] for r in records])),
            "aacond_syn_acc_mean": float(np.mean([r["models"][mk]["aacond_syn_codon_acc"] for r in records])),
            "aacond_ll_per_codon_mean": float(np.mean([r["models"][mk]["aacond_tip_ll_per_codon"] for r in records])),
            "diverged_aa_acc_mean": float(np.mean([r["models"][mk]["diverged_from_hom_cons_aa_acc"] for r in records if r["models"][mk]["diverged_from_hom_cons_aa_acc"] is not None])),
            "uncond_61codon_tip_ll_mean": float(np.mean([r["models"][mk]["uncond_tip_ll_per_codon"] for r in records])),
            "streptomycetaceae_70gc_aacond_acc": float(np.mean([r["models"][mk]["aacond_overall_codon_acc"] for r in records if r["split"] == "Streptomycetaceae"])),
            "streptomycetaceae_70gc_tip_ll": float(np.mean([r["models"][mk]["uncond_tip_ll_per_codon"] for r in records if r["split"] == "Streptomycetaceae"])),
            "lt40pct_id_tip_ll": float(np.mean([r["models"][mk]["uncond_tip_ll_per_codon"] for r in records if r["max_train_codon_id"] < 0.40])),
        }
    z.close()
    if device.type == "mps":
        gc.collect()
        torch.mps.empty_cache()
    print("  PhyloCodon Sparse-J summary:", json.dumps(agg, indent=2), flush=True)
    return {"forward_pass_mean_sec": float(np.mean(fw_secs)), "aggregate": agg}


def main():
    global ROOT, infer_full_gene_sparsej_landscape, load_sparsej_models, verify_gene_61L_db_sparsej
    global m2_base, m4_sh, m4_pin, m4_pc

    ext_root = Path(os.environ.get("HYPHAEON_PAPER_EXTERNAL_ROOT", str(REPO_ROOT.parent)))
    ROOT = ext_root
    combined_ckpt = REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"
    toga_v4_dir = ext_root / "hyphaeon_gen_toga" / "v4"
    m2_dir = ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m2"
    m3_dir = ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m3"
    m4_dir = ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m4"
    preflight_require_paths(
        [
            ("v4_sparsej_checkpoint", combined_ckpt),
            ("toga_v4_dir", toga_v4_dir),
            ("overnight_m2_dir", m2_dir),
            ("overnight_m3_dir", m3_dir),
            ("overnight_m4_dir", m4_dir),
        ],
        script_name="run_step_d_sparsej_sync.py",
        note="Pre-computed paper/data/step_d_sparsej_unified.json is checked into paper/data/.",
    )
    for d in (
        ext_root / "enterovirus_epistasis" / "assets" / "aeon_src",
        ext_root / "hyphaeon_gen_toga" / "aeon_src",
        toga_v4_dir,
        m3_dir,
        m2_dir,
        m4_dir,
    ):
        if d.is_dir() and str(d) not in sys.path:
            sys.path.insert(0, str(d))

    from m3_eval_sparsej_all import (
        infer_full_gene_sparsej_landscape as _infer_sj,
        verify_gene_61L_db_sparsej as _verify_sj,
    )
    from hyphaeon_gen.inference import load_hyphaeon_gen
    import importlib

    infer_full_gene_sparsej_landscape = _infer_sj
    verify_gene_61L_db_sparsej = _verify_sj
    m2_base = importlib.import_module("run_100gene_phylo_baselines_m2")
    m4_sh = importlib.import_module("shared_m4_v4_helpers")
    m4_pin = importlib.import_module("bench3a_eval_pinion_m4")
    m4_pc = importlib.import_module("bench3b_eval_phylocodon_m4")

    t0 = time.time()
    dev_str = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading locked Rung 3 + Sparse-J Rung 4 on {dev_str}...", flush=True)
    loaded = load_hyphaeon_gen(str(combined_ckpt), device=dev_str)
    r3_model = loaded["r3_model"]
    r4_head = loaded["r4_head"]
    cal = loaded["calib"]
    r4_cfg = loaded["r4_cfg"]
    m_max = loaded["m_max"]
    device = loaded["device"]

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    p2 = eval_part2_pinion_sparsej(r3_model, r4_head, cal, r4_cfg, m_max, device)
    p3 = eval_part3_phylocodon_sparsej(r3_model, r4_head, cal, r4_cfg, m_max, device)
    p1 = eval_part1_test100(r3_model, r4_head, cal, r4_cfg, m_max, device)

    out = {
        "elapsed_total_sec": time.time() - t0,
        "checkpoint": str(combined_ckpt),
        "part1_test100_sparsej": p1,
        "part2_pinion_sparsej": p2,
        "part3_phylocodon_sparsej": p3,
    }
    dump_strict_json(out, OUT_JSON)
    print(f"\nSAVED {OUT_JSON} in {out['elapsed_total_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
