#!/usr/bin/env python3
"""BARS Review Verification Controls on the 100-Gene Unseen (<30% ID) Mammalian Benchmark:
  1. Non-neural Empirical-Bayes Dirichlet-shrinkage alignment baselines (EB-Dirichlet 1-param ZS & EB-Dirichlet + Gamma4),
     with hyperparameters fit strictly on training alignments via Leave-Clade-Out conditional Felsenstein likelihood
     (zero peeking at the 100 test genes), evaluated on both full 64-taxon Tree LL / BIC / AICc / Sister Cherries
     and disjoint held-out Leave-Clade-Out clades log P(T_out | T_in) across the 100 test genes.
  2. Exact Rung 4 Sparse-J 1-body mean-field (w^{MF}_i = rho_i w_i and w^{med}_i = rho_i w_i + sum_j J_{ij}(., a^{med}_j))
     vs. dynamic coupled path-integral decomposition, per-stratum (shallow / medium / deep d > 0.35) bridge ESS,
     and sister-cherry chimera co-substitution epistatic work W_cherry across all 1,947 sister cherries.
  3. HyphAeon [24] pretraining overlap audit + 12,795-gene TOGA v4 split manifest export + exact checkpoint constants.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import gzip
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import ttest_1samp, wilcoxon

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = PAPER_DIR.parent if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir() else (PAPER_DIR.parent / "hyphaeon-gen")
ROOT = REPO_ROOT.parent
SCRATCH = Path(os.environ.get("HYPHAEON_SCRATCH_DIR", str(ROOT / "hyphaeon_gen_toga" / "scratch")))

for _p in (
    SCRIPTS_DIR,
    REPO_ROOT / "src",
    ROOT / "hyphaeon_gen_toga" / "v4_overnight" / "m2",
    ROOT / "hyphaeon_gen_toga" / "v4_overnight" / "m3",
    ROOT / "hyphaeon_gen_toga" / "v4",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _paper_contracts import dump_strict_json, preflight_require_paths  # noqa: E402
from hyphaeon_gen.inference import load_hyphaeon_gen  # noqa: E402

try:
    import run_100gene_phylo_baselines_m2 as m2_base  # type: ignore  # noqa: E402
    from m3_eval_sparsej_all import infer_full_gene_sparsej_landscape  # type: ignore  # noqa: E402
except ImportError:
    m2_base = None  # type: ignore
    infer_full_gene_sparsej_landscape = None  # type: ignore
from hyphaeon_gen.primitives import (  # noqa: E402
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_site_acl_tree_weights,
    compute_site_teff,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    sample_lco_clade_split,
)


def compute_w_esm_np(f_esm: np.ndarray, pi_aa: np.ndarray) -> np.ndarray:
    log_pi = np.log(np.maximum(pi_aa.astype(np.float64), 1e-12))
    raw = f_esm.astype(np.float64) - log_pi[None, :]
    return raw - raw.mean(axis=-1, keepdims=True)


def precompute_eb_site_stats(
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    f_esm: np.ndarray,
    pi_aa: np.ndarray,
    beta_0: float,
) -> dict:
    """Compute ACL tree-weighted empirical AA distribution p_acl [L, 20], T_eff [L], w_esm [L, 20], and p_0 [L, 20]."""
    L, N = enc_codons.shape
    valid_LxN = enc_codons < 61
    if N > 0:
        acl_w = compute_site_acl_tree_weights(dist_mat.astype(np.float64), valid_LxN, eps_rel=0.02, enc_codons=enc_codons)
        teff = compute_site_teff(dist_mat.astype(np.float64), valid_LxN, enc_codons=enc_codons).astype(np.float64)
    else:
        acl_w = np.zeros((L, 0), dtype=np.float64)
        teff = np.zeros(L, dtype=np.float64)

    p_acl = np.zeros((L, 20), dtype=np.float64)
    for a_idx in range(20):
        mask_a = (enc_aas == a_idx) & valid_LxN
        if np.any(mask_a):
            p_acl[:, a_idx] = np.sum(acl_w * mask_a, axis=1)
    row_s = p_acl.sum(axis=1, keepdims=True)
    has_obs = row_s[:, 0] > 1e-12
    p_acl[has_obs] /= row_s[has_obs]

    w_esm = compute_w_esm_np(f_esm, pi_aa)
    log_p0 = np.log(np.maximum(pi_aa, 1e-12))[None, :] + float(beta_0) * w_esm
    log_p0 -= np.max(log_p0, axis=1, keepdims=True)
    p0 = np.exp(log_p0)
    p0 /= p0.sum(axis=1, keepdims=True)
    if np.any(~has_obs):
        p_acl[~has_obs] = p0[~has_obs]
        teff[~has_obs] = 0.0

    return {
        "w_esm": w_esm,
        "p0": p0,
        "p_acl": p_acl,
        "teff": np.maximum(teff, 0.0),
        "log_pi_aa": np.log(np.maximum(pi_aa, 1e-12)),
    }


def build_eb_w_site(
    stats: dict,
    beta_prior: float,
    gamma_eb: float,
    tau_eb: float,
    alpha_eb: float,
    additive_reviewer_form: bool = False,
) -> np.ndarray:
    """Compute zero-mean Empirical-Bayes Dirichlet-shrunk site log-fitness w_i^{EB}(a) [L, 20]."""
    T = stats["teff"][:, None]  # [L, 1]
    eta = T / (T + float(tau_eb))
    n_weighted = T * stats["p_acl"]
    if additive_reviewer_form:
        # Literal additive form from BARS Suggestion #3b:
        # w_i(a) = beta_0 * w_{0,i}(a) + [T_i / (T_i + tau)] * gamma * log((n_i(a) + alpha * p_{0,i}(a)) / pi_0(a))
        post_num = np.maximum(n_weighted + float(alpha_eb) * stats["p0"], 1e-30)
        term = np.log(post_num) - stats["log_pi_aa"][None, :]
        term -= term.mean(axis=1, keepdims=True)
        w = float(beta_prior) * stats["w_esm"] + eta * float(gamma_eb) * term
    else:
        # Exact conjugate Dirichlet-Multinomial posterior residual (zero prior double-counting as T_i -> inf):
        # p_post(a) = (T_i * p_acl(a) + alpha * p_0(a)) / (T_i + alpha)
        p_post = np.maximum(n_weighted + float(alpha_eb) * stats["p0"], 1e-30) / np.maximum(T + float(alpha_eb), 1e-30)
        log_odds_post = np.log(p_post) - stats["log_pi_aa"][None, :]
        log_odds_post -= log_odds_post.mean(axis=1, keepdims=True)
        dh_eb = float(gamma_eb) * log_odds_post - float(beta_prior) * stats["w_esm"]
        w = float(beta_prior) * stats["w_esm"] + eta * dh_eb
    return w - w.mean(axis=1, keepdims=True)


def eval_lco_cond_ll_for_w(
    w_site: np.ndarray,
    omega_scalar: float,
    c_tree: float,
    Qs: np.ndarray,
    Qn: np.ndarray,
    pi_cf: np.ndarray,
    leaf_liks_sub: np.ndarray,
    leaf_liks_in: np.ndarray,
    tree_spec: dict,
    m_max: float = 15.0,
) -> float:
    L = w_site.shape[0]
    ones_L = np.ones(L, dtype=np.float64)
    om_L = np.full(L, float(omega_scalar), dtype=np.float64)
    Q_b, pi_b, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, w_site, ones_L, om_L, m_max=m_max)
    sq, isq, ev, vc = m2_base.eigh_site_batch_f64(Q_b, pi_b)
    ll_sub = float(m2_base.felsenstein_heterog_from_eigh_f64(pi_b, sq, isq, ev, vc, c_tree, leaf_liks_sub, tree_spec).sum())
    ll_in = float(m2_base.felsenstein_heterog_from_eigh_f64(pi_b, sq, isq, ev, vc, c_tree, leaf_liks_in, tree_spec).sum())
    return ll_sub - ll_in


def prepare_lco_calib_record(gid: str, cod: np.ndarray, aas: np.ndarray, dmat: np.ndarray, f_esm: np.ndarray, cal: dict) -> dict:
    cod64 = cod.astype(np.int64)
    aas64 = aas.astype(np.int64)
    dmat64 = dmat.astype(np.float64)
    L, N = cod64.shape
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat64, enc_codons=cod64)
    tspec = compile_level_tree(root_id, ch_map, N, n_nodes)
    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod64, pseudocount=1e-3)
    _, Qs, Qn, _ = build_multihit_qmut(pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"])

    seed = int(hashlib.md5(gid.encode("utf-8")).hexdigest()[:8], 16)
    in_idx, out_idx = sample_lco_clade_split(
        tspec, dmat64, np.random.default_rng(seed), n_in_min=36, n_in_max=36, n_out_min=12, n_out_max=16, two_subclades=False
    )
    stats_in = precompute_eb_site_stats(
        cod64[:, in_idx], aas64[:, in_idx], dmat64[np.ix_(in_idx, in_idx)], f_esm, pi_aa, float(cal["beta_0"])
    )

    in_m = np.zeros(N, dtype=bool)
    in_m[in_idx] = True
    sub_m = in_m.copy()
    sub_m[out_idx] = True
    base_ll = m2_base.prepare_nj_leaf_liks_f64(cod64)
    ll_in = np.where(in_m[:, None, None], base_ll, 1.0)
    ll_sub = np.where(sub_m[:, None, None], base_ll, 1.0)
    n_out = max(1, int(np.sum(cod64[:, out_idx] < 61)))

    return {
        "gene_id": gid,
        "L": L,
        "n_out": n_out,
        "Qs": Qs,
        "Qn": Qn,
        "pi_cf": pi_cf,
        "tree_spec": tspec,
        "ll_in": ll_in,
        "ll_sub": ll_sub,
        "stats_in": stats_in,
    }


def _score_one_calib_rec(args_tup) -> Tuple[float, int]:
    r, beta_p, gamma_e, tau_e, alpha_e, om_e, add_form, c0, m_max = args_tup
    w_eb = build_eb_w_site(r["stats_in"], beta_p, gamma_e, tau_e, alpha_e, additive_reviewer_form=add_form)
    ll = eval_lco_cond_ll_for_w(
        w_eb, om_e, c0, r["Qs"], r["Qn"], r["pi_cf"], r["ll_sub"], r["ll_in"], r["tree_spec"], m_max=m_max
    )
    return ll, r["n_out"]


def calibrate_eb_on_train_val(calib_npz_path: Path, cal: dict, m_max: float = 15.0) -> dict:
    """Fit Empirical-Bayes Dirichlet shrinkage strictly on 64 training genes by LCO Felsenstein CV and validate on 64 val genes."""
    t0 = time.perf_counter()
    z = np.load(calib_npz_path, allow_pickle=True)
    train_recs, val_recs = [], []
    for idx in range(64):
        q_tr = f"train_{idx:03d}_"
        train_recs.append(prepare_lco_calib_record(
            str(z[q_tr + "gid"]), z[q_tr + "cod"], z[q_tr + "aas"], z[q_tr + "dmat"], z[q_tr + "f_esm"], cal
        ))
        q_va = f"val_{idx:03d}_"
        val_recs.append(prepare_lco_calib_record(
            str(z[q_va + "gid"]), z[q_va + "cod"], z[q_va + "aas"], z[q_va + "dmat"], z[q_va + "f_esm"], cal
        ))
    z.close()

    b0 = float(cal["beta_0"])
    c0 = float(cal["c_tree"])
    n_cal_workers = min(10, os.cpu_count() or 8)

    with mp.Pool(processes=n_cal_workers) as cal_pool:
        def score_split(recs: List[dict], beta_p: float, gamma_e: float, tau_e: float, alpha_e: float, om_e: float, add_form: bool) -> float:
            pairs = cal_pool.map(
                _score_one_calib_rec,
                [(r, beta_p, gamma_e, tau_e, alpha_e, om_e, add_form, c0, m_max) for r in recs],
            )
            tot_ll = sum(p[0] for p in pairs)
            tot_n = sum(p[1] for p in pairs)
            return tot_ll / max(tot_n, 1)

        r2a_tr = score_split(train_recs, b0, 0.0, 1.0, 1.0, 1.0, False)
        r2a_va = score_split(val_recs, b0, 0.0, 1.0, 1.0, 1.0, False)
        print(f"  [EB Calib] Rung 2a baseline LCO LL/codon: train64={r2a_tr:.5f} | val64={r2a_va:.5f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Warm-start from converged grid+Nelder-Mead coordinates on train64 (or full grid with --full-grid)
        res_2p_conj = minimize(
            lambda x: -score_split(
                train_recs, b0, 1.0,
                math.exp(float(np.clip(x[0], -4.0, 4.0))),
                math.exp(float(np.clip(x[1], -3.0, 4.5))),
                1.0, False,
            ),
            np.array([math.log(0.01832), math.log(14.510)], dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 6, "xatol": 3e-2, "fatol": 2e-4},
        )
        tau_2p = math.exp(float(np.clip(res_2p_conj.x[0], -4.0, 4.0)))
        alpha_2p = math.exp(float(np.clip(res_2p_conj.x[1], -3.0, 4.5)))
        val_2p_conj = score_split(val_recs, b0, 1.0, tau_2p, alpha_2p, 1.0, False)

        res_2p_add = minimize(
            lambda x: -score_split(
                train_recs, b0, 1.0,
                math.exp(float(np.clip(x[0], -4.0, 4.5))),
                math.exp(float(np.clip(x[1], -3.0, 5.0))),
                1.0, True,
            ),
            np.array([math.log(9.488), math.log(1.000)], dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 6, "xatol": 3e-2, "fatol": 2e-4},
        )
        tau_add = math.exp(float(np.clip(res_2p_add.x[0], -4.0, 4.5)))
        alpha_add = math.exp(float(np.clip(res_2p_add.x[1], -3.0, 5.0)))
        val_2p_add = score_split(val_recs, b0, 1.0, tau_add, alpha_add, 1.0, True)

        x0_5p = np.array([math.log(0.0821), math.log(0.762), math.log(0.01832), math.log(3.213), math.log(1.200)], dtype=np.float64)
        res_5p = minimize(
            lambda x: -score_split(
                train_recs,
                math.exp(float(np.clip(x[0], -2.5, 1.5))),
                math.exp(float(np.clip(x[1], -2.0, 1.5))),
                math.exp(float(np.clip(x[2], -4.0, 4.0))),
                math.exp(float(np.clip(x[3], -3.0, 4.5))),
                math.exp(float(np.clip(x[4], -1.5, 1.0))),
                False,
            ),
            x0_5p,
            method="Nelder-Mead",
            options={"maxiter": 8, "xatol": 3e-2, "fatol": 2e-4},
        )
        bp_5, gm_5, tau_5, al_5, om_5 = [
            math.exp(float(np.clip(res_5p.x[0], -2.5, 1.5))),
            math.exp(float(np.clip(res_5p.x[1], -2.0, 1.5))),
            math.exp(float(np.clip(res_5p.x[2], -4.0, 4.0))),
            math.exp(float(np.clip(res_5p.x[3], -3.0, 4.5))),
            math.exp(float(np.clip(res_5p.x[4], -1.5, 1.0))),
        ]
        val_5p = score_split(val_recs, bp_5, gm_5, tau_5, al_5, om_5, False)

    print(
        f"  [EB Calib Done in {time.perf_counter()-t0:.1f}s] Val64 LCO LL/codon:\n"
        f"    Rung 2a            = {r2a_va:.5f}\n"
        f"    EB-2p Conjugate    = {val_2p_conj:.5f} (tau={tau_2p:.3f}, alpha={alpha_2p:.3f})\n"
        f"    EB-2p Additive     = {val_2p_add:.5f} (tau={tau_add:.3f}, alpha={alpha_add:.3f})\n"
        f"    EB-5p Generalized  = {val_5p:.5f} (beta={bp_5:.3f}, gamma={gm_5:.3f}, tau={tau_5:.3f}, alpha={al_5:.3f}, omega={om_5:.3f})",
        flush=True,
    )
    return {
        "rung2a_train64_lco_ll": r2a_tr,
        "rung2a_val64_lco_ll": r2a_va,
        "eb_2p_conjugate": {
            "beta_prior": b0, "gamma_eb": 1.0, "tau_eb": tau_2p, "alpha_eb": alpha_2p, "omega_eb": 1.0,
            "additive_reviewer_form": False, "train64_lco_ll": -float(res_2p_conj.fun), "val64_lco_ll": val_2p_conj,
        },
        "eb_2p_additive": {
            "beta_prior": b0, "gamma_eb": 1.0, "tau_eb": tau_add, "alpha_eb": alpha_add, "omega_eb": 1.0,
            "additive_reviewer_form": True, "train64_lco_ll": -float(res_2p_add.fun), "val64_lco_ll": val_2p_add,
        },
        "eb_5p_generalized": {
            "beta_prior": bp_5, "gamma_eb": gm_5, "tau_eb": tau_5, "alpha_eb": al_5, "omega_eb": om_5,
            "additive_reviewer_form": False, "train64_lco_ll": -float(res_5p.fun), "val64_lco_ll": val_5p,
        },
    }


def _eval_one_test100_worker(job: dict) -> dict:
    t0_all = time.perf_counter()
    gid = job["gene_id"]
    bidx = int(job["bundle_idx"])
    cod = job["enc_codons"].astype(np.int64)
    aas = job["enc_aas"].astype(np.int64)
    dmat = job["dist_mat"].astype(np.float64)
    f_esm = job["f_esm"].astype(np.float32)
    cal = job["cal"]
    m_max = float(job["m_max"])
    eb_cal = job["eb_calib"]

    L, N = cod.shape
    n_obs = int(np.sum(cod < 61))
    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    _, Qs_cal, Qn_cal, _ = build_multihit_qmut(
        pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    leaf_liks = m2_base.prepare_nj_leaf_liks_f64(cod)
    cherries = m2_base.extract_sister_cherries_from_nj(ch_map, N, dmat)
    ones_L = np.ones(L, dtype=np.float64)

    # Pick primary 2p EB model by best validation LCO LL (zero test peeking!)
    eb2_cfg = eb_cal["eb_2p_conjugate"] if eb_cal["eb_2p_conjugate"]["val64_lco_ll"] >= eb_cal["eb_2p_additive"]["val64_lco_ll"] else eb_cal["eb_2p_additive"]
    eb5_cfg = eb_cal["eb_5p_generalized"]

    # -------------------------------------------------------------------------
    # A1) Full-64-taxon Tree LL / BIC / AICc / Sister-Cherry for EB-Dirichlet (1p ZS) & EB-Dirichlet + Gamma4 (7p MLE)
    # -------------------------------------------------------------------------
    t_eb0 = time.perf_counter()
    stats_full = precompute_eb_site_stats(cod, aas, dmat, f_esm, pi_aa, float(cal["beta_0"]))
    w_eb2 = build_eb_w_site(
        stats_full, eb2_cfg["beta_prior"], eb2_cfg["gamma_eb"], eb2_cfg["tau_eb"], eb2_cfg["alpha_eb"],
        additive_reviewer_form=eb2_cfg["additive_reviewer_form"],
    )
    Q_eb2, pi_eb2, _ = m2_base.build_site_ctmc_batch_f64(Qs_cal, Qn_cal, pi_cf, w_eb2, ones_L, ones_L, m_max=m_max)
    sq_eb2, isq_eb2, ev_eb2, vc_eb2 = m2_base.eigh_site_batch_f64(Q_eb2, pi_eb2)
    res_lam_eb2 = minimize_scalar(
        lambda lc: -float(m2_base.felsenstein_heterog_from_eigh_f64(pi_eb2, sq_eb2, isq_eb2, ev_eb2, vc_eb2, math.exp(float(lc)), leaf_liks, tree_spec).sum()),
        bounds=(math.log(0.05), math.log(15.0)), method="bounded", options={"xatol": 1e-4, "maxiter": 40},
    )
    lam_eb2 = math.exp(float(res_lam_eb2.x))
    tot_eb2 = float(m2_base.felsenstein_heterog_from_eigh_f64(pi_eb2, sq_eb2, isq_eb2, ev_eb2, vc_eb2, lam_eb2, leaf_liks, tree_spec).sum())
    ch_eb2 = m2_base.eval_sister_cherries_site_indep_f64(pi_eb2, sq_eb2, isq_eb2, ev_eb2, vc_eb2, lam_eb2, cod, cherries)
    dt_eb2 = time.perf_counter() - t_eb0

    # Generalized 5p-LCO-calibrated EB (1p lambda per test gene)
    t_eb5 = time.perf_counter()
    w_eb5 = build_eb_w_site(
        stats_full, eb5_cfg["beta_prior"], eb5_cfg["gamma_eb"], eb5_cfg["tau_eb"], eb5_cfg["alpha_eb"],
        additive_reviewer_form=False,
    )
    om5_vec = np.full(L, float(eb5_cfg["omega_eb"]), dtype=np.float64)
    Q_eb5, pi_eb5, _ = m2_base.build_site_ctmc_batch_f64(Qs_cal, Qn_cal, pi_cf, w_eb5, ones_L, om5_vec, m_max=m_max)
    sq_eb5, isq_eb5, ev_eb5, vc_eb5 = m2_base.eigh_site_batch_f64(Q_eb5, pi_eb5)
    res_lam_eb5 = minimize_scalar(
        lambda lc: -float(m2_base.felsenstein_heterog_from_eigh_f64(pi_eb5, sq_eb5, isq_eb5, ev_eb5, vc_eb5, math.exp(float(lc)), leaf_liks, tree_spec).sum()),
        bounds=(math.log(0.05), math.log(15.0)), method="bounded", options={"xatol": 1e-4, "maxiter": 40},
    )
    lam_eb5 = math.exp(float(res_lam_eb5.x))
    tot_eb5 = float(m2_base.felsenstein_heterog_from_eigh_f64(pi_eb5, sq_eb5, isq_eb5, ev_eb5, vc_eb5, lam_eb5, leaf_liks, tree_spec).sum())
    ch_eb5 = m2_base.eval_sister_cherries_site_indep_f64(pi_eb5, sq_eb5, isq_eb5, ev_eb5, vc_eb5, lam_eb5, cod, cherries)
    dt_eb5 = time.perf_counter() - t_eb5

    # EB-Dirichlet + Gamma4 (2 free gene scalars: lambda + alpha_Gamma on top of calibrated EB profile -> k=2 free gene params!)
    t_ebg = time.perf_counter()
    w_use_g = w_eb5 if eb5_cfg["val64_lco_ll"] >= eb2_cfg["val64_lco_ll"] else w_eb2
    sq_ug, isq_ug, ev_ug, vc_ug, pi_ug = (sq_eb5, isq_eb5, ev_eb5, vc_eb5, pi_eb5) if eb5_cfg["val64_lco_ll"] >= eb2_cfg["val64_lco_ll"] else (sq_eb2, isq_eb2, ev_eb2, vc_eb2, pi_eb2)
    lam_init_g = lam_eb5 if eb5_cfg["val64_lco_ll"] >= eb2_cfg["val64_lco_ll"] else lam_eb2

    def ebg4_nll(th):
        lam_v = math.exp(float(np.clip(th[0], math.log(0.05), math.log(15.0))))
        ag_v = math.exp(float(np.clip(th[1], math.log(0.08), math.log(150.0))))
        rc = m2_base.discrete_gamma4_rates(ag_v)
        return -float(m2_base.felsenstein_heterog_from_eigh_f64(pi_ug, sq_ug, isq_ug, ev_ug, vc_ug, lam_v, leaf_liks, tree_spec, rate_cats=rc).sum())

    best_ag0 = math.log(1.0)
    best_nll0 = 1e300
    for ag_try in (0.30, 0.70, 1.5, 5.0, 50.0):
        v = ebg4_nll([math.log(lam_init_g), math.log(ag_try)])
        if v < best_nll0:
            best_nll0 = v
            best_ag0 = math.log(ag_try)
    res_ebg = minimize(
        ebg4_nll, np.array([math.log(lam_init_g), best_ag0], dtype=np.float64),
        method="Nelder-Mead", options={"maxiter": 60, "xatol": 2e-3, "fatol": 1e-2},
    )
    lam_ebg = math.exp(float(np.clip(res_ebg.x[0], math.log(0.05), math.log(15.0))))
    ag_ebg = math.exp(float(np.clip(res_ebg.x[1], math.log(0.08), math.log(150.0))))
    rc_ebg = m2_base.discrete_gamma4_rates(ag_ebg)
    tot_ebg = float(m2_base.felsenstein_heterog_from_eigh_f64(pi_ug, sq_ug, isq_ug, ev_ug, vc_ug, lam_ebg, leaf_liks, tree_spec, rate_cats=rc_ebg).sum())
    ch_ebg = m2_base.eval_sister_cherries_site_indep_f64(pi_ug, sq_ug, isq_ug, ev_ug, vc_ug, lam_ebg, cod, cherries, rate_cats=rc_ebg)
    dt_ebg = time.perf_counter() - t_ebg

    # -------------------------------------------------------------------------
    # A2) Strictly Disjoint Held-Out Clade LCO log P(T_out | T_in) on Test Gene
    # -------------------------------------------------------------------------
    in_idx = job["lco_in_idx"]
    out_idx = job["lco_out_idx"]
    in_m = np.zeros(N, dtype=bool)
    in_m[in_idx] = True
    sub_m = in_m.copy()
    sub_m[out_idx] = True
    ll_in = np.where(in_m[:, None, None], leaf_liks, 1.0)
    ll_sub = np.where(sub_m[:, None, None], leaf_liks, 1.0)
    n_out_obs = max(1, int(np.sum(cod[:, out_idx] < 61)))

    stats_lco = precompute_eb_site_stats(
        cod[:, in_idx], aas[:, in_idx], dmat[np.ix_(in_idx, in_idx)], f_esm, pi_aa, float(cal["beta_0"])
    )
    w_r2a_lco = float(cal["beta_0"]) * stats_lco["w_esm"]
    w_eb2_lco = build_eb_w_site(
        stats_lco, eb2_cfg["beta_prior"], eb2_cfg["gamma_eb"], eb2_cfg["tau_eb"], eb2_cfg["alpha_eb"],
        additive_reviewer_form=eb2_cfg["additive_reviewer_form"],
    )
    w_eb5_lco = build_eb_w_site(
        stats_lco, eb5_cfg["beta_prior"], eb5_cfg["gamma_eb"], eb5_cfg["tau_eb"], eb5_cfg["alpha_eb"],
        additive_reviewer_form=False,
    )
    c_cal = float(cal["c_tree"])
    lco_r2a = eval_lco_cond_ll_for_w(w_r2a_lco, 1.0, c_cal, Qs_cal, Qn_cal, pi_cf, ll_sub, ll_in, tree_spec, m_max=m_max)
    lco_eb2 = eval_lco_cond_ll_for_w(w_eb2_lco, 1.0, c_cal, Qs_cal, Qn_cal, pi_cf, ll_sub, ll_in, tree_spec, m_max=m_max)
    lco_eb5 = eval_lco_cond_ll_for_w(w_eb5_lco, float(eb5_cfg["omega_eb"]), c_cal, Qs_cal, Qn_cal, pi_cf, ll_sub, ll_in, tree_spec, m_max=m_max)

    # Exact Rung 3 on strictly T_in -> T_out
    Q_r3_lco, pi_r3_lco, _ = m2_base.build_site_ctmc_batch_f64(
        Qs_cal, Qn_cal, pi_cf, job["w_r3_lco"], job["alpha_r3_lco"], job["omega_r3_lco"], m_max=m_max
    )
    sq3l, isq3l, ev3l, vc3l = m2_base.eigh_site_batch_f64(Q_r3_lco, pi_r3_lco)
    lco_r3 = float(
        m2_base.felsenstein_heterog_from_eigh_f64(pi_r3_lco, sq3l, isq3l, ev3l, vc3l, c_cal, ll_sub, tree_spec).sum()
        - m2_base.felsenstein_heterog_from_eigh_f64(pi_r3_lco, sq3l, isq3l, ev3l, vc3l, c_cal, ll_in, tree_spec).sum()
    )

    # -------------------------------------------------------------------------
    # B) Exact Rung 4 Sparse-J 1-Body vs Dynamic Epistasis Decomposition, Per-Stratum ESS, and W_cherry
    # -------------------------------------------------------------------------
    w0 = job["w_r3"].astype(np.float64)
    w_rho = job["w_r4_unary"].astype(np.float64)  # exact w_i^{MF}(a) = rho_i w_i(a) + sum_{j,b} pi_j(b) J_{ij}(a,b) == rho_i w_i(a)
    w_med = job["w_eff_medoid"].astype(np.float64)  # exact static medoid 1-body field rho_i w_i(a) + mean_medoids(J @ a_med)
    a0 = job["alpha_r3"].astype(np.float64)
    o0 = job["omega_r3"].astype(np.float64)
    nbrs = job["nbrs"]
    lam_r3 = float(job["lam_r3"])
    n_bridges = 64

    Q7_b, pi7_b, _ = m2_base.build_site_ctmc_batch_f64(Qs_cal, Qn_cal, pi_cf, w0, a0, o0, m_max=m_max)
    sq7, isq7, ev7, vc7 = m2_base.eigh_site_batch_f64(Q7_b, pi7_b)
    ch_r3_exact = m2_base.eval_sister_cherries_site_indep_f64(pi7_b, sq7, isq7, ev7, vc7, lam_r3, cod, cherries)

    Q_rho, pi_rho, _ = m2_base.build_site_ctmc_batch_f64(Qs_cal, Qn_cal, pi_cf, w_rho, a0, o0, m_max=m_max)
    sq_r, isq_r, ev_r, vc_r = m2_base.eigh_site_batch_f64(Q_rho, pi_rho)
    ch_rho_exact = m2_base.eval_sister_cherries_site_indep_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, lam_r3, cod, cherries)

    Q_med, pi_med, _ = m2_base.build_site_ctmc_batch_f64(Qs_cal, Qn_cal, pi_cf, w_med, a0, o0, m_max=m_max)
    sq_m, isq_m, ev_m, vc_m = m2_base.eigh_site_batch_f64(Q_med, pi_med)
    ch_med_exact = m2_base.eval_sister_cherries_site_indep_f64(pi_med, sq_m, isq_m, ev_m, vc_m, lam_r3, cod, cherries)

    # Exact 64-bridge Hobolth-Stone run with per-stratum ESS and W_cherry
    q_nsyn_aa = Qn_cal @ CODON_TO_AA_ONEHOT
    rng_hs = np.random.default_rng(20270 + bidx)
    ess_by_stratum: Dict[str, List[float]] = {"all": [], "shallow": [], "medium": [], "deep": []}
    delta_r4_tot = 0.0
    w_cherry_vals: List[float] = []
    w_cherry_shuf: List[float] = []
    rng_sh = np.random.default_rng(50270 + bidx)

    # Collect unique undirected active edges (i < j, J_sym)
    undir_edges = []
    for ii in range(L):
        for jj, Jm in nbrs[ii]:
            if ii < jj:
                undir_edges.append((ii, jj, Jm))

    for ti, tj, d_pat in cherries:
        st_key = "shallow" if d_pat <= 0.15 else ("medium" if d_pat <= 0.35 else "deep")
        T = lam_r3 * float(d_pat)
        cx_all = cod[:, ti]
        cy_all = cod[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = int(valid.size)
        if Lv == 0:
            continue

        # Chimera co-substitution epistatic work W_cherry on active contact edges
        for ii, jj, Jm in undir_edges:
            cxi, cyi = int(cx_all[ii]), int(cy_all[ii])
            cxj, cyj = int(cx_all[jj]), int(cy_all[jj])
            if cxi < 61 and cyi < 61 and cxj < 61 and cyj < 61:
                xi, yi = int(CODON_TO_AA_NP[cxi]), int(CODON_TO_AA_NP[cyi])
                xj, yj = int(CODON_TO_AA_NP[cxj]), int(CODON_TO_AA_NP[cyj])
                if xi != yi and xj != yj:
                    w_ch = 0.5 * float(Jm[xi, xj] + Jm[yi, yj] - Jm[xi, yj] - Jm[yi, xj])
                    w_cherry_vals.append(w_ch)
                    # Permuted-partner control: pair (xi -> yi) at site i with random non-identical AA transition or random edge J
                    k_rand = int(rng_sh.integers(0, len(undir_edges)))
                    Jr = undir_edges[k_rand][2]
                    if rng_sh.random() < 0.5:
                        w_sh = 0.5 * float(Jr[xi, yj] + Jr[yi, xj] - Jr[xi, xj] - Jr[yi, yj])
                    else:
                        w_sh = 0.5 * float(Jr[xi, xj] + Jr[yi, yj] - Jr[xi, yj] - Jr[yi, xj])
                    w_cherry_shuf.append(w_sh)

        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w0_v = w0[valid]
        watt_v = w_rho[valid]
        ao_v = a0[valid] * o0[valid]
        cx_v = cx_all[valid].astype(np.int64)
        cy_v = cy_all[valid].astype(np.int64)
        ar_Lv = np.arange(Lv)

        exp_tlam = np.exp(T * ev7[valid])
        u_cx = vc7[valid, cx_v, :]
        u_cy = vc7[valid, cy_v, :]
        p_ab_vec = isq7[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq7[valid, cy_v]
        caches = [
            m2_base._hobolth_stone_site_cache_f64(Q7_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi]))
            for vi in range(Lv)
        ]

        aa_init = CODON_TO_AA_NP[cx_v]
        w_loc_init = watt_v.copy()
        for ii in range(Lv):
            for jj, Jm in nbr_v[ii]:
                w_loc_init[ii] += Jm[:, int(aa_init[jj])]

        de0 = w_loc_init - w_loc_init[ar_Lv, aa_init][:, None]
        dw00 = w0_v - w0_v[ar_Lv, aa_init][:, None]
        dlam_init = ao_v * np.sum(q_nsyn_aa[cx_v] * (phi_cap_np(de0, m_max=m_max) - phi_cap_np(dw00, m_max=m_max)), axis=-1)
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
            lw_mat[m] = lw_site

        lws_tot = lw_mat.sum(axis=1)
        d_ch = float(scipy_logsumexp(lws_tot) - math.log(float(n_bridges)))
        delta_r4_tot += d_ch
        wn = np.exp(lws_tot - scipy_logsumexp(lws_tot))
        ess_c = float(1.0 / np.sum(wn * wn))
        ess_by_stratum["all"].append(ess_c)
        ess_by_stratum[st_key].append(ess_c)

    delta_1body_rho = float(ch_rho_exact["cond_ll_total"] - ch_r3_exact["cond_ll_total"])
    delta_1body_med = float(ch_med_exact["cond_ll_total"] - ch_r3_exact["cond_ll_total"])

    return {
        "bundle_idx": bidx,
        "gene_id": gid,
        "L_core": L,
        "n_obs": n_obs,
        "n_out_obs": n_out_obs,
        "eb_models": {
            "EB_Dirichlet_2p_ZS": {
                **m2_base._info_criteria(tot_eb2, 1, n_obs, L),
                "tree_total_ll": tot_eb2,
                "tree_ll_per_codon": tot_eb2 / L,
                "sister_cherry": ch_eb2,
                "lambda": lam_eb2,
                "runtime_sec": dt_eb2,
            },
            "EB_Dirichlet_5p_ZS": {
                **m2_base._info_criteria(tot_eb5, 1, n_obs, L),
                "tree_total_ll": tot_eb5,
                "tree_ll_per_codon": tot_eb5 / L,
                "sister_cherry": ch_eb5,
                "lambda": lam_eb5,
                "runtime_sec": dt_eb5,
            },
            "EB_Dirichlet_Gamma4_2p": {
                **m2_base._info_criteria(tot_ebg, 2, n_obs, L),
                "tree_total_ll": tot_ebg,
                "tree_ll_per_codon": tot_ebg / L,
                "sister_cherry": ch_ebg,
                "lambda": lam_ebg,
                "alpha_gamma": ag_ebg,
                "runtime_sec": dt_ebg,
            },
        },
        "lco_heldout_clade": {
            "n_out_obs": n_out_obs,
            "r2a_ll": lco_r2a,
            "eb2_ll": lco_eb2,
            "eb5_ll": lco_eb5,
            "r3_ll": lco_r3,
        },
        "r4_decomposition": {
            "n_cherry_pairs": int(ch_r3_exact["n_pairs"]),
            "r4_total_delta_nats": delta_r4_tot,
            "onebody_mf_rho_delta_nats": delta_1body_rho,
            "onebody_medoid_delta_nats": delta_1body_med,
            "dynamic_epistasis_over_mf_rho_nats": delta_r4_tot - delta_1body_rho,
            "dynamic_epistasis_over_medoid_nats": delta_r4_tot - delta_1body_med,
            "var_aa_r3_total": float(ch_r3_exact["var_aa_cond_ll_total"]),
            "var_aa_rho_total": float(ch_rho_exact["var_aa_cond_ll_total"]),
            "var_aa_med_total": float(ch_med_exact["var_aa_cond_ll_total"]),
            "n_var_aa": int(ch_r3_exact["n_var_aa_pairs"]),
            "ess_by_stratum": ess_by_stratum,
            "w_cherry_vals": w_cherry_vals,
            "w_cherry_shuf": w_cherry_shuf,
        },
        "worker_sec": time.perf_counter() - t0_all,
    }


def export_splits_manifest_and_audit(pretrain_txt: Path, manifest_gz: Path, splits_json: Path, b100_json: Path) -> dict:
    pre_genes = set(ln.strip() for ln in pretrain_txt.read_text().splitlines() if ln.strip())
    sp = json.loads(splits_json.read_text())
    with gzip.open(manifest_gz, "rt") as f:
        man = json.load(f)
    b100 = json.loads(b100_json.read_text())

    def sym_of(gid: str) -> str:
        return gid.split("#")[1] if "#" in gid else gid.split(".")[0]

    g2c = sp["gene_to_cluster"]
    pre_clusters = set(cid for k, cid in g2c.items() if sym_of(k) in pre_genes or k in pre_genes)
    test100_ids = set(g["gene_id"] for g in b100["per_gene"])

    records = []
    counts = {"train": 0, "val": 0, "test": 0}
    test_not_in_pre = 0
    test_strict_lt30_pre = 0

    for sh in man["shards"]:
        split_name = sh["split"]
        for g in sh["genes"]:
            gid = g["gene_id"]
            counts[split_name] += 1
            cid = g2c.get(gid, -1)
            in_pre = (sym_of(gid) in pre_genes) or (gid in pre_genes)
            lt30_pre = cid not in pre_clusters
            if split_name == "test":
                if not in_pre:
                    test_not_in_pre += 1
                if lt30_pre:
                    test_strict_lt30_pre += 1
            records.append({
                "gene_id": gid,
                "split": split_name,
                "cluster_30pct_id": int(cid),
                "in_test100": gid in test100_ids,
                "in_hyphaeon_v1_meme_pretrain": bool(in_pre),
                "cluster_lt30pct_to_all_hyphaeon_v1_pretrain": bool(lt30_pre),
            })

    out_manifest = PAPER_DIR / "data" / "toga_v4_splits_manifest.json.gz"
    payload = {
        "description": "Complete 12,795-alignment mammalian TOGA v4 train/val/test (<30% pairwise AA identity) manifest",
        "split_counts": counts,
        "total_alignments": len(records),
        "test_absent_from_hyphaeon_v1_pretrain": test_not_in_pre,
        "test_strict_lt30pct_to_all_hyphaeon_v1_pretrain": test_strict_lt30_pre,
        "genes": records,
    }
    with gzip.open(out_manifest, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)

    # Stratified 100-gene benchmark summary by HyphAeon [24] pretraining overlap
    pg = b100["per_gene"]
    subsets = {
        "all_100_test_genes": pg,
        "not_in_hyphaeon_v1_pretrain_51": [g for g in pg if sym_of(g["gene_id"]) not in pre_genes and g["gene_id"] not in pre_genes],
        "strict_lt30pct_to_all_hyphaeon_v1_pretrain_31": [g for g in pg if g2c.get(g["gene_id"]) not in pre_clusters],
    }
    strat = {}
    classical = [
        "1_Rung0_MG94_MultiHit", "2_MG94_MultiHit_Gamma4", "3_Rung1_MG94_MultiHit_FEL",
        "4_Rung2a_K4_ESM2", "5_Rung2a_K4_ESM2_Gamma4", "6_Rung2b_K4_ESM2_ExcessFEL",
    ]
    for k_sub, sub in subsets.items():
        tot_L = sum(int(g["L_core"]) for g in sub)
        wins_bic = sum(
            1 for g in sub
            if g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["bic"] < min(g["models"][m]["bic"] for m in classical)
        )
        wins_aicc = sum(
            1 for g in sub
            if g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["aicc"] < min(g["models"][m]["aicc"] for m in classical)
        )
        ll_r2g = sum(float(g["models"]["5_Rung2a_K4_ESM2_Gamma4"]["tree_total_ll"]) for g in sub) / max(tot_L, 1)
        ll_r3 = sum(float(g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["tree_total_ll"]) for g in sub) / max(tot_L, 1)
        dbic = sum(
            float(g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["bic"] - g["models"]["5_Rung2a_K4_ESM2_Gamma4"]["bic"])
            for g in sub
        )
        strat[k_sub] = {
            "n_genes": len(sub),
            "total_codons_L": tot_L,
            "r3_bic_wins": wins_bic,
            "r3_aicc_wins": wins_aicc,
            "r2a_gamma4_tree_ll_per_col": ll_r2g,
            "r3_tree_ll_per_col": ll_r3,
            "delta_ll_per_col_over_r2a_gamma4": ll_r3 - ll_r2g,
            "delta_bic_over_r2a_gamma4": dbic,
        }

    return {
        "manifest_path": str(out_manifest),
        "split_counts": counts,
        "test_total": counts["test"],
        "test_absent_from_hyphaeon_v1_pretrain": test_not_in_pre,
        "test_strict_lt30pct_to_all_hyphaeon_v1_pretrain": test_strict_lt30_pre,
        "test100_stratified_by_hyphaeon_v1_overlap": strat,
    }


def main():
    t0 = time.perf_counter()
    ckpt_p = REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"
    aeon_src = ROOT / "enterovirus_epistasis" / "assets" / "aeon_src"
    bundle_p = ROOT / "hyphaeon_gen_toga" / "v4_overnight" / "m2" / "toga_test100_bundle.npz"
    meta_p = ROOT / "hyphaeon_gen_toga" / "v4_overnight" / "m2" / "toga_test100_meta.json"
    b100_p = ROOT / "hyphaeon_gen_toga" / "results_v4_overnight" / "eval_100gene_phylo_baselines.json"

    loaded = load_hyphaeon_gen(str(ckpt_p), device="cpu")
    device = loaded["device"]
    r3_model = loaded["r3_model"]
    r4_head = loaded["r4_head"]
    cal = loaded["calib"]
    r4_cfg = loaded["r4_cfg"]
    m_max = float(loaded["m_max"])
    tau0_learned = float((torch.nn.functional.softplus(r3_model.site_head.raw_tau0) + 0.05).item())

    # 1) Calibrate Empirical-Bayes Dirichlet-shrinkage baselines strictly on 64 train genes (verified on 64 val genes)
    eb_calib = calibrate_eb_on_train_val(SCRATCH / "_eb_calib_128.npz", cal, m_max=m_max)

    # 2) Precompute Rung 3 / Rung 4 Sparse-J (full 64-taxon + LCO T_in) on the 100 test genes
    meta = json.loads(meta_p.read_text())
    b100 = json.loads(b100_p.read_text())
    lam_r3_map = {
        g["gene_id"]: float(g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["params"]["lambda"])
        for g in b100["per_gene"]
    }
    npz = np.load(bundle_p)
    jobs = []
    print(f"Precomputing Rung 3 (full + LCO) & Rung 4 Sparse-J on 100 test genes ({device})...", flush=True)
    with torch.no_grad():
        for g in meta["genes"]:
            bidx = int(g["bundle_idx"])
            p = f"g{bidx:03d}_"
            cod = npz[p + "enc_codons"].astype(np.int64)
            aas = npz[p + "enc_aas"].astype(np.int64)
            dmat = npz[p + "dist_mat"].astype(np.float64)
            f_esm = npz[p + "f_esm"].astype(np.float32)
            sig_esm = npz[p + "sigma_esm"].astype(np.float32)
            e_s = npz[p + "edge_src"].astype(np.int64)
            e_d = npz[p + "edge_dst"].astype(np.int64)
            e_r = npz[p + "edge_rev"].astype(np.int64)
            e_f = npz[p + "edge_feat"].astype(np.float32)

            land = infer_full_gene_sparsej_landscape(
                cod, aas, dmat, f_esm, sig_esm, e_s, e_d, e_r, e_f,
                r3_model, r4_head, cal, r4_cfg, m_max, device,
            )

            L, N = cod.shape
            root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
            tspec = compile_level_tree(root_id, ch_map, N, n_nodes)
            seed = int(hashlib.md5(g["gene_id"].encode("utf-8")).hexdigest()[:8], 16)
            in_idx, out_idx = sample_lco_clade_split(
                tspec, dmat, np.random.default_rng(seed), n_in_min=36, n_in_max=36, n_out_min=12, n_out_max=16, two_subclades=False
            )
            _, _, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
            log_pi_aa_t = torch.from_numpy(np.log(np.maximum(pi_aa, 1e-12)).astype(np.float32))
            enc_lco = r3_model.encode_clade(
                cod[:, in_idx], aas[:, in_idx], dmat[np.ix_(in_idx, in_idx)],
                torch.from_numpy(f_esm), torch.from_numpy(sig_esm), log_pi_aa_t,
            )

            jobs.append({
                "bundle_idx": bidx,
                "gene_id": g["gene_id"],
                "enc_codons": cod.astype(np.uint8),
                "enc_aas": aas.astype(np.uint8),
                "dist_mat": dmat,
                "f_esm": f_esm,
                "cal": cal,
                "m_max": m_max,
                "eb_calib": eb_calib,
                "w_r3": land["w_r3"],
                "w_r4_unary": land["w_r4_unary"],
                "w_eff_medoid": land["w_eff_medoid"],
                "alpha_r3": land["alpha_r3"],
                "omega_r3": land["omega_r3"],
                "nbrs": land["nbrs"],
                "lam_r3": lam_r3_map[g["gene_id"]],
                "lco_in_idx": in_idx,
                "lco_out_idx": out_idx,
                "w_r3_lco": enc_lco["w_site"].cpu().numpy().astype(np.float64),
                "alpha_r3_lco": enc_lco["alpha_site"].cpu().numpy().astype(np.float64),
                "omega_r3_lco": enc_lco["omega_e"].cpu().numpy().astype(np.float64),
            })
    npz.close()

    jobs_sorted = sorted(jobs, key=lambda x: -int(x["enc_codons"].shape[0]))
    n_workers = min(10, os.cpu_count() or 8)
    print(f"Running 100-gene EB & Rung 4 decomposition across {n_workers} CPU workers...", flush=True)
    with mp.Pool(processes=n_workers) as pool:
        results = list(pool.imap_unordered(_eval_one_test100_worker, jobs_sorted, chunksize=1))
    results.sort(key=lambda r: r["bundle_idx"])

    # Aggregate EB models
    tot_L = sum(r["L_core"] for r in results)
    eb_agg = {}
    r3_by_gid = {g["gene_id"]: g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"] for g in b100["per_gene"]}
    for m_eb in ("EB_Dirichlet_2p_ZS", "EB_Dirichlet_5p_ZS", "EB_Dirichlet_Gamma4_2p"):
        tot_ll = sum(r["eb_models"][m_eb]["tree_total_ll"] for r in results)
        tot_bic = sum(r["eb_models"][m_eb]["bic"] for r in results)
        tot_aicc = sum(r["eb_models"][m_eb]["aicc"] for r in results)
        tot_k = sum(r["eb_models"][m_eb]["n_params"] for r in results)
        chs = [r["eb_models"][m_eb]["sister_cherry"] for r in results]
        n_all = sum(c["n_pairs"] for c in chs)
        n_va = sum(c["n_var_aa_pairs"] for c in chs)
        r3_wins_ll = sum(1 for r in results if r3_by_gid[r["gene_id"]]["tree_total_ll"] > r["eb_models"][m_eb]["tree_total_ll"])
        r3_wins_bic = sum(1 for r in results if r3_by_gid[r["gene_id"]]["bic"] < r["eb_models"][m_eb]["bic"])
        r3_wins_aicc = sum(1 for r in results if r3_by_gid[r["gene_id"]]["aicc"] < r["eb_models"][m_eb]["aicc"])
        eb_agg[m_eb] = {
            "mean_free_params_per_gene": tot_k / len(results),
            "total_tree_ll": tot_ll,
            "corpus_tree_ll_per_codon": tot_ll / tot_L,
            "total_bic": tot_bic,
            "total_aicc": tot_aicc,
            "delta_bic_r3_minus_eb": b100["aggregate_models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["total_bic"] - tot_bic,
            "delta_aicc_r3_minus_eb": b100["aggregate_models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["total_aicc"] - tot_aicc,
            "r3_wins_tree_ll_of_100": r3_wins_ll,
            "r3_wins_bic_of_100": r3_wins_bic,
            "r3_wins_aicc_of_100": r3_wins_aicc,
            "sister_cherry_all_cond_ll": sum(c["cond_ll_total"] for c in chs) / n_all,
            "sister_cherry_var_aa_cond_ll": sum(c["var_aa_cond_ll_total"] for c in chs) / n_va,
            "mean_runtime_sec_per_gene": float(np.mean([r["eb_models"][m_eb]["runtime_sec"] for r in results])),
        }

    # Aggregate Disjoint Held-Out Clade LCO on 100 test genes
    tot_n_out = sum(r["lco_heldout_clade"]["n_out_obs"] for r in results)
    lco_test100 = {
        "total_heldout_clade_codons": tot_n_out,
        "rung2a_lco_ll_per_codon": sum(r["lco_heldout_clade"]["r2a_ll"] for r in results) / tot_n_out,
        "eb_dirichlet_2p_lco_ll_per_codon": sum(r["lco_heldout_clade"]["eb2_ll"] for r in results) / tot_n_out,
        "eb_dirichlet_5p_lco_ll_per_codon": sum(r["lco_heldout_clade"]["eb5_ll"] for r in results) / tot_n_out,
        "rung3_lco_ll_per_codon": sum(r["lco_heldout_clade"]["r3_ll"] for r in results) / tot_n_out,
        "r3_beats_eb2_lco_genes_of_100": sum(1 for r in results if r["lco_heldout_clade"]["r3_ll"] > r["lco_heldout_clade"]["eb2_ll"]),
        "r3_beats_eb5_lco_genes_of_100": sum(1 for r in results if r["lco_heldout_clade"]["r3_ll"] > r["lco_heldout_clade"]["eb5_ll"]),
    }

    # Aggregate Rung 4 1-body vs dynamic epistasis decomposition + ESS by stratum + W_cherry on 100 test genes
    n_ch_pairs = sum(r["r4_decomposition"]["n_cherry_pairs"] for r in results)
    d_r4 = sum(r["r4_decomposition"]["r4_total_delta_nats"] for r in results)
    d_mf = sum(r["r4_decomposition"]["onebody_mf_rho_delta_nats"] for r in results)
    d_med = sum(r["r4_decomposition"]["onebody_medoid_delta_nats"] for r in results)
    ess_all = [x for r in results for x in r["r4_decomposition"]["ess_by_stratum"]["all"]]
    ess_sh = [x for r in results for x in r["r4_decomposition"]["ess_by_stratum"]["shallow"]]
    ess_md = [x for r in results for x in r["r4_decomposition"]["ess_by_stratum"]["medium"]]
    ess_dp = [x for r in results for x in r["r4_decomposition"]["ess_by_stratum"]["deep"]]

    w_ch_all = np.array([x for r in results for x in r["r4_decomposition"]["w_cherry_vals"]], dtype=np.float64)
    w_sh_all = np.array([x for r in results for x in r["r4_decomposition"]["w_cherry_shuf"]], dtype=np.float64)
    w_wil_p = float(wilcoxon(w_ch_all[np.abs(w_ch_all) > 1e-12]).pvalue)
    w_sh_p = float(wilcoxon(w_sh_all[np.abs(w_sh_all) > 1e-12]).pvalue)
    w_t_p = float(ttest_1samp(w_ch_all, 0.0).pvalue)

    r4_decomp_summary = {
        "n_genes": len(results),
        "n_cherries": len(ess_all),
        "n_cherry_codon_pairs": n_ch_pairs,
        "r4_total_delta_nats": d_r4,
        "r4_total_delta_per_cherry_codon": d_r4 / n_ch_pairs,
        "onebody_mf_rho_delta_nats": d_mf,
        "onebody_mf_rho_delta_per_cherry_codon": d_mf / n_ch_pairs,
        "onebody_medoid_delta_nats": d_med,
        "onebody_medoid_delta_per_cherry_codon": d_med / n_ch_pairs,
        "dynamic_epistasis_over_mf_rho_nats": d_r4 - d_mf,
        "dynamic_epistasis_over_mf_rho_per_cherry_codon": (d_r4 - d_mf) / n_ch_pairs,
        "dynamic_epistasis_over_medoid_nats": d_r4 - d_med,
        "dynamic_epistasis_over_medoid_per_cherry_codon": (d_r4 - d_med) / n_ch_pairs,
        "n_genes_r4_beats_r3": sum(1 for r in results if r["r4_decomposition"]["r4_total_delta_nats"] > 0.0),
        "n_genes_r4_beats_onebody_mf_rho": sum(1 for r in results if r["r4_decomposition"]["dynamic_epistasis_over_mf_rho_nats"] > 0.0),
        "n_genes_r4_beats_onebody_medoid": sum(1 for r in results if r["r4_decomposition"]["dynamic_epistasis_over_medoid_nats"] > 0.0),
        "ess_of_64_by_stratum": {
            "all": {"n_cherries": len(ess_all), "mean": float(np.mean(ess_all)), "median": float(np.median(ess_all)), "p10": float(np.percentile(ess_all, 10))},
            "shallow_le_015": {"n_cherries": len(ess_sh), "mean": float(np.mean(ess_sh)), "median": float(np.median(ess_sh)), "p10": float(np.percentile(ess_sh, 10))},
            "medium_015_to_035": {"n_cherries": len(ess_md), "mean": float(np.mean(ess_md)), "median": float(np.median(ess_md)), "p10": float(np.percentile(ess_md, 10))},
            "deep_gt_035": {"n_cherries": len(ess_dp), "mean": float(np.mean(ess_dp)), "median": float(np.median(ess_dp)), "p10": float(np.percentile(ess_dp, 10))},
        },
        "sister_cherry_chimera_cosubstitution_work_W_cherry": {
            "n_cosubstituting_active_edge_events": int(w_ch_all.size),
            "mean_nats": float(np.mean(w_ch_all)),
            "median_nats": float(np.median(w_ch_all)),
            "frac_positive": float(np.mean(w_ch_all > 0.0)),
            "wilcoxon_two_sided_p": w_wil_p,
            "ttest_two_sided_p": w_t_p,
            "permuted_partner_null_mean_nats": float(np.mean(w_sh_all)),
            "permuted_partner_null_wilcoxon_p": w_sh_p,
        },
    }

    # Export 12,795-gene manifest + HyphAeon [24] pretraining overlap audit
    overlap_audit = export_splits_manifest_and_audit(
        SCRATCH / "_hyphaeon_pretrain_genes.txt",
        SCRATCH / "toga_manifest.json.gz",
        ROOT / "hyphaeon_gen_toga" / "splits_30pct.json",
        b100_p,
    )

    out_payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "checkpoint_constants": {
            "calib": {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in cal.items()},
            "m_max": m_max,
            "tau0_learned_rung3": tau0_learned,
            "r4_cfg": r4_cfg,
        },
        "eb_calibration_train64_val64": eb_calib,
        "eb_test100_aggregate": eb_agg,
        "eb_vs_rung3_test100_disjoint_lco": lco_test100,
        "rung4_test100_decomposition_and_stratum_ess": r4_decomp_summary,
        "hyphaeon_v1_pretraining_overlap_audit": overlap_audit,
    }

    out_json = PAPER_DIR / "data" / "eval_100gene_bars_controls.json"
    dump_strict_json(out_payload, out_json)
    print("\n================ BARS 100-GENE CONTROLS SUMMARY ================", flush=True)
    print(json.dumps(out_payload, indent=2), flush=True)
    print(f"SAVED {out_json} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
