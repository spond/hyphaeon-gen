#!/usr/bin/env python3
"""Targeted empirical controls addressing all benchmark verification controls:
  1. Block 1 (`k4_midpoint_nj_vs_leaf_ref_acl_audit`):
     - Re-extracts K = 4 dispersed ESM-2 (650M) masked-marginal profiles on TPK1, FOXP3,
       and all 100 unseen test genes (78 clusters) to measure exact wall-clock K = 4 ESM-2
       extraction runtime and compare leaf-referenced ACL pooling (N_eff ~ 1.06) vs.
       midpoint-rooted Neighbor-Joining K = 4 pooling (N_eff ~ 3-4) on:
         * Full-tree Felsenstein LogL/codon (Rung 2a & Rung 3)
         * Disjoint Sister-Cherry Var-AA conditional LogL (Rung 2a & Rung 3)
         * Strictly split-first context-only LCO_strict (78-cluster bootstrap)
         * Variant ranking (TPK1 DMS rho, FOXP3 & Test-100 unseen ClinVar AUROC)
  2. Block 2 (`lco_dynamic_epistasis_diagnosis`):
     - Diagnoses negative corpus DeltaL_dyn (-9,867.5 nats at M = 12 in LCO-1129) on a
       100-gene subset across M in {12, 64, 256} bridges, separating:
         * Distance strata (shallow d <= 0.15, medium 0.15 < d <= 0.35, deep d > 0.35)
         * Observed leaf-to-leaf sister pairs vs. stratified held-out leaf-to-leaf pairs (zero ancestor imputation)
         * K = 1 central-medoid vs. K = 4 dispersed-medoid 1-body baselines
  3. Block 3 (`cpd_exact_1e12_tolerance_reconciliation`):
     - Runs 100% carrier-free CPD reconciliation with mutually exclusive 10^-12-tolerance
       partitions (pos + neg + zero == n_cpds) and mask accounting (total vs. testable).
  4. Block 4 (`proteingym_matched_official_comparators`):
     - Aggregates official ProteinGym v1.3 per-assay Spearman CSV across exact matched
       All-69, Dev-22, Holdout-47, Strict TOGA+v1-Disjoint-27, and Non-mammalian-46 cohorts,
       plus 5,000-rep Holdout-47 hierarchical bootstrap CIs for HyphAeon-Gen models.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import importlib
import json
import math
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import ttest_1samp, wilcoxon

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = (
    PAPER_DIR.parent
    if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir()
    else (PAPER_DIR.parent / "hyphaeon-gen")
)
ROOT = REPO_ROOT.parent

for _p in (SCRIPTS_DIR, REPO_ROOT / "src", PAPER_DIR / "provenance_scripts"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _paper_contracts import dump_strict_json, load_strict_json, preflight_require_paths  # noqa: E402
from hyphaeon_gen.esm2_priors import infer_medoids_esm2_fp32, load_esm2_650m_context  # noqa: E402
from hyphaeon_gen.inference import load_hyphaeon_gen, prepare_alignment_bundle  # noqa: E402
from hyphaeon_gen.primitives import (  # noqa: E402
    AA_ORDER,
    AA_TO_IDX,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_site_acl_tree_weights,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    sample_lco_clade_split,
    select_k_dispersed_medoids,
)
from run_tpk1_mg94_ladder import auroc_score  # noqa: E402


def _init_helpers(toga_root: Path):
    for _cand in (
        toga_root / "aeon_src",
        toga_root / "v4_overnight" / "m2",
        toga_root / "v4_overnight" / "m3",
        toga_root / "v4_overnight",
        toga_root / "v4",
        toga_root / "v4_rank6_distill",
        PAPER_DIR / "provenance_scripts",
    ):
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
    m2_base = importlib.import_module("run_100gene_phylo_baselines_m2")
    s3_mod = importlib.import_module("m3_eval_sparsej_all")
    s2b_mod = importlib.import_module("m3_v4_step2b_train_rung4")
    tr4_mod = importlib.import_module("m3_train_rung4_sparsej")
    sw_mod = importlib.import_module("eval_methodology_sensitivity_controls")
    sw_mod._ensure_external_helpers(toga_root)
    r6p_mod = importlib.import_module("rank6_distill_primitives")
    r6p_mod.install_numpy_pickle_shim()
    return m2_base, s3_mod, s2b_mod, tr4_mod, sw_mod, r6p_mod


def _pool_k4_raw(
    logp_list: List[np.ndarray],
    v_cols_list: List[np.ndarray],
    w_site_med: np.ndarray,
    L: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool K=4 per-medoid ESM-2 log-probs under arbitrary sitewise weights [L, K]."""
    K = len(logp_list)
    f_mapped = np.zeros((K, L, 20), dtype=np.float64)
    has_any = np.zeros(L, dtype=bool)
    for k_i in range(K):
        vi = v_cols_list[k_i]
        if vi.size > 0:
            f_mapped[k_i, vi, :] = logp_list[k_i].astype(np.float64)
            has_any[vi] = True
    f_bar = np.einsum("lk,kla->la", w_site_med, f_mapped)
    f_bar = f_bar - scipy_logsumexp(f_bar, axis=-1, keepdims=True)
    var_esm = np.einsum("lk,kla->la", w_site_med, (f_mapped - f_bar[None, :, :]) ** 2)
    sigma_esm = np.sqrt(np.maximum(var_esm, 0.0) + 1e-8) - math.sqrt(1e-8)
    if np.any(~has_any):
        f_bar[~has_any] = -math.log(20.0)
        sigma_esm[~has_any] = 0.0
    return f_bar.astype(np.float32), sigma_esm.astype(np.float32), w_site_med


def _fit_rung2a_mle(
    m2_base,
    cod: np.ndarray,
    dmat: np.ndarray,
    f_esm: np.ndarray,
    cal: Dict[str, Any],
    beta_prior_init: Optional[float] = None,
    m_max: float = 15.0,
) -> Dict[str, Any]:
    """Fit per-gene Rung 2a (beta_0, omega_0, lambda) on fixed tree + corpus (kappa, delta2, delta3)."""
    L, N = cod.shape
    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    log_pi_aa = np.log(np.maximum(pi_aa, 1e-12))
    w_esm = f_esm.astype(np.float64) - log_pi_aa[None, :]
    w_esm -= w_esm.mean(axis=-1, keepdims=True)

    _, Qs, Qn, _ = build_multihit_qmut(
        pi_pos, pi_cf, kappa=float(cal["kappa_0"]), delta_2h=float(cal["delta_2h"]), delta_3h=float(cal["delta_3h"])
    )
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat.astype(np.float64), enc_codons=cod)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    cherries = m2_base.extract_sister_cherries_from_nj(ch_map, N, dmat.astype(np.float64))
    leaf_liks = m2_base.prepare_nj_leaf_liks_f64(cod)
    ones_L = np.ones(L, dtype=np.float64)

    def _eval(b0: float, o0: float, lam: float) -> float:
        Qb, pib, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, b0 * w_esm, ones_L, np.full(L, o0), m_max=m_max)
        sq, isq, ev, vc = m2_base.eigh_site_batch_f64(Qb, pib)
        return float(m2_base.felsenstein_heterog_from_eigh_f64(pib, sq, isq, ev, vc, lam, leaf_liks, tree_spec).sum())

    b_init = float(beta_prior_init if beta_prior_init is not None else cal["beta_0"])
    x0 = np.array([b_init, math.log(float(cal["omega_0"])), math.log(1.0)], dtype=np.float64)
    res = minimize(
        lambda x: -_eval(
            float(np.clip(x[0], 0.01, 4.0)),
            math.exp(float(np.clip(x[1], -6.0, 2.5))),
            math.exp(float(np.clip(x[2], -3.0, 3.0))),
        ),
        x0,
        method="Nelder-Mead",
        options={"maxiter": 45, "xatol": 1e-3, "fatol": 1e-2},
    )
    b_hat = float(np.clip(res.x[0], 0.01, 4.0))
    o_hat = math.exp(float(np.clip(res.x[1], -6.0, 2.5)))
    l_hat = math.exp(float(np.clip(res.x[2], -3.0, 3.0)))
    w2a = b_hat * w_esm
    Qb, pib, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, w2a, ones_L, np.full(L, o_hat), m_max=m_max)
    sq, isq, ev, vc = m2_base.eigh_site_batch_f64(Qb, pib)
    ll = float(m2_base.felsenstein_heterog_from_eigh_f64(pib, sq, isq, ev, vc, l_hat, leaf_liks, tree_spec).sum())
    ch = m2_base.eval_sister_cherries_site_indep_f64(pib, sq, isq, ev, vc, l_hat, cod, cherries)
    return {
        "beta_0": b_hat,
        "omega_0": o_hat,
        "lambda": l_hat,
        "tree_ll": ll,
        "n_obs": int(np.sum(cod < 61)),
        "cherry_var_aa_total": float(ch["var_aa_cond_ll_total"]),
        "cherry_n_var_aa": int(ch["n_var_aa_pairs"]),
        "w_site": w2a,
    }


def _fit_rung2a_1p(
    m2_base,
    cod: np.ndarray,
    dmat: np.ndarray,
    f_esm: np.ndarray,
    cal: Dict[str, Any],
    m_max: float = 15.0,
) -> Dict[str, Any]:
    """Evaluate calibrated zero-shot Rung 2a (fixed beta_0, omega_0; 1-scalar lambda MLE on tree)."""
    L, N = cod.shape
    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    log_pi_aa = np.log(np.maximum(pi_aa, 1e-12))
    w_esm = f_esm.astype(np.float64) - log_pi_aa[None, :]
    w_esm -= w_esm.mean(axis=-1, keepdims=True)
    w2a = float(cal["beta_0"]) * w_esm
    o_vec = np.full(L, float(cal["omega_0"]), dtype=np.float64)

    _, Qs, Qn, _ = build_multihit_qmut(
        pi_pos, pi_cf, kappa=float(cal["kappa_0"]), delta_2h=float(cal["delta_2h"]), delta_3h=float(cal["delta_3h"])
    )
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat.astype(np.float64), enc_codons=cod)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    cherries = m2_base.extract_sister_cherries_from_nj(ch_map, N, dmat.astype(np.float64))
    leaf_liks = m2_base.prepare_nj_leaf_liks_f64(cod)
    Qb, pib, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, w2a, np.ones(L, dtype=np.float64), o_vec, m_max=m_max)
    sq, isq, ev, vc = m2_base.eigh_site_batch_f64(Qb, pib)
    r_lam = minimize_scalar(
        lambda lc: -float(m2_base.felsenstein_heterog_from_eigh_f64(pib, sq, isq, ev, vc, math.exp(float(lc)), leaf_liks, tree_spec).sum()),
        bounds=(math.log(0.05), math.log(15.0)),
        method="bounded",
        options={"xatol": 1e-4, "maxiter": 40},
    )
    lam = math.exp(float(r_lam.x))
    ll = -float(r_lam.fun)
    ch = m2_base.eval_sister_cherries_site_indep_f64(pib, sq, isq, ev, vc, lam, cod, cherries)
    return {
        "lambda": lam,
        "tree_ll": ll,
        "n_obs": int(np.sum(cod < 61)),
        "cherry_var_aa_total": float(ch["var_aa_cond_ll_total"]),
        "cherry_n_var_aa": int(ch["n_var_aa_pairs"]),
        "w_site": w2a,
    }


def _fit_rung3_1p_from_arrays(
    m2_base,
    cod: np.ndarray,
    dmat: np.ndarray,
    w_r3: np.ndarray,
    a_r3: np.ndarray,
    o_r3: np.ndarray,
    cal: Dict[str, Any],
    m_max: float = 15.0,
) -> Dict[str, Any]:
    """Run 1-scalar lambda MLE + sister-cherry evaluation on full tree from pre-encoded Rung 3 arrays."""
    _, N = cod.shape
    pi_pos, pi_cf, _ = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    _, Qs, Qn, _ = build_multihit_qmut(
        pi_pos, pi_cf, kappa=float(cal["kappa_0"]), delta_2h=float(cal["delta_2h"]), delta_3h=float(cal["delta_3h"])
    )
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat.astype(np.float64), enc_codons=cod)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    cherries = m2_base.extract_sister_cherries_from_nj(ch_map, N, dmat.astype(np.float64))
    leaf_liks = m2_base.prepare_nj_leaf_liks_f64(cod)

    Qb, pib, _ = m2_base.build_site_ctmc_batch_f64(Qs, Qn, pi_cf, w_r3, a_r3, o_r3, m_max=m_max)
    sq, isq, ev, vc = m2_base.eigh_site_batch_f64(Qb, pib)
    r_lam = minimize_scalar(
        lambda lc: -float(m2_base.felsenstein_heterog_from_eigh_f64(pib, sq, isq, ev, vc, math.exp(float(lc)), leaf_liks, tree_spec).sum()),
        bounds=(math.log(0.05), math.log(15.0)),
        method="bounded",
        options={"xatol": 1e-4, "maxiter": 40},
    )
    lam = math.exp(float(r_lam.x))
    ll = -float(r_lam.fun)
    ch = m2_base.eval_sister_cherries_site_indep_f64(pib, sq, isq, ev, vc, lam, cod, cherries)
    return {
        "lambda": lam,
        "tree_ll": ll,
        "n_obs": int(np.sum(cod < 61)),
        "cherry_var_aa_total": float(ch["var_aa_cond_ll_total"]),
        "cherry_n_var_aa": int(ch["n_var_aa_pairs"]),
        "w_site": w_r3,
    }


def _fit_rung3_1p(
    m2_base,
    r3_model,
    cod: np.ndarray,
    aas: np.ndarray,
    dmat: np.ndarray,
    f_esm: np.ndarray,
    sigma_esm: np.ndarray,
    cal: Dict[str, Any],
    device: torch.device,
    m_max: float = 15.0,
) -> Dict[str, Any]:
    """Run zero-shot Rung 3 encoder + 1-scalar lambda MLE on full tree."""
    _, _, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    log_pi_aa = np.log(np.maximum(pi_aa, 1e-12)).astype(np.float32)
    with torch.inference_mode():
        enc = r3_model.encode_clade(
            cod, aas, dmat,
            torch.from_numpy(f_esm.astype(np.float32)),
            torch.from_numpy(sigma_esm.astype(np.float32)),
            torch.from_numpy(log_pi_aa),
        )
    return _fit_rung3_1p_from_arrays(
        m2_base,
        cod,
        dmat,
        enc["w_site"].cpu().numpy().astype(np.float64),
        enc["alpha_site"].cpu().numpy().astype(np.float64),
        enc["omega_e"].cpu().numpy().astype(np.float64),
        cal,
        m_max=m_max,
    )


def _extract_lco_strict_ctx_arrays(
    sw_mod,
    r3_model,
    esm_ctx: dict,
    gid: str,
    cod: np.ndarray,
    aas: np.ndarray,
    dmat: np.ndarray,
    cal: Dict[str, Any],
    device: torch.device,
    lp_cache: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Precompute strictly split-first LCO_strict context ESM-2 & Rung 3 arrays (PyTorch/MPS step)."""
    L, N = cod.shape
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat.astype(np.float64), enc_codons=cod)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    seed = int(hashlib.md5(gid.encode("utf-8")).hexdigest()[:8], 16)
    in_idx, out_idx = sample_lco_clade_split(
        tree_spec, dmat.astype(np.float64), np.random.default_rng(seed), n_in_min=36, n_in_max=36, n_out_min=12, n_out_max=16
    )
    cod_in = cod[:, in_idx]
    aas_in = aas[:, in_idx]
    dmat_in = dmat[np.ix_(in_idx, in_idx)]
    pi_pos_in, pi_cf_in, pi_aa_in = compute_empirical_cf3x4(cod_in, pseudocount=1e-3)
    log_pi_aa_in = np.log(np.maximum(pi_aa_in, 1e-12)).astype(np.float32)
    _, Qs_in, Qn_in, _ = build_multihit_qmut(
        pi_pos_in, pi_cf_in, kappa=float(cal["kappa_0"]), delta_2h=float(cal["delta_2h"]), delta_3h=float(cal["delta_3h"])
    )
    chosen = select_k_dispersed_medoids(dmat_in.astype(np.float64), cod_in, k=min(4, cod_in.shape[1]))
    K = len(chosen)
    med_valid = np.zeros((L, K), dtype=bool)
    seqs = []
    v_cols = []
    orig_meds = [int(in_idx[int(lt)]) for lt in chosen]
    for ki, lt in enumerate(chosen):
        ca = aas_in[:, int(lt)]
        vi = np.nonzero(ca < 20)[0]
        v_cols.append(vi)
        med_valid[vi, ki] = True
        seqs.append("".join(AA_ORDER[int(a)] for a in ca[vi]))
    lp_list: List[Optional[np.ndarray]] = [None] * K
    miss_ks: List[int] = []
    for ki, ot in enumerate(orig_meds):
        if lp_cache is not None and ot in lp_cache:
            lp_list[ki] = lp_cache[ot]
        else:
            miss_ks.append(ki)
    if miss_ks:
        lp_miss, _ = infer_medoids_esm2_fp32(esm_ctx, f"{gid}_ctx", [seqs[ki] for ki in miss_ks], device, pad_64=True)
        for j, ki in enumerate(miss_ks):
            lp_list[ki] = lp_miss[j]
            if lp_cache is not None:
                lp_cache[orig_meds[ki]] = lp_miss[j]
    lp_list_nn = [lp for lp in lp_list if lp is not None]
    d_sub = dmat_in[np.ix_(chosen, chosen)].astype(np.float64)
    c_sub = cod_in[:, chosen]

    w_leaf = compute_site_acl_tree_weights(d_sub, med_valid, eps_rel=0.02, enc_codons=c_sub)
    w_mid = sw_mod.compute_midpoint_nj_acl_weights(d_sub, med_valid, eps_rel=0.02, enc_codons=c_sub)
    w_leaf[~med_valid.any(axis=1)] = 0.0
    w_mid[~med_valid.any(axis=1)] = 0.0

    b0 = float(cal["beta_0"])
    arrs: Dict[str, Any] = {}
    for label, w_pool in (("leaf_ref", w_leaf), ("mid_nj", w_mid)):
        f_b, sig_b, _ = _pool_k4_raw(lp_list_nn, v_cols, w_pool, L)
        w2a = b0 * sw_mod.compute_w_esm_np(f_b, pi_aa_in)
        with torch.inference_mode():
            enc = r3_model.encode_clade(
                cod_in, aas_in, dmat_in, torch.from_numpy(f_b), torch.from_numpy(sig_b), torch.from_numpy(log_pi_aa_in)
            )
        arrs[label] = {
            "w2a": w2a,
            "w_r3": enc["w_site"].cpu().numpy().astype(np.float64),
            "a_r3": enc["alpha_site"].cpu().numpy().astype(np.float64),
            "o_r3": enc["omega_e"].cpu().numpy().astype(np.float64),
        }
    return {
        "L": L,
        "N": N,
        "in_idx": in_idx,
        "out_idx": out_idx,
        "tree_spec": tree_spec,
        "Qs_in": Qs_in,
        "Qn_in": Qn_in,
        "pi_cf_in": pi_cf_in,
        "n_out_obs": max(1, int(np.sum(cod[:, out_idx] < 61))),
        "arrs": arrs,
    }


def _eval_lco_strict_from_ctx_arrays(
    m2_base,
    sw_mod,
    cod: np.ndarray,
    ctx_arr: Dict[str, Any],
    cal: Dict[str, Any],
    m_max: float = 15.0,
) -> Dict[str, Any]:
    """Evaluate strictly split-first LCO_strict Felsenstein likelihoods from precomputed arrays (thread-safe NumPy)."""
    L = int(ctx_arr["L"])
    N = int(ctx_arr["N"])
    base_ll = m2_base.prepare_nj_leaf_liks_f64(cod)
    in_m = np.zeros(N, dtype=bool)
    in_m[ctx_arr["in_idx"]] = True
    sub_m = in_m.copy()
    sub_m[ctx_arr["out_idx"]] = True
    ll_in = np.where(in_m[:, None, None], base_ll, 1.0)
    ll_sub = np.where(sub_m[:, None, None], base_ll, 1.0)

    c_cal = float(cal["c_tree"])
    ones_L = np.ones(L, dtype=np.float64)
    out: Dict[str, Any] = {"n_out_obs": int(ctx_arr["n_out_obs"])}
    for label in ("leaf_ref", "mid_nj"):
        ar = ctx_arr["arrs"][label]
        out[f"{label}_r2a_lco"] = float(
            sw_mod.eval_lco_cond_ll_f64(
                ar["w2a"], ones_L, ones_L, c_cal, ctx_arr["Qs_in"], ctx_arr["Qn_in"], ctx_arr["pi_cf_in"],
                ll_sub, ll_in, ctx_arr["tree_spec"], m_max=m_max,
            )
        )
        out[f"{label}_r3_lco"] = float(
            sw_mod.eval_lco_cond_ll_f64(
                ar["w_r3"], ar["a_r3"], ar["o_r3"], c_cal, ctx_arr["Qs_in"], ctx_arr["Qn_in"], ctx_arr["pi_cf_in"],
                ll_sub, ll_in, ctx_arr["tree_spec"], m_max=m_max,
            )
        )
    return out


def run_block1_k4_midpoint_nj_vs_leaf_ref(
    m2_base,
    s3_mod,
    sw_mod,
    r3_model,
    r4_head,
    cal: Dict[str, Any],
    r4_cfg: Dict[str, Any],
    m_max: float,
    t100_npz_p: Path,
    b100_json_p: Path,
    manifest_gz_p: Path,
    clinvar_p: Path,
    esm_ctx: dict,
    device: torch.device,
) -> Dict[str, Any]:
    print("=== [Block 1] K=4 ESM-2 Extraction Timing & Leaf-Ref vs Midpoint-NJ Pooling Audit ===", flush=True)
    AA3_TO_1 = s3_mod.AA3_TO_1
    P_MISSENSE_RE = s3_mod.P_MISSENSE_RE

    # Parse ClinVar variants for Test-100 genes using hg38_full_aa from manifest.json.gz
    b100 = json.loads(b100_json_p.read_text(encoding="utf-8"))
    per_g100 = b100["per_gene"]
    test100_gids = {str(g["gene_id"]) for g in per_g100}
    with gzip.open(manifest_gz_p, "rt", encoding="utf-8") as fh:
        dman_all = json.load(fh)
    man_by_gid = {
        str(gm["gene_id"]): gm
        for sh in dman_all["shards"]
        for gm in sh["genes"]
        if str(gm["gene_id"]) in test100_gids
    }

    by_sym: Dict[str, List[dict]] = defaultdict(list)
    for gid, gm in man_by_gid.items():
        if "#" in gid:
            _, sym = gid.split("#", 1)
            by_sym[sym].append(gm)

    cv_by_gid: Dict[str, Dict[Tuple[int, int], int]] = defaultdict(dict)
    z100 = np.load(t100_npz_p, allow_pickle=False)
    pos_maps: Dict[str, Dict[int, int]] = {}
    models_cpu = {
        "r3_model": r3_model,
        "r4_head": r4_head,
        "calib": cal,
        "r4_cfg": r4_cfg,
        "m_max": m_max,
        "device": torch.device("cpu"),
    }
    for g in per_g100:
        gid = str(g["gene_id"])
        bidx = int(g["bundle_idx"])
        cpos = z100[f"g{bidx:03d}_core_hg38_pos"].astype(np.int64)
        pos_maps[gid] = {int(pv): ci for ci, pv in enumerate(cpos)}

    with gzip.open(clinvar_p, "rt", errors="replace") as f:
        hdr = f.readline().lstrip("#").rstrip("\n").split("\t")
        col = {k: i for i, k in enumerate(hdr)}
        i_t, i_n, i_s, i_sig, i_asm, i_rev = col["Type"], col["Name"], col["GeneSymbol"], col["ClinicalSignificance"], col["Assembly"], col["ReviewStatus"]
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= i_rev or parts[i_asm] != "GRCh38" or parts[i_t] != "single nucleotide variant":
                continue
            sym = parts[i_s]
            if sym not in by_sym:
                continue
            rev = parts[i_rev]
            if "criteria provided," not in rev or "conflicting" in rev.lower():
                continue
            sig = parts[i_sig]
            lbl = 1 if sig in ("Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic") else (0 if sig in ("Benign", "Likely benign", "Benign/Likely benign") else -1)
            if lbl < 0:
                continue
            m = P_MISSENSE_RE.search(parts[i_n])
            if m is None:
                continue
            r1, a1 = AA3_TO_1.get(m.group(1)), AA3_TO_1.get(m.group(3))
            if r1 is None or a1 is None or r1 == a1:
                continue
            pos0 = int(m.group(2)) - 1
            for gm in by_sym[sym]:
                gid = str(gm["gene_id"])
                seq = gm["hg38_full_aa"]
                if 0 <= pos0 < len(seq) and seq[pos0] == r1 and pos0 in pos_maps[gid]:
                    ci = pos_maps[gid][pos0]
                    ai = AA_TO_IDX[a1]
                    prev = cv_by_gid[gid].get((ci, ai))
                    cv_by_gid[gid][(ci, ai)] = lbl if prev is None else (lbl if prev == lbl else -1)
                    break

    def _run_gene_k4_pair(gid: str, cod: np.ndarray, aas: np.ndarray, dmat: np.ndarray, warm: bool = False, lp_cache: Optional[Dict[int, np.ndarray]] = None):
        L, N = cod.shape
        chosen = select_k_dispersed_medoids(dmat.astype(np.float64), cod, k=min(4, N))
        K = len(chosen)
        med_valid = np.zeros((L, K), dtype=bool)
        seqs, v_cols = [], []
        for ki, lt in enumerate(chosen):
            ca = aas[:, int(lt)]
            vi = np.nonzero(ca < 20)[0]
            v_cols.append(vi)
            med_valid[vi, ki] = True
            seqs.append("".join(AA_ORDER[int(a)] for a in ca[vi]))
        t0_e = time.perf_counter()
        lp_list, _ = infer_medoids_esm2_fp32(esm_ctx, gid, seqs, device, pad_64=True)
        if torch.backends.mps.is_available() and device.type == "mps":
            torch.mps.synchronize()
        dt_esm = time.perf_counter() - t0_e
        if lp_cache is not None:
            for ki, lt in enumerate(chosen):
                lp_cache[int(lt)] = lp_list[ki]

        d_sub = dmat[np.ix_(chosen, chosen)].astype(np.float64)
        c_sub = cod[:, chosen]
        w_leaf = compute_site_acl_tree_weights(d_sub, med_valid, eps_rel=0.02, enc_codons=c_sub)
        w_mid = sw_mod.compute_midpoint_nj_acl_weights(d_sub, med_valid, eps_rel=0.02, enc_codons=c_sub)
        w_leaf[~med_valid.any(axis=1)] = 0.0
        w_mid[~med_valid.any(axis=1)] = 0.0

        v_leaf = compute_site_acl_tree_weights(d_sub, np.ones((1, K), dtype=bool), eps_rel=0.02, enc_codons=c_sub)[0]
        v_mid = sw_mod.compute_midpoint_nj_acl_weights(d_sub, np.ones((1, K), dtype=bool), eps_rel=0.02, enc_codons=c_sub)[0]
        neff_g_leaf = float(1.0 / np.sum(v_leaf ** 2))
        neff_g_mid = float(1.0 / np.sum(v_mid ** 2))
        has_any = med_valid.any(axis=1)
        neff_s_leaf = float(np.mean(1.0 / np.maximum(np.sum(w_leaf[has_any] ** 2, axis=1), 1e-12)))
        neff_s_mid = float(np.mean(1.0 / np.maximum(np.sum(w_mid[has_any] ** 2, axis=1), 1e-12)))

        f_leaf, sig_leaf, _ = _pool_k4_raw(lp_list, v_cols, w_leaf, L)
        f_mid, sig_mid, _ = _pool_k4_raw(lp_list, v_cols, w_mid, L)
        return {
            "dt_esm": dt_esm if not warm else None,
            "neff_g_leaf": neff_g_leaf, "neff_g_mid": neff_g_mid,
            "neff_s_leaf": neff_s_leaf, "neff_s_mid": neff_s_mid,
            "v_leaf": v_leaf.tolist(), "v_mid": v_mid.tolist(),
            "f_leaf": f_leaf, "sig_leaf": sig_leaf,
            "f_mid": f_mid, "sig_mid": sig_mid,
        }

    # Warmup on TPK1 once so MPS graphs compile cleanly before timing
    tpk_b = prepare_alignment_bundle(
        str(REPO_ROOT / "examples" / "tpk1" / "tpk1_64mammals.fasta"),
        tree_path=str(REPO_ROOT / "examples" / "tpk1" / "tpk1_64mammals.nwk"),
        gene_id="TPK1",
    )
    _ = _run_gene_k4_pair("TPK1_warm", tpk_b["enc_codons"], tpk_b["enc_aas"], tpk_b["dist_mat"], warm=True)

    # Flagships TPK1 & FOXP3
    fox_b = prepare_alignment_bundle(
        str(REPO_ROOT / "examples" / "foxp3" / "foxp3_64mammals.fasta"),
        tree_path=str(REPO_ROOT / "examples" / "foxp3" / "foxp3_64mammals.nwk"),
        gene_id="FOXP3",
    )
    tpk_meta = json.loads((PAPER_DIR / "data" / "tpk1" / "tpk1_meta.json").read_text())
    fox_meta = json.loads((PAPER_DIR / "data" / "foxp3" / "foxp3_meta.json").read_text())

    flagships = {}
    for gname, gb, gmeta in (("tpk1", tpk_b, tpk_meta), ("foxp3", fox_b, fox_meta)):
        cod, aas, dmat = gb["enc_codons"], gb["enc_aas"], gb["dist_mat"]
        kp = _run_gene_k4_pair(gname.upper(), cod, aas, dmat)
        out_g = {
            "esm2_k4_sec": round(float(kp["dt_esm"]), 3),
            "leaf_ref_neff_global": round(kp["neff_g_leaf"], 4),
            "leaf_ref_neff_site": round(kp["neff_s_leaf"], 4),
            "midpoint_nj_neff_global": round(kp["neff_g_mid"], 4),
            "midpoint_nj_neff_site": round(kp["neff_s_mid"], 4),
            "midpoint_nj_weights": [round(float(x), 4) for x in kp["v_mid"]],
        }
        for label, fk, sk in (("leaf_ref", "f_leaf", "sig_leaf"), ("midpoint_nj", "f_mid", "sig_mid")):
            r2 = _fit_rung2a_mle(m2_base, cod, dmat, kp[fk], cal, m_max=m_max)
            r3 = _fit_rung3_1p(m2_base, r3_model, cod, aas, dmat, kp[fk], kp[sk], cal, device, m_max=m_max)
            # Variant score
            if gname == "tpk1":
                from scipy.stats import spearmanr
                p_r2 = np.array([r2["w_site"][int(v["core_idx"]), int(v["alt_idx"])] - r2["w_site"][int(v["core_idx"]), AA_TO_IDX[v["ref_aa"]]] for v in gmeta["proteingym"]])
                p_r3 = np.array([r3["w_site"][int(v["core_idx"]), int(v["alt_idx"])] - r3["w_site"][int(v["core_idx"]), AA_TO_IDX[v["ref_aa"]]] for v in gmeta["proteingym"]])
                y_v = np.array([float(v["dms_score"]) for v in gmeta["proteingym"]])
                var_r2 = float(spearmanr(p_r2, y_v).correlation)
                var_r3 = float(spearmanr(p_r3, y_v).correlation)
            else:
                lbl_cv = np.array([int(v["label"]) for v in gmeta["clinvar"]], dtype=np.int64)
                p_r2 = np.array([-(r2["w_site"][int(v["core_idx"]), int(v["alt_idx"])] - r2["w_site"][int(v["core_idx"]), AA_TO_IDX[v["ref_aa"]]]) for v in gmeta["clinvar"]])
                p_r3 = np.array([-(r3["w_site"][int(v["core_idx"]), int(v["alt_idx"])] - r3["w_site"][int(v["core_idx"]), AA_TO_IDX[v["ref_aa"]]]) for v in gmeta["clinvar"]])
                var_r2 = float(auroc_score(lbl_cv, p_r2))
                var_r3 = float(auroc_score(lbl_cv, p_r3))
            out_g[label] = {
                "r2a_tree_ll": round(r2["tree_ll"], 3),
                "r2a_var_aa": round(r2["cherry_var_aa_total"] / max(r2["cherry_n_var_aa"], 1), 4),
                "r2a_variant_score": round(var_r2, 4),
                "r3_tree_ll": round(r3["tree_ll"], 3),
                "r3_var_aa": round(r3["cherry_var_aa_total"] / max(r3["cherry_n_var_aa"], 1), 4),
                "r3_variant_score": round(var_r3, 4),
            }
        flagships[gname] = out_g

    # Test-100 full sweep + LCO_strict + ClinVar
    esm_times: List[float] = []
    neff_g_l, neff_g_m, neff_s_l, neff_s_m = [], [], [], []
    obs_tot, va_tot = 0, 0
    lco_obs_tot = 0
    acc = defaultdict(float)
    wins_mid_over_leaf_lco_r3 = 0
    cv_rows_l, cv_rows_m = [], []

    # Static-Medoid R4 accumulators on Test-100 matching eval_baseline_controls.py & step_d_sparsej_unified.json
    smed_acc = {
        k_mode: {
            "joint": 0.0, "cond": 0.0, "var_cod": 0.0, "var_aa": 0.0,
            "n_pairs": 0, "n_var_cod": 0, "n_var_aa": 0, "tree_ll": 0.0, "n_obs": 0,
            "st_va": {"shallow": 0.0, "medium": 0.0, "deep": 0.0},
            "st_va_n": {"shallow": 0, "medium": 0, "deep": 0},
            "st_all": {"shallow": 0.0, "medium": 0.0, "deep": 0.0},
            "st_all_n": {"shallow": 0, "medium": 0, "deep": 0},
        }
        for k_mode in ("at_lam_r3", "mle_1param")
    }

    pre_genes: List[Dict[str, Any]] = []
    t_b1_esm = time.perf_counter()
    for idx_g, g in enumerate(per_g100):
        gid = str(g["gene_id"])
        bidx = int(g["bundle_idx"])
        cod = z100[f"g{bidx:03d}_enc_codons"].astype(np.int64)
        aas = z100[f"g{bidx:03d}_enc_aas"].astype(np.int64)
        dmat = z100[f"g{bidx:03d}_dist_mat"].astype(np.float64)
        f_esm_z = z100[f"g{bidx:03d}_f_esm"].astype(np.float32)
        sig_esm_z = z100[f"g{bidx:03d}_sigma_esm"].astype(np.float32)
        e_s = z100[f"g{bidx:03d}_edge_src"].astype(np.int64)
        e_d = z100[f"g{bidx:03d}_edge_dst"].astype(np.int64)
        e_r = z100[f"g{bidx:03d}_edge_rev"].astype(np.int64)
        e_f = z100[f"g{bidx:03d}_edge_feat"].astype(np.float32)

        lp_cache_g: Dict[int, np.ndarray] = {}
        kp = _run_gene_k4_pair(gid, cod, aas, dmat, lp_cache=lp_cache_g)
        _, _, pi_aa_full = compute_empirical_cf3x4(cod, pseudocount=1e-3)
        log_pi_full = np.log(np.maximum(pi_aa_full, 1e-12)).astype(np.float32)
        with torch.inference_mode():
            enc_l = r3_model.encode_clade(
                cod, aas, dmat,
                torch.from_numpy(kp["f_leaf"].astype(np.float32)),
                torch.from_numpy(kp["sig_leaf"].astype(np.float32)),
                torch.from_numpy(log_pi_full),
            )
            enc_m = r3_model.encode_clade(
                cod, aas, dmat,
                torch.from_numpy(kp["f_mid"].astype(np.float32)),
                torch.from_numpy(kp["sig_mid"].astype(np.float32)),
                torch.from_numpy(log_pi_full),
            )
        ctx_arr = _extract_lco_strict_ctx_arrays(sw_mod, r3_model, esm_ctx, gid, cod, aas, dmat, cal, device, lp_cache=lp_cache_g)
        land_z = s3_mod.infer_full_gene_sparsej_landscape(
            cod, aas, dmat, f_esm_z, sig_esm_z, e_s, e_d, e_r, e_f, r3_model, r4_head, cal, r4_cfg, m_max, torch.device("cpu")
        )
        pre_genes.append({
            "gid": gid,
            "cod": cod,
            "aas": aas,
            "dmat": dmat,
            "dt_esm": float(kp["dt_esm"]),
            "neff_g_leaf": float(kp["neff_g_leaf"]),
            "neff_g_mid": float(kp["neff_g_mid"]),
            "neff_s_leaf": float(kp["neff_s_leaf"]),
            "neff_s_mid": float(kp["neff_s_mid"]),
            "f_leaf": kp["f_leaf"],
            "f_mid": kp["f_mid"],
            "r3_l_w": enc_l["w_site"].cpu().numpy().astype(np.float64),
            "r3_l_a": enc_l["alpha_site"].cpu().numpy().astype(np.float64),
            "r3_l_o": enc_l["omega_e"].cpu().numpy().astype(np.float64),
            "r3_m_w": enc_m["w_site"].cpu().numpy().astype(np.float64),
            "r3_m_a": enc_m["alpha_site"].cpu().numpy().astype(np.float64),
            "r3_m_o": enc_m["omega_e"].cpu().numpy().astype(np.float64),
            "ctx_arr": ctx_arr,
            "w_eff_medoid": land_z["w_eff_medoid"].astype(np.float64),
            "alpha_r3": land_z["alpha_r3"].astype(np.float64),
            "omega_r3": land_z["omega_r3"].astype(np.float64),
            "lam_r3_g": float(g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["params"]["lambda"]),
        })
        if (idx_g + 1) % 20 == 0 or (idx_g + 1) == len(per_g100):
            print(f"  [Block 1 MPS/NN] {idx_g + 1}/{len(per_g100)} genes extracted in {time.perf_counter() - t_b1_esm:.1f}s", flush=True)
    z100.close()

    def _fit_one_gene_cpu(rec: Dict[str, Any]) -> Dict[str, Any]:
        cod = rec["cod"]
        dmat = rec["dmat"]
        r2_l = _fit_rung2a_1p(m2_base, cod, dmat, rec["f_leaf"], cal, m_max=m_max)
        r2_m = _fit_rung2a_1p(m2_base, cod, dmat, rec["f_mid"], cal, m_max=m_max)
        r3_l = _fit_rung3_1p_from_arrays(m2_base, cod, dmat, rec["r3_l_w"], rec["r3_l_a"], rec["r3_l_o"], cal, m_max=m_max)
        r3_m = _fit_rung3_1p_from_arrays(m2_base, cod, dmat, rec["r3_m_w"], rec["r3_m_a"], rec["r3_m_o"], cal, m_max=m_max)
        lco = _eval_lco_strict_from_ctx_arrays(m2_base, sw_mod, cod, rec["ctx_arr"], cal, m_max=m_max)

        _, N_g = cod.shape
        rt_g, cm_g, nn_g = neighbor_joining_from_dist(dmat, enc_codons=cod)
        ts_g = compile_level_tree(rt_g, cm_g, N_g, nn_g)
        ch_g = m2_base.extract_sister_cherries_from_nj(cm_g, N_g, dmat)
        ll_g = m2_base.prepare_nj_leaf_liks_f64(cod)
        pi_pos_g, pi_cf_g, _ = compute_empirical_cf3x4(cod, pseudocount=1e-3)
        _, Qs_g, Qn_g, _ = build_multihit_qmut(
            pi_pos_g, pi_cf_g, kappa=float(cal["kappa_0"]), delta_2h=float(cal["delta_2h"]), delta_3h=float(cal["delta_3h"])
        )
        Qm_g, pim_g, _ = m2_base.build_site_ctmc_batch_f64(
            Qs_g, Qn_g, pi_cf_g, rec["w_eff_medoid"], rec["alpha_r3"], rec["omega_r3"], m_max=m_max
        )
        sqm_g, isqm_g, evm_g, vcm_g = m2_base.eigh_site_batch_f64(Qm_g, pim_g)
        res_lm = minimize_scalar(
            lambda lc: -float(m2_base.felsenstein_heterog_from_eigh_f64(pim_g, sqm_g, isqm_g, evm_g, vcm_g, math.exp(float(lc)), ll_g, ts_g).sum()),
            bounds=(math.log(0.05), math.log(15.0)),
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 40},
        )
        lam_med_g = math.exp(float(res_lm.x))
        ch_by_st = {
            "shallow": [c for c in ch_g if c[2] <= 0.15],
            "medium": [c for c in ch_g if 0.15 < c[2] <= 0.35],
            "deep": [c for c in ch_g if c[2] > 0.35],
        }
        n_obs_g = int(np.sum(cod < 61))
        smed_g: Dict[str, Any] = {}
        for k_mode, lam_use in (("at_lam_r3", rec["lam_r3_g"]), ("mle_1param", lam_med_g)):
            tree_ll = float(m2_base.felsenstein_heterog_from_eigh_f64(pim_g, sqm_g, isqm_g, evm_g, vcm_g, lam_use, ll_g, ts_g).sum())
            ch_all_m = m2_base.eval_sister_cherries_site_indep_f64(pim_g, sqm_g, isqm_g, evm_g, vcm_g, lam_use, cod, ch_g)
            st_va, st_va_n, st_all, st_all_n = {}, {}, {}, {}
            for sk, ch_sub in ch_by_st.items():
                if ch_sub:
                    cm_s = m2_base.eval_sister_cherries_site_indep_f64(pim_g, sqm_g, isqm_g, evm_g, vcm_g, lam_use, cod, ch_sub)
                    st_va[sk] = float(cm_s["var_aa_cond_ll_total"])
                    st_va_n[sk] = int(cm_s["n_var_aa_pairs"])
                    st_all[sk] = float(cm_s["cond_ll_total"])
                    st_all_n[sk] = int(cm_s["n_pairs"])
                else:
                    st_va[sk], st_va_n[sk], st_all[sk], st_all_n[sk] = 0.0, 0, 0.0, 0
            smed_g[k_mode] = {
                "tree_ll": tree_ll,
                "n_obs": n_obs_g,
                "joint": float(ch_all_m["joint_ll_total"]),
                "cond": float(ch_all_m["cond_ll_total"]),
                "var_cod": float(ch_all_m["var_codon_cond_ll_total"]),
                "var_aa": float(ch_all_m["var_aa_cond_ll_total"]),
                "n_pairs": int(ch_all_m["n_pairs"]),
                "n_var_cod": int(ch_all_m["n_var_codon_pairs"]),
                "n_var_aa": int(ch_all_m["n_var_aa_pairs"]),
                "st_va": st_va,
                "st_va_n": st_va_n,
                "st_all": st_all,
                "st_all_n": st_all_n,
            }
        return {"r2_l": r2_l, "r2_m": r2_m, "r3_l": r3_l, "r3_m": r3_m, "lco": lco, "smed": smed_g}

    t_b1_cpu = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        fit_results = list(pool.map(_fit_one_gene_cpu, pre_genes))
    print(f"  [Block 1 CPU Fits] {len(fit_results)}/{len(pre_genes)} genes finished in {time.perf_counter() - t_b1_cpu:.1f}s", flush=True)

    for rec, fit in zip(pre_genes, fit_results):
        gid = rec["gid"]
        aas = rec["aas"]
        r2_l, r2_m, r3_l, r3_m, lco = fit["r2_l"], fit["r2_m"], fit["r3_l"], fit["r3_m"], fit["lco"]

        esm_times.append(rec["dt_esm"])
        neff_g_l.append(rec["neff_g_leaf"])
        neff_g_m.append(rec["neff_g_mid"])
        neff_s_l.append(rec["neff_s_leaf"])
        neff_s_m.append(rec["neff_s_mid"])

        for k_mode in ("at_lam_r3", "mle_1param"):
            sa = smed_acc[k_mode]
            sg = fit["smed"][k_mode]
            sa["tree_ll"] += sg["tree_ll"]
            sa["n_obs"] += sg["n_obs"]
            sa["joint"] += sg["joint"]
            sa["cond"] += sg["cond"]
            sa["var_cod"] += sg["var_cod"]
            sa["var_aa"] += sg["var_aa"]
            sa["n_pairs"] += sg["n_pairs"]
            sa["n_var_cod"] += sg["n_var_cod"]
            sa["n_var_aa"] += sg["n_var_aa"]
            for sk in ("shallow", "medium", "deep"):
                sa["st_va"][sk] += sg["st_va"][sk]
                sa["st_va_n"][sk] += sg["st_va_n"][sk]
                sa["st_all"][sk] += sg["st_all"][sk]
                sa["st_all_n"][sk] += sg["st_all_n"][sk]

        obs_tot += r2_l["n_obs"]
        va_tot += r2_l["cherry_n_var_aa"]
        lco_obs_tot += lco["n_out_obs"]
        acc["r2a_l_ll"] += r2_l["tree_ll"]
        acc["r2a_m_ll"] += r2_m["tree_ll"]
        acc["r2a_l_va"] += r2_l["cherry_var_aa_total"]
        acc["r2a_m_va"] += r2_m["cherry_var_aa_total"]
        acc["r3_l_ll"] += r3_l["tree_ll"]
        acc["r3_m_ll"] += r3_m["tree_ll"]
        acc["r3_l_va"] += r3_l["cherry_var_aa_total"]
        acc["r3_m_va"] += r3_m["cherry_var_aa_total"]
        acc["lco_r2a_l"] += lco["leaf_ref_r2a_lco"]
        acc["lco_r2a_m"] += lco["mid_nj_r2a_lco"]
        acc["lco_r3_l"] += lco["leaf_ref_r3_lco"]
        acc["lco_r3_m"] += lco["mid_nj_r3_lco"]
        if lco["mid_nj_r3_lco"] > lco["leaf_ref_r3_lco"]:
            wins_mid_over_leaf_lco_r3 += 1

        if gid in cv_by_gid:
            x0 = aas[:, 0]
            for (ci, ai), lbl in cv_by_gid[gid].items():
                if lbl not in (0, 1) or int(x0[ci]) >= 20:
                    continue
                ri = int(x0[ci])
                cv_rows_l.append((lbl, -float(r2_l["w_site"][ci, ai] - r2_l["w_site"][ci, ri]), -float(r3_l["w_site"][ci, ai] - r3_l["w_site"][ci, ri])))
                cv_rows_m.append((lbl, -float(r2_m["w_site"][ci, ai] - r2_m["w_site"][ci, ri]), -float(r3_m["w_site"][ci, ai] - r3_m["w_site"][ci, ri])))
    y_cv = np.array([r[0] for r in cv_rows_l], dtype=np.int64)
    cv_summary = {
        "n_variants": int(y_cv.size),
        "leaf_ref_r2a_auroc": round(float(auroc_score(y_cv, np.array([r[1] for r in cv_rows_l]))), 4) if y_cv.size >= 4 else None,
        "midpoint_nj_r2a_auroc": round(float(auroc_score(y_cv, np.array([r[1] for r in cv_rows_m]))), 4) if y_cv.size >= 4 else None,
        "leaf_ref_r3_auroc": round(float(auroc_score(y_cv, np.array([r[2] for r in cv_rows_l]))), 4) if y_cv.size >= 4 else None,
        "midpoint_nj_r3_auroc": round(float(auroc_score(y_cv, np.array([r[2] for r in cv_rows_m]))), 4) if y_cv.size >= 4 else None,
    }

    return {
        "flagships": flagships,
        "test100": {
            "n_genes": len(per_g100),
            "esm2_k4_extraction_runtime_sec": {
                "device": str(device),
                "median": round(float(np.median(esm_times)), 3),
                "mean": round(float(np.mean(esm_times)), 3),
                "q25": round(float(np.percentile(esm_times, 25)), 3),
                "q75": round(float(np.percentile(esm_times, 75)), 3),
            },
            "neff_summary": {
                "leaf_ref_global_mean": round(float(np.mean(neff_g_l)), 4),
                "leaf_ref_site_mean": round(float(np.mean(neff_s_l)), 4),
                "midpoint_nj_global_mean": round(float(np.mean(neff_g_m)), 4),
                "midpoint_nj_global_iqr": [round(float(np.percentile(neff_g_m, 25)), 4), round(float(np.percentile(neff_g_m, 75)), 4)],
                "midpoint_nj_site_mean": round(float(np.mean(neff_s_m)), 4),
            },
            "leaf_ref_metrics": {
                "r2a_tree_ll_per_codon": round(acc["r2a_l_ll"] / obs_tot, 4),
                "r2a_var_aa": round(acc["r2a_l_va"] / va_tot, 4),
                "r2a_lco_strict_per_codon": round(acc["lco_r2a_l"] / lco_obs_tot, 4),
                "r3_tree_ll_per_codon": round(acc["r3_l_ll"] / obs_tot, 4),
                "r3_var_aa": round(acc["r3_l_va"] / va_tot, 4),
                "r3_lco_strict_per_codon": round(acc["lco_r3_l"] / lco_obs_tot, 4),
            },
            "midpoint_nj_metrics": {
                "r2a_tree_ll_per_codon": round(acc["r2a_m_ll"] / obs_tot, 4),
                "r2a_var_aa": round(acc["r2a_m_va"] / va_tot, 4),
                "r2a_lco_strict_per_codon": round(acc["lco_r2a_m"] / lco_obs_tot, 4),
                "r3_tree_ll_per_codon": round(acc["r3_m_ll"] / obs_tot, 4),
                "r3_var_aa": round(acc["r3_m_va"] / va_tot, 4),
                "r3_lco_strict_per_codon": round(acc["lco_r3_m"] / lco_obs_tot, 4),
            },
            "midpoint_nj_wins_over_leaf_ref_r3_lco_strict_of_100": wins_mid_over_leaf_lco_r3,
            "clinvar_test100_subset": cv_summary,
            "static_medoid_r4_stratified": {
                k_mode: {
                    "corpus_tree_ll_per_codon": round(sa["tree_ll"] / max(sa["n_obs"], 1), 6),
                    "joint_ll_per_codon": round(sa["joint"] / max(sa["n_pairs"], 1), 6),
                    "all_cond_ll_per_codon": round(sa["cond"] / max(sa["n_pairs"], 1), 6),
                    "var_codon_cond_ll": round(sa["var_cod"] / max(sa["n_var_cod"], 1), 6),
                    "var_aa_cond_ll": round(sa["var_aa"] / max(sa["n_var_aa"], 1), 6),
                    "var_aa_by_stratum": {
                        sk: round(sa["st_va"][sk] / max(sa["st_va_n"][sk], 1), 6) for sk in ("shallow", "medium", "deep")
                    },
                    "all_cond_by_stratum": {
                        sk: round(sa["st_all"][sk] / max(sa["st_all_n"][sk], 1), 6) for sk in ("shallow", "medium", "deep")
                    },
                    "stratum_counts_var_aa": sa["st_va_n"],
                    "stratum_counts_all": sa["st_all_n"],
                }
                for k_mode, sa in smed_acc.items()
            },
        },
    }


_B2_STATE: Dict[str, Any] = {}


def _init_b2_worker(ckpt_str: str, toga_root_str: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    torch.set_num_threads(1)
    m2_base, _, s2b_mod, tr4_mod, _, _ = _init_helpers(Path(toga_root_str))
    loaded = load_hyphaeon_gen(ckpt_str, device="cpu")
    _B2_STATE.clear()
    _B2_STATE.update({
        "m2_base": m2_base,
        "s2b_mod": s2b_mod,
        "tr4_mod": tr4_mod,
        "r3_model": loaded["r3_model"],
        "r4_head": loaded["r4_head"],
        "cal": loaded["calib"],
        "r4_cfg": loaded["r4_cfg"],
        "m_max": float(loaded["m_max"]),
        "c2a_t": torch.tensor(CODON_TO_AA_NP, dtype=torch.long),
    })


def _eval_b2_gene_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    m2_base = _B2_STATE["m2_base"]
    s2b_mod = _B2_STATE["s2b_mod"]
    tr4_mod = _B2_STATE["tr4_mod"]
    r3_model = _B2_STATE["r3_model"]
    r4_head = _B2_STATE["r4_head"]
    cal = _B2_STATE["cal"]
    r4_cfg = _B2_STATE["r4_cfg"]
    m_max = _B2_STATE["m_max"]
    c2a_t = _B2_STATE["c2a_t"]

    M_LIST = (12, 64, 256)
    g_idx_global = int(job["g_idx_global"])
    sname = str(job["shard"])
    local_idx = int(job["local_idx"])
    gid = str(job["gene_id"])
    data_dir = Path(job["data_dir"])
    esm_k4_dir = Path(job["esm_k4_dir"])
    p = f"g{local_idx:03d}_"

    sq_npz = np.load(data_dir / "shards" / sname)
    ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
    cod = sq_npz[p + "enc_codons"].astype(np.int64)
    aas = sq_npz[p + "enc_aas"].astype(np.int64)
    dmat = sq_npz[p + "dist_mat"].astype(np.float64)
    f_esm = ek_npz[p + "f_esm"]
    sig_esm = ek_npz[p + "sigma_esm"]
    e_s, e_d, e_r, e_f = ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"]
    sq_npz.close()
    ek_npz.close()

    rec4 = s2b_mod.build_gene_rung4_stageb_record(
        gid, "test", cod, aas, dmat, f_esm, sig_esm, e_s, e_d, e_r, e_f, r3_model, torch.device("cpu")
    )
    for _rk, _rv in list(rec4.items()):
        if isinstance(_rv, torch.Tensor):
            rec4[_rk] = _rv.clone()
    tr4_mod.prune_record_graph_inplace(
        rec4,
        k_esm_lr=int(r4_cfg.get("k_esm_lr", 6)),
        k_coevo_lr=int(r4_cfg.get("k_coevo_lr", 4)),
        coevo_z_min=float(r4_cfg.get("coevo_z_min", 2.0)),
    )

    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
    tspec = compile_level_tree(root_id, ch_map, cod.shape[1], n_nodes)
    seed_sp = int(hashlib.md5((gid + "_lco_split").encode("utf-8")).hexdigest()[:8], 16)
    in_idx, out_idx = sample_lco_clade_split(tspec, dmat, np.random.default_rng(seed_sp), n_in_min=32, n_in_max=44, two_subclades=True)
    out_set = set(out_idx.tolist())

    w_r3_np = rec4["w_site"].numpy().astype(np.float64)
    with torch.no_grad():
        hout = r4_head(
            rec4["site_feat"].float(), rec4["edge_src"].long(), rec4["edge_dst"].long(),
            rec4["edge_feat"].float(), pi_site=rec4["pi_site"].float(), w_site=rec4["w_site"].float(),
        )
    rho_np = hout["rho_i"].cpu().numpy().astype(np.float64)
    u_fac = hout["u_fac"].cpu().numpy().astype(np.float64)
    alpha_e = hout["alpha_e"].cpu().numpy().astype(np.float64)
    es_np, ed_np, er_np = rec4["edge_src"].numpy().astype(np.int64), rec4["edge_dst"].numpy().astype(np.int64), rec4["edge_rev"].numpy().astype(np.int64)
    L_g = int(rec4["L_core"])

    chosen_in_4 = select_k_dispersed_medoids(dmat[np.ix_(in_idx, in_idx)], cod[:, in_idx], k=min(4, in_idx.size))
    med_aa_k1 = rec4["medoid_aa"].numpy().astype(np.int64).copy()
    med_aas_k4 = aas[:, in_idx[chosen_in_4]].astype(np.int64).copy()
    for ii in range(L_g):
        va = aas[ii, aas[ii] < 20]
        fb = int(np.bincount(va).argmax()) if va.size > 0 else int(np.argmax(w_r3_np[ii]))
        if med_aa_k1[ii] >= 20:
            med_aa_k1[ii] = fb
        for kk in range(med_aas_k4.shape[1]):
            if med_aas_k4[ii, kk] >= 20:
                med_aas_k4[ii, kk] = fb

    w_med_k1 = (rho_np[:, None] * w_r3_np).copy()
    w_med_k4 = (rho_np[:, None] * w_r3_np).copy()
    for e_idx in range(len(es_np)):
        si, dj = int(es_np[e_idx]), int(ed_np[e_idx])
        if si < dj:
            ae = 0.5 * (alpha_e[e_idx] + alpha_e[int(er_np[e_idx])])
            if np.any(ae != 0.0):
                Jm = np.einsum("r,ra,rb->ab", ae, u_fac[si], u_fac[dj])
                w_med_k1[si] += Jm[:, int(med_aa_k1[dj])]
                w_med_k1[dj] += Jm[int(med_aa_k1[si]), :]
                w_med_k4[si] += np.mean(Jm[:, med_aas_k4[dj]], axis=1)
                w_med_k4[dj] += np.mean(Jm[med_aas_k4[si], :], axis=0)

    _, Qs_np, Qn_np, _ = build_multihit_qmut(
        rec4["pi_pos"], rec4["pi_cf"], kappa=float(cal["kappa_0"]), delta_2h=float(cal["delta_2h"]), delta_3h=float(cal["delta_3h"]),
    )
    c_tree = float(r3_model.c_tree.item())

    def _site_eigh(wm):
        Qb, pib, _ = m2_base.build_site_ctmc_batch_f64(
            Qs_np, Qn_np, rec4["pi_cf"], wm,
            rec4["alpha_site"].numpy().astype(np.float64),
            rec4["omega_e"].numpy().astype(np.float64),
            m_max=m_max,
        )
        return m2_base.eigh_site_batch_f64(Qb, pib)

    sq0, isq0, ev0, vc0 = _site_eigh(w_r3_np)
    sqk1, isqk1, evk1, vck1 = _site_eigh(w_med_k1)
    sqk4, isqk4, evk4, vck4 = _site_eigh(w_med_k4)

    def _exact_pair_ll(sq, isq, ev, vc, cx_v, cy_v, T, valid):
        ucx, ucy = vc[valid, cx_v, :], vc[valid, cy_v, :]
        p_ab = np.maximum(isq[valid, cx_v] * np.sum(ucx * np.exp(T * ev[valid]) * ucy, axis=-1) * sq[valid, cy_v], 1e-300)
        return float(np.sum(np.log(p_ab)))

    arms_list = (
        "stratified_pairs_k1_medoid_ref",
        "stratified_pairs_k4_medoid_ref",
        "stratified_shallow_only_k4_ref",
        "stratified_medium_only_k4_ref",
        "stratified_deep_only_k4_ref",
        "observed_target_sisters_k4_ref",
    )
    out_g: Dict[str, Any] = {
        "totals": {
            arm: {M: {"delta_r4_tot": 0.0, "delta_med_tot": 0.0, "delta_dyn_tot": 0.0, "ess_sum": 0.0, "n_pairs": 0} for M in M_LIST}
            for arm in arms_list
        },
        "pos": {
            arm: {M: 0 for M in M_LIST}
            for arm in arms_list
        },
    }

    # 1) Full stratified LCO pairs in rec4 (typically C=16: 5 shallow, 6 medium, 5 deep)
    C_strat = int(rec4["cherry_t"].shape[0])
    cx_st = rec4["cherry_x_cod"].numpy()
    cy_st = rec4["cherry_y_cod"].numpy()
    t_st = rec4["cherry_t"].numpy()
    rng_np = np.random.default_rng(202700 + g_idx_global)
    rng_t = torch.Generator(device=torch.device("cpu"))
    rng_t.manual_seed(202700 + g_idx_global)
    lw_chunks = []
    for _ in range(4):
        br64 = s2b_mod.sample_gene_bridges_v4_cpu(rec4, M=64, rng=rng_np)
        with torch.no_grad():
            out64 = tr4_mod.eval_path_integral_sparsej_gene(
                r4_head, rec4, br64, c2a_t, G=16, chunk_cherries=2, device=torch.device("cpu"), m_max=m_max, rng_torch=rng_t
            )
        lw_chunks.append(out64["log_w"].detach().cpu())
        del br64, out64
    lw_mat_full = torch.cat(lw_chunks, dim=-1)
    assert lw_mat_full.shape == (C_strat, 256), f"Expected ({C_strat}, 256), got {tuple(lw_mat_full.shape)}"

    dl_k1_pairs, dl_k4_pairs, st_labels = [], [], []
    for gi in range(C_strat):
        cx, cy = cx_st[gi], cy_st[gi]
        valid = np.nonzero((cx >= 0) & (cx < 61) & (cy >= 0) & (cy < 61))[0]
        cx_v, cy_v = cx[valid].astype(np.int64), cy[valid].astype(np.int64)
        T = float(t_st[gi])
        ll0 = _exact_pair_ll(sq0, isq0, ev0, vc0, cx_v, cy_v, T, valid)
        ll1 = _exact_pair_ll(sqk1, isqk1, evk1, vck1, cx_v, cy_v, T, valid)
        ll4 = _exact_pair_ll(sqk4, isqk4, evk4, vck4, cx_v, cy_v, T, valid)
        dl_k1_pairs.append(ll1 - ll0)
        dl_k4_pairs.append(ll4 - ll0)
        d_raw = T / max(c_tree, 1e-12)
        if d_raw <= 0.15:
            st_labels.append("stratified_shallow_only_k4_ref")
        elif d_raw <= 0.35:
            st_labels.append("stratified_medium_only_k4_ref")
        else:
            st_labels.append("stratified_deep_only_k4_ref")

    for M in M_LIST:
        lw_m = lw_mat_full[:, :M]
        d_r4_pairs = (torch.logsumexp(lw_m, dim=-1) - math.log(M)).cpu().numpy()
        w_m = torch.softmax(lw_m, dim=-1)
        ess_pairs = (1.0 / (w_m ** 2).sum(dim=-1)).cpu().numpy()

        tot_r4 = float(np.sum(d_r4_pairs))
        tot_k1 = float(np.sum(dl_k1_pairs))
        tot_k4 = float(np.sum(dl_k4_pairs))
        t1 = out_g["totals"]["stratified_pairs_k1_medoid_ref"][M]
        t1["delta_r4_tot"] += tot_r4
        t1["delta_med_tot"] += tot_k1
        t1["delta_dyn_tot"] += tot_r4 - tot_k1
        t1["ess_sum"] += float(np.sum(ess_pairs))
        t1["n_pairs"] += C_strat
        if (tot_r4 - tot_k1) > 0.0:
            out_g["pos"]["stratified_pairs_k1_medoid_ref"][M] = 1

        t4 = out_g["totals"]["stratified_pairs_k4_medoid_ref"][M]
        t4["delta_r4_tot"] += tot_r4
        t4["delta_med_tot"] += tot_k4
        t4["delta_dyn_tot"] += tot_r4 - tot_k4
        t4["ess_sum"] += float(np.sum(ess_pairs))
        t4["n_pairs"] += C_strat
        if (tot_r4 - tot_k4) > 0.0:
            out_g["pos"]["stratified_pairs_k4_medoid_ref"][M] = 1

        st_dyn_g: Dict[str, float] = {}
        for gi in range(C_strat):
            key_s = st_labels[gi]
            dd = float(d_r4_pairs[gi]) - dl_k4_pairs[gi]
            ts = out_g["totals"][key_s][M]
            ts["delta_r4_tot"] += float(d_r4_pairs[gi])
            ts["delta_med_tot"] += dl_k4_pairs[gi]
            ts["delta_dyn_tot"] += dd
            ts["ess_sum"] += float(ess_pairs[gi])
            ts["n_pairs"] += 1
            st_dyn_g[key_s] = st_dyn_g.get(key_s, 0.0) + dd
        for key_s, sd_val in st_dyn_g.items():
            if sd_val > 0.0:
                out_g["pos"][key_s][M] = 1

    # 2) Observed disjoint NJ leaf-sister pairs inside target clade out_idx
    cherries_all = m2_base.extract_sister_cherries_from_nj(ch_map, cod.shape[1], dmat)
    out_sisters = [(ti, tj, dp) for (ti, tj, dp) in cherries_all if ti in out_set and tj in out_set]
    if out_sisters:
        cx_sis = np.stack([cod[:, ti] for ti, _, _ in out_sisters], axis=0).astype(np.int64)
        cy_sis = np.stack([cod[:, tj] for _, tj, _ in out_sisters], axis=0).astype(np.int64)
        t_sis = np.array([c_tree * max(float(dp), 1e-5) for _, _, dp in out_sisters], dtype=np.float32)

        _, Q_syn_g, Q_nsyn_g, _ = build_multihit_qmut(
            rec4["pi_pos"], rec4["pi_cf"], kappa=float(cal["kappa_0"]), delta_2h=float(cal["delta_2h"]), delta_3h=float(cal["delta_3h"])
        )
        w0_np = w_r3_np
        a0_np = rec4["alpha_site"].numpy().astype(np.float64)
        o0_np = rec4["omega_e"].numpy().astype(np.float64)
        dw_all = w0_np[:, None, :] - w0_np[:, CODON_TO_AA_NP, None]
        phi0_all = phi_cap_np(dw_all, m_max=m_max)
        q_nsyn_aa_np = rec4["q_nsyn_aa"].numpy().astype(np.float64)
        syn_sum_np = Q_syn_g.sum(axis=-1)
        lam0_nsyn_np = (a0_np * o0_np)[:, None] * np.einsum("cb,lcb->lc", q_nsyn_aa_np, phi0_all)
        lam0_tot_np = a0_np[:, None] * syn_sum_np[None, :] + lam0_nsyn_np

        val_s = (cx_sis < 61) & (cy_sis < 61)
        chg_s = val_s & (cx_sis != cy_sis)
        sc_c, sc_i = np.nonzero(chg_s)
        sc_x, sc_y = cx_sis[sc_c, sc_i], cy_sis[sc_c, sc_i]
        sc_h = s2b_mod.HAMMING_NT_NP[sc_x, sc_y]
        n_sc = len(sc_c)
        sc_dlam = np.zeros(n_sc, dtype=np.float32)
        sc_cdf2 = np.zeros((n_sc, 3), dtype=np.float32)
        sc_cdf3 = np.zeros((n_sc, 13), dtype=np.float32)

        def _q0_s(site_i: int, ca: int, cb: int) -> float:
            qs = float(Q_syn_g[ca, cb])
            if qs > 0.0:
                return a0_np[site_i] * qs
            qn = float(Q_nsyn_g[ca, cb])
            if qn > 0.0:
                return a0_np[site_i] * o0_np[site_i] * qn * float(
                    phi_cap_np(w0_np[site_i, int(CODON_TO_AA_NP[cb])] - w0_np[site_i, int(CODON_TO_AA_NP[ca])], m_max=m_max)
                )
            return 0.0

        for idx_s in range(n_sc):
            si = int(sc_i[idx_s])
            x, y, h = int(sc_x[idx_s]), int(sc_y[idx_s]), int(sc_h[idx_s])
            Tc = float(t_sis[int(sc_c[idx_s])])
            lx, ly = float(lam0_tot_np[si, x]), float(lam0_tot_np[si, y])
            sc_dlam[idx_s] = float(lx - ly)
            if h == 2:
                w_dir = s2b_mod._one_jump_weight(_q0_s(si, x, y), lx, ly, Tc)
                m0, m1 = int(s2b_mod.MIDS2_NP[x, y, 0]), int(s2b_mod.MIDS2_NP[x, y, 1])
                wm0 = (0.5 * Tc * Tc * math.exp(-(lx + float(lam0_tot_np[si, m0]) + ly) * Tc / 3.0) * _q0_s(si, x, m0) * _q0_s(si, m0, y)) if m0 >= 0 else 0.0
                wm1 = (0.5 * Tc * Tc * math.exp(-(lx + float(lam0_tot_np[si, m1]) + ly) * Tc / 3.0) * _q0_s(si, x, m1) * _q0_s(si, m1, y)) if m1 >= 0 else 0.0
                ws2 = np.array([w_dir, wm0, wm1], dtype=np.float64)
                s2 = float(ws2.sum())
                if s2 <= 0.0:
                    ws2[0], s2 = 1.0, 1.0
                sc_cdf2[idx_s] = np.cumsum(ws2 / s2).astype(np.float32)
                sc_cdf2[idx_s, -1] = 1.0
            elif h == 3:
                ws3 = np.zeros(13, dtype=np.float64)
                for kp in range(13):
                    nj = int(s2b_mod.PATHS3_NJUMPS[x, y, kp])
                    if nj == 0:
                        break
                    m1, m2 = int(s2b_mod.PATHS3_MIDS[x, y, kp, 0]), int(s2b_mod.PATHS3_MIDS[x, y, kp, 1])
                    if nj == 1:
                        ws3[kp] = s2b_mod._one_jump_weight(_q0_s(si, x, y), lx, ly, Tc)
                    elif nj == 2 and m1 >= 0:
                        lm1 = float(lam0_tot_np[si, m1])
                        ws3[kp] = 0.5 * (Tc * Tc) * math.exp(-(lx + lm1 + ly) * Tc / 3.0) * _q0_s(si, x, m1) * _q0_s(si, m1, y)
                    elif nj == 3 and m1 >= 0 and m2 >= 0:
                        lm1, lm2 = float(lam0_tot_np[si, m1]), float(lam0_tot_np[si, m2])
                        ws3[kp] = ((Tc ** 3) / 6.0) * math.exp(-0.25 * (lx + lm1 + lm2 + ly) * Tc) * _q0_s(si, x, m1) * _q0_s(si, m1, m2) * _q0_s(si, m2, y)
                s3 = float(ws3.sum())
                if s3 <= 0.0:
                    ws3[0], s3 = 1.0, 1.0
                sc_cdf3[idx_s] = np.cumsum(ws3 / s3).astype(np.float32)
                sc_cdf3[idx_s, -1] = 1.0

        rec_sis = dict(rec4)
        rec_sis["cherry_x_cod"] = torch.from_numpy(cx_sis.astype(np.uint8))
        rec_sis["cherry_y_cod"] = torch.from_numpy(cy_sis.astype(np.uint8))
        rec_sis["cherry_t"] = torch.from_numpy(t_sis)
        rec_sis["ch_c"] = torch.from_numpy(sc_c.astype(np.int16))
        rec_sis["ch_i"] = torch.from_numpy(sc_i.astype(np.int16))
        rec_sis["ch_x"] = torch.from_numpy(sc_x.astype(np.uint8))
        rec_sis["ch_y"] = torch.from_numpy(sc_y.astype(np.uint8))
        rec_sis["ch_h"] = torch.from_numpy(sc_h.astype(np.uint8))
        rec_sis["ch_dlam"] = torch.from_numpy(sc_dlam)
        rec_sis["ch_cdf2"] = torch.from_numpy(sc_cdf2)
        rec_sis["ch_cdf3"] = torch.from_numpy(sc_cdf3)

        rng_sis = np.random.default_rng(70270 + g_idx_global)
        rng_tsis = torch.Generator(device=torch.device("cpu"))
        rng_tsis.manual_seed(70270 + g_idx_global)
        lw_sis_chunks = []
        for _ in range(4):
            br64_s = s2b_mod.sample_gene_bridges_v4_cpu(rec_sis, M=64, rng=rng_sis)
            with torch.no_grad():
                out64_s = tr4_mod.eval_path_integral_sparsej_gene(
                    r4_head, rec_sis, br64_s, c2a_t, G=16, chunk_cherries=2, device=torch.device("cpu"), m_max=m_max, rng_torch=rng_tsis
                )
            lw_sis_chunks.append(out64_s["log_w"].detach().cpu())
            del br64_s, out64_s
        lw_sis_full = torch.cat(lw_sis_chunks, dim=-1)

        dk4_sis = []
        for si_i in range(len(out_sisters)):
            cx_all, cy_all = cx_sis[si_i], cy_sis[si_i]
            valid = np.nonzero((cx_all >= 0) & (cx_all < 61) & (cy_all >= 0) & (cy_all < 61))[0]
            if valid.size == 0:
                dk4_sis.append(0.0)
                continue
            T = float(t_sis[si_i])
            cx_v, cy_v = cx_all[valid].astype(np.int64), cy_all[valid].astype(np.int64)
            ll0 = _exact_pair_ll(sq0, isq0, ev0, vc0, cx_v, cy_v, T, valid)
            ll4 = _exact_pair_ll(sqk4, isqk4, evk4, vck4, cx_v, cy_v, T, valid)
            dk4_sis.append(ll4 - ll0)

        for M in M_LIST:
            lw_sm = lw_sis_full[:, :M]
            d_r4_sm = (torch.logsumexp(lw_sm, dim=-1) - math.log(M)).cpu().numpy()
            w_sm = torch.softmax(lw_sm, dim=-1)
            ess_sm = (1.0 / (w_sm ** 2).sum(dim=-1)).cpu().numpy()
            tot_r4_s = float(np.sum(d_r4_sm))
            tot_k4_s = float(np.sum(dk4_sis))
            tsis = out_g["totals"]["observed_target_sisters_k4_ref"][M]
            tsis["delta_r4_tot"] += tot_r4_s
            tsis["delta_med_tot"] += tot_k4_s
            tsis["delta_dyn_tot"] += tot_r4_s - tot_k4_s
            tsis["ess_sum"] += float(np.sum(ess_sm))
            tsis["n_pairs"] += len(out_sisters)
            if (tot_r4_s - tot_k4_s) > 0.0:
                out_g["pos"]["observed_target_sisters_k4_ref"][M] = 1
    return out_g


def run_block2_lco_dynamic_epistasis_diagnosis(
    ckpt_p: Path,
    toga_root: Path,
    data_dir: Path,
    esm_k4_dir: Path,
    n_genes: int = 100,
    n_workers: int = 8,
) -> Dict[str, Any]:
    """Evaluate 100 LCO test genes across M in {12, 64, 256} using spawn Pool on CPU."""
    print(f"=== [Block 2] LCO Dynamic Epistasis Diagnosis (n={n_genes}, workers={n_workers}, M in {{12, 64, 256}}) ===", flush=True)
    with gzip.open(data_dir / "manifest.json.gz", "rt", encoding="utf-8") as fh:
        dman = json.load(fh)
    jobs: List[Dict[str, Any]] = []
    for sh in dman["shards"]:
        if sh["split"] == "test":
            for g in sh["genes"]:
                if len(jobs) < n_genes:
                    jobs.append({
                        "g_idx_global": len(jobs),
                        "shard": sh["shard"],
                        "local_idx": int(g["local_idx"]),
                        "gene_id": str(g["gene_id"]),
                        "data_dir": str(data_dir),
                        "esm_k4_dir": str(esm_k4_dir),
                    })

    M_LIST = (12, 64, 256)
    totals: Dict[str, Dict[int, Dict[str, float]]] = {
        arm: {M: defaultdict(float) for M in M_LIST}
        for arm in (
            "stratified_pairs_k1_medoid_ref",
            "stratified_pairs_k4_medoid_ref",
            "stratified_shallow_only_k4_ref",
            "stratified_medium_only_k4_ref",
            "stratified_deep_only_k4_ref",
            "observed_target_sisters_k4_ref",
        )
    }
    pos_counts: Dict[str, Dict[int, int]] = {k: {M: 0 for M in M_LIST} for k in totals}

    t_b2 = time.perf_counter()
    done_b2 = 0
    ctx_sp = mp.get_context("spawn")
    with ctx_sp.Pool(
        processes=min(n_workers, max(1, len(jobs))),
        initializer=_init_b2_worker,
        initargs=(str(ckpt_p), str(toga_root)),
    ) as pool:
        for res in pool.imap_unordered(_eval_b2_gene_worker, jobs):
            done_b2 += 1
            for arm in totals:
                for M in M_LIST:
                    for fk, fv in res["totals"][arm][M].items():
                        totals[arm][M][fk] += float(fv)
                    pos_counts[arm][M] += int(res["pos"][arm][M])
            if done_b2 % 10 == 0 or done_b2 == len(jobs):
                print(f"  [Block 2] {done_b2}/{len(jobs)} genes finished in {time.perf_counter() - t_b2:.1f}s", flush=True)

    formatted: Dict[str, Any] = {"n_genes": len(jobs)}
    for arm, by_M in totals.items():
        formatted[arm] = {}
        for M in M_LIST:
            d = by_M[M]
            npairs = int(d["n_pairs"])
            formatted[arm][f"M_{M}"] = {
                "n_pairs": npairs,
                "delta_r4_total_nats": round(d["delta_r4_tot"], 2),
                "delta_med_total_nats": round(d["delta_med_tot"], 2),
                "delta_dyn_total_nats": round(d["delta_dyn_tot"], 2),
                "mean_ess": round(d["ess_sum"] / max(npairs, 1), 2),
                "mean_ess_frac": round((d["ess_sum"] / max(npairs, 1)) / M, 4),
                "n_genes_dyn_positive": pos_counts[arm][M],
            }
    return formatted


def run_block4_proteingym_matched(
    csv_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute exact matched All-69, Dev-22, Holdout-47, Disjoint-27, and Non-mammalian-41 official comparators + Holdout-47 CIs."""
    print("=== [Block 4] Official ProteinGym v1.3 Matched Comparator & Holdout-47 Bootstrap Audit ===", flush=True)
    pg50_p = PAPER_DIR / "data" / "proteingym69_epistasisbench50_rank6_50shard.json"
    pgsw_p = PAPER_DIR / "data" / "eval_methodology_sensitivity_controls.json"
    pg50 = load_strict_json(pg50_p)
    pgsw = load_strict_json(pgsw_p)["cr2_cr7_proteingym_and_epistasisbench_controls"]
    lit_old = load_strict_json(PAPER_DIR / "data" / "proteingym_literature_comparators.json")
    assays = pg50["proteingym_69_per_assay"]

    if csv_path is None or not csv_path.exists():
        import urllib.request
        url = "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/benchmarks/DMS_zero_shot/substitutions/Spearman/DMS_substitutions_Spearman_DMS_level.csv"
        raw = urllib.request.urlopen(url, timeout=15).read().decode("utf-8")
        csv_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        csv_rows = {r["DMS ID"]: r for r in csv.DictReader(raw.splitlines())}
    else:
        raw_bytes = csv_path.read_bytes()
        csv_sha = hashlib.sha256(raw_bytes).hexdigest()
        csv_rows = {r["DMS ID"]: r for r in csv.DictReader(raw_bytes.decode("utf-8").splitlines())}

    # Load cached Smith-Waterman sequence-identity map if present (gives exact Disjoint-28 & Disjoint-27 lists)
    seqid_cache_p = Path(os.environ.get("HYPHAEON_PG_SEQID_CACHE", "/tmp/hyphaeon_pg66_toga_seqid_v1.json"))
    seqid_map: Dict[str, Any] = load_strict_json(seqid_cache_p) if seqid_cache_p.exists() else {}

    h47_overlap = set(pgsw["split_overlap_audit"]["holdout_47_overlapping_dms_ids"])
    def _agg_csv(sub_assays: List[dict], col: str) -> Dict[str, Any]:
        by_sel_up: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        by_upsel: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        by_up: Dict[str, List[float]] = defaultdict(list)
        for a in sub_assays:
            did = str(a["DMS_id"])
            sp = float(csv_rows[did][col])
            st, up = str(a["Selection_Type"]), str(a["UniProt_ID"])
            by_sel_up[st][up].append(sp)
            by_upsel[(up, st)].append(sp)
            by_up[up].append(sp)
        sel_means = {st: float(np.mean([np.mean(v) for v in um.values()])) for st, um in sorted(by_sel_up.items())}
        return {
            "n_assays": len(sub_assays),
            "n_groups": len(by_upsel),
            "n_targets": len(by_up),
            "uniprot_avg_sp": round(float(np.mean([np.mean(v) for v in by_upsel.values()])), 4),
            "selection_balanced_sp": round(float(np.mean(list(sel_means.values()))), 4),
        }

    cohorts: Dict[str, List[dict]] = {
        "all_69": assays,
        "dev_22": [a for a in assays if a["split"] == "dev"],
        "holdout_47": [a for a in assays if a["split"] != "dev"],
        "holdout_47_strict_toga_disjoint": [a for a in assays if a["split"] != "dev" and a["DMS_id"] not in h47_overlap],
        "non_mammalian": [
            a
            for a in assays
            if (
                str(a.get("Taxon", "")).lower() not in ("human", "mouse", "rat", "mammal", "bos taurus", "macaca")
                and not str(a.get("UniProt_ID", "")).upper().endswith(
                    ("_HUMAN", "_MOUSE", "_RAT", "_BOVIN", "_MACMU", "_CAVPO", "_RABIT", "_PIG", "_CANLF", "_SHEEP")
                )
            )
        ],
    }
    if seqid_map:
        cohorts["strict_toga_trainval_disjoint_lt30"] = [
            a for a in assays if seqid_map.get(str(a["target_id"]), {}).get("strict_lt30_toga_trainval_minlen", False)
        ]
        cohorts["strict_toga_and_hyphaeon_v1_disjoint_lt30"] = [
            a for a in assays if seqid_map.get(str(a["target_id"]), {}).get("strict_lt30_toga_and_v1_minlen", False)
        ]
    ext_map = [
        ("EVmutation", "EVmutation"),
        ("EVE_ens", "EVE (ensemble)"),
        ("ESM2_650M", "ESM2 (650M)"),
        ("GEMME", "GEMME"),
        ("TranceptEVE_L", "TranceptEVE L"),
        ("PoET", "PoET (200M)"),
    ]
    matched_ext: Dict[str, Any] = {}
    for mid, cname in ext_map:
        matched_ext[mid] = {ck: _agg_csv(sub, cname) for ck, sub in cohorts.items()}

    # 5,000-rep Holdout-47 hierarchical bootstraps for HyphAeon-Gen models available per-assay in pg50
    h47_assays = cohorts["holdout_47"]
    def _h47_boot(mk: str, seed: int, pure: bool = False) -> Dict[str, Any]:
        grps: Dict[Any, List[float]] = defaultdict(list)
        for a in h47_assays:
            gk = str(a["UniProt_ID"]) if pure else (str(a["UniProt_ID"]), str(a["Selection_Type"]))
            grps[gk].append(float(a["models"][mk]["sp_all"]))
        gkeys = sorted(grps.keys())
        G = len(gkeys)
        rng = np.random.default_rng(seed)
        boots = np.empty(5000, dtype=np.float64)
        for bi in range(5000):
            gp = rng.integers(0, G, size=G)
            s = 0.0
            for gi in gp:
                al = grps[gkeys[int(gi)]]
                ap = rng.integers(0, len(al), size=len(al))
                s += sum(al[int(ai)] for ai in ap) / len(al)
            boots[bi] = s / G
        est = float(np.mean([np.mean(grps[k]) for k in gkeys]))
        return {
            "n_groups": G,
            "estimate": round(est, 5),
            "ci95": [round(float(np.percentile(boots, 2.5)), 5), round(float(np.percentile(boots, 97.5)), 5)],
        }

    def _h47_paired_boot(mk_a: str, mk_b: str, seed: int) -> Dict[str, Any]:
        grps: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        for a in h47_assays:
            grps[(str(a["UniProt_ID"]), str(a["Selection_Type"]))].append(
                float(a["models"][mk_a]["sp_all"]) - float(a["models"][mk_b]["sp_all"])
            )
        gkeys = sorted(grps.keys())
        G = len(gkeys)
        rng = np.random.default_rng(seed)
        boots = np.empty(5000, dtype=np.float64)
        for bi in range(5000):
            gp = rng.integers(0, G, size=G)
            s = 0.0
            for gi in gp:
                al = grps[gkeys[int(gi)]]
                ap = rng.integers(0, len(al), size=len(al))
                s += sum(al[int(ai)] for ai in ap) / len(al)
            boots[bi] = s / G
        est = float(np.mean([np.mean(grps[k]) for k in gkeys]))
        return {
            "n_groups": G,
            "delta": round(est, 5),
            "ci95": [round(float(np.percentile(boots, 2.5)), 5), round(float(np.percentile(boots, 97.5)), 5)],
            "p_boot_two_sided": round(float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0))), 5),
        }

    h47_boots = {
        "holdout_47_upsel45_rung2a": _h47_boot("rung2a_esm2", 20261240),
        "holdout_47_upsel45_rung3": _h47_boot("rung3_site", 20261241),
        "holdout_47_upsel45_rank6_raw": _h47_boot("rank6_50shard_raw", 20261242),
        "holdout_47_upsel45_rank6_blind_eb": _h47_boot("rank6_50shard_blind_acl_eb", 20261243),
        "holdout_47_upsel45_rank4_blind_eb": _h47_boot("rank4_50shard_blind_acl_eb", 20261244),
        "holdout_47_upsel45_rank6_eb_minus_rank6_raw": _h47_paired_boot("rank6_50shard_blind_acl_eb", "rank6_50shard_raw", 20261245),
        "holdout_47_upsel45_rank6_eb_minus_rung2a": _h47_paired_boot("rank6_50shard_blind_acl_eb", "rung2a_esm2", 20261246),
        "holdout_47_upsel45_rank6_eb_minus_rung3": _h47_paired_boot("rank6_50shard_blind_acl_eb", "rung3_site", 20261247),
    }

    lit_updated = dict(lit_old)
    lit_updated["matched_csv_sha256"] = csv_sha
    lit_updated["source"] = (
        "Official ProteinGym v1.3 substitution benchmarks (DMS_substitutions_Spearman_DMS_level.csv), "
        "aggregated exactly across matched All-69 (67 groups), Dev-22, Holdout-47 (45 groups, 44 targets), "
        "Strict-Disjoint-27 (<30% ID to TOGA+v1), and Non-mammalian-41."
    )
    new_lb = []
    for row in lit_old["leaderboard_models"]:
        mid = row["id"]
        upd = dict(row)
        upd.pop("non_mammalian_46_uniprot_sp", None)
        upd.pop("non_mammalian_46_selbal_sp", None)
        upd["all_69_matched_uniprot_sp"] = round(matched_ext[mid]["all_69"]["uniprot_avg_sp"], 3)
        upd["all_69_matched_selbal_sp"] = round(matched_ext[mid]["all_69"]["selection_balanced_sp"], 3)
        upd["holdout_47_uniprot_sp"] = round(matched_ext[mid]["holdout_47"]["uniprot_avg_sp"], 3)
        upd["holdout_47_selbal_sp"] = round(matched_ext[mid]["holdout_47"]["selection_balanced_sp"], 3)
        upd["holdout_47_strict_toga_disjoint_uniprot_sp"] = round(matched_ext[mid]["holdout_47_strict_toga_disjoint"]["uniprot_avg_sp"], 3)
        upd["non_mammalian_41_uniprot_sp"] = round(matched_ext[mid]["non_mammalian"]["uniprot_avg_sp"], 3)
        upd["non_mammalian_41_selbal_sp"] = round(matched_ext[mid]["non_mammalian"]["selection_balanced_sp"], 3)
        if "strict_toga_and_hyphaeon_v1_disjoint_lt30" in matched_ext[mid]:
            upd["strict_disjoint_27_uniprot_sp"] = round(matched_ext[mid]["strict_toga_and_hyphaeon_v1_disjoint_lt30"]["uniprot_avg_sp"], 3)
            upd["strict_disjoint_27_selbal_sp"] = round(matched_ext[mid]["strict_toga_and_hyphaeon_v1_disjoint_lt30"]["selection_balanced_sp"], 3)
        upd["uniprot_avg_sp"] = upd["all_69_matched_uniprot_sp"]
        upd["selection_balanced_sp"] = upd["all_69_matched_selbal_sp"]
        new_lb.append(upd)
    lit_updated["leaderboard_models"] = new_lb

    block4 = {
        "official_csv_sha256": csv_sha,
        "cohort_dms_ids": {
            ck: [str(a["DMS_id"]) for a in sub]
            for ck, sub in cohorts.items()
            if ck in ("holdout_47", "strict_toga_trainval_disjoint_lt30", "strict_toga_and_hyphaeon_v1_disjoint_lt30", "non_mammalian")
        },
        "matched_external_comparators": matched_ext,
        "holdout_47_hyphaeon_gen_bootstraps": h47_boots,
        "hyphaeon_gen_summary": pgsw["proteingym_summary"],
    }
    return block4, lit_updated


def main() -> None:
    ap = argparse.ArgumentParser(description="Execute targeted empirical verification controls.")
    ap.add_argument("--out-json", default=str(PAPER_DIR / "data" / "eval_benchmark_controls.json"))
    ap.add_argument("--lit-json", default=str(PAPER_DIR / "data" / "proteingym_literature_comparators.json"))
    ap.add_argument("--pg-csv", default="/tmp/DMS_substitutions_Spearman_DMS_level.csv")
    ap.add_argument("--lco-n-genes", type=int, default=100)
    ap.add_argument("--include-cpd", action="store_true", help="Re-run Block 3 exact 1e-12-tolerance CPD carrier-free audit")
    ap.add_argument("--cache-dir", default="/tmp/bars_v3_cache", help="Directory for per-block resume JSON caches")
    ap.add_argument("--use-cache", action="store_true", help="Load already-cached block JSONs from --cache-dir when present")
    ap.add_argument("--blocks", default="1,2,3,4", help="Comma-separated blocks to execute (1,2,3,4)")
    ap.add_argument("--esm-k4-dir", default="", help="Optional override for K=4 ESM-2 shard directory")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    args = ap.parse_args()

    ext_root = Path(os.environ.get("HYPHAEON_PAPER_EXTERNAL_ROOT", str(ROOT)))
    toga_root = ext_root / "hyphaeon_gen_toga"
    ckpt_p = REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"
    t100_npz_p = toga_root / "v4_overnight" / "m2" / "toga_test100_bundle.npz"
    b100_json_p = toga_root / "results_v4_overnight" / "eval_100gene_phylo_baselines.json"
    data_dir = toga_root / "data"
    esm_k4_dir = Path(args.esm_k4_dir) if args.esm_k4_dir else (toga_root / "esm2_k4_shards")
    clinvar_p = toga_root / "eval_data" / "variant_summary.txt.gz"
    splits_gz = PAPER_DIR / "data" / "toga_v4_splits_manifest.json.gz"
    omegafold_p = PAPER_DIR / "data" / "eval_30gene_omegafold.json"

    preflight_require_paths(
        [
            ("v4_sparsej_checkpoint", ckpt_p),
            ("toga_test100_bundle_npz", t100_npz_p),
            ("eval_100gene_phylo_baselines_json", b100_json_p),
            ("toga_data_manifest", data_dir / "manifest.json.gz"),
            ("clinvar_variant_summary", clinvar_p),
        ],
        script_name="eval_benchmark_controls.py",
        note="Run with HYPHAEON_PAPER_EXTERNAL_ROOT pointing to parent of hyphaeon_gen_toga/.",
    )

    t0 = time.perf_counter()
    dev = (
        torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    m2_base, s3_mod, s2b_mod, tr4_mod, sw_mod, _ = _init_helpers(toga_root)
    loaded = load_hyphaeon_gen(str(ckpt_p), device="cpu")
    r3_model = loaded["r3_model"]
    r4_head = loaded["r4_head"]
    cal = loaded["calib"]
    r4_cfg = loaded["r4_cfg"]
    m_max = float(loaded["m_max"])

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    b1_cache = cache_dir / "block1.json"
    b2_cache = cache_dir / "block2.json"
    b3_cache = cache_dir / "block3.json"

    run_blocks = {b.strip() for b in str(args.blocks).split(",") if b.strip()}
    # Execute Block 2 FIRST using spawn Pool(20) on CPU before initializing MPS esm_ctx
    block2: Dict[str, Any] = {}
    if "2" in run_blocks:
        if args.use_cache and b2_cache.exists():
            print(f"=== [Block 2] Loaded cached {b2_cache} ===", flush=True)
            block2 = load_strict_json(b2_cache)
        else:
            block2 = run_block2_lco_dynamic_epistasis_diagnosis(
                ckpt_p, toga_root, data_dir, esm_k4_dir, n_genes=args.lco_n_genes, n_workers=8
            )
            dump_strict_json(block2, b2_cache)
            print(f"  Cached Block 2 -> {b2_cache}", flush=True)
    elif args.use_cache and b2_cache.exists():
        block2 = load_strict_json(b2_cache)

    esm_ctx = None
    block1: Dict[str, Any] = {}
    if "1" in run_blocks:
        if args.use_cache and b1_cache.exists():
            print(f"=== [Block 1] Loaded cached {b1_cache} ===", flush=True)
            block1 = load_strict_json(b1_cache)
        else:
            if esm_ctx is None:
                esm_ctx = load_esm2_650m_context(dev)
            block1 = run_block1_k4_midpoint_nj_vs_leaf_ref(
                m2_base, s3_mod, sw_mod, r3_model, r4_head, cal, r4_cfg, m_max, t100_npz_p, b100_json_p, data_dir / "manifest.json.gz", clinvar_p, esm_ctx, dev
            )
            dump_strict_json(block1, b1_cache)
            print(f"  Cached Block 1 -> {b1_cache}", flush=True)
    elif args.use_cache and b1_cache.exists():
        block1 = load_strict_json(b1_cache)

    block3_cpd: Dict[str, Any] = {}
    if args.include_cpd and ("3" in run_blocks):
        if args.use_cache and b3_cache.exists():
            print(f"=== [Block 3] Loaded cached {b3_cache} ===", flush=True)
            block3_cpd = load_strict_json(b3_cache)
        else:
            print("=== [Block 3] Re-running 100% Carrier-Free CPD Audit with Mutually Exclusive 1e-12 Partition ===", flush=True)
            if esm_ctx is None:
                esm_ctx = load_esm2_650m_context(dev)
            r3_model = r3_model.to(dev)
            r4_head = r4_head.to(dev)
            block3_cpd = sw_mod.evaluate_full_carrier_free_cpd_and_v1_stratifications(
                data_dir, esm_k4_dir, clinvar_p, splits_gz, omegafold_p,
                r3_model, r4_head, cal, r4_cfg, m_max, esm_ctx, dev,
            )
            dump_strict_json(block3_cpd, b3_cache)
            print(f"  Cached Block 3 -> {b3_cache}", flush=True)
    elif args.use_cache and b3_cache.exists():
        block3_cpd = load_strict_json(b3_cache)
    elif (PAPER_DIR / "data" / "eval_methodology_sensitivity_controls.json").exists():
        block3_cpd = load_strict_json(PAPER_DIR / "data" / "eval_methodology_sensitivity_controls.json").get(
            "cr3_cr6_v1_stratifications_and_full_carrier_free_cpd", {}
        )

    block4: Dict[str, Any] = {}
    lit_updated: Optional[Dict[str, Any]] = None
    if "4" in run_blocks:
        csv_p = Path(args.pg_csv) if args.pg_csv else None
        block4, lit_updated = run_block4_proteingym_matched(csv_p if (csv_p and csv_p.exists()) else None)

    out_doc = {
        "schema": "hyphaeon_benchmark_controls_v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "k4_midpoint_nj_vs_leaf_ref_acl_audit": block1,
        "lco_dynamic_epistasis_diagnosis": block2,
        "cpd_exact_1e12_tolerance_reconciliation": block3_cpd,
        "proteingym_matched_official_comparators": block4,
    }
    dump_strict_json(out_doc, Path(args.out_json))
    if lit_updated is not None:
        dump_strict_json(lit_updated, Path(args.lit_json))
        print(f"SAVED {args.out_json} and updated {args.lit_json} in {out_doc['elapsed_sec']}s", flush=True)
    else:
        print(f"SAVED partial {args.out_json} in {out_doc['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
