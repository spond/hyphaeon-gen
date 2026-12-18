#!/usr/bin/env python3
"""Reproducible Round-1 Review Statistical & Factual Verification Controls:
  1. Cluster & Split Disjointness Audit across 15,053 TOGA v4 alignments (5,813 <30%-ID clusters,
     0 cross-split clusters; 1,129 test = 517 clusters; 100-gene tree panel = 78 clusters;
     30-gene fold panel = 23 clusters, 17 ESMFold-high, 8 OmegaFold-high).
  2. Exact Checkpoint Parameter & Architecture Manifest (window_size=1, num_col_layers=0,
     6 PhyloRowAttention layers width 384 / 12 heads; 2,379,425 stored parameter slots excluding
     147 buffer entries across 11 tensors; 1,365,419 active trained parameters = 895,398 top-3 row layers/norms + 263,213
     SiteHeadV4 + 180,727 Rank-6 Rung 4 pair head + 26,081 Rank-6 Rung 4 attenuation head) and K=4 dispersed
     representative ACL effective sample size N_eff across 100 test genes, TPK1, and FOXP3.
  3. Strictly Split-First Context-Only 100-Gene Leave-Clade-Out (LCO_strict) with context-only
     stop-renormalized F3x4, context-only K=4 dispersed ESM-2 (650M) float32 masked-6 marginals,
     context-only Rung 2a / EB-Dirichlet (2p, 5p) / Rung 3, zero-fallback monophyletic clade check,
     and 5,000-replicate 78-cluster bootstrap 95% CIs.
  4. Static-Medoid R4 (w_eff_medoid) & Attenuation-Only (rho_i w_i) 1-scalar full-tree LogL,
     plug-in BIC/AICc, sister-cherry decomposition, genuine non-sign-flipped within-cherry
     variable-partner permutation null for W_cherry (82,611 events), and 5,000-replicate
     78-cluster bootstrap 95% CIs.
  5. Matched TPK1 (16 disjoint sister cherries, 3,883 pair-codons) & FOXP3 (20 disjoint sister
     cherries, 8,528 pair-codons) audit across Rung 0, Rung 1 (+FEL), Rung 2a, Rung 2b (+ExcessFEL),
     Rung 3, Static-Medoid R4, and 64-bridge Rung 4 (including decomposed log P(AA change) +
     log P(dest | AA change), per-event quartiles for Fig. 3A, FOXP3 regional ClinVar counts,
     OmegaFold 17-gene / 8-gene matched summaries, and 891 AlphaMissense-matched ClinVar metrics).
"""

import gzip
import hashlib
import importlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import spearmanr, ttest_1samp, wilcoxon

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = (
    PAPER_DIR.parent
    if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir()
    else (PAPER_DIR.parent / "hyphaeon-gen")
)
ROOT = REPO_ROOT.parent

for _p in (SCRIPTS_DIR, REPO_ROOT / "src"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _paper_contracts import (  # noqa: E402
    dump_strict_json,
    load_strict_json,
    preflight_require_paths,
    resolve_r3_checkpoint_payload,
)
from hyphaeon_gen.aeon_backbone import PhyloAxialTransformer  # noqa: E402
from hyphaeon_gen.esm2_priors import load_esm2_650m_context  # noqa: E402
from hyphaeon_gen.inference import load_hyphaeon_gen  # noqa: E402
from hyphaeon_gen.primitives import (  # noqa: E402
    AA_ORDER,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    HyphAeonGenV4Rung3,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_site_acl_tree_weights,
    compute_site_teff,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    sample_lco_clade_split,
    select_k_dispersed_medoids,
)
from hyphaeon_gen.sparsej import build_sparsej_rung4_head  # noqa: E402
from run_tpk1_mg94_ladder import (  # noqa: E402
    CODON_TO_AA_IDX,
    compute_branch_probs_batch,
    felsenstein_site_lls,
    parse_newick,
    prepare_tree_arrays,
)

m2_base = None
infer_full_gene_sparsej_landscape = None


def _ensure_external_helpers(ext_root: Path) -> None:
    global m2_base, infer_full_gene_sparsej_landscape
    if m2_base is not None and infer_full_gene_sparsej_landscape is not None:
        return
    for _cand in (
        ext_root / "enterovirus_epistasis" / "assets" / "aeon_src",
        ext_root / "hyphaeon_gen_toga" / "aeon_src",
        ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m2",
        ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m3",
        ext_root / "hyphaeon_gen_toga" / "v4",
    ):
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
    m2_base = importlib.import_module("run_100gene_phylo_baselines_m2")
    infer_full_gene_sparsej_landscape = importlib.import_module(
        "m3_eval_sparsej_all"
    ).infer_full_gene_sparsej_landscape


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
) -> Dict[str, Any]:
    L, N = enc_codons.shape
    valid_LxN = enc_codons < 61
    if N > 0:
        acl_w = compute_site_acl_tree_weights(
            dist_mat.astype(np.float64), valid_LxN, eps_rel=0.02, enc_codons=enc_codons
        )
        teff = compute_site_teff(
            dist_mat.astype(np.float64), valid_LxN, enc_codons=enc_codons
        ).astype(np.float64)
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
    stats: Dict[str, Any],
    beta_prior: float,
    gamma_eb: float,
    tau_eb: float,
    alpha_eb: float,
    additive_reviewer_form: bool = False,
) -> np.ndarray:
    T = stats["teff"][:, None]
    eta = T / (T + float(tau_eb))
    n_weighted = T * stats["p_acl"]
    if additive_reviewer_form:
        post_num = np.maximum(n_weighted + float(alpha_eb) * stats["p0"], 1e-30)
        term = np.log(post_num) - stats["log_pi_aa"][None, :]
        term -= term.mean(axis=1, keepdims=True)
        w = float(beta_prior) * stats["w_esm"] + eta * float(gamma_eb) * term
    else:
        p_post = np.maximum(n_weighted + float(alpha_eb) * stats["p0"], 1e-30) / np.maximum(
            T + float(alpha_eb), 1e-30
        )
        log_odds_post = np.log(p_post) - stats["log_pi_aa"][None, :]
        log_odds_post -= log_odds_post.mean(axis=1, keepdims=True)
        dh_eb = float(gamma_eb) * log_odds_post - float(beta_prior) * stats["w_esm"]
        w = float(beta_prior) * stats["w_esm"] + eta * dh_eb
    return w - w.mean(axis=1, keepdims=True)


def extract_context_k4_esm2_masked6(
    esm_ctx: Dict[str, Any],
    enc_codons_sub: np.ndarray,
    enc_aas_sub: np.ndarray,
    dist_mat_sub: np.ndarray,
    device: torch.device,
    k_medoids: int = 4,
) -> Dict[str, Any]:
    """Compute strictly context-only K=4 dispersed ESM-2 (650M) float32 masked-6 priors (no contact pass)."""
    L, N = enc_aas_sub.shape
    chosen = select_k_dispersed_medoids(
        dist_mat_sub.astype(np.float64),
        enc_codons_sub.astype(np.int64),
        k=min(k_medoids, max(N, 1)),
    )
    K = len(chosen)
    seqs: List[str] = []
    valid_cols: List[np.ndarray] = []
    med_valid_LxK = np.zeros((L, K), dtype=bool)
    for k_i, t_idx in enumerate(chosen):
        col_aa = enc_aas_sub[:, t_idx]
        v_idx = np.nonzero(col_aa < 20)[0]
        valid_cols.append(v_idx)
        med_valid_LxK[v_idx, k_i] = True
        seqs.append("".join(AA_ORDER[int(a)] for a in col_aa[v_idx]))

    model = esm_ctx["model"]
    bc = esm_ctx["batch_converter"]
    aa_tok_ids = esm_ctx["aa_tok_ids"]
    mask_idx = esm_ctx["mask_idx"]
    pad_idx = esm_ctx["pad_idx"]

    token_list: List[torch.Tensor] = []
    lens: List[int] = []
    for k_i, seq in enumerate(seqs):
        Lk = len(seq)
        lens.append(Lk)
        if Lk == 0:
            token_list.append(torch.empty((1, 0), dtype=torch.long))
        else:
            _, _, toks = bc([(f"m{k_i}", seq)])
            token_list.append(toks)

    valid_ks = [k_i for k_i in range(K) if lens[k_i] > 0]
    logp_list: List[np.ndarray] = [np.zeros((lens[k_i], 20), dtype=np.float32) for k_i in range(K)]
    if valid_ks:
        max_tok_len = max(int(token_list[k_i].shape[1]) for k_i in valid_ks)
        tgt_len = ((max_tok_len + 63) // 64) * 64
        n_masked = 6 * len(valid_ks)
        masked_batch = torch.full((n_masked, tgt_len), pad_idx, dtype=torch.long)
        meta_rows: List[Tuple[int, int, int]] = []
        row_i = 0
        for k_i in valid_ks:
            Lk = lens[k_i]
            toks = token_list[k_i][0]
            tlen = int(toks.shape[0])
            for offset in range(6):
                masked_batch[row_i, :tlen] = toks
                if offset < Lk:
                    pos_idx = torch.arange(offset, Lk, 6, dtype=torch.long)
                    masked_batch[row_i, 1 + pos_idx] = mask_idx
                meta_rows.append((k_i, offset, Lk))
                row_i += 1

        with torch.inference_mode():
            masked_batch = masked_batch.to(device)
            mb_size = 12 if tgt_len <= 768 else 4
            aa_tok_t = torch.as_tensor(aa_tok_ids, dtype=torch.long, device=device)
            per_k_buf = {
                k_i: torch.zeros((lens[k_i], 20), dtype=torch.float32, device=device)
                for k_i in valid_ks
            }
            for s in range(0, n_masked, mb_size):
                e = min(n_masked, s + mb_size)
                out_mk = model(masked_batch[s:e], repr_layers=[], return_contacts=False)
                logits_aa = out_mk["logits"].index_select(-1, aa_tok_t).float()
                del out_mk
                for bi, r_idx in enumerate(range(s, e)):
                    k_i, offset, Lk = meta_rows[r_idx]
                    if offset < Lk:
                        pos_idx = torch.arange(offset, Lk, 6, device=device)
                        per_k_buf[k_i][pos_idx] = torch.log_softmax(
                            logits_aa[bi, 1 + pos_idx, :], dim=-1
                        )
                del logits_aa
            for k_i in valid_ks:
                logp_list[k_i] = per_k_buf[k_i].cpu().numpy().astype(np.float32)
            del per_k_buf, masked_batch, aa_tok_t
            if device.type == "mps" and tgt_len > 1024:
                torch.mps.empty_cache()

    dist_sub = dist_mat_sub[np.ix_(chosen, chosen)].astype(np.float64)
    cod_sub = enc_codons_sub[:, chosen].astype(np.int64)
    w_site_med = compute_site_acl_tree_weights(
        dist_sub, med_valid_LxK, eps_rel=0.02, enc_codons=cod_sub
    )
    has_any_med = med_valid_LxK.any(axis=1)
    w_site_med[~has_any_med] = 0.0
    v_med = compute_site_acl_tree_weights(
        dist_sub, np.ones((1, K), dtype=bool), eps_rel=0.02, enc_codons=cod_sub
    )[0]

    f_mapped = np.zeros((K, L, 20), dtype=np.float64)
    for k_i in range(K):
        v_idx = valid_cols[k_i]
        if v_idx.size > 0:
            f_mapped[k_i, v_idx, :] = logp_list[k_i].astype(np.float64)

    f_esm_bar = np.einsum("lk,kla->la", w_site_med, f_mapped)
    diff_f = f_mapped - f_esm_bar[None, :, :]
    var_esm = np.einsum("lk,kla->la", w_site_med, diff_f * diff_f)
    sigma_esm = np.sqrt(np.maximum(var_esm, 0.0))
    if np.any(~has_any_med):
        f_esm_bar[~has_any_med] = -math.log(20.0)
        sigma_esm[~has_any_med] = 0.0

    global_neff = float(1.0 / max(float(np.sum(v_med * v_med)), 1e-12))
    site_neffs = np.where(
        has_any_med,
        1.0 / np.maximum(np.sum(w_site_med * w_site_med, axis=1), 1e-12),
        0.0,
    )
    return {
        "chosen_local_idx": [int(x) for x in chosen],
        "global_medoid_weights": [float(x) for x in v_med.tolist()],
        "global_neff": global_neff,
        "mean_site_neff": float(np.mean(site_neffs[has_any_med])) if np.any(has_any_med) else 0.0,
        "f_esm": f_esm_bar.astype(np.float32),
        "sigma_esm": sigma_esm.astype(np.float32),
    }


def compute_k4_neff_stats(enc_codons: np.ndarray, enc_aas: np.ndarray, dist_mat: np.ndarray) -> Dict[str, Any]:
    L, N = enc_aas.shape
    chosen = select_k_dispersed_medoids(dist_mat.astype(np.float64), enc_codons.astype(np.int64), k=min(4, N))
    K = len(chosen)
    med_valid_LxK = (enc_aas[:, chosen] < 20)
    dist_sub = dist_mat[np.ix_(chosen, chosen)].astype(np.float64)
    cod_sub = enc_codons[:, chosen].astype(np.int64)
    v_med = compute_site_acl_tree_weights(
        dist_sub, np.ones((1, K), dtype=bool), eps_rel=0.02, enc_codons=cod_sub
    )[0]
    w_site_med = compute_site_acl_tree_weights(
        dist_sub, med_valid_LxK, eps_rel=0.02, enc_codons=cod_sub
    )
    has_any = med_valid_LxK.any(axis=1)
    g_neff = float(1.0 / max(float(np.sum(v_med * v_med)), 1e-12))
    s_neff = 1.0 / np.maximum(np.sum(w_site_med[has_any] ** 2, axis=1), 1e-12)
    return {
        "medoid_indices": [int(x) for x in chosen],
        "global_weights": [float(x) for x in v_med.tolist()],
        "max_global_weight": float(np.max(v_med)),
        "global_neff": g_neff,
        "site_neff_mean": float(np.mean(s_neff)),
        "site_neff_median": float(np.median(s_neff)),
        "site_neff_max": float(np.max(s_neff)),
        "frac_sites_differing_from_global_weights": float(
            np.mean(np.max(np.abs(w_site_med[has_any] - v_med[None, :]), axis=1) > 1e-6)
        ),
    }


def eval_lco_cond_ll_f64(
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_vec: np.ndarray,
    c_tree: float,
    Qs: np.ndarray,
    Qn: np.ndarray,
    pi_cf: np.ndarray,
    ll_sub: np.ndarray,
    ll_in: np.ndarray,
    tree_spec: Dict[str, Any],
    m_max: float = 15.0,
) -> float:
    Q_b, pi_b, _ = m2_base.build_site_ctmc_batch_f64(
        Qs, Qn, pi_cf, w_site, alpha_vec, omega_vec, m_max=m_max
    )
    sq, isq, ev, vc = m2_base.eigh_site_batch_f64(Q_b, pi_b)
    v_sub = float(
        m2_base.felsenstein_heterog_from_eigh_f64(
            pi_b, sq, isq, ev, vc, c_tree, ll_sub, tree_spec
        ).sum()
    )
    v_in = float(
        m2_base.felsenstein_heterog_from_eigh_f64(
            pi_b, sq, isq, ev, vc, c_tree, ll_in, tree_spec
        ).sum()
    )
    return v_sub - v_in


def _test100_round1_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    _ensure_external_helpers(Path(job["ext_root"]))
    bidx = int(job["bundle_idx"])
    gid = str(job["gene_id"])
    cid = int(job["cluster_id"])
    cod = job["enc_codons"].astype(np.int64)
    aas = job["enc_aas"].astype(np.int64)
    dmat = job["dist_mat"].astype(np.float64)
    cal = job["cal"]
    m_max = float(job["m_max"])
    eb2_cfg = job["eb2_cfg"]
    eb5_cfg = job["eb5_cfg"]

    L, N = cod.shape
    n_obs = int(np.sum(cod < 61))
    ones_L = np.ones(L, dtype=np.float64)

    # Full-alignment tree & frequencies
    pi_pos_full, pi_cf_full, pi_aa_full = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    _, Qs_full, Qn_full, _ = build_multihit_qmut(
        pi_pos_full, pi_cf_full, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    leaf_liks = m2_base.prepare_nj_leaf_liks_f64(cod)
    cherries = m2_base.extract_sister_cherries_from_nj(ch_map, N, dmat)

    # -------------------------------------------------------------------------
    # 1) Strictly Split-First Context-Only LCO vs Shared-Summary LCO
    # -------------------------------------------------------------------------
    in_idx = job["in_idx"]
    out_idx = job["out_idx"]
    in_m = np.zeros(N, dtype=bool)
    in_m[in_idx] = True
    sub_m = in_m.copy()
    sub_m[out_idx] = True
    ll_in = np.where(in_m[:, None, None], leaf_liks, 1.0)
    ll_sub = np.where(sub_m[:, None, None], leaf_liks, 1.0)
    n_out_obs = max(1, int(np.sum(cod[:, out_idx] < 61)))

    cod_in = cod[:, in_idx]
    aas_in = aas[:, in_idx]
    dmat_in = dmat[np.ix_(in_idx, in_idx)]
    pi_pos_in, pi_cf_in, pi_aa_in = compute_empirical_cf3x4(cod_in, pseudocount=1e-3)
    _, Qs_in, Qn_in, _ = build_multihit_qmut(
        pi_pos_in, pi_cf_in, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    c_cal = float(cal["c_tree"])

    # Context-only LCO_strict models (0 target sequence leakage into F3x4, ESM-2 medoids, EB, or Rung 3)
    stats_strict = precompute_eb_site_stats(
        cod_in, aas_in, dmat_in, job["f_esm_in"], pi_aa_in, float(cal["beta_0"])
    )
    w_r0 = np.zeros((L, 20), dtype=np.float64)
    w_r2a_strict = float(cal["beta_0"]) * stats_strict["w_esm"]
    w_eb2_strict = build_eb_w_site(
        stats_strict,
        eb2_cfg["beta_prior"],
        eb2_cfg["gamma_eb"],
        eb2_cfg["tau_eb"],
        eb2_cfg["alpha_eb"],
        additive_reviewer_form=eb2_cfg["additive_reviewer_form"],
    )
    w_eb5_strict = build_eb_w_site(
        stats_strict,
        eb5_cfg["beta_prior"],
        eb5_cfg["gamma_eb"],
        eb5_cfg["tau_eb"],
        eb5_cfg["alpha_eb"],
        additive_reviewer_form=False,
    )
    om5_vec = np.full(L, float(eb5_cfg["omega_eb"]), dtype=np.float64)
    om0_vec = np.full(L, float(cal["omega_0"]), dtype=np.float64)

    lco_strict_r0 = eval_lco_cond_ll_f64(
        w_r0, ones_L, om0_vec, float(cal["c_0"]), Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max
    )
    lco_strict_r2a = eval_lco_cond_ll_f64(
        w_r2a_strict, ones_L, ones_L, c_cal, Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max
    )
    lco_strict_eb2 = eval_lco_cond_ll_f64(
        w_eb2_strict, ones_L, ones_L, c_cal, Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max
    )
    lco_strict_eb5 = eval_lco_cond_ll_f64(
        w_eb5_strict, ones_L, om5_vec, c_cal, Qs_in, Qn_in, pi_cf_in, ll_sub, ll_in, tree_spec, m_max=m_max
    )
    lco_strict_r3 = eval_lco_cond_ll_f64(
        job["w_r3_strict"],
        job["alpha_r3_strict"],
        job["omega_r3_strict"],
        c_cal,
        Qs_in,
        Qn_in,
        pi_cf_in,
        ll_sub,
        ll_in,
        tree_spec,
        m_max=m_max,
    )

    # Shared-summary LCO (for paired cluster-bootstrap comparison with archived Table 3 / S-text)
    stats_shared = precompute_eb_site_stats(
        cod_in, aas_in, dmat_in, job["f_esm_full"], pi_aa_full, float(cal["beta_0"])
    )
    w_r2a_shared = float(cal["beta_0"]) * stats_shared["w_esm"]
    w_eb2_shared = build_eb_w_site(
        stats_shared,
        eb2_cfg["beta_prior"],
        eb2_cfg["gamma_eb"],
        eb2_cfg["tau_eb"],
        eb2_cfg["alpha_eb"],
        additive_reviewer_form=eb2_cfg["additive_reviewer_form"],
    )
    w_eb5_shared = build_eb_w_site(
        stats_shared,
        eb5_cfg["beta_prior"],
        eb5_cfg["gamma_eb"],
        eb5_cfg["tau_eb"],
        eb5_cfg["alpha_eb"],
        additive_reviewer_form=False,
    )
    lco_shared_r2a = eval_lco_cond_ll_f64(
        w_r2a_shared, ones_L, ones_L, c_cal, Qs_full, Qn_full, pi_cf_full, ll_sub, ll_in, tree_spec, m_max=m_max
    )
    lco_shared_eb2 = eval_lco_cond_ll_f64(
        w_eb2_shared, ones_L, ones_L, c_cal, Qs_full, Qn_full, pi_cf_full, ll_sub, ll_in, tree_spec, m_max=m_max
    )
    lco_shared_eb5 = eval_lco_cond_ll_f64(
        w_eb5_shared, ones_L, om5_vec, c_cal, Qs_full, Qn_full, pi_cf_full, ll_sub, ll_in, tree_spec, m_max=m_max
    )
    lco_shared_r3 = eval_lco_cond_ll_f64(
        job["w_r3_shared"],
        job["alpha_r3_shared"],
        job["omega_r3_shared"],
        c_cal,
        Qs_full,
        Qn_full,
        pi_cf_full,
        ll_sub,
        ll_in,
        tree_spec,
        m_max=m_max,
    )

    # -------------------------------------------------------------------------
    # 2) Static-Medoid R4 (w_eff_medoid) & Attenuation-Only (rho_i w_i) Full-Tree + Cherries
    # -------------------------------------------------------------------------
    w0 = job["w_r3"].astype(np.float64)
    w_rho = job["w_r4_unary"].astype(np.float64)
    w_med = job["w_eff_medoid"].astype(np.float64)
    a0 = job["alpha_r3"].astype(np.float64)
    o0 = job["omega_r3"].astype(np.float64)
    nbrs = job["nbrs"]
    lam_r3 = float(job["lam_r3"])

    Q3_b, pi3_b, _ = m2_base.build_site_ctmc_batch_f64(Qs_full, Qn_full, pi_cf_full, w0, a0, o0, m_max=m_max)
    sq3, isq3, ev3, vc3 = m2_base.eigh_site_batch_f64(Q3_b, pi3_b)
    ch_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi3_b, sq3, isq3, ev3, vc3, lam_r3, cod, cherries)

    # Static-Medoid R4
    Q_med, pi_med, _ = m2_base.build_site_ctmc_batch_f64(Qs_full, Qn_full, pi_cf_full, w_med, a0, o0, m_max=m_max)
    sq_m, isq_m, ev_m, vc_m = m2_base.eigh_site_batch_f64(Q_med, pi_med)
    tot_med_at_r3 = float(
        m2_base.felsenstein_heterog_from_eigh_f64(pi_med, sq_m, isq_m, ev_m, vc_m, lam_r3, leaf_liks, tree_spec).sum()
    )
    ch_med_at_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi_med, sq_m, isq_m, ev_m, vc_m, lam_r3, cod, cherries)
    res_lam_med = minimize_scalar(
        lambda lc: -float(
            m2_base.felsenstein_heterog_from_eigh_f64(
                pi_med, sq_m, isq_m, ev_m, vc_m, math.exp(float(lc)), leaf_liks, tree_spec
            ).sum()
        ),
        bounds=(math.log(0.05), math.log(15.0)),
        method="bounded",
        options={"xatol": 1e-4, "maxiter": 40},
    )
    lam_med = math.exp(float(res_lam_med.x))
    tot_med_mle = float(
        m2_base.felsenstein_heterog_from_eigh_f64(pi_med, sq_m, isq_m, ev_m, vc_m, lam_med, leaf_liks, tree_spec).sum()
    )
    ch_med_mle = m2_base.eval_sister_cherries_site_indep_f64(pi_med, sq_m, isq_m, ev_m, vc_m, lam_med, cod, cherries)

    # Attenuation-Only (rho_i w_i)
    Q_rho, pi_rho, _ = m2_base.build_site_ctmc_batch_f64(Qs_full, Qn_full, pi_cf_full, w_rho, a0, o0, m_max=m_max)
    sq_r, isq_r, ev_r, vc_r = m2_base.eigh_site_batch_f64(Q_rho, pi_rho)
    tot_rho_at_r3 = float(
        m2_base.felsenstein_heterog_from_eigh_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, lam_r3, leaf_liks, tree_spec).sum()
    )
    ch_rho_at_r3 = m2_base.eval_sister_cherries_site_indep_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, lam_r3, cod, cherries)
    res_lam_rho = minimize_scalar(
        lambda lc: -float(
            m2_base.felsenstein_heterog_from_eigh_f64(
                pi_rho, sq_r, isq_r, ev_r, vc_r, math.exp(float(lc)), leaf_liks, tree_spec
            ).sum()
        ),
        bounds=(math.log(0.05), math.log(15.0)),
        method="bounded",
        options={"xatol": 1e-4, "maxiter": 40},
    )
    lam_rho = math.exp(float(res_lam_rho.x))
    tot_rho_mle = float(
        m2_base.felsenstein_heterog_from_eigh_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, lam_rho, leaf_liks, tree_spec).sum()
    )
    ch_rho_mle = m2_base.eval_sister_cherries_site_indep_f64(pi_rho, sq_r, isq_r, ev_r, vc_r, lam_rho, cod, cherries)

    # -------------------------------------------------------------------------
    # 3) 64-Bridge Hobolth-Stone + Genuine Non-Sign-Flipped Within-Cherry W_cherry Null
    # -------------------------------------------------------------------------
    q_nsyn_aa = Qn_full @ CODON_TO_AA_ONEHOT
    rng_hs = np.random.default_rng(20270 + bidx)
    rng_null = np.random.default_rng(70270 + bidx)
    n_bridges = 64
    delta_r4_tot = 0.0

    undir_edges: List[Tuple[int, int, np.ndarray]] = []
    for ii in range(L):
        for jj, Jm in nbrs[ii]:
            if ii < jj:
                undir_edges.append((ii, jj, Jm))

    # Precollect gene-wide variable transitions across cherries ONLY as documented fallback if a cherry has ==2 var sites
    gene_var_transitions: List[Tuple[int, int]] = []
    for ti, tj, _ in cherries:
        cx_c = cod[:, ti]
        cy_c = cod[:, tj]
        v_c = np.nonzero((cx_c < 61) & (cy_c < 61))[0]
        for s_c in v_c.tolist():
            ax_c = int(CODON_TO_AA_NP[cx_c[s_c]])
            ay_c = int(CODON_TO_AA_NP[cy_c[s_c]])
            if ax_c != ay_c:
                gene_var_transitions.append((ax_c, ay_c))

    w_obs_list: List[float] = []
    w_within_cherry_null_list: List[float] = []
    n_two_var_cherry_events = 0

    for ti, tj, d_pat in cherries:
        T = lam_r3 * float(d_pat)
        cx_all = cod[:, ti]
        cy_all = cod[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = int(valid.size)
        if Lv == 0:
            continue

        # All variable-AA sites in THIS sister cherry (preserving orientation ti -> tj, ZERO sign flip!)
        cherry_var_sites: List[int] = []
        for s_v in valid.tolist():
            if int(CODON_TO_AA_NP[cx_all[s_v]]) != int(CODON_TO_AA_NP[cy_all[s_v]]):
                cherry_var_sites.append(s_v)

        for ii, jj, Jm in undir_edges:
            cxi, cyi = int(cx_all[ii]), int(cy_all[ii])
            cxj, cyj = int(cx_all[jj]), int(cy_all[jj])
            if cxi < 61 and cyi < 61 and cxj < 61 and cyj < 61:
                xi, yi = int(CODON_TO_AA_NP[cxi]), int(CODON_TO_AA_NP[cyi])
                xj, yj = int(CODON_TO_AA_NP[cxj]), int(CODON_TO_AA_NP[cyj])
                if xi != yi and xj != yj:
                    w_ch = 0.5 * float(Jm[xi, xj] + Jm[yi, yj] - Jm[xi, yj] - Jm[yi, xj])
                    w_obs_list.append(w_ch)
                    other_var = [s_v for s_v in cherry_var_sites if s_v != ii and s_v != jj]
                    if other_var:
                        jp = other_var[int(rng_null.integers(0, len(other_var)))]
                        xjp = int(CODON_TO_AA_NP[cx_all[jp]])
                        yjp = int(CODON_TO_AA_NP[cy_all[jp]])
                    else:
                        n_two_var_cherry_events += 1
                        xjp, yjp = gene_var_transitions[int(rng_null.integers(0, len(gene_var_transitions)))]
                    # Genuine non-sign-flipped evaluation on actual J_{ij}
                    w_nu = 0.5 * float(Jm[xi, xjp] + Jm[yi, yjp] - Jm[xi, yjp] - Jm[yi, xjp])
                    w_within_cherry_null_list.append(w_nu)

        # 64-bridge Hobolth-Stone coupled path integral (identical RNG seed 20270 + bidx)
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

        exp_tlam = np.exp(T * ev3[valid])
        u_cx = vc3[valid, cx_v, :]
        u_cy = vc3[valid, cy_v, :]
        p_ab_vec = isq3[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq3[valid, cy_v]
        caches = [
            m2_base._hobolth_stone_site_cache_f64(
                Q3_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi])
            )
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
                    lw_site[si] += float(log_phi_cap_np(de_j, m_max=m_max)) - float(
                        log_phi_cap_np(dw0_j, m_max=m_max)
                    )
                    aa_cur[si] = an
                    for jj, Jm in nbr_v[si]:
                        w_loc[jj] += Jm[an, :] - Jm[ao, :]
                    aff = np.array([si] + [jj for jj, _ in nbr_v[si]], dtype=np.int64)
                    aa_aff = aa_cur[aff]
                    de_aff = w_loc[aff] - w_loc[aff, aa_aff][:, None]
                    dw0_aff = w0_v[aff] - w0_v[aff, aa_aff][:, None]
                    dlam_vec[aff] = ao_v[aff] * np.sum(
                        q_nsyn_aa[c_cur[aff]]
                        * (phi_cap_np(de_aff, m_max=m_max) - phi_cap_np(dw0_aff, m_max=m_max)),
                        axis=-1,
                    )
                else:
                    de_si = w_loc[si] - w_loc[si, an]
                    dw0_si = w0_v[si] - w0_v[si, an]
                    dlam_vec[si] = ao_v[si] * float(
                        np.dot(
                            q_nsyn_aa[cn],
                            phi_cap_np(de_si, m_max=m_max) - phi_cap_np(dw0_si, m_max=m_max),
                        )
                    )
            if T > t_prev:
                lw_site -= (T - t_prev) * dlam_vec
            lw_mat[m] = lw_site

        lws_tot = lw_mat.sum(axis=1)
        delta_r4_tot += float(scipy_logsumexp(lws_tot) - math.log(float(n_bridges)))

    delta_med_ch = float(ch_med_at_r3["cond_ll_total"] - ch_r3["cond_ll_total"])
    delta_rho_ch = float(ch_rho_at_r3["cond_ll_total"] - ch_r3["cond_ll_total"])

    return {
        "bundle_idx": bidx,
        "gene_id": gid,
        "cluster_id": cid,
        "L_core": L,
        "n_obs": n_obs,
        "n_out_obs": n_out_obs,
        "lco_strict": {
            "r0_ll": lco_strict_r0,
            "r2a_ll": lco_strict_r2a,
            "eb2_ll": lco_strict_eb2,
            "eb5_ll": lco_strict_eb5,
            "r3_ll": lco_strict_r3,
        },
        "lco_shared": {
            "r2a_ll": lco_shared_r2a,
            "eb2_ll": lco_shared_eb2,
            "eb5_ll": lco_shared_eb5,
            "r3_ll": lco_shared_r3,
        },
        "static_medoid_r4": {
            "mle_1param": {
                **m2_base._info_criteria(tot_med_mle, 1, n_obs, L),
                "lambda": lam_med,
                "tree_total_ll": tot_med_mle,
                "sister_cherry": ch_med_mle,
            },
            "fixed_lam_r3": {
                **m2_base._info_criteria(tot_med_at_r3, 1, n_obs, L),
                "lambda": lam_r3,
                "tree_total_ll": tot_med_at_r3,
                "sister_cherry": ch_med_at_r3,
            },
        },
        "attenuation_only_r4": {
            "mle_1param": {
                **m2_base._info_criteria(tot_rho_mle, 1, n_obs, L),
                "lambda": lam_rho,
                "tree_total_ll": tot_rho_mle,
                "sister_cherry": ch_rho_mle,
            },
            "fixed_lam_r3": {
                **m2_base._info_criteria(tot_rho_at_r3, 1, n_obs, L),
                "lambda": lam_r3,
                "tree_total_ll": tot_rho_at_r3,
                "sister_cherry": ch_rho_at_r3,
            },
        },
        "r4_cherries": {
            "n_cherry_pairs": int(ch_r3["n_pairs"]),
            "n_var_aa_pairs": int(ch_r3["n_var_aa_pairs"]),
            "r4_total_delta_nats": delta_r4_tot,
            "static_medoid_delta_nats": delta_med_ch,
            "attenuation_only_delta_nats": delta_rho_ch,
            "dynamic_over_medoid_nats": delta_r4_tot - delta_med_ch,
            "w_obs": w_obs_list,
            "w_null_within_cherry": w_within_cherry_null_list,
            "n_two_var_cherry_events": n_two_var_cherry_events,
        },
    }


def cluster_bootstrap_ratio_and_mean(
    cluster_ids_ordered: List[int],
    num_by_cluster: np.ndarray,
    den_by_cluster: np.ndarray,
    n_genes_by_cluster: np.ndarray,
    total_target_genes: int = 100,
    n_boot: int = 5000,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """5,000-replicate whole-cluster bootstrap for pooled observation-weighted ratio, cluster mean, and scaled total."""
    C = len(cluster_ids_ordered)
    valid_c = den_by_cluster > 0
    per_c_mean = np.where(valid_c, num_by_cluster / np.maximum(den_by_cluster, 1e-30), 0.0)

    obs_pooled = float(np.sum(num_by_cluster) / max(float(np.sum(den_by_cluster)), 1e-30))
    obs_cmean = float(np.mean(per_c_mean[valid_c])) if np.any(valid_c) else 0.0
    obs_total = float(np.sum(num_by_cluster))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, C, size=(n_boot, C))
    num_b = np.sum(num_by_cluster[draws], axis=1)
    den_b = np.sum(den_by_cluster[draws], axis=1)
    ng_b = np.sum(n_genes_by_cluster[draws], axis=1)

    pooled_b = num_b / np.maximum(den_b, 1e-30)
    scaled_tot_b = num_b * (float(total_target_genes) / np.maximum(ng_b, 1.0))

    cmean_b = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        vc = valid_c[draws[b]]
        cmean_b[b] = float(np.mean(per_c_mean[draws[b]][vc])) if np.any(vc) else 0.0

    nz_c = per_c_mean[valid_c]
    nz_c_nonz = nz_c[np.abs(nz_c) > 1e-15]
    wil_p = float(wilcoxon(nz_c_nonz).pvalue) if nz_c_nonz.size >= 5 else None
    tt_p = float(ttest_1samp(nz_c, 0.0).pvalue) if nz_c.size >= 5 else None

    return {
        "n_clusters": int(C),
        "n_active_clusters": int(np.sum(valid_c)),
        "n_boot": int(n_boot),
        "pooled_per_obs": obs_pooled,
        "pooled_per_obs_ci95": [float(np.percentile(pooled_b, 2.5)), float(np.percentile(pooled_b, 97.5))],
        "cluster_mean_per_obs": obs_cmean,
        "cluster_mean_per_obs_ci95": [float(np.percentile(cmean_b, 2.5)), float(np.percentile(cmean_b, 97.5))],
        "total_nats": obs_total,
        "total_nats_cluster_scaled_ci95": [
            float(np.percentile(scaled_tot_b, 2.5)),
            float(np.percentile(scaled_tot_b, 97.5)),
        ],
        "n_clusters_positive": int(np.sum(nz_c > 0.0)),
        "cluster_level_wilcoxon_two_sided_p": wil_p,
        "cluster_level_ttest_two_sided_p": tt_p,
    }


def extract_disjoint_newick_sister_cherries(
    enc_newick: str,
    enc_taxa: Sequence[str],
    dist_mat: np.ndarray,
) -> List[Tuple[int, int, float]]:
    """Extract true phylogenetic disjoint sister-leaf pairs (ti, tj, d_pat) directly from a Newick tree."""
    root, _ = parse_newick(enc_newick)
    t2i = {t: idx for idx, t in enumerate(enc_taxa)}
    cherries: List[Tuple[int, int, float]] = []

    def _walk(node):
        leaf_ch = [ch for ch in node.children if (not ch.children) and (ch.name in t2i)]
        if len(node.children) == 2 and len(leaf_ch) == 2:
            ti, tj = int(t2i[leaf_ch[0].name]), int(t2i[leaf_ch[1].name])
            cherries.append((ti, tj, max(float(dist_mat[ti, tj]), 1e-5)))
            return
        for ch in node.children:
            _walk(ch)

    _walk(root)
    return cherries


def build_site_ctmc_batch_local(
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_vec: np.ndarray,
    m_max: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    L = w_site.shape[0]
    Q_b = np.zeros((L, 61, 61), dtype=np.float64)
    pi_b = np.zeros((L, 61), dtype=np.float64)
    for i in range(L):
        wc = w_site[i, CODON_TO_AA_NP]
        wc_s = np.clip(wc - np.max(wc), -70.0, 0.0)
        pii = pi_cf * np.exp(wc_s)
        pii /= pii.sum()
        d = wc_s[None, :] - wc_s[:, None]
        phi = phi_cap_np(d, m_max=m_max)
        Qi = float(alpha_vec[i]) * (Q_syn + float(omega_vec[i]) * Q_nsyn * phi)
        np.fill_diagonal(Qi, 0.0)
        np.fill_diagonal(Qi, -Qi.sum(axis=1))
        Q_b[i] = Qi
        pi_b[i] = pii
    return Q_b, pi_b


def eval_matched_site_ctmc_on_cherries(
    Q_b: np.ndarray,
    pi_b: np.ndarray,
    c_scale: float,
    enc_codons: np.ndarray,
    cherries: Sequence[Tuple[int, int, float]],
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Evaluate matched single-direction (ti -> tj) disjoint sister-cherry scores + change/dest decomposition."""
    cond_all: List[float] = []
    stat_all: List[float] = []
    var_cod_all: List[float] = []
    var_aa_all: List[float] = []
    var_aa_change_lp: List[float] = []
    var_aa_dest_codon_lp: List[float] = []
    var_aa_dest_aa_lp: List[float] = []

    aa_idx_61 = CODON_TO_AA_NP.astype(np.int64)

    for ti, tj, d_raw in cherries:
        t_br = float(c_scale) * float(d_raw)
        P_b = compute_branch_probs_batch(Q_b, pi_b, np.array([t_br], dtype=np.float64))[:, 0, :, :]
        cx = enc_codons[:, ti]
        cy = enc_codons[:, tj]
        valid = np.nonzero((cx < 61) & (cy < 61))[0]
        if valid.size == 0:
            continue
        cx_v = cx[valid]
        cy_v = cy[valid]
        P_v = P_b[valid]
        pi_v = pi_b[valid]
        ar = np.arange(valid.size)

        lpi = np.log(np.maximum(pi_v[ar, cx_v], 1e-300))
        ltr = np.log(np.maximum(P_v[ar, cx_v, cy_v], 1e-300))
        stat_all.extend(lpi.tolist())
        cond_all.extend(ltr.tolist())

        vc = cx_v != cy_v
        if np.any(vc):
            var_cod_all.extend(ltr[vc].tolist())

        ax_v = aa_idx_61[cx_v]
        ay_v = aa_idx_61[cy_v]
        va = ax_v != ay_v
        if np.any(va):
            for loc_i in np.nonzero(va)[0].tolist():
                row_p = P_v[loc_i, int(cx_v[loc_i]), :]  # [61]
                ax_cur = int(ax_v[loc_i])
                ay_cur = int(ay_v[loc_i])
                diff_aa_mask = aa_idx_61 != ax_cur
                same_dest_aa_mask = aa_idx_61 == ay_cur
                p_change = max(float(np.sum(row_p[diff_aa_mask])), 1e-300)
                p_cy = max(float(row_p[int(cy_v[loc_i])]), 1e-300)
                p_ay = max(float(np.sum(row_p[same_dest_aa_mask])), 1e-300)

                lp_tot = math.log(p_cy)
                lp_chg = math.log(p_change)
                lp_dst_cod = math.log(p_cy / p_change)
                lp_dst_aa = math.log(p_ay / p_change)
                var_aa_all.append(lp_tot)
                var_aa_change_lp.append(lp_chg)
                var_aa_dest_codon_lp.append(lp_dst_cod)
                var_aa_dest_aa_lp.append(lp_dst_aa)

    va_arr = np.array(var_aa_all, dtype=np.float64)
    q25, med, q75 = [float(x) for x in np.percentile(va_arr, [25, 50, 75])]
    summary = {
        "n_unique_cherries": len(cherries),
        "n_pair_codons": len(cond_all),
        "n_var_codon_obs": len(var_cod_all),
        "n_var_aa_obs": int(va_arr.size),
        "stationary_ll_per_codon": float(np.mean(stat_all)),
        "cond_ll_per_codon": float(np.mean(cond_all)),
        "cond_ll_total": float(np.sum(cond_all)),
        "joint_ll_per_codon": float(np.mean(stat_all) + np.mean(cond_all)),
        "var_codon_cond_ll": float(np.mean(var_cod_all)),
        "var_aa_cond_ll_mean": float(np.mean(va_arr)),
        "var_aa_cond_ll_q25": q25,
        "var_aa_cond_ll_median": med,
        "var_aa_cond_ll_q75": q75,
        "var_aa_geom_mean_prob": float(math.exp(float(np.mean(va_arr)))),
        "var_aa_log_p_aa_change_mean": float(np.mean(var_aa_change_lp)),
        "var_aa_log_p_dest_codon_given_aa_change_mean": float(np.mean(var_aa_dest_codon_lp)),
        "var_aa_log_p_dest_aa_given_aa_change_mean": float(np.mean(var_aa_dest_aa_lp)),
    }
    return summary, va_arr


def eval_tpk1_foxp3_disjoint_sisters_and_r4(
    prefix: str,
    r3_model,
    r4_head,
    cal: Dict[str, Any],
    r4_cfg: Dict[str, Any],
    m_max: float,
    sp_tf_entry: Dict[str, Any],
    stratified_eq_s9_entry: Dict[str, Any],
) -> Dict[str, Any]:
    gdir = PAPER_DIR / "data" / prefix
    b = np.load(gdir / f"{prefix}_bundle.npz")
    ek = np.load(gdir / f"{prefix}_v4_k4_edges.npz")
    k4_paper = np.load(gdir / f"{prefix}_v4_k4_esm2.npz")
    fel_npz = np.load(gdir / f"{prefix}_v4_fel_site_params.npz")
    meta = load_strict_json(gdir / f"{prefix}_meta.json")
    r02 = load_strict_json(gdir / f"{prefix}_v4_rungs0_2.json")
    r34 = load_strict_json(gdir / f"{prefix}_v4_rungs3_4.json")

    cod = b["enc_codons"].astype(np.int64)
    aas = b["enc_aas"].astype(np.int64)
    dmat = b["dist_mat"].astype(np.float64)
    L, N = cod.shape
    n_obs = int(np.sum(cod < 61))
    ones_L = np.ones(L, dtype=np.float64)
    zeros_w = np.zeros((L, 20), dtype=np.float64)

    land = infer_full_gene_sparsej_landscape(
        cod,
        aas,
        dmat,
        ek["f_esm"],
        ek["sigma_esm"],
        ek["edge_src"],
        ek["edge_dst"],
        ek["edge_rev"],
        ek["edge_feat"],
        r3_model,
        r4_head,
        cal,
        r4_cfg,
        m_max,
        torch.device("cpu"),
    )
    sis_cherries = extract_disjoint_newick_sister_cherries(meta["enc_newick"], meta["enc_taxa"], dmat)

    # Newick tree arrays for Static-Medoid R4 & CLI-2p Rung 0 full-tree Felsenstein fits
    _, postorder = parse_newick(meta["enc_newick"])
    _, leaf_lik, children_map, branch_lengths = prepare_tree_arrays(postorder, meta["enc_taxa"], cod)

    pi_pos, pi_cf, _ = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    dna_mle = r02["dna_mutation_mle"]
    _, Qs_mle, Qn_mle, _ = build_multihit_qmut(
        pi_pos, pi_cf, kappa=dna_mle["kappa"], delta_2h=dna_mle["delta_2h"], delta_3h=dna_mle["delta_3h"]
    )

    # Rung 0 (5p ML tutorial)
    c_r0 = float(r02["rungs"]["Rung0_MG94_MultiHit"]["biology"]["c_tree"])
    om_r0 = float(r02["rungs"]["Rung0_MG94_MultiHit"]["biology"]["omega"])
    Q0_b, pi0_b = build_site_ctmc_batch_local(Qs_mle, Qn_mle, pi_cf, zeros_w, ones_L, ones_L * om_r0, m_max=m_max)
    s_r0, va_r0 = eval_matched_site_ctmc_on_cherries(Q0_b, pi0_b, c_r0, cod, sis_cherries)

    # Rung 1 (+FEL)
    Q1_b, pi1_b = build_site_ctmc_batch_local(
        Qs_mle,
        Qn_mle,
        pi_cf,
        zeros_w,
        fel_npz["alphas1"].astype(np.float64),
        fel_npz["omegas1"].astype(np.float64),
        m_max=m_max,
    )
    s_r1, va_r1 = eval_matched_site_ctmc_on_cherries(Q1_b, pi1_b, c_r0, cod, sis_cherries)

    # Rung 2a (+K4 ESM-2)
    b2a = float(r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]["beta_0"])
    c2a = float(r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]["c_tree"])
    om2a = float(r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]["omega_e"])
    w2a = b2a * k4_paper["w_esm"].astype(np.float64)
    Q2a_b, pi2a_b = build_site_ctmc_batch_local(Qs_mle, Qn_mle, pi_cf, w2a, ones_L, ones_L * om2a, m_max=m_max)
    s_r2a, va_r2a = eval_matched_site_ctmc_on_cherries(Q2a_b, pi2a_b, c2a, cod, sis_cherries)

    # Rung 2b (+ExcessFEL)
    Q2b_b, pi2b_b = build_site_ctmc_batch_local(
        Qs_mle,
        Qn_mle,
        pi_cf,
        w2a,
        fel_npz["alphas2b"].astype(np.float64),
        fel_npz["omega_es2b"].astype(np.float64),
        m_max=m_max,
    )
    s_r2b, va_r2b = eval_matched_site_ctmc_on_cherries(Q2b_b, pi2b_b, c2a, cod, sis_cherries)

    # Rung 3 (HyphAeon-Site, 1p c_r3)
    c_r3 = float(sp_tf_entry["tree_log_likelihood"]["c_tree_r3"])
    Q3_b, pi3_b = build_site_ctmc_batch_local(
        land["Q_syn"], land["Q_nsyn"], land["pi_cf"], land["w_r3"], land["alpha_r3"], land["omega_r3"], m_max=m_max
    )
    s_r3, va_r3 = eval_matched_site_ctmc_on_cherries(Q3_b, pi3_b, c_r3, cod, sis_cherries)

    # Static-Medoid R4 (both at c_r3 and 1-scalar Newick tree MLE c_med)
    Qmed_b, pimed_b = build_site_ctmc_batch_local(
        land["Q_syn"],
        land["Q_nsyn"],
        land["pi_cf"],
        land["w_eff_medoid"],
        land["alpha_r3"],
        land["omega_r3"],
        m_max=m_max,
    )
    tot_ll_med_at_r3 = float(
        felsenstein_site_lls(Qmed_b, pimed_b, c_r3, postorder, leaf_lik, children_map, branch_lengths).sum()
    )
    res_c_med = minimize_scalar(
        lambda lc: -float(
            felsenstein_site_lls(
                Qmed_b, pimed_b, math.exp(float(lc)), postorder, leaf_lik, children_map, branch_lengths
            ).sum()
        ),
        bounds=(math.log(0.05), math.log(15.0)),
        method="bounded",
        options={"xatol": 1e-4, "maxiter": 45},
    )
    c_med_mle = math.exp(float(res_c_med.x))
    tot_ll_med_mle = float(
        felsenstein_site_lls(Qmed_b, pimed_b, c_med_mle, postorder, leaf_lik, children_map, branch_lengths).sum()
    )
    s_med_at_r3, va_med_at_r3 = eval_matched_site_ctmc_on_cherries(Qmed_b, pimed_b, c_r3, cod, sis_cherries)
    s_med_mle, _ = eval_matched_site_ctmc_on_cherries(Qmed_b, pimed_b, c_med_mle, cod, sis_cherries)

    # Attenuation-Only (rho_i w_i) at c_r3
    Qrho_b, pirho_b = build_site_ctmc_batch_local(
        land["Q_syn"],
        land["Q_nsyn"],
        land["pi_cf"],
        land["w_r4_unary"],
        land["alpha_r3"],
        land["omega_r3"],
        m_max=m_max,
    )
    s_rho_at_r3, _ = eval_matched_site_ctmc_on_cherries(Qrho_b, pirho_b, c_r3, cod, sis_cherries)

    # Exact 64-bridge Hobolth-Stone Rung 4 on disjoint sister cherries (seed=2027 matching m3_audit_graph_coverage.py)
    Q3_f64, pi3_f64, _ = m2_base.build_site_ctmc_batch_f64(
        land["Q_syn"], land["Q_nsyn"], land["pi_cf"], land["w_r3"], land["alpha_r3"], land["omega_r3"], m_max=m_max
    )
    sq3, isq3, ev3, vc3 = m2_base.eigh_site_batch_f64(Q3_f64, pi3_f64)
    q_nsyn_aa = land["Q_nsyn"] @ CODON_TO_AA_ONEHOT
    n_bridges = 64
    rng_hs = np.random.default_rng(2027)
    rng_null = np.random.default_rng(92027)

    undir_edges = [(i, j, Jm) for (i, j), Jm in sorted(land["pair_map"].items()) if i < j]
    gene_var_tr: List[Tuple[int, int]] = []
    for ti, tj, _ in sis_cherries:
        cx_c, cy_c = cod[:, ti], cod[:, tj]
        for sv in np.nonzero((cx_c < 61) & (cy_c < 61))[0].tolist():
            ax_c, ay_c = int(CODON_TO_AA_NP[cx_c[sv]]), int(CODON_TO_AA_NP[cy_c[sv]])
            if ax_c != ay_c:
                gene_var_tr.append((ax_c, ay_c))

    delta_hs_sis = 0.0
    ess_sis: List[float] = []
    r4_all_local_lp: List[float] = []
    r4_var_cod_local_lp: List[float] = []
    r4_var_aa_local_lp: List[float] = []
    w_sis_obs: List[float] = []
    w_sis_null: List[float] = []

    for ti, tj, d_pat in sis_cherries:
        T = c_r3 * float(d_pat)
        cx_all = cod[:, ti]
        cy_all = cod[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = int(valid.size)
        if Lv == 0:
            continue

        cherry_var_sites = [
            sv for sv in valid.tolist() if int(CODON_TO_AA_NP[cx_all[sv]]) != int(CODON_TO_AA_NP[cy_all[sv]])
        ]
        for ii, jj, Jm in undir_edges:
            cxi, cyi, cxj, cyj = int(cx_all[ii]), int(cy_all[ii]), int(cx_all[jj]), int(cy_all[jj])
            if cxi < 61 and cyi < 61 and cxj < 61 and cyj < 61:
                xi, yi = int(CODON_TO_AA_NP[cxi]), int(CODON_TO_AA_NP[cyi])
                xj, yj = int(CODON_TO_AA_NP[cxj]), int(CODON_TO_AA_NP[cyj])
                if xi != yi and xj != yj:
                    w_sis_obs.append(0.5 * float(Jm[xi, xj] + Jm[yi, yj] - Jm[xi, yj] - Jm[yi, xj]))
                    other_v = [sv for sv in cherry_var_sites if sv != ii and sv != jj]
                    if other_v:
                        jp = other_v[int(rng_null.integers(0, len(other_v)))]
                        xjp, yjp = int(CODON_TO_AA_NP[cx_all[jp]]), int(CODON_TO_AA_NP[cy_all[jp]])
                    else:
                        xjp, yjp = gene_var_tr[int(rng_null.integers(0, len(gene_var_tr)))]
                    w_sis_null.append(0.5 * float(Jm[xi, xjp] + Jm[yi, yjp] - Jm[xi, yjp] - Jm[yi, xjp]))

        cx_v = cx_all[valid].astype(np.int64)
        cy_v = cy_all[valid].astype(np.int64)
        exp_tlam = np.exp(T * ev3[valid])
        u_cx = vc3[valid, cx_v, :]
        u_cy = vc3[valid, cy_v, :]
        p_ab_vec = np.maximum(
            isq3[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq3[valid, cy_v], 1e-300
        )
        r3_lp_vec = np.log(p_ab_vec)

        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in land["nbrs"][g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w0_v = land["w_r3"][valid].astype(np.float64)
        watt_v = land["w_r4_unary"][valid].astype(np.float64)
        ao_v = (land["alpha_r3"][valid] * land["omega_r3"][valid]).astype(np.float64)
        ar_Lv = np.arange(Lv)

        caches = [
            m2_base._hobolth_stone_site_cache_f64(
                Q3_f64[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi])
            )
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
                    lw_site[si] += float(log_phi_cap_np(de_j, m_max=m_max)) - float(
                        log_phi_cap_np(dw0_j, m_max=m_max)
                    )
                    aa_cur[si] = an
                    for jj, Jm in nbr_v[si]:
                        w_loc[jj] += Jm[an, :] - Jm[ao, :]
                    aff = np.array([si] + [jj for jj, _ in nbr_v[si]], dtype=np.int64)
                    aa_aff = aa_cur[aff]
                    de_aff = w_loc[aff] - w_loc[aff, aa_aff][:, None]
                    dw0_aff = w0_v[aff] - w0_v[aff, aa_aff][:, None]
                    dlam_vec[aff] = ao_v[aff] * np.sum(
                        q_nsyn_aa[c_cur[aff]]
                        * (phi_cap_np(de_aff, m_max=m_max) - phi_cap_np(dw0_aff, m_max=m_max)),
                        axis=-1,
                    )
                else:
                    de_si = w_loc[si] - w_loc[si, an]
                    dw0_si = w0_v[si] - w0_v[si, an]
                    dlam_vec[si] = ao_v[si] * float(
                        np.dot(
                            q_nsyn_aa[cn],
                            phi_cap_np(de_si, m_max=m_max) - phi_cap_np(dw0_si, m_max=m_max),
                        )
                    )
            if T > t_prev:
                lw_site -= (T - t_prev) * dlam_vec
            lw_mat[m] = lw_site

        lws_tot = lw_mat.sum(axis=1)
        d_ch = float(scipy_logsumexp(lws_tot) - math.log(float(n_bridges)))
        delta_hs_sis += d_ch
        wn = np.exp(lws_tot - scipy_logsumexp(lws_tot))
        ess_sis.append(float(1.0 / np.sum(wn * wn)))

        site_marg_delta = scipy_logsumexp(lw_mat, axis=0) - math.log(float(n_bridges))
        r4_site_lp = r3_lp_vec + site_marg_delta
        r4_all_local_lp.extend(r4_site_lp.tolist())
        vc_m = cx_v != cy_v
        va_m = CODON_TO_AA_NP[cx_v] != CODON_TO_AA_NP[cy_v]
        if np.any(vc_m):
            r4_var_cod_local_lp.extend(r4_site_lp[vc_m].tolist())
        if np.any(va_m):
            r4_var_aa_local_lp.extend(r4_site_lp[va_m].tolist())

    va_r4 = np.array(r4_var_aa_local_lp, dtype=np.float64)
    assert va_r0.size == va_r1.size == va_r2a.size == va_r2b.size == va_r3.size == va_med_at_r3.size == va_r4.size

    delta_med_sis = float(s_med_at_r3["cond_ll_total"] - s_r3["cond_ll_total"])
    delta_rho_sis = float(s_rho_at_r3["cond_ll_total"] - s_r3["cond_ll_total"])

    w_obs_arr = np.array(w_sis_obs, dtype=np.float64)
    w_nul_arr = np.array(w_sis_null, dtype=np.float64)
    nz_o = w_obs_arr[np.abs(w_obs_arr) > 1e-12]
    nz_n = w_nul_arr[np.abs(w_nul_arr) > 1e-12]

    # FOXP3 ClinVar domain counts & regional likelihood gains
    clinvar_regions = None
    if prefix == "foxp3":
        reg_counts: Dict[str, Dict[str, int]] = {
            "nterm_1_336": {"pathogenic": 0, "benign": 0, "total": 0},
            "forkhead_337_421": {"pathogenic": 0, "benign": 0, "total": 0},
            "cterm_422_431": {"pathogenic": 0, "benign": 0, "total": 0},
        }
        for cv_row in meta["clinvar"]:
            pos1 = int(cv_row["hg38_pos1"])
            cid_1 = int(cv_row["core_idx"]) + 1
            assert pos1 == cid_1, (pos1, cid_1)
            is_path = int(cv_row["label"]) == 1
            if 1 <= pos1 <= 336:
                rk = "nterm_1_336"
            elif 337 <= pos1 <= 421:
                rk = "forkhead_337_421"
            else:
                rk = "cterm_422_431"
            reg_counts[rk]["pathogenic" if is_path else "benign"] += 1
            reg_counts[rk]["total"] += 1
        clinvar_regions = {
            "by_region": reg_counts,
            "total_pathogenic": sum(v["pathogenic"] for v in reg_counts.values()),
            "total_benign": sum(v["benign"] for v in reg_counts.values()),
            "total_variants": len(meta["clinvar"]),
            "domain_gains_2a_over_0_nats_per_site": r02["domain_gains_2a_over_0"],
            "domain_gains_3_over_0_nats_per_site": r34["domain_gains_3_over_0"],
        }

    # TPK1 ProteinGym Spearman across Rung 2a, Rung 3, Rung 4 (for Fig. 3D caption check)
    dms_spearman = None
    if prefix == "tpk1" and meta.get("proteingym"):
        pg_rows = meta["proteingym"]
        wt_v = np.array([AA_ORDER.index(r["ref_aa"]) for r in pg_rows], dtype=np.int64)
        ci_v = np.array([int(r["core_idx"]) for r in pg_rows], dtype=np.int64)
        al_v = np.array([int(r["alt_idx"]) for r in pg_rows], dtype=np.int64)
        dms_y = np.array([float(r["dms_score"]) for r in pg_rows], dtype=np.float64)
        de_2a = w2a[ci_v, al_v] - w2a[ci_v, wt_v]
        de_r3 = land["w_r3"][ci_v, al_v] - land["w_r3"][ci_v, wt_v]
        hg38_aa = np.where(aas[:, 0] < 20, aas[:, 0], np.argmax(land["pi_site"], axis=-1))
        w_r4_hg38 = land["w_r4_unary"].copy()
        for ii in range(L):
            for jj, Jm in land["nbrs"][ii]:
                w_r4_hg38[ii] += Jm[:, int(hg38_aa[jj])]
        de_r4 = w_r4_hg38[ci_v, al_v] - w_r4_hg38[ci_v, wt_v]
        dms_spearman = {
            "n_variants": len(pg_rows),
            "rung2a_spearman": float(spearmanr(de_2a, dms_y).statistic),
            "rung3_spearman": float(spearmanr(de_r3, dms_y).statistic),
            "rung4_spearman": float(spearmanr(de_r4, dms_y).statistic),
        }

    # Check hg38-seeded legacy vs ancestral-root simulation JSD & Grantham units
    r0_sim = r02["rungs"]["Rung0_MG94_MultiHit"]["simulation_64taxa"]
    r0_leg = r02["rungs"]["Rung0_MG94_MultiHit"]["simulation_64taxa_hg38_root_legacy"]

    out_entry: Dict[str, Any] = {
        "gene_id": meta["gene_id"],
        "L_core": L,
        "n_non_gap_codons": n_obs,
        "k4_neff": compute_k4_neff_stats(cod, aas, dmat),
        "disjoint_sister_cherries": {
            "n_cherries": len(sis_cherries),
            "n_pair_codons": int(s_r3["n_pair_codons"]),
            "n_var_aa_obs": int(s_r3["n_var_aa_obs"]),
            "hobolth_stone_64bridge_total_delta_nats": delta_hs_sis,
            "hobolth_stone_64bridge_per_pair_codon": delta_hs_sis / max(int(s_r3["n_pair_codons"]), 1),
            "static_medoid_delta_nats_at_c_r3": delta_med_sis,
            "static_medoid_share": delta_med_sis / delta_hs_sis if abs(delta_hs_sis) > 1e-12 else 0.0,
            "attenuation_only_delta_nats_at_c_r3": delta_rho_sis,
            "dynamic_epistasis_over_medoid_nats": delta_hs_sis - delta_med_sis,
            "mean_ESS_of_64": float(np.mean(ess_sis)),
            "W_cherry_disjoint_sisters": {
                "n_events": int(w_obs_arr.size),
                "mean_nats": float(np.mean(w_obs_arr)),
                "median_nats": float(np.median(w_obs_arr)),
                "frac_positive": float(np.mean(w_obs_arr > 0.0)),
                "wilcoxon_two_sided_p": float(wilcoxon(nz_o).pvalue) if nz_o.size >= 5 else None,
                "within_cherry_non_sign_flipped_null_mean_nats": float(np.mean(w_nul_arr)),
                "within_cherry_non_sign_flipped_null_wilcoxon_p": (
                    float(wilcoxon(nz_n).pvalue) if nz_n.size >= 5 else None
                ),
            },
            "matched_models": {
                "Rung0_MG94_MultiHit_5p": s_r0,
                "Rung1_FEL_5_plus_2L": s_r1,
                "Rung2a_K4_ESM2_6p": s_r2a,
                "Rung2b_ExcessFEL_6_plus_2L": s_r2b,
                "Rung3_HyphAeon_Site_1p": s_r3,
                "Static_Medoid_R4_at_c_r3": s_med_at_r3,
                "Static_Medoid_R4_1p_MLE": {
                    "c_tree_mle": c_med_mle,
                    "tree_total_ll": tot_ll_med_mle,
                    "tree_ll_per_codon": tot_ll_med_mle / L,
                    "bic": 1.0 * math.log(n_obs) - 2.0 * tot_ll_med_mle,
                    "aic": 2.0 - 2.0 * tot_ll_med_mle,
                    "tree_total_ll_at_c_r3": tot_ll_med_at_r3,
                    "cherry_decomp": s_med_mle,
                },
                "Rung4_SparseJ_64bridge_local_factor_diagnostic": {
                    "note": (
                        "Sitewise log-mean-exp of local Hobolth-Stone bridge factors added to Rung 3 log P(c_y | c_x, T); "
                        "diagnostic for variable-site transitions rather than a normalized site-marginal probability."
                    ),
                    "n_pair_codons": len(r4_all_local_lp),
                    "n_var_aa_obs": int(va_r4.size),
                    "cond_ll_per_codon_joint_iwae": float(
                        (s_r3["cond_ll_total"] + delta_hs_sis) / max(int(s_r3["n_pair_codons"]), 1)
                    ),
                    "cond_ll_per_codon_local_factor": float(np.mean(r4_all_local_lp)),
                    "var_codon_cond_ll_local_factor": float(np.mean(r4_var_cod_local_lp)),
                    "var_aa_cond_ll_mean": float(np.mean(va_r4)),
                    "var_aa_cond_ll_q25": float(np.percentile(va_r4, 25)),
                    "var_aa_cond_ll_median": float(np.percentile(va_r4, 50)),
                    "var_aa_cond_ll_q75": float(np.percentile(va_r4, 75)),
                    "var_aa_geom_mean_factor": float(math.exp(float(np.mean(va_r4)))),
                },
            },
        },
        "stratified_16_tip_pairs_reference": stratified_eq_s9_entry,
        "simulation_audit": {
            "natural_grantham_from_anc_map_root": float(
                r0_sim["true_ref_vs_ancestral_map"]["mean_grantham_from_anc_root"]
            ),
            "natural_grantham_from_hg38": float(r0_leg["true_ref"]["mean_grantham_from_hg38"]),
            "natural_aa_div": float(r0_sim["true_ref_vs_ancestral_map"]["mean_pairwise_aa_div"]),
            "ancestral_root_jsd_and_grantham": {
                "Rung0": {
                    "mean_site_jsd": float(r02["rungs"]["Rung0_MG94_MultiHit"]["simulation_64taxa"]["mean_site_jsd"]),
                    "grantham_from_sampled_root": float(
                        r02["rungs"]["Rung0_MG94_MultiHit"]["simulation_64taxa"]["mean_grantham_from_sampled_root"]
                    ),
                    "hg38_root_legacy_jsd": float(
                        r02["rungs"]["Rung0_MG94_MultiHit"]["simulation_64taxa_hg38_root_legacy"]["mean_site_jsd"]
                    ),
                },
                "Rung1_FEL": {
                    "mean_site_jsd": float(
                        r02["rungs"]["Rung1_MG94_MultiHit_FEL"]["simulation_64taxa"]["mean_site_jsd"]
                    ),
                    "grantham_from_sampled_root": float(
                        r02["rungs"]["Rung1_MG94_MultiHit_FEL"]["simulation_64taxa"]["mean_grantham_from_sampled_root"]
                    ),
                    "hg38_root_legacy_jsd": float(
                        r02["rungs"]["Rung1_MG94_MultiHit_FEL"]["simulation_64taxa_hg38_root_legacy"]["mean_site_jsd"]
                    ),
                },
                "Rung2a": {
                    "mean_site_jsd": float(
                        r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["simulation_64taxa"]["mean_site_jsd"]
                    ),
                    "grantham_from_sampled_root": float(
                        r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["simulation_64taxa"][
                            "mean_grantham_from_sampled_root"
                        ]
                    ),
                },
                "Rung2b_ExcessFEL": {
                    "mean_site_jsd": float(
                        r02["rungs"]["Rung2b_Dispersed_ESM2_ExcessFEL"]["simulation_64taxa"]["mean_site_jsd"]
                    ),
                    "grantham_from_sampled_root": float(
                        r02["rungs"]["Rung2b_Dispersed_ESM2_ExcessFEL"]["simulation_64taxa"][
                            "mean_grantham_from_sampled_root"
                        ]
                    ),
                },
                "Rung3": r34["rungs"]["Rung3_HyphAeon_Site"]["simulation_64taxa"],
                "Rung4": r34["rungs"]["Rung4_HyphAeon_Full"]["simulation_64taxa"],
            },
        },
    }
    if prefix == "tpk1":
        # Store exact per-observation Var-AA vectors on TPK1 disjoint sister cherries so Fig. 3A plots 100% matched arrays
        out_entry["disjoint_sister_var_aa_vectors"] = {
            "Rung0": [round(float(x), 6) for x in va_r0.tolist()],
            "Rung1_FEL": [round(float(x), 6) for x in va_r1.tolist()],
            "Rung2a": [round(float(x), 6) for x in va_r2a.tolist()],
            "Rung2b_ExcessFEL": [round(float(x), 6) for x in va_r2b.tolist()],
            "Rung3": [round(float(x), 6) for x in va_r3.tolist()],
            "Static_Medoid_R4": [round(float(x), 6) for x in va_med_at_r3.tolist()],
            "Rung4_SparseJ_64bridge": [round(float(x), 6) for x in va_r4.tolist()],
        }
        out_entry["proteingym_dms_spearman"] = dms_spearman
    if clinvar_regions is not None:
        out_entry["foxp3_clinvar_and_domains"] = clinvar_regions
    return out_entry


def audit_checkpoint_parameters_and_architecture(ckpt_p: Path) -> Dict[str, Any]:
    raw_ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    resolved = resolve_r3_checkpoint_payload(raw_ck)
    cfg = resolved["cfg"]
    cal = resolved["calib"]
    r4_cfg = resolved["r4_cfg"]
    m_max = float(resolved["m_max"])

    aeon = PhyloAxialTransformer(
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
    # Apply exact historical Stage-2 Rung-3 freeze mask from load_pretrained_aeon(..., unfreeze_top_layers=True)
    for p in aeon.parameters():
        p.requires_grad_(False)
    for layer in aeon.row_layers[3:]:
        for p in layer.parameters():
            p.requires_grad_(True)
    for norm in aeon.row_norms[3:]:
        for p in norm.parameters():
            p.requires_grad_(True)

    r3_model = HyphAeonGenV4Rung3(
        aeon,
        beta_0=cal["beta_0"],
        c_tree=cal["c_tree"],
        kappa_0=cal["kappa_0"],
        delta_2h=cal["delta_2h"],
        delta_3h=cal["delta_3h"],
        m_max=m_max,
    )
    r3_model.load_state_dict(resolved["state_dict"], strict=True)

    r4_head = build_sparsej_rung4_head(r4_cfg)
    r4_head.load_state_dict(resolved["r4_state_dict"], strict=True)

    r3_param_dict = dict(r3_model.named_parameters())
    r3_buf_dict = dict(r3_model.named_buffers())
    r4_param_dict = dict(r4_head.named_parameters())
    r4_buf_dict = dict(r4_head.named_buffers())

    n_top3_row = sum(
        p.numel()
        for k, p in r3_param_dict.items()
        if k.startswith("aeon.row_layers.") and int(k.split(".")[2]) >= 3
        or k.startswith("aeon.row_norms.") and int(k.split(".")[2]) >= 3
    )
    n_bot3_row = sum(
        p.numel()
        for k, p in r3_param_dict.items()
        if k.startswith("aeon.row_layers.") and int(k.split(".")[2]) < 3
        or k.startswith("aeon.row_norms.") and int(k.split(".")[2]) < 3
    )
    n_site_head = sum(p.numel() for k, p in r3_param_dict.items() if k.startswith("site_head."))
    n_other_aeon = sum(
        p.numel()
        for k, p in r3_param_dict.items()
        if k.startswith("aeon.")
        and not k.startswith("aeon.row_layers.")
        and not k.startswith("aeon.row_norms.")
    )
    n_r4_rho = sum(p.numel() for k, p in r4_param_dict.items() if k.startswith("rho_head."))
    n_r4_pair = sum(p.numel() for k, p in r4_param_dict.items() if not k.startswith("rho_head."))

    n_r3_trainable = sum(p.numel() for p in r3_model.parameters() if p.requires_grad)
    n_r4_trainable = sum(p.numel() for p in r4_head.parameters() if p.requires_grad)
    n_total_stored = sum(p.numel() for p in r3_model.parameters()) + sum(p.numel() for p in r4_head.parameters())
    n_total_trainable = n_r3_trainable + n_r4_trainable
    n_total_frozen = n_total_stored - n_total_trainable
    n_buffer_tensors = len(r3_buf_dict) + len(r4_buf_dict)
    n_buffer_elements = sum(b.numel() for b in r3_buf_dict.values()) + sum(
        b.numel() for b in r4_buf_dict.values()
    )

    assert int(cfg["window_size"]) == 1
    assert len(aeon.col_layers) == 0
    assert len(aeon.row_layers) == 6
    assert n_total_stored == 2379425, n_total_stored
    assert n_buffer_tensors == 11 and n_buffer_elements == 147, (n_buffer_tensors, n_buffer_elements)
    assert n_top3_row == 895398, n_top3_row
    assert n_bot3_row == 895398, n_bot3_row
    assert n_site_head == 263213, n_site_head
    assert n_other_aeon == 118608, n_other_aeon
    assert n_r4_pair == 180727, n_r4_pair
    assert n_r4_rho == 26081, n_r4_rho
    assert n_total_trainable == 1365419, n_total_trainable
    assert n_total_frozen == 1014006, n_total_frozen

    return {
        "cfg": cfg,
        "window_size": int(cfg["window_size"]),
        "num_row_layers": len(aeon.row_layers),
        "num_col_layers": len(aeon.col_layers),
        "embed_dim": int(cfg["embed_dim"]),
        "num_heads": int(cfg["num_heads"]),
        "missing_codon_mask_rule": "enc_codons >= 61 masked (package missing token index = 64)",
        "stored_parameter_slots_total": n_total_stored,
        "registered_buffer_tensors_excluded": n_buffer_tensors,
        "registered_buffer_elements_excluded": n_buffer_elements,
        "active_trained_parameters_total": n_total_trainable,
        "frozen_checkpoint_parameters_total": n_total_frozen,
        "breakdown": {
            "rung3_unfrozen_top3_row_layers_and_norms": n_top3_row,
            "rung3_site_head_v4": n_site_head,
            "rung3_active_trained_subtotal": n_r3_trainable,
            "rung4_sparsej_pair_head": n_r4_pair,
            "rung4_attenuation_rho_head": n_r4_rho,
            "rung4_active_trained_subtotal": n_r4_trainable,
            "frozen_bottom3_row_layers_and_norms": n_bot3_row,
            "frozen_embeddings_and_unused_pretrain_readout_slots": n_other_aeon,
            "external_frozen_esm2_t33_650M_UR50D": "650M frozen weights (not stored in HyphAeon-Gen checkpoint)",
        },
    }


def audit_clusters_and_splits(
    manifest_gz: Path,
    test100_meta_p: Path,
    omegafold_json_p: Path,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    with gzip.open(manifest_gz, "rt", encoding="utf-8") as fh:
        man = json.load(fh)
    meta100 = load_strict_json(test100_meta_p)
    of_doc = load_strict_json(omegafold_json_p)

    gene_map: Dict[str, Dict[str, Any]] = {}
    clusters_by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    genes_per_cluster_test: Counter = Counter()

    for g in man["genes"]:
        gid = str(g["gene_id"])
        sp = str(g["split"])
        cid = int(g["cluster_30pct_id"])
        gene_map[gid] = g
        clusters_by_split[sp].add(cid)
        if sp == "test":
            genes_per_cluster_test[cid] += 1

    all_clusters = set().union(*clusters_by_split.values())
    cross_split = [
        cid for cid in all_clusters if sum(1 for s in clusters_by_split.values() if cid in s) > 1
    ]
    assert len(man["genes"]) == 15053
    assert len(all_clusters) == 5813
    assert len(cross_split) == 0

    test_genes = [g for g in man["genes"] if g["split"] == "test"]
    test_absent_v1 = [g for g in test_genes if not g["in_hyphaeon_v1_meme_pretrain"]]
    test_lt30_v1 = [g for g in test_genes if g["cluster_lt30pct_to_all_hyphaeon_v1_pretrain"]]

    t100_ids = [str(g["gene_id"]) for g in meta100["genes"]]
    t100_recs = [gene_map[gid] for gid in t100_ids]
    t100_clusters = sorted({int(g["cluster_30pct_id"]) for g in t100_recs})
    t100_absent_v1 = [g for g in t100_recs if not g["in_hyphaeon_v1_meme_pretrain"]]
    t100_lt30_v1 = [g for g in t100_recs if g["cluster_lt30pct_to_all_hyphaeon_v1_pretrain"]]
    t100_lt30_clusters = sorted({int(g["cluster_30pct_id"]) for g in t100_lt30_v1})

    f30_genes = of_doc["per_gene"]
    f30_recs = [gene_map[str(g["gene_id"])] for g in f30_genes]
    f30_esm_hi = [gene_map[str(g["gene_id"])] for g in f30_genes if g["is_esmfold_wt_plddt_ge_75"]]
    f30_of_hi = [gene_map[str(g["gene_id"])] for g in f30_genes if g["is_omegafold_wt_plddt_ge_75"]]

    tpk1_meta = load_strict_json(PAPER_DIR / "data" / "tpk1" / "tpk1_meta.json")
    foxp3_meta = load_strict_json(PAPER_DIR / "data" / "foxp3" / "foxp3_meta.json")
    tpk1_man = gene_map.get(str(tpk1_meta["gene_id"]))
    foxp3_man = gene_map.get(str(foxp3_meta["gene_id"]))

    test_cluster_sizes = sorted(genes_per_cluster_test.values(), reverse=True)
    gene_to_cluster = {gid: int(rec["cluster_30pct_id"]) for gid, rec in gene_map.items()}

    audit = {
        "total_alignments": len(man["genes"]),
        "total_unique_clusters_lt30pct_id": len(all_clusters),
        "clusters_spanning_multiple_splits": len(cross_split),
        "splits": {
            sp: {
                "n_alignments": int(man["split_counts"][sp]),
                "n_clusters": len(clusters_by_split[sp]),
            }
            for sp in ("train", "val", "test")
        },
        "gen_test_1129": {
            "n_genes": len(test_genes),
            "n_clusters": len(clusters_by_split["test"]),
            "max_genes_in_single_test_cluster": int(test_cluster_sizes[0]),
            "top5_test_cluster_sizes": [int(x) for x in test_cluster_sizes[:5]],
            "median_genes_per_test_cluster": float(np.median(test_cluster_sizes)),
            "n_genes_absent_from_hyphaeon_v1_pretrain": len(test_absent_v1),
            "n_genes_outside_hyphaeon_v1_clusters_lt30pct": len(test_lt30_v1),
            "n_clusters_outside_hyphaeon_v1_pretrain": len(
                {int(g["cluster_30pct_id"]) for g in test_lt30_v1}
            ),
        },
        "tree_benchmark_100": {
            "n_genes": len(t100_recs),
            "n_clusters": len(t100_clusters),
            "n_genes_absent_from_hyphaeon_v1_pretrain": len(t100_absent_v1),
            "n_genes_outside_hyphaeon_v1_clusters_lt30pct": len(t100_lt30_v1),
            "n_clusters_outside_hyphaeon_v1_pretrain": len(t100_lt30_clusters),
        },
        "structure_benchmark_30": {
            "n_genes": len(f30_recs),
            "n_clusters": len({int(g["cluster_30pct_id"]) for g in f30_recs}),
            "n_genes_absent_from_hyphaeon_v1_pretrain": sum(
                1 for g in f30_recs if not g["in_hyphaeon_v1_meme_pretrain"]
            ),
            "n_genes_outside_hyphaeon_v1_clusters_lt30pct": sum(
                1 for g in f30_recs if g["cluster_lt30pct_to_all_hyphaeon_v1_pretrain"]
            ),
            "esmfold_wt_plddt_ge_75": {
                "n_genes": len(f30_esm_hi),
                "n_clusters": len({int(g["cluster_30pct_id"]) for g in f30_esm_hi}),
            },
            "omegafold_wt_plddt_ge_75": {
                "n_genes": len(f30_of_hi),
                "n_clusters": len({int(g["cluster_30pct_id"]) for g in f30_of_hi}),
            },
        },
        "tutorial_case_studies": {
            "tpk1": tpk1_man,
            "foxp3": foxp3_man,
        },
    }
    return audit, gene_to_cluster


def summarize_omegafold_and_clinvar(
    omegafold_json_p: Path,
    eval_sparsej_all_p: Path,
    eval_bars_m3_p: Path,
) -> Dict[str, Any]:
    of_doc = load_strict_json(omegafold_json_p)
    sj_doc = load_strict_json(eval_sparsej_all_p)
    m3_doc = load_strict_json(eval_bars_m3_p)

    # Recount per-gene means & influence across 17 ESMFold-high and 8 OmegaFold-high genes
    esm17 = [g for g in of_doc["per_gene"] if g["is_esmfold_wt_plddt_ge_75"]]
    of8 = [g for g in of_doc["per_gene"] if g["is_omegafold_wt_plddt_ge_75"]]
    model_keys = [
        "Rung0_Rung1_FEL_FlatCF3x4",
        "Rung2a_K4ESM2",
        "Rung3_HyphAeon_Site",
        "Rung4_HyphAeon_SparseJ",
    ]

    def _panel_stats(sub_genes: List[Dict[str, Any]], block_agg: Dict[str, Any]) -> Dict[str, Any]:
        n_g = len(sub_genes)
        gene_means = {
            mk: np.array([float(g["denovo_summary"][mk]["tm_score"]["mean"]) for g in sub_genes], dtype=np.float64)
            for mk in model_keys
        }
        diff_r4_r3 = gene_means["Rung4_HyphAeon_SparseJ"] - gene_means["Rung3_HyphAeon_Site"]
        loo_diffs = [
            float(np.mean(np.delete(diff_r4_r3, idx))) for idx in range(n_g)
        ]
        return {
            "n_genes": n_g,
            "n_draws_per_model": int(block_agg["Rung4_HyphAeon_SparseJ"]["n"]),
            "models": {
                mk: {
                    "n_tm_ge_07": int(block_agg[mk]["n_tm_ge_07"]),
                    "frac_tm_ge_07": float(block_agg[mk]["frac_tm_ge_07"]),
                    "median_tm": float(block_agg[mk]["tm_score"]["median"]),
                    "mean_of_gene_means_tm": float(np.mean(gene_means[mk])),
                    "median_plddt": float(block_agg[mk]["mean_plddt"]["median"]),
                }
                for mk in model_keys
            },
            "r3_beats_flat_gene_means": int(
                np.sum(gene_means["Rung3_HyphAeon_Site"] > gene_means["Rung0_Rung1_FEL_FlatCF3x4"])
            ),
            "r4_beats_flat_gene_means": int(
                np.sum(gene_means["Rung4_HyphAeon_SparseJ"] > gene_means["Rung0_Rung1_FEL_FlatCF3x4"])
            ),
            "r4_beats_r3_gene_means": int(np.sum(diff_r4_r3 > 0.0)),
            "r4_minus_r3_mean_of_gene_means": float(np.mean(diff_r4_r3)),
            "r4_minus_r3_leave_one_gene_out_range": [float(min(loo_diffs)), float(max(loo_diffs))],
        }

    cv = sj_doc["part3_clinvar_and_cpd"]["clinvar_pure_delta_E"]
    am891 = cv["test_split_lt30pct_am_matched"]
    am_m = am891["models"]
    esm_891 = float(am_m["ESM2_650M_K4_ZS"]["auroc"])
    r3_891 = float(am_m["Rung3_V4_PureDE"]["auroc"])
    r4_891 = float(am_m["Rung4_SparseJ_PureDE"]["auroc"])
    am_sup_891 = float(am_m["AlphaMissense"]["auroc"])
    abs_gain_r3 = r3_891 - esm_891
    gap_am_esm = am_sup_891 - esm_891

    pg = sj_doc["part4_proteingym"]

    return {
        "omegafold_recount": {
            "esmfold_wt_plddt_ge_75_17genes": _panel_stats(
                esm17, of_doc["denovo_stationary_matched_esmfold_wt_plddt_ge_75"]
            ),
            "omegafold_wt_plddt_ge_75_8genes": _panel_stats(
                of8, of_doc["denovo_stationary_pure_omegafold_wt_plddt_ge_75"]
            ),
        },
        "clinvar_am_matched_unseen_test": {
            "n_variants": int(am891["n_variants"]),
            "n_balanced_genes": int(am891["n_gene_balanced_genes"]),
            "frac_of_5868_unseen_test_variants": float(am891["n_variants"]) / float(
                cv["test_split_lt30pct_all"]["n_variants"]
            ),
            "k4_esm2_auroc": esm_891,
            "rung3_auroc": r3_891,
            "rung4_auroc": r4_891,
            "alphamissense_auroc": am_sup_891,
            "rung3_minus_k4_esm2_abs_gain": abs_gain_r3,
            "alphamissense_minus_k4_esm2_gap": gap_am_esm,
            "gap_fraction_closed_exact": abs_gain_r3 / gap_am_esm,
            "gap_fraction_closed_from_3dp_rounded": round(r3_891, 3) - round(esm_891, 3)
            if gap_am_esm == 0
            else (round(r3_891, 3) - round(esm_891, 3)) / (round(am_sup_891, 3) - round(esm_891, 3)),
        },
        "cpd_carrier_inclusion_vs_exclusion": m3_doc["cpd_carrier_holdout_and_depth_gate_audit"],
        "proteingym_human_assays_summary": pg,
        "lco_1129_archive_audit": {
            "per_gene_records_archived": False,
            "n_test_genes": 1129,
            "n_clusters_in_test_split": 517,
            "archived_pair_codons": int(m3_doc["lco_1129_eq_s9_decomposition"]["n_lco_cherry_codon_obs"]),
            "M_bridges": 12,
            "total_delta_nats_seed1": float(
                m3_doc["lco_1129_eq_s9_decomposition"]["locked_sequential_seed_total_delta_nats"]
            ),
            "total_delta_nats_seed2": float(
                m3_doc["lco_1129_eq_s9_decomposition"]["parallel_seed_total_delta_nats"]
            ),
            "static_medoid_delta_nats": float(
                m3_doc["lco_1129_eq_s9_decomposition"]["onebody_medoid_delta_nats"]
            ),
            "static_medoid_share": float(
                m3_doc["lco_1129_eq_s9_decomposition"]["onebody_medoid_delta_nats"]
                / m3_doc["lco_1129_eq_s9_decomposition"]["locked_sequential_seed_total_delta_nats"]
            ),
            "dynamic_over_medoid_nats_seed1": float(
                m3_doc["lco_1129_eq_s9_decomposition"]["pure_dynamic_epistasis_over_medoid_nats"]
            ),
            "dynamic_over_medoid_nats_seed2": float(
                m3_doc["lco_1129_eq_s9_decomposition"]["pure_dynamic_epistasis_over_medoid_parallel_seed_nats"]
            ),
            "attenuation_only_delta_nats": float(
                m3_doc["lco_1129_eq_s9_decomposition"]["onebody_mf_rho_delta_nats"]
            ),
            "n_genes_above_r3": int(m3_doc["lco_1129_eq_s9_decomposition"]["n_genes_total_positive"]),
            "n_genes_above_static_medoid": int(
                m3_doc["lco_1129_eq_s9_decomposition"]["n_genes_dynamic_over_medoid_positive"]
            ),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    ext_root = Path(os.environ.get("HYPHAEON_PAPER_EXTERNAL_ROOT", str(ROOT)))
    ckpt_p = REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"
    manifest_gz = PAPER_DIR / "data" / "toga_v4_splits_manifest.json.gz"
    bars100_p = PAPER_DIR / "data" / "eval_100gene_bars_controls.json"
    bars_loc_p = PAPER_DIR / "data" / "eval_bars_v2_local.json"
    bars_m3_p = PAPER_DIR / "data" / "eval_bars_v2_m3_cpu.json"
    omegafold_p = PAPER_DIR / "data" / "eval_30gene_omegafold.json"

    m2_dir = ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m2"
    ov_dir = ext_root / "hyphaeon_gen_toga" / "results_v4_overnight"
    bundle100_p = m2_dir / "toga_test100_bundle.npz"
    meta100_p = m2_dir / "toga_test100_meta.json"
    b100_p = ov_dir / "eval_100gene_phylo_baselines.json"
    eval_sj_p = ov_dir / "eval_sparsej_all.json"

    preflight_require_paths(
        [
            ("v4_sparsej_checkpoint", ckpt_p),
            ("toga_v4_splits_manifest_gz", manifest_gz),
            ("eval_100gene_bars_controls_json", bars100_p),
            ("eval_bars_v2_local_json", bars_loc_p),
            ("eval_bars_v2_m3_cpu_json", bars_m3_p),
            ("eval_30gene_omegafold_json", omegafold_p),
            ("toga_test100_bundle_npz", bundle100_p),
            ("toga_test100_meta_json", meta100_p),
            ("eval_100gene_phylo_baselines_json", b100_p),
            ("eval_sparsej_all_json", eval_sj_p),
        ],
        script_name="eval_review_round1_controls.py",
    )
    _ensure_external_helpers(ext_root)

    print("=== 1. Cluster & Split Disjointness Audit ===", flush=True)
    cluster_audit, gene_to_cluster = audit_clusters_and_splits(manifest_gz, meta100_p, omegafold_p)
    print(
        f"  Verified 15,053 alignments across 5,813 clusters (0 cross-split); "
        f"test=1,129 ({cluster_audit['gen_test_1129']['n_clusters']} clusters), "
        f"tree100=100 ({cluster_audit['tree_benchmark_100']['n_clusters']} clusters), "
        f"fold30=30 ({cluster_audit['structure_benchmark_30']['n_clusters']} clusters).",
        flush=True,
    )

    print("=== 2. Checkpoint Parameter & Architecture Manifest ===", flush=True)
    arch_manifest = audit_checkpoint_parameters_and_architecture(ckpt_p)
    print(
        f"  Verified window_size={arch_manifest['window_size']}, col_layers={arch_manifest['num_col_layers']}, "
        f"stored={arch_manifest['stored_parameter_slots_total']:,} (+{arch_manifest['registered_buffer_elements_excluded']} buffer entries across {arch_manifest['registered_buffer_tensors_excluded']} tensors), "
        f"active_trained={arch_manifest['active_trained_parameters_total']:,}.",
        flush=True,
    )

    # Load frozen HyphAeon-Gen checkpoint + ESM-2 (650M) float32 on MPS/CPU for context-only LCO_strict
    esm_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    loaded = load_hyphaeon_gen(str(ckpt_p), device=str(esm_dev))
    r3_model = loaded["r3_model"]
    r4_head = loaded["r4_head"]
    cal = loaded["calib"]
    r4_cfg = loaded["r4_cfg"]
    m_max = float(loaded["m_max"])

    t_esm0 = time.perf_counter()
    print(f"=== 3. Extracting Strictly Split-First Context-Only K=4 ESM-2 Priors on 100 Test Genes ({esm_dev}) ===", flush=True)
    esm_ctx = load_esm2_650m_context(esm_dev)

    meta100 = load_strict_json(meta100_p)
    b100 = load_strict_json(b100_p)
    bars100 = load_strict_json(bars100_p)
    eb_cal = bars100["eb_calibration_train64_val64"]
    eb2_cfg = (
        eb_cal["eb_2p_conjugate"]
        if eb_cal["eb_2p_conjugate"]["val64_lco_ll"] >= eb_cal["eb_2p_additive"]["val64_lco_ll"]
        else eb_cal["eb_2p_additive"]
    )
    eb5_cfg = eb_cal["eb_5p_generalized"]
    lam_r3_map = {
        str(g["gene_id"]): float(g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["params"]["lambda"])
        for g in b100["per_gene"]
    }
    r3_by_gid = {
        str(g["gene_id"]): g["models"]["7_Rung3_HyphAeon_v4_Site_ZS"]
        for g in b100["per_gene"]
    }

    npz = np.load(bundle100_p)
    jobs: List[Dict[str, Any]] = []
    full_global_neffs: List[float] = []
    full_site_neffs: List[float] = []
    full_diff_fracs: List[float] = []
    ctx_global_neffs: List[float] = []
    ctx_site_neffs: List[float] = []
    n_true_clades_12_16 = 0
    n_shared_medoid_target_overlap_genes = 0
    n_shared_medoid_target_overlap_total = 0

    with torch.no_grad():
        for idx_g, g in enumerate(meta100["genes"]):
            bidx = int(g["bundle_idx"])
            gid = str(g["gene_id"])
            cid = int(gene_to_cluster[gid])
            p = f"g{bidx:03d}_"
            cod = npz[p + "enc_codons"].astype(np.int64)
            aas = npz[p + "enc_aas"].astype(np.int64)
            dmat = npz[p + "dist_mat"].astype(np.float64)
            f_esm_full = npz[p + "f_esm"].astype(np.float32)
            sig_esm_full = npz[p + "sigma_esm"].astype(np.float32)
            e_s = npz[p + "edge_src"].astype(np.int64)
            e_d = npz[p + "edge_dst"].astype(np.int64)
            e_r = npz[p + "edge_rev"].astype(np.int64)
            e_f = npz[p + "edge_feat"].astype(np.float32)

            neff_full = compute_k4_neff_stats(cod, aas, dmat)
            full_global_neffs.append(neff_full["global_neff"])
            full_site_neffs.append(neff_full["site_neff_mean"])
            full_diff_fracs.append(neff_full["frac_sites_differing_from_global_weights"])

            L, N = cod.shape
            root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
            tspec = compile_level_tree(root_id, ch_map, N, n_nodes)
            seed = int(hashlib.md5(gid.encode("utf-8")).hexdigest()[:8], 16)
            in_idx, out_idx = sample_lco_clade_split(
                tspec,
                dmat,
                np.random.default_rng(seed),
                n_in_min=36,
                n_in_max=36,
                n_out_min=12,
                n_out_max=16,
                two_subclades=False,
                require_true_clade=True,
            )
            n_true_clades_12_16 += 1

            out_set = set(int(x) for x in out_idx.tolist())
            ov_cnt = sum(1 for m_i in neff_full["medoid_indices"] if m_i in out_set)
            if ov_cnt > 0:
                n_shared_medoid_target_overlap_genes += 1
                n_shared_medoid_target_overlap_total += ov_cnt

            # Context-only K=4 ESM-2 extraction on in_idx ONLY
            cod_in = cod[:, in_idx]
            aas_in = aas[:, in_idx]
            dmat_in = dmat[np.ix_(in_idx, in_idx)]
            k4_in = extract_context_k4_esm2_masked6(esm_ctx, cod_in, aas_in, dmat_in, esm_dev, k_medoids=4)
            ctx_global_neffs.append(k4_in["global_neff"])
            ctx_site_neffs.append(k4_in["mean_site_neff"])

            # Context-only Rung 3 encoding
            _, _, pi_aa_in = compute_empirical_cf3x4(cod_in, pseudocount=1e-3)
            log_pi_in_t = torch.from_numpy(np.log(np.maximum(pi_aa_in, 1e-12)).astype(np.float32))
            enc_strict = r3_model.encode_clade(
                cod_in,
                aas_in,
                dmat_in,
                torch.from_numpy(k4_in["f_esm"]),
                torch.from_numpy(k4_in["sigma_esm"]),
                log_pi_in_t,
            )

            # Shared-summary Rung 3 encoding
            _, _, pi_aa_full = compute_empirical_cf3x4(cod, pseudocount=1e-3)
            log_pi_full_t = torch.from_numpy(np.log(np.maximum(pi_aa_full, 1e-12)).astype(np.float32))
            enc_shared = r3_model.encode_clade(
                cod_in,
                aas_in,
                dmat_in,
                torch.from_numpy(f_esm_full),
                torch.from_numpy(sig_esm_full),
                log_pi_full_t,
            )

            # Full-gene Sparse-J landscape for Static-Medoid R4 + Rung 4 sister-cherry evaluation
            land = infer_full_gene_sparsej_landscape(
                cod, aas, dmat, f_esm_full, sig_esm_full, e_s, e_d, e_r, e_f, r3_model, r4_head, cal, r4_cfg, m_max, esm_dev
            )

            jobs.append(
                {
                    "ext_root": str(ext_root),
                    "bundle_idx": bidx,
                    "gene_id": gid,
                    "cluster_id": cid,
                    "enc_codons": cod.astype(np.uint8),
                    "enc_aas": aas.astype(np.uint8),
                    "dist_mat": dmat,
                    "cal": cal,
                    "m_max": m_max,
                    "eb2_cfg": eb2_cfg,
                    "eb5_cfg": eb5_cfg,
                    "in_idx": in_idx,
                    "out_idx": out_idx,
                    "f_esm_in": k4_in["f_esm"],
                    "f_esm_full": f_esm_full,
                    "w_r3_strict": enc_strict["w_site"].cpu().numpy().astype(np.float64),
                    "alpha_r3_strict": enc_strict["alpha_site"].cpu().numpy().astype(np.float64),
                    "omega_r3_strict": enc_strict["omega_e"].cpu().numpy().astype(np.float64),
                    "w_r3_shared": enc_shared["w_site"].cpu().numpy().astype(np.float64),
                    "alpha_r3_shared": enc_shared["alpha_site"].cpu().numpy().astype(np.float64),
                    "omega_r3_shared": enc_shared["omega_e"].cpu().numpy().astype(np.float64),
                    "w_r3": land["w_r3"],
                    "w_r4_unary": land["w_r4_unary"],
                    "w_eff_medoid": land["w_eff_medoid"],
                    "alpha_r3": land["alpha_r3"],
                    "omega_r3": land["omega_r3"],
                    "nbrs": land["nbrs"],
                    "lam_r3": lam_r3_map[gid],
                }
            )
            if (idx_g + 1) % 20 == 0 or (idx_g + 1) == 100:
                print(
                    f"  [Context ESM-2 + Precompute] {idx_g + 1}/100 genes in {time.perf_counter() - t_esm0:.1f}s",
                    flush=True,
                )
    npz.close()

    # Release ESM-2 MPS cache and move R3/R4 back to CPU before spawning CPU workers
    del esm_ctx
    r3_model = r3_model.to("cpu")
    r4_head = r4_head.to("cpu")
    if esm_dev.type == "mps":
        torch.mps.empty_cache()

    n_workers = min(10, os.cpu_count() or 8)
    print(f"=== 4. Running 100-Gene Context-Only LCO, Static-Medoid R4, and Non-Sign-Flipped W_cherry ({n_workers} CPU workers) ===", flush=True)
    jobs_sorted = sorted(jobs, key=lambda x: -int(x["enc_codons"].shape[0]))
    with mp.Pool(processes=n_workers) as pool:
        results = list(pool.imap_unordered(_test100_round1_worker, jobs_sorted, chunksize=1))
    results.sort(key=lambda r: r["bundle_idx"])

    # Aggregate 78-cluster arrays
    cluster_ids_ordered = sorted({int(r["cluster_id"]) for r in results})
    cid_to_pos = {cid: idx for idx, cid in enumerate(cluster_ids_ordered)}
    C = len(cluster_ids_ordered)
    assert C == 78, C

    n_genes_c = np.zeros(C, dtype=np.float64)
    n_out_c = np.zeros(C, dtype=np.float64)
    n_ch_obs_c = np.zeros(C, dtype=np.float64)
    n_w_ev_c = np.zeros(C, dtype=np.float64)

    for r in results:
        ci = cid_to_pos[int(r["cluster_id"])]
        n_genes_c[ci] += 1.0
        n_out_c[ci] += float(r["n_out_obs"])
        n_ch_obs_c[ci] += float(r["r4_cherries"]["n_cherry_pairs"])
        n_w_ev_c[ci] += float(len(r["r4_cherries"]["w_obs"]))

    # Summarize LCO_strict & LCO_shared + 78-cluster bootstrap CIs
    tot_n_out = sum(int(r["n_out_obs"]) for r in results)

    def _lco_cluster_contrast(field_a: str, field_b: str, block: str) -> Dict[str, Any]:
        diff_c = np.zeros(C, dtype=np.float64)
        gene_wins = 0
        for r in results:
            da = float(r[block][field_a]) - float(r[block][field_b])
            if da > 0.0:
                gene_wins += 1
            diff_c[cid_to_pos[int(r["cluster_id"])]] += da
        boot = cluster_bootstrap_ratio_and_mean(
            cluster_ids_ordered, diff_c, n_out_c, n_genes_c, total_target_genes=100, n_boot=5000, seed=20261218
        )
        return {"gene_wins_of_100": gene_wins, **boot}

    def _lco_level_summary(block: str, keys: Sequence[str]) -> Dict[str, Any]:
        out_m: Dict[str, Any] = {}
        for k in keys:
            num_c = np.zeros(C, dtype=np.float64)
            for r in results:
                num_c[cid_to_pos[int(r["cluster_id"])]] += float(r[block][k])
            boot = cluster_bootstrap_ratio_and_mean(
                cluster_ids_ordered, num_c, n_out_c, n_genes_c, total_target_genes=100, n_boot=5000, seed=20261219
            )
            out_m[k] = {
                "pooled_ll_per_codon": boot["pooled_per_obs"],
                "pooled_ll_per_codon_ci95": boot["pooled_per_obs_ci95"],
                "cluster_mean_ll_per_codon": boot["cluster_mean_per_obs"],
                "cluster_mean_ll_per_codon_ci95": boot["cluster_mean_per_obs_ci95"],
                "total_ll_nats": boot["total_nats"],
            }
        return out_m

    lco_strict_summary = {
        "n_genes": 100,
        "n_clusters": C,
        "n_true_monophyletic_clades_12_16": n_true_clades_12_16,
        "n_nearest_neighbor_fallbacks": 100 - n_true_clades_12_16,
        "n_target_medoid_intersections_in_strict": 0,
        "n_target_medoid_intersections_in_shared_genes_of_100": n_shared_medoid_target_overlap_genes,
        "n_target_medoid_intersections_in_shared_total_of_400": n_shared_medoid_target_overlap_total,
        "conditioning_note": (
            "Tree topology and branch lengths T are conditioned on the alignment NJ tree; "
            "in LCO_strict, all sequence-derived summaries (stop-renormalized F3x4 codon/AA frequencies, "
            "K=4 dispersed medoid selection, float32 masked-6 ESM-2 marginals and spreads, Empirical-Bayes "
            "site counts, and Rung 3 neural fields) are computed strictly from context tips Y_in."
        ),
        "total_heldout_clade_codons": tot_n_out,
        "strict_context_only_models": _lco_level_summary(
            "lco_strict", ("r0_ll", "r2a_ll", "eb2_ll", "eb5_ll", "r3_ll")
        ),
        "strict_context_only_contrasts": {
            "r3_minus_r2a": _lco_cluster_contrast("r3_ll", "r2a_ll", "lco_strict"),
            "r3_minus_eb2": _lco_cluster_contrast("r3_ll", "eb2_ll", "lco_strict"),
            "r3_minus_eb5": _lco_cluster_contrast("r3_ll", "eb5_ll", "lco_strict"),
            "eb5_minus_r2a": _lco_cluster_contrast("eb5_ll", "r2a_ll", "lco_strict"),
        },
        "shared_summary_models": _lco_level_summary(
            "lco_shared", ("r2a_ll", "eb2_ll", "eb5_ll", "r3_ll")
        ),
        "shared_summary_contrasts": {
            "r3_minus_r2a": _lco_cluster_contrast("r3_ll", "r2a_ll", "lco_shared"),
            "r3_minus_eb2": _lco_cluster_contrast("r3_ll", "eb2_ll", "lco_shared"),
            "r3_minus_eb5": _lco_cluster_contrast("r3_ll", "eb5_ll", "lco_shared"),
        },
    }

    # Summarize Static-Medoid R4 & Attenuation-Only R4 full-tree + sister cherries
    tot_L_100 = sum(int(r["L_core"]) for r in results)

    def _agg_static_control(block_key: str, mode_key: str) -> Dict[str, Any]:
        recs = [r[block_key][mode_key] for r in results]
        tot_ll = sum(float(x["tree_total_ll"]) for x in recs)
        tot_bic = sum(float(x["bic"]) for x in recs)
        tot_aicc = sum(float(x["aicc"]) for x in recs)
        chs = [x["sister_cherry"] for x in recs]
        n_all = sum(int(c["n_pairs"]) for c in chs)
        n_va = sum(int(c["n_var_aa_pairs"]) for c in chs)
        beats_r3_tree = sum(
            1
            for r in results
            if float(r[block_key][mode_key]["tree_total_ll"]) > float(r3_by_gid[r["gene_id"]]["tree_total_ll"])
        )
        beats_r3_bic = sum(
            1
            for r in results
            if float(r[block_key][mode_key]["bic"]) < float(r3_by_gid[r["gene_id"]]["bic"])
        )
        return {
            "free_params_per_gene": 1.0,
            "total_tree_ll": tot_ll,
            "corpus_tree_ll_per_codon": tot_ll / tot_L_100,
            "total_bic": tot_bic,
            "total_aicc": tot_aicc,
            "delta_tree_ll_minus_r3": tot_ll
            - float(b100["aggregate_models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["total_tree_ll"]),
            "delta_bic_minus_r3": tot_bic
            - float(b100["aggregate_models"]["7_Rung3_HyphAeon_v4_Site_ZS"]["total_bic"]),
            "wins_over_r3_tree_ll_of_100": beats_r3_tree,
            "wins_over_r3_bic_of_100": beats_r3_bic,
            "sister_cherry_all_cond_ll_per_codon": sum(float(c["cond_ll_total"]) for c in chs) / n_all,
            "sister_cherry_all_cond_ll_total": sum(float(c["cond_ll_total"]) for c in chs),
            "sister_cherry_var_aa_cond_ll_per_codon": sum(float(c["var_aa_cond_ll_total"]) for c in chs) / n_va,
        }

    # 78-cluster bootstrap on Rung 4 sister-cherry gains and non-sign-flipped W_cherry
    r4_tot_c = np.zeros(C, dtype=np.float64)
    r4_med_c = np.zeros(C, dtype=np.float64)
    r4_dyn_c = np.zeros(C, dtype=np.float64)
    w_obs_sum_c = np.zeros(C, dtype=np.float64)
    w_nul_sum_c = np.zeros(C, dtype=np.float64)
    w_dif_sum_c = np.zeros(C, dtype=np.float64)

    all_w_obs: List[float] = []
    all_w_nul: List[float] = []
    tot_two_var_events = 0

    for r in results:
        ci = cid_to_pos[int(r["cluster_id"])]
        rc = r["r4_cherries"]
        r4_tot_c[ci] += float(rc["r4_total_delta_nats"])
        r4_med_c[ci] += float(rc["static_medoid_delta_nats"])
        r4_dyn_c[ci] += float(rc["dynamic_over_medoid_nats"])
        wo = np.asarray(rc["w_obs"], dtype=np.float64)
        wn = np.asarray(rc["w_null_within_cherry"], dtype=np.float64)
        w_obs_sum_c[ci] += float(np.sum(wo))
        w_nul_sum_c[ci] += float(np.sum(wn))
        w_dif_sum_c[ci] += float(np.sum(wo - wn))
        all_w_obs.extend(rc["w_obs"])
        all_w_nul.extend(rc["w_null_within_cherry"])
        tot_two_var_events += int(rc["n_two_var_cherry_events"])

    w_obs_arr = np.asarray(all_w_obs, dtype=np.float64)
    w_nul_arr = np.asarray(all_w_nul, dtype=np.float64)
    w_dif_arr = w_obs_arr - w_nul_arr

    r4_static_and_bootstrap = {
        "static_medoid_projection_definition": (
            "w_i^med(a) = rho_i * w_i(a) + (1/K) * sum_{k=1}^K sum_{j:(i,j) in E} J_{ij}(a, a_j^{(m_k)}), "
            "averaging over the K=4 dispersed medoid backgrounds (imputing any gapped medoid site by argmax_b pi_j(b))."
        ),
        "static_medoid_r4_1param_mle": _agg_static_control("static_medoid_r4", "mle_1param"),
        "static_medoid_r4_at_lam_r3": _agg_static_control("static_medoid_r4", "fixed_lam_r3"),
        "attenuation_only_r4_1param_mle": _agg_static_control("attenuation_only_r4", "mle_1param"),
        "attenuation_only_r4_at_lam_r3": _agg_static_control("attenuation_only_r4", "fixed_lam_r3"),
        "sister_cherry_bridge_cluster_bootstrap_78": {
            "n_cherry_pair_codons": int(np.sum(n_ch_obs_c)),
            "r4_total_over_r3": cluster_bootstrap_ratio_and_mean(
                cluster_ids_ordered, r4_tot_c, n_ch_obs_c, n_genes_c, total_target_genes=100, n_boot=5000, seed=20261220
            ),
            "static_medoid_over_r3": cluster_bootstrap_ratio_and_mean(
                cluster_ids_ordered, r4_med_c, n_ch_obs_c, n_genes_c, total_target_genes=100, n_boot=5000, seed=20261221
            ),
            "dynamic_over_static_medoid": cluster_bootstrap_ratio_and_mean(
                cluster_ids_ordered, r4_dyn_c, n_ch_obs_c, n_genes_c, total_target_genes=100, n_boot=5000, seed=20261222
            ),
        },
        "W_cherry_non_sign_flipped_audit": {
            "null_definition": (
                "Within-cherry variable-partner permutation on the actual edge matrix J_{ij} with ZERO sign-flipping: "
                "pairs (x_i -> y_i) at site i with (x_{j'} -> y_{j'}) at a randomly chosen other variable-AA site "
                "j' not in {i, j} from the same sister cherry."
            ),
            "n_events": int(w_obs_arr.size),
            "n_events_needing_same_gene_fallback_due_to_only_2_var_sites_in_cherry": tot_two_var_events,
            "observed_pooled_mean_nats": float(np.mean(w_obs_arr)),
            "observed_pooled_median_nats": float(np.median(w_obs_arr)),
            "observed_frac_positive": float(np.mean(w_obs_arr > 0.0)),
            "within_cherry_null_pooled_mean_nats": float(np.mean(w_nul_arr)),
            "within_cherry_null_pooled_median_nats": float(np.median(w_nul_arr)),
            "within_cherry_null_frac_positive": float(np.mean(w_nul_arr > 0.0)),
            "paired_diff_observed_minus_null_mean_nats": float(np.mean(w_dif_arr)),
            "observed_cluster_bootstrap_78": cluster_bootstrap_ratio_and_mean(
                cluster_ids_ordered, w_obs_sum_c, n_w_ev_c, n_genes_c, total_target_genes=100, n_boot=5000, seed=20261223
            ),
            "within_cherry_null_cluster_bootstrap_78": cluster_bootstrap_ratio_and_mean(
                cluster_ids_ordered, w_nul_sum_c, n_w_ev_c, n_genes_c, total_target_genes=100, n_boot=5000, seed=20261224
            ),
            "observed_minus_null_cluster_bootstrap_78": cluster_bootstrap_ratio_and_mean(
                cluster_ids_ordered, w_dif_sum_c, n_w_ev_c, n_genes_c, total_target_genes=100, n_boot=5000, seed=20261225
            ),
        },
    }

    print("=== 5. Matched TPK1 & FOXP3 Disjoint-Sister vs. Stratified-Pair Audit ===", flush=True)
    eval_sj = load_strict_json(eval_sj_p)
    bars_loc = load_strict_json(bars_loc_p)
    tpk1_audit = eval_tpk1_foxp3_disjoint_sisters_and_r4(
        "tpk1",
        r3_model,
        r4_head,
        cal,
        r4_cfg,
        m_max,
        eval_sj["part1_tpk1_foxp3"]["tpk1"],
        bars_loc["tpk1_foxp3_eq_s9_decomposition"]["tpk1"],
    )
    foxp3_audit = eval_tpk1_foxp3_disjoint_sisters_and_r4(
        "foxp3",
        r3_model,
        r4_head,
        cal,
        r4_cfg,
        m_max,
        eval_sj["part1_tpk1_foxp3"]["foxp3"],
        bars_loc["tpk1_foxp3_eq_s9_decomposition"]["foxp3"],
    )

    k4_neff_distribution = {
        "test100_full_alignment": {
            "global_neff_mean": float(np.mean(full_global_neffs)),
            "global_neff_median": float(np.median(full_global_neffs)),
            "global_neff_q25": float(np.percentile(full_global_neffs, 25)),
            "global_neff_q75": float(np.percentile(full_global_neffs, 75)),
            "global_neff_min": float(np.min(full_global_neffs)),
            "global_neff_max": float(np.max(full_global_neffs)),
            "site_neff_gene_mean_mean": float(np.mean(full_site_neffs)),
            "site_neff_gene_mean_median": float(np.median(full_site_neffs)),
            "site_neff_gene_mean_max": float(np.max(full_site_neffs)),
            "mean_frac_sites_with_gap_adjusted_weights": float(np.mean(full_diff_fracs)),
        },
        "test100_lco_strict_context_36taxa": {
            "global_neff_mean": float(np.mean(ctx_global_neffs)),
            "global_neff_median": float(np.median(ctx_global_neffs)),
            "site_neff_gene_mean_mean": float(np.mean(ctx_site_neffs)),
        },
        "tpk1": tpk1_audit["k4_neff"],
        "foxp3": foxp3_audit["k4_neff"],
    }

    rec_summaries = summarize_omegafold_and_clinvar(omegafold_p, eval_sj_p, bars_m3_p)

    payload = {
        "schema": "hyphaeon_review_round1_controls_v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "cluster_and_split_audit": cluster_audit,
        "checkpoint_parameter_and_architecture_manifest": arch_manifest,
        "k4_medoid_acl_effective_sample_size_audit": k4_neff_distribution,
        "lco_100gene_strict_context_only_vs_shared_with_78cluster_bootstrap": lco_strict_summary,
        "static_medoid_r4_and_non_sign_flipped_w_cherry_100gene": r4_static_and_bootstrap,
        "tpk1_foxp3_matched_disjoint_sister_audit": {
            "tpk1": tpk1_audit,
            "foxp3": foxp3_audit,
        },
        "omegafold_clinvar_cpd_and_lco1129_recounts": rec_summaries,
    }

    out_json = PAPER_DIR / "data" / "eval_review_round1_controls.json"
    dump_strict_json(payload, out_json)
    print(f"\nSAVED {out_json} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
