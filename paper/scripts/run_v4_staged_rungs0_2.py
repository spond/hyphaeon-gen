#!/usr/bin/env python3
"""Run locked HyphAeon-Gen v4 Rungs 0, 1 (FEL), 2a (K=4 dispersed ESM-2 + phi_cap), and 2b (ExcessFEL)
on TPK1 (L=243) and FOXP3 (L=431), saving authentic executed benchmarks to {prefix}_v4_rungs0_2.json.
"""

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import esm
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import chi2, spearmanr

PAPER_SCRIPTS = Path(__file__).resolve().parent
DATA_ROOT = PAPER_SCRIPTS.parent / "data"
sys.path.insert(0, str(PAPER_SCRIPTS))

from _paper_contracts import dump_strict_json  # noqa: E402
from run_tpk1_mg94_ladder import (  # noqa: E402
    AA_ORDER,
    CODON_TO_AA_IDX,
    cherry_codon_decomposition,
    evaluate_codon_simulation,
    felsenstein_site_lls,
    parse_newick,
    prepare_tree_arrays,
    score_variants,
    verify_codon_invariants,
)
from verify_locked_v4_primitives import (  # noqa: E402
    build_multihit_qmut,
    compute_empirical_cf3x4,
    compute_site_acl_tree_weights,
    phi_cap_np,
    select_k_dispersed_medoids,
)


@torch.inference_mode()
def infer_esm2_masked6_float32(
    model,
    batch_converter,
    aa_tok_ids: torch.Tensor,
    mask_idx: int,
    seq: str,
    device: torch.device,
) -> np.ndarray:
    """Evaluate exact float32 ESM-2 (650M) masked-6 log-probabilities [L_seq, 20] on a gapless AA sequence."""
    L_seq = len(seq)
    _, _, base_tokens = batch_converter([("medoid", seq)])
    base_tokens = base_tokens.to(device)
    masked_batch = base_tokens.repeat(6, 1)
    for offset in range(6):
        pos_idx = torch.arange(offset, L_seq, 6, device=device)
        masked_batch[offset, 1 + pos_idx] = mask_idx

    out = model(masked_batch, repr_layers=[], return_contacts=False)
    logits_aa = out["logits"][:, :, aa_tok_ids].float()
    logp = torch.empty((L_seq, 20), dtype=torch.float32, device=device)
    for offset in range(6):
        pos_idx = torch.arange(offset, L_seq, 6, device=device)
        logp[pos_idx] = torch.log_softmax(logits_aa[offset, 1 + pos_idx, :], dim=-1)
    return logp.cpu().numpy().astype(np.float64)


def compute_or_load_k4_esm2(
    prefix: str,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    taxa_names: List[str],
    pi_aa_cf: np.ndarray,
    esm_bundle,
    device: torch.device,
    overwrite_cache: bool = False,
) -> dict:
    """Compute symmetric gap-stripped K=4 MaxMin medoid ESM-2 priors (float32) and cache to disk."""
    cache_path = DATA_ROOT / prefix / f"{prefix}_v4_k4_esm2.npz"
    medoids = select_k_dispersed_medoids(dist_mat, enc_codons, k=4)
    medoid_names = [taxa_names[m] for m in medoids]
    L = enc_aas.shape[0]
    log_pi_aa = np.log(np.maximum(pi_aa_cf, 1e-12))

    # ACL tree weights restricted to the K=4 medoids on their valid columns
    sub_dist = dist_mat[np.ix_(medoids, medoids)]
    sub_valid = enc_aas[:, medoids] < 20  # [L, K]
    acl_k4 = compute_site_acl_tree_weights(sub_dist, sub_valid, enc_codons=enc_codons[:, medoids])  # [L, K]

    if (not overwrite_cache) and cache_path.exists():
        z = np.load(cache_path)
        if np.array_equal(z["medoid_indices"], np.array(medoids, dtype=np.int64)):
            return {
                "medoid_indices": medoids,
                "medoid_names": medoid_names,
                "bar_f_esm": z["bar_f_esm"].astype(np.float64),
                "sigma_esm": z["sigma_esm"].astype(np.float64),
                "w_esm": z["w_esm"].astype(np.float64),
                "acl_k4": acl_k4,
            }

    model, batch_converter, aa_tok_ids, mask_idx = esm_bundle
    per_k_f = np.zeros((len(medoids), L, 20), dtype=np.float64)
    for ki, t_idx in enumerate(medoids):
        col_aa = enc_aas[:, t_idx]
        valid_pos = np.nonzero(col_aa < 20)[0]
        seq_str = "".join(AA_ORDER[int(col_aa[p])] for p in valid_pos.tolist())
        lp = infer_esm2_masked6_float32(model, batch_converter, aa_tok_ids, mask_idx, seq_str, device)
        per_k_f[ki, valid_pos, :] = lp

    # Weighted mean and across-medoid dispersion over non-gapped medoids per site
    bar_f = np.einsum("lk,kla->la", acl_k4, per_k_f)
    diff = per_k_f - bar_f[None, :, :]
    var_f = np.einsum("lk,kla->la", acl_k4, diff * diff)
    sigma_f = np.sqrt(np.maximum(var_f, 0.0))

    # Fallback on ultra-rare columns gapped in all 4 medoids: neutral log_pi_aa
    no_cov = acl_k4.sum(axis=1) <= 1e-12
    if np.any(no_cov):
        bar_f[no_cov] = log_pi_aa[None, :]
        sigma_f[no_cov] = 0.0

    w_esm = bar_f - log_pi_aa[None, :]
    w_esm -= np.mean(w_esm, axis=1, keepdims=True)

    np.savez_compressed(
        cache_path,
        medoid_indices=np.array(medoids, dtype=np.int64),
        bar_f_esm=bar_f.astype(np.float32),
        sigma_esm=sigma_f.astype(np.float32),
        w_esm=w_esm.astype(np.float32),
    )
    return {
        "medoid_indices": medoids,
        "medoid_names": medoid_names,
        "bar_f_esm": bar_f,
        "sigma_esm": sigma_f,
        "w_esm": w_esm,
        "acl_k4": acl_k4,
    }


def build_v4_site_ctmc(
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    w_esm_site: np.ndarray,
    beta_0: float,
    alpha: float,
    omega_e: float,
    m_max: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact reversible 61x61 v4 site generator (MultiHit + phi_cap)."""
    if abs(beta_0) > 1e-12:
        w_aa = beta_0 * w_esm_site
        w_c = w_aa[CODON_TO_AA_IDX]
        w_c = w_c - np.max(w_c)
        pi_site = pi_cf * np.exp(w_c)
        pi_site /= pi_site.sum()
        delta_c = w_c[None, :] - w_c[:, None]
        phi_mat = phi_cap_np(delta_c, m_max=m_max)
    else:
        pi_site = pi_cf.copy()
        phi_mat = np.ones((61, 61), dtype=np.float64)

    Q = alpha * (Q_syn + omega_e * Q_nsyn * phi_mat)
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q, pi_site


def run_gene_v4_rungs0_2(prefix: str, esm_bundle, device: torch.device, overwrite_cache: bool = False) -> dict:
    t0 = time.time()
    gdir = DATA_ROOT / prefix
    npz = np.load(gdir / f"{prefix}_bundle.npz")
    meta = json.loads((gdir / f"{prefix}_meta.json").read_text())

    enc_codons = npz["enc_codons"].astype(np.int64)
    enc_aas = npz["enc_aas"].astype(np.int64)
    dist_mat = npz["dist_mat"].astype(np.float64)
    f_esm_hg38 = npz["f_esm"].astype(np.float64)
    L, N = enc_codons.shape
    n_obs = int(np.sum(enc_codons < 61))
    n_obs_dense_LxN = int(L * N)

    pi_pos, pi_cf = compute_empirical_cf3x4(enc_codons)
    pi_aa_cf = np.bincount(CODON_TO_AA_IDX, weights=pi_cf, minlength=20).astype(np.float64)
    log_pi_aa = np.log(np.maximum(pi_aa_cf, 1e-12))

    root, postorder = parse_newick(meta["enc_newick"])
    _, leaf_lik, children_map, branch_lengths = prepare_tree_arrays(postorder, meta["enc_taxa"], enc_codons)

    k4 = compute_or_load_k4_esm2(prefix, enc_codons, enc_aas, dist_mat, meta["enc_taxa"], pi_aa_cf, esm_bundle, device, overwrite_cache=overwrite_cache)
    w_esm = k4["w_esm"]
    p_esm = np.exp(k4["bar_f_esm"] - np.max(k4["bar_f_esm"], axis=1, keepdims=True))
    p_esm /= p_esm.sum(axis=1, keepdims=True)
    esm_neff = np.exp(-np.sum(p_esm * np.log(np.maximum(p_esm, 1e-12)), axis=1))
    print(f"\n[{prefix.upper()}] K=4 dispersed medoids (0 human bias): {k4['medoid_names']} | mean sigma_ESM={np.mean(k4['sigma_esm']):.3f}", flush=True)

    # --- RUNG 0: MG94 + MultiHit (kappa, delta_2H, delta_3H, c_tree, omega; 5 params) ---
    zero_w = np.zeros(20, dtype=np.float64)

    def r0_nll(th):
        kp = math.exp(float(np.clip(th[0], -2.0, 3.0)))
        d2 = math.exp(float(np.clip(th[1], -10.0, 0.0)))
        d3 = math.exp(float(np.clip(th[2], -12.0, -0.5)))
        ct = math.exp(float(np.clip(th[3], -3.0, 3.0)))
        om = math.exp(float(np.clip(th[4], -5.0, 2.0)))
        _, Qs, Qn, _ = build_multihit_qmut(pi_pos, pi_cf, kp, delta_2h=d2, delta_3h=d3)
        Q0, pi0 = build_v4_site_ctmc(Qs, Qn, pi_cf, zero_w, 0.0, 1.0, om)
        return -float(felsenstein_site_lls(Q0[None, :, :], pi0[None, :], ct, postorder, leaf_lik, children_map, branch_lengths).sum())

    res0 = minimize(
        r0_nll,
        x0=np.array([math.log(3.2), math.log(0.02), math.log(0.002), 0.0, math.log(0.18)]),
        method="Nelder-Mead",
        options={"maxiter": 250, "xatol": 1e-3, "fatol": 1e-2},
    )
    kappa_0 = math.exp(float(np.clip(res0.x[0], -2.0, 3.0)))
    delta2_0 = math.exp(float(np.clip(res0.x[1], -10.0, 0.0)))
    delta3_0 = math.exp(float(np.clip(res0.x[2], -12.0, -0.5)))
    c_tree_0 = math.exp(float(np.clip(res0.x[3], -3.0, 3.0)))
    omega_0 = math.exp(float(np.clip(res0.x[4], -5.0, 2.0)))

    _, Q_syn_g, Q_nsyn_g, db_qmut = build_multihit_qmut(pi_pos, pi_cf, kappa_0, delta_2h=delta2_0, delta_3h=delta3_0)
    assert db_qmut < 1e-14
    Q0, pi0 = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, zero_w, 0.0, 1.0, omega_0)
    verify_codon_invariants(Q0, pi0)
    Q0_b = np.repeat(Q0[None, :, :], L, axis=0)
    pi0_b = np.repeat(pi0[None, :], L, axis=0)
    lls0 = felsenstein_site_lls(Q0_b, pi0_b, c_tree_0, postorder, leaf_lik, children_map, branch_lengths)
    ch0 = cherry_codon_decomposition(Q0_b, pi0_b, c_tree_0, enc_codons, dist_mat)
    sim0 = evaluate_codon_simulation(root, meta["enc_taxa"], enc_codons, c_tree_0, Q0_b, n_reps=5)
    var0 = score_variants(np.zeros((L, 20)), enc_codons, meta["clinvar"], meta["proteingym"])
    print(
        f"[{prefix.upper()} Rung 0 v4] ll={lls0.sum():.2f} | kappa={kappa_0:.3f} d2H={delta2_0:.4f} d3H={delta3_0:.5f} "
        f"c={c_tree_0:.3f} omega={omega_0:.4f} | varAA={ch0['var_aa_cond_ll']:.3f} JSD={sim0['mean_site_jsd']:.4f}",
        flush=True,
    )

    # --- RUNG 1: +FEL (5 + 2L params) ---
    alphas1 = np.ones(L)
    omegas1 = np.full(L, omega_0)
    pvals1 = np.ones(L)
    lls1 = np.zeros(L)
    for i in range(L):
        sl = slice(i, i + 1)

        def nll_null_1(p_arr):
            r = math.exp(float(np.clip(p_arr[0], -8, 4)))
            Qi, pii = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, zero_w, 0.0, r, 1.0)
            return -float(felsenstein_site_lls(Qi[None], pii[None], c_tree_0, postorder, leaf_lik, children_map, branch_lengths, sl)[0])

        rn = minimize(nll_null_1, [0.0], method="Nelder-Mead", options={"maxiter": 40, "xatol": 1e-3, "fatol": 1e-3})

        def nll_alt_1(p_arr):
            a = math.exp(float(np.clip(p_arr[0], -8, 4)))
            om = math.exp(float(np.clip(p_arr[1], -8, 4)))
            Qi, pii = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, zero_w, 0.0, a, om)
            return -float(felsenstein_site_lls(Qi[None], pii[None], c_tree_0, postorder, leaf_lik, children_map, branch_lengths, sl)[0])

        ra = minimize(nll_alt_1, [rn.x[0], math.log(max(omega_0, 0.05))], method="Nelder-Mead", options={"maxiter": 65, "xatol": 1e-3, "fatol": 1e-3})
        alphas1[i] = math.exp(float(np.clip(ra.x[0], -8, 4)))
        omegas1[i] = math.exp(float(np.clip(ra.x[1], -8, 4)))
        lls1[i] = -float(ra.fun)
        pvals1[i] = float(chi2.sf(max(0.0, 2.0 * (-float(ra.fun) + float(rn.fun))), 1))

    Q1_b = np.zeros((L, 61, 61))
    pi1_b = np.zeros((L, 61))
    for i in range(L):
        Q1_b[i], pi1_b[i] = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, zero_w, 0.0, alphas1[i], omegas1[i])
    ch1 = cherry_codon_decomposition(Q1_b, pi1_b, c_tree_0, enc_codons, dist_mat)
    sim1 = evaluate_codon_simulation(root, meta["enc_taxa"], enc_codons, c_tree_0, Q1_b, n_reps=5)
    var1 = score_variants(np.zeros((L, 20)), enc_codons, meta["clinvar"], meta["proteingym"])
    n_pur1 = int(np.sum((pvals1 < 0.05) & (omegas1 < 1.0)))
    n_div1 = int(np.sum((pvals1 < 0.05) & (omegas1 > 1.0)))
    print(f"[{prefix.upper()} Rung 1 FEL v4] ll={lls1.sum():.2f} | purif={n_pur1} div={n_div1} | varAA={ch1['var_aa_cond_ll']:.3f} JSD={sim1['mean_site_jsd']:.4f}", flush=True)

    # --- RUNG 2a: +K=4 Dispersed ESM-2 + phi_cap (6 params) ---
    def r2a_nll(th):
        b0 = max(0.0, float(th[0]))
        ct = math.exp(float(np.clip(th[1], -3.0, 3.0)))
        oe = math.exp(float(np.clip(th[2], -5.0, 2.0)))
        Qb = np.zeros((L, 61, 61))
        pib = np.zeros((L, 61))
        for i in range(L):
            Qb[i], pib[i] = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, w_esm[i], b0, 1.0, oe)
        return -float(felsenstein_site_lls(Qb, pib, ct, postorder, leaf_lik, children_map, branch_lengths).sum())

    res2a = minimize(r2a_nll, np.array([0.8, math.log(c_tree_0), math.log(max(omega_0, 0.2))]), method="Nelder-Mead", options={"maxiter": 90})
    beta_2a = max(0.0, float(res2a.x[0]))
    c_tree_2a = math.exp(float(np.clip(res2a.x[1], -3.0, 3.0)))
    omega_e_2a = math.exp(float(np.clip(res2a.x[2], -5.0, 2.0)))

    Q2a_b = np.zeros((L, 61, 61))
    pi2a_b = np.zeros((L, 61))
    for i in range(L):
        Q2a_b[i], pi2a_b[i] = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, w_esm[i], beta_2a, 1.0, omega_e_2a)
    verify_codon_invariants(Q2a_b[0], pi2a_b[0])
    lls2a = felsenstein_site_lls(Q2a_b, pi2a_b, c_tree_2a, postorder, leaf_lik, children_map, branch_lengths)
    ch2a = cherry_codon_decomposition(Q2a_b, pi2a_b, c_tree_2a, enc_codons, dist_mat)
    sim2a = evaluate_codon_simulation(root, meta["enc_taxa"], enc_codons, c_tree_2a, Q2a_b, n_reps=5)
    # Score variants strictly on PURE protein fitness w_2a = beta_2a * w_esm (no log_pi_aa codon-multiplicity noise!)
    var2a = score_variants(beta_2a * w_esm, enc_codons, meta["clinvar"], meta["proteingym"])
    var2a_hg38_pure_w = score_variants(beta_2a * (f_esm_hg38 - log_pi_aa[None, :]), enc_codons, meta["clinvar"], meta["proteingym"])
    print(
        f"[{prefix.upper()} Rung 2a K=4 ESM-2 v4] ll={lls2a.sum():.2f} | beta_0={beta_2a:.3f} c={c_tree_2a:.3f} omega_e={omega_e_2a:.3f} "
        f"| varAA={ch2a['var_aa_cond_ll']:.3f} JSD={sim2a['mean_site_jsd']:.4f} | var={var2a}",
        flush=True,
    )

    # --- RUNG 2b: +ExcessFEL (6 + 2L params) ---
    alphas2b = np.ones(L)
    omega_es2b = np.full(L, omega_e_2a)
    pvals2b = np.ones(L)
    lls2b = np.zeros(L)
    for i in range(L):
        sl = slice(i, i + 1)

        def nll_null_2b(p_arr):
            a = math.exp(float(np.clip(p_arr[0], -8, 4)))
            Qi, pii = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, w_esm[i], beta_2a, a, 1.0)
            return -float(felsenstein_site_lls(Qi[None], pii[None], c_tree_2a, postorder, leaf_lik, children_map, branch_lengths, sl)[0])

        rn = minimize(nll_null_2b, [0.0], method="Nelder-Mead", options={"maxiter": 40, "xatol": 1e-3, "fatol": 1e-3})

        def nll_alt_2b(p_arr):
            a = math.exp(float(np.clip(p_arr[0], -8, 4)))
            oe = math.exp(float(np.clip(p_arr[1], -8, 4)))
            Qi, pii = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, w_esm[i], beta_2a, a, oe)
            return -float(felsenstein_site_lls(Qi[None], pii[None], c_tree_2a, postorder, leaf_lik, children_map, branch_lengths, sl)[0])

        ra = minimize(nll_alt_2b, [rn.x[0], math.log(max(omega_e_2a, 0.05))], method="Nelder-Mead", options={"maxiter": 65, "xatol": 1e-3, "fatol": 1e-3})
        alphas2b[i] = math.exp(float(np.clip(ra.x[0], -8, 4)))
        omega_es2b[i] = math.exp(float(np.clip(ra.x[1], -8, 4)))
        lls2b[i] = -float(ra.fun)
        pvals2b[i] = float(chi2.sf(max(0.0, 2.0 * (-float(ra.fun) + float(rn.fun))), 1))

    Q2b_b = np.zeros((L, 61, 61))
    pi2b_b = np.zeros((L, 61))
    for i in range(L):
        Q2b_b[i], pi2b_b[i] = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, w_esm[i], beta_2a, alphas2b[i], omega_es2b[i])
    ch2b = cherry_codon_decomposition(Q2b_b, pi2b_b, c_tree_2a, enc_codons, dist_mat)
    sim2b = evaluate_codon_simulation(root, meta["enc_taxa"], enc_codons, c_tree_2a, Q2b_b, n_reps=5)
    n_pur2b = int(np.sum((pvals2b < 0.05) & (omega_es2b < 1.0)))
    n_div2b = int(np.sum((pvals2b < 0.05) & (omega_es2b > 1.0)))
    print(f"[{prefix.upper()} Rung 2b ExcessFEL v4] ll={lls2b.sum():.2f} | purif={n_pur2b} div={n_div2b} | varAA={ch2b['var_aa_cond_ll']:.3f} JSD={sim2b['mean_site_jsd']:.4f}", flush=True)

    domain_gains = None
    if prefix == "foxp3":
        gain_2a = lls2a - lls0
        domain_gains = {
            "nterm_1_336_gain_per_site": float(np.mean(gain_2a[:336])),
            "forkhead_337_421_gain_per_site": float(np.mean(gain_2a[336:421])),
        }
        print(f"[FOXP3 Domains Rung 2a vs 0] N-term={domain_gains['nterm_1_336_gain_per_site']:+.2f} nats/site, Forkhead={domain_gains['forkhead_337_421_gain_per_site']:+.2f} nats/site", flush=True)

    def pack_rung(n_p: int, lls: np.ndarray, ch: dict, sim: dict, bio: dict, var: dict):
        tot_ll = float(lls.sum())
        return {
            "n_params": n_p,
            "tree_total_ll": tot_ll,
            "tree_ll_per_codon": float(lls.mean()),
            "aic": 2.0 * n_p - 2.0 * tot_ll,
            "bic": n_p * math.log(max(n_obs, 1)) - 2.0 * tot_ll,
            "bic_sample_size": n_obs,
            "bic_sample_size_basis": "non_gap_sense_codons",
            "bic_dense_LxN": n_p * math.log(max(n_obs_dense_LxN, 1)) - 2.0 * tot_ll,
            "cherry_decomp": ch,
            "simulation_64taxa": sim,
            "biology": bio,
            "variant_prediction": var,
            "site_lls": [round(float(x), 5) for x in lls.tolist()],
        }

    out = {
        "framework_version": "v4_locked",
        "gene_id": meta["gene_id"],
        "L_core": L,
        "elapsed_sec": round(time.time() - t0, 1),
        "k4_medoids": {
            "indices": k4["medoid_indices"],
            "taxa": k4["medoid_names"],
            "includes_hg38": 0 in k4["medoid_indices"],
            "mean_sigma_esm": float(np.mean(k4["sigma_esm"])),
        },
        "dna_mutation_mle": {
            "kappa": kappa_0,
            "delta_2h": delta2_0,
            "delta_3h": delta3_0,
            "qmut_db_err": db_qmut,
        },
        "domain_gains_2a_over_0": domain_gains,
        "rungs": {
            "Rung0_MG94_MultiHit": pack_rung(
                5, lls0, ch0, sim0,
                {"c_tree": c_tree_0, "omega": omega_0, "kappa": kappa_0, "delta_2h": delta2_0, "delta_3h": delta3_0},
                var0,
            ),
            "Rung1_MG94_MultiHit_FEL": pack_rung(
                5 + 2 * L, lls1, ch1, sim1,
                {"median_omega": float(np.median(omegas1)), "n_sig_purifying_p05": n_pur1, "n_sig_diversifying_p05": n_div1,
                 "spearman_omega_vs_esm_neff": float(spearmanr(omegas1, esm_neff).statistic)},
                var1,
            ),
            "Rung2a_Dispersed_ESM2_CapHB": pack_rung(
                6, lls2a, ch2a, sim2a,
                {"beta_0": beta_2a, "c_tree": c_tree_2a, "omega_e": omega_e_2a},
                {**var2a, "hg38_single_ref_pure_w_comparison": var2a_hg38_pure_w},
            ),
            "Rung2b_Dispersed_ESM2_ExcessFEL": pack_rung(
                6 + 2 * L, lls2b, ch2b, sim2b,
                {"median_omega_e": float(np.median(omega_es2b)), "n_sig_purifying_p05": n_pur2b, "n_sig_diversifying_p05": n_div2b},
                var2a,
            ),
        },
    }
    out_path = gdir / f"{prefix}_v4_rungs0_2.json"
    dump_strict_json(out, out_path)
    print(f"SAVED {out_path} in {out['elapsed_sec']}s", flush=True)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite-cache", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading frozen ESM-2 (650M) in float32 on {device}...", flush=True)
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().float().to(device)
    batch_converter = alphabet.get_batch_converter()
    aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in AA_ORDER], dtype=torch.long, device=device)
    mask_idx = alphabet.mask_idx
    esm_bundle = (model, batch_converter, aa_tok_ids, mask_idx)

    run_gene_v4_rungs0_2("tpk1", esm_bundle, device, overwrite_cache=args.overwrite_cache)
    run_gene_v4_rungs0_2("foxp3", esm_bundle, device, overwrite_cache=args.overwrite_cache)
    print(f"\nALL DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
