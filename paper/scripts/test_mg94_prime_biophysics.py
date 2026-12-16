#!/usr/bin/env python3
"""Test adding a 5-property PRIME symmetric biophysical exchangeability kernel
R(a, b; lambda) = exp(-sum_k lambda_k |z_k(a) - z_k(b)|) inside the reversible
61x61 MG94 codon generator on held-out TPK1 (L=243) and FOXP3 (L=431)."""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar

SCRIPTS_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPTS_DIR.parent / "data"
ASSETS = SCRIPTS_DIR.parent.parent / "checkpoints"
sys.path.insert(0, str(SCRIPTS_DIR))

from _paper_contracts import dump_strict_json
from run_tpk1_mg94_ladder import (
    AA_ORDER,
    CODON_TO_AA_IDX,
    NSYN_MASK,
    SYN_MASK,
    cherry_codon_decomposition,
    estimate_cf3x4,
    evaluate_codon_simulation,
    felsenstein_site_lls,
    hb_phi_np,
    make_mutation_base,
    parse_newick,
    prepare_tree_arrays,
    verify_codon_invariants,
)
from run_mg94_rungs3_4 import load_mg94_model

# Exact HyPhy-3 canonical 5PROP table from include/hyphy/analyses/prime.hpp (lines 181-233)
# Order: A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y (matches AA_ORDER)
PRIME_5PROP_RAW = {
    "AlphaHelix": np.array([
        1.42, 0.70, 1.01, 1.51, 1.13, 0.57, 1.00, 1.08, 1.16, 1.21,
        1.45, 0.67, 0.57, 1.11, 0.98, 0.77, 0.83, 1.06, 1.08, 0.69,
    ], dtype=np.float64),
    "BetaSheet": np.array([
        0.83, 1.19, 0.54, 0.37, 1.38, 0.75, 0.87, 1.60, 0.74, 1.30,
        1.05, 0.89, 0.55, 1.10, 0.93, 0.75, 1.19, 1.70, 1.37, 1.47,
    ], dtype=np.float64),
    "Hydrophobicity": np.array([
        1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
        1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3,
    ], dtype=np.float64),
    "Isoelectric_pI": np.array([
        6.00, 5.07, 2.77, 3.22, 5.48, 5.97, 7.59, 6.02, 9.74, 5.98,
        5.74, 5.41, 6.30, 5.65, 10.76, 5.68, 5.60, 5.96, 5.89, 5.66,
    ], dtype=np.float64),
    "Volume": np.array([
        88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7,
        162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6,
    ], dtype=np.float64),
}

PROP_NAMES = list(PRIME_5PROP_RAW.keys())
assert len(AA_ORDER) == 20

# Precompute [5, 61, 61] symmetric property absolute difference tensor on sense codons
D_PROP_COD = np.zeros((5, 61, 61), dtype=np.float64)
for _k, _name in enumerate(PROP_NAMES):
    _v = PRIME_5PROP_RAW[_name]
    _z = (_v - np.mean(_v)) / np.std(_v)
    _d20 = np.abs(_z[:, None] - _z[None, :])
    D_PROP_COD[_k] = _d20[CODON_TO_AA_IDX[:, None], CODON_TO_AA_IDX[None, :]]


def prime_kernel_codon(lambdas: np.ndarray) -> np.ndarray:
    """Symmetric [61, 61] biophysical exchangeability multiplier R(a, b) = exp(-sum_k lambda_k |z_k(a)-z_k(b)|)."""
    exponent = np.tensordot(lambdas, D_PROP_COD, axes=(0, 0))
    return np.exp(np.clip(-exponent, -30.0, 20.0))


def build_batch_ctmc_prime(
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_e_vec: np.ndarray,
    R_cod: np.ndarray,
):
    """Vectorized exact reversible [B, 61, 61] Q and [B, 61] pi with symmetric R_cod multiplier."""
    B = w_site.shape[0]
    w_c = w_site[:, CODON_TO_AA_IDX].astype(np.float64)
    w_c_shift = w_c - np.max(w_c, axis=-1, keepdims=True)
    pi_b = pi_cf[None, :] * np.exp(w_c_shift)
    pi_b /= pi_b.sum(axis=-1, keepdims=True)

    delta = w_c[:, None, :] - w_c[:, :, None]
    phi = hb_phi_np(delta)
    Q_b = np.zeros((B, 61, 61), dtype=np.float64)
    syn_ii, syn_jj = np.nonzero(SYN_MASK)
    nsyn_ii, nsyn_jj = np.nonzero(NSYN_MASK)
    Q_b[:, syn_ii, syn_jj] = alpha_vec[:, None] * Q_syn[None, syn_ii, syn_jj]
    Q_b[:, nsyn_ii, nsyn_jj] = (
        alpha_vec[:, None]
        * omega_e_vec[:, None]
        * (Q_nsyn[nsyn_ii, nsyn_jj] * R_cod[nsyn_ii, nsyn_jj])[None, :]
        * phi[:, nsyn_ii, nsyn_jj]
    )
    idx61 = np.arange(61)
    Q_b[:, idx61, idx61] = -Q_b.sum(axis=-1)
    return Q_b, pi_b


def max_batch_db_err(Q_b: np.ndarray, pi_b: np.ndarray) -> float:
    flux = pi_b[:, :, None] * Q_b
    row_err = float(np.max(np.abs(Q_b.sum(axis=-1))))
    db_err = float(np.max(np.abs(flux - np.swapaxes(flux, 1, 2))))
    return max(row_err, db_err)


def evaluate_gene(gene_prefix: str, device: torch.device):
    t0 = time.time()
    data_dir = DATA_ROOT / gene_prefix
    npz = np.load(data_dir / f"{gene_prefix}_bundle.npz")
    meta = json.loads((data_dir / f"{gene_prefix}_meta.json").read_text())
    r02_json = json.loads((data_dir / f"{gene_prefix}_mg94_rungs0_2.json").read_text())["rungs"]
    r34_json = json.loads((data_dir / f"{gene_prefix}_mg94_rungs3_4.json").read_text())["rungs"]

    enc_codons = npz["enc_codons"].astype(np.int64)
    enc_aas = npz["enc_aas"].astype(np.int64)
    f_esm = npz["f_esm"].astype(np.float64)
    dist_mat = npz["dist_mat"].astype(np.float64)
    L = enc_codons.shape[0]
    log_n = math.log(L)

    pi_pos, pi_cf, pi_aa_cf = estimate_cf3x4(enc_codons)
    root, postorder = parse_newick(meta["enc_newick"])
    _, leaf_lik, children_map, branch_lengths = prepare_tree_arrays(postorder, meta["enc_taxa"], enc_codons)

    # Reconstruct exact Rung 0 GTR mutation matrix + recover exact scalar c_tree_0
    theta5_0 = np.array(r02_json["Rung0_MG94"]["theta5_rel_AG"], dtype=np.float64)
    omega_0 = float(r02_json["Rung0_MG94"]["site_omegas"][0])
    Q_mut_0 = make_mutation_base(theta5_0, pi_pos, pi_cf)
    Q_syn_0 = Q_mut_0 * SYN_MASK
    Q_nsyn_0 = Q_mut_0 * NSYN_MASK

    out = {"gene": gene_prefix.upper(), "L_core": L, "prop_names": PROP_NAMES, "models": {}}

    def pack_result(name, base_n_params, extra_params, Q_b, pi_b, c_tree, lls, lambdas, omega_mult=None, beta_0=None, base_ll_ref=None):
        db_err = max_batch_db_err(Q_b, pi_b)
        assert db_err < 1e-10, f"{name} db_err={db_err}"
        cherry = cherry_codon_decomposition(Q_b, pi_b, c_tree, enc_codons, dist_mat)
        sim = evaluate_codon_simulation(root, meta["enc_taxa"], enc_codons, c_tree, Q_b, n_reps=5)
        tot_ll = float(lls.sum())
        d_ll = (tot_ll - base_ll_ref) if base_ll_ref is not None else 0.0
        # Penalized BIC delta relative to base (negative dBIC = improvement)
        d_bic = -2.0 * d_ll + extra_params * log_n
        res = {
            "n_params": base_n_params + extra_params,
            "extra_prime_params": extra_params,
            "tree_total_ll": tot_ll,
            "delta_tree_ll_vs_base": d_ll,
            "delta_bic_vs_base": d_bic,
            "c_tree": float(c_tree),
            "omega_mult_or_0": float(omega_mult) if omega_mult is not None else None,
            "beta_0": float(beta_0) if beta_0 is not None else None,
            "lambdas": {pn: round(float(lv), 4) for pn, lv in zip(PROP_NAMES, lambdas)},
            "max_db_err": db_err,
            "cherry_var_aa": cherry["var_aa_cond_ll"],
            "cherry_var_cod": cherry["var_codon_cond_ll"],
            "sim_jsd": sim["mean_site_jsd"],
            "sim_grantham": sim["mean_grantham_from_hg38"],
            "sim_aa_div": sim["mean_pairwise_aa_div"],
            "sim_cod_div": sim["mean_pairwise_codon_div"],
        }
        out["models"][name] = res
        lam_str = " ".join(f"{pn[:4]}={lv:+.2f}" for pn, lv in zip(PROP_NAMES, lambdas))
        print(
            f"  [{gene_prefix.upper()} {name:24s}] ll={tot_ll:10.2f} (dLL={d_ll:+7.2f}, dBIC={d_bic:+7.1f}) "
            f"| VarAA={res['cherry_var_aa']:.4f} | JSD={res['sim_jsd']:.4f} | Granth={res['sim_grantham']:.3f} "
            f"| db={db_err:.1e} | {lam_str}",
            flush=True,
        )

    # --- 1. RUNG 0 BASELINE CHECK & RUNG 0 + PRIME ---
    w0 = np.zeros((1, 20), dtype=np.float64)
    Q0_1, pi0_1 = build_batch_ctmc_prime(Q_syn_0, Q_nsyn_0, pi_cf, w0, np.array([1.0]), np.array([omega_0]), np.ones((61, 61)))
    res_c0 = minimize_scalar(
        lambda lc: -float(felsenstein_site_lls(Q0_1, pi0_1, math.exp(lc), postorder, leaf_lik, children_map, branch_lengths).sum()),
        bounds=(math.log(0.1), math.log(10.0)), method="bounded", options={"xatol": 1e-4},
    )
    c_tree_0 = math.exp(float(res_c0.x))
    lls0_chk = felsenstein_site_lls(np.repeat(Q0_1, L, axis=0), np.repeat(pi0_1, L, axis=0), c_tree_0, postorder, leaf_lik, children_map, branch_lengths)
    ll0_table = float(r02_json["Rung0_MG94"]["tree_total_ll"])
    assert abs(float(lls0_chk.sum()) - ll0_table) < 0.2, f"Rung0 mismatch {lls0_chk.sum()} vs {ll0_table}"
    pack_result("Rung0_MG94", 7, 0, np.repeat(Q0_1, L, axis=0), np.repeat(pi0_1, L, axis=0), c_tree_0, lls0_chk, np.zeros(5), omega_mult=omega_0, base_ll_ref=float(lls0_chk.sum()))

    def r0_prime_nll(p):
        c_t = math.exp(p[0])
        om = math.exp(p[1])
        lam = p[2:7]
        R = prime_kernel_codon(lam)
        Q1, pi1 = build_batch_ctmc_prime(Q_syn_0, Q_nsyn_0, pi_cf, w0, np.array([1.0]), np.array([om]), R)
        lls = felsenstein_site_lls(Q1, pi1, c_t, postorder, leaf_lik, children_map, branch_lengths)
        return -float(lls.sum())

    bnds0 = [(math.log(0.1), math.log(10.0)), (math.log(0.01), math.log(10.0))] + [(-3.0, 5.0)] * 5
    res0p = minimize(r0_prime_nll, np.array([math.log(c_tree_0), math.log(omega_0), 0.2, 0.2, 0.3, 0.2, 0.3]), method="L-BFGS-B", bounds=bnds0, options={"maxiter": 60, "ftol": 1e-6})
    c0p, om0p, lam0p = math.exp(res0p.x[0]), math.exp(res0p.x[1]), res0p.x[2:7]
    Q0p_1, pi0p_1 = build_batch_ctmc_prime(Q_syn_0, Q_nsyn_0, pi_cf, w0, np.array([1.0]), np.array([om0p]), prime_kernel_codon(lam0p))
    Q0p_b, pi0p_b = np.repeat(Q0p_1, L, axis=0), np.repeat(pi0p_1, L, axis=0)
    lls0p = felsenstein_site_lls(Q0p_b, pi0p_b, c0p, postorder, leaf_lik, children_map, branch_lengths)
    pack_result("Rung0_MG94_PRIME", 7, 5, Q0p_b, pi0p_b, c0p, lls0p, lam0p, omega_mult=om0p, base_ll_ref=float(lls0_chk.sum()))

    # --- 2. RUNG 2a BASELINE CHECK & RUNG 2a + PRIME ---
    beta_2a = float(r02_json["Rung2a_MG94_ESM2"]["beta_0"])
    om_2a = float(r02_json["Rung2a_MG94_ESM2"]["omega_e"])
    f_rel = f_esm - np.log(np.maximum(pi_aa_cf[None, :], 1e-12))

    Q2a_b, pi2a_b = build_batch_ctmc_prime(Q_syn_0, Q_nsyn_0, pi_cf, beta_2a * f_rel, np.ones(L), np.full(L, om_2a), np.ones((61, 61)))
    res_c2a = minimize_scalar(
        lambda lc: -float(felsenstein_site_lls(Q2a_b, pi2a_b, math.exp(lc), postorder, leaf_lik, children_map, branch_lengths).sum()),
        bounds=(math.log(0.1), math.log(10.0)), method="bounded", options={"xatol": 1e-4},
    )
    c_2a = math.exp(float(res_c2a.x))
    lls2a_chk = felsenstein_site_lls(Q2a_b, pi2a_b, c_2a, postorder, leaf_lik, children_map, branch_lengths)
    ll2a_table = float(r02_json["Rung2a_MG94_ESM2"]["tree_total_ll"])
    assert abs(float(lls2a_chk.sum()) - ll2a_table) < 0.5, f"Rung2a mismatch {lls2a_chk.sum()} vs {ll2a_table}"
    pack_result("Rung2a_MG94_ESM2", 8, 0, Q2a_b, pi2a_b, c_2a, lls2a_chk, np.zeros(5), omega_mult=om_2a, beta_0=beta_2a, base_ll_ref=float(lls2a_chk.sum()))

    def r2a_prime_nll(p):
        b0 = p[0]
        c_t = math.exp(p[1])
        om = math.exp(p[2])
        lam = p[3:8]
        R = prime_kernel_codon(lam)
        Qb, pib = build_batch_ctmc_prime(Q_syn_0, Q_nsyn_0, pi_cf, b0 * f_rel, np.ones(L), np.full(L, om), R)
        return -float(felsenstein_site_lls(Qb, pib, c_t, postorder, leaf_lik, children_map, branch_lengths).sum())

    bnds2a = [(0.0, 4.0), (math.log(0.1), math.log(10.0)), (math.log(0.01), math.log(10.0))] + [(-3.0, 5.0)] * 5
    res2ap = minimize(r2a_prime_nll, np.array([beta_2a, math.log(c_2a), math.log(om_2a), 0.1, 0.1, 0.2, 0.1, 0.2]), method="L-BFGS-B", bounds=bnds2a, options={"maxiter": 45, "ftol": 1e-5})
    b2ap, c2ap, om2ap, lam2ap = res2ap.x[0], math.exp(res2ap.x[1]), math.exp(res2ap.x[2]), res2ap.x[3:8]
    Q2ap_b, pi2ap_b = build_batch_ctmc_prime(Q_syn_0, Q_nsyn_0, pi_cf, b2ap * f_rel, np.ones(L), np.full(L, om2ap), prime_kernel_codon(lam2ap))
    lls2ap = felsenstein_site_lls(Q2ap_b, pi2ap_b, c2ap, postorder, leaf_lik, children_map, branch_lengths)
    pack_result("Rung2a_ESM2_PRIME", 8, 5, Q2ap_b, pi2ap_b, c2ap, lls2ap, lam2ap, omega_mult=om2ap, beta_0=b2ap, base_ll_ref=float(lls2a_chk.sum()))

    # --- 3. RUNG 3 (ZERO-SHOT HYPHAEON-GEN SITE-ONLY) BASELINE & + PRIME ---
    gen3, _, _, pi_cf3, pi_aa_cf3, Q_syn3, Q_nsyn3 = load_mg94_model(ASSETS / "hyphaeon_gen_mg94_site_best.pt", device)
    gene_t = {
        "L_core": L,
        "enc_codons": torch.from_numpy(enc_codons).unsqueeze(-1).to(device),
        "enc_aas": torch.from_numpy(enc_aas).unsqueeze(-1).to(device),
        "dist_mat": torch.from_numpy(dist_mat.astype(np.float32)).to(device),
        "mds_coords": torch.from_numpy(npz["mds_coords"].astype(np.float32)).to(device),
        "f_esm": torch.from_numpy(f_esm.astype(np.float32)).to(device),
    }
    with torch.inference_mode():
        _, dh3, log_a3, log_o3 = gen3.encode_sites(gene_t)
        w_site_3 = (gen3.beta_0 * (gene_t["f_esm"] - gen3.log_pi_aa_cf.unsqueeze(0)) + dh3).cpu().numpy().astype(np.float64)
        alpha_3 = torch.exp(log_a3).cpu().numpy().astype(np.float64)
        omega_e_3 = (gen3.omega_e0 * torch.exp(log_o3)).cpu().numpy().astype(np.float64)

    c_3 = float(r34_json["Rung3_MG94_HyphAeon_SiteOnly"]["c_tree"])
    Q3_b, pi3_b = build_batch_ctmc_prime(Q_syn3, Q_nsyn3, pi_cf3, w_site_3, alpha_3, omega_e_3, np.ones((61, 61)))
    lls3_chk = felsenstein_site_lls(Q3_b, pi3_b, c_3, postorder, leaf_lik, children_map, branch_lengths)
    ll3_table = float(r34_json["Rung3_MG94_HyphAeon_SiteOnly"]["tree_total_ll"])
    assert abs(float(lls3_chk.sum()) - ll3_table) < 0.5, f"Rung3 mismatch {lls3_chk.sum()} vs {ll3_table}"
    pack_result("Rung3_HyphAeon_Site", 1, 0, Q3_b, pi3_b, c_3, lls3_chk, np.zeros(5), omega_mult=1.0, base_ll_ref=float(lls3_chk.sum()))

    # 3a. Rung 3 + 5 global PRIME lambdas (omega_mult=1.0 frozen)
    def r3_prime5_nll(p):
        c_t = math.exp(p[0])
        lam = p[1:6]
        Qb, pib = build_batch_ctmc_prime(Q_syn3, Q_nsyn3, pi_cf3, w_site_3, alpha_3, omega_e_3, prime_kernel_codon(lam))
        return -float(felsenstein_site_lls(Qb, pib, c_t, postorder, leaf_lik, children_map, branch_lengths).sum())

    bnds3_5 = [(math.log(0.1), math.log(10.0))] + [(-3.0, 5.0)] * 5
    res3p5 = minimize(r3_prime5_nll, np.array([math.log(c_3), 0.1, 0.1, 0.1, 0.1, 0.1]), method="L-BFGS-B", bounds=bnds3_5, options={"maxiter": 40, "ftol": 1e-5})
    c3p5, lam3p5 = math.exp(res3p5.x[0]), res3p5.x[1:6]
    Q3p5_b, pi3p5_b = build_batch_ctmc_prime(Q_syn3, Q_nsyn3, pi_cf3, w_site_3, alpha_3, omega_e_3, prime_kernel_codon(lam3p5))
    lls3p5 = felsenstein_site_lls(Q3p5_b, pi3p5_b, c3p5, postorder, leaf_lik, children_map, branch_lengths)
    pack_result("Rung3_Site_PRIME5", 1, 5, Q3p5_b, pi3p5_b, c3p5, lls3p5, lam3p5, omega_mult=1.0, base_ll_ref=float(lls3_chk.sum()))

    # 3b. Rung 3 + omega_mult + 5 global PRIME lambdas (+6 params, letting mean dN/dS recalibrate)
    def r3_prime6_nll(p):
        c_t = math.exp(p[0])
        om_m = math.exp(p[1])
        lam = p[2:7]
        Qb, pib = build_batch_ctmc_prime(Q_syn3, Q_nsyn3, pi_cf3, w_site_3, alpha_3, omega_e_3 * om_m, prime_kernel_codon(lam))
        return -float(felsenstein_site_lls(Qb, pib, c_t, postorder, leaf_lik, children_map, branch_lengths).sum())

    bnds3_6 = [(math.log(0.1), math.log(10.0)), (math.log(0.1), math.log(15.0))] + [(-3.0, 5.0)] * 5
    res3p6 = minimize(r3_prime6_nll, np.array([math.log(c3p5), 0.3, *lam3p5]), method="L-BFGS-B", bounds=bnds3_6, options={"maxiter": 45, "ftol": 1e-5})
    c3p6, om3p6, lam3p6 = math.exp(res3p6.x[0]), math.exp(res3p6.x[1]), res3p6.x[2:7]
    Q3p6_b, pi3p6_b = build_batch_ctmc_prime(Q_syn3, Q_nsyn3, pi_cf3, w_site_3, alpha_3, omega_e_3 * om3p6, prime_kernel_codon(lam3p6))
    lls3p6 = felsenstein_site_lls(Q3p6_b, pi3p6_b, c3p6, postorder, leaf_lik, children_map, branch_lengths)
    pack_result("Rung3_Site_PRIME6", 1, 6, Q3p6_b, pi3p6_b, c3p6, lls3p6, lam3p6, omega_mult=om3p6, base_ll_ref=float(lls3_chk.sum()))

    out["elapsed_sec"] = round(time.time() - t0, 1)
    return out


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running 5-property PRIME biophysical ablation on {device}...")
    res = {}
    for g in ["tpk1", "foxp3"]:
        print(f"\n=== {g.upper()} ===")
        res[g] = evaluate_gene(g, device)
    out_path = DATA_ROOT / "prime_biophysics_ablation.json"
    dump_strict_json(res, out_path)
    print(f"\nSAVED {out_path}")


if __name__ == "__main__":
    main()
