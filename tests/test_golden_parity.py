"""Golden regression parity gates against read-only examples/{tpk1,foxp3}/*_hyphy3_regression_golden.json (P01, D12)."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from hyphaeon_gen import (
    evaluate_alignment_ladder,
    extract_epistatic_pairs,
    extract_k4_esm2_and_graph,
    infer_sparsej_landscape,
    load_hyphaeon_gen,
    prepare_alignment_bundle,
    score_mutation_specs,
)
from hyphaeon_gen.inference import eval_hobolth_stone_sparsej
from hyphaeon_gen.primitives import (
    CODON_TO_AA_NP,
    build_leaf_liks,
    build_multihit_qmut,
    compute_empirical_cf3x4,
    compute_site_acl_tree_weights,
    felsenstein_tree_lls_torch,
    log_phi_cap_np,
    phi_cap_np,
    select_k_dispersed_medoids,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def cpu_models():
    return load_hyphaeon_gen(device="cpu")


@pytest.mark.parametrize("gene", ["tpk1", "foxp3"])
def test_gates_1_to_6_deterministic_parity(gene: str, cpu_models):
    """Verify Gates 1-4 and Gate 6 against read-only golden JSON fixtures without mutating examples/."""
    ex_dir = REPO_ROOT / "examples" / gene
    golden = json.loads((ex_dir / f"{gene}_hyphy3_regression_golden.json").read_text(encoding="utf-8"))
    hyphy_doc = json.loads((ex_dir / f"{gene}_landscape.hyphy3.json").read_text(encoding="utf-8"))

    # Gate 1: phi_cap & log_phi_cap unit vectors + reversibility
    uv = golden["phi_cap_unit_vectors"]
    d_arr = np.asarray(uv["delta_E"], dtype=np.float64)
    assert np.allclose(phi_cap_np(d_arr, 15.0), uv["phi_cap"], rtol=0.0, atol=1e-12)
    assert np.allclose(log_phi_cap_np(d_arr, 15.0), uv["log_phi_cap"], rtol=0.0, atol=1e-12)
    rev_d = np.array([-200.0, -50.0, -10.0, -1.0, -1e-7, 0.0, 1e-7, 1.0, 5.0, 15.0, 50.0, 200.0])
    assert np.max(np.abs((log_phi_cap_np(rev_d, 15.0) - log_phi_cap_np(-rev_d, 15.0)) - rev_d)) < 1e-13

    bundle = prepare_alignment_bundle(
        str(ex_dir / f"{gene}_64mammals.fasta"),
        tree_path=str(ex_dir / f"{gene}_64mammals.nwk"),
        gene_id=gene.upper(),
    )
    cod = bundle["enc_codons"]
    cal = golden["calib"]

    # Gate 2: CF3x4 + 1H/2H/3H MultiHit neutral baseline
    pi_pos, pi_cf, _ = compute_empirical_cf3x4(cod)
    Q_mut, Q_syn, Q_nsyn, db_err = build_multihit_qmut(
        pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    cf_g = golden["cf3x4"]
    assert np.allclose(pi_pos, cf_g["pi_pos_3x4_T_C_A_G"], atol=1e-9)
    assert np.allclose(pi_cf[:10], cf_g["pi_cf_first10"], atol=1e-9)
    assert abs(float(Q_syn[0].sum()) - cf_g["q_syn_row0_sum_offdiag"]) < 1e-9
    assert abs(float(Q_nsyn[0].sum()) - cf_g["q_nsyn_row0_sum_offdiag"]) < 1e-9
    assert abs(float(np.sum(pi_cf * Q_mut.sum(axis=1))) - 3.0) < 1e-12
    assert db_err < 1e-14

    # Gate 3: K=4 dispersed medoids & global ACL weights
    med_g = golden["k4_medoids"]
    chosen = select_k_dispersed_medoids(bundle["dist_mat"], cod, k=4)
    assert chosen == med_g["medoid_indices"]
    assert [bundle["taxa"][i] for i in chosen] == med_g["medoid_taxon_names"]
    w_acl = compute_site_acl_tree_weights(
        bundle["dist_mat"][np.ix_(chosen, chosen)],
        np.ones((1, 4), dtype=bool),
        eps_rel=0.02,
        enc_codons=cod[:, chosen],
    )[0]
    assert np.allclose(w_acl, med_g["global_acl_weights"], atol=1e-7)

    # Gate 4 (D12): Deterministic Felsenstein parity (exact float64 <= 2e-3; 7-decimal JSON <= 5e-3)
    k4 = extract_k4_esm2_and_graph(
        gene.upper(),
        cod,
        bundle["enc_aas"],
        bundle["dist_mat"],
        cpu_models["r3_model"],
        cpu_models["device"],
        cache_path=ex_dir / f"{gene}_k4_esm2_cache.npz",
    )
    land = infer_sparsej_landscape(bundle, k4, cpu_models)
    p_g = golden["deterministic_felsenstein_parity_at_calib_c_tree"]
    leaf_t = build_leaf_liks(torch.from_numpy(cod), [np.ones(cod.shape[1], dtype=bool)], torch.float64, torch.device("cpu"))
    c2a = torch.tensor(CODON_TO_AA_NP, dtype=torch.long)

    lls_exact = felsenstein_tree_lls_torch(
        torch.from_numpy(Q_syn),
        torch.from_numpy(Q_nsyn),
        torch.from_numpy(pi_cf),
        torch.from_numpy(land["w_r3"]),
        torch.from_numpy(land["alpha_r3"]),
        torch.from_numpy(land["omega_r3"]),
        c2a,
        leaf_t,
        float(p_g["c_tree_fixed"]),
        bundle["tree_spec"],
        m_max=15.0,
    )[0].numpy()
    assert abs(float(lls_exact.sum()) - p_g["r3_total_log_l"]) < 2e-3
    assert np.allclose(lls_exact[:10], p_g["r3_first10_site_log_l"], atol=2e-5)
    assert np.allclose(lls_exact[-5:], p_g["r3_last5_site_log_l"], atol=2e-5)

    lls_json = felsenstein_tree_lls_torch(
        torch.from_numpy(Q_syn),
        torch.from_numpy(Q_nsyn),
        torch.from_numpy(np.asarray(hyphy_doc["pi_cf_61"], dtype=np.float64)),
        torch.from_numpy(np.asarray(hyphy_doc["w_r3"], dtype=np.float64)),
        torch.from_numpy(np.asarray(hyphy_doc["alpha_r3"], dtype=np.float64)),
        torch.from_numpy(np.asarray(hyphy_doc["omega_r3"], dtype=np.float64)),
        c2a,
        leaf_t,
        float(p_g["c_tree_fixed"]),
        bundle["tree_spec"],
        m_max=15.0,
    )[0].numpy()
    assert abs(float(lls_json.sum()) - p_g["r3_total_log_l"]) < 5e-3

    # Gate 6: Sparse-J invariants, top-5 pairs, and multi-mutant ddE parity
    sp_g = golden["sparsej_invariants"]
    assert land["n_orig_undir_edges"] == sp_g["n_orig_undir_edges"]
    assert land["n_undir_edges"] == sp_g["n_pruned_cand_undir_edges"]
    assert land["n_active_undir_edges"] == sp_g["n_active_undir_edges"]
    assert abs(land["e_wt_ref"] - sp_g["e_wt_ref"]) < 1e-4
    assert land["db_61L_err"] < 1e-12

    pairs = extract_epistatic_pairs(bundle, land)
    for got_p, exp_p in zip(pairs[:5], golden["top_5_epistatic_pairs"]):
        for k, v in exp_p.items():
            if isinstance(v, float):
                assert abs(got_p[k] - v) < 1e-4
            else:
                assert got_p[k] == v

    specs = [row["mutation"] for row in golden["variant_delta_E_parity"]]
    scored = score_mutation_specs(bundle["orig_codon_pos_1based"], land, specs)
    for got_v, exp_v in zip(scored, golden["variant_delta_E_parity"]):
        for k, v in exp_v.items():
            if isinstance(v, float):
                assert abs(got_v[k] - v) < 1e-4
            else:
                assert got_v[k] == v


def test_gates_5_and_7_tpk1_ladder_convergence_and_path_integral_collapse(cpu_models):
    """Verify TPK1 ladder convergence (Rung 2a beats stalled v0.4.0 golden) and Gate 7 zero-coupling collapse."""
    ex_dir = REPO_ROOT / "examples" / "tpk1"
    golden = json.loads((ex_dir / "tpk1_hyphy3_regression_golden.json").read_text(encoding="utf-8"))
    bundle = prepare_alignment_bundle(
        str(ex_dir / "tpk1_64mammals.fasta"),
        tree_path=str(ex_dir / "tpk1_64mammals.nwk"),
        gene_id="TPK1",
    )
    k4 = extract_k4_esm2_and_graph(
        "TPK1",
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        cpu_models["r3_model"],
        cpu_models["device"],
        cache_path=ex_dir / "tpk1_k4_esm2_cache.npz",
    )
    land = infer_sparsej_landscape(bundle, k4, cpu_models)
    ladder = evaluate_alignment_ladder(bundle, land, cpu_models, run_fel=False, n_bridges=64)
    fit_g = golden["fitted_ladder"]

    r0 = ladder["rungs"]["Rung0_MG94_CF3x4_MultiHit"]
    r2a = ladder["rungs"]["Rung2a_Dispersed_K4_ESM2"]
    r3 = ladder["rungs"]["Rung3_HyphAeon_Site"]
    r4 = ladder["rungs"]["Rung4_HyphAeon_SparseJ"]

    assert abs(r0["tree_total_ll"] - fit_g["Rung0_MG94_CF3x4_MultiHit"]["tree_total_ll"]) < 0.05
    assert r2a["fit_status"] == "converged"
    # Converged Rung 2a (-13013.24) strictly improves on stalled 90-iter v0.4.0 golden (-13176.97) AND Rung 1 FEL (-13110.85)
    assert r2a["tree_total_ll"] > fit_g["Rung1_Sitewise_FEL"]["tree_total_ll"] + 90.0
    assert abs(r3["tree_total_ll"] - fit_g["Rung3_HyphAeon_Site"]["tree_total_ll"]) < 0.05
    assert 125.0 <= r4["hobolth_stone_delta_nats"] <= 165.0
    assert r4["hobolth_stone_mean_ESS"] > 15.0

    # Gate 7 exact Rung-3 proposal collapse test: J_ij == 0 and rho_i == 1 -> delta == 0.0, ESS == M
    land_collapsed = dict(land)
    land_collapsed["w_r4_unary"] = land["w_r3"].copy()
    land_collapsed["nbrs"] = [[] for _ in range(land["L_core"])]
    hs_zero = eval_hobolth_stone_sparsej(
        land_collapsed, bundle["enc_codons"], bundle["dist_mat"], c_tree=ladder["c_r3"], n_bridges=16
    )
    assert hs_zero["status"] == "ok"
    assert abs(hs_zero["r4_hobolth_stone_delta_total_nats"]) < 1e-12
    assert abs(hs_zero["mean_ESS"] - 16.0) < 1e-12
