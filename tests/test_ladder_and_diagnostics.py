"""Regression tests for Report v2, bridge status handling, zero-length conflicts, and parsimony (P02, P09, P10)."""

from itertools import permutations
from pathlib import Path
import numpy as np
import pytest

from hyphaeon_gen import (
    evaluate_alignment_ladder,
    extract_epistatic_pairs,
    extract_k4_esm2_and_graph,
    infer_sparsej_landscape,
    load_hyphaeon_gen,
    prepare_alignment_bundle,
    simulate_coupled_tree,
)
from hyphaeon_gen.inference import (
    _fitch_branch_substitutions,
    eval_hobolth_stone_sparsej,
    eval_single_q_felsenstein_f64,
    parse_newick,
)
from hyphaeon_gen.primitives import build_leaf_liks, build_multihit_qmut, compute_empirical_cf3x4
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_s10_polytomy_fitch_parsimony_is_child_order_invariant():
    """S10: On a 4-child star with states [1, 1, 1, 0], all 24 child permutations must return 1 mutation."""
    enc_aas = np.array([[1, 1, 1, 0]], dtype=np.int64)
    taxa = ["a", "b", "c", "d"]
    for perm in permutations(taxa):
        star = parse_newick("(" + ",".join(f"{t}:0.1" for t in perm) + ");")
        mut_mask, _ = _fitch_branch_substitutions(star, taxa, enc_aas)
        assert int(mut_mask.sum()) == 1, f"Failed for child order {perm}: got {int(mut_mask.sum())}"


def test_b02_s01_s04_s06_ladder_report_v2_and_bridge_statuses():
    """B02/S01/S04/S06: Rung 4 tree_total_ll/AIC/BIC are None; n_bridges=0 and zero-obs report honest status."""
    ex_tpk1 = REPO_ROOT / "examples" / "tpk1"
    models = load_hyphaeon_gen(device="cpu")
    bundle = prepare_alignment_bundle(
        str(ex_tpk1 / "tpk1_64mammals.fasta"),
        tree_path=str(ex_tpk1 / "tpk1_64mammals.nwk"),
        gene_id="TPK1",
    )
    k4 = extract_k4_esm2_and_graph(
        "TPK1",
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=ex_tpk1 / "tpk1_k4_esm2_cache.npz",
    )
    land = infer_sparsej_landscape(bundle, k4, models)

    # Negative n_bridges rejected
    with pytest.raises(ValueError, match="n_bridges"):
        eval_hobolth_stone_sparsej(land, bundle["enc_codons"], bundle["dist_mat"], c_tree=2.0, n_bridges=-1)

    # B02: n_bridges == 0 succeeds with status == 'not_requested' (no math.log(0) crash)
    ladder0 = evaluate_alignment_ladder(bundle, land, models, run_fel=False, n_bridges=0)
    assert ladder0["schema"] == "hyphaeon_gen_summary_v2"
    r4_0 = ladder0["rungs"]["Rung4_HyphAeon_SparseJ"]
    assert r4_0["tree_total_ll"] is None
    assert r4_0["tree_ll_per_codon"] is None
    assert r4_0["aic"] is None
    assert r4_0["bic"] is None
    assert r4_0["tree_likelihood_status"] == "unsupported"
    assert r4_0["hobolth_stone_status"] == "not_requested"
    assert r4_0["hobolth_stone_delta_nats"] is None
    assert r4_0["hobolth_stone_mean_ESS"] is None
    # S04: Scales explicitly separated by role
    assert "c_tree_bridge_eval" in r4_0
    assert "c_tree_medoid_proxy" in r4_0
    assert r4_0["c_tree_bridge_eval"] != r4_0["c_tree_medoid_proxy"]

    # S06: Zero distance matrix (zero selectable pairs) -> status == 'no_observations', NOT ESS == n_bridges!
    zero_d = np.zeros_like(bundle["dist_mat"])
    hs_empty = eval_hobolth_stone_sparsej(land, bundle["enc_codons"], zero_d, c_tree=2.0, n_bridges=16)
    assert hs_empty["status"] == "no_observations"
    assert hs_empty["mean_ESS"] is None
    assert hs_empty["r4_hobolth_stone_delta_total_nats"] is None


def test_s08_zero_length_branch_conflict_is_not_masked_as_finite_likelihood():
    """S08: Different observed codons across zero-length branches have joint probability 0 (-inf logL)."""
    cod_conflict = np.array([[0, 1, 0, 0]], dtype=np.int64)  # taxa 0 and 1 differ!
    cod_agree = np.array([[0, 0, 0, 0]], dtype=np.int64)
    pi_pos, pi_cf, _ = compute_empirical_cf3x4(cod_agree)
    _, Q_syn, Q_nsyn, _ = build_multihit_qmut(pi_pos, pi_cf, kappa=4.0)

    root = parse_newick("((a:0.0,b:0.0):0.1,(c:0.1,d:0.1):0.1);", require_branch_lengths=True)
    from hyphaeon_gen.inference import compile_tree_node_to_level_tree

    tspec = compile_tree_node_to_level_tree(root, ["a", "b", "c", "d"])
    leaf_conflict = build_leaf_liks(torch.from_numpy(cod_conflict), [np.ones(4, dtype=bool)], torch.float64, torch.device("cpu"))[0].numpy()
    leaf_agree = build_leaf_liks(torch.from_numpy(cod_agree), [np.ones(4, dtype=bool)], torch.float64, torch.device("cpu"))[0].numpy()

    ll_conflict = eval_single_q_felsenstein_f64(Q_syn, Q_nsyn, pi_cf, 0.2, 1.0, leaf_conflict, tspec)
    ll_agree = eval_single_q_felsenstein_f64(Q_syn, Q_nsyn, pi_cf, 0.2, 1.0, leaf_agree, tspec)
    assert ll_conflict == -float("inf")
    assert np.isfinite(ll_agree)

    # Also verify felsenstein_tree_lls_torch returns -inf on zero-length conflict and finite on agreement
    from hyphaeon_gen.primitives import CODON_TO_AA_NP, felsenstein_tree_lls_torch

    w_aa = torch.ones((1, 20), dtype=torch.float64) / 20.0
    alpha_t = torch.ones(1, dtype=torch.float64)
    omega_t = torch.full((1,), 0.2, dtype=torch.float64)
    c2a = torch.tensor(CODON_TO_AA_NP, dtype=torch.long)
    ll_t_conf = felsenstein_tree_lls_torch(
        torch.from_numpy(Q_syn),
        torch.from_numpy(Q_nsyn),
        torch.from_numpy(pi_cf),
        w_aa,
        alpha_t,
        omega_t,
        c2a,
        build_leaf_liks(torch.from_numpy(cod_conflict), [np.ones(4, dtype=bool)], torch.float64, torch.device("cpu")),
        1.0,
        tspec,
    )
    ll_t_ok = felsenstein_tree_lls_torch(
        torch.from_numpy(Q_syn),
        torch.from_numpy(Q_nsyn),
        torch.from_numpy(pi_cf),
        w_aa,
        alpha_t,
        omega_t,
        c2a,
        build_leaf_liks(torch.from_numpy(cod_agree), [np.ones(4, dtype=bool)], torch.float64, torch.device("cpu")),
        1.0,
        tspec,
    )
    assert float(ll_t_conf[0, 0].item()) == -float("inf")
    assert np.isfinite(float(ll_t_ok[0, 0].item()))

    # Verify backward autograd through felsenstein_tree_lls_torch on a tree containing zero-length branches
    w_req = (torch.ones((1, 20), dtype=torch.float64) / 20.0).requires_grad_(True)
    alpha_req = torch.tensor([0.85], dtype=torch.float64, requires_grad=True)
    omega_req = torch.tensor([0.35], dtype=torch.float64, requires_grad=True)
    leaf_ok_t = build_leaf_liks(torch.from_numpy(cod_agree), [np.ones(4, dtype=bool)], torch.float64, torch.device("cpu"))
    assert torch.autograd.gradcheck(
        lambda w_in, a_in, o_in: felsenstein_tree_lls_torch(
            torch.from_numpy(Q_syn),
            torch.from_numpy(Q_nsyn),
            torch.from_numpy(pi_cf),
            torch.softmax(w_in, dim=-1),
            a_in,
            o_in,
            c2a,
            leaf_ok_t,
            1.0,
            tspec,
        ).sum(),
        (w_req, alpha_req, omega_req),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_s11_s12_s14_pair_fisher_root_surrogate_and_sparse_jsd():
    """S11/S12/S14: Sparse observed alignment (<4 obs/site) reports mean_site_jsd=None, not 0.0."""
    ex_tpk1 = REPO_ROOT / "examples" / "tpk1"
    models = load_hyphaeon_gen(device="cpu")
    bundle = prepare_alignment_bundle(
        str(ex_tpk1 / "tpk1_64mammals.fasta"),
        tree_path=str(ex_tpk1 / "tpk1_64mammals.nwk"),
        gene_id="TPK1",
    )
    k4 = extract_k4_esm2_and_graph(
        "TPK1",
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=ex_tpk1 / "tpk1_k4_esm2_cache.npz",
    )
    land = infer_sparsej_landscape(bundle, k4, models)
    pairs = extract_epistatic_pairs(bundle, land)
    assert "same_branch_fisher_p_unadjusted" in pairs[0]
    assert "n_parent_child_only_co_mut" in pairs[0]

    # Mask observations so <4 taxa observed at every site -> JSD must be None ('no_observations'), not 0.0!
    sparse_obs = np.full_like(bundle["enc_codons"], 64)
    sparse_obs[:, :2] = bundle["enc_codons"][:, :2]
    _, stats = simulate_coupled_tree(
        bundle["tree_root"], bundle["taxa"], sparse_obs, land, c_scale=2.0, seed=7
    )
    assert stats["jsd_status"] == "no_observations"
    assert stats["mean_site_jsd"] is None
    assert stats["root_sampling_regime"] == "rung3_felsenstein_root_reweighted_by_root_potts_surrogate"
