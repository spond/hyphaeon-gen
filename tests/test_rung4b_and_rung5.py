"""Focused regression tests for Rung 4b (conserved-contact completion pathway) and Rung 5
(ACL Empirical-Bayes, gauge-invariant multi-mutant scaling, assay observation links, and CLI/NPZ parity)."""

from pathlib import Path
import numpy as np
import pytest
import torch

from hyphaeon_gen.cli import build_parser, validate_smoke_test_results
from hyphaeon_gen.inference import extract_epistatic_pairs, load_saved_landscape, save_landscape_artifact, score_mutation_specs
from hyphaeon_gen.primitives import AA_TO_IDX
from hyphaeon_gen.rung4b import (
    apply_rung4b_pathway,
    compute_anisotropic_burial_pdb_couplings,
    compute_onesided_steric_clash_matrix,
    extract_wt_annihilating_3body_clique_tensors,
    parse_pdb_homodimer_and_directional_partner,
    score_3body_clique_ddE,
)
from hyphaeon_gen.rung5 import (
    compute_acl_effective_polymorphism,
    compute_provenance_contract,
    hierarchical_selection_balanced_bootstrap,
    summarize_depth_composition,
)


def test_rung4b_onesided_steric_and_prosthetic_pdb(tmp_path: Path):
    wt_v = AA_TO_IDX["V"]
    j_st = compute_onesided_steric_clash_matrix(wt_v, wt_v, tolerance_sd=0.35)
    assert np.allclose(j_st[wt_v, :], 0.0) and np.allclose(j_st[:, wt_v], 0.0)
    assert j_st[AA_TO_IDX["G"], AA_TO_IDX["A"]] == pytest.approx(0.0)
    assert j_st[AA_TO_IDX["W"], AA_TO_IDX["W"]] < -1.0
    assert j_st[AA_TO_IDX["W"], AA_TO_IDX["G"]] > 0.2

    lines_apo = [
        "ATOM      1  N   PHE A   1       0.000   0.000   0.000  1.00 20.00           N  ",
        "ATOM      2  CA  PHE A   1       1.458   0.000   0.000  1.00 20.00           C  ",
        "ATOM      3  C   PHE A   1       2.000   1.420   0.000  1.00 20.00           C  ",
        "ATOM      4  CB  PHE A   1       2.000  -0.750   1.200  1.00 20.00           C  ",
        "ATOM      5  N   GLU A   2       3.300   1.600   0.000  1.00 20.00           N  ",
        "ATOM      6  CA  GLU A   2       3.950   2.900   0.000  1.00 20.00           C  ",
        "ATOM      7  C   GLU A   2       5.450   2.800   0.000  1.00 20.00           C  ",
        "ATOM      8  CB  GLU A   2       3.500   3.700   1.200  1.00 20.00           C  ",
    ]
    lines_cro = lines_apo + [
        f"HETATM   {10+k:2d}  C{k}  CRO A  66       2.500   1.200   {3.5 + 0.2*k:.3f}  1.00 20.00           C  "
        for k in range(1, 7)
    ]
    p_apo, p_cro = tmp_path / "apo.pdb", tmp_path / "cro.pdb"
    p_apo.write_text("\n".join(lines_apo) + "\nEND\n")
    p_cro.write_text("\n".join(lines_cro) + "\nEND\n")
    pos_1b = np.array([1, 2], dtype=np.int64)
    wt_aa = np.array([AA_TO_IDX["F"], AA_TO_IDX["E"]], dtype=np.int64)

    r_apo = compute_anisotropic_burial_pdb_couplings(p_apo, pos_1b, wt_aa_indices=wt_aa)
    r_cro = compute_anisotropic_burial_pdb_couplings(p_cro, pos_1b, wt_aa_indices=wt_aa)
    assert np.all(r_cro["burial"] > r_apo["burial"])
    hd_cro = parse_pdb_homodimer_and_directional_partner(p_cro, pos_1b, wt_aa)
    assert float(np.linalg.norm(hd_cro["h_partner_dir"])) > 0.1
    assert extract_wt_annihilating_3body_clique_tensors(wt_aa, [0, 1], torch.device("cpu")) == {}


def test_rung5_acl_debiassing_gauge_invariance_and_observation_links():
    # Clade duplication debiasing: duplicating taxon 0 10x should not inflate ACL effective polymorphism 10x
    aas_bal = np.array([[0, 1, 0, 1]], dtype=np.int64)
    cod_bal = np.zeros_like(aas_bal)
    dm_bal = np.array([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]], dtype=np.float64)
    ep_bal = compute_acl_effective_polymorphism(aas_bal, dist_mat=dm_bal, enc_codons=cod_bal)[0]

    # Duplicate taxon 0 (zero-distance clone) -> ACL splits weight across clones!
    aas_dup = np.array([[0, 0, 0, 0, 1, 0, 1]], dtype=np.int64)
    cod_dup = np.zeros_like(aas_dup)
    dm_dup = np.ones((7, 7), dtype=np.float64)
    np.fill_diagonal(dm_dup, 0.0)
    dm_dup[:4, :4] = 1e-6
    np.fill_diagonal(dm_dup[:4, :4], 0.0)
    ep_dup = compute_acl_effective_polymorphism(aas_dup, dist_mat=dm_dup, enc_codons=cod_dup)[0]
    assert ep_dup < 1.25 * ep_bal

    # Potts gauge invariance of depth_unary_alpha + clique3 + proteolysis-floor & abundance-burial
    rng = np.random.default_rng(11)
    j01 = rng.normal(size=(20, 20)) * 0.3
    j01 = 0.5 * (j01 + j01.T)
    u_g, v_g = rng.normal(size=20), rng.normal(size=20)
    j01_gauged = j01 + u_g[:, None] + v_g[None, :]
    w_u = np.zeros((4, 20), dtype=np.float64)
    w_u[:, 0] = 3.0
    k3 = np.zeros((20, 20, 20), dtype=np.float64)
    k3[1, 1, 1] = 1.6

    def _make_land(jm, w_shift):
        wu = w_u.copy()
        wu[0] -= u_g if w_shift else 0.0
        wu[1] -= v_g if w_shift else 0.0
        return {
            "L_core": 4,
            "ref_complete_aa": np.zeros(4, dtype=np.int64),
            "w_r3": w_u.copy(),
            "w_r4_unary": wu,
            "w_esm": np.zeros((4, 20), dtype=np.float64),
            "calib": {"beta_0": 0.84},
            "enc_aas": np.zeros((4, 4), dtype=np.int64),
            "enc_codons": np.zeros((4, 4), dtype=np.int64),
            "dist_mat": np.eye(4),
            "nbrs": [[(1, jm)], [(0, jm.T)], [], []],
            "pair_map": {(0, 1): jm, (1, 0): jm.T},
            "base_pair_map": {},
            "edge_meta_map": {(0, 1): np.array([3.5, 0, 0, 0, 0, 0], dtype=np.float32)},
            "k3_map": {(0, 1, 2): k3},
        }

    r_a = score_mutation_specs(
        np.array([1, 2, 3, 4]), _make_land(j01, False), ["A1C:A2C", "A1C:A2C:A3C"],
        rung5=True, observation_link="proteolysis-floor",
    )
    r_b = score_mutation_specs(
        np.array([1, 2, 3, 4]), _make_land(j01_gauged, True), ["A1C:A2C", "A1C:A2C:A3C"],
        rung5=True, observation_link="proteolysis-floor",
    )
    assert r_a[1]["delta_E_rung5"] == pytest.approx(r_b[1]["delta_E_rung5"], abs=1e-5)
    assert "nonspecific_floor_epistasis" in r_a[0]
    assert summarize_depth_composition(r_a)[2]["n_variants"] == 1.0

    r_ab = score_mutation_specs(
        np.array([1, 2, 3, 4]), _make_land(j01, False), ["A1D", "A4D"],
        observation_link="abundance-burial",
    )
    # Site 1 (idx 0) is buried (contact 3.5); Site 4 (idx 3) is exposed (0 contacts) -> buried suffers higher damage
    assert r_ab[0]["predicted_damage_score"] > r_ab[1]["predicted_damage_score"]


def test_nan_gates_bootstrap_contracts_and_cli_flags():
    with pytest.raises(ValueError):
        compute_provenance_contract(np.zeros((2, 2), dtype=np.int64), np.eye(2), {"x": float("nan")})
    with pytest.raises(ValueError, match="n_boot"):
        hierarchical_selection_balanced_bootstrap([{"DMS_id": "d", "UniProt_ID": "U", "Selection Type": "S", "sp_all": 0.5}], n_boot=0)

    bad_ladder = {
        "rungs": {
            "Rung0_MG94_CF3x4_MultiHit": {"tree_total_ll": float("nan")},
            "Rung2a_Dispersed_K4_ESM2": {"fit_status": "converged", "tree_total_ll": -13013.24},
            "Rung3_HyphAeon_Site": {"tree_total_ll": -12374.29},
            "Rung4_HyphAeon_SparseJ": {"tree_total_ll": None, "n_active_undir_edges": 807, "hobolth_stone_status": "ok", "hobolth_stone_delta_nats": 145.0, "hobolth_stone_mean_ESS": 17.0},
        }
    }
    with pytest.raises(RuntimeError, match="Smoke gate failed"):
        validate_smoke_test_results(0.0, bad_ladder, [{"codon_i_1based": 196, "codon_j_1based": 204, "J_frobenius": 2.28937}], (243, 64), (243, 64), {"mean_site_jsd": 0.05}, [{"delta_E_rung4_sparsej": -12.1016, "epistatic_ddE_rung4": 0.19317}])

    p = build_parser()
    ns_a = p.parse_args(["analyze", "--fasta", "x.fa", "--out-dir", "o", "--rung4b", "--pdb", "s.pdb"])
    assert ns_a.rung4b is True and ns_a.pdb == "s.pdb"
    ns_v = p.parse_args(["score-variants", "--landscape", "l.npz", "--mutations", "A1C", "--rung5", "--observation-link", "abundance-burial"])
    assert ns_v.rung5 is True and ns_v.observation_link == "abundance-burial"


def test_rung4b_ramachandran_3d_plddt_gate_and_hoeffding_orthogonality(tmp_path: Path):
    from hyphaeon_gen.rung4b import (
        compute_pdb_backbone_ramachandran_and_crowding_potentials,
        hoeffding_decompose_coupling,
        project_stagewise_frob_residual,
    )

    rng = np.random.default_rng(7)
    jm = rng.normal(size=(20, 20))
    qu, qv = rng.dirichlet(np.ones(20)), rng.dirichlet(np.ones(20))
    p1, jp = hoeffding_decompose_coupling(jm, qu, qv)
    assert np.allclose(p1 + jp, jm, atol=1e-12)
    assert np.allclose(jp @ qv, 0.0, atol=1e-12) and np.allclose(qu @ jp, 0.0, atol=1e-12)
    j_prev = np.eye(20)
    assert float(np.sum(project_stagewise_frob_residual(0.5 * j_prev, j_prev) * j_prev)) == pytest.approx(0.0, abs=1e-12)

    # 3-residue turn with left-handed phi > +40 deg at GLY2
    base_atoms = [
        ("N  ", "ALA", 1, -1.458, 0.000, 0.000, "N"),
        ("CA ", "ALA", 1,  0.000, 0.000, 0.000, "C"),
        ("C  ", "ALA", 1,  0.550, 1.420, 0.000, "C"),
        ("O  ", "ALA", 1, -0.150, 2.420, 0.000, "O"),
        ("N  ", "GLY", 2,  1.880, 1.500, 0.000, "N"),
        ("CA ", "GLY", 2,  2.600, 2.770, 0.000, "C"),
        ("C  ", "GLY", 2,  2.200, 3.580, 1.230, "C"),
        ("O  ", "GLY", 2,  1.500, 3.100, 2.120, "O"),
        ("N  ", "ALA", 3,  2.650, 4.830, 1.250, "N"),
        ("CA ", "ALA", 3,  2.350, 5.750, 2.340, "C"),
        ("C  ", "ALA", 3,  3.500, 6.700, 2.600, "C"),
    ]
    def _write_pdb(path: Path, hdr: str, bfac_gly: float, bfac_flank: float):
        lns = [hdr] if hdr else []
        for idx_a, (an, rn, rs, x, y, z, el) in enumerate(base_atoms, 1):
            bf = bfac_gly if rs == 2 else bfac_flank
            lns.append(f"ATOM  {idx_a:5d}  {an:3s} {rn:3s} A{rs:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00{bf:6.2f}           {el:>2s}")
        path.write_text("\n".join(lns) + "\nEND\n")

    wt3 = np.array([AA_TO_IDX["A"], AA_TO_IDX["G"], AA_TO_IDX["A"]])
    pos3 = np.array([1, 2, 3])
    # 1. Crystal B-factor = 18.0 (well-ordered) -> Gly strongly favored over Val/Pro
    p_xray = tmp_path / "xray.pdb"
    _write_pdb(p_xray, "TITLE     CRYSTAL STRUCTURE", 18.0, 18.0)
    h_x = compute_pdb_backbone_ramachandran_and_crowding_potentials(p_xray, pos3, wt3)
    assert h_x[1, AA_TO_IDX["G"]] > h_x[1, AA_TO_IDX["V"]] + 2.0

    # 2. AlphaFold low-confidence disordered loop (pLDDT = 45.0 < 70.0) -> gated to exact 0.0!
    p_af_low = tmp_path / "af_low.pdb"
    _write_pdb(p_af_low, "REMARK   1 ALPHAFOLD PLDDT IN BFACTOR", 45.0, 92.0)
    h_af_low = compute_pdb_backbone_ramachandran_and_crowding_potentials(p_af_low, pos3, wt3)
    assert np.allclose(h_af_low[1], 0.0)

    # 3. ESMFold 0..1 scaled high-confidence (pLDDT = 0.88 >= 0.70) -> active!
    p_esm_hi = tmp_path / "esm_hi.pdb"
    _write_pdb(p_esm_hi, "REMARK   1 ESMFOLD PREDICTED STRUCTURE", 0.88, 0.91)
    h_esm_hi = compute_pdb_backbone_ramachandran_and_crowding_potentials(p_esm_hi, pos3, wt3)
    assert h_esm_hi[1, AA_TO_IDX["G"]] > h_esm_hi[1, AA_TO_IDX["V"]] + 2.0

