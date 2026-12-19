"""Regression tests for K=4 cache identity/paths and landscape.npz round-trip integrity (P06, P07)."""

from pathlib import Path
import numpy as np
import pytest

from hyphaeon_gen import (
    build_site_table,
    evaluate_alignment_ladder,
    export_hyphy3_landscape_json,
    extract_epistatic_pairs,
    extract_k4_esm2_and_graph,
    infer_sparsej_landscape,
    load_hyphaeon_gen,
    load_saved_landscape,
    prepare_alignment_bundle,
    save_landscape_artifact,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_b01_b18_b15_cache_rejects_stale_or_inert_and_normalizes_extension(tmp_path: Path):
    """B01/B18/B15: Inert or mismatched cache must raise ValueError; extensionless path hits cleanly."""
    inert = tmp_path / "stale_cache.npz"
    np.savez(inert, arbitrary_marker=np.array(42))

    ex_tpk1 = REPO_ROOT / "examples" / "tpk1"
    models = load_hyphaeon_gen(device="cpu")
    bundle = prepare_alignment_bundle(
        str(ex_tpk1 / "tpk1_64mammals.fasta"),
        tree_path=str(ex_tpk1 / "tpk1_64mammals.nwk"),
        gene_id="TPK1",
    )

    with pytest.raises(ValueError, match="cache"):
        extract_k4_esm2_and_graph(
            "TPK1",
            bundle["enc_codons"],
            bundle["enc_aas"],
            bundle["dist_mat"],
            models["r3_model"],
            models["device"],
            cache_path=inert,
        )

    # Verified bundled TPK1 cache succeeds and includes uniform keys (medoid_idx, medoid_weights)
    k4 = extract_k4_esm2_and_graph(
        "TPK1",
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=ex_tpk1 / "tpk1_k4_esm2_cache.npz",
    )
    expected_keys = {
        "f_esm",
        "sigma_esm",
        "medoid_idx",
        "medoid_weights",
        "edge_src",
        "edge_dst",
        "edge_rev",
        "edge_feat",
    }
    assert expected_keys.issubset(k4.keys())

    # Bundled TPK1 cache passed with perturbed input alignment (same shape!) must fail closed
    perturbed_cod = bundle["enc_codons"].copy()
    perturbed_cod[0, 0] = (perturbed_cod[0, 0] + 1) % 61
    with pytest.raises(ValueError, match="mismatch|legacy|belong"):
        extract_k4_esm2_and_graph(
            "TPK1",
            perturbed_cod,
            bundle["enc_aas"],
            bundle["dist_mat"],
            models["r3_model"],
            models["device"],
            cache_path=ex_tpk1 / "tpk1_k4_esm2_cache.npz",
        )

    # B18: Saving a v2 cache via extensionless path normalizes to .npz and reloads identically
    no_ext = tmp_path / "custom_k4_cache"
    from hyphaeon_gen.esm2_priors import save_verified_k4_cache, normalize_npz_path

    norm_p = normalize_npz_path(no_ext)
    assert norm_p.suffix == ".npz"
    save_verified_k4_cache(
        no_ext,
        k4,
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
    )
    assert norm_p.exists()
    reloaded = extract_k4_esm2_and_graph(
        "TPK1",
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=no_ext,  # extensionless read hits norm_p!
    )
    assert np.array_equal(reloaded["f_esm"], k4["f_esm"])

    # Changing graph option (k_long=8 vs 16) on v2 cache must fail closed unless overwrite_cache=True
    with pytest.raises(ValueError, match="mismatch"):
        extract_k4_esm2_and_graph(
            "TPK1",
            bundle["enc_codons"],
            bundle["enc_aas"],
            bundle["dist_mat"],
            models["r3_model"],
            models["device"],
            cache_path=no_ext,
            k_long=8,
        )


def test_b16_load_saved_landscape_rejects_mismatched_or_corrupt_arrays(tmp_path: Path):
    """B16: Mismatched j_src/j_dst/j_mats lengths, out-of-range indices, or NaNs must fail closed."""
    bad = tmp_path / "bad_landscape.npz"
    L, N = 3, 4
    base = dict(
        taxa=np.array(["a", "b", "c", "d"]),
        newick=np.array("((a:0.1,b:0.1):0.1,(c:0.1,d:0.1):0.1);"),
        enc_codons=np.zeros((L, N), dtype=np.int16),
        enc_aas=np.zeros((L, N), dtype=np.int16),
        orig_codon_pos_1based=np.array([1, 2, 3], dtype=np.int32),
        dist_mat=np.ones((N, N), dtype=np.float32) - np.eye(N, dtype=np.float32),
        pi_cf=np.full(61, 1.0 / 61.0, dtype=np.float64),
        Q_syn=np.zeros((61, 61), dtype=np.float64),
        Q_nsyn=np.zeros((61, 61), dtype=np.float64),
        w_r3=np.zeros((L, 20), dtype=np.float64),
        rho_i=np.ones(L, dtype=np.float64),
        w_r4_unary=np.zeros((L, 20), dtype=np.float64),
        alpha_r3=np.ones(L, dtype=np.float64),
        omega_r3=np.ones(L, dtype=np.float64),
        pi_site=np.full((L, 20), 0.05, dtype=np.float64),
        ref_complete_aa=np.zeros(L, dtype=np.int16),
        c_r3=np.array(1.0),
        c_r4=np.array(1.0),
    )

    for n_mats in (1, 3):  # j_src/j_dst have length 2!
        np.savez(
            bad,
            **base,
            j_src=np.array([0, 1], dtype=np.int32),
            j_dst=np.array([1, 2], dtype=np.int32),
            j_mats=np.zeros((n_mats, 20, 20), dtype=np.float32),
        )
        with pytest.raises(ValueError, match="length|shape|edge"):
            load_saved_landscape(str(bad))


def test_b12_b15_d10_g08_full_artifact_roundtrip_and_nondefault_m_max(tmp_path: Path):
    """B12/B15/D10/G08: Non-default m_max survives reload; reloaded v2 archive regenerates tables & JSON."""
    ex_tpk1 = REPO_ROOT / "examples" / "tpk1"
    models = load_hyphaeon_gen(device="cpu")
    models["m_max"] = 9.25  # non-default sentinel!
    bundle = prepare_alignment_bundle(
        str(ex_tpk1 / "tpk1_64mammals.fasta"),
        tree_path=str(ex_tpk1 / "tpk1_64mammals.nwk"),
        gene_id="TPK1_rt",
    )
    k4 = extract_k4_esm2_and_graph(
        "TPK1_rt",
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=ex_tpk1 / "tpk1_k4_esm2_cache.npz",
    )
    land = infer_sparsej_landscape(bundle, k4, models)
    ladder = evaluate_alignment_ladder(bundle, land, models, run_fel=False, n_bridges=0)
    sites = build_site_table(bundle, land, ladder)
    pairs = extract_epistatic_pairs(bundle, land)

    # B15 & D10: 'rank' is first key, and idx_sep_compact + coevo_z_is_clipped exist
    assert list(pairs[0].keys())[0] == "rank"
    assert "idx_sep_compact" in pairs[0]
    assert "coevo_z_is_clipped" in pairs[0]

    out_dir = tmp_path / "run_rt"
    save_landscape_artifact(out_dir, bundle, k4, land, ladder, sites, pairs, models=models)
    b2, l2, c_r3_2, c_r4_2 = load_saved_landscape(str(out_dir / "landscape.npz"))

    assert l2["m_max"] == pytest.approx(9.25)
    pairs2 = extract_epistatic_pairs(b2, l2)
    assert len(pairs2) == len(pairs)
    assert pairs2[0]["codon_i_1based"] == pairs[0]["codon_i_1based"]

    json_p = tmp_path / "reexported.hyphy3.json"
    export_hyphy3_landscape_json(json_p, b2, l2, {"calib": l2["calib"], "m_max": l2["m_max"]}, c_r3=c_r3_2, c_r4=c_r4_2)
    assert json_p.exists()


def test_cr10e_exclude_taxon_medoids_fingerprint_and_cli():
    """CR10e: --exclude-taxon strictly excludes focal taxa from K=4 medoids and salts cache fingerprints cleanly."""
    from hyphaeon_gen.cli import build_parser
    from hyphaeon_gen.esm2_priors import compute_k4_cache_fingerprint
    from hyphaeon_gen.primitives import select_k_dispersed_medoids

    ex_tpk1 = REPO_ROOT / "examples" / "tpk1"
    models = load_hyphaeon_gen(device="cpu")
    bundle = prepare_alignment_bundle(
        str(ex_tpk1 / "tpk1_64mammals.fasta"),
        tree_path=str(ex_tpk1 / "tpk1_64mammals.nwk"),
        gene_id="TPK1_excl",
    )
    cod, aas, dmat = bundle["enc_codons"], bundle["enc_aas"], bundle["dist_mat"]
    base_meds = select_k_dispersed_medoids(dmat, cod, k=4)
    assert len(base_meds) == 4 and 0 not in base_meds  # hg38 already excluded on TPK1

    excl_target = base_meds[0]
    meds_excl = select_k_dispersed_medoids(dmat, cod, k=4, exclude_indices=[excl_target])
    assert len(meds_excl) == 4 and excl_target not in meds_excl

    fp_none = compute_k4_cache_fingerprint(cod, aas, dmat, models["r3_model"])
    fp_empty = compute_k4_cache_fingerprint(cod, aas, dmat, models["r3_model"], exclude_indices=[])
    fp_excl = compute_k4_cache_fingerprint(cod, aas, dmat, models["r3_model"], exclude_indices=[excl_target])
    assert fp_none == fp_empty
    assert fp_excl != fp_none

    parsed = build_parser().parse_args(
        ["analyze", "--fasta", "in.fa", "--out-dir", "out", "--exclude-taxon", "hg38", "--exclude-taxon", "panTro6"]
    )
    assert parsed.exclude_taxon == ["hg38", "panTro6"]
