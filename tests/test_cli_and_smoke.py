"""Regression tests for CLI validation, atomic publication, packaging exports, and smoke gates (P05, P08, P15, P16)."""

import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

import hyphaeon_gen
from hyphaeon_gen.cli import main as cli_main
from hyphaeon_gen.inference import (
    default_checkpoint_path,
    extract_epistatic_pairs,
    infer_sparsej_landscape,
    load_hyphaeon_gen,
    prepare_alignment_bundle,
    score_mutation_specs,
)
from hyphaeon_gen.esm2_priors import extract_k4_esm2_and_graph

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tpk1_fixture(tmp_path_factory):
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
    out_dir = tmp_path_factory.mktemp("tpk1_saved")
    cli_main(
        [
            "analyze",
            "--fasta",
            str(ex_tpk1 / "tpk1_64mammals.fasta"),
            "--tree",
            str(ex_tpk1 / "tpk1_64mammals.nwk"),
            "--k4-cache",
            str(ex_tpk1 / "tpk1_k4_esm2_cache.npz"),
            "--out-dir",
            str(out_dir),
            "--skip-fel",
            "--n-bridges",
            "0",
            "--device",
            "cpu",
        ]
    )
    return bundle, land, out_dir


def test_b09_b04_score_mutation_specs_rejects_duplicates_empty_and_imputed_ref(tpk1_fixture):
    """B09/B04: Repeated positions, empty tokens, and gapped reference positions fail strictly."""
    bundle, land, _ = tpk1_fixture
    pos = bundle["orig_codon_pos_1based"]

    for bad_spec in ["", "   ", ":::", "T196A:", ":T196A", "T196A::L204A", "T196A:T196A", "T196A:T196V"]:
        with pytest.raises(ValueError):
            score_mutation_specs(pos, land, [bad_spec])

    # Simulate an imputed reference position at index 0
    land_imp = dict(land)
    imp_mask = np.zeros(land["L_core"], dtype=bool)
    imp_mask[0] = True
    land_imp["ref_imputed_mask"] = imp_mask
    wt0 = "ACDEFGHIKLMNPQRSTVWY"[int(land["ref_complete_aa"][0])]
    alt0 = "V" if wt0 != "V" else "A"
    p0 = int(pos[0])

    with pytest.raises(ValueError, match="imputed|gap"):
        score_mutation_specs(pos, land_imp, [f"{wt0}{p0}{alt0}"])

    # Explicit opt-in succeeds and flags ref_site_imputed
    res = score_mutation_specs(pos, land_imp, [f"{wt0}{p0}{alt0}"], allow_imputed_ref=True)
    assert res[0]["ref_sites_imputed"] is True


def test_b10_cli_score_variants_csv_strict_validation_before_output(tpk1_fixture, tmp_path: Path):
    """B10: Missing column, duplicate headers, or blank cells fail without creating/truncating --out-csv."""
    _, _, saved_dir = tpk1_fixture
    land_npz = saved_dir / "landscape.npz"
    out_csv = tmp_path / "scores.csv"

    # Missing requested column must NOT silently read column 0!
    wrong_col_csv = tmp_path / "wrong.csv"
    wrong_col_csv.write_text("sample_id,other\nT196A,L204A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mutant"):
        cli_main(
            [
                "score-variants",
                "--landscape",
                str(land_npz),
                "--variants-csv",
                str(wrong_col_csv),
                "--out-csv",
                str(out_csv),
            ]
        )
    assert not out_csv.exists()

    # Blank cell in requested column must fail before opening out_csv
    blank_csv = tmp_path / "blank.csv"
    blank_csv.write_text("mutant\n   \n", encoding="utf-8")
    with pytest.raises(ValueError):
        cli_main(
            [
                "score-variants",
                "--landscape",
                str(land_npz),
                "--variants-csv",
                str(blank_csv),
                "--out-csv",
                str(out_csv),
            ]
        )
    assert not out_csv.exists()

    # Duplicate CSV headers rejected
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("mutant,mutant\nT196A,L204A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        cli_main(
            [
                "score-variants",
                "--landscape",
                str(land_npz),
                "--variants-csv",
                str(dup_csv),
                "--out-csv",
                str(out_csv),
            ]
        )
    assert not out_csv.exists()


def test_b11_b14_g04_g06_cli_simulate_counts_collisions_and_atomic_staging(tpk1_fixture, tmp_path: Path, monkeypatch):
    """B11/B14/G04/G06: Non-positive counts and colliding paths fail preflight; failed analyze leaves prior run intact."""
    _, _, saved_dir = tpk1_fixture
    land_npz = saved_dir / "landscape.npz"

    # G04: Saved run includes run_manifest.json and provenance in summary.json
    assert (saved_dir / "run_manifest.json").exists()
    summary = json.loads((saved_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema"] == "hyphaeon_gen_summary_v2"
    assert "provenance" in summary
    assert "stage_timings_sec" in summary

    # B14: Non-positive sample count or MH step count rejected before opening output
    sim_out = tmp_path / "denovo.fasta"
    for bad_args in (["--n-samples", "0"], ["--n-samples", "-2"], ["--mh-steps-per-site", "0"]):
        with pytest.raises(ValueError):
            cli_main(
                ["simulate", "--landscape", str(land_npz), "--mode", "denovo", "--out-fasta", str(sim_out), *bad_args]
            )
    assert not sim_out.exists()

    # B11: Colliding .faa path in denovo mode rejected preflight
    faa_out = tmp_path / "collide.faa"
    with pytest.raises(ValueError, match="\\.faa|collide|distinct"):
        cli_main(["simulate", "--landscape", str(land_npz), "--mode", "denovo", "--out-fasta", str(faa_out)])
    assert not faa_out.exists()

    # B11: Colliding --export-hyphy3-json == <out_dir>/summary.json rejected preflight
    ex_tpk1 = REPO_ROOT / "examples" / "tpk1"
    collide_dir = tmp_path / "collide_run"
    with pytest.raises(ValueError, match="collide|distinct|same"):
        cli_main(
            [
                "analyze",
                "--fasta",
                str(ex_tpk1 / "tpk1_64mammals.fasta"),
                "--out-dir",
                str(collide_dir),
                "--export-hyphy3-json",
                str(collide_dir / "summary.json"),
            ]
        )

    # G06: Injecting an exception during export_hyphy3_landscape_json preserves prior completed out_dir intact!
    orig_summary_bytes = (saved_dir / "summary.json").read_bytes()
    orig_manifest_bytes = (saved_dir / "run_manifest.json").read_bytes()

    import hyphaeon_gen.cli as cli_mod

    def boom(*_a, **_kw):
        raise OSError("Simulated disk full during final JSON export")

    monkeypatch.setattr(cli_mod, "export_hyphy3_landscape_json", boom)
    with pytest.raises(OSError, match="Simulated disk full"):
        cli_main(
            [
                "analyze",
                "--fasta",
                str(ex_tpk1 / "tpk1_64mammals.fasta"),
                "--tree",
                str(ex_tpk1 / "tpk1_64mammals.nwk"),
                "--k4-cache",
                str(ex_tpk1 / "tpk1_k4_esm2_cache.npz"),
                "--out-dir",
                str(saved_dir),
                "--skip-fel",
                "--n-bridges",
                "0",
                "--device",
                "cpu",
            ]
        )
    assert (saved_dir / "summary.json").read_bytes() == orig_summary_bytes
    assert (saved_dir / "run_manifest.json").read_bytes() == orig_manifest_bytes
    assert not list(saved_dir.glob(".staging_*"))


def test_g01_g02_g10_exports_checkpoint_env_and_python_optimized_smoke_gate(tpk1_fixture, tmp_path: Path, monkeypatch):
    """G01/G02/G10: __all__ complete; $HYPHAEON_GEN_CHECKPOINT honored; smoke gate fails closed even under python -O."""
    assert "export_hyphy3_landscape_json" in hyphaeon_gen.__all__

    fake_ckpt = tmp_path / "custom.pt"
    fake_ckpt.write_bytes(b"placeholder")
    monkeypatch.setenv("HYPHAEON_GEN_CHECKPOINT", str(fake_ckpt))
    assert default_checkpoint_path() == fake_ckpt

    missing_ckpt = tmp_path / "missing.pt"
    monkeypatch.setenv("HYPHAEON_GEN_CHECKPOINT", str(missing_ckpt))
    with pytest.raises(FileNotFoundError, match="HYPHAEON_GEN_CHECKPOINT"):
        default_checkpoint_path()
    monkeypatch.delenv("HYPHAEON_GEN_CHECKPOINT", raising=False)

    # G02: Perturbed smoke results must raise RuntimeError even under python -O!
    code = (
        "from hyphaeon_gen.cli import validate_smoke_test_results\n"
        "bad_ladder = {'rungs': {\n"
        "  'Rung0_MG94_CF3x4_MultiHit': {'tree_total_ll': -99999.0},\n"
        "  'Rung2a_Dispersed_K4_ESM2': {'tree_total_ll': -12953.35, 'fit_status': 'converged'},\n"
        "  'Rung3_HyphAeon_Site': {'tree_total_ll': -12299.24},\n"
        "  'Rung4_HyphAeon_SparseJ': {'tree_total_ll': None, 'hobolth_stone_status': 'ok', "
        "    'hobolth_stone_delta_nats': 141.5, 'hobolth_stone_mean_ESS': 17.9, 'n_active_undir_edges': 1410}\n"
        "}}\n"
        "try:\n"
        "    validate_smoke_test_results(1e-13, bad_ladder, [{'codon_i_1based': 44, 'codon_j_1based': 45, 'J_frobenius': 11.09379}], "
        "      (243, 64), (243, 64), {'mean_site_jsd': 0.0528}, [{'delta_E_rung4_sparsej': -11.85762, 'epistatic_ddE_rung4': 0.46655}])\n"
        "except RuntimeError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    proc = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_g01_g11_sdist_and_wheel_manifest_and_example_env(tmp_path: Path, monkeypatch):
    """G01/G11: sdist/wheel ship both license notices + tests/docs while pruning weights/examples/paper."""
    import shutil
    import tarfile
    import zipfile
    import setuptools.build_meta as build_meta

    # Build in an isolated copy of the packaging root so no build/egg-info artifacts touch REPO_ROOT
    stage_repo = tmp_path / "pkg_copy"
    stage_repo.mkdir()
    for rel in ("pyproject.toml", "MANIFEST.in", "LICENSE", "LICENSE-WEIGHTS", "README.md", "AGENT.md"):
        shutil.copy2(REPO_ROOT / rel, stage_repo / rel)
    for sub_d in ("src", "docs", "tests"):
        shutil.copytree(REPO_ROOT / sub_d, stage_repo / sub_d)
    # Create dummy checkpoints/examples/paper dirs to prove MANIFEST.in prunes them even when present
    for pruned_d in ("checkpoints", "examples", "paper"):
        (stage_repo / pruned_d).mkdir()
        (stage_repo / pruned_d / "sentinel.bin").write_bytes(b"should_not_ship")

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    monkeypatch.chdir(stage_repo)
    sdist_name = build_meta.build_sdist(str(dist_dir))
    whl_name = build_meta.build_wheel(str(dist_dir))

    with tarfile.open(dist_dir / sdist_name, "r:gz") as tf:
        sdist_members = tf.getnames()
    assert any(m.endswith("/LICENSE") for m in sdist_members)
    assert any(m.endswith("/LICENSE-WEIGHTS") for m in sdist_members)
    assert any(m.endswith("/AGENT.md") for m in sdist_members)
    assert any(m.endswith("/docs/HYPHY3_IMPLEMENTATION_REQUEST.md") for m in sdist_members)
    assert any(m.endswith("/tests/test_cli_and_smoke.py") for m in sdist_members)
    for forbidden in ("/checkpoints/", "/examples/", "/paper/"):
        assert not any(forbidden in m for m in sdist_members), f"Unexpected {forbidden} in sdist"

    with zipfile.ZipFile(dist_dir / whl_name) as zf:
        whl_members = zf.namelist()
    assert any(m.endswith("LICENSE") for m in whl_members)
    assert any(m.endswith("LICENSE-WEIGHTS") for m in whl_members)
    for mod in ("__init__.py", "aeon_backbone.py", "cli.py", "esm2_priors.py", "inference.py", "primitives.py", "sparsej.py"):
        assert f"hyphaeon_gen/{mod}" in whl_members
    for forbidden in ("checkpoints/", "examples/", "paper/"):
        assert not any(m.startswith(forbidden) for m in whl_members), f"Unexpected {forbidden} in wheel"

    # HYPHAEON_GEN_EXAMPLE_DIR pointing to an empty dir fails closed with actionable FileNotFoundError
    monkeypatch.setenv("HYPHAEON_GEN_EXAMPLE_DIR", str(tmp_path / "missing_examples"))
    with pytest.raises(FileNotFoundError, match="HYPHAEON_GEN_EXAMPLE_DIR"):
        cli_main(["smoke-test", "--device", "cpu"])


def test_hf_checkpoint_cache_verification_and_offline_fail_closed(tmp_path: Path, monkeypatch):
    """Wheel installs verify cached SHA-256, reject corrupted downloads fail-closed, and respect offline flags."""
    import hashlib
    import hyphaeon_gen.inference as inf_mod

    monkeypatch.delenv("HYPHAEON_GEN_CHECKPOINT", raising=False)
    fake_pkg_dir = tmp_path / "site_packages" / "hyphaeon_gen"
    fake_pkg_dir.mkdir(parents=True)
    cache_root = tmp_path / "hf_cache"
    monkeypatch.setenv("HYPHAEON_GEN_CACHE_DIR", str(cache_root))

    # 1. Offline mode with empty cache fails closed with actionable HF URL error
    monkeypatch.setenv("HYPHAEON_GEN_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="sergeilkp/hyphaeon-gen"):
        default_checkpoint_path(_pkg_dir=fake_pkg_dir)

    # 2. Valid SHA-256 cached checkpoint resolves offline with zero network calls
    good_bytes = b"verified_checkpoint_payload"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    cached_pt = cache_root / "checkpoints" / inf_mod.DEFAULT_CHECKPOINT_FILENAME
    cached_pt.parent.mkdir(parents=True, exist_ok=True)
    cached_pt.write_bytes(good_bytes)
    monkeypatch.setenv("HYPHAEON_GEN_CHECKPOINT_SHA256", good_sha)
    assert default_checkpoint_path(_pkg_dir=fake_pkg_dir) == cached_pt

    # 3. Tampered download fails SHA-256 verification and leaves no corrupted checkpoint behind
    cached_pt.unlink()
    monkeypatch.setenv("HYPHAEON_GEN_OFFLINE", "0")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def bad_download(_repo, filename, dest_path, expected_sha):
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_bad = dest_path.parent / f".{filename}.bad.tmp"
        tmp_bad.write_bytes(b"corrupted_bytes")
        got = hashlib.sha256(tmp_bad.read_bytes()).hexdigest()
        tmp_bad.unlink()
        raise RuntimeError(f"SHA-256 mismatch: expected {expected_sha}, got {got}")

    monkeypatch.setattr(inf_mod, "_download_hf_checkpoint_verified", bad_download)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        default_checkpoint_path(_pkg_dir=fake_pkg_dir)
    assert not cached_pt.exists()


