"""Regression tests for paper/scripts/ contracts, metrics, provenance, preflight, and strict JSON (P12)."""

import ast
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "paper" / "scripts"
DATA_DIR = REPO_ROOT / "paper" / "data"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _paper_contracts as pc  # noqa: E402
import run_tpk1_mg94_ladder as base_ladder  # noqa: E402


def test_r03_tie_aware_average_precision_and_auroc():
    """R03: Tied scores must be permutation-invariant; constant score gives prevalence n1/N; single-class -> None."""
    y_a = np.array([1, 0], dtype=np.int64)
    y_b = np.array([0, 1], dtype=np.int64)
    s_tie = np.array([0.5, 0.5], dtype=np.float64)
    assert base_ladder.auprc_score(y_a, s_tie) == pytest.approx(0.5, abs=1e-12)
    assert base_ladder.auprc_score(y_b, s_tie) == pytest.approx(0.5, abs=1e-12)

    # Constant FOXP3 ClinVar control (22 pathogenic out of 45) -> exact prevalence 22/45 under all permutations
    rng = np.random.default_rng(123)
    y_fox = np.array([1] * 22 + [0] * 23, dtype=np.int64)
    s_zero = np.zeros(45, dtype=np.float64)
    for _ in range(10):
        perm = rng.permutation(45)
        assert base_ladder.auprc_score(y_fox[perm], s_zero[perm]) == pytest.approx(22.0 / 45.0, abs=1e-12)
        assert base_ladder.auroc_score(y_fox[perm], s_zero[perm]) == pytest.approx(0.5, abs=1e-12)

    # Untied hand-computed oracle: scores [0.9, 0.8, 0.7, 0.1], labels [1, 0, 1, 0] -> AP = (1/1 + 2/3)/2 = 5/6
    assert base_ladder.auprc_score(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1])) == pytest.approx(
        5.0 / 6.0, abs=1e-12
    )

    # Degenerate single-class inputs return None (never NaN or 0.0)
    for y_deg in (np.array([0, 0, 0]), np.array([1, 1, 1]), np.array([], dtype=np.int64)):
        s_deg = np.ones_like(y_deg, dtype=np.float64)
        assert base_ladder.auroc_score(y_deg, s_deg) is None
        assert base_ladder.auprc_score(y_deg, s_deg) is None


def test_r01_r02_scarce_stratum_unique_pairs_and_direction_metadata():
    """R01/R02: Scarce strata never duplicate pairs; decomposition distinguishes unique pairs vs site obs."""
    # 3 taxa with only 1 shallow pair (0.10), 1 medium pair (0.20), 1 deep pair (0.45)
    cod = np.zeros((5, 3), dtype=np.int64)
    dist = np.array(
        [
            [0.0, 0.10, 0.45],
            [0.10, 0.0, 0.20],
            [0.45, 0.20, 0.0],
        ],
        dtype=np.float64,
    )
    picked, meta = pc.sample_stratified_unique_tip_pairs(cod, dist)
    assert len(picked) == 3  # NOT 16 with repeated duplicates!
    assert len({(i, j) for _, i, j in picked}) == 3
    assert meta["n_selected_unique_pairs"] == 3

    pi_pos, pi_cf, pi_aa = base_ladder.estimate_cf3x4(cod)
    Q_mut = base_ladder.make_mutation_base(np.ones(5), pi_pos, pi_cf)
    Q0, pi0 = base_ladder.build_site_codon_ctmc(Q_mut, pi_cf, pi_aa, np.zeros(20), 0.0, 1.0, 0.3)
    decomp = base_ladder.cherry_codon_decomposition(
        np.repeat(Q0[None], 5, axis=0), np.repeat(pi0[None], 5, axis=0), 1.0, cod, dist
    )
    assert decomp["n_unique_taxon_pairs"] == 3
    assert decomp["n_site_pair_obs"] == 15
    assert decomp["direction_protocol"] == "single_directed_ti_to_tj"


def test_p03_paper_newick_parser_quotes_deep_and_strict():
    """P03/C09: Paper's parse_newick delegates to strict recursion-free parser."""
    depth = sys.getrecursionlimit() + 100
    names = [f"sp_{i}" for i in range(depth + 1)]
    inner = "".join(f",{nm}:0.01):0.01" for nm in names[1:-1])
    nwk = "(" * depth + f"{names[0]}:0.01" + inner + f",{names[-1]}:0.01);"
    root, post = base_ladder.parse_newick(nwk)
    assert len(post) == 2 * depth + 1
    assert post[-1] is root

    with pytest.raises(ValueError):
        base_ladder.parse_newick("((a:0.1,b:0.2);")


def test_r11_r14_r17_provenance_banners_checkpoint_schema_and_idempotent_legacy_sim():
    """R11/R14/R17: Provenance checks every input; checkpoint resolver handles v4+legacy; root sim update is idempotent."""
    assert pc.build_provenance_banner([("a", "v4_locked"), ("b", "v4_locked")]) is None
    mixed = pc.build_provenance_banner([("test1", "v4_locked"), ("test4", "v3_mg94")])
    assert mixed is not None and "Mixed provenance" in mixed and "test4=v3_mg94" in mixed
    all_leg = pc.build_provenance_banner([("s1", "v3_mg94"), ("s2", "v3_mg94")])
    assert all_leg is not None and "v3_mg94" in all_leg

    # R14: Checkpoint resolver supports combined v4, legacy R3, and rejects missing/conflicting state_dicts
    dummy_cfg = {"num_tokens": 65}
    dummy_cal = {"beta_0": 1.0}
    res_v4 = pc.resolve_r3_checkpoint_payload({"r3_state_dict": {"w": [1]}, "cfg": dummy_cfg, "calib": dummy_cal})
    assert res_v4["schema"] == "combined_v4_sparsej"
    res_leg = pc.resolve_r3_checkpoint_payload({"state_dict": {"w": [1]}, "cfg": dummy_cfg, "calib": dummy_cal})
    assert res_leg["schema"] == "legacy_rung3_only"
    with pytest.raises(KeyError):
        pc.resolve_r3_checkpoint_payload({"cfg": dummy_cfg, "calib": dummy_cal})
    with pytest.raises(ValueError, match="conflicting"):
        pc.resolve_r3_checkpoint_payload(
            {"r3_state_dict": {"w": [1]}, "state_dict": {"w": [2]}, "cfg": dummy_cfg, "calib": dummy_cal}
        )

    # Real FOXP3 Phe331 profile loader in make_fig0_conceptual_framework succeeds with shipped v4 checkpoint!
    import make_fig0_conceptual_framework as fig0

    w_r2, w_r3 = fig0.load_foxp3_phe331_profiles()
    assert w_r2.shape == (20,) and w_r3.shape == (20,)
    assert np.all(np.isfinite(w_r2)) and np.all(np.isfinite(w_r3))

    # R17: Applying preserve_legacy_root_sim_update twice preserves the original hg38-at-root legacy dictionary!
    orig_hg38 = {"mean_site_jsd": 0.0812}
    anc_1 = {"seeding": "exact_felsenstein_ancestral_root_posterior", "mean_site_jsd": 0.0951}
    anc_2 = {"seeding": "exact_felsenstein_ancestral_root_posterior", "mean_site_jsd": 0.0952}
    entry = {"simulation_64taxa": orig_hg38}
    once = pc.preserve_legacy_root_sim_update(entry, anc_1)
    twice = pc.preserve_legacy_root_sim_update(once, anc_2)
    assert twice["simulation_64taxa_hg38_root_legacy"] == orig_hg38
    assert twice["simulation_64taxa"] == anc_2


def test_r13_r15_scripts_syntax_imports_preflight_and_strict_json(tmp_path: Path, monkeypatch):
    """R13/R15: All paper scripts parse under Python 3.9, import cleanly from any cwd, fail preflight cleanly, and enforce strict JSON."""
    monkeypatch.chdir(tmp_path)
    for py_p in sorted(SCRIPTS_DIR.glob("*.py")):
        ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p), feature_version=(3, 9))
        importlib.import_module(py_p.stem)

    # Scripts requiring unbundled external directories fail preflight with FileNotFoundError
    for mod_name in ("make_fig0_conceptual_framework", "make_fig2_corpus_sim", "make_fig3_variants", "make_fig_mechanistic_anatomy", "export_v4_tpk1_foxp3_rungs3_4"):
        mod = importlib.import_module(mod_name)
        with pytest.raises(FileNotFoundError):
            mod.main()

    # R15: dump_strict_json rejects NaN/Inf
    with pytest.raises(ValueError):
        pc.dump_strict_json({"bad": float("nan")}, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()

    # Every JSON in paper/data/ (except the quarantined historical tpk1_mg94_rungs0_2.json, which has a strict_v2 sibling) parses strictly
    quarantined = DATA_DIR / "tpk1" / "tpk1_mg94_rungs0_2.json"
    strict_deriv = DATA_DIR / "tpk1" / "tpk1_mg94_rungs0_2.strict_v2.json"
    assert strict_deriv.exists()
    with pytest.raises(ValueError, match="NaN"):
        pc.load_strict_json(quarantined)

    deriv_doc = pc.load_strict_json(strict_deriv)
    assert deriv_doc["schema"] == "hyphaeon_paper_mg94_rungs0_2_strict_v2"
    assert deriv_doc["parent_sha256"] == pc.sha256_file(quarantined)
    assert len(deriv_doc["sanitized_nonfinite_fields"]) == 2

    for jp in sorted(DATA_DIR.rglob("*.json")):
        if jp == quarantined:
            continue
        pc.load_strict_json(jp)
