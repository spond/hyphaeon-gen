"""Unit tests for coding-DNA CpG/RSCU naturalness and Frechet embedding distance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_sequence_naturalness import (  # noqa: E402
    compute_cpg_metrics,
    compute_frechet_embedding_distance,
    compute_rscu_jsd,
    compute_synonymous_codon_table,
)


def test_cpg_boundary_independent_vs_depleted():
    # Position-independent deterministic block where C3 and G1 occur independently at 50% each -> O/E == 1.0
    # 4 codon pairs: (AAC, GAA), (AAC, TAA), (AAT, GAA), (AAT, TAA) repeated
    seq_indep = ("AAC" + "GAA" + "AAC" + "TAA" + "AAT" + "GAA" + "AAT" + "TAA") * 30
    #Wait: check adjacent boundary pairs carefully! Let's use i.i.d. draw from F3x4 to verify E[O/E] == 1.0!
    rng = np.random.default_rng(7)
    cods = ["AAC", "AAT", "GAA", "TAA"]  # pos1 in {A, G, T}, pos3 in {C, T}, zero internal CG!
    s_iid = "".join(rng.choice(cods, size=6000))
    m_iid = compute_cpg_metrics(s_iid)
    assert abs(m_iid["cpg_oe_c3g1_boundary"] - 1.0) < 0.05

    # Strongly CpG-depleted across C3|G1 boundary: never place GAA immediately after AAC
    s_dep = ("AAC" + "TAA" + "AAT" + "GAA") * 300
    m_dep = compute_cpg_metrics(s_dep)
    assert m_dep["cpg_oe_c3g1_boundary"] == pytest.approx(0.0, abs=1e-12)


def test_rscu_jsd_is_zero_on_identical_synonymous_bias_despite_different_aa_composition():
    # Reference uses 100% CTG for Leu and 100% GCC for Ala (90% Leu, 10% Ala)
    ref_seq = "CTG" * 90 + "GCC" * 10
    ref_tab = compute_synonymous_codon_table([ref_seq], pseudocount=0.0)

    # Query has opposite AA composition (10% Leu, 90% Ala) but IDENTICAL synonymous codon bias!
    qry_same_bias = "CTG" * 10 + "GCC" * 90
    assert compute_rscu_jsd(qry_same_bias, ref_tab) == pytest.approx(0.0, abs=1e-12)

    # Query flips synonymous codons to TTA (Leu) and GCT (Ala) -> maximal JSD == log(2) ~= 0.6931
    qry_flipped = "TTA" * 50 + "GCT" * 50
    assert compute_rscu_jsd(qry_flipped, ref_tab) == pytest.approx(np.log(2.0), abs=1e-9)


def test_frechet_distance_invariants():
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.5, size=(40, 64))
    assert compute_frechet_embedding_distance(X, X, eps=1e-8) < 1e-6
    shift = np.zeros(64)
    shift[0] = 3.0
    # Identical sample covariance, mean shifted by 3.0 -> W2^2 == 9.0
    assert compute_frechet_embedding_distance(X + shift, X, eps=1e-8) == pytest.approx(9.0, abs=1e-4)
