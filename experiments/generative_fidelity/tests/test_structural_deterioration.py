"""Focused mathematical and structural invariants for the branch-length deterioration suite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hyphaeon_gen.primitives import compute_empirical_cf3x4, build_multihit_qmut  # noqa: E402
from run_structural_deterioration import (  # noqa: E402
    CoupledSparseJEvolver,
    SiteIndependentEvolver,
    compute_tm_and_structural_fidelity,
    compute_wt_structural_masks,
    interpolate_crossing,
    kabsch_superpose,
)


def test_site_independent_matches_zero_coupling_gillespie_and_detailed_balance():
    """Verify exact eigendecomposed transition kernel matches J=0 Gillespie & stationary distribution."""
    rng = np.random.default_rng(12345)
    L = 12
    fake_codons = rng.integers(0, 61, size=(L, 16), dtype=np.int64)
    pi_pos, pi_cf, _ = compute_empirical_cf3x4(fake_codons)
    _, Q_syn, Q_nsyn, db_err = build_multihit_qmut(pi_pos, pi_cf, kappa=3.8, delta_2h=0.02, delta_3h=0.003)
    assert db_err < 1e-15

    w_site = rng.normal(0.0, 1.2, size=(L, 20))
    w_site -= w_site.mean(axis=1, keepdims=True)
    alpha = np.exp(rng.normal(0.0, 0.3, size=L))
    alpha /= alpha.mean()
    omega = 1.0 + np.abs(rng.normal(0.0, 0.2, size=L))

    ev_ind = SiteIndependentEvolver(Q_syn, Q_nsyn, pi_cf, w_site, alpha, omega, c_tree=1.7)
    assert ev_ind.max_db_err < 1e-13

    ev_cpl = CoupledSparseJEvolver(
        Q_syn, Q_nsyn, pi_cf, w_site, [[] for _ in range(L)], alpha, omega, c_tree=1.7
    )

    c0 = rng.integers(0, 61, size=L, dtype=np.int64)
    # Analytical expected codon identity at t = 0.6
    P_t = ev_ind.transition_probs_from_states(c0, 0.6)
    exact_id = float(np.mean(P_t[np.arange(L), c0]))

    ind_ids = []
    cpl_ids = []
    for _ in range(250):
        s_i = ev_ind.sample_trajectory(c0, [0.6], rng)[0.6]
        s_c, _ = ev_cpl.sample_trajectory(c0, [0.6], rng)
        ind_ids.append(float(np.mean(s_i == c0)))
        cpl_ids.append(float(np.mean(s_c[0.6] == c0)))

    assert abs(float(np.mean(ind_ids)) - exact_id) < 0.025
    assert abs(float(np.mean(cpl_ids)) - exact_id) < 0.025


def test_kabsch_and_tm_score_proper_rotation_and_invariants():
    """Verify TM=1 / RMSD=0 under SE(3) rigid motion and strict rejection of improper reflections."""
    rng = np.random.default_rng(99)
    L = 60
    # Helical-like curve so chirality is non-planar
    t = np.linspace(0.0, 8.0 * np.pi, L)
    wt = np.stack([5.0 * np.cos(t), 5.0 * np.sin(t), 1.5 * t], axis=1)
    plddt = np.full(L, 90.0)
    lr_mask, core_mask = compute_wt_structural_masks(wt)

    # Apply random proper 3D rotation + translation -> must recover TM == 1.0, RMSD == 0.0
    A = rng.normal(size=(3, 3))
    Q_rot, _ = np.linalg.qr(A)
    if np.linalg.det(Q_rot) < 0:
        Q_rot[:, 0] *= -1.0
    moved = wt @ Q_rot.T + np.array([12.5, -7.3, 4.1])

    m_rigid = compute_tm_and_structural_fidelity(moved, plddt, wt, lr_mask, core_mask)
    assert abs(m_rigid["tm_score"] - 1.0) < 1e-12
    assert m_rigid["ca_rmsd"] < 1e-11
    assert abs(m_rigid["contact_f1_8A"] - 1.0) < 1e-12

    # Mirror reflection (enantiomer) has identical pairwise distances (contact_f1 == 1.0)
    # but MUST NOT have RMSD == 0 or TM == 1 under proper Kabsch superposition!
    mirrored = wt.copy()
    mirrored[:, 0] *= -1.0
    P_al, Q_c = kabsch_superpose(mirrored, wt)
    assert np.sqrt(np.mean(np.sum((P_al - Q_c) ** 2, axis=1))) > 1.0
    m_mirror = compute_tm_and_structural_fidelity(mirrored, plddt, wt, lr_mask, core_mask)
    assert m_mirror["contact_f1_8A"] == pytest.approx(1.0)
    assert m_mirror["tm_score"] < 0.90


def test_interpolate_crossing_log_linear():
    # Crosses 0.70 halfway in log-space between t=1.0 (y=0.90) and t=4.0 (y=0.50) -> sqrt(1*4) = 2.0
    val = interpolate_crossing([0.0, 1.0, 4.0], [1.0, 0.90, 0.50], 0.70)
    assert val == pytest.approx(2.0, rel=1e-9)
    assert interpolate_crossing([0.0, 1.0, 4.0], [1.0, 0.95, 0.85], 0.70) is None
