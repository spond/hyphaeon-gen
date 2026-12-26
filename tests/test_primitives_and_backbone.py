"""Regression tests for mathematical primitives and PhyloAxialTransformer contracts (M07-M12, B13, B17)."""

import math
import numpy as np
import pytest
import torch

import hyphaeon_gen.aeon_backbone as aeon_backbone
from hyphaeon_gen.aeon_backbone import PhyloAxialTransformer, decode_soft_ordinal_lrt
from hyphaeon_gen.inference import (
    compute_felsenstein_root_posterior_tree,
    eval_hobolth_stone_sparsej,
    parse_newick,
    sample_denovo_equilibrium,
)
from hyphaeon_gen.primitives import (
    CODON_TO_AA_NP,
    _safe_eigh_cpu_f64,
    build_midpoint_nj_covariance,
    build_multihit_qmut,
    build_reversible_codon_q_and_sym_torch,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
    compute_invariant_mds_coordinates,
    compute_site_acl_tree_weights,
    log_phi_cap_np,
    log_phi_cap_torch,
    phi_cap_np,
    phi_cap_torch,
    sample_lco_clade_split,
    select_k_dispersed_medoids,
)


def test_m07_phi_cap_autograd_at_zero_and_parity():
    """M07: phi_cap_torch and log_phi_cap_torch must have exact derivative 0.5 at delta == 0.0."""
    for fn_t, fn_np in ((phi_cap_torch, phi_cap_np), (log_phi_cap_torch, log_phi_cap_np)):
        d0 = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        y0 = fn_t(d0, m_max=15.0)
        y0.backward()
        assert math.isclose(float(d0.grad), 0.5, rel_tol=0.0, abs_tol=1e-12)

        grid = np.array([-500.0, -50.0, -3.0, -1e-5, -1e-9, 0.0, 1e-9, 1e-5, 3.0, 50.0, 500.0], dtype=np.float64)
        gt = torch.tensor(grid, dtype=torch.float64, requires_grad=True)
        yt = fn_t(gt, m_max=15.0)
        assert np.allclose(yt.detach().numpy(), fn_np(grid, m_max=15.0), rtol=1e-13, atol=1e-13)
        yt.sum().backward()
        assert torch.isfinite(gt.grad).all()
        assert math.isclose(float(gt.grad[5]), 0.5, abs_tol=1e-12)


def test_m08_extreme_field_floor_consistency():
    """M08: Extreme site fields (>70 nats spread) must use consistent relative floor across paths."""
    cod = np.zeros((2, 4), dtype=np.int64)
    pi_pos, pi_cf, _ = compute_empirical_cf3x4(cod)
    _, Q_syn, Q_nsyn, _ = build_multihit_qmut(pi_pos, pi_cf, kappa=4.0)

    w_extreme = np.zeros((2, 20), dtype=np.float64)
    w_extreme[0, 0] = 60.0
    w_extreme[0, 1:] = -60.0  # 120-nat spread (> 70 floor)
    w_extreme[1, :] = np.linspace(-5.0, 5.0, 20)

    _, pi_b_torch, _, _, _ = build_reversible_codon_q_and_sym_torch(
        torch.from_numpy(Q_syn),
        torch.from_numpy(Q_nsyn),
        torch.from_numpy(pi_cf),
        torch.from_numpy(w_extreme),
        torch.ones(2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        torch.tensor(CODON_TO_AA_NP, dtype=torch.long),
    )
    pi_aa_from_q = np.zeros((2, 20), dtype=np.float64)
    for c in range(61):
        pi_aa_from_q[:, CODON_TO_AA_NP[c]] += pi_b_torch[:, c].numpy()

    pi_aa_marg = compute_equilibrium_aa_marginal_torch(
        torch.from_numpy(w_extreme).float(),
        torch.from_numpy(pi_cf).float(),
        torch.tensor(CODON_TO_AA_NP, dtype=torch.long),
    ).numpy()
    assert np.allclose(pi_aa_from_q, pi_aa_marg, atol=1e-7)

    root = parse_newick("((a:0.1,b:0.1):0.1,(c:0.1,d:0.1):0.1);")
    _, pi_b_root = compute_felsenstein_root_posterior_tree(
        root, ["a", "b", "c", "d"], cod, 1.0, w_extreme, np.ones(2), np.ones(2), pi_cf, Q_syn, Q_nsyn
    )
    assert np.allclose(pi_b_torch.numpy(), pi_b_root, rtol=1e-12, atol=1e-15)


def test_m09_safe_eigh_rejects_nonfinite_and_handles_degenerate():
    """M09: _safe_eigh_cpu_f64 must reject NaN/Inf inputs instead of replacing them with 0."""
    bad_nan = torch.zeros((1, 4, 4), dtype=torch.float64)
    bad_nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        _safe_eigh_cpu_f64(bad_nan)

    bad_inf = torch.zeros((1, 4, 4), dtype=torch.float64)
    bad_inf[0, 1, 2] = float("inf")
    bad_inf[0, 2, 1] = float("inf")
    with pytest.raises(ValueError, match="Non-finite"):
        _safe_eigh_cpu_f64(bad_inf)

    # Valid degenerate matrix (all eigenvalues equal) must succeed cleanly
    deg = -2.5 * torch.eye(8, dtype=torch.float64).unsqueeze(0).repeat(2, 1, 1)
    evals, evecs = _safe_eigh_cpu_f64(deg)
    assert torch.allclose(evals, torch.full((2, 8), -2.5, dtype=torch.float64))
    ident = torch.bmm(evecs.transpose(1, 2), evecs)
    assert torch.allclose(ident, torch.eye(8, dtype=torch.float64).unsqueeze(0).repeat(2, 1, 1), atol=1e-12)


@pytest.mark.parametrize("ret_hidden", [False, True])
@pytest.mark.parametrize("ret_attns", [False, True])
def test_b13_backbone_return_arity_cached_uncached_and_microbatched(monkeypatch, ret_hidden, ret_attns):
    """B13: Cached and uncached forward() must return identical tuple arity & values, including micro-batching."""
    torch.manual_seed(0)
    model = PhyloAxialTransformer(embed_dim=32, num_heads=4, num_layers=2, window_size=1, dropout=0.0).eval()
    B, N = 5, 4
    cod = torch.randint(0, 61, (B, N, 1), dtype=torch.long)
    aa = torch.randint(0, 20, (B, N, 1), dtype=torch.long)
    d2 = torch.full((N, N), 0.2, dtype=torch.float32)
    d2.fill_diagonal_(0.0)
    mds2 = torch.randn(N, 4, dtype=torch.float32)
    tc = model.precompute_tree_cache(d2, mds2)

    out_c = model(cod, aa, tree_cache=tc, return_hidden=ret_hidden, return_attentions=ret_attns)
    out_u = model(
        cod,
        aa,
        dist_matrix=d2.unsqueeze(0).repeat(B, 1, 1),
        mds_coords=mds2.unsqueeze(0).repeat(B, 1, 1),
        return_hidden=ret_hidden,
        return_attentions=ret_attns,
    )
    expected_len = 2 + int(ret_hidden) + int(ret_attns)
    assert len(out_c) == expected_len
    assert len(out_u) == expected_len
    for tc_i, tu_i in zip(out_c, out_u):
        assert tc_i.shape == tu_i.shape
        assert torch.allclose(tc_i, tu_i, atol=1e-5)

    # Force micro-batching on smaller tensors via monkeypatched threshold
    monkeypatch.setattr(aeon_backbone, "MAX_ATTENTION_ELEMENTS", 20, raising=False)
    out_cm = model(cod, aa, tree_cache=tc, return_hidden=ret_hidden, return_attentions=ret_attns)
    out_um = model(
        cod,
        aa,
        dist_matrix=d2.unsqueeze(0).repeat(B, 1, 1),
        mds_coords=mds2.unsqueeze(0).repeat(B, 1, 1),
        return_hidden=ret_hidden,
        return_attentions=ret_attns,
    )
    assert len(out_cm) == expected_len
    assert len(out_um) == expected_len
    for a, b in zip(out_c, out_cm):
        assert torch.allclose(a, b, atol=1e-5)
    for a, b in zip(out_u, out_um):
        assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("n_species", [1, 2, 3, 4])
@pytest.mark.parametrize("batch_size", [1, 2, 3, 6])
def test_b17_backbone_two_species_and_shape_validation(n_species, batch_size):
    """B17: N=2 species (num_nodes=3) must not misclassify [B, 3, 3] dist_full as 3-channel features."""
    model = PhyloAxialTransformer(embed_dim=32, num_heads=4, num_layers=2, window_size=1, dropout=0.0).eval()
    cod = torch.zeros((batch_size, n_species, 1), dtype=torch.long)
    aa = torch.zeros((batch_size, n_species, 1), dtype=torch.long)
    d2 = torch.ones((n_species, n_species), dtype=torch.float32) - torch.eye(n_species)
    mds2 = torch.zeros((n_species, 4), dtype=torch.float32)

    tc = model.precompute_tree_cache(d2, mds2)
    out_c = model(cod, aa, tree_cache=tc, return_hidden=True)
    out_u = model(
        cod,
        aa,
        dist_matrix=d2.unsqueeze(0).repeat(batch_size, 1, 1),
        mds_coords=mds2.unsqueeze(0).repeat(batch_size, 1, 1),
        return_hidden=True,
    )
    assert out_c[2].shape == (batch_size, 32)
    assert torch.allclose(out_c[2], out_u[2], atol=1e-5)

    # Incompatible distance shape must raise ValueError, not silently broadcast wrong axis
    bad_dist = torch.zeros((batch_size, n_species + 2, n_species + 2), dtype=torch.float32)
    with pytest.raises(ValueError):
        model(cod, aa, dist_matrix=bad_dist, mds_coords=mds2.unsqueeze(0).repeat(batch_size, 1, 1))


def test_m10_m11_m12_clade_split_ties_and_decoder_semantics():
    """M10-M12: Clade split validates size bounds; untied permutation is exact; decoder docs match math."""
    rng = np.random.default_rng(123)
    d10 = np.ones((10, 10), dtype=np.float64) - np.eye(10)
    with pytest.raises(ValueError):
        sample_lco_clade_split({"clades": []}, d10, rng, n_in_min=16, n_out_min=12, two_subclades=False)
    with pytest.raises(ValueError):
        sample_lco_clade_split({"clades": []}, d10, rng, n_in_min=16, n_out_min=12, two_subclades=True)
    with pytest.raises(ValueError):
        d64 = np.ones((64, 64), dtype=np.float64) - np.eye(64)
        sample_lco_clade_split({"clades": []}, d64, rng, require_true_clade=True)

    # Valid split on N=64
    d64 = np.ones((64, 64), dtype=np.float64) - np.eye(64)
    in_idx, out_idx = sample_lco_clade_split({"clades": [np.arange(16)]}, d64, rng)
    assert 16 <= len(in_idx) <= 48
    assert len(out_idx) == 16
    assert set(in_idx.tolist()).isdisjoint(out_idx.tolist())

    # Untied ACL & MDS permutation equivariance control
    x = np.arange(4, dtype=np.int64)[None, :]
    perm = np.array([2, 0, 3, 1])
    d4 = np.array(
        [[0.0, 0.1, 0.3, 0.4], [0.1, 0.0, 0.35, 0.45], [0.3, 0.35, 0.0, 0.2], [0.4, 0.45, 0.2, 0.0]],
        dtype=np.float64,
    )
    v = np.ones((1, 4), dtype=bool)
    w1 = compute_site_acl_tree_weights(d4, v, enc_codons=x)
    w2 = compute_site_acl_tree_weights(d4[np.ix_(perm, perm)], v, enc_codons=x[:, perm])
    assert np.allclose(w1[:, perm], w2, atol=1e-14)
    c1 = compute_invariant_mds_coordinates(d4, enc_codons=x)
    c2 = compute_invariant_mds_coordinates(d4[np.ix_(perm, perm)], enc_codons=x[:, perm])
    assert np.allclose(c1[perm], c2, atol=1e-6)

    # M12: Docstring must not falsely claim exp(E[log(1+LRT)]) - 1 equals E[LRT]
    assert "E[LRT] =" not in (decode_soft_ordinal_lrt.__doc__ or "")


def test_equilibrium_aa_marginal_mps_and_autograd():
    """compute_equilibrium_aa_marginal_torch preserves device/dtype/autograd including MPS."""
    from hyphaeon_gen.primitives import CODON_TO_AA_NP, compute_equilibrium_aa_marginal_torch

    w64 = torch.linspace(-2.0, 2.0, 60, dtype=torch.float64).reshape(3, 20).requires_grad_(True)
    pi_cf64 = torch.full((61,), 1.0 / 61.0, dtype=torch.float64)
    c2a_cpu = torch.as_tensor(CODON_TO_AA_NP, dtype=torch.long)

    out64 = compute_equilibrium_aa_marginal_torch(w64, pi_cf64, c2a_cpu)
    assert out64.device.type == "cpu" and out64.dtype == torch.float64
    assert torch.allclose(out64.sum(dim=-1), torch.ones(3, dtype=torch.float64), atol=1e-12)
    (out64 * torch.arange(1, 21, dtype=torch.float64)).sum().backward()
    assert w64.grad is not None and torch.isfinite(w64.grad).all()

    devices = [torch.device("cpu")]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        w32 = w64.detach().to(device=dev, dtype=torch.float32).requires_grad_(True)
        pi_cf32 = pi_cf64.to(device=dev, dtype=torch.float32)
        c2a_dev = c2a_cpu.to(device=dev)
        out32 = compute_equilibrium_aa_marginal_torch(w32, pi_cf32, c2a_dev)
        assert out32.device.type == dev.type and out32.dtype == torch.float32
        assert torch.allclose(out32.cpu(), out64.detach().float(), atol=1e-6)
        (out32 * torch.arange(1, 21, device=dev, dtype=torch.float32)).sum().backward()
        assert w32.grad is not None and w32.grad.device.type == dev.type
        assert torch.allclose(w32.grad.cpu(), w64.grad.float(), atol=1e-5)


def test_midpoint_nj_acl_covariance_neff_and_permutation_equivariance():
    """Midpoint-NJ ACL weights must be PSD, permutation-equivariant, and never collapse N_eff to ~1.06."""
    from pathlib import Path
    from hyphaeon_gen.inference import prepare_alignment_bundle

    rng = np.random.default_rng(77)
    repo_root = Path(__file__).resolve().parent.parent

    # 1. Bundled 64-mammal benchmarks: K=4 medoid N_eff > 2.0 and full-alignment N_eff > 15.0
    for gene in ("tpk1", "foxp3"):
        ex_dir = repo_root / "examples" / gene
        bundle = prepare_alignment_bundle(
            str(ex_dir / f"{gene}_64mammals.fasta"),
            tree_path=str(ex_dir / f"{gene}_64mammals.nwk"),
            gene_id=gene.upper(),
        )
        cod = bundle["enc_codons"]
        dmat = bundle["dist_mat"]
        L, N = cod.shape

        sigma = build_midpoint_nj_covariance(dmat, enc_codons=cod)
        assert sigma.shape == (N, N)
        assert np.allclose(sigma, sigma.T, atol=1e-14)
        evals = np.linalg.eigvalsh(sigma)
        assert float(evals.min()) >= -1e-12
        assert float(np.diag(sigma).min()) > 0.0

        chosen = select_k_dispersed_medoids(dmat, cod, k=4)
        d_sub = dmat[np.ix_(chosen, chosen)]
        cod_sub = cod[:, chosen]
        v_med = compute_site_acl_tree_weights(d_sub, np.ones((1, 4), dtype=bool), eps_rel=0.02, enc_codons=cod_sub)[0]
        neff_k4 = 1.0 / float(np.sum(v_med * v_med))
        assert neff_k4 > 2.0, f"{gene} K=4 N_eff too small: {neff_k4}"

        w_full = compute_site_acl_tree_weights(dmat, (cod < 61), eps_rel=0.02, enc_codons=cod)
        neff_sites = 1.0 / np.sum(w_full * w_full, axis=1)
        assert float(np.mean(neff_sites)) > 15.0, f"{gene} N=64 mean N_eff too small: {np.mean(neff_sites)}"

        # Random taxon permutation invariance (with gapped rows)
        perm = rng.permutation(N)
        w_perm = compute_site_acl_tree_weights(
            dmat[np.ix_(perm, perm)], (cod[:, perm] < 61), eps_rel=0.02, enc_codons=cod[:, perm]
        )
        assert np.allclose(w_perm, w_full[:, perm], atol=1e-12)

    # 2. Symmetric / duplicate-leaf edge cases: exact equivariance even with identical rows
    d_tie = np.array([
        [0.0, 0.0, 0.4, 0.4],
        [0.0, 0.0, 0.4, 0.4],
        [0.4, 0.4, 0.0, 0.2],
        [0.4, 0.4, 0.2, 0.0],
    ], dtype=np.float64)
    cod_tie = np.array([[0, 0, 10, 20], [5, 5, 11, 21]], dtype=np.int64)
    valid_tie = np.array([[True, True, True, True], [True, False, True, True]], dtype=bool)
    w_base = compute_site_acl_tree_weights(d_tie, valid_tie, eps_rel=0.02, enc_codons=cod_tie)
    assert math.isclose(float(w_base[0, 0]), float(w_base[0, 1]), abs_tol=1e-12)
    for _ in range(10):
        p = rng.permutation(4)
        w_p = compute_site_acl_tree_weights(d_tie[np.ix_(p, p)], valid_tie[:, p], eps_rel=0.02, enc_codons=cod_tie[:, p])
        assert np.allclose(w_p, w_base[:, p], atol=1e-13)


