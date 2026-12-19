"""Regression and mathematical invariant tests for unified Rung 6 (`src/hyphaeon_gen/rung6.py`)."""

import math
from pathlib import Path
import numpy as np
import pytest

from hyphaeon_gen.cli import main as cli_main
from hyphaeon_gen.primitives import AA_TO_IDX, CODON_TO_AA_NP, SENSE_CODONS, build_multihit_qmut, compute_empirical_cf3x4
from hyphaeon_gen.rung6 import (
    AA_TO_CODONS,
    apply_gc3_gbgc_shift_to_h_syn,
    check_61L_detailed_balance_rung6,
    compute_rung6_conditional_cds_log_likelihood,
    compute_rung6_sequence_pll,
    delta_energy_rung6_cds,
    infer_rung6_naturalness,
    sample_denovo_equilibrium_rung6,
    total_energy_rung6_cds,
    total_energy_rung6_macrostate,
    vectorized_site_cpg_kinetic_multiplier,
)


def test_rung6_aa_marginal_invariance_df61_short_domain_and_detailed_balance():
    # Short synthetic vertebrate-like domain (L=16) where Ala uses ONLY GCC/GCT (zero GCG!)
    # and Pro NEVER appears anywhere in the alignment (testing DF61 intra-codon CpG transfer to absent AA boxes!):
    idx_gcc = SENSE_CODONS.index("GCC")
    idx_gct = SENSE_CODONS.index("GCT")
    idx_ctg = SENSE_CODONS.index("CTG")
    idx_ctc = SENSE_CODONS.index("CTC")
    idx_ccc = SENSE_CODONS.index("CCC")
    idx_cca = SENSE_CODONS.index("CCA")
    idx_ccg = SENSE_CODONS.index("CCG")
    idx_tgc = SENSE_CODONS.index("TGC")

    rng = np.random.default_rng(11)
    cod = np.zeros((16, 24), dtype=np.int64)
    cod[0:6, :] = rng.choice([idx_gcc, idx_gct], size=(6, 24))
    cod[6:14, :] = rng.choice([idx_ctg, idx_ctc], size=(8, 24))
    cod[14:16, :] = idx_tgc  # 2 conserved disulfide Cysteines (even parity!)

    pi_pos, pi_cf, _ = compute_empirical_cf3x4(cod)
    _, q_syn, q_nsyn, _ = build_multihit_qmut(pi_pos, pi_cf, kappa=2.4)
    q_mut = q_syn + 0.30 * q_nsyn

    r6 = infer_rung6_naturalness(cod, np.arange(1, 17), pi_cf)
    assert r6["macrostate"] is not None
    assert r6["macrostate"]["enforce_even_cys"] is True

    # 1. Exact AA-marginal preservation before and after branch GC3/gBGC tilting
    h_shift = apply_gc3_gbgc_shift_to_h_syn(r6["h_syn"], r6["p_cf_cond"], gamma_gc3=+0.9)
    for i in range(16):
        for a in range(20):
            cs = np.flatnonzero(CODON_TO_AA_NP == a)
            assert float(np.sum(pi_cf[cs] * np.exp(r6["h_syn"][i, cs]))) == pytest.approx(float(np.sum(pi_cf[cs])), abs=1e-12)
            assert float(np.sum(pi_cf[cs] * np.exp(h_shift[i, cs]))) == pytest.approx(float(np.sum(pi_cf[cs])), abs=1e-12)

    # 2. Even though Proline NEVER appeared anywhere in `cod`, DF61 transfers C2-G3 suppression from Ala to Pro!
    p_pro = pi_cf[[idx_ccc, idx_cca, idx_ccg]] * np.exp(r6["h_syn_marginal"][8, [idx_ccc, idx_cca, idx_ccg]])
    p_pro /= p_pro.sum()
    p_pro_cf = pi_cf[[idx_ccc, idx_cca, idx_ccg]] / np.sum(pi_cf[[idx_ccc, idx_cca, idx_ccg]])
    assert p_pro[2] < 0.35 * p_pro_cf[2]

    # 3. Exact scalar vs total CDS delta & symmetric kinetic prefactor
    seq = cod[:, 0].copy()
    e0 = total_energy_rung6_cds(seq, r6)
    for c_cand in (idx_gcc, idx_gct, idx_ccg, idx_cca):
        de = delta_energy_rung6_cds(seq, 2, int(seq[2]), c_cand, r6)
        seq2 = seq.copy()
        seq2[2] = c_cand
        assert de == pytest.approx(total_energy_rung6_cds(seq2, r6) - e0, abs=1e-12)
        kf = vectorized_site_cpg_kinetic_multiplier(seq, 2, r6, gamma_gc3=-0.7)[c_cand]
        kr = vectorized_site_cpg_kinetic_multiplier(seq2, 2, r6, gamma_gc3=-0.7)[int(seq[2])]
        assert kf == pytest.approx(kr, abs=1e-14)

    # 4. Odd-Cys disulfide violation penalized by macrostate sub-Hamiltonian
    a_good = CODON_TO_AA_NP[seq]
    a_odd_cys = a_good.copy()
    a_odd_cys[3] = AA_TO_IDX["C"]
    assert total_energy_rung6_macrostate(a_odd_cys, r6["macrostate"]) < total_energy_rung6_macrostate(a_good, r6["macrostate"]) - 1.0

    # 5. Exact 61^L continuous-time detailed balance (< 1e-12) across 1H/2H/3H/syn jumps with full Rung 6 + gamma_gc3!
    w_u = rng.normal(0.0, 0.4, size=(16, 20))
    j05 = rng.normal(0.0, 0.2, size=(20, 20))
    nbrs = [[] for _ in range(16)]
    nbrs[0].append((5, j05))
    nbrs[5].append((0, j05.T))
    for r6_var in (r6, infer_rung6_naturalness(cod, np.arange(1, 17), pi_cf, include_macrostate=False)):
        err = check_61L_detailed_balance_rung6(seq, w_u, nbrs, pi_cf, q_mut, r6_var, gamma_gc3=+0.8, n_moves=80, seed=29)
        assert math.isfinite(err) and err < 1e-12

    land = {"L_core": 16, "w_r4_unary": w_u, "nbrs": nbrs, "pi_cf": pi_cf, "ref_complete_aa": a_good}
    draws = sample_denovo_equilibrium_rung6(land, r6, n_samples=3, mh_steps_per_site=20, seed=41)
    assert len(draws) == 3 and all(len(d["nt_seq"]) == 48 and math.isfinite(d["e_final"]) for d in draws)

    # 6. Exact 1D forward transfer-matrix normalization check: sum_{c: AA(c)=a} P_{R6}(c | a) == 1.0 identically!
    cod_short = cod[0:4, :]
    r6_short = infer_rung6_naturalness(cod_short, np.array([1, 2, 3, 4]), pi_cf, include_macrostate=False)
    a_short = CODON_TO_AA_NP[cod_short[:, 0]]
    boxes = [AA_TO_CODONS[int(a)].tolist() for a in a_short]
    total_prob = 0.0
    for c0 in boxes[0]:
        for c1 in boxes[1]:
            for c2 in boxes[2]:
                for c3 in boxes[3]:
                    ll = compute_rung6_conditional_cds_log_likelihood(np.array([c0, c1, c2, c3]), pi_cf, r6_short)
                    total_prob += math.exp(ll)
    assert total_prob == pytest.approx(1.0, abs=1e-12)
    pll_stats = compute_rung6_sequence_pll(seq, land, r6)
    assert all(math.isfinite(v) for v in pll_stats.values())


def test_cli_simulate_rung6_tree_and_denovo_restores_mammalian_cpg_suppression(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    ex_dir = repo_root / "examples" / "tpk1"
    if not (ex_dir / "tpk1_64mammals.fasta").is_file():
        pytest.skip("Bundled TPK1 example absent in wheel-only environment.")

    an_dir = tmp_path / "tpk1_an"
    rc_an = cli_main(
        [
            "analyze",
            "--fasta",
            str(ex_dir / "tpk1_64mammals.fasta"),
            "--tree",
            str(ex_dir / "tpk1_64mammals.nwk"),
            "--k4-cache",
            str(ex_dir / "tpk1_k4_esm2_cache.npz"),
            "--skip-fel",
            "--n-bridges",
            "0",
            "--device",
            "cpu",
            "--out-dir",
            str(an_dir),
        ]
    )
    assert rc_an == 0
    land_npz = an_dir / "landscape.npz"

    denovo_base = tmp_path / "denovo_base.fasta"
    denovo_r6 = tmp_path / "denovo_r6.fasta"
    tree_r6 = tmp_path / "tree_r6.fasta"

    assert cli_main(["simulate", "--landscape", str(land_npz), "--mode", "denovo", "--n-samples", "8", "--mh-steps-per-site", "35", "--out-fasta", str(denovo_base), "--seed", "7"]) == 0
    assert cli_main(["simulate", "--landscape", str(land_npz), "--mode", "denovo", "--rung6", "--n-samples", "8", "--mh-steps-per-site", "35", "--out-fasta", str(denovo_r6), "--seed", "7"]) == 0
    assert cli_main(["simulate", "--landscape", str(land_npz), "--mode", "tree", "--rung6", "--gc3-drift-mode", "clade-empirical", "--out-fasta", str(tree_r6), "--seed", "7"]) == 0

    def _mean_cpg_oe(fp: Path) -> float:
        seqs = [ln.strip() for ln in fp.read_text().splitlines() if ln.strip() and not ln.startswith(">")]
        vals = []
        for s in seqs:
            n = len(s)
            pc = s.count("C") / n
            pg = s.count("G") / n
            vals.append((sum(1 for i in range(n - 1) if s[i : i + 2] == "CG") / (n - 1)) / max(pc * pg, 1e-6))
        return float(np.mean(vals))

    assert _mean_cpg_oe(denovo_r6) < 0.72 * _mean_cpg_oe(denovo_base)
    assert _mean_cpg_oe(tree_r6) < 0.60
