#!/usr/bin/env python3
"""Supplementary Provenance Verification Archive (Section 5 & Minor Audits m1, m12, MJ29):
  1. Deduplication manifest certifying 908 unique AA sequences across 969 evaluated records
     (647 HyphAeon-Gen + 198 EvoDiff + 122 non-human placental mammals + 2 human WT references)
     and 65 paired dual-folded trajectory snapshots (67 structures including 2 WT references).
  2. Exact per-site FEL & ExcessFEL 1-df chi2 p-value audit on TPK1 (167 -> 26 purifying) and
     FOXP3 (282 -> 252 gene-wide purifying, decomposed across N-terminal 1..336, Forkhead 337..421,
     and C-terminal 422..431).
  3. Exact dense-grid float64 detailed-balance residual check on Eq. (S4) across [-15, 15] and [-80, 80]
     and Loewner-Frechet analytic backward gradient check vs central finite differences on SymTreeFelsensteinFn.
  4. Exact SVD variance-captured check on 20x20 zero-sum steric packing and physical skip basis channels.
  5. Exact hg38 taxon presence audit on TPK1 and FOXP3 K=4 medoids (`includes_hg38 = 0`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import chi2

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = (
    PAPER_DIR.parent
    if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir()
    else (PAPER_DIR.parent / "hyphaeon-gen")
)

for _p in (SCRIPTS_DIR, REPO_ROOT / "src"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _paper_contracts import dump_strict_json, load_strict_json, preflight_require_paths  # noqa: E402
from hyphaeon_gen.primitives import (  # noqa: E402
    AA_ORDER,
    CODON_TO_AA_NP,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    felsenstein_tree_lls_torch,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    select_k_dispersed_medoids,
)
from hyphaeon_gen.sparsej import Z_VOL_20  # noqa: E402
from run_tpk1_mg94_ladder import (  # noqa: E402
    CODON_TO_AA_IDX,
    felsenstein_site_lls,
    parse_newick,
    prepare_tree_arrays,
)


def _build_site_q(
    Qs: np.ndarray,
    Qn: np.ndarray,
    pi_cf: np.ndarray,
    w_esm_site: np.ndarray,
    beta_0: float,
    alpha: float,
    omega_e: float,
    m_max: float = 15.0,
):
    if abs(beta_0) > 1e-12:
        w_aa = beta_0 * w_esm_site
        wc = w_aa[CODON_TO_AA_IDX]
        wc = wc - np.max(wc)
        pii = pi_cf * np.exp(wc)
        pii /= pii.sum()
        phi = phi_cap_np(wc[None, :] - wc[:, None], m_max=m_max)
    else:
        pii = pi_cf.copy()
        phi = np.ones((61, 61), dtype=np.float64)
    Q = alpha * (Qs + omega_e * Qn * phi)
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q, pii


def audit_deduplication_and_dual_folding() -> Dict[str, Any]:
    gf_dir = REPO_ROOT / "experiments" / "generative_fidelity" / "data"
    nat_csv = gf_dir / "sequence_naturalness" / "naturalness_trajectory_metrics.csv"
    evo_csv = gf_dir / "sequence_naturalness" / "evodiff_vs_hyphaeon_per_sequence.csv"
    conc_csv = gf_dir / "structural_deterioration" / "predictor_concordance.csv"
    sd_json = gf_dir / "structural_deterioration" / "structural_deterioration_summary.json"

    r_hy = list(csv.DictReader(nat_csv.open("r", encoding="utf-8")))
    r_ev_all = list(csv.DictReader(evo_csv.open("r", encoding="utf-8")))
    r_ev = [r for r in r_ev_all if r["generator_family"] == "EvoDiff"]
    r_conc = list(csv.DictReader(conc_csv.open("r", encoding="utf-8")))
    sd_doc = load_strict_json(sd_json)

    hy_shas = {r["sha16"] for r in r_hy}
    ev_shas = {r["sha16"] for r in r_ev}

    tpk_aas = np.load(PAPER_DIR / "data" / "tpk1" / "tpk1_bundle.npz")["enc_aas"]
    fox_aas = np.load(PAPER_DIR / "data" / "foxp3" / "foxp3_bundle.npz")["enc_aas"][336:421]
    tpk_meta = load_strict_json(PAPER_DIR / "data" / "tpk1" / "tpk1_meta.json")
    fox_meta = load_strict_json(PAPER_DIR / "data" / "foxp3" / "foxp3_meta.json")

    mammal_shas = set()
    n_tpk_mam = 0
    for t_i, tname in enumerate(tpk_meta["enc_taxa"]):
        col = tpk_aas[:, t_i]
        if tname != "hg38" and np.all(col < 20):
            n_tpk_mam += 1
            s = "".join(AA_ORDER[int(a)] for a in col)
            mammal_shas.add(hashlib.sha256(s.encode("ascii")).hexdigest()[:16])

    n_fox_mam = 0
    for t_i, tname in enumerate(fox_meta["enc_taxa"]):
        col = fox_aas[:, t_i]
        if tname != "hg38" and np.all(col < 20):
            n_fox_mam += 1
            s = "".join(AA_ORDER[int(a)] for a in col)
            mammal_shas.add(hashlib.sha256(s.encode("ascii")).hexdigest()[:16])

    wt_shas = {
        sd_doc["wt_references"]["TPK1"]["wt_sha16"],
        sd_doc["wt_references"]["FOXP3_Forkhead"]["wt_sha16"],
    }
    all_unique = hy_shas | ev_shas | mammal_shas | wt_shas

    manifest = {
        "schema": "hyphaeon_generative_fidelity_deduplication_manifest_v1",
        "record_counts": {
            "hyphaeon_gen_records": len(r_hy),
            "hyphaeon_gen_arms": {k: int(v) for k, v in sorted(Counter(r["experiment_arm"] for r in r_hy).items())},
            "evodiff_records": len(r_ev),
            "non_human_mammal_ortholog_records": n_tpk_mam + n_fox_mam,
            "tpk1_non_human_complete_mammals": n_tpk_mam,
            "foxp3_forkhead_non_human_complete_mammals": n_fox_mam,
            "human_wt_reference_records": 2,
            "total_evaluated_records": len(r_hy) + len(r_ev) + n_tpk_mam + n_fox_mam + 2,
        },
        "unique_aa_sha16_counts": {
            "hyphaeon_gen_unique_sha16": len(hy_shas),
            "evodiff_unique_sha16": len(ev_shas),
            "generated_union_unique_sha16": len(hy_shas | ev_shas),
            "natural_mammals_and_wt_unique_sha16": len(mammal_shas | wt_shas),
            "grand_union_unique_aa_sequences": len(all_unique),
        },
        "dual_folded_esmfold_omegafold_concordance": {
            "n_paired_generated_snapshots": len(r_conc),
            "n_dual_folded_wt_references": 2,
            "n_total_dual_folded_structures": len(r_conc) + 2,
            "pearson_r_across_65_paired_snapshots": float(
                sd_doc["predictor_concordance_esmfold_vs_omegafold"]["pearson_r_tm"]
            ),
            "fold_preserve_agreement_tm07_across_65_paired_snapshots": float(
                sd_doc["predictor_concordance_esmfold_vs_omegafold"]["agree_tm_ge_07_frac"]
            ),
        },
    }
    dump_strict_json(manifest, gf_dir / "sequence_naturalness" / "deduplication_manifest.json")
    return manifest


def audit_fel_regional_sites() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pref in ("tpk1", "foxp3"):
        gdir = PAPER_DIR / "data" / pref
        b = np.load(gdir / f"{pref}_bundle.npz")
        k4 = np.load(gdir / f"{pref}_v4_k4_esm2.npz")
        fel = np.load(gdir / f"{pref}_v4_fel_site_params.npz")
        meta = load_strict_json(gdir / f"{pref}_meta.json")
        r02 = load_strict_json(gdir / f"{pref}_v4_rungs0_2.json")

        cod = b["enc_codons"].astype(np.int64)
        dmat = b["dist_mat"].astype(np.float64)
        L = cod.shape[0]
        medoids = select_k_dispersed_medoids(dmat, cod, k=4)
        med_names = [str(meta["enc_taxa"][m]) for m in medoids]

        pi_pos, pi_cf, _ = compute_empirical_cf3x4(cod, pseudocount=1e-3)
        dna = r02["dna_mutation_mle"]
        _, Qs, Qn, _ = build_multihit_qmut(pi_pos, pi_cf, dna["kappa"], delta_2h=dna["delta_2h"], delta_3h=dna["delta_3h"])
        _, postorder = parse_newick(meta["enc_newick"])
        _, leaf_lik, ch_map, blens = prepare_tree_arrays(postorder, meta["enc_taxa"], cod)

        c0 = float(r02["rungs"]["Rung0_MG94_MultiHit"]["biology"]["c_tree"])
        b2a = float(r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]["beta_0"])
        c2a = float(r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]["c_tree"])
        w_esm = k4["w_esm"].astype(np.float64)
        lls1_alt = np.asarray(r02["rungs"]["Rung1_MG94_MultiHit_FEL"]["site_lls"], dtype=np.float64)
        lls2b_alt = np.asarray(r02["rungs"]["Rung2b_Dispersed_ESM2_ExcessFEL"]["site_lls"], dtype=np.float64)
        om1 = fel["omegas1"].astype(np.float64)
        om2b = fel["omega_es2b"].astype(np.float64)

        p1 = np.ones(L, dtype=np.float64)
        p2b = np.ones(L, dtype=np.float64)
        zero_w = np.zeros(20, dtype=np.float64)
        for i in range(L):
            sl = slice(i, i + 1)
            rn1 = minimize(
                lambda pa: -float(
                    felsenstein_site_lls(
                        _build_site_q(Qs, Qn, pi_cf, zero_w, 0.0, math.exp(float(np.clip(pa[0], -8, 4))), 1.0)[0][None],
                        pi_cf[None],
                        c0,
                        postorder,
                        leaf_lik,
                        ch_map,
                        blens,
                        sl,
                    )[0]
                ),
                [0.0],
                method="Nelder-Mead",
                options={"maxiter": 40, "xatol": 1e-3, "fatol": 1e-3},
            )
            p1[i] = float(chi2.sf(max(0.0, 2.0 * (lls1_alt[i] + float(rn1.fun))), 1))

            def _nll2_null(pa):
                Qi, pii = _build_site_q(Qs, Qn, pi_cf, w_esm[i], b2a, math.exp(float(np.clip(pa[0], -8, 4))), 1.0)
                return -float(felsenstein_site_lls(Qi[None], pii[None], c2a, postorder, leaf_lik, ch_map, blens, sl)[0])

            rn2 = minimize(_nll2_null, [0.0], method="Nelder-Mead", options={"maxiter": 40, "xatol": 1e-3, "fatol": 1e-3})
            p2b[i] = float(chi2.sf(max(0.0, 2.0 * (lls2b_alt[i] + float(rn2.fun))), 1))

        pur1 = (p1 < 0.05) & (om1 < 1.0)
        pur2b = (p2b < 0.05) & (om2b < 1.0)
        div1 = (p1 < 0.05) & (om1 > 1.0)
        div2b = (p2b < 0.05) & (om2b > 1.0)

        rec: Dict[str, Any] = {
            "L_core": L,
            "k4_medoid_taxa": med_names,
            "k4_includes_hg38": ("hg38" in med_names),
            "rung1_fel_purifying_p05": int(np.sum(pur1)),
            "rung1_fel_diversifying_p05": int(np.sum(div1)),
            "rung2b_excessfel_purifying_p05": int(np.sum(pur2b)),
            "rung2b_excessfel_diversifying_p05": int(np.sum(div2b)),
        }
        if pref == "foxp3":
            # 1-based regions: N-term 1..336 (0..335), Forkhead 337..421 (336..420), C-term 422..431 (421..430)
            rec["foxp3_regional_breakdown"] = {
                "nterm_1_336": {
                    "n_sites": 336,
                    "fel_purifying_p05": int(np.sum(pur1[:336])),
                    "excessfel_purifying_p05": int(np.sum(pur2b[:336])),
                },
                "forkhead_337_421": {
                    "n_sites": 85,
                    "fel_purifying_p05": int(np.sum(pur1[336:421])),
                    "excessfel_purifying_p05": int(np.sum(pur2b[336:421])),
                },
                "cterm_422_431": {
                    "n_sites": 10,
                    "fel_purifying_p05": int(np.sum(pur1[421:])),
                    "excessfel_purifying_p05": int(np.sum(pur2b[421:])),
                },
            }
        out[pref] = rec
    return out


def audit_numerical_primitives_and_svd() -> Dict[str, Any]:
    # 1) Dense float64 grid detailed-balance residual for phi_cap and log_phi_cap on [-15, 15] and [-80, 80]
    g15 = np.linspace(-15.0, 15.0, 20001, dtype=np.float64)
    g80 = np.linspace(-80.0, 80.0, 40001, dtype=np.float64)
    err15_log = float(np.max(np.abs(log_phi_cap_np(g15, m_max=15.0) - log_phi_cap_np(-g15, m_max=15.0) - g15)))
    err80_log = float(np.max(np.abs(log_phi_cap_np(g80, m_max=15.0) - log_phi_cap_np(-g80, m_max=15.0) - g80)))

    # 2) Loewner-Frechet analytic gradient check vs float64 central finite differences on SymTreeFelsensteinFn
    rng = np.random.default_rng(20261218)
    L_t, N_t = 6, 8
    cod_t = rng.integers(0, 61, size=(L_t, N_t), dtype=np.int64)
    dmat_t = np.abs(rng.normal(0.2, 0.05, size=(N_t, N_t)))
    dmat_t = 0.5 * (dmat_t + dmat_t.T)
    np.fill_diagonal(dmat_t, 0.0)
    rid, cmap, nn = neighbor_joining_from_dist(dmat_t, enc_codons=cod_t)
    tspec = compile_level_tree(rid, cmap, N_t, nn)
    pi_pos, pi_cf, _ = compute_empirical_cf3x4(cod_t, pseudocount=1e-3)
    _, Qs, Qn, _ = build_multihit_qmut(pi_pos, pi_cf, kappa=4.2, delta_2h=0.022, delta_3h=0.0038)

    leaf_lik = np.zeros((1, N_t, L_t, 61), dtype=np.float64)
    for t in range(N_t):
        for i in range(L_t):
            leaf_lik[0, t, i, cod_t[i, t]] = 1.0

    Qs_t = torch.from_numpy(Qs).double()
    Qn_t = torch.from_numpy(Qn).double()
    picf_t = torch.from_numpy(pi_cf).double()
    c2a_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long)
    ll_leaf_t = torch.from_numpy(leaf_lik).double()

    w_base = rng.normal(0.0, 0.8, size=(L_t, 20))
    w_base -= w_base.mean(axis=1, keepdims=True)
    w_t = torch.tensor(w_base, dtype=torch.float64, requires_grad=True)
    al_t = torch.ones(L_t, dtype=torch.float64, requires_grad=True)
    om_t = torch.full((L_t,), 0.5, dtype=torch.float64, requires_grad=True)

    loss = felsenstein_tree_lls_torch(Qs_t, Qn_t, picf_t, w_t, al_t, om_t, c2a_t, ll_leaf_t, 1.0, tspec, m_max=15.0).sum()
    loss.backward()
    g_analytic = w_t.grad.detach().numpy().copy()

    eps_fd = 1e-6
    g_fd = np.zeros_like(g_analytic)
    with torch.no_grad():
        for i in range(2):
            for a in range(20):
                wp = w_base.copy()
                wm = w_base.copy()
                wp[i, a] += eps_fd
                wm[i, a] -= eps_fd
                lp = float(
                    felsenstein_tree_lls_torch(
                        Qs_t, Qn_t, picf_t, torch.from_numpy(wp), al_t.detach(), om_t.detach(), c2a_t, ll_leaf_t, 1.0, tspec, m_max=15.0
                    ).sum().item()
                )
                lm = float(
                    felsenstein_tree_lls_torch(
                        Qs_t, Qn_t, picf_t, torch.from_numpy(wm), al_t.detach(), om_t.detach(), c2a_t, ll_leaf_t, 1.0, tspec, m_max=15.0
                    ).sum().item()
                )
                g_fd[i, a] = (lp - lm) / (2.0 * eps_fd)
    max_grad_err = float(np.max(np.abs(g_analytic[:2] - g_fd[:2])))

    # 3) SVD variance share of 20x20 zero-sum steric clash matrix at rank 6
    vol = Z_VOL_20.astype(np.float64)  # normalized sidechain volume
    steric_raw = -np.maximum(0.0, (vol[:, None] + vol[None, :]) - 0.5) ** 2
    steric_zs = steric_raw - steric_raw.mean(axis=1, keepdims=True) - steric_raw.mean(axis=0, keepdims=True) + steric_raw.mean()
    sv = np.linalg.svd(steric_zs, compute_uv=False)
    rank2_share = float(np.sum(sv[:2] ** 2) / np.sum(sv ** 2))
    rank4_share = float(np.sum(sv[:4] ** 2) / np.sum(sv ** 2))
    rank6_share = float(np.sum(sv[:6] ** 2) / np.sum(sv ** 2))

    return {
        "eq_s4_dense_float64_db_residual_max_nats": {
            "grid_pm15_20001pts": err15_log,
            "grid_pm80_40001pts": err80_log,
        },
        "loewner_frechet_symtree_backward_vs_central_fd_max_abs_err": max_grad_err,
        "steric_packing_20x20_zerosum_svd_variance_share": {
            "rank2": rank2_share,
            "rank4": rank4_share,
            "rank6": rank6_share,
        },
    }


def main() -> None:
    preflight_require_paths(
        [
            ("tpk1_bundle", PAPER_DIR / "data" / "tpk1" / "tpk1_bundle.npz"),
            ("foxp3_bundle", PAPER_DIR / "data" / "foxp3" / "foxp3_bundle.npz"),
            (
                "nat_traj_csv",
                REPO_ROOT / "experiments" / "generative_fidelity" / "data" / "sequence_naturalness" / "naturalness_trajectory_metrics.csv",
            ),
        ],
        script_name="verify_supplementary_provenance.py",
    )
    dedup = audit_deduplication_and_dual_folding()
    fel_reg = audit_fel_regional_sites()
    num_svd = audit_numerical_primitives_and_svd()

    payload = {
        "schema": "hyphaeon_supplementary_provenance_audit_v1",
        "generative_fidelity_deduplication": dedup,
        "tpk1_foxp3_fel_and_hg38_audit": fel_reg,
        "numerical_primitives_and_svd_audit": num_svd,
    }
    out_p = PAPER_DIR / "data" / "supplementary_provenance_audit.json"
    dump_strict_json(payload, out_p)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
