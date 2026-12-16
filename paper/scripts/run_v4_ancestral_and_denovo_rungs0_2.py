#!/usr/bin/env python3
"""Run upgraded v4 simulation & foldability checks on TPK1 and FOXP3 (Rungs 0, 1, 2a, 2b):

1. Ancestral-Root Posterior Predictive 64-Species Tree Simulations:
   Root codon sequence sampled per replicate from exact Felsenstein root posterior
   P(c_root,i | Y_i, T, Q_rung) (zero hg38 tip privilege).
2. Unconditioned De Novo Stationary Equilibrium Check (s ~ pi_theta(s)):
   Sequences drawn purely from each rung's Boltzmann stationary distribution with
   ZERO natural sequence input, scored via ESM-2 (650M) float32 masked PLL and
   folded via ESMFold (pLDDT, Kabsch CA RMSD, TM-score vs WT).
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import esm
import numpy as np
import torch
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import wasserstein_distance

PAPER_SCRIPTS = Path(__file__).resolve().parent
DATA_ROOT = PAPER_SCRIPTS.parent / "data"
CACHE_DIR = DATA_ROOT / "esmfold_cache"
DENOVO_TARGETS_JSON = DATA_ROOT / "v4_denovo_fold_targets.json"
OUT_SUMMARY_JSON = DATA_ROOT / "v4_ancestral_and_denovo_rungs0_2.json"

sys.path.insert(0, str(PAPER_SCRIPTS))

from _paper_contracts import (  # noqa: E402
    dump_strict_json,
    preflight_require_paths,
    preserve_legacy_root_sim_update,
)
from run_foldability_benchmark import (  # noqa: E402
    codons_to_aa_str,
    compute_structure_metrics,
    parse_pdb_ca,
    seq_sha16,
)
from run_tpk1_mg94_ladder import (  # noqa: E402
    AA_ORDER,
    CODON_TO_AA_IDX,
    GRANTHAM_MAT,
    TreeNode,
    felsenstein_site_lls,
    parse_newick,
    prepare_tree_arrays,
    simulate_branch_codon_gillespie,
)
from run_v4_staged_rungs0_2 import build_v4_site_ctmc, infer_esm2_masked6_float32  # noqa: E402
from verify_locked_v4_primitives import build_multihit_qmut, compute_empirical_cf3x4  # noqa: E402


def compute_exact_root_posteriors(
    Q_batch: np.ndarray,
    pi_batch: np.ndarray,
    c_tree: float,
    postorder: List[TreeNode],
    leaf_lik: Dict[int, np.ndarray],
    children_map: Dict[int, List[Tuple[int, int]]],
    branch_lengths: np.ndarray,
) -> np.ndarray:
    """Compute exact sitewise root codon posterior distributions P(c_root,i | Y_i, T) [L, 61]."""
    from run_tpk1_mg94_ladder import compute_branch_probs_batch

    L = Q_batch.shape[0]
    P_all = compute_branch_probs_batch(Q_batch, pi_batch, c_tree * branch_lengths)  # [L, B, 61, 61]
    liks: Dict[int, np.ndarray] = {}

    for nd in postorder:
        nid = nd.nid
        ch_list = children_map[nid]
        if not ch_list:
            liks[nid] = leaf_lik[nid]
        else:
            acc = np.ones((L, 61), dtype=np.float64)
            for ch_nid, eid in ch_list:
                msg = np.einsum("lij,lj->li", P_all[:, eid, :, :], liks[ch_nid])
                acc *= np.maximum(msg, 1e-300)
            mx = np.maximum(np.max(acc, axis=1, keepdims=True), 1e-300)
            liks[nid] = acc / mx

    root_nid = postorder[-1].nid
    post = pi_batch * liks[root_nid]
    post_sum = np.sum(post, axis=1, keepdims=True)
    post = np.where(post_sum > 0.0, post / np.maximum(post_sum, 1e-300), pi_batch)
    post /= np.sum(post, axis=1, keepdims=True)
    return post


def evaluate_ancestral_root_simulation(
    root: TreeNode,
    enc_taxa: List[str],
    true_codons: np.ndarray,
    c_tree: float,
    Q_batch: np.ndarray,
    root_posterior: np.ndarray,
    anc_map_aa: np.ndarray,
    n_reps: int = 8,
) -> dict:
    """Simulate 64-species alignments from exact ancestral root posterior draws (0 hg38 tip privilege)."""
    true_cod = true_codons.T  # [64, L]
    true_aas = np.where(true_cod < 61, CODON_TO_AA_IDX[np.minimum(true_cod, 60)], 20)
    L = true_codons.shape[0]

    def aa_stats_vs_ref(aa_mat: np.ndarray, ref_aa: np.ndarray):
        neffs, divs, granthams = [], [], []
        for i in range(L):
            col = aa_mat[:, i]
            col = col[col < 20]
            if len(col) < 2:
                continue
            cnt = np.bincount(col, minlength=20).astype(np.float64)
            p = cnt / cnt.sum()
            nz = p[p > 0]
            neffs.append(float(np.exp(-np.sum(nz * np.log(nz)))))
            m = len(col)
            divs.append(float(1.0 - np.sum(cnt * (cnt - 1)) / (m * (m - 1))))
            dcol = col[col != ref_aa[i]]
            if len(dcol) > 0:
                granthams.append(float(np.mean(GRANTHAM_MAT[ref_aa[i], dcol])))
        valid_m = aa_mat < 20
        id_ref = float(np.mean((aa_mat == ref_aa[None, :])[valid_m]))
        return id_ref, float(np.mean(divs)), np.array(neffs), float(np.mean(granthams)) if granthams else 0.0

    def cod_div(cod_mat: np.ndarray) -> float:
        divs = []
        for i in range(L):
            col = cod_mat[:, i]
            col = col[col < 61]
            if len(col) < 2:
                continue
            cnt = np.bincount(col, minlength=61).astype(np.float64)
            m = len(col)
            divs.append(float(1.0 - np.sum(cnt * (cnt - 1)) / (m * (m - 1))))
        return float(np.mean(divs))

    obs_id_anc, obs_aa_div, obs_neff, obs_gran_anc = aa_stats_vs_ref(true_aas, anc_map_aa)
    obs_cod_div = cod_div(true_cod)

    jsds, neff_w1s, ids_anc, aa_divs, cod_divs, grans = [], [], [], [], [], []
    eps = 1e-4
    for rep in range(n_reps):
        rng = np.random.default_rng(8800 + rep)
        c_root_draw = np.array([int(rng.choice(61, p=root_posterior[i])) for i in range(L)], dtype=np.int64)
        a_root_draw = CODON_TO_AA_IDX[c_root_draw]

        leaves: Dict[str, np.ndarray] = {}
        sim_stack = [(root, c_root_draw)]
        while sim_stack:
            nd, c_anc = sim_stack.pop()
            if not nd.children:
                leaves[nd.name] = c_anc
                continue
            for ch in reversed(nd.children):
                c_ch, _, _ = simulate_branch_codon_gillespie(c_anc, c_tree * ch.length, Q_batch, rng)
                sim_stack.append((ch, c_ch))
        sim_cod = np.stack([leaves[t] for t in enc_taxa], axis=0)
        sim_aa = CODON_TO_AA_IDX[sim_cod]
        s_id, s_aadiv, s_neff, s_gran = aa_stats_vs_ref(sim_aa, a_root_draw)

        jsd_list = []
        for i in range(L):
            tc = true_aas[:, i]
            tc = tc[tc < 20]
            pt = np.bincount(tc, minlength=20).astype(np.float64) + eps
            pt /= pt.sum()
            ps = np.bincount(sim_aa[:, i], minlength=20).astype(np.float64) + eps
            ps /= ps.sum()
            m = 0.5 * (pt + ps)
            jsd_list.append(float(0.5 * np.sum(pt * np.log(pt / m)) + 0.5 * np.sum(ps * np.log(ps / m))))

        jsds.append(float(np.mean(jsd_list)))
        neff_w1s.append(float(wasserstein_distance(obs_neff, s_neff)))
        ids_anc.append(s_id)
        aa_divs.append(s_aadiv)
        cod_divs.append(cod_div(sim_cod))
        grans.append(s_gran)

    return {
        "seeding": "exact_felsenstein_ancestral_root_posterior",
        "n_reps": n_reps,
        "true_ref_vs_ancestral_map": {
            "id_to_anc_root": obs_id_anc,
            "mean_pairwise_aa_div": obs_aa_div,
            "mean_pairwise_codon_div": obs_cod_div,
            "mean_grantham_from_anc_root": obs_gran_anc,
        },
        "mean_site_jsd": float(np.mean(jsds)),
        "neff_wasserstein": float(np.mean(neff_w1s)),
        "mean_id_to_sampled_root": float(np.mean(ids_anc)),
        "mean_pairwise_aa_div": float(np.mean(aa_divs)),
        "mean_pairwise_codon_div": float(np.mean(cod_divs)),
        "mean_grantham_from_sampled_root": float(np.mean(grans)),
    }


def get_or_fit_fel_params(
    prefix: str,
    Q_syn_g: np.ndarray,
    Q_nsyn_g: np.ndarray,
    pi_cf: np.ndarray,
    w_esm: np.ndarray,
    c_tree_0: float,
    omega_0: float,
    beta_2a: float,
    c_tree_2a: float,
    omega_e_2a: float,
    postorder,
    leaf_lik,
    children_map,
    branch_lengths,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache_p = DATA_ROOT / prefix / f"{prefix}_v4_fel_site_params.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        return z["alphas1"], z["omegas1"], z["alphas2b"], z["omega_es2b"]

    L = w_esm.shape[0]
    zero_w = np.zeros(20, dtype=np.float64)
    alphas1, omegas1 = np.ones(L), np.full(L, omega_0)
    alphas2b, omega_es2b = np.ones(L), np.full(L, omega_e_2a)

    for i in range(L):
        sl = slice(i, i + 1)

        def nll_1(p_arr):
            a = math.exp(float(np.clip(p_arr[0], -8, 4)))
            om = math.exp(float(np.clip(p_arr[1], -8, 4)))
            Qi, pii = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, zero_w, 0.0, a, om)
            return -float(felsenstein_site_lls(Qi[None], pii[None], c_tree_0, postorder, leaf_lik, children_map, branch_lengths, sl)[0])

        r1 = minimize(nll_1, [0.0, math.log(max(omega_0, 0.05))], method="Nelder-Mead", options={"maxiter": 65, "xatol": 1e-3, "fatol": 1e-3})
        alphas1[i] = math.exp(float(np.clip(r1.x[0], -8, 4)))
        omegas1[i] = math.exp(float(np.clip(r1.x[1], -8, 4)))

        def nll_2b(p_arr):
            a = math.exp(float(np.clip(p_arr[0], -8, 4)))
            oe = math.exp(float(np.clip(p_arr[1], -8, 4)))
            Qi, pii = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, w_esm[i], beta_2a, a, oe)
            return -float(felsenstein_site_lls(Qi[None], pii[None], c_tree_2a, postorder, leaf_lik, children_map, branch_lengths, sl)[0])

        r2b = minimize(nll_2b, [0.0, math.log(max(omega_e_2a, 0.05))], method="Nelder-Mead", options={"maxiter": 65, "xatol": 1e-3, "fatol": 1e-3})
        alphas2b[i] = math.exp(float(np.clip(r2b.x[0], -8, 4)))
        omega_es2b[i] = math.exp(float(np.clip(r2b.x[1], -8, 4)))

    np.savez_compressed(cache_p, alphas1=alphas1, omegas1=omegas1, alphas2b=alphas2b, omega_es2b=omega_es2b)
    return alphas1, omegas1, alphas2b, omega_es2b


def run_prep_and_ancestral(n_denovo: int = 6):
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().float().to(device)
    batch_converter = alphabet.get_batch_converter()
    aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in AA_ORDER], dtype=torch.long, device=device)
    mask_idx = alphabet.mask_idx

    ancestral_out = {}
    unique_targets = {}
    denovo_records = {"tpk1": {}, "foxp3_forkhead": {}}

    for prefix in ("tpk1", "foxp3"):
        gdir = DATA_ROOT / prefix
        npz = np.load(gdir / f"{prefix}_bundle.npz")
        meta = json.loads((gdir / f"{prefix}_meta.json").read_text())
        v4_j = json.loads((gdir / f"{prefix}_v4_rungs0_2.json").read_text())
        k4_z = np.load(gdir / f"{prefix}_v4_k4_esm2.npz")

        enc_codons = npz["enc_codons"].astype(np.int64)
        L = enc_codons.shape[0]
        w_esm = k4_z["w_esm"].astype(np.float64)
        pi_pos, pi_cf = compute_empirical_cf3x4(enc_codons)

        dna = v4_j["dna_mutation_mle"]
        _, Q_syn_g, Q_nsyn_g, _ = build_multihit_qmut(pi_pos, pi_cf, float(dna["kappa"]), float(dna["delta_2h"]), float(dna["delta_3h"]))

        r0_bio = v4_j["rungs"]["Rung0_MG94_MultiHit"]["biology"]
        r2a_bio = v4_j["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]
        c_tree_0, omega_0 = float(r0_bio["c_tree"]), float(r0_bio["omega"])
        beta_2a, c_tree_2a, omega_e_2a = float(r2a_bio["beta_0"]), float(r2a_bio["c_tree"]), float(r2a_bio["omega_e"])

        root, postorder = parse_newick(meta["enc_newick"])
        _, leaf_lik, children_map, branch_lengths = prepare_tree_arrays(postorder, meta["enc_taxa"], enc_codons)

        alphas1, omegas1, alphas2b, omega_es2b = get_or_fit_fel_params(
            prefix, Q_syn_g, Q_nsyn_g, pi_cf, w_esm, c_tree_0, omega_0, beta_2a, c_tree_2a, omega_e_2a,
            postorder, leaf_lik, children_map, branch_lengths,
        )

        zero_w = np.zeros(20, dtype=np.float64)
        Q0, pi0 = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, zero_w, 0.0, 1.0, omega_0)
        Q0_b = np.repeat(Q0[None, :, :], L, axis=0)
        pi0_b = np.repeat(pi0[None, :], L, axis=0)

        Q1_b, pi1_b = np.zeros((L, 61, 61)), np.zeros((L, 61))
        Q2a_b, pi2a_b = np.zeros((L, 61, 61)), np.zeros((L, 61))
        Q2b_b, pi2b_b = np.zeros((L, 61, 61)), np.zeros((L, 61))
        for i in range(L):
            Q1_b[i], pi1_b[i] = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, zero_w, 0.0, alphas1[i], omegas1[i])
            Q2a_b[i], pi2a_b[i] = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, w_esm[i], beta_2a, 1.0, omega_e_2a)
            Q2b_b[i], pi2b_b[i] = build_v4_site_ctmc(Q_syn_g, Q_nsyn_g, pi_cf, w_esm[i], beta_2a, alphas2b[i], omega_es2b[i])

        # Use Rung 2a posterior MAP amino-acid sequence as the fixed ancestral reference for observed alignment stats
        post_2a = compute_exact_root_posteriors(Q2a_b, pi2a_b, c_tree_2a, postorder, leaf_lik, children_map, branch_lengths)
        anc_map_aa = CODON_TO_AA_IDX[np.argmax(post_2a, axis=1)]

        ancestral_out[prefix] = {}
        for rname, Qb, pib, ct in [
            ("Rung0_MG94_MultiHit", Q0_b, pi0_b, c_tree_0),
            ("Rung1_MG94_MultiHit_FEL", Q1_b, pi1_b, c_tree_0),
            ("Rung2a_Dispersed_ESM2_CapHB", Q2a_b, pi2a_b, c_tree_2a),
            ("Rung2b_Dispersed_ESM2_ExcessFEL", Q2b_b, pi2b_b, c_tree_2a),
        ]:
            post_r = compute_exact_root_posteriors(Qb, pib, ct, postorder, leaf_lik, children_map, branch_lengths)
            sim_r = evaluate_ancestral_root_simulation(root, meta["enc_taxa"], enc_codons, ct, Qb, post_r, anc_map_aa, n_reps=8)
            ancestral_out[prefix][rname] = sim_r
            print(
                f"[{prefix.upper()} Ancestral-Root Sim] {rname:34s}: JSD={sim_r['mean_site_jsd']:.4f} | "
                f"Gran={sim_r['mean_grantham_from_sampled_root']:.3f} (obs={sim_r['true_ref_vs_ancestral_map']['mean_grantham_from_anc_root']:.3f}) | "
                f"AA_div={sim_r['mean_pairwise_aa_div']:.4f}",
                flush=True,
            )

        # De novo stationary equilibrium draws s ~ pi_theta(s) (0 natural sequence copied!)
        region_key = "tpk1" if prefix == "tpk1" else "foxp3_forkhead"
        sl_fold = slice(0, L) if prefix == "tpk1" else slice(336, 421)
        wt_seq_fold = codons_to_aa_str(enc_codons[sl_fold, 0])
        wt_sha = seq_sha16(wt_seq_fold)
        unique_targets[wt_sha] = {"sha16": wt_sha, "seq": wt_seq_fold, "region": region_key}

        wt_lp = infer_esm2_masked6_float32(model, batch_converter, aa_tok_ids, mask_idx, wt_seq_fold, device)
        wt_pll = float(np.mean([wt_lp[idx, AA_ORDER.index(ch)] for idx, ch in enumerate(wt_seq_fold)]))

        denovo_records[region_key]["wt"] = {"seq": wt_seq_fold, "sha16": wt_sha, "esm2_pll": wt_pll}

        # Note Rung 0 & Rung 1 share exact equilibrium pi0_b; Rung 2a & Rung 2b share exact equilibrium pi2a_b!
        for eq_name, pib in [("Rung0_and_1_Flat_CF3x4", pi0_b), ("Rung2a_and_2b_Dispersed_ESM2_Boltzmann", pi2a_b)]:
            rng_eq = np.random.default_rng(202604 if "Flat" in eq_name else 202605)
            samples = []
            for s_i in range(n_denovo):
                c_draw = np.array([int(rng_eq.choice(61, p=pib[pos])) for pos in range(L)], dtype=np.int64)
                seq_fold = codons_to_aa_str(c_draw[sl_fold])
                h = seq_sha16(seq_fold)
                unique_targets[h] = {"sha16": h, "seq": seq_fold, "region": region_key}
                lp = infer_esm2_masked6_float32(model, batch_converter, aa_tok_ids, mask_idx, seq_fold, device)
                pll = float(np.mean([lp[idx, AA_ORDER.index(ch)] for idx, ch in enumerate(seq_fold)]))
                seq_id_wt = float(sum(a == b for a, b in zip(seq_fold, wt_seq_fold)) / len(wt_seq_fold))
                samples.append({"rep": s_i, "seq": seq_fold, "sha16": h, "seq_id_to_wt": seq_id_wt, "esm2_pll": pll})
            denovo_records[region_key][eq_name] = samples
            print(
                f"[{region_key.upper()} DeNovo s~pi] {eq_name:40s}: mean_SeqID_to_WT={np.mean([x['seq_id_to_wt'] for x in samples]):.3f} | "
                f"mean_ESM2_PLL={np.mean([x['esm2_pll'] for x in samples]):.3f} (WT={wt_pll:.3f})",
                flush=True,
            )

    payload = {
        "elapsed_prep_sec": round(time.time() - t0, 1),
        "ancestral_root_simulations": ancestral_out,
        "denovo_records": denovo_records,
        "unique_fold_targets": list(unique_targets.values()),
    }
    dump_strict_json(payload, DENOVO_TARGETS_JSON)
    print(f"\nSaved {DENOVO_TARGETS_JSON} ({len(unique_targets)} unique fold targets) in {payload['elapsed_prep_sec']}s", flush=True)


def run_score_denovo():
    preflight_require_paths(
        [("denovo_targets_json", DENOVO_TARGETS_JSON), ("esmfold_pdb_cache_dir", CACHE_DIR)],
        script_name="run_v4_ancestral_and_denovo_rungs0_2.py",
        note="Run --stage prep_and_ancestral and populate paper/data/esmfold_cache/*.pdb before --stage score_denovo.",
    )
    payload = json.loads(DENOVO_TARGETS_JSON.read_text(encoding="utf-8"))
    denovo = payload["denovo_records"]
    req_pdbs = []
    for region_key, groups in denovo.items():
        req_pdbs.append((f"{region_key}_wt_pdb", CACHE_DIR / f"{groups['wt']['sha16']}.pdb"))
        for eq_name, samples in groups.items():
            if eq_name == "wt":
                continue
            for idx_s, s in enumerate(samples):
                req_pdbs.append((f"{region_key}_{eq_name}_{idx_s}_pdb", CACHE_DIR / f"{s['sha16']}.pdb"))
    preflight_require_paths(req_pdbs, script_name="run_v4_ancestral_and_denovo_rungs0_2.py")
    scored_denovo = {}

    for region_key, groups in denovo.items():
        wt_info = groups["wt"]
        wt_pdb = (CACHE_DIR / f"{wt_info['sha16']}.pdb").read_text()
        wt_coords, wt_plddt, _ = parse_pdb_ca(wt_pdb)
        scored_denovo[region_key] = {
            "wt": {
                "len": len(wt_info["seq"]),
                "mean_plddt": float(np.mean(wt_plddt)),
                "esm2_pll": wt_info["esm2_pll"],
            },
            "equilibria": {},
        }
        for eq_name, samples in groups.items():
            if eq_name == "wt":
                continue
            per_s = []
            for s in samples:
                pdb_txt = (CACHE_DIR / f"{s['sha16']}.pdb").read_text()
                coords, plddts, _ = parse_pdb_ca(pdb_txt)
                m = compute_structure_metrics(s["seq"], wt_info["seq"], coords, plddts, wt_coords)
                m["esm2_pll"] = s["esm2_pll"]
                per_s.append(m)
            scored_denovo[region_key]["equilibria"][eq_name] = {
                "n_samples": len(per_s),
                "mean_seq_id_to_wt": float(np.mean([x["seq_identity"] for x in per_s])),
                "mean_plddt": float(np.mean([x["mean_plddt"] for x in per_s])),
                "std_plddt": float(np.std([x["mean_plddt"] for x in per_s])),
                "mean_ca_rmsd": float(np.mean([x["ca_rmsd"] for x in per_s])),
                "std_ca_rmsd": float(np.std([x["ca_rmsd"] for x in per_s])),
                "mean_tm_score": float(np.mean([x["tm_score"] for x in per_s])),
                "frac_folded_tm_ge_07": float(np.mean([x["tm_score"] >= 0.7 for x in per_s])),
                "mean_esm2_pll": float(np.mean([x["esm2_pll"] for x in per_s])),
                "samples": per_s,
            }
            eq_s = scored_denovo[region_key]["equilibria"][eq_name]
            print(
                f"[{region_key.upper()} DeNovo ESMFold] {eq_name:40s}: SeqID={eq_s['mean_seq_id_to_wt']:.3f} | "
                f"pLDDT={eq_s['mean_plddt']:.2f}+-{eq_s['std_plddt']:.2f} | RMSD={eq_s['mean_ca_rmsd']:.2f}A | "
                f"TM={eq_s['mean_tm_score']:.3f} (TM>=0.7: {eq_s['frac_folded_tm_ge_07']*100:.0f}%) | PLL={eq_s['mean_esm2_pll']:.3f}",
                flush=True,
            )

    # Idempotently update {tpk1,foxp3}_v4_rungs0_2.json without overwriting simulation_64taxa_hg38_root_legacy (R17)!
    anc = payload["ancestral_root_simulations"]
    for prefix in ("tpk1", "foxp3"):
        p_json = DATA_ROOT / prefix / f"{prefix}_v4_rungs0_2.json"
        d = json.loads(p_json.read_text(encoding="utf-8"))
        for rname, sim_anc in anc[prefix].items():
            d["rungs"][rname] = preserve_legacy_root_sim_update(d["rungs"][rname], sim_anc)
        region_key = "tpk1" if prefix == "tpk1" else "foxp3_forkhead"
        d["denovo_equilibrium_foldability"] = scored_denovo[region_key]
        dump_strict_json(d, p_json)

    final_out = {
        "ancestral_root_simulations": anc,
        "denovo_equilibrium_foldability": scored_denovo,
    }
    dump_strict_json(final_out, OUT_SUMMARY_JSON)
    print(f"\nSAVED {OUT_SUMMARY_JSON} and updated {{tpk1,foxp3}}_v4_rungs0_2.json!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["prep_and_ancestral", "score_denovo"])
    args = parser.parse_args()
    if args.stage == "prep_and_ancestral":
        run_prep_and_ancestral(n_denovo=6)
    else:
        run_score_denovo()


if __name__ == "__main__":
    main()
