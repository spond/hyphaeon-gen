#!/usr/bin/env python3
"""Benchmark 3C (workstation): Head-to-Head vs. viral-dasm (Haddox et al. 2026).

Evaluates Zero-Shot Cross-Domain HyphAeon-Gen v4 (trained 100% on mammalian TOGA alignments ->
tested zero-shot on SARS-CoV-2 Spike!) on the 200-sequence pre2023 (2019-2022) and 250-sequence
2019_2025 public Spike codon alignments (~68,000x-85,000x smaller than viral-dasm's 17M-genome UShER tree):
  1. Exact 200- and 250-taxon Spike Felsenstein Tree Log-Likelihoods + BIC across Rungs 0, 1 (FEL),
     2a (+K4 Dispersed ESM-2), 2b (+K4 ESM-2 + ExcessFEL), 3 (HyphAeon-Gen v4 Site Zero-Shot),
     and Rung 4 Hobolth-Stone coupled path-integral cherry gain.
  2. Zero-shot diversifying Spike sites flagged by Rung 3 (omega_i > 1) mapped to Spike structural domains.
  3. Full 4-homolog DMS cell-entry benchmark (Delta, BA.1, XBB.1.5, KP.3.1.1; 26,159 mutations total)
     with ZERO parameter fitting on DMS:
       - Overall, single_nt, unseen multi_nt, and min_count >= 10 strata
       - Domain stratification across NTD (1-305), RBD (319-541), SD1/SD2 (542-685), and S2 (686-1273)
       - Founder-background-specific Rung 4 Delta E_clade across clade shifts & L455F (F456 vs L456)
       - Side-by-side against ESM-2, hyphy-3 ESM-FEL, 0-param EB count smoothers, dasm_site_mean, and DASM (17M).
"""

import argparse
import json
import math
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from shared_m4_v4_helpers import (  # noqa: E402
    compile_newick_to_level_tree,
    evaluate_full_tree_ladder_and_hs,
    infer_v4_landscape,
    load_v4_models_offline,
)
from v4_primitives import AA_ORDER, AA_TO_IDX, UnifiedRung4Head, log_phi_cap_np  # noqa: E402

DOMAINS = [
    ("NTD", 1, 305),
    ("RBD", 319, 541),
    ("SD1/SD2", 542, 685),
    ("S2", 686, 1273),
]

HOMOLOGS = [
    ("Delta", "21J"),
    ("BA.1", "21K"),
    ("XBB.1.5", "23A"),
    ("KP.3.1.1", "24E"),
]


def spike_domain_for_site(site_1based: int) -> str:
    for dname, lo, hi in DOMAINS:
        if lo <= site_1based <= hi:
            if dname == "RBD" and 438 <= site_1based <= 508:
                return "RBD (RBM)"
            return dname
    return "Linker_306_318"


def log_hb_unbounded(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    pos = x > 1e-7
    neg = x < -1e-7
    xp, xn = x[pos], x[neg]
    out[pos] = np.log(xp) - np.log1p(-np.exp(-xp))
    out[neg] = np.log(-xn) + xn - np.log1p(-np.exp(xn))
    return out


def eval_corr(scores: np.ndarray, target: np.ndarray) -> Tuple[float, float, int]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    mask = np.isfinite(s) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3 or np.std(s[mask]) == 0.0 or np.std(y[mask]) == 0.0:
        return (float("nan"), float("nan"), n)
    r = float(stats.pearsonr(s[mask], y[mask])[0])
    rho = float(stats.spearmanr(s[mask], y[mask])[0])
    return (r, rho, n)


def lookup_2d_delta(mat: np.ndarray, sites: np.ndarray, paas: np.ndarray, maas: np.ndarray) -> np.ndarray:
    out = np.full(len(sites), np.nan, dtype=np.float64)
    for idx, (s, p, m) in enumerate(zip(sites, paas, maas)):
        pi = AA_TO_IDX.get(str(p))
        mi = AA_TO_IDX.get(str(m))
        if pi is not None and mi is not None:
            out[idx] = float(mat[int(s) - 1, mi] - mat[int(s) - 1, pi])
    return out


def build_clade_founder_r4_fields(
    founder_seq_str: str,
    land: dict,
    use_eta_ij_gate: bool = False,
) -> Tuple[np.ndarray, float, float]:
    """Compute founder-background local Potts field w_loc_clade [1273, 20], U(s_clade), and E(s_clade)."""
    L = land["L_core"]
    assert len(founder_seq_str) == L
    aa_seq = np.array([AA_TO_IDX[ch] for ch in founder_seq_str], dtype=np.int64)
    w_r3 = land.get("w_r4_unary", land["w_r3"])
    eta_r3 = land["eta_i"]
    nbrs = land["nbrs"]
    w_loc = w_r3.copy()
    u2 = 0.0
    for i in range(L):
        ai = int(aa_seq[i])
        for j, Jm in nbrs[i]:
            g_ij = float(eta_r3[i] * eta_r3[j]) if use_eta_ij_gate else 1.0
            col = g_ij * Jm[:, int(aa_seq[j])]
            w_loc[i] += col
            u2 += 0.5 * float(col[ai])
    u_clade = float(np.sum(w_r3[np.arange(L), aa_seq])) + u2
    e_clade = float(
        UnifiedRung4Head.apply_stability_cliff_np(
            u_clade, land["u_thresh"], float(L), land["kappa_glob"], land["sigma_glob"]
        )
    )
    return w_loc, u_clade, e_clade


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--r3-ckpt", type=str, required=True)
    parser.add_argument("--r4-ckpt", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--hs-bridges", type=int, default=48)
    args = parser.parse_args()

    t_all = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Benchmark 3C: viral-dasm Head-to-Head] Running on {device}...", flush=True)

    r3_model, r4_head, cal, m_max = load_v4_models_offline(args.r3_ckpt, args.r4_ckpt, device)
    z = np.load(args.bundle, allow_pickle=False)
    meta = json.loads(bytes(z["meta_json_bytes"]).decode("utf-8"))

    founders_aa: Dict[str, str] = meta["founders_aa"]
    wuhan_seq = founders_aa["19A"]
    kp311_seq = founders_aa["24E"]
    founder_esm2 = {
        code: z[f"founder_esm2_{code}"].astype(np.float64)
        for code in ["19A", "21J", "21K", "21L", "23A", "24A", "24E"]
    }

    landscapes: Dict[str, dict] = {}
    fitted_by_tag: Dict[str, dict] = {}
    tree_ll_summary: Dict[str, dict] = {}
    diversifying_sites_by_tag: Dict[str, dict] = {}

    for tag in ["pre2023", "2019_2025"]:
        tt = time.time()
        p = f"{tag}_"
        ameta = meta["alignments"][tag]
        enc_cod = z[p + "enc_codons"].astype(np.int64)
        enc_aa = z[p + "enc_aas"].astype(np.int64)
        dmat = z[p + "dist_mat"].astype(np.float64)
        f_esm = z[p + "f_esm"].astype(np.float32)
        sig_esm = z[p + "sigma_esm"].astype(np.float32)
        e_src, e_dst, e_rev, e_feat = z[p + "edge_src"], z[p + "edge_dst"], z[p + "edge_rev"], z[p + "edge_feat"]

        print(f"\n==================== Spike Alignment: {tag} (N={len(ameta['taxa'])}, L=1273) ====================", flush=True)
        tree_spec = compile_newick_to_level_tree(ameta["newick_nt"], ameta["taxa"])
        land = infer_v4_landscape(
            enc_cod, enc_aa, dmat, f_esm, sig_esm, e_src, e_dst, e_rev, e_feat,
            r3_model, r4_head, cal, m_max, device,
        )
        ladder_sum, fitted = evaluate_full_tree_ladder_and_hs(
            enc_cod, dmat, tree_spec, land, cal, m_max, device, n_hs_bridges=args.hs_bridges
        )
        landscapes[tag] = land
        fitted_by_tag[tag] = fitted
        tree_ll_summary[tag] = {
            **ladder_sum,
            "k4_medoid_taxa": ameta["medoid_taxa"],
            "elapsed_sec": round(time.time() - tt, 2),
        }
        print(
            f"  [Spike TreeLogL {tag}] R0(5p)={ladder_sum['Rung0_MG94_MultiHit_5p']['logL']:.2f} (BIC={ladder_sum['Rung0_MG94_MultiHit_5p']['BIC']:.1f}) | "
            f"R1_FEL={ladder_sum['Rung1_FEL']['logL']:.2f} (BIC={ladder_sum['Rung1_FEL']['BIC']:.1f}) | "
            f"R2a(6p)={ladder_sum['Rung2a_K4_ESM2']['logL']:.2f} (BIC={ladder_sum['Rung2a_K4_ESM2']['BIC']:.1f}) | "
            f"R2b_ExFEL={ladder_sum['Rung2b_K4_ESM2_ExcessFEL']['logL']:.2f} | "
            f"R3_ZS(1p)={ladder_sum['Rung3_HyphAeonGen_v4_ZeroShot']['logL_1p_locked_qmut']:.2f} "
            f"(BIC={ladder_sum['Rung3_HyphAeonGen_v4_ZeroShot']['BIC_1p_locked_qmut']:.1f}, Qml={ladder_sum['Rung3_HyphAeonGen_v4_ZeroShot']['logL_5p_dataset_qmut']:.2f}) | "
            f"R4_HS_gain={ladder_sum['Rung4_HyphAeonGen_v4_ZeroShot_HobolthStone']['r4_hobolth_stone_delta_total_nats']:+.2f} nats",
            flush=True,
        )

        # Zero-shot diversifying sites flagged by Rung 3 (omega_r3 > 1.0001)
        om_r3 = land["omega_r3"]
        al_r3 = land["alpha_r3"]
        eta_r3 = land["eta_i"]
        beta_r3 = land["beta_i"]
        div_idx = np.nonzero(om_r3 > 1.0001)[0]
        div_idx_sorted = div_idx[np.argsort(-om_r3[div_idx])]
        domain_counts = {}
        site_records = []
        for idx0 in div_idx_sorted.tolist():
            s1 = idx0 + 1
            dom = spike_domain_for_site(s1)
            domain_counts[dom] = domain_counts.get(dom, 0) + 1
            # Count distinct amino acids observed in the public alignment at this column
            obs_aas = sorted({AA_ORDER[int(a)] for a in enc_aa[idx0] if int(a) < 20})
            site_records.append({
                "spike_site": s1,
                "domain": dom,
                "wuhan_aa": wuhan_seq[idx0],
                "kp311_aa": kp311_seq[idx0],
                "observed_aas_in_msa": "".join(obs_aas),
                "n_distinct_aas": len(obs_aas),
                "omega_i": round(float(om_r3[idx0]), 5),
                "alpha_i": round(float(al_r3[idx0]), 5),
                "alpha_times_omega": round(float(al_r3[idx0] * om_r3[idx0]), 5),
                "eta_i": round(float(eta_r3[idx0]), 5),
                "beta_i": round(float(beta_r3[idx0]), 5),
            })
        diversifying_sites_by_tag[tag] = {
            "n_sites_omega_gt_1p0001": len(site_records),
            "n_sites_omega_gt_1p05": int(np.sum(om_r3 > 1.05)),
            "n_sites_omega_gt_1p20": int(np.sum(om_r3 > 1.20)),
            "domain_breakdown": domain_counts,
            "top_30_sites": site_records[:30],
            "all_flagged_sites": site_records,
        }
        print(
            f"  [Rung 3 Zero-Shot Diversifying Sites ({tag})] {len(site_records)} sites with omega_i > 1 "
            f"({int(np.sum(om_r3 > 1.05))} > 1.05, {int(np.sum(om_r3 > 1.20))} > 1.20) | domains={domain_counts} | "
            f"top5={[(r['spike_site'], r['wuhan_aa']+str(r['spike_site'])+r['kp311_aa'], r['domain'], round(r['omega_i'],3)) for r in site_records[:5]]}",
            flush=True,
        )

    # Precompute Rung 4 founder-background fields (raw & 0-parameter Rung-3 eta_i*eta_j depth-gated) for each clade & tag
    r4_clade_fields: Dict[str, Dict[str, Tuple[np.ndarray, float, float]]] = {"pre2023": {}, "2019_2025": {}}
    r4_eb_clade_fields: Dict[str, Dict[str, Tuple[np.ndarray, float, float]]] = {"pre2023": {}, "2019_2025": {}}
    for tag in ["pre2023", "2019_2025"]:
        for code in ["21J", "21K", "23A", "24E", "23A_F456L"]:
            r4_clade_fields[tag][code] = build_clade_founder_r4_fields(founders_aa[code], landscapes[tag], use_eta_ij_gate=False)
            r4_eb_clade_fields[tag][code] = build_clade_founder_r4_fields(founders_aa[code], landscapes[tag], use_eta_ij_gate=True)

    # Load hyphy3 reference arrays
    hyphy_ref = {}
    for tag in ["pre2023", "2019_2025"]:
        hm = meta["hyphy3"][tag]
        ef_ord = np.argsort(np.asarray(hm["esmfel_site"], dtype=int))
        fl_ord = np.argsort(np.asarray(hm["fel_site"], dtype=int))
        fl_a = np.asarray(hm["fel_alpha"], dtype=np.float64)[fl_ord]
        fl_b = np.asarray(hm["fel_beta"], dtype=np.float64)[fl_ord]
        hyphy_ref[tag] = {
            "beta_0": float(hm["esmfel_beta_0"]),
            "omega_e": np.asarray(hm["esmfel_omega_e"], dtype=np.float64)[ef_ord],
            "fel_log_omega": np.log((fl_b + 1e-3) / (fl_a + 1e-3)),
            "forecast_mat": z[f"{tag}_hyphy3_forecast_mat"].astype(np.float64),
        }

    # Evaluate within-clade DMS correlations (all, single_nt, multi_nt, min10) + domain stratification
    within_clade_rows: List[dict] = []
    # Include upstream published rows from predictor_correlations.csv
    for r in meta["predictor_correlations"]:
        within_clade_rows.append({
            "homolog": r["homolog"],
            "clade": {"Delta": "21J", "BA.1": "21K", "XBB.1.5": "23A", "KP.3.1.1": "24E"}[r["homolog"]],
            "predictor": r["predictor"],
            "category": "viral_dasm_upstream",
            "stratum": r["stratum"],
            "pearson_r": float(r["pearson_r"]),
            "spearman_rho": float(r["spearman_rho"]),
            "n_mutations": int(r["n_mutations"]),
        })

    domain_rows: List[dict] = []
    min10_rows: List[dict] = []
    clade_feature_cache: Dict[str, Tuple[pd.DataFrame, Dict[str, np.ndarray]]] = {}

    for hom, clade in HOMOLOGS:
        df = pd.DataFrame(meta["dms_tables"][hom])
        sites = df["aa_site"].to_numpy(dtype=int)
        idx0 = sites - 1
        paas = df["parent_aa"].astype(str).to_numpy()
        maas = df["mutant_aa"].astype(str).to_numpy()
        y = df["dms_cell_entry"].to_numpy(dtype=np.float64)

        dh_founder = lookup_2d_delta(founder_esm2[clade], sites, paas, maas)
        dh_wuhan = lookup_2d_delta(founder_esm2["19A"], sites, paas, maas)

        # Compute exact dasm_site_mean_local for domain stratification (mean dasm across single_nt per site)
        snt_df = df[df["stratum"] == "single_nt"]
        smean_map = snt_df.groupby("aa_site")["dasm"].mean().to_dict()
        dasm_smean_vec = np.array([smean_map.get(int(s), np.nan) for s in sites], dtype=np.float64)

        feats: Dict[str, Tuple[str, np.ndarray]] = {
            "dasm_17M_neural": ("viral_dasm_17M", df["dasm"].to_numpy(dtype=np.float64)),
            "dasm_site_mean_17M": ("viral_dasm_17M", dasm_smean_vec),
            "full_tree_counts_17M": ("non_neural_17M_counts", df["delta_fitness_ratio_all"].to_numpy(dtype=np.float64)),
            "per_clade_counts_17M": ("non_neural_17M_counts", df["delta_fitness_ratio"].to_numpy(dtype=np.float64)),
            "eb_global_c10_17M": ("non_neural_17M_EB", df["eb_global_c10"].to_numpy(dtype=np.float64)),
            "eb_phylo_tau10_17M": ("non_neural_17M_EB", df["eb_phylo_tau10"].to_numpy(dtype=np.float64)),
            "eb_phylo_tau15_17M": ("non_neural_17M_EB", df["eb_phylo_tau15"].to_numpy(dtype=np.float64)),
            "eb_phylo_tau25_17M": ("non_neural_17M_EB", df["eb_phylo_tau25"].to_numpy(dtype=np.float64)),
            "esm2_founder_delta_h": ("esm2_zeroshot", dh_founder),
            "esm2_wuhan_delta_h": ("esm2_zeroshot", dh_wuhan),
        }

        for tag in ["pre2023", "2019_2025"]:
            land = landscapes[tag]
            fit_t = fitted_by_tag[tag]
            hm = hyphy_ref[tag]

            # hyphy-3 baselines
            hb_ef = log_hb_unbounded(hm["beta_0"] * dh_founder)
            feats[f"hyphy3_fel_log_omega_{tag}"] = ("hyphy3_200_250_seqs", hm["fel_log_omega"][idx0])
            feats[f"hyphy3_esmfel_hb_{tag}"] = ("hyphy3_200_250_seqs", hb_ef)
            feats[f"hyphy3_esmfel_logS_clip0p01_{tag}"] = ("hyphy3_200_250_seqs", np.log(np.clip(hm["omega_e"][idx0], 0.01, 20.0)) + hb_ef)
            feats[f"hyphy3_esmfel_logS_clip0p10_{tag}"] = ("hyphy3_200_250_seqs", np.log(np.clip(hm["omega_e"][idx0], 0.10, 20.0)) + hb_ef)

            # HyphAeon-Gen v4 zero-shot cross-domain ladder (Rung 2a, Rung 3, Rung 4)
            dw_esm_k4 = lookup_2d_delta(land["w_esm"], sites, paas, maas)
            de_r2a = fit_t["beta_2a"] * dw_esm_k4
            lphi_r2a = log_phi_cap_np(de_r2a, m_max=m_max)
            feats[f"ESM2_K4_dispersed_dw_{tag}"] = ("HyphAeonGen_v4_ZeroShot", dw_esm_k4)
            feats[f"Rung2a_K4_ESM2_dE_{tag}"] = ("HyphAeonGen_v4_ZeroShot", de_r2a)
            feats[f"Rung2a_K4_ESM2_log_phi_{tag}"] = ("HyphAeonGen_v4_ZeroShot", lphi_r2a)
            feats[f"Rung2b_K4_ESM2_ExcessFEL_logS_{tag}"] = (
                "HyphAeonGen_v4_ZeroShot",
                np.log(np.clip(fit_t["omegas2b"][idx0], 0.10, 20.0)) + lphi_r2a,
            )

            dw_r3 = lookup_2d_delta(land["w_r3"], sites, paas, maas)
            lphi_r3 = log_phi_cap_np(dw_r3, m_max=m_max)
            log_om_r3 = np.log(np.clip(land["omega_r3"][idx0], 1e-6, 50.0))
            log_ao_r3 = np.log(np.clip(land["alpha_r3"][idx0] * land["omega_r3"][idx0], 1e-6, 50.0))
            feats[f"Rung3_HyphAeonGen_v4_dw_{tag}"] = ("HyphAeonGen_v4_ZeroShot", dw_r3)
            feats[f"Rung3_HyphAeonGen_v4_log_phi_{tag}"] = ("HyphAeonGen_v4_ZeroShot", lphi_r3)
            feats[f"Rung3_HyphAeonGen_v4_log_selection_{tag}"] = ("HyphAeonGen_v4_ZeroShot", log_om_r3 + lphi_r3)
            feats[f"Rung3_HyphAeonGen_v4_log_ctmc_rate_{tag}"] = ("HyphAeonGen_v4_ZeroShot", log_ao_r3 + lphi_r3)

            w_loc_cl, u_cl, e_cl = r4_clade_fields[tag][clade]
            du_r4 = lookup_2d_delta(w_loc_cl, sites, paas, maas)
            if land["kappa_glob"] > 0.0:
                de_r4 = (
                    UnifiedRung4Head.apply_stability_cliff_np(
                        u_cl + du_r4, land["u_thresh"], float(land["L_core"]), land["kappa_glob"], land["sigma_glob"]
                    )
                    - e_cl
                )
            else:
                de_r4 = du_r4
            lphi_r4 = log_phi_cap_np(de_r4, m_max=m_max)
            feats[f"Rung4_HyphAeonGen_v4_Potts_dU_clade_{tag}"] = ("HyphAeonGen_v4_ZeroShot", du_r4)
            feats[f"Rung4_HyphAeonGen_v4_Unified_dE_clade_{tag}"] = ("HyphAeonGen_v4_ZeroShot", de_r4)
            feats[f"Rung4_HyphAeonGen_v4_log_phi_clade_{tag}"] = ("HyphAeonGen_v4_ZeroShot", lphi_r4)
            feats[f"Rung4_HyphAeonGen_v4_log_selection_clade_{tag}"] = ("HyphAeonGen_v4_ZeroShot", log_om_r3 + lphi_r4)
            feats[f"Rung4_HyphAeonGen_v4_log_ctmc_rate_clade_{tag}"] = ("HyphAeonGen_v4_ZeroShot", log_ao_r3 + lphi_r4)

            # Zero-parameter Rung 3 Empirical-Bayes depth-consistent pairwise gate (eta_ij = eta_i * eta_j)
            w_eb_cl, u_eb_cl, e_eb_cl = r4_eb_clade_fields[tag][clade]
            du_r4_eb = lookup_2d_delta(w_eb_cl, sites, paas, maas)
            if land["kappa_glob"] > 0.0:
                de_r4_eb = (
                    UnifiedRung4Head.apply_stability_cliff_np(
                        u_eb_cl + du_r4_eb, land["u_thresh"], float(land["L_core"]), land["kappa_glob"], land["sigma_glob"]
                    )
                    - e_eb_cl
                )
            else:
                de_r4_eb = du_r4_eb
            lphi_r4_eb = log_phi_cap_np(de_r4_eb, m_max=m_max)
            feats[f"Rung4_HyphAeonGen_v4_DepthGated_dE_clade_{tag}"] = ("HyphAeonGen_v4_ZeroShot", de_r4_eb)
            feats[f"Rung4_HyphAeonGen_v4_DepthGated_log_selection_clade_{tag}"] = ("HyphAeonGen_v4_ZeroShot", log_om_r3 + lphi_r4_eb)
            feats[f"Rung4_HyphAeonGen_v4_DepthGated_log_ctmc_rate_clade_{tag}"] = ("HyphAeonGen_v4_ZeroShot", log_ao_r3 + lphi_r4_eb)

        clade_feature_cache[hom] = (df, {k: v[1] for k, v in feats.items()})

        for pred_name, (cat, arr) in feats.items():
            if pred_name == "dasm_17M_neural":
                continue  # already added from predictor_correlations.csv
            for stratum in ["all", "single_nt", "multi_nt"]:
                if cat.startswith("non_neural_17M") and stratum != "single_nt":
                    continue
                smask = np.ones(len(df), dtype=bool) if stratum == "all" else (df["stratum"].to_numpy() == stratum)
                r_p, r_s, n_v = eval_corr(arr[smask], y[smask])
                within_clade_rows.append({
                    "homolog": hom,
                    "clade": clade,
                    "predictor": pred_name,
                    "category": cat,
                    "stratum": stratum,
                    "pearson_r": r_p,
                    "spearman_rho": r_s,
                    "n_mutations": n_v,
                })

        # min10 evaluation on single_nt
        snt_mask = df["stratum"].to_numpy() == "single_nt"
        act_s = df.loc[snt_mask, "actual_count"].fillna(0.0).to_numpy(dtype=np.float64)
        prd_s = df.loc[snt_mask, "predicted_count"].fillna(0.0).to_numpy(dtype=np.float64)
        m10 = (act_s >= 10.0) | (prd_s >= 10.0)
        y_m10 = y[snt_mask][m10]
        for pred_name, (cat, arr) in feats.items():
            r_p, r_s, n_v = eval_corr(arr[snt_mask][m10], y_m10)
            min10_rows.append({
                "homolog": hom,
                "clade": clade,
                "predictor": pred_name,
                "category": cat,
                "pearson_r": r_p,
                "spearman_rho": r_s,
                "n_mutations": n_v,
            })

        # Structural domain stratification (NTD, RBD, SD1/SD2, S2) across all, single_nt, multi_nt
        domain_key_preds = [
            "dasm_17M_neural",
            "dasm_site_mean_17M",
            "eb_global_c10_17M",
            "eb_phylo_tau10_17M",
            "esm2_founder_delta_h",
            "hyphy3_esmfel_hb_2019_2025",
            "hyphy3_esmfel_logS_clip0p10_2019_2025",
            "Rung2a_K4_ESM2_log_phi_pre2023",
            "Rung3_HyphAeonGen_v4_dw_pre2023",
            "Rung3_HyphAeonGen_v4_log_selection_pre2023",
            "Rung3_HyphAeonGen_v4_log_ctmc_rate_pre2023",
            "Rung4_HyphAeonGen_v4_Unified_dE_clade_pre2023",
            "Rung4_HyphAeonGen_v4_log_selection_clade_pre2023",
            "Rung4_HyphAeonGen_v4_log_ctmc_rate_clade_pre2023",
            "Rung4_HyphAeonGen_v4_DepthGated_log_selection_clade_pre2023",
            "Rung2a_K4_ESM2_log_phi_2019_2025",
            "Rung2b_K4_ESM2_ExcessFEL_logS_2019_2025",
            "Rung3_HyphAeonGen_v4_dw_2019_2025",
            "Rung3_HyphAeonGen_v4_log_selection_2019_2025",
            "Rung3_HyphAeonGen_v4_log_ctmc_rate_2019_2025",
            "Rung4_HyphAeonGen_v4_Unified_dE_clade_2019_2025",
            "Rung4_HyphAeonGen_v4_log_selection_clade_2019_2025",
            "Rung4_HyphAeonGen_v4_log_ctmc_rate_clade_2019_2025",
            "Rung4_HyphAeonGen_v4_DepthGated_log_selection_clade_2019_2025",
        ]
        for dom_name, lo, hi in DOMAINS:
            dmask = (sites >= lo) & (sites <= hi)
            for stratum in ["all", "single_nt", "multi_nt"]:
                smask = dmask if stratum == "all" else (dmask & (df["stratum"].to_numpy() == stratum))
                for pred_name in domain_key_preds:
                    cat, arr = feats[pred_name]
                    if cat.startswith("non_neural_17M") and stratum != "single_nt":
                        continue
                    r_p, r_s, n_v = eval_corr(arr[smask], y[smask])
                    domain_rows.append({
                        "homolog": hom,
                        "clade": clade,
                        "domain": dom_name,
                        "stratum": stratum,
                        "predictor": pred_name,
                        "pearson_r": r_p,
                        "spearman_rho": r_s,
                        "n_mutations": n_v,
                    })

    # Experimental DMS clade-to-clade epistatic shifts across all 6 clade pairs
    clade_shift_rows: List[dict] = []
    shift_pred_keys = [
        "dasm_17M_neural",
        "eb_global_c10_17M",
        "eb_phylo_tau10_17M",
        "eb_phylo_tau25_17M",
        "esm2_founder_delta_h",
        "Rung4_HyphAeonGen_v4_Potts_dU_clade_pre2023",
        "Rung4_HyphAeonGen_v4_Unified_dE_clade_pre2023",
        "Rung4_HyphAeonGen_v4_Potts_dU_clade_2019_2025",
        "Rung4_HyphAeonGen_v4_Unified_dE_clade_2019_2025",
    ]
    for (homA, _), (homB, _) in combinations(HOMOLOGS, 2):
        dfA, fA = clade_feature_cache[homA]
        dfB, fB = clade_feature_cache[homB]
        tA = dfA[["aa_site", "parent_aa", "mutant_aa", "stratum", "dms_cell_entry", "actual_count", "predicted_count"]].copy()
        tB = dfB[["aa_site", "parent_aa", "mutant_aa", "stratum", "dms_cell_entry", "actual_count", "predicted_count"]].copy()
        for k in shift_pred_keys:
            tA[k] = fA[k]
            tB[k] = fB[k]
        m = tA.merge(tB, on=["aa_site", "parent_aa", "mutant_aa"], suffixes=("_A", "_B"))
        dy = (m["dms_cell_entry_B"] - m["dms_cell_entry_A"]).to_numpy(dtype=np.float64)
        cA = (m["actual_count_A"].fillna(0) >= 10) | (m["predicted_count_A"].fillna(0) >= 10)
        cB = (m["actual_count_B"].fillna(0) >= 10) | (m["predicted_count_B"].fillna(0) >= 10)
        snt_both = (m["stratum_A"] == "single_nt") & (m["stratum_B"] == "single_nt")
        subsets = {
            "all_shared": np.ones(len(m), dtype=bool),
            "abs_dDMS_ge_0.5": np.abs(dy) >= 0.5,
            "both_min10_single_nt": (snt_both & cA & cB).to_numpy(),
        }
        for sname, smask in subsets.items():
            for k in shift_pred_keys:
                if "17M" in k and k != "dasm_17M_neural" and sname != "both_min10_single_nt":
                    continue
                dx = (m[f"{k}_B"] - m[f"{k}_A"]).to_numpy(dtype=np.float64)
                r_p, r_s, n_v = eval_corr(dx[smask], dy[smask])
                clade_shift_rows.append({
                    "pair": f"{homA}->{homB}",
                    "subset": sname,
                    "predictor": k,
                    "pearson_r": r_p,
                    "spearman_rho": r_s,
                    "n_mutations": n_v,
                })

    # L455F (23A F456 vs 23A_F456L L456) single-contact epistasis check
    l455f_bg = pd.DataFrame(meta["l455f_backgrounds"])
    l455f_esm = meta["l455f_esm"]
    i455 = 454  # 0-based index for Spike site 455
    idx_L, idx_F = AA_TO_IDX["L"], AA_TO_IDX["F"]
    l455f_case = {
        "counts_23A_F456": float(l455f_bg[(l455f_bg["clade"] == "23A") & (l455f_bg["background"] == "F456")].iloc[0]["counts_effect"]),
        "counts_23A_L456": float(l455f_bg[(l455f_bg["clade"] == "23A") & (l455f_bg["background"] == "L456")].iloc[0]["counts_effect"]),
        "dasm_23A_F456": float(l455f_bg[(l455f_bg["clade"] == "23A") & (l455f_bg["background"] == "F456")].iloc[0]["dasm_effect"]),
        "dasm_23A_L456": float(l455f_bg[(l455f_bg["clade"] == "23A") & (l455f_bg["background"] == "L456")].iloc[0]["dasm_effect"]),
        "esm2_23A_F456_delta_h": float(l455f_esm["xbb15_23A"]["455"]["delta_h"]["F"]),
        "esm2_23A_L456_delta_h": float(l455f_esm["xbb15_23A_F456L"]["455"]["delta_h"]["F"]),
    }
    l455f_case["counts_shift"] = l455f_case["counts_23A_L456"] - l455f_case["counts_23A_F456"]
    l455f_case["dasm_shift"] = l455f_case["dasm_23A_L456"] - l455f_case["dasm_23A_F456"]
    l455f_case["esm2_shift"] = l455f_case["esm2_23A_L456_delta_h"] - l455f_case["esm2_23A_F456_delta_h"]
    for tag in ["pre2023", "2019_2025"]:
        w_f456, _, _ = r4_clade_fields[tag]["23A"]
        w_l456, _, _ = r4_clade_fields[tag]["23A_F456L"]
        du_f456 = float(w_f456[i455, idx_F] - w_f456[i455, idx_L])
        du_l456 = float(w_l456[i455, idx_F] - w_l456[i455, idx_L])
        J_455_456 = landscapes[tag]["pair_map"].get((454, 455))
        l455f_case[f"rung4_{tag}"] = {
            "dU_on_23A_F456": du_f456,
            "dU_on_23A_L456": du_l456,
            "dU_epistatic_shift_F456L": du_l456 - du_f456,
            "edge_455_456_active": J_455_456 is not None,
            "J_455_456_fro_norm": float(np.linalg.norm(J_455_456)) if J_455_456 is not None else 0.0,
        }

    out_payload = {
        "benchmark": "3C_head_to_head_vs_viral_dasm_haddox_2026",
        "device": str(device),
        "elapsed_sec": round(time.time() - t_all, 2),
        "zero_shot_transfer_regime": "100% mammalian TOGA training -> zero-shot SARS-CoV-2 Spike (200-seq pre2023 & 250-seq 2019-2025 public MSAs; 0 DMS tuning)",
        "tree_log_likelihood_and_hobolth_stone": tree_ll_summary,
        "rung3_zero_shot_diversifying_sites": diversifying_sites_by_tag,
        "within_clade_dms_correlations": within_clade_rows,
        "within_clade_dms_min10": min10_rows,
        "domain_stratified_dms_correlations": domain_rows,
        "dms_clade_shifts": clade_shift_rows,
        "l455f_epistasis_case_study": l455f_case,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.parent / f".tmp_{os.getpid()}_{out_p.name}"
    tmp_p.write_text(json.dumps(out_payload, indent=2) + "\n")
    os.replace(tmp_p, out_p)

    print(f"\n[Benchmark 3C] SAVED {out_p} in {out_payload['elapsed_sec']}s!", flush=True)
    df_wc = pd.DataFrame(within_clade_rows)
    piv = df_wc[df_wc["stratum"] == "all"].pivot(index="predictor", columns="homolog", values="pearson_r")
    show_preds = [
        "dasm", "dasm_site_mean", "antigen", "esm2_founder_delta_h",
        "hyphy3_esmfel_logS_clip0p10_2019_2025",
        "Rung2a_K4_ESM2_log_phi_pre2023",
        "Rung3_HyphAeonGen_v4_log_selection_pre2023",
        "Rung3_HyphAeonGen_v4_log_ctmc_rate_pre2023",
        "Rung4_HyphAeonGen_v4_log_ctmc_rate_clade_pre2023",
        "Rung2a_K4_ESM2_log_phi_2019_2025",
        "Rung3_HyphAeonGen_v4_log_selection_2019_2025",
        "Rung3_HyphAeonGen_v4_log_ctmc_rate_2019_2025",
        "Rung4_HyphAeonGen_v4_log_ctmc_rate_clade_2019_2025",
    ]
    print("\n--- WITHIN-CLADE DMS PEARSON r (stratum = all) ---")
    print(piv.reindex([k for k in show_preds if k in piv.index])[["Delta", "BA.1", "XBB.1.5", "KP.3.1.1"]].round(4).to_string())


if __name__ == "__main__":
    main()
